//! Shared, MLX-free grouped-speculation policy: marginal-gain verify width allocator, online linear batch
//! row-cost model (`GroupCost` parameterized by `CostPolicy`), plain-tick classifier, and per-model
//! grouped-scheduler state (`GroupSchedState`). Pure data, host tier.
const std = @import("std");
const spec_cost_gate = @import("spec_cost_gate.zig");
const dflash_policy = @import("dflash_policy.zig");
const mtp_lookup = @import("mtp_lookup.zig");

/// Maximum concurrent joined decode rows supported by grouped speculation (`NAX_ROWS_MAX`).
pub const max_rows: usize = 32;

/// Why a drafting-enabled slot ran as a plain 1-row slot in a grouped tick.
pub const PlainReason = enum { none, gate, cap, gain, ineligible };

/// Counterfactual cap-refusal accounting captured when `allocateGroupWidthsWithCensus` hits `cap`.
pub const AllocCensus = struct {
    refused_drafts: [max_rows]u32 = @splat(0),
    refused_exp_tok: [max_rows]f64 = @splat(0),
    cap_blocked_first_draft: [max_rows]bool = @splat(false),
};

/// Plain scalar/policy inputs deciding whether a slot wants grouped drafting on this tick.
pub const SlotDraftPolicy = struct {
    eligible: bool,
    rem_tokens: usize,
    /// Non-null when `.rows => |r|` diagnostic mode pins verify width.
    diag_rows: ?u8 = null,
    /// True when `.sweep` diagnostic mode is active.
    diag_sweep: bool = false,
    policy_max_rows: usize,
    policy_draft_limit: ?u32,
};

/// NaN/Inf-safe probability clamping into `[0, 1]`.
pub fn unitProb(x: f64) f64 {
    return if (std.math.isFinite(x)) std.math.clamp(x, 0.0, 1.0) else 0.0;
}

/// NaN/Inf-safe f32 probability clamping into `[0, 1]`.
pub fn unitProbF32(x: f32) f32 {
    return if (std.math.isFinite(x)) std.math.clamp(x, 0.0, 1.0) else 0.0;
}

/// Logistic sigmoid `1 / (1 + exp(-x))` for raw drafter confidence logits.
pub fn sigmoidF32(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

/// Classifies why a slot ran a plain 1-row step after grouped drafting/width allocation.
pub fn classifyGroupPlain(draft_idx: ?usize, slot_max_rows: usize, cap_blocked: bool) PlainReason {
    if (draft_idx == null or slot_max_rows <= 1) return .ineligible;
    return if (cap_blocked) .cap else .gain;
}

/// Evaluates expected batch tokens/ms for candidate descending width `tpl` mapped onto `perm[0..n]`.
pub fn expectedTemplateRate(
    n: usize,
    tpl: []const u16,
    perm: []const usize,
    probs: []const []const f32,
    base_ms: f64,
    row_ms: f64,
) f64 {
    if (!std.math.isFinite(base_ms) or !std.math.isFinite(row_ms) or row_ms < 0) return 0.0;
    var total_rows: usize = 0;
    var exp_tok: f64 = 0;
    for (0..n) |k| {
        const w: usize = tpl[k];
        total_rows += w;
        exp_tok += 1.0;
        const orig = perm[k];
        var surv: f64 = 1.0;
        for (0..w -| 1) |j| {
            const pj: f64 = if (j < probs[orig].len) unitProb(@floatCast(probs[orig][j])) else 0.0;
            surv *= pj;
            exp_tok += surv;
        }
    }
    const exp_ms = base_ms + row_ms * @as(f64, @floatFromInt(total_rows -| n));
    return exp_tok / @max(exp_ms, 1e-3);
}

/// Picks the planned width template in `templates` maximizing expected tokens/ms for the sorted slot order
/// `perm[0..n]`. When `allowed` is non-null, skips entries where `!allowed[ti]`. Returns null if no eligible
/// template beats plain `n / base_ms` (when `allow_plain`).
pub fn pickPlannedTemplate(
    n: usize,
    templates: []const [max_rows]u16,
    allowed: ?[]const bool,
    perm: []const usize,
    min_rows: []const usize,
    max_rows_slot: []const usize,
    probs: []const []const f32,
    base_ms: f64,
    row_ms: f64,
    allow_plain: bool,
) ?usize {
    if (n == 0 or n > max_rows or !std.math.isFinite(base_ms) or !std.math.isFinite(row_ms) or row_ms < 0) return null;
    const plain_rate = @as(f64, @floatFromInt(n)) / @max(base_ms, 1e-3);
    const min_rate = if (allow_plain) plain_rate * 1.01 else 0.0;
    var best: ?usize = null;
    var best_rate: f64 = min_rate;
    for ([_]bool{ true, false }) |enforce_min| {
        for (templates, 0..) |tpl, ti| {
            if (allowed) |al| if (!al[ti]) continue;
            var fits = true;
            for (0..n) |k| {
                const orig = perm[k];
                const w: usize = tpl[k];
                if (w == 0 or w > max_rows_slot[orig]) {
                    fits = false;
                    break;
                }
                if (enforce_min and w < min_rows[orig]) {
                    fits = false;
                    break;
                }
            }
            if (!fits) continue;
            const rate = expectedTemplateRate(n, tpl[0..n], perm, probs, base_ms, row_ms);
            if (rate > best_rate) {
                best_rate = rate;
                best = ti;
            }
        }
        if (best != null or !enforce_min) break;
    }
    return best;
}

/// Orders `perm[0..n]` descending by `(desired_rows[slot], first_draft_prob[slot])` for descending width templates.
pub fn sortPermByDesired(n: usize, desired_rows: []const usize, prob_slices: []const []const f32, perm: []usize) void {
    var i_sort: usize = 1;
    while (i_sort < n) : (i_sort += 1) {
        const key = perm[i_sort];
        const key_w = desired_rows[key];
        const key_p: f32 = if (prob_slices[key].len > 0) prob_slices[key][0] else 0.0;
        var j_sort = i_sort;
        while (j_sort > 0) : (j_sort -= 1) {
            const prev = perm[j_sort - 1];
            const prev_w = desired_rows[prev];
            const prev_p: f32 = if (prob_slices[prev].len > 0) prob_slices[prev][0] else 0.0;
            if (prev_w > key_w or (prev_w == key_w and prev_p >= key_p)) break;
            perm[j_sort] = prev;
        }
        perm[j_sort] = key;
    }
}

/// Bounded deduplicating collector for descending multi-slot group verify width templates.
pub const TemplateList = struct {
    dst: [][max_rows]u16,
    count: usize = 0,
    slots: usize,
    lim: usize,
    cap_w: usize,

    pub fn add(self: *TemplateList, vals: []const u16) void {
        if (self.count >= self.dst.len or vals.len != self.slots) return;
        var sum: usize = 0;
        var any_multi = false;
        for (vals, 0..) |v, i| {
            if (v == 0 or v > self.cap_w) return;
            if (i > 0 and v > vals[i - 1]) return;
            if (v >= 2) any_multi = true;
            sum += v;
        }
        if (!any_multi or sum > self.lim) return;
        for (0..self.count) |j| if (std.mem.eql(u16, self.dst[j][0..self.slots], vals)) return;
        @memcpy(self.dst[self.count][0..self.slots], vals);
        self.count += 1;
    }

    pub fn addFill(self: *TemplateList, k: usize, hi: u16) void {
        if (k == 0 or k > self.slots) return;
        var row: [max_rows]u16 = @splat(1);
        @memset(row[0..k], hi);
        self.add(row[0..self.slots]);
    }

    pub fn addUniform(self: *TemplateList, uniform_max: usize) void {
        if (uniform_max < 2) return;
        for (2..uniform_max + 1) |w| {
            var row: [max_rows]u16 = @splat(@intCast(w));
            self.add(row[0..self.slots]);
        }
    }

    pub fn addTwoTier(self: *TemplateList, prefixes: []const [4]u16) void {
        if (self.slots < 4) return;
        for (prefixes) |prefix| {
            var row: [max_rows]u16 = @splat(1);
            @memcpy(row[0..4], &prefix);
            self.add(row[0..self.slots]);
        }
    }
};

/// Widest lead slot width across `templates`, floored at `fallback`.
pub fn maxTemplateWidth(templates: []const [max_rows]u16, fallback: usize) usize {
    var hi = fallback;
    for (templates) |tpl| hi = @max(hi, tpl[0]);
    return hi;
}

/// Batched draft depth for `slots` drafting slots given its planned width templates and per-slot `uniform_rows`.
pub fn groupDraftWidthFrom(templates: []const [max_rows]u16, uniform_rows: usize, slots: usize) usize {
    const max_w = maxTemplateWidth(templates, 0);
    if (templates.len == 0 or max_w < 2 or slots == 0) return 0;
    const share = uniform_rows -| 1;
    const by_batch = (64 / slots) -| 1;
    return @min(share, @min(max_w -| 1, by_batch));
}

/// All valid multi-slot concurrency counts (`2..=min(joined / 2, max_batch_slots)`) for joined-group dry probes.
pub fn joinedGroupProbeSlots(joined: usize, max_batch_slots: usize, out: *[max_rows]usize) []usize {
    if (joined < 4) return out[0..0];
    const max_sl = @min(@min(joined / 2, max_batch_slots), max_rows + 1);
    if (max_sl < 2) return out[0..0];
    var n: usize = 0;
    for (2..max_sl + 1) |sl| {
        out[n] = sl;
        n += 1;
    }
    return out[0..n];
}

pub const ProbeTemplatePicks = struct {
    tis: [3]usize = @splat(0),
    sums: [3]usize = @splat(0),
    len: usize = 0,
};

/// Picks the worst-case envelope templates for `slots`: highest total rows (`best_ti`), widest lead slot
/// (`widest_ti` when strictly wider than `best_ti`), and optionally highest total within `bf16_cap`.
pub fn selectGroupProbeTemplates(templates: []const [max_rows]u16, slots: usize, bf16_cap: ?usize) ProbeTemplatePicks {
    if (templates.len == 0) return .{};
    var best_sum: usize = 0;
    var best_ti: usize = 0;
    var widest_w: u16 = 0;
    var widest_sum: usize = 0;
    var widest_ti: usize = 0;
    var bf16_sum: usize = 0;
    var bf16_ti: usize = 0;
    for (templates, 0..) |tpl, ti| {
        var sum: usize = 0;
        for (tpl[0..slots]) |w| sum += w;
        if (sum > best_sum or (sum == best_sum and tpl[0] > templates[best_ti][0])) {
            best_sum = sum;
            best_ti = ti;
        }
        if (tpl[0] > widest_w or (tpl[0] == widest_w and sum > widest_sum)) {
            widest_w = tpl[0];
            widest_sum = sum;
            widest_ti = ti;
        }
        if (bf16_cap) |cap| if (sum <= cap and (sum > bf16_sum or (sum == bf16_sum and tpl[0] > templates[bf16_ti][0]))) {
            bf16_sum = sum;
            bf16_ti = ti;
        };
    }
    var out: ProbeTemplatePicks = .{
        .tis = .{ best_ti, widest_ti, bf16_ti },
        .sums = .{ best_sum, widest_sum, bf16_sum },
        .len = 1,
    };
    if (templates[widest_ti][0] > templates[best_ti][0]) {
        out.tis[out.len] = widest_ti;
        out.sums[out.len] = widest_sum;
        out.len += 1;
    }
    if (bf16_cap) |cap| if (best_sum > cap and bf16_sum > 0 and bf16_ti != best_ti and (out.len < 2 or bf16_ti != out.tis[1])) {
        out.tis[out.len] = bf16_ti;
        out.sums[out.len] = bf16_sum;
        out.len += 1;
    };
    return out;
}

/// Whether a slot wants grouped drafting on this tick given its eligibility, remaining token budget,
/// diagnostic mode, and policy row/draft bounds.
pub fn slotWantsGroupDraft(p: SlotDraftPolicy) bool {
    if (!p.eligible or p.rem_tokens <= 1) return false;
    if (p.diag_rows) |r| return r > 1;
    if (p.diag_sweep) return true;
    return p.policy_max_rows > 1 and (p.policy_draft_limit orelse 1) > 0;
}

/// Exact greedy marginal-gain verify width allocator across `n` slots (`sum(out_rows) <= cap`):
/// starts every slot at `min_rows[i]` (>= 1, clamped so remaining slots always keep at least 1 row inside `cap`),
/// then iteratively grants +1 verify row to the drafting slot with the highest calibrated prefix survival
/// probability `q`, stopping once `q * exp_ms <= exp_tok * row_ms`.
pub fn allocateGroupWidths(
    n: usize,
    cap: usize,
    base_ms: f64,
    row_ms: f64,
    min_rows: []const usize,
    max_rows_slot: []const usize,
    probs: []const []const f32,
    out_rows: []usize,
) void {
    allocateGroupWidthsWithCensus(n, cap, base_ms, row_ms, min_rows, max_rows_slot, probs, out_rows, null);
}

/// Same greedy allocator as `allocateGroupWidths`, optionally recording counterfactual cap-refused
/// gain-positive drafts when `total_rows >= cap`.
///
/// When `cap > 2 * n` (e.g. `n = 6..8` slots inside `cap = 32`), runs in two marginal-gain passes:
/// first capping each slot at its fair share `cap / n` (so high-confidence slots cannot exhaust `cap`
/// at `rows = 5..6` and force tail gain-positive slots into `plain_cap` at `rows = 1`), then spilling
/// any remaining row budget up to `max_rows_slot[i]`. Both passes enforce the exact same marginal-gain
/// cutoff `q * exp_ms > exp_tok * row_ms`, so genuinely low-acceptance slots are still pruned to 1 row.
pub fn allocateGroupWidthsWithCensus(
    n: usize,
    cap: usize,
    base_ms: f64,
    row_ms: f64,
    min_rows: []const usize,
    max_rows_slot: []const usize,
    probs: []const []const f32,
    out_rows: []usize,
    census: ?*AllocCensus,
) void {
    if (census) |c| c.* = .{};
    if (n == 0 or n > max_rows) return;
    var total_rows: usize = 0;
    var exp_tok: f64 = 0;
    var surv: [max_rows]f64 = @splat(1.0);
    for (0..n) |i| {
        const rem_slots = n - 1 - i;
        const cap_here = @max(@as(usize, 1), cap -| total_rows -| rem_slots);
        const lo = @max(@as(usize, 1), @min(@min(min_rows[i], max_rows_slot[i]), cap_here));
        out_rows[i] = lo;
        total_rows += lo;
        exp_tok += 1.0;
        for (0..lo - 1) |j| {
            const pj: f64 = if (j < probs[i].len) unitProb(@floatCast(probs[i][j])) else 0.0;
            surv[i] *= pj;
            exp_tok += surv[i];
        }
    }
    if (!std.math.isFinite(row_ms) or row_ms <= 0) return;
    const safe_base = if (std.math.isFinite(base_ms) and base_ms > 0) base_ms else 1e-3;
    var exp_ms: f64 = safe_base + row_ms * @as(f64, @floatFromInt(total_rows -| n));
    var pass_caps: [2]usize = undefined;
    var n_passes: usize = 0;
    if (cap > 2 * n) {
        pass_caps[n_passes] = cap / n;
        n_passes += 1;
    }
    pass_caps[n_passes] = std.math.maxInt(usize);
    n_passes += 1;
    for (pass_caps[0..n_passes]) |slot_cap| {
        while (total_rows < cap) {
            var best_i: ?usize = null;
            var best_q: f64 = 0;
            for (0..n) |i| {
                const next_j = out_rows[i] - 1;
                const slot_lim = @min(max_rows_slot[i], slot_cap);
                if (out_rows[i] >= slot_lim or next_j >= probs[i].len) continue;
                const pj: f64 = unitProb(@floatCast(probs[i][next_j]));
                const q = surv[i] * pj;
                if (q > best_q) {
                    best_q = q;
                    best_i = i;
                }
            }
            const bi = best_i orelse break;
            if (best_q * exp_ms <= exp_tok * row_ms) break;
            surv[bi] = best_q;
            out_rows[bi] += 1;
            total_rows += 1;
            exp_tok += best_q;
            exp_ms += row_ms;
        }
    }
    if (census) |c| if (total_rows >= cap) {
        var sim_rows: [max_rows]usize = undefined;
        @memcpy(sim_rows[0..n], out_rows[0..n]);
        while (true) {
            var best_i: ?usize = null;
            var best_q: f64 = 0;
            for (0..n) |i| {
                const next_j = sim_rows[i] - 1;
                if (sim_rows[i] >= max_rows_slot[i] or next_j >= probs[i].len) continue;
                const pj: f64 = unitProb(@floatCast(probs[i][next_j]));
                const q = surv[i] * pj;
                if (q > best_q) {
                    best_q = q;
                    best_i = i;
                }
            }
            const bi = best_i orelse break;
            if (best_q * exp_ms <= exp_tok * row_ms) break;
            if (out_rows[bi] == 1 and sim_rows[bi] == 1) {
                c.cap_blocked_first_draft[bi] = true;
            }
            c.refused_drafts[bi] += 1;
            c.refused_exp_tok[bi] += best_q;
            surv[bi] = best_q;
            sim_rows[bi] += 1;
            exp_tok += best_q;
            exp_ms += row_ms;
        }
    };
}

/// Evaluates expected batch tokens/ms for a concrete per-slot row allocation `rows[0..n]` under `cost`
/// (piecewise when `cost.cliff_rows > 0`, linear otherwise).
pub fn expectedAllocationRate(
    cost: *const GroupCost,
    n: usize,
    rows: []const usize,
    probs: []const []const f32,
) f64 {
    return expectedAllocationRateWithDraft(cost, n, rows, probs, 0.0);
}

/// Evaluates expected batch tokens/ms for a concrete per-slot row allocation `rows[0..n]` under `cost`,
/// including optional fixed `draft_ms` overhead in the denominator.
pub fn expectedAllocationRateWithDraft(
    cost: *const GroupCost,
    n: usize,
    rows: []const usize,
    probs: []const []const f32,
    draft_ms: f64,
) f64 {
    if (n == 0 or n > max_rows or rows.len < n or probs.len < n) return 0.0;
    var total_rows: usize = 0;
    var exp_tok: f64 = 0.0;
    for (0..n) |i| {
        const w = rows[i];
        total_rows += w;
        exp_tok += 1.0;
        var surv: f64 = 1.0;
        for (0..w -| 1) |j| {
            const pj: f64 = if (j < probs[i].len) unitProb(@floatCast(probs[i][j])) else 0.0;
            surv *= pj;
            exp_tok += surv;
        }
    }
    const extra_draft = if (std.math.isFinite(draft_ms) and draft_ms > 0.0) draft_ms else 0.0;
    const exp_ms = cost.expectedMs(n, total_rows) + extra_draft;
    if (!std.math.isFinite(exp_ms) or exp_ms <= 0) return 0.0;
    return exp_tok / @max(exp_ms, 1e-3);
}

/// True iff `rows[0..n]` verifies at least one draft row (`sum(rows) > n`) and its expected tokens/ms
/// including `draft_ms` strictly exceeds plain joined throughput `n / cost.plainAt(n)`.
pub fn allocationBeatsPlainWithDraft(
    cost: *const GroupCost,
    n: usize,
    rows: []const usize,
    probs: []const []const f32,
    draft_ms: f64,
) bool {
    if (n == 0 or n > max_rows or rows.len < n or probs.len < n) return false;
    var total_rows: usize = 0;
    for (rows[0..n]) |w| total_rows += w;
    if (total_rows <= n) return false;
    const base_ms = cost.plainAt(n);
    if (!std.math.isFinite(base_ms) or base_ms <= 0.0) return true;
    const plain_rate = @as(f64, @floatFromInt(n)) / @max(base_ms, 1e-3);
    return expectedAllocationRateWithDraft(cost, n, rows, probs, draft_ms) > plain_rate;
}

/// Pre-draft batch profitability check for streamed loads: evaluates whether drafting across `priors` / `max_d`
/// inside an `n`-slot batch (`cap` total rows) can beat `plainAt(n)` after paying `cost.draft_ms * draft_margin`.
/// Exact marginal-surplus equivalence: `sum(max(0, p^j - q_min)) > q_draft * draft_margin`, where
/// `q_min = (n / plainAt(n)) * row_ms` and `q_draft = (n / plainAt(n)) * draft_ms`.
pub fn predraftBatchProfitable(
    cost: *const GroupCost,
    n: usize,
    cap: usize,
    priors: []const f32,
    max_d: []const usize,
    draft_margin: f64,
) bool {
    const n_cand = @min(priors.len, max_d.len);
    if (n == 0 or n > max_rows or cap <= n or n_cand == 0) return false;
    const base_ms = cost.plainAt(n);
    if (!std.math.isFinite(base_ms) or base_ms <= 0.0 or !std.math.isFinite(cost.row_ms) or cost.row_ms <= 0.0) return true;
    const plain_rate = @as(f64, @floatFromInt(n)) / @max(base_ms, 1e-3);
    const q_min = plain_rate * cost.row_ms;
    const draft_ms = if (std.math.isFinite(cost.draft_ms) and cost.draft_ms > 0.0) cost.draft_ms else 0.0;
    const m = if (std.math.isFinite(draft_margin)) std.math.clamp(draft_margin, 0.0, 1.0) else 1.0;
    const q_draft = plain_rate * draft_ms * m;

    const m_cand = @min(n_cand, max_rows);
    var surv: [max_rows]f64 = @splat(1.0);
    var clamped: [max_rows]f64 = @splat(0.0);
    var used_d: [max_rows]usize = @splat(0);
    for (0..m_cand) |k| {
        clamped[k] = if (std.math.isFinite(priors[k])) std.math.clamp(@as(f64, priors[k]), 0.05, 0.98) else 0.75;
    }

    const extra_cap = cap - n;
    var extra_used: usize = 0;
    var surplus: f64 = 0.0;
    while (extra_used < extra_cap) {
        var best_k: ?usize = null;
        var best_q: f64 = q_min;
        for (0..m_cand) |k| {
            if (used_d[k] >= max_d[k]) continue;
            const q = surv[k] * clamped[k];
            if (q > best_q) {
                best_q = q;
                best_k = k;
            }
        }
        const bk = best_k orelse break;
        surv[bk] = best_q;
        used_d[bk] += 1;
        extra_used += 1;
        surplus += best_q - q_min;
        if (surplus > q_draft) return true;
    }
    return surplus > q_draft;
}

/// Globally optimal verify-width allocator for a piecewise-linear `GroupCost` with at most one row-count
/// kernel cliff (`cost.cliff_rows`, e.g. 16): solves the narrow (`<= cliff_rows`) and wide (`> cliff_rows`)
/// affine regimes independently via `allocateGroupWidths` and picks whichever yields higher expected tokens/ms.
/// Reduces identically to `allocateGroupWidths` when `cliff_rows == 0` or `[n, cap]` does not straddle `cliff_rows`.
pub fn allocateGroupWidthsPiecewise(
    cost: *const GroupCost,
    n: usize,
    cap: usize,
    min_rows: []const usize,
    max_rows_slot: []const usize,
    probs: []const []const f32,
    out_rows: []usize,
) void {
    if (n == 0 or n > max_rows) return;
    const cliff = cost.cliff_rows;
    if (cliff == 0 or n > cliff or cap <= cliff) {
        allocateGroupWidths(n, cap, cost.plainAt(n), cost.row_ms, min_rows, max_rows_slot, probs, out_rows);
        return;
    }

    var min_sum: usize = 0;
    for (0..n) |i| {
        min_sum += @max(@as(usize, 1), @min(min_rows[i], max_rows_slot[i]));
    }

    const base_ms = cost.plainAt(n);
    var wide_rows: [max_rows]usize = @splat(1);
    allocateGroupWidths(n, cap, base_ms + cost.cliff_ms, cost.wide_row_ms, min_rows, max_rows_slot, probs, wide_rows[0..n]);
    if (min_sum > cliff) {
        @memcpy(out_rows[0..n], wide_rows[0..n]);
        return;
    }

    var narrow_rows: [max_rows]usize = @splat(1);
    allocateGroupWidths(n, cliff, base_ms, cost.row_ms, min_rows, max_rows_slot, probs, narrow_rows[0..n]);

    var wide_total: usize = 0;
    for (wide_rows[0..n]) |w| wide_total += w;
    if (wide_total > cliff) {
        const rate_narrow = expectedAllocationRate(cost, n, narrow_rows[0..n], probs);
        const rate_wide = expectedAllocationRate(cost, n, wide_rows[0..n], probs);
        if (rate_wide > rate_narrow) {
            @memcpy(out_rows[0..n], wide_rows[0..n]);
            return;
        }
    }
    @memcpy(out_rows[0..n], narrow_rows[0..n]);
}

/// Initial latency priors (ms) and optional kernel-cliff row threshold for a grouped-speculation load class
/// (resident or streamed).
pub const CostPriors = struct {
    base_ms: f64,
    row_ms: f64,
    draft_ms: f64,
    /// Optional row-count kernel cliff threshold (e.g. `16` for `DECODE_ROWS_MAX`; `0` disables piecewise modeling).
    /// When `> 0`, `GroupCost` isolates `total_rows > cliff_rows` step latency into `cliff_ms` + `wide_row_ms`
    /// so crossing the cliff never spikes narrow `row_ms` or triggers a `plain_gain` death spiral.
    cliff_rows: usize = 0,
    /// Optional load-class override for `CostPolicy.plain_row_drift` (`null` inherits `CostPolicy.plain_row_drift`).
    plain_row_drift: ?f64 = null,
    /// Optional upward outlier winsorization multiplier for streamed loads (`0` disables rolling median,
    /// winsorization, and excess SSD fill stripping). When `> 0`, `GroupCost.observeVerifyWithFill` rejects
    /// transient 1-2 round SSD cold-miss spikes via a 5-sample rolling median and caps single-round upward
    /// slope updates at `max(current_slope, prior_row_ms) * outlier_cap_mult`.
    outlier_cap_mult: f64 = 0.0,
};

/// Step-size schedule for online `GroupCost.row_ms` adaptation.
pub const RowAlpha = union(enum) {
    /// Rapid initial convergence: `1 / row_samples` for `row_samples <= fast_steps`, then `steady_alpha`.
    fast: struct {
        fast_steps: u32 = 4,
        steady_alpha: f64 = 0.15,
    },
    /// Prior-damped adaptation: `1 / min(row_samples + prior_weight, max_denom)`.
    bounded: struct {
        prior_weight: u32 = 3,
        max_denom: u32 = 24,
    },
};

/// Explicit cost-model policy parameters differentiating per-architecture priors and update guards.
pub const CostPolicy = struct {
    resident: CostPriors,
    streamed: CostPriors,
    /// Per-plain-tick downward-only drift decaying inflated `row_ms` / `wide_row_ms` toward their load prior (`0` disables drift).
    plain_row_drift: f64 = 0.0,
    /// Require a measured `plain_ms[n] > 0` before fitting `row_ms` from verify batches.
    require_measured_plain: bool = false,
    /// Skip sparse verify rounds (`extra_rows < max(2, (n * 3) / 4)`) when fitting `row_ms`.
    guard_sparse_verify: bool = false,
    /// Adaptation step-size schedule for `row_ms`.
    row_alpha: RowAlpha = .{ .fast = .{} },

    pub const default: CostPolicy = .{
        // Streamed starts at `row_ms = 5.0` (matching partial-resident streaming ~3-5 ms/row) so cold-start
        // partial-resident loads do not hit `q_min > 1.0` `plain_gain` lockout; slower SSD-bound loads
        // converge upward on dense verify rounds while outlier protection blocks transient SSD spike lockouts.
        .resident = .{ .base_ms = 12.5, .row_ms = 3.8, .draft_ms = 4.0 },
        .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0, .plain_row_drift = 0.08, .outlier_cap_mult = 2.0 },
    };
};

/// Online linear (or optional piecewise-cliff) batch row-cost model for grouped speculative verify width allocation.
pub const GroupCost = struct {
    /// Rolling window size for streamed outlier-resistant median filtering (rejects up to 2/5 spike rounds).
    pub const outlier_window: usize = 5;

    policy: CostPolicy = CostPolicy.default,
    /// True when initialized for a streamed (non-fully-resident) load via `forLoad(policy, false)`.
    stream_mode: bool = false,
    base_ms: f64 = CostPolicy.default.resident.base_ms,
    row_ms: f64 = CostPolicy.default.resident.row_ms,
    prior_row_ms: f64 = CostPolicy.default.resident.row_ms,
    draft_ms: f64 = CostPolicy.default.resident.draft_ms,
    /// Active row-count kernel cliff threshold resolved from the selected load class (`0` disables piecewise modeling).
    cliff_rows: usize = CostPolicy.default.resident.cliff_rows,
    /// Effective per-plain-tick downward drift resolved from the active load class.
    plain_row_drift: f64 = CostPolicy.default.plain_row_drift,
    /// Active upward outlier winsorization multiplier (`0` disables median + winsorization + excess-fill stripping).
    outlier_cap_mult: f64 = CostPolicy.default.resident.outlier_cap_mult,
    finish_ms: f64 = 0,
    row_samples: u32 = 0,
    plain_ms: [max_rows + 1]f64 = @splat(0),
    /// Learned steady plain-tick SSD fill latency per concurrency `n` (streamed loads only).
    plain_fill_ms: [max_rows + 1]f64 = @splat(0),
    /// Bit `n` is set once `plain_fill_ms[n]` has observed a finite fill measurement (including `0.0` on warm cache hits).
    plain_fill_seen: u64 = 0,
    /// Learned fixed latency step when `n <= cliff_rows < total_rows` (`0` when `cliff_rows == 0`).
    cliff_ms: f64 = 0,
    /// Learned marginal slope in the wide regime `total_rows > cliff_rows`.
    wide_row_ms: f64 = CostPolicy.default.resident.row_ms,
    wide_samples: u32 = 0,
    wide_slope_samples: u32 = 0,
    wide_pair_samples: u32 = 0,
    last_wide_n: usize = 0,
    last_wide_extra: usize = 0,
    last_wide_excess: f64 = 0,
    recent_rows: [outlier_window]f64 = @splat(0),
    recent_len: u8 = 0,
    recent_idx: u8 = 0,
    wide_recent: [outlier_window]f64 = @splat(0),
    wide_recent_len: u8 = 0,
    wide_recent_idx: u8 = 0,
    fill_recent: [outlier_window]f64 = @splat(0),
    fill_recent_len: u8 = 0,
    fill_recent_idx: u8 = 0,
    sparse_recent: [outlier_window]f64 = @splat(0),
    sparse_recent_len: u8 = 0,
    sparse_recent_idx: u8 = 0,
    fill_row_ms: f64 = 0,
    fill_samples: u32 = 0,

    pub fn forLoad(policy: CostPolicy, resident: bool) GroupCost {
        const p = if (resident) policy.resident else policy.streamed;
        return .{
            .policy = policy,
            .stream_mode = !resident,
            .base_ms = p.base_ms,
            .row_ms = p.row_ms,
            .prior_row_ms = p.row_ms,
            .draft_ms = p.draft_ms,
            .cliff_rows = p.cliff_rows,
            .plain_row_drift = p.plain_row_drift orelse policy.plain_row_drift,
            .outlier_cap_mult = p.outlier_cap_mult,
            .wide_row_ms = p.row_ms,
        };
    }

    pub fn plainReady(self: *const GroupCost, n: usize) bool {
        return n > 0 and n <= max_rows and std.math.isFinite(self.plain_ms[n]) and self.plain_ms[n] > 0.0;
    }

    pub fn verifyReady(self: *const GroupCost) bool {
        return self.row_samples > 0 or self.wide_samples > 0;
    }

    /// Marginal per-row acceptance breakeven `q_min = (n / plainAt(n)) * row_ms`.
    pub fn minRowAcceptProb(self: *const GroupCost, n: usize) f64 {
        if (n == 0 or n > max_rows) return 0.0;
        const base = self.plainAt(n);
        if (!std.math.isFinite(base) or base <= 0.0 or !std.math.isFinite(self.row_ms) or self.row_ms <= 0.0) return 0.0;
        return (@as(f64, @floatFromInt(n)) / @max(base, 1e-3)) * self.row_ms;
    }

    fn pushWindowOrderStat(buf: *[outlier_window]f64, len: *u8, idx: *u8, sample: f64, lower_quartile: bool) f64 {
        buf[idx.*] = sample;
        idx.* = @intCast((@as(usize, idx.*) + 1) % outlier_window);
        if (len.* < outlier_window) len.* += 1;
        var sorted: [outlier_window]f64 = undefined;
        const n: usize = len.*;
        @memcpy(sorted[0..n], buf[0..n]);
        var i: usize = 1;
        while (i < n) : (i += 1) {
            const key = sorted[i];
            var j = i;
            while (j > 0 and sorted[j - 1] > key) : (j -= 1) {
                sorted[j] = sorted[j - 1];
            }
            sorted[j] = key;
        }
        // Lower-middle `(n - 1) / 2` rejects positive right-tail outliers for n = 2, 4 and equals the exact
        // median for n = 1, 3, 5; lower-quartile `(n - 1) / 4` (2nd-smallest of 5) rejects up to 3/5 wide-row
        // SSD fill thrash spikes while still adapting within 4 rounds on a sustained steady-fill regime shift.
        return sorted[if (lower_quartile) (n - 1) / 4 else (n - 1) / 2];
    }

    fn pushWindowMedian(buf: *[outlier_window]f64, len: *u8, idx: *u8, sample: f64) f64 {
        return pushWindowOrderStat(buf, len, idx, sample, false);
    }

    fn robustOutlierOn(self: *const GroupCost) bool {
        return std.math.isFinite(self.outlier_cap_mult) and self.outlier_cap_mult > 0.0;
    }

    fn winsorizeUp(self: *const GroupCost, sample: f64, ref_slope: f64) f64 {
        if (!self.robustOutlierOn()) return sample;
        const anchor = @max(@max(ref_slope, self.prior_row_ms), 0.5);
        return @min(sample, anchor * @max(self.outlier_cap_mult, 1.0));
    }

    fn plainFillSeen(self: *const GroupCost, n: usize) bool {
        comptime std.debug.assert(max_rows < 64);
        return n > 0 and n <= max_rows and (self.plain_fill_seen & (@as(u64, 1) << @intCast(n))) != 0;
    }

    fn markPlainFillSeen(self: *GroupCost, n: usize) void {
        comptime std.debug.assert(max_rows < 64);
        if (n > 0 and n <= max_rows) self.plain_fill_seen |= @as(u64, 1) << @intCast(n);
    }

    /// Strips transient or wide-row non-linear SSD `fill_ms` spikes above the learned steady per-row fill rate
    /// (with bounded additive slack instead of a `1.5x` wide-row multiplier blowup, and rolling-median filtering
    /// so `rows=8` SSD thrash never drags `fill_row_ms` upward; preserving 100% of sustained steady fill on
    /// genuinely SSD-bound loads). No-op when `outlier_cap_mult <= 0` or `fill_ms == null`.
    fn stripExcessFill(self: *GroupCost, n: usize, verify_only_ms: f64, total_rows: usize, fill_ms: ?f64) f64 {
        if (!self.robustOutlierOn()) return verify_only_ms;
        const f_ms = fill_ms orelse return verify_only_ms;
        if (!std.math.isFinite(f_ms) or f_ms < 0.0 or total_rows == 0) return verify_only_ms;
        const rows_f: f64 = @floatFromInt(total_rows);
        const f_per_row = @min(f_ms / rows_f, 20.0);
        const excess_fill: f64 = if (self.fill_samples >= 1) blk: {
            const expected_fill = self.fill_row_ms * rows_f;
            const slack = @max(0.5, @min(expected_fill * 0.15, 1.0));
            break :blk @max(0.0, f_ms - (expected_fill + slack));
        } else if (self.plainFillSeen(n)) blk: {
            const n_f: f64 = @floatFromInt(n);
            const expected_fill = self.plain_fill_ms[n] * (rows_f / n_f);
            const slack = @max(0.5, @min(expected_fill * 0.15, 1.0));
            break :blk @max(0.0, f_ms - (expected_fill + slack));
        } else 0.0;
        const med_f = pushWindowOrderStat(&self.fill_recent, &self.fill_recent_len, &self.fill_recent_idx, f_per_row, true);
        self.fill_samples +|= 1;
        if (self.fill_samples == 1) {
            self.fill_row_ms = if (self.plainFillSeen(n))
                @min(med_f, @max(self.plain_fill_ms[n] / @as(f64, @floatFromInt(n)), 0.25))
            else
                med_f;
        } else {
            const f_cap = @max(self.fill_row_ms, 0.25) * @max(self.outlier_cap_mult, 2.0);
            const f_eff = @min(med_f, f_cap);
            const f_alpha = @max(self.stepAlpha(self.fill_samples), 0.2);
            self.fill_row_ms = (1.0 - f_alpha) * self.fill_row_ms + f_alpha * f_eff;
        }
        return @max(1e-3, verify_only_ms - @min(excess_fill, f_ms));
    }

    fn stepAlpha(self: *const GroupCost, samples: u32) f64 {
        return switch (self.policy.row_alpha) {
            .fast => |f| if (samples <= f.fast_steps) 1.0 / @as(f64, @floatFromInt(samples)) else f.steady_alpha,
            .bounded => |b| 1.0 / @as(f64, @floatFromInt(@min(samples +| b.prior_weight, @max(b.max_denom, 1)))),
        };
    }

    /// Minimum extra verify rows (`total_rows - n`) required by `guard_sparse_verify` to treat a
    /// verify round as dense enough to fit `row_ms` without `1 / extra_rows` jitter amplification.
    pub fn minDenseExtraRows(n: usize) usize {
        return @max(@as(usize, 2), (n * 3) / 4);
    }

    pub fn observePlain(self: *GroupCost, n: usize, ms: f64) void {
        self.observePlainWithFill(n, ms, null);
    }

    pub fn observePlainWithFill(self: *GroupCost, n: usize, ms: f64, fill_ms: ?f64) void {
        self.observePlainWithFillOptDrift(n, ms, fill_ms, true);
    }

    pub fn observePlainWithFillOptDrift(self: *GroupCost, n: usize, ms: f64, fill_ms: ?f64, apply_drift: bool) void {
        if (!std.math.isFinite(ms) or ms <= 0 or n == 0 or n > max_rows) return;
        self.plain_ms[n] = if (self.plain_ms[n] > 0) 0.8 * self.plain_ms[n] + 0.2 * ms else ms;
        self.sparse_recent_len = 0;
        self.sparse_recent_idx = 0;
        if (self.robustOutlierOn()) {
            if (fill_ms) |f_ms| if (std.math.isFinite(f_ms) and f_ms >= 0.0) {
                self.plain_fill_ms[n] = if (self.plainFillSeen(n)) 0.8 * self.plain_fill_ms[n] + 0.2 * f_ms else f_ms;
                self.markPlainFillSeen(n);
            };
            // Clear stale pre-plain verify windows so the first verify probe after a plain stretch
            // immediately reflects live post-warmup latency (still protected upward by winsorization).
            self.recent_len = 0;
            self.recent_idx = 0;
            self.wide_recent_len = 0;
            self.wide_recent_idx = 0;
        }
        if (apply_drift and self.plain_row_drift > 0) {
            // Gently decay inflated `row_ms` / `wide_row_ms` downward toward the load prior during plain
            // stretches so outlier verify batches never lock out future speculative rounds indefinitely,
            // without ever inflating a fast measured slope back up toward a pessimistic prior.
            const drift = @min(self.plain_row_drift, 1.0);
            if (self.row_ms > self.prior_row_ms) {
                self.row_ms += drift * (self.prior_row_ms - self.row_ms);
            }
            if (self.cliff_rows > 0) {
                if (self.wide_row_ms > self.prior_row_ms) {
                    self.wide_row_ms += drift * (self.prior_row_ms - self.wide_row_ms);
                }
                self.cliff_ms *= (1.0 - drift);
            }
        }
    }

    pub fn observeVerify(
        self: *GroupCost,
        n: usize,
        total_rows: usize,
        verify_only_ms: f64,
        finish_overhead_ms: f64,
        draft_ms: f64,
    ) void {
        self.observeVerifyWithFill(n, total_rows, verify_only_ms, finish_overhead_ms, draft_ms, null);
    }

    pub fn observeVerifyWithFill(
        self: *GroupCost,
        n: usize,
        total_rows: usize,
        verify_only_ms: f64,
        finish_overhead_ms: f64,
        draft_ms: f64,
        fill_ms: ?f64,
    ) void {
        if (n == 0 or n > max_rows) return;
        if (std.math.isFinite(draft_ms) and draft_ms > 0) self.draft_ms = 0.8 * self.draft_ms + 0.2 * draft_ms;
        if (std.math.isFinite(finish_overhead_ms) and finish_overhead_ms >= 0) {
            self.finish_ms = if (self.finish_ms > 0) 0.8 * self.finish_ms + 0.2 * finish_overhead_ms else finish_overhead_ms;
        }
        if (!std.math.isFinite(verify_only_ms) or verify_only_ms <= 0 or total_rows <= n) return;
        if (self.policy.require_measured_plain and self.plain_ms[n] == 0) return;
        const extra_rows = total_rows - n;
        const sparse = self.policy.guard_sparse_verify and extra_rows < minDenseExtraRows(n);
        const base_n = self.plainAt(n);
        const extra: f64 = @floatFromInt(extra_rows);
        if (sparse) {
            // Sparse verify rounds (`extra_rows < minDenseExtraRows(n)`) must never inflate `row_ms`
            // via `1 / extra` jitter amplification. When `row_ms` is inflated above `prior_row_ms`,
            // feed all non-cliff `extra_rows >= 2` sparse samples (both above and below `row_ms`) into
            // a rolling median window and recover downward toward `max(med, prior_row_ms)` only once
            // `>= 3` samples establish a median clearly below `row_ms` (`med < 0.75 * row_ms`), with
            // a capped step (`<= 0.2`) and without incrementing `row_samples`.
            if (extra_rows < 2 or self.row_ms <= self.prior_row_ms or (self.cliff_rows > 0 and n <= self.cliff_rows and total_rows > self.cliff_rows)) return;
            const raw_sample = std.math.clamp((verify_only_ms - base_n) / extra, 0.05, 80.0);
            const med = pushWindowMedian(&self.sparse_recent, &self.sparse_recent_len, &self.sparse_recent_idx, raw_sample);
            if (self.sparse_recent_len < 3 or med >= self.row_ms * 0.75) return;
            const target = @max(med, self.prior_row_ms);
            const alpha = @min(self.stepAlpha(self.row_samples +| 1), 0.2);
            self.row_ms = (1.0 - alpha) * self.row_ms + alpha * target;
            if (self.cliff_rows > 0 and self.wide_slope_samples == 0) {
                self.wide_row_ms = self.row_ms;
            }
            return;
        }
        self.sparse_recent_len = 0;
        self.sparse_recent_idx = 0;
        const adj_verify_ms = self.stripExcessFill(n, verify_only_ms, total_rows, fill_ms);

        if (self.cliff_rows > 0 and n <= self.cliff_rows and total_rows > self.cliff_rows) {
            const raw_excess = adj_verify_ms - base_n;
            const raw_avg_slope = std.math.clamp(raw_excess / extra, 0.05, 80.0);
            var excess = raw_excess;
            var avg_slope = raw_avg_slope;
            self.sparse_recent_len = 0;
            self.sparse_recent_idx = 0;
            if (self.robustOutlierOn()) {
                // Track cliff-adjusted marginal slope so varying wide batch widths (`extra`) on a real
                // hardware kernel cliff do not get falsely clipped as outliers or truncate `cliff_ms`.
                const raw_net_slope = std.math.clamp((raw_excess - self.cliff_ms) / extra, 0.05, 80.0);
                const med_slope = pushWindowMedian(&self.wide_recent, &self.wide_recent_len, &self.wide_recent_idx, raw_net_slope);
                const max_slope = self.winsorizeUp(med_slope, self.wide_row_ms);
                const max_excess = self.cliff_ms + max_slope * extra;
                if (raw_excess > max_excess) {
                    excess = max_excess;
                    avg_slope = std.math.clamp(excess / extra, 0.05, 80.0);
                }
            }
            self.wide_samples +|= 1;
            const alpha = self.stepAlpha(self.wide_samples);
            var cliff_slope = self.wide_row_ms;
            if (self.last_wide_n == n and self.last_wide_extra > 0) {
                const diff_extra: isize = @as(isize, @intCast(extra_rows)) - @as(isize, @intCast(self.last_wide_extra));
                if (@abs(diff_extra) >= 4) {
                    const raw_pair_slope = std.math.clamp(
                        (excess - self.last_wide_excess) / @as(f64, @floatFromInt(diff_extra)),
                        0.05,
                        80.0,
                    );
                    const pair_slope = self.winsorizeUp(raw_pair_slope, self.wide_row_ms);
                    self.wide_pair_samples +|= 1;
                    self.wide_slope_samples +|= 1;
                    const slope_alpha = self.stepAlpha(self.wide_slope_samples);
                    self.wide_row_ms = (1.0 - slope_alpha) * self.wide_row_ms + slope_alpha * pair_slope;
                    cliff_slope = self.wide_row_ms;
                    self.last_wide_extra = extra_rows;
                    self.last_wide_excess = excess;
                } else {
                    const eff_excess = if (extra_rows == self.last_wide_extra) blk: {
                        self.last_wide_excess = 0.7 * self.last_wide_excess + 0.3 * excess;
                        break :blk self.last_wide_excess;
                    } else excess;
                    const eff_slope = std.math.clamp(eff_excess / extra, 0.05, 80.0);
                    const res = eff_excess - self.wide_row_ms * extra;
                    const narrow_res = eff_excess - self.row_ms * extra;
                    if (eff_slope < self.wide_row_ms) {
                        self.wide_slope_samples +|= 1;
                        const slope_alpha = self.stepAlpha(self.wide_slope_samples);
                        self.wide_row_ms = (1.0 - slope_alpha) * self.wide_row_ms + slope_alpha * eff_slope;
                        cliff_slope = self.wide_row_ms;
                    } else if (self.row_samples > 0 and self.wide_row_ms < self.row_ms and eff_slope <= self.row_ms * 1.15) {
                        // On a flat curve at constant total_rows, allow EMA-smoothed wide slope to recover
                        // upward toward narrow row_ms without a knife-edge cliff_ms==0 latch.
                        self.wide_slope_samples +|= 1;
                        const slope_alpha = self.stepAlpha(self.wide_slope_samples);
                        self.wide_row_ms = (1.0 - slope_alpha) * self.wide_row_ms + slope_alpha * @min(eff_slope, self.row_ms);
                        cliff_slope = self.wide_row_ms;
                    } else if (res > 60.0 and eff_slope > self.wide_row_ms * 1.5) {
                        // Regime shift far exceeding any hardware kernel cliff invalidates stale pair slopes
                        // and re-anchors `last_wide_extra` / `last_wide_excess` to the new regime.
                        self.wide_pair_samples = 0;
                        self.last_wide_extra = extra_rows;
                        self.last_wide_excess = excess;
                        self.wide_slope_samples +|= 1;
                        const slope_alpha = self.stepAlpha(self.wide_slope_samples);
                        self.wide_row_ms = (1.0 - slope_alpha) * self.wide_row_ms + slope_alpha * eff_slope;
                        cliff_slope = eff_slope;
                    } else if (self.wide_pair_samples == 0 and (self.row_samples == 0 or narrow_res > 40.0)) {
                        // Steady constant-width wide batches running persistently above a low prior (e.g.
                        // streamed row_ms=5.0 on a flat 7.5 ms/row or SSD-bound 14 ms/row curve) must adapt
                        // wide_row_ms upward rather than freezing at the prior and inflating cliff_ms.
                        self.wide_slope_samples +|= 1;
                        const slope_alpha = self.stepAlpha(self.wide_slope_samples);
                        self.wide_row_ms = (1.0 - slope_alpha) * self.wide_row_ms + slope_alpha * eff_slope;
                        cliff_slope = eff_slope;
                    }
                }
            } else {
                self.last_wide_n = n;
                self.last_wide_extra = extra_rows;
                self.last_wide_excess = excess;
                if (avg_slope < self.wide_row_ms) {
                    self.wide_slope_samples +|= 1;
                    const slope_alpha = self.stepAlpha(self.wide_slope_samples);
                    self.wide_row_ms = (1.0 - slope_alpha) * self.wide_row_ms + slope_alpha * avg_slope;
                    cliff_slope = self.wide_row_ms;
                } else if (self.row_samples > 0 and self.wide_row_ms < self.row_ms and avg_slope <= self.row_ms * 1.15) {
                    self.wide_slope_samples +|= 1;
                    const slope_alpha = self.stepAlpha(self.wide_slope_samples);
                    self.wide_row_ms = (1.0 - slope_alpha) * self.wide_row_ms + slope_alpha * @min(avg_slope, self.row_ms);
                    cliff_slope = self.wide_row_ms;
                }
            }
            // Keep the signed residual inside the EMA before clamping at 0 so zero-mean tick jitter on a
            // flat curve cannot accumulate into a phantom positive cliff via Jensen bias.
            const raw_cliff = std.math.clamp(excess - cliff_slope * extra, -200.0, 200.0);
            self.cliff_ms = std.math.clamp((1.0 - alpha) * self.cliff_ms + alpha * raw_cliff, 0.0, 200.0);
            // Before any narrow verify round has been measured, keep linear row_ms aligned with a cheaper
            // measured wide slope or a steady flat wide curve (no cliff separated by pair_slope) so piecewise
            // allocation does not misprice narrow <= cliff_rows at a stale prior.
            if (self.row_samples == 0) {
                if (self.wide_row_ms < self.row_ms) {
                    self.row_ms = self.wide_row_ms;
                } else if (self.wide_pair_samples == 0 and self.wide_slope_samples >= 2 and self.cliff_ms < 10.0) {
                    self.row_ms = self.wide_row_ms;
                }
            }
            return;
        }

        const raw_sample = std.math.clamp((adj_verify_ms - base_n) / extra, 0.05, 80.0);
        const sample = if (self.robustOutlierOn()) blk: {
            const med = pushWindowMedian(&self.recent_rows, &self.recent_len, &self.recent_idx, raw_sample);
            break :blk self.winsorizeUp(med, self.row_ms);
        } else raw_sample;
        self.row_samples +|= 1;
        const alpha = self.stepAlpha(self.row_samples);
        self.row_ms = (1.0 - alpha) * self.row_ms + alpha * sample;
        if (self.cliff_rows > 0 and self.wide_slope_samples == 0) {
            self.wide_row_ms = self.row_ms;
        }
    }

    pub fn expectedMs(self: *const GroupCost, n: usize, total_rows: usize) f64 {
        const base = self.plainAt(n);
        const extra: f64 = @floatFromInt(total_rows -| n);
        if (self.cliff_rows > 0 and n <= self.cliff_rows and total_rows > self.cliff_rows) {
            return base + self.cliff_ms + self.wide_row_ms * extra;
        }
        return base + self.row_ms * extra;
    }

    pub fn plainAt(self: *const GroupCost, n: usize) f64 {
        if (n <= max_rows and std.math.isFinite(self.plain_ms[n]) and self.plain_ms[n] > 0) {
            return self.plain_ms[n];
        }
        // When concurrency `n` has not yet run a full-batch plain tick, anchor between the nearest measured
        // `plain_ms[k]` below and above it: interpolate when both exist, extrapolate upward from `lo_k` by
        // `row_ms`, and keep the proportional floor for a downward extrapolation from `hi_k`. Interpolating
        // keeps `plainAt` monotone across the anchor switch on flat or sub-linear curves, where a single
        // nearest anchor plus `row_ms` could price a wider batch below a narrower one.
        if (n > 0 and n <= max_rows and std.math.isFinite(self.row_ms) and self.row_ms >= 0) {
            var lo_k: ?usize = null;
            var hi_k: ?usize = null;
            for (1..max_rows + 1) |k| {
                const pk = self.plain_ms[k];
                if (!std.math.isFinite(pk) or pk <= 0) continue;
                if (k < n) {
                    if (lo_k == null or k > lo_k.?) lo_k = k;
                } else if (k > n) {
                    if (hi_k == null or k < hi_k.?) hi_k = k;
                }
            }
            if (lo_k) |lk| {
                const p_lo = self.plain_ms[lk];
                if (hi_k) |hk| {
                    const p_hi = self.plain_ms[hk];
                    const frac = (@as(f64, @floatFromInt(n)) - @as(f64, @floatFromInt(lk))) /
                        (@as(f64, @floatFromInt(hk)) - @as(f64, @floatFromInt(lk)));
                    const est = p_lo + (p_hi - p_lo) * frac;
                    if (std.math.isFinite(est) and est > 0) return est;
                } else {
                    const delta: f64 = @as(f64, @floatFromInt(n)) - @as(f64, @floatFromInt(lk));
                    const est = p_lo + delta * self.row_ms;
                    if (std.math.isFinite(est) and est > 0) return est;
                }
            } else if (hi_k) |hk| {
                const pk = self.plain_ms[hk];
                const delta: f64 = @as(f64, @floatFromInt(n)) - @as(f64, @floatFromInt(hk));
                const est = pk + delta * self.row_ms;
                const proportional = pk * (@as(f64, @floatFromInt(n)) / @as(f64, @floatFromInt(hk)));
                const floor_ms = if (std.math.isFinite(self.base_ms) and self.base_ms > 0)
                    @min(self.base_ms, proportional)
                else
                    proportional;
                const clamped = if (std.math.isFinite(est)) @max(floor_ms, est) else floor_ms;
                if (std.math.isFinite(clamped) and clamped > 0) return clamped;
            }
        }
        return self.base_ms + self.row_ms * @as(f64, @floatFromInt(n));
    }

    pub fn estimatedPlainNs(self: *const GroupCost, n: usize) u64 {
        const ms = self.plainAt(n);
        if (!std.math.isFinite(ms) or ms <= 0) return 0;
        const ns = ms * 1e6;
        if (!std.math.isFinite(ns) or ns >= @as(f64, @floatFromInt(std.math.maxInt(u64)))) return std.math.maxInt(u64);
        return @intFromFloat(ns);
    }
};

/// Deferred end-of-tick observation captured before sampling/token emit and finalized via `completePendingTick`.
pub const PendingTickObs = union(enum) {
    plain: struct {
        n: usize,
        round_draft_ms: ?f64,
        fill_ms: ?f64 = null,
        lookup_plain: bool = false,
        predraft_plain: bool = false,
        epoch_moved: bool,
    },
    verify: struct {
        n: usize,
        total_rows: usize,
        draft_ms: f64,
        verify_only_ms: f64,
        finish_overhead_ms: f64,
        fill_ms: ?f64 = null,
        pre_ns: u64,
        total_tokens: u32,
        any_forced: bool,
        lookup_only: bool = false,
        epoch_moved: bool,
    },
};

/// Initializes per-concurrency cost gates with `episode_reprice = true` and `reprobe_scale = max(1, n)`
/// so re-probe cadence scales by batch width.
pub fn initGroupGates() [max_rows + 1]spec_cost_gate.EpisodeGate {
    var gates: [max_rows + 1]spec_cost_gate.EpisodeGate = @splat(spec_cost_gate.EpisodeGate.init(.{ .episode_reprice = true }));
    for (&gates, 0..) |*g, n| {
        g.reprobe_scale = @max(@as(u32, 1), @as(u32, @intCast(n)));
    }
    return gates;
}

/// Identity-prior confidence calibration matching `drafter_rows.identityCalibration`: 30 pseudo-counts per bin
/// prevent 1-2 early misses from pushing calibrated confidence below the gain cutoff and starving recovery.
pub fn identityCalibration() dflash_policy.Calibration {
    return .{ .identity_prior = true, .seen = @splat(30) };
}

/// Online empirical per-token acceptance tracker for grouped prompt-lookup copy drafts, using
/// decayed censored trials (`min(accepted + 1, verified_drafts)`) completely isolated from
/// DSpark's `calib` confidence curve.
pub const CopyAcceptTracker = struct {
    pub const prior_prob: f32 = 0.92;
    pub const strong_bonus: f32 = 0.04;
    pub const min_prob: f32 = 0.25;
    pub const max_prob: f32 = 0.98;
    const prior_weight: f32 = 8.0;
    const decay: f32 = 0.90;

    hits: f32 = prior_prob * prior_weight,
    trials: f32 = prior_weight,

    /// Calibrated per-token acceptance probability for a copied span (`strong` lifts `suffix >= STRONG_SUFFIX`).
    pub fn probability(self: *const CopyAcceptTracker, strong: bool) f32 {
        const base = if (self.trials > 0 and std.math.isFinite(self.hits) and std.math.isFinite(self.trials))
            std.math.clamp(self.hits / self.trials, min_prob, max_prob)
        else
            prior_prob;
        return if (strong) @min(max_prob, base + strong_bonus) else base;
    }

    /// Updates empirical copy acceptance from `verified_drafts` copy drafts of which `accepted` landed.
    pub fn observe(self: *CopyAcceptTracker, verified_drafts: usize, accepted: u32) void {
        if (verified_drafts == 0) return;
        const acc = @min(@as(usize, accepted), verified_drafts);
        const t = @min(acc + 1, verified_drafts);
        self.hits = self.hits * decay + @as(f32, @floatFromInt(acc));
        self.trials = self.trials * decay + @as(f32, @floatFromInt(t));
    }
};

/// Result of a grouped prompt-lookup copy probe (`probeGroupCopy` or `probeGroupCopyExtend`).
pub const GroupCopyResult = struct {
    len: usize = 0,
    strong: bool = false,
};

/// Bounds and policy inputs for probing a slot's `mtp_lookup.Index` before grouped stage drafting.
pub const GroupCopyOpts = struct {
    /// Widest verify row count allowed for a single copy slot on this load
    /// (e.g., `min(ring_slack, exactVerifyRows, groupVerifyMax_if_planned, drafter_copy_rows)`).
    verify_rows_cap: usize,
    /// Remaining completion token budget (`max_tokens - completion_tokens`).
    rem_tokens: usize,
    /// Joined row capacity `cap` and active batch slot count `n`.
    cap: usize,
    n: usize,
    /// DSpark stage block drafts (`stage_max_d`) for this slot.
    stage_max_d: usize,
    /// Minimum drafts required by slot policy (`min_rows -| 1`, >= 1).
    min_d: usize,
    /// Narrow copy draft threshold (`copy_narrow`, e.g. `route_spec_rows - 1`).
    copy_narrow: usize,
    /// Maximum drafts that fit in `out_drafts` (`drafter_rows.max_drafts`).
    max_drafts_cap: usize,
    /// True when the grouped cost gate is in `.plain` cooldown (no stage drafter running on this tick).
    copy_only: bool = false,
};

/// Remaining DSpark draft-token budget across `n_dspark` stage-drafting slots when `copy_draft_lens.len`
/// sibling slots in the same `n`-slot tick are already satisfied by free context copy inside `cap` total rows.
/// Reduces identically to `groupDraftCap(cap, n, n_dspark)` when `copy_draft_lens.len == 0`.
pub fn dsparkDraftCapWithCopy(cap: usize, n: usize, n_dspark: usize, copy_draft_lens: []const usize) usize {
    const avail = cap -| n;
    if (avail == 0 or n_dspark == 0) return 0;
    if (copy_draft_lens.len == 0) return @min(cap, @max(n_dspark, avail));
    const n_total = n_dspark + copy_draft_lens.len;
    const fair_share = @max(@as(usize, 1), avail / n_total);
    var copy_reserved: usize = 0;
    for (copy_draft_lens) |cl| copy_reserved += @min(cl, fair_share);
    return @min(cap, @max(n_dspark, avail -| copy_reserved));
}

/// Probes `idx` for a verified context-copy continuation after `t1` suitable for grouped speculation,
/// writing copied draft tokens into `out_drafts` and honoring `CopyBackoff`, `copy_narrow`, and verify ceilings.
pub fn probeGroupCopy(
    idx: *const mtp_lookup.Index,
    t1: u32,
    backoff: *mtp_lookup.CopyBackoff,
    opts: GroupCopyOpts,
    out_drafts: []u32,
) GroupCopyResult {
    const copy_cap = @min(
        @min(out_drafts.len, opts.max_drafts_cap),
        @min(opts.rem_tokens -| 1, @min(opts.verify_rows_cap -| 1, opts.cap -| opts.n)),
    );
    if (copy_cap == 0) return .{};
    const min_copy: usize = if (opts.copy_only)
        @max(@min(copy_cap, 2), opts.min_d)
    else
        @max(@min(opts.stage_max_d, 3), opts.min_d);
    if (min_copy == 0 or copy_cap < min_copy) return .{};

    const match = idx.matchBest(t1, @intCast(copy_cap)) orelse return .{};
    const available = idx.copyAvailable(t1, match, min_copy - 1);
    if (available < min_copy) return .{};

    const strong = match.suffix >= mtp_lookup.STRONG_SUFFIX;
    const width_cap = if (strong) copy_cap else @min(copy_cap, opts.copy_narrow);
    const n_copy = @min(available, backoff.width(width_cap, opts.copy_narrow));
    const min_accept = @max(opts.min_d, @min(min_copy, 2));
    if (n_copy < min_accept or !backoff.take()) return .{};

    @memcpy(out_drafts[0..n_copy], match.draft[0..n_copy]);
    return .{ .len = n_copy, .strong = strong };
}

/// Attempts to extend a stage-drafted block `tail_ids` (`[t1, drafts...]`) with free context-copied tokens
/// when `verify_rows_cap` and `cap -| n` have headroom past `tail_ids.len`.
pub fn probeGroupCopyExtend(
    idx: *const mtp_lookup.Index,
    tail_ids: []const u32,
    block: usize,
    verify_rows_cap: usize,
    rem_tokens: usize,
    cap: usize,
    n: usize,
    max_drafts_cap: usize,
    out_extra: []u32,
) GroupCopyResult {
    const rows = tail_ids.len;
    if (rows < mtp_lookup.NGRAM or out_extra.len == 0) return .{};
    const max_total_rows = @min(
        @min(max_drafts_cap + 1, rem_tokens),
        @min(verify_rows_cap, (cap -| n) + 1),
    );
    if (max_total_rows <= rows) return .{};
    const extra = @min(@min(max_total_rows - rows, rows - 1), out_extra.len);
    if (extra == 0) return .{};

    const match = idx.matchTail(tail_ids, @intCast(extra)) orelse return .{};
    const min_suffix: u32 = if (rows - 1 >= block and rows > mtp_lookup.NGRAM)
        @intCast(rows - 1)
    else
        @max(@as(u32, @intCast(rows - 1)), mtp_lookup.MIN_SUFFIX);
    if (match.suffix < min_suffix or match.draft.len == 0) return .{};

    @memcpy(out_extra[0..match.draft.len], match.draft);
    return .{ .len = match.draft.len, .strong = match.suffix >= mtp_lookup.STRONG_SUFFIX };
}

/// Per-model grouped-speculation scheduler state: per-concurrency cost gates (carrying batch signature
/// and `.plain` episode reprice state), online row-cost model, confidence calibration, empirical copy
/// acceptance tracker, round-robin draft tie-breaker, first-engagement log flags, and deferred post-sample
/// tick observation.
pub const GroupSchedState = struct {
    /// Anti-starvation probe cadence when marginal-gain pruning collapses every slot to 1 row.
    /// Matches `EpisodeGate.window_rounds` so a transient `row_ms` spike is re-probed before a 2-strike `.plain` lockout.
    pub const plain_gain_probe_interval: u32 = 8;
    /// Concise `plain_gain` probe cadence on streamed outlier-protected loads (2 shielded ticks + tick-3 probe,
    /// avoiding `7 * 5.4 = 37.8 ms` of wasted drafting per probe cycle).
    pub const streamed_plain_gain_probe_interval: u32 = 3;
    /// Per-slot calibration noise margin for streamed pre-draft slot gating (`prior < q_min * 0.85`).
    pub const predraft_slot_margin: f64 = 0.85;
    /// Batch-level `draft_ms` margin for streamed pre-draft batch gating.
    pub const predraft_draft_margin: f64 = 0.85;
    /// Periodic exploration cadence during streamed pre-draft skipping so recovering slots re-enter speculation.
    pub const predraft_probe_interval: u32 = 10;
    /// Minimum calibrated first-draft probability worth probing during a `plain_gain` streak.
    pub const plain_gain_probe_min_prob: f32 = 0.35;

    inited: bool = false,
    gates: [max_rows + 1]spec_cost_gate.EpisodeGate = initGroupGates(),
    cost: GroupCost = .{},
    calib: dflash_policy.Calibration = identityCalibration(),
    copy_accept: CopyAcceptTracker = .{},
    draft_rr: usize = 0,
    plain_gain_streak: u32 = 0,
    plain_gain_probed: bool = false,
    plain_gain_probe_lost: bool = false,
    /// Consecutive streamed ticks where pre-draft batch gating skipped `dsv41DraftBatch`.
    predraft_skip_streak: u32 = 0,
    /// True on a streamed tick where periodic pre-draft exploration forced drafting despite low priors.
    predraft_probed: bool = false,
    /// Tick counter driving periodic per-slot exploration inside mixed streamed batches.
    predraft_slot_probe_ticks: u32 = 0,
    /// Per-tick transient flag: true when current tick's draft scope was zero-draft all-copy.
    tick_all_copy: bool = false,
    /// Per-tick transient flag: true when streamed pre-draft batch gating skipped drafting on this tick.
    tick_predraft_skip: bool = false,
    rows_logged: bool = false,
    group_logged: bool = false,
    pending_tick_obs: ?PendingTickObs = null,

    /// Idempotently initializes this model's grouped scheduler state for `policy` and `resident`.
    pub fn ensure(self: *GroupSchedState, policy: CostPolicy, resident: bool) void {
        if (self.inited) return;
        self.inited = true;
        self.gates = initGroupGates();
        self.cost = GroupCost.forLoad(policy, resident);
        self.calib = identityCalibration();
        self.copy_accept = .{};
        self.draft_rr = 0;
        self.plain_gain_streak = 0;
        self.plain_gain_probed = false;
        self.plain_gain_probe_lost = false;
        self.predraft_skip_streak = 0;
        self.predraft_probed = false;
        self.predraft_slot_probe_ticks = 0;
        self.tick_all_copy = false;
        self.tick_predraft_skip = false;
        self.rows_logged = false;
        self.group_logged = false;
        self.pending_tick_obs = null;
    }

    pub fn resetPlainGain(self: *GroupSchedState) void {
        self.plain_gain_streak = 0;
        self.plain_gain_probed = false;
        self.plain_gain_probe_lost = false;
    }

    pub fn resetPredraftGate(self: *GroupSchedState) void {
        self.predraft_skip_streak = 0;
        self.predraft_probed = false;
        self.predraft_slot_probe_ticks = 0;
    }

    pub fn plainGainProbeInterval(self: *const GroupSchedState) u32 {
        return if (self.cost.stream_mode and self.cost.robustOutlierOn())
            streamed_plain_gain_probe_interval
        else
            plain_gain_probe_interval;
    }

    /// True when streamed pre-draft slot/batch gating is armed (`stream_mode`, `n >= 2`, and both plain and
    /// verify costs have been measured). Always false on full-resident models.
    pub fn predraftGatingReady(self: *const GroupSchedState, n: usize) bool {
        return self.cost.stream_mode and n >= 2 and self.cost.plainReady(n) and self.cost.verifyReady();
    }

    /// Evaluates streamed pre-draft batch gating before invoking the stage drafter: returns `true` to skip
    /// drafting and run a fast pure plain tick (`0 ms` draft waste), while firing one periodic probe every
    /// `predraft_probe_interval` skipped ticks so recovering workloads never stall in plain mode.
    /// Always returns `false` on full-resident loads, forced ticks, or cold-start unmeasured loads.
    pub fn shouldSkipPredraftBatch(
        self: *GroupSchedState,
        n: usize,
        cap: usize,
        priors: []const f32,
        max_d: []const usize,
        any_forced: bool,
    ) bool {
        if (any_forced or !self.predraftGatingReady(n)) {
            self.predraft_skip_streak = 0;
            self.predraft_probed = false;
            return false;
        }
        if (predraftBatchProfitable(&self.cost, n, cap, priors, max_d, predraft_draft_margin)) {
            self.predraft_skip_streak = 0;
            self.predraft_probed = false;
            return false;
        }
        // When `EpisodeGate` just exited `.plain` cooldown into a fresh retrial (`trial and window == 0`),
        // slot priors are stale from before cooldown: probe immediately on tick 1 instead of double-locking out.
        if (self.gates[n].trial and self.gates[n].window == 0) {
            self.predraft_skip_streak = 0;
            self.predraft_probed = true;
            return false;
        }
        self.predraft_skip_streak +|= 1;
        if (self.predraft_skip_streak >= predraft_probe_interval) {
            self.predraft_skip_streak = 0;
            self.predraft_probed = true;
            return false;
        }
        self.predraft_probed = false;
        return true;
    }

    /// Per-slot minimum acceptance prior for streamed pre-draft width allocation (`q_min * 0.85`), returning
    /// `0.0` on full-resident loads, forced ticks, cold-start loads, and periodic exploration ticks so suppressed
    /// slots re-enter speculation when their context improves.
    pub fn predraftSlotMinPrior(self: *GroupSchedState, n: usize, any_forced: bool) f64 {
        if (any_forced or !self.predraftGatingReady(n) or self.predraft_probed) return 0.0;
        self.predraft_slot_probe_ticks +%= 1;
        if ((self.predraft_slot_probe_ticks % predraft_probe_interval) == 0) return 0.0;
        return self.cost.minRowAcceptProb(n) * predraft_slot_margin;
    }

    /// Anti-starvation guard for `plain_gain` streaks: when marginal-gain pruning collapses every slot to 1 row
    /// despite at least one eligible draft with `prob >= plain_gain_probe_min_prob`, promotes up to
    /// `target_extra = min(avail, max(2, (n * 3 + 3) / 4))` extra verify rows across the highest-confidence
    /// slots once every `plain_gain_probe_interval` consecutive pruned ticks so the probe BOTH satisfies
    /// `guard_sparse_verify` (re-measuring real `row_ms`) AND amortizes `draft_ms` while feeding `calib`.
    pub fn maybeProbePlainGain(
        self: *GroupSchedState,
        n: usize,
        cap: usize,
        max_rows_slot: []const usize,
        prob_slices: []const []const f32,
        final_rows: []usize,
    ) bool {
        if (n == 0 or n > max_rows) return false;
        var total_rows: usize = 0;
        for (final_rows[0..n]) |w| total_rows += w;
        const avail = cap -| total_rows;
        if (avail == 0) {
            self.plain_gain_streak = 0;
            return false;
        }

        var has_candidate = false;
        for (0..n) |i| {
            if (final_rows[i] == 0 or final_rows[i] >= max_rows_slot[i]) continue;
            const next_j = final_rows[i] - 1;
            if (next_j >= prob_slices[i].len) continue;
            if (unitProbF32(prob_slices[i][next_j]) >= plain_gain_probe_min_prob) {
                has_candidate = true;
                break;
            }
        }
        if (!has_candidate) {
            self.plain_gain_streak = 0;
            return false;
        }
        self.plain_gain_streak +|= 1;
        if (self.plain_gain_streak < self.plainGainProbeInterval()) return false;
        self.plain_gain_streak = 0;

        const target_extra = @min(avail, @max(@as(usize, 2), (n * 3 + 3) / 4));
        var surv: [max_rows]f64 = @splat(1.0);
        for (0..n) |i| {
            for (0..final_rows[i] -| 1) |j| {
                const pj: f64 = if (j < prob_slices[i].len) unitProb(@floatCast(prob_slices[i][j])) else 0.0;
                surv[i] *= pj;
            }
        }
        var added: usize = 0;
        while (added < target_extra) {
            var best_i: ?usize = null;
            var best_q: f64 = 0.0;
            for (0..n) |k| {
                const i = ((self.draft_rr % n) + k) % n;
                if (final_rows[i] == 0 or final_rows[i] >= max_rows_slot[i]) continue;
                const next_j = final_rows[i] - 1;
                if (next_j >= prob_slices[i].len) continue;
                const q = surv[i] * unitProb(@floatCast(prob_slices[i][next_j]));
                if (q > best_q) {
                    best_q = q;
                    best_i = i;
                }
            }
            const bi = best_i orelse break;
            if (best_q < @as(f64, plain_gain_probe_min_prob)) break;
            surv[bi] = best_q;
            final_rows[bi] += 1;
            added += 1;
        }
        if (added > 0) self.plain_gain_probed = true;
        return added > 0;
    }

    /// When a new set of requests enters concurrency `n`, clears any stale `.plain` cooldown inherited from an
    /// earlier low-acceptance batch while keeping the calibrated `serial_ms` baseline.
    pub fn resetGateOnBatchChange(self: *GroupSchedState, n: usize, sig: u64) void {
        if (n == 0 or n > max_rows) return;
        const batch_changed = sig != self.gates[n].batch_sig;
        const was_plain = self.gates[n].mode == .plain;
        self.gates[n].resetOnBatchChange(sig);
        if (was_plain and self.gates[n].mode != .plain) self.resetPlainGain();
        if (batch_changed) self.resetPredraftGate();
    }

    /// True when `gates[n]` is in `.plain` cooldown past its 3-tick `episode_reprice` window (`3 * n` plain tokens),
    /// so free copy-only probing may run without disrupting `.probe` or `.plain` ticks 1..3 repricing.
    pub fn copyOnlyAllowedDuringPlain(self: *const GroupSchedState, n: usize) bool {
        if (n == 0 or n > max_rows) return false;
        return self.gates[n].mode == .plain and self.gates[n].plain_tokens >= 3 *| @as(u32, @intCast(n));
    }

    /// Feeds one verified grouped tick into `cost` and `gates[n]`. Skips both when `epoch_moved`, and guards
    /// `gates[n].observeRound` on `!any_forced`, `total_tokens > 0`, and finite non-negative timings with positive total
    /// so zero-token or non-finite rounds never corrupt the gate (`guard_sparse_verify` remains scoped to `cost.row_ms`).
    pub fn observeVerify(
        self: *GroupSchedState,
        n: usize,
        total_rows: usize,
        draft_ms: f64,
        verify_only_ms: f64,
        finish_overhead_ms: f64,
        total_tokens: u32,
        any_forced: bool,
        epoch_moved: bool,
    ) void {
        self.observeVerifyWithLookup(n, total_rows, draft_ms, verify_only_ms, finish_overhead_ms, total_tokens, any_forced, false, epoch_moved);
    }

    /// Like `observeVerify`, with `lookup_only` distinguishing zero-draft context-copy ticks (`all_copy` or
    /// `copy_only_gate`): updates `cost.row_ms` / `finish_ms` and advances gate clocks via `gates[n].observeLookup`
    /// (so `.plain` cooldowns still count down to `.rounds` and `.rounds` `since_probe` advances) without distorting
    /// DSpark's `EpisodeGate.ms` / `tokens` / `window` or `cost.draft_ms`.
    pub fn observeVerifyWithLookup(
        self: *GroupSchedState,
        n: usize,
        total_rows: usize,
        draft_ms: f64,
        verify_only_ms: f64,
        finish_overhead_ms: f64,
        total_tokens: u32,
        any_forced: bool,
        lookup_only: bool,
        epoch_moved: bool,
    ) void {
        self.observeVerifyWithLookupFill(n, total_rows, draft_ms, verify_only_ms, finish_overhead_ms, null, total_tokens, any_forced, lookup_only, epoch_moved);
    }

    /// Like `observeVerifyWithLookup`, also forwarding optional streamed SSD `fill_ms` telemetry to
    /// `GroupCost.observeVerifyWithFill` so transient cold-miss fill bursts do not inflate `cost.row_ms`,
    /// while `EpisodeGate` continues to observe full end-to-end wall latency.
    pub fn observeVerifyWithLookupFill(
        self: *GroupSchedState,
        n: usize,
        total_rows: usize,
        draft_ms: f64,
        verify_only_ms: f64,
        finish_overhead_ms: f64,
        fill_ms: ?f64,
        total_tokens: u32,
        any_forced: bool,
        lookup_only: bool,
        epoch_moved: bool,
    ) void {
        const was_probe = self.plain_gain_probed;
        self.plain_gain_probed = false;
        self.predraft_probed = false;
        if (epoch_moved or n == 0 or n > max_rows) return;
        const prev_row_ms = self.cost.row_ms;
        const plain_ready = !self.cost.policy.require_measured_plain or self.cost.plain_ms[n] > 0;
        self.cost.observeVerifyWithFill(n, total_rows, verify_only_ms, finish_overhead_ms, draft_ms, fill_ms);
        if (!lookup_only) self.predraft_skip_streak = 0;
        if (!was_probe) {
            self.plain_gain_streak = 0;
            self.plain_gain_probe_lost = false;
        } else if (self.cost.row_ms < prev_row_ms - 1e-6) {
            self.plain_gain_probe_lost = false;
        }
        if (!any_forced and total_tokens > 0) {
            if (lookup_only) {
                self.gates[n].observeLookup(total_tokens);
                return;
            }
            const round_ms = draft_ms + verify_only_ms + finish_overhead_ms;
            if (std.math.isFinite(draft_ms) and draft_ms >= 0 and
                std.math.isFinite(verify_only_ms) and verify_only_ms >= 0 and
                std.math.isFinite(finish_overhead_ms) and finish_overhead_ms >= 0 and
                std.math.isFinite(round_ms) and round_ms > 0)
            {
                const gate = &self.gates[n];
                const lost = if (gate.serial_ms) |serial|
                    spec_cost_gate.Profitability.msPerTokLoses(round_ms, @floatFromInt(total_tokens), serial, gate.cfg.margin)
                else
                    false;
                gate.observeRound(round_ms, total_tokens);
                if (gate.mode == .plain) {
                    self.resetPlainGain();
                    self.resetPredraftGate();
                } else if (was_probe) {
                    if (lost and plain_ready and self.cost.row_ms >= prev_row_ms - 1e-6) {
                        self.plain_gain_probe_lost = true;
                    } else if (!lost or self.cost.row_ms < prev_row_ms - 1e-6) {
                        self.plain_gain_probe_lost = false;
                    }
                }
            }
        }
    }

    /// Feeds a post-draft plain fallback from a zero-draft copy tick (`all_copy` in `.rounds`) into `cost`
    /// and advances gate clocks via `observeLookup`, preserving `plain_gain_streak` so tick-8
    /// `maybeProbePlainGain` can fire and recover from a transient `row_ms` spike.
    pub fn observePlainLookupWithFill(self: *GroupSchedState, n: usize, ms: f64, fill_ms: ?f64, epoch_moved: bool) void {
        self.predraft_probed = false;
        if (epoch_moved or n == 0 or n > max_rows) return;
        if (!std.math.isFinite(ms) or ms <= 0) return;
        self.cost.observePlainWithFill(n, ms, fill_ms);
        self.gates[n].observeLookup(@intCast(n));
    }

    /// Feeds one streamed pre-draft-skipped plain tick (`0 ms` draft spent) into `cost` (updating `plain_ms[n]`
    /// and `plain_fill_ms[n]`, while only applying `plain_row_drift` when `q_min > 0.85` lockout territory so
    /// low-prior prose stretches never erode a genuinely learned streamed `row_ms`) and preserves `predraft_skip_streak`
    /// so periodic exploration probes fire on schedule.
    pub fn observePlainPredraft(self: *GroupSchedState, n: usize, ms: f64, fill_ms: ?f64, epoch_moved: bool) void {
        self.predraft_probed = false;
        if (epoch_moved or n == 0 or n > max_rows) return;
        if (!std.math.isFinite(ms) or ms <= 0) return;
        const allow_drift = self.cost.minRowAcceptProb(n) > 0.85;
        self.cost.observePlainWithFillOptDrift(n, ms, fill_ms, allow_drift);
        self.gates[n].reprice_first = 0;
        self.gates[n].since_probe +|= @intCast(n);
    }

    /// Feeds one plain joined tick into `cost` and `gates[n]`: counts `n` emitted tokens via `observePlainBatch`
    /// and cleanly reprices stale `serial_ms` across ticks 2 and 3 of each `.plain` episode.
    pub fn observePlain(
        self: *GroupSchedState,
        n: usize,
        ms: f64,
        round_draft_ms: ?f64,
        epoch_moved: bool,
    ) void {
        self.observePlainWithFill(n, ms, null, round_draft_ms, epoch_moved);
    }

    pub fn observePlainWithFill(
        self: *GroupSchedState,
        n: usize,
        ms: f64,
        fill_ms: ?f64,
        round_draft_ms: ?f64,
        epoch_moved: bool,
    ) void {
        const was_predraft_probe = self.predraft_probed;
        self.predraft_probed = false;
        if (epoch_moved or n == 0 or n > max_rows) return;
        if (!std.math.isFinite(ms) or ms <= 0) return;
        self.cost.observePlainWithFill(n, ms, fill_ms);
        const gate = &self.gates[n];
        if (round_draft_ms) |draft_ms| {
            gate.reprice_first = 0;
            // While waiting for `maybeProbePlainGain` to re-probe stale `row_ms` (or on a fresh `.plain`
            // recovery `trial` before any probe has confirmed the slowdown), shield `EpisodeGate` from
            // 0-draft `plain_gain` ticks so they cannot trip `.plain` or poison the trial EMA early.
            // Pre-draft exploration probes bypass shielding so confirmed low-acceptance batches enter `.plain`.
            const shield_probe = !was_predraft_probe and self.plain_gain_streak > 0 and
                (!self.plain_gain_probe_lost or (gate.trial and gate.window == 0));
            if (!shield_probe) {
                const round_ms = draft_ms + ms;
                if (std.math.isFinite(draft_ms) and draft_ms >= 0 and std.math.isFinite(round_ms) and round_ms > 0) {
                    gate.observeRound(round_ms, @intCast(n));
                    if (gate.mode == .plain) {
                        self.resetPlainGain();
                        self.resetPredraftGate();
                    }
                }
            }
        } else {
            self.resetPlainGain();
            self.resetPredraftGate();
            const per_tok = ms / @as(f64, @floatFromInt(n));
            gate.observePlainBatch(per_tok, @intCast(n));
        }
    }

    /// Finalizes any deferred tick observation once sampling and token emission complete (`tick_ns` is whole-tick wall ns).
    pub fn completePendingTick(self: *GroupSchedState, tick_ns: u64) void {
        const obs = self.pending_tick_obs orelse return;
        self.pending_tick_obs = null;
        switch (obs) {
            .plain => |p| {
                if (tick_ns == 0) {
                    self.plain_gain_probed = false;
                    self.predraft_probed = false;
                    return;
                }
                const ms_total: f64 = @as(f64, @floatFromInt(tick_ns)) / 1e6;
                if (p.lookup_plain) {
                    self.observePlainLookupWithFill(p.n, ms_total, p.fill_ms, p.epoch_moved);
                    return;
                }
                if (p.predraft_plain) {
                    self.observePlainPredraft(p.n, ms_total, p.fill_ms, p.epoch_moved);
                    return;
                }
                if (p.round_draft_ms) |d| {
                    if (!std.math.isFinite(d) or d < 0) {
                        self.plain_gain_probed = false;
                        self.predraft_probed = false;
                        return;
                    }
                }
                const plain_only_ms: f64 = if (p.round_draft_ms) |d| @max(0.1, ms_total - d) else ms_total;
                self.observePlainWithFill(p.n, plain_only_ms, p.fill_ms, p.round_draft_ms, p.epoch_moved);
            },
            .verify => |v| {
                const post_ms: f64 = @max(0.0, @as(f64, @floatFromInt(tick_ns -| v.pre_ns)) / 1e6);
                self.observeVerifyWithLookupFill(v.n, v.total_rows, v.draft_ms, v.verify_only_ms, v.finish_overhead_ms + post_ms, v.fill_ms, v.total_tokens, v.any_forced, v.lookup_only, v.epoch_moved);
            },
        }
    }

    pub fn estimatedPlainNs(self: *const GroupSchedState, n: usize) u64 {
        return self.cost.estimatedPlainNs(n);
    }
};

const fast_test_policy: CostPolicy = .{
    .resident = .{ .base_ms = 12.5, .row_ms = 3.8, .draft_ms = 4.0 },
    .streamed = .{ .base_ms = 35.0, .row_ms = 14.0, .draft_ms = 5.0 },
    .plain_row_drift = 0.0,
    .require_measured_plain = false,
    .guard_sparse_verify = false,
    .row_alpha = .{ .fast = .{ .fast_steps = 4, .steady_alpha = 0.15 } },
};

const bounded_test_policy: CostPolicy = .{
    .resident = .{ .base_ms = 12.4, .row_ms = 2.5, .draft_ms = 4.5 },
    .streamed = .{ .base_ms = 35.0, .row_ms = 14.0, .draft_ms = 5.0 },
    .plain_row_drift = 0.02,
    .require_measured_plain = true,
    .guard_sparse_verify = true,
    .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
};

test "group spec policy: allocateGroupWidths concentrates verify rows on high-confidence slots and prunes low-confidence slots to 1" {
    // N=4 mixed: high-confidence slots get 4 rows, low-confidence slots prune to 1.
    const code4 = [_]f32{ 0.95, 0.93, 0.92 };
    const prose4 = [_]f32{ 0.15, 0.10, 0.10 };
    var out4: [4]usize = undefined;
    allocateGroupWidths(4, 16, 33.5, 4.65, &.{ 1, 1, 1, 1 }, &.{ 4, 4, 4, 4 }, &.{ &code4, &prose4, &code4, &prose4 }, &out4);
    try std.testing.expectEqualSlices(usize, &.{ 4, 1, 4, 1 }, &out4);
    allocateGroupWidths(4, 16, 33.5, 4.65, &.{ 1, 1, 1, 1 }, &.{ 4, 4, 4, 4 }, &.{ &prose4, &prose4, &prose4, &prose4 }, &out4);
    try std.testing.expectEqualSlices(usize, &.{ 1, 1, 1, 1 }, &out4);

    // N=8 mixed (4 high @ 0.92,0.88 + 4 low @ 0.40,0.30), cap=16, base_ms=48, row_ms=3.8.
    const code = [_]f32{ 0.92, 0.88 };
    const prose = [_]f32{ 0.40, 0.30 };
    const mins: [8]usize = @splat(1);
    const maxs: [8]usize = @splat(3);
    const probs = [_][]const f32{ &code, &code, &code, &code, &prose, &prose, &prose, &prose };
    var out: [8]usize = undefined;
    allocateGroupWidths(8, 16, 48.0, 3.8, &mins, &maxs, &probs, &out);
    try std.testing.expectEqual([8]usize{ 3, 3, 3, 3, 1, 1, 1, 1 }, out);

    // All low confidence at N=8 -> every slot prunes to 1 row.
    const low_probs: [8][]const f32 = @splat(&prose);
    allocateGroupWidths(8, 16, 48.0, 3.8, &mins, &maxs, &low_probs, &out);
    try std.testing.expectEqual([8]usize{ 1, 1, 1, 1, 1, 1, 1, 1 }, out);

    // N=2 (1 high + 1 medium), cap=16, base_ms=23, row_ms=3.8.
    const c5 = [_]f32{ 0.95, 0.90, 0.85, 0.70, 0.45 };
    const p5 = [_]f32{ 0.65, 0.50, 0.35, 0.25, 0.20 };
    var out2: [2]usize = undefined;
    allocateGroupWidths(2, 16, 23.0, 3.8, &.{ 1, 1 }, &.{ 6, 6 }, &.{ &c5, &p5 }, &out2);
    try std.testing.expect(out2[0] >= 4 and out2[0] <= 5);
    try std.testing.expectEqual(@as(usize, 2), out2[1]);

    // Over-budget min_rows never exceeds cap and leaves every slot at least 1 row.
    const big_mins: [8]usize = @splat(4);
    const big_maxs: [8]usize = @splat(4);
    allocateGroupWidths(8, 16, 48.0, 3.8, &big_mins, &big_maxs, &low_probs, &out);
    var sum_out: usize = 0;
    for (out) |w| {
        try std.testing.expect(w >= 1);
        sum_out += w;
    }
    try std.testing.expect(sum_out <= 16);
}

test "group spec policy: allocateGroupWidths treats NaN probabilities as 0 and rejects non-finite row_ms" {
    const nan = std.math.nan(f32);
    const nan_p = [_]f32{ nan, nan, nan };
    const code = [_]f32{ 0.96, 0.94, 0.92 };
    var out: [2]usize = undefined;
    allocateGroupWidths(2, 16, 33.5, 4.65, &.{ 1, 1 }, &.{ 4, 4 }, &.{ &nan_p, &code }, &out);
    try std.testing.expectEqual([2]usize{ 1, 4 }, out);

    // Non-positive or NaN row_ms keeps min_rows without unbounded greedy expansion.
    allocateGroupWidths(2, 16, 33.5, std.math.nan(f64), &.{ 1, 1 }, &.{ 4, 4 }, &.{ &code, &code }, &out);
    try std.testing.expectEqual([2]usize{ 1, 1 }, out);
    allocateGroupWidths(2, 16, 33.5, 0.0, &.{ 1, 1 }, &.{ 4, 4 }, &.{ &code, &code }, &out);
    try std.testing.expectEqual([2]usize{ 1, 1 }, out);
    allocateGroupWidths(2, 16, 33.5, -1.0, &.{ 1, 1 }, &.{ 4, 4 }, &.{ &code, &code }, &out);
    try std.testing.expectEqual([2]usize{ 1, 1 }, out);

    // unitProb / unitProbF32 clamp finite values and map NaN/Inf to 0.
    try std.testing.expectEqual(@as(f64, 0.0), unitProb(std.math.nan(f64)));
    try std.testing.expectEqual(@as(f64, 0.0), unitProb(std.math.inf(f64)));
    try std.testing.expectEqual(@as(f64, 1.0), unitProb(1.5));
    try std.testing.expectEqual(@as(f64, 0.0), unitProb(-0.5));
    try std.testing.expectEqual(@as(f32, 0.0), unitProbF32(sigmoidF32(nan)));
}

test "group spec policy: allocateGroupWidthsWithCensus distinguishes cap-refused drafts from gain-pruned slots at N=8, cap=16" {
    const super_code = [_]f32{ 0.96, 0.94, 0.92 };
    const med_code = [_]f32{ 0.82, 0.40 };
    const prose = [_]f32{ 0.40, 0.30 };
    const mins: [8]usize = @splat(1);
    const maxs = [8]usize{ 4, 4, 4, 4, 3, 3, 3, 3 };
    const probs = [_][]const f32{ &super_code, &super_code, &super_code, &super_code, &med_code, &med_code, &prose, &prose };
    const q3 = @as(f64, @floatCast(super_code[0])) * @as(f64, @floatCast(super_code[1])) * @as(f64, @floatCast(super_code[2]));

    for ([_]f64{ 3.2, 3.8 }) |row_ms| {
        var out: [8]usize = undefined;
        var census: AllocCensus = .{};
        allocateGroupWidthsWithCensus(8, 16, 48.0, row_ms, &mins, &maxs, &probs, &out, &census);

        try std.testing.expectEqual([8]usize{ 3, 3, 3, 3, 1, 1, 1, 1 }, out);
        for (0..4) |i| {
            try std.testing.expect(!census.cap_blocked_first_draft[i]);
            try std.testing.expectEqual(@as(u32, 1), census.refused_drafts[i]);
            try std.testing.expectApproxEqAbs(q3, census.refused_exp_tok[i], 1e-6);
        }
        for (4..6) |i| {
            try std.testing.expect(census.cap_blocked_first_draft[i]);
            try std.testing.expectEqual(@as(u32, 1), census.refused_drafts[i]);
            try std.testing.expectApproxEqAbs(@as(f64, @floatCast(med_code[0])), census.refused_exp_tok[i], 1e-6);
        }
        for (6..8) |i| {
            try std.testing.expect(!census.cap_blocked_first_draft[i]);
            try std.testing.expectEqual(@as(u32, 0), census.refused_drafts[i]);
            try std.testing.expectEqual(@as(f64, 0.0), census.refused_exp_tok[i]);
        }
    }
}

test "group spec policy: GroupCost fast-convergence policy preserves resident/streamed priors and alpha schedule" {
    var resident = GroupCost.forLoad(fast_test_policy, true);
    const streamed = GroupCost.forLoad(fast_test_policy, false);
    try std.testing.expectApproxEqAbs(@as(f64, 12.5), resident.base_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 3.8), resident.row_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), resident.draft_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 35.0), streamed.base_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 14.0), streamed.row_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), streamed.draft_ms, 1e-9);

    // Fits against synthetic plainAt(n) without requiring measured plain_ms[n]; alpha = 1/1 = 1.0 on sample 1.
    const synth_base = resident.plainAt(2); // 12.5 + 2 * 3.8 = 20.1
    resident.observeVerify(2, 6, synth_base + 4.0 * 5.0, 0.0, 4.0);
    try std.testing.expectEqual(@as(u32, 1), resident.row_samples);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), resident.row_ms, 1e-9);

    // Plain observation does not drift row_ms when plain_row_drift == 0.
    resident.observePlain(2, 20.0);
    try std.testing.expectApproxEqAbs(@as(f64, 20.0), resident.plain_ms[2], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), resident.row_ms, 1e-9);

    // Samples 2..5 follow alpha = 1/2, 1/3, 1/4, then steady 0.15.
    resident.observeVerify(2, 6, 20.0 + 4.0 * 3.0, 0.0, 4.0); // alpha = 0.5 -> 4.0
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), resident.row_ms, 1e-9);
    resident.observeVerify(2, 6, 20.0 + 4.0 * 7.0, 0.0, 4.0); // alpha = 1/3 -> 5.0
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), resident.row_ms, 1e-9);
    resident.observeVerify(2, 6, 20.0 + 4.0 * 1.0, 0.0, 4.0); // alpha = 0.25 -> 4.0
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), resident.row_ms, 1e-9);
    resident.observeVerify(2, 6, 20.0 + 4.0 * 14.0, 0.0, 4.0); // alpha = 0.15 -> 0.85*4 + 0.15*14 = 5.5
    try std.testing.expectApproxEqAbs(@as(f64, 5.5), resident.row_ms, 1e-9);
}

test "group spec policy: GroupCost bounded-measured policy requires measured plain_ms, skips sparse verify, and drifts on plain" {
    var cost = GroupCost.forLoad(bounded_test_policy, true);
    try std.testing.expectApproxEqAbs(@as(f64, 12.4), cost.base_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), cost.row_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 4.5), cost.draft_ms, 1e-9);

    const streamed = GroupCost.forLoad(bounded_test_policy, false);
    try std.testing.expectApproxEqAbs(@as(f64, 35.0), streamed.base_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 14.0), streamed.row_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), streamed.draft_ms, 1e-9);

    // Out-of-range n > max_rows is ignored rather than bypassing require_measured_plain.
    cost.observeVerify(max_rows + 1, max_rows + 16, 200.0, 1.0, 9.0);
    try std.testing.expectEqual(@as(u32, 0), cost.row_samples);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), cost.row_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 4.5), cost.draft_ms, 1e-9);
    try std.testing.expectEqual(@as(f64, 0.0), cost.finish_ms);

    // With plain_ms[8] == 0, row_ms fitting is skipped even at row_samples == 0.
    cost.observeVerify(8, 16, 80.0, 0.5, 4.0);
    try std.testing.expectEqual(@as(u32, 0), cost.row_samples);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), cost.row_ms, 1e-9);

    // Once plain_ms[8] is measured, sparse verify (extra=4 < 6) still skips, dense verify (extra=8) fits at alpha=0.25.
    cost.observePlain(8, 50.0);
    cost.observeVerify(8, 12, 66.0, 0.5, 4.0);
    try std.testing.expectEqual(@as(u32, 0), cost.row_samples);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), cost.row_ms, 1e-9);

    cost.observeVerify(8, 16, 90.0, 0.0, 5.0);
    try std.testing.expectEqual(@as(u32, 1), cost.row_samples);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75 * 2.5 + 0.25 * 5.0), cost.row_ms, 1e-9);

    // Plain ticks gently decay inflated row_ms back downward toward prior_row_ms (drift = 0.02).
    const high_row_ms = cost.row_ms;
    cost.observePlain(8, 50.0);
    try std.testing.expect(cost.row_ms < high_row_ms);
    try std.testing.expectApproxEqAbs(high_row_ms + 0.02 * (2.5 - high_row_ms), cost.row_ms, 1e-9);

    // Plain ticks must NEVER inflate a fast measured row_ms upward toward a pessimistic prior_row_ms.
    cost.row_ms = 1.4;
    for (0..20) |_| cost.observePlain(8, 50.0);
    try std.testing.expectApproxEqAbs(@as(f64, 1.4), cost.row_ms, 1e-12);
}

test "group spec policy: GroupCost.observeVerify isolates finish_overhead_ms from row_ms while gate sees end-to-end latency" {
    for ([_]CostPolicy{ fast_test_policy, bounded_test_policy }) |policy| {
        var cost_no_overhead = GroupCost.forLoad(policy, true);
        var gs: GroupSchedState = .{};
        gs.ensure(policy, true);
        if (policy.require_measured_plain) {
            cost_no_overhead.observePlain(2, 18.0);
            gs.cost.observePlain(2, 18.0);
        }
        gs.gates[2].serial_ms = 10.0;

        cost_no_overhead.observeVerify(2, 6, 28.0, 0.0, 4.0);
        gs.observeVerify(2, 6, 4.0, 28.0, 50.0, 5, false, false);

        try std.testing.expectApproxEqAbs(cost_no_overhead.row_ms, gs.cost.row_ms, 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), cost_no_overhead.finish_ms, 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 50.0), gs.cost.finish_ms, 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 4.0 + 28.0 + 50.0), gs.gates[2].ms, 1e-12);
        try std.testing.expectEqual(@as(u32, 5), gs.gates[2].since_probe);
    }
}

test "group spec policy: initGroupGates, ensure idempotency, per-instance isolation, and resetGateOnBatchChange" {
    const gates = initGroupGates();
    try std.testing.expectEqual(@as(u32, 1), gates[0].reprobe_scale);
    for (1..max_rows + 1) |n| {
        try std.testing.expectEqual(@as(u32, @intCast(n)), gates[n].reprobe_scale);
    }

    var gs_a: GroupSchedState = .{};
    var gs_b: GroupSchedState = .{};
    gs_a.ensure(bounded_test_policy, true);
    gs_b.ensure(fast_test_policy, false);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), gs_a.cost.row_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 14.0), gs_b.cost.row_ms, 1e-9);

    // Calling ensure again is a no-op and preserves live learned state.
    gs_a.cost.observePlain(8, 40.0);
    gs_a.draft_rr = 5;
    gs_a.gates[8].mode = .plain;
    gs_a.gates[8].serial_ms = 5.5;
    gs_a.gates[8].window = 3;
    gs_a.gates[8].plain_tokens = 16;
    gs_a.gates[8].reprice_first = 5.2;
    gs_a.ensure(fast_test_policy, false);
    try std.testing.expectApproxEqAbs(@as(f64, 40.0), gs_a.cost.plain_ms[8], 1e-9);
    try std.testing.expectEqual(@as(usize, 5), gs_a.draft_rr);

    // Two instances never share mutable state.
    try std.testing.expectEqual(@as(f64, 0), gs_b.cost.plain_ms[8]);
    try std.testing.expectEqual(@as(usize, 0), gs_b.draft_rr);
    try std.testing.expectEqual(@TypeOf(gs_b.gates[8].mode).rounds, gs_b.gates[8].mode);

    // Batch signature change resets .plain cooldown and reprice_first while keeping calibrated serial_ms.
    gs_a.gates[8].batch_sig = 0x1111;
    gs_a.resetGateOnBatchChange(8, 0x1111); // unchanged sig -> stays .plain
    try std.testing.expectEqual(@TypeOf(gs_a.gates[8].mode).plain, gs_a.gates[8].mode);
    try std.testing.expectEqual(@as(f64, 5.2), gs_a.gates[8].reprice_first);

    gs_a.resetGateOnBatchChange(8, 0x2222); // new batch -> resets to .rounds, keeps serial_ms
    try std.testing.expectEqual(@TypeOf(gs_a.gates[8].mode).rounds, gs_a.gates[8].mode);
    try std.testing.expectEqual(@as(u32, 0), gs_a.gates[8].window);
    try std.testing.expectEqual(@as(u32, 0), gs_a.gates[8].plain_tokens);
    try std.testing.expectEqual(@as(f64, 0), gs_a.gates[8].reprice_first);
    try std.testing.expectApproxEqAbs(@as(f64, 5.5), gs_a.gates[8].serial_ms.?, 1e-9);
}

test "group spec policy: observeVerify skips gate on zero tokens and skips all updates on epoch move" {
    var gs: GroupSchedState = .{};
    gs.ensure(fast_test_policy, true);
    gs.gates[2].serial_ms = 10.0;

    // total_tokens == 0 must not feed gate.observeRound (would corrupt ms/tokens).
    gs.observeVerify(2, 6, 4.0, 28.0, 2.0, 0, false, false);
    try std.testing.expectEqual(@as(u32, 1), gs.cost.row_samples);
    try std.testing.expectEqual(@as(u32, 0), gs.gates[2].window);
    try std.testing.expectEqual(@as(f64, 0.0), gs.gates[2].ms);
    try std.testing.expectEqual(@as(f64, 0.0), gs.gates[2].tokens);

    // epoch_moved == true skips both cost and gate updates.
    const row_ms_before = gs.cost.row_ms;
    gs.observeVerify(2, 6, 50.0, 500.0, 50.0, 5, false, true);
    try std.testing.expectEqual(@as(u32, 1), gs.cost.row_samples);
    try std.testing.expectApproxEqAbs(row_ms_before, gs.cost.row_ms, 1e-12);
    try std.testing.expectEqual(@as(u32, 0), gs.gates[2].window);
}

test "group spec policy: observePlain counts batch tokens and cleanly reprices stale serial_ms in .plain episodes" {
    for ([_]CostPolicy{ fast_test_policy, bounded_test_policy }) |policy| {
        var gs: GroupSchedState = .{};
        gs.ensure(policy, true);
        // ms/tok = 392/80 = 4.90, stale = 2.0, fresh = 5.30 (42.4 / 8):
        // EMA after 3 ticks would only reach 3.61 (roundLoses = true), whereas full reprice sets 5.30 and ends .plain.
        gs.gates[8] = .{
            .cfg = .{ .episode_reprice = true },
            .mode = .plain,
            .ms = 392.0,
            .tokens = 80.0,
            .serial_ms = 2.0,
            .retrial = 64,
            .reprobe_scale = 8,
        };
        gs.observePlain(8, 42.4, null, false);
        try std.testing.expectEqual(@as(u32, 8), gs.gates[8].plain_tokens);
        try std.testing.expect(gs.gates[8].serial_ms.? < 3.0);

        gs.observePlain(8, 42.4, null, false);
        try std.testing.expectEqual(@as(u32, 16), gs.gates[8].plain_tokens);
        try std.testing.expect(gs.gates[8].serial_ms.? < 3.5);

        gs.observePlain(8, 42.4, null, false);
        try std.testing.expectApproxEqAbs(@as(f64, 5.30), gs.gates[8].serial_ms.?, 1e-9);
        try std.testing.expectEqual(gs.gates[8].retrial, gs.gates[8].plain_tokens);
        try std.testing.expectEqual(spec_cost_gate.Action.round, gs.gates[8].next());
    }
}

test "group spec policy: completePendingTick finalizes deferred plain and verify observations" {
    var gs: GroupSchedState = .{};
    gs.ensure(fast_test_policy, true);
    gs.gates[2].serial_ms = 10.0;

    gs.pending_tick_obs = .{ .plain = .{ .n = 2, .round_draft_ms = 4.0, .epoch_moved = false } };
    gs.completePendingTick(24_000_000);
    try std.testing.expect(gs.pending_tick_obs == null);
    try std.testing.expectApproxEqAbs(@as(f64, 20.0), gs.cost.plain_ms[2], 1e-9);
    try std.testing.expectEqual(@as(u32, 1), gs.gates[2].window);
    try std.testing.expectApproxEqAbs(@as(f64, 24.0), gs.gates[2].ms, 1e-9);

    gs.pending_tick_obs = .{ .verify = .{
        .n = 2,
        .total_rows = 6,
        .draft_ms = 4.0,
        .verify_only_ms = 28.0,
        .finish_overhead_ms = 1.0,
        .pre_ns = 33_000_000,
        .total_tokens = 5,
        .any_forced = false,
        .epoch_moved = false,
    } };
    gs.completePendingTick(35_000_000); // post_ms = 2.0 -> total finish_overhead = 3.0
    try std.testing.expect(gs.pending_tick_obs == null);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), gs.cost.finish_ms, 1e-9);
    try std.testing.expectEqual(@as(u32, 2), gs.gates[2].window);
}

test "group spec policy: classifyGroupPlain, slotWantsGroupDraft, and estimatedPlainNs handle all boundary cases" {
    try std.testing.expectEqual(PlainReason.ineligible, classifyGroupPlain(null, 3, false));
    try std.testing.expectEqual(PlainReason.ineligible, classifyGroupPlain(0, 1, false));
    try std.testing.expectEqual(PlainReason.ineligible, classifyGroupPlain(0, 1, true));
    try std.testing.expectEqual(PlainReason.cap, classifyGroupPlain(0, 3, true));
    try std.testing.expectEqual(PlainReason.gain, classifyGroupPlain(0, 3, false));

    try std.testing.expect(slotWantsGroupDraft(.{ .eligible = true, .rem_tokens = 2, .policy_max_rows = 6, .policy_draft_limit = null }));
    try std.testing.expect(!slotWantsGroupDraft(.{ .eligible = false, .rem_tokens = 10, .policy_max_rows = 6, .policy_draft_limit = null }));
    try std.testing.expect(!slotWantsGroupDraft(.{ .eligible = true, .rem_tokens = 1, .policy_max_rows = 6, .policy_draft_limit = null }));
    try std.testing.expect(!slotWantsGroupDraft(.{ .eligible = true, .rem_tokens = 10, .policy_max_rows = 1, .policy_draft_limit = null }));
    try std.testing.expect(!slotWantsGroupDraft(.{ .eligible = true, .rem_tokens = 10, .policy_max_rows = 6, .policy_draft_limit = 0 }));
    try std.testing.expect(slotWantsGroupDraft(.{ .eligible = true, .rem_tokens = 10, .diag_rows = 2, .policy_max_rows = 1, .policy_draft_limit = 0 }));
    try std.testing.expect(!slotWantsGroupDraft(.{ .eligible = true, .rem_tokens = 10, .diag_rows = 1, .policy_max_rows = 6, .policy_draft_limit = null }));
    try std.testing.expect(slotWantsGroupDraft(.{ .eligible = true, .rem_tokens = 10, .diag_sweep = true, .policy_max_rows = 1, .policy_draft_limit = 0 }));

    var cost = GroupCost.forLoad(fast_test_policy, true);
    try std.testing.expectEqual(@as(u64, 20_100_000), cost.estimatedPlainNs(2));
    cost.observePlain(2, 15.5);
    try std.testing.expectEqual(@as(u64, 15_500_000), cost.estimatedPlainNs(2));
    cost.plain_ms[2] = std.math.nan(f64);
    cost.base_ms = std.math.nan(f64);
    try std.testing.expectEqual(@as(u64, 0), cost.estimatedPlainNs(2));
}

test "group spec policy: observeVerify, observePlain, and completePendingTick guard gate against non-finite and non-positive timings" {
    const nan = std.math.nan(f64);
    const pos_inf = std.math.inf(f64);
    const neg_inf = -std.math.inf(f64);
    const bad_timings = [_]f64{ nan, pos_inf, neg_inf, -1.0 };

    // observeVerify rejects NaN/Inf/negative components, all-zero total, and overflowing total before gate.observeRound.
    {
        var gs: GroupSchedState = .{};
        gs.ensure(fast_test_policy, true);
        gs.gates[2].serial_ms = 10.0;

        for (bad_timings) |bad| {
            gs.observeVerify(2, 6, bad, 28.0, 1.0, 5, false, false);
            gs.observeVerify(2, 6, 4.0, bad, 1.0, 5, false, false);
            gs.observeVerify(2, 6, 4.0, 28.0, bad, 5, false, false);
        }
        gs.observeVerify(2, 6, 0.0, 0.0, 0.0, 5, false, false);
        gs.observeVerify(2, 6, 1e308, 1e308, 0.0, 5, false, false);

        try std.testing.expectEqual(@as(u32, 0), gs.gates[2].window);
        try std.testing.expectEqual(@as(f64, 0.0), gs.gates[2].ms);
        try std.testing.expectEqual(@as(f64, 0.0), gs.gates[2].tokens);
        try std.testing.expectEqual(@as(u32, 0), gs.gates[2].since_probe);
    }

    // observePlain ignores NaN/Inf/0/negative ms in both .probe and .plain modes, and guards bad round_draft_ms.
    {
        var gs: GroupSchedState = .{};
        gs.ensure(fast_test_policy, true);
        for ([_]f64{ nan, pos_inf, neg_inf, 0.0, -2.5 }) |bad| {
            gs.observePlain(2, bad, null, false);
            gs.observePlain(2, bad, 4.0, false);
        }
        try std.testing.expectEqual(@as(f64, 0.0), gs.cost.plain_ms[2]);
        try std.testing.expectEqual(@as(u32, 0), gs.gates[2].probe_seen);
        try std.testing.expectEqual(@as(u32, 0), gs.gates[2].plain_tokens);
        try std.testing.expectEqual(@as(u32, 0), gs.gates[2].window);
        try std.testing.expect(gs.gates[2].serial_ms == null);

        // In .plain mode, non-finite/non-positive ms must not corrupt serial_ms or plain_tokens.
        gs.gates[2] = .{
            .mode = .plain,
            .serial_ms = 5.0,
            .plain_tokens = 2,
            .retrial = 16,
            .reprobe_scale = 2,
        };
        for ([_]f64{ nan, pos_inf, neg_inf, 0.0, -2.5 }) |bad| {
            gs.observePlain(2, bad, null, false);
        }
        try std.testing.expectApproxEqAbs(@as(f64, 5.0), gs.gates[2].serial_ms.?, 1e-12);
        try std.testing.expectEqual(@as(u32, 2), gs.gates[2].plain_tokens);

        // Non-finite or negative round_draft_ms skips gate.observeRound even with finite positive ms.
        for (bad_timings) |bad| {
            gs.observePlain(2, 20.0, bad, false);
        }
        gs.observePlain(2, 1e308, 1e308, false);
        try std.testing.expectEqual(@as(u32, 0), gs.gates[2].window);
        try std.testing.expectEqual(@as(f64, 0.0), gs.gates[2].ms);
        try std.testing.expectEqual(@as(f64, 0.0), gs.gates[2].tokens);
    }

    // completePendingTick(0) leaves .probe/.plain gates and cost untouched, and non-finite/negative round_draft_ms is ignored.
    {
        var gs: GroupSchedState = .{};
        gs.ensure(fast_test_policy, true);

        gs.pending_tick_obs = .{ .plain = .{ .n = 2, .round_draft_ms = null, .epoch_moved = false } };
        gs.completePendingTick(0);
        try std.testing.expect(gs.pending_tick_obs == null);
        try std.testing.expectEqual(@as(f64, 0.0), gs.cost.plain_ms[2]);
        try std.testing.expectEqual(@as(u32, 0), gs.gates[2].probe_seen);
        try std.testing.expectEqual(@as(u32, 0), gs.gates[2].plain_tokens);
        try std.testing.expect(gs.gates[2].serial_ms == null);

        gs.pending_tick_obs = .{ .plain = .{ .n = 2, .round_draft_ms = 4.0, .epoch_moved = false } };
        gs.completePendingTick(0);
        try std.testing.expect(gs.pending_tick_obs == null);
        try std.testing.expectEqual(@as(f64, 0.0), gs.cost.plain_ms[2]);
        try std.testing.expectEqual(@as(u32, 0), gs.gates[2].window);

        gs.gates[2] = .{
            .mode = .plain,
            .serial_ms = 6.0,
            .plain_tokens = 4,
            .retrial = 16,
            .reprobe_scale = 2,
        };
        gs.pending_tick_obs = .{ .plain = .{ .n = 2, .round_draft_ms = null, .epoch_moved = false } };
        gs.completePendingTick(0);
        try std.testing.expectApproxEqAbs(@as(f64, 6.0), gs.gates[2].serial_ms.?, 1e-12);
        try std.testing.expectEqual(@as(u32, 4), gs.gates[2].plain_tokens);

        for (bad_timings) |bad| {
            gs.pending_tick_obs = .{ .plain = .{ .n = 2, .round_draft_ms = bad, .epoch_moved = false } };
            gs.completePendingTick(24_000_000);
            try std.testing.expect(gs.pending_tick_obs == null);
        }
        try std.testing.expectEqual(@as(f64, 0.0), gs.cost.plain_ms[2]);
        try std.testing.expectEqual(@as(u32, 0), gs.gates[2].window);
        try std.testing.expectEqual(@as(f64, 0.0), gs.gates[2].ms);
    }
}

test "group_spec_policy: TemplateList, pickPlannedTemplate, sortPermByDesired, and selectGroupProbeTemplates" {
    const t = std.testing;
    var buf: [16][max_rows]u16 = undefined;
    var list: TemplateList = .{ .dst = &buf, .slots = 4, .lim = 16, .cap_w = 6 };
    list.addUniform(4);
    list.add(&.{ 6, 4, 1, 1 });
    list.add(&.{ 6, 4, 1, 1 }); // duplicate ignored
    list.add(&.{ 2, 4, 1, 1 }); // non-descending ignored
    list.addFill(2, 5);
    try t.expectEqual(@as(usize, 5), list.count);
    try t.expectEqual(@as(usize, 6), maxTemplateWidth(buf[0..list.count], 2));

    const picks = selectGroupProbeTemplates(buf[0..list.count], 4, 12);
    try t.expectEqual(@as(usize, 2), picks.len);
    try t.expectEqual(@as(usize, 16), picks.sums[0]); // 4x4=16
    try t.expectEqual(@as(u16, 6), buf[picks.tis[1]][0]); // widest 6,4,1,1 (sum 12 also matches bf16_cap)

    const p_hi = [_]f32{ 0.95, 0.92, 0.90, 0.85, 0.80 };
    const p_lo = [_]f32{ 0.10, 0.10, 0.10 };
    const probs = [_][]const f32{ &p_lo, &p_hi, &p_lo, &p_hi };
    const desired = [_]usize{ 1, 4, 1, 4 };
    var perm = [_]usize{ 0, 1, 2, 3 };
    sortPermByDesired(4, &desired, &probs, &perm);
    try t.expectEqualSlices(usize, &.{ 1, 3, 0, 2 }, &perm);

    const best = pickPlannedTemplate(4, buf[0..list.count], null, &perm, &.{ 1, 1, 1, 1 }, &.{ 6, 6, 6, 6 }, &probs, 30.0, 4.0, true).?;
    try t.expectEqualSlices(u16, &.{ 5, 5, 1, 1 }, buf[best][0..4]);

    var slot_buf: [max_rows]usize = undefined;
    try t.expectEqualSlices(usize, &.{ 2, 3, 4 }, joinedGroupProbeSlots(8, 16, &slot_buf));
    try t.expectEqual(@as(usize, 0), joinedGroupProbeSlots(3, 16, &slot_buf).len);
}

const cliff_test_policy: CostPolicy = .{
    .resident = .{ .base_ms = 12.5, .row_ms = 3.8, .draft_ms = 4.0, .cliff_rows = 16 },
    .streamed = .{ .base_ms = 35.0, .row_ms = 14.0, .draft_ms = 5.0, .cliff_rows = 16 },
    .plain_row_drift = 0.02,
    .require_measured_plain = true,
    .guard_sparse_verify = true,
    .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
};

test "group spec policy: piecewise GroupCost prevents 8x 16-row cliff plain_gain death spiral" {
    const t = std.testing;
    const mins: [8]usize = @splat(1);
    const maxs: [8]usize = @splat(4); // t1 + up to 3 drafts/slot (8 * 4 = 32 = cap)
    const p945 = [_]f32{ 0.945, 0.945, 0.945 };
    const probs_hi: [8][]const f32 = @splat(&p945);

    // 1. Live 8x trace: plain_ms[8] = 38ms, narrow slope = 1.8 ms/row (<= 16),
    //    wide cliff = +20ms + 1.35 ms/row (M=24 -> 79.6ms, M=32 -> 90.4ms).
    {
        var cost = GroupCost.forLoad(cliff_test_policy, true);
        cost.observePlain(8, 38.0);

        // Even an immediate worst-case cliff-edge sample (M=17, 79.6ms -> 4.62 ms/row average!) must NOT
        // spike narrow row_ms or wide_row_ms above the prior; the step jump is absorbed into cliff_ms.
        cost.observeVerify(8, 17, 79.6, 1.0, 4.4);
        try t.expect(cost.row_ms <= 3.8 + 1e-9);
        try t.expect(cost.wide_row_ms <= 3.8 + 1e-9);
        try t.expect(cost.cliff_ms > 0.0);

        // Simulate 40 live 8x ticks: zero plain_gain collapse and converges to full 32 rows.
        var out: [8]usize = undefined;
        var last_total: usize = 0;
        for (0..40) |_| {
            allocateGroupWidthsPiecewise(&cost, 8, 32, &mins, &maxs, &probs_hi, &out);
            var total: usize = 0;
            for (out) |w| {
                try t.expect(w >= 2); // never collapses to plain_gain
                total += w;
            }
            const extra: f64 = @floatFromInt(total - 8);
            const sim_verify_ms: f64 = if (total <= 16)
                38.0 + 1.8 * extra
            else
                38.0 + 20.0 + 1.35 * extra;
            cost.observeVerify(8, total, sim_verify_ms, 1.0, 4.4);
            last_total = total;
        }
        try t.expectEqual(@as(usize, 32), last_total);
        try t.expect(cost.wide_row_ms < 2.8);
        try t.expectApproxEqAbs(@as(f64, 90.4), cost.expectedMs(8, 32), 4.0);
    }

    // 2. Deeper-trunk 1.6x trace: plain_ms[8] = 60ms, M=17 cliff jump = 127ms (7.44 ms/row avg!),
    //    M=24 = 125.6ms, M=32 = 142.4ms, acceptance = 88%. Must not trigger plain_gain death spiral.
    {
        var cost = GroupCost.forLoad(cliff_test_policy, true);
        cost.observePlain(8, 60.0);
        cost.observeVerify(8, 16, 82.4, 1.0, 4.4); // narrow: 2.8 ms/row
        cost.observeVerify(8, 17, 127.0, 1.0, 4.4); // worst-case cliff edge

        const p88 = [_]f32{ 0.88, 0.88, 0.88 };
        const probs88: [8][]const f32 = @splat(&p88);
        var out: [8]usize = undefined;
        for (0..30) |_| {
            allocateGroupWidthsPiecewise(&cost, 8, 32, &mins, &maxs, &probs88, &out);
            var total: usize = 0;
            for (out) |w| {
                try t.expect(w >= 2);
                total += w;
            }
            const extra: f64 = @floatFromInt(total - 8);
            const sim_ms: f64 = if (total <= 16) 60.0 + 2.8 * extra else 60.0 + 32.0 + 2.1 * extra;
            cost.observeVerify(8, total, sim_ms, 1.0, 4.4);
        }
    }

    // 3. Low-acceptance regime (65%): piecewise allocator stays cleanly at M=16 rather than paying a +22ms cliff.
    {
        var cost = GroupCost.forLoad(cliff_test_policy, true);
        cost.observePlain(8, 38.0);
        cost.row_ms = 1.8;
        cost.row_samples = 10;
        cost.wide_row_ms = 1.4;
        cost.cliff_ms = 22.0;
        cost.wide_samples = 10;

        const p65 = [_]f32{ 0.65, 0.65, 0.65 };
        const probs65: [8][]const f32 = @splat(&p65);
        var out: [8]usize = undefined;
        allocateGroupWidthsPiecewise(&cost, 8, 32, &mins, &maxs, &probs65, &out);
        try t.expectEqual([8]usize{ 2, 2, 2, 2, 2, 2, 2, 2 }, out);
    }

    // 4. Forced min_rows exceeding cliff_rows (e.g. diag .rows(4) -> 32 rows) stays in wide regime without clamping to 16.
    {
        var cost = GroupCost.forLoad(cliff_test_policy, true);
        cost.observePlain(8, 38.0);
        cost.row_ms = 1.8;
        cost.wide_row_ms = 1.4;
        cost.cliff_ms = 30.0;
        const forced_mins: [8]usize = @splat(4);
        var out: [8]usize = undefined;
        allocateGroupWidthsPiecewise(&cost, 8, 32, &forced_mins, &maxs, &probs_hi, &out);
        try t.expectEqual([8]usize{ 4, 4, 4, 4, 4, 4, 4, 4 }, out);
    }

    // 5. Cliff removal (eliminating the 16-row step) + plain drift decay cliff_ms cleanly toward 0.
    {
        var cost = GroupCost.forLoad(cliff_test_policy, true);
        cost.observePlain(8, 38.0);
        cost.cliff_ms = 24.0;
        cost.wide_row_ms = 2.0;
        cost.wide_samples = 8;

        const cliff_before_plain = cost.cliff_ms;
        cost.observePlain(8, 38.0);
        try t.expect(cost.cliff_ms < cliff_before_plain);

        // Once wide M=24 drops to 56ms (1.125 ms/row, no cliff), cliff_ms decays toward 0 and wide_row_ms -> 1.125.
        for (0..40) |_| {
            cost.observeVerify(8, 24, 56.0, 0.5, 4.4);
        }
        try t.expect(cost.cliff_ms < 4.0);
        try t.expect(cost.wide_row_ms < 1.35);
    }
}

test "group spec policy: maybeProbePlainGain breaks calibration starvation without probing low-confidence prose" {
    const t = std.testing;
    var gs: GroupSchedState = .{};
    gs.ensure(cliff_test_policy, true);
    gs.cost.observePlain(8, 38.0);

    const mins: [8]usize = @splat(1);
    const maxs: [8]usize = @splat(4);

    // 1. Low-confidence prose (< plain_gain_probe_min_prob) never probes and resets streak.
    {
        const prose = [_]f32{ 0.20, 0.15, 0.10 };
        const probs: [8][]const f32 = @splat(&prose);
        var final_rows: [8]usize = @splat(1);
        for (0..40) |_| {
            try t.expect(!gs.maybeProbePlainGain(8, 32, &maxs, &probs, &final_rows));
            try t.expectEqual(@as(u32, 0), gs.plain_gain_streak);
        }
        try t.expectEqual([8]usize{ 1, 1, 1, 1, 1, 1, 1, 1 }, final_rows);
    }

    // 2. Ineligible slots (max_rows_slot == 1) never probe.
    {
        const raw_p = [_]f32{ 0.72, 0.72, 0.72 };
        const probs: [8][]const f32 = @splat(&raw_p);
        const inelig: [8]usize = @splat(1);
        var final_rows: [8]usize = @splat(1);
        for (0..32) |_| {
            try t.expect(!gs.maybeProbePlainGain(8, 32, &inelig, &probs, &final_rows));
        }
        try t.expectEqual([8]usize{ 1, 1, 1, 1, 1, 1, 1, 1 }, final_rows);
    }

    // 3. Underconfident raw logits (sigmoid=0.72 vs cutoff 0.80 at row_ms=3.8, plain_ms=38.0) with true 94.5%
    //    acceptance: periodic dense probes promote target_extra = max(2, (8*3+3)/4) = 6 slots (total = 14 <= 16),
    //    both feeding gs.calib across all 6 probed slots AND satisfying guard_sparse_verify so row_ms can be
    //    re-measured when real row_ms is lower, until full 8-slot speculation resumes automatically.
    const raw_p: f32 = 0.72;
    var probes: usize = 0;
    var resumed = false;
    for (0..300) |_| {
        const cal_p = gs.calib.probability(raw_p);
        const slot_p = [_]f32{ cal_p, cal_p, cal_p };
        const probs: [8][]const f32 = @splat(&slot_p);
        var out: [8]usize = undefined;
        allocateGroupWidthsPiecewise(&gs.cost, 8, 32, &mins, &maxs, &probs, &out);
        var any_verify = false;
        for (out) |w| if (w >= 2) {
            any_verify = true;
            break;
        };
        if (any_verify) {
            resumed = true;
            break;
        }
        if (gs.maybeProbePlainGain(8, 32, &maxs, &probs, &out)) {
            probes += 1;
            // Dense probe promotes 6 slots to 2 rows (total = 14, extra = 6 == minDenseExtraRows(8)).
            var total: usize = 0;
            for (out) |w| total += w;
            try t.expectEqual(@as(usize, 14), total);
            // At real 3.8 ms/row, verify_only_ms = 38 + 6 * 3.8 = 60.8 ms keeps row_ms calibrated.
            gs.cost.observeVerify(8, total, 38.0 + 6.0 * 3.8, 1.0, 4.4);
            try t.expectApproxEqAbs(@as(f64, 3.8), gs.cost.row_ms, 1e-9);
            // Accepted probes across all 6 promoted slots update shared calibration.
            for (out) |w| if (w >= 2) gs.calib.observeRound(&.{raw_p}, 1, 1);
        }
    }
    try t.expect(probes >= 1);
    try t.expect(resumed);
    try t.expect(gs.calib.probability(raw_p) > 0.80);

    // 4. When only 1 slot is eligible during a plain_gain streak, maybeProbePlainGain promotes only that 1 slot
    //    (extra_rows = 1): guard_sparse_verify still protects cost.row_ms from 1/extra_rows noise, while gates[4]
    //    observes the round's true end-to-end ms/tok (so steady-state losing sparse batches still trip plain_gate).
    {
        var gs_sparse: GroupSchedState = .{};
        gs_sparse.ensure(cliff_test_policy, false);
        gs_sparse.draft_rr = std.math.maxInt(usize); // exercise wrapping tie-breaker near maxInt(usize)
        gs_sparse.cost.observePlain(4, 55.0);
        gs_sparse.gates[4].serial_ms = 13.75;
        const row_before = gs_sparse.cost.row_ms;

        const maxs_one = [4]usize{ 2, 1, 1, 1 };
        const p_one = [_]f32{0.60};
        const p_empty = [_]f32{};
        const probs_one = [4][]const f32{ &p_one, &p_empty, &p_empty, &p_empty };
        var probed = false;
        for (0..GroupSchedState.plain_gain_probe_interval) |_| {
            var out4: [4]usize = @splat(1);
            if (gs_sparse.maybeProbePlainGain(4, 16, &maxs_one, &probs_one, &out4)) {
                try t.expectEqual([4]usize{ 2, 1, 1, 1 }, out4);
                gs_sparse.observeVerify(4, 5, 5.0, 90.0, 2.0, 4, false, false);
                probed = true;
            }
        }
        try t.expect(probed);
        try t.expectApproxEqAbs(row_before, gs_sparse.cost.row_ms, 1e-12);
        try t.expectEqual(@as(u32, 1), gs_sparse.gates[4].window);
        try t.expectEqual(@TypeOf(gs_sparse.gates[4].mode).rounds, gs_sparse.gates[4].mode);
    }
}

test "group spec policy: plain_row_drift never inflates fast slopes, sparse verify protects row_ms while gate catches unprofitable sparse batches, and dense probe recovers row_ms" {
    const t = std.testing;

    // 1. Streamed piecewise cost with fast measured slopes (< prior_row_ms): plain ticks decay cliff_ms only,
    //    never inflating row_ms or wide_row_ms upward toward prior_row_ms.
    {
        var cost = GroupCost.forLoad(cliff_test_policy, false);
        cost.observePlain(4, 55.0);
        cost.row_ms = 3.8;
        cost.wide_row_ms = 3.4;
        cost.cliff_ms = 18.0;
        for (0..50) |_| cost.observePlain(4, 55.0);
        try t.expectApproxEqAbs(@as(f64, 3.8), cost.row_ms, 1e-12);
        try t.expectApproxEqAbs(@as(f64, 3.4), cost.wide_row_ms, 1e-12);
        try t.expect(cost.cliff_ms < 7.0);
    }

    // 2. Sparse verify rounds skip cost.row_ms fitting under guard_sparse_verify, yet gates[n] observes true
    //    realized ms/tok and trips .plain on unprofitable steady-state sparse batches across c=4 and c=8.
    {
        // 2a. Streamed c=4 {2,2,1,1} (extra=2 < minDenseExtraRows(4)=3) losing 20.6%: 94.5ms / 5 tok = 18.9 vs 15.0 ms/tok.
        var gs4_stream: GroupSchedState = .{};
        gs4_stream.ensure(cliff_test_policy, false);
        gs4_stream.cost.observePlain(4, 60.0);
        gs4_stream.cost.row_ms = 5.0;
        gs4_stream.gates[4].serial_ms = 15.0;
        for (0..16) |_| {
            gs4_stream.observeVerify(4, 6, 5.0, 88.0, 1.5, 5, false, false);
        }
        try t.expectEqual(@as(u32, 0), gs4_stream.cost.row_samples);
        try t.expectApproxEqAbs(@as(f64, 5.0), gs4_stream.cost.row_ms, 1e-12);
        try t.expectEqual(@TypeOf(gs4_stream.gates[4].mode).plain, gs4_stream.gates[4].mode);

        // 2b. Resident c=4 {2,1,1,1} (extra=1) losing 12%: 40ms / 4.4 tok (4 or 5 tokens) vs 8.0 ms/tok.
        var gs4_res: GroupSchedState = .{};
        gs4_res.ensure(fast_test_policy, true);
        gs4_res.gates[4].serial_ms = 8.0;
        for (0..16) |step| {
            const toks: u32 = if (step % 5 < 2) 5 else 4; // avg 4.4 tok/round -> 9.09 ms/tok > 8.4 ms/tok
            gs4_res.observeVerify(4, 5, 4.5, 34.0, 1.5, toks, false, false);
        }
        try t.expectEqual(@TypeOf(gs4_res.gates[4].mode).plain, gs4_res.gates[4].mode);

        // 2c. Mixed c=8 5-slot sparse batch (extra=5 < minDenseExtraRows(8)=6) losing throughput still trips gates[8].
        var gs8: GroupSchedState = .{};
        gs8.ensure(cliff_test_policy, true);
        gs8.cost.observePlain(8, 48.0);
        gs8.gates[8].serial_ms = 6.0;
        for (0..16) |_| {
            gs8.observeVerify(8, 13, 4.5, 68.0, 1.5, 10, false, false); // 7.4 ms/tok > 6.3 ms/tok
        }
        try t.expectEqual(@as(u32, 0), gs8.cost.row_samples);
        try t.expectEqual(@TypeOf(gs8.gates[8].mode).plain, gs8.gates[8].mode);
    }

    // 3. Poisoned row_ms = 14.0 on streamed c=4 (plain_ms = 55ms, real row_ms = 4ms, 92% acceptance):
    //    dense maybeProbePlainGain promotes 3 extra rows (total = 7, satisfying guard_sparse_verify),
    //    re-measuring row_ms downward and escaping plain_gain without tripping gates[4] into .plain.
    {
        var gs: GroupSchedState = .{};
        gs.ensure(cliff_test_policy, false);
        gs.cost.observePlain(4, 55.0);
        gs.gates[4].serial_ms = 13.75;
        const p92 = [_]f32{ 0.92, 0.92, 0.92 };
        const probs: [4][]const f32 = @splat(&p92);
        const mins: [4]usize = @splat(1);
        const maxs: [4]usize = @splat(4);

        var recovered = false;
        for (0..40) |_| {
            var out: [4]usize = @splat(1);
            allocateGroupWidthsPiecewise(&gs.cost, 4, 16, &mins, &maxs, &probs, &out);
            var extra: usize = 0;
            for (out) |w| extra += w -| 1;
            if (extra > 0) {
                recovered = true;
                break;
            }
            if (gs.maybeProbePlainGain(4, 16, &maxs, &probs, &out)) {
                var total: usize = 0;
                for (out) |w| total += w;
                try t.expectEqual(@as(usize, 7), total);
                gs.observeVerify(4, total, 5.0, 55.0 + 3.0 * 4.0, 1.5, 7, false, false);
                try t.expect(gs.cost.row_ms < 14.0);
            } else {
                gs.observePlain(4, 55.0, 5.0, false);
            }
            try t.expect(gs.gates[4].mode != .plain);
        }
        try t.expect(recovered);
        try t.expect(gs.gates[4].mode != .plain);
    }
}

test "group spec policy: fair-cap verify allocation eliminates plain_cap at n=6..8, cap=32 while pruning <40% slots" {
    const t = std.testing;
    const hi96 = [_]f32{ 0.96, 0.96, 0.96, 0.96, 0.96 };
    const hi92 = [_]f32{ 0.92, 0.92, 0.92, 0.92, 0.92 };
    const med78 = [_]f32{ 0.78, 0.75, 0.72, 0.70, 0.68 };
    const low35 = [_]f32{ 0.35, 0.30, 0.25, 0.20, 0.15 };

    // 1. n=8, cap=32, max_rows=6 (sum requested = 48 > 32): 92-96% slots trim fairly to 8x4=32 (d=3/slot), 0 plain_cap.
    {
        const mins: [8]usize = @splat(1);
        const maxs: [8]usize = @splat(6);
        const probs = [_][]const f32{ &hi96, &hi96, &hi96, &hi96, &hi92, &hi92, &hi92, &hi92 };
        var out: [8]usize = undefined;
        var census: AllocCensus = .{};
        allocateGroupWidthsWithCensus(8, 32, 64.0, 2.5, &mins, &maxs, &probs, &out, &census);
        try t.expectEqual([8]usize{ 4, 4, 4, 4, 4, 4, 4, 4 }, out);
        for (0..8) |i| try t.expect(!census.cap_blocked_first_draft[i]);
    }

    // 2. n=8, cap=32 with 7 very high (96%, q5=0.815) + 1 medium-good (78%) slot:
    //    without fair first pass, slots 0..6 grab rows=5..6 and force slot 7 into plain_cap (rows=1).
    //    With fair pass, slot 7 keeps rows >= 2 and cap_blocked_first_draft is false for all 8 slots.
    {
        const mins: [8]usize = @splat(1);
        const maxs: [8]usize = @splat(6);
        const probs = [_][]const f32{ &hi96, &hi96, &hi96, &hi96, &hi96, &hi96, &hi96, &med78 };
        var out: [8]usize = undefined;
        var census: AllocCensus = .{};
        allocateGroupWidthsWithCensus(8, 32, 64.0, 2.5, &mins, &maxs, &probs, &out, &census);
        var sum: usize = 0;
        for (out, 0..) |w, i| {
            try t.expect(w >= 2);
            try t.expect(!census.cap_blocked_first_draft[i]);
            sum += w;
        }
        try t.expectEqual(@as(usize, 32), sum);
    }

    // 3. n=7, cap=32 at 92-96%: all 7 get >= 4 rows, top 4 spill to 5 (4x5 + 3x4 = 32), 0 plain_cap.
    {
        const mins: [7]usize = @splat(1);
        const maxs: [7]usize = @splat(6);
        const probs = [_][]const f32{ &hi96, &hi96, &hi96, &hi96, &hi92, &hi92, &hi92 };
        var out: [7]usize = undefined;
        var census: AllocCensus = .{};
        allocateGroupWidthsWithCensus(7, 32, 60.0, 2.5, &mins, &maxs, &probs, &out, &census);
        try t.expectEqual([7]usize{ 5, 5, 5, 5, 4, 4, 4 }, out);
        for (0..7) |i| try t.expect(!census.cap_blocked_first_draft[i]);
    }

    // 4. n=6, cap=32 at 92-96%: all 6 get >= 5 rows, top 2 spill to 6 (2x6 + 4x5 = 32), 0 plain_cap.
    {
        const mins: [6]usize = @splat(1);
        const maxs: [6]usize = @splat(6);
        const probs = [_][]const f32{ &hi96, &hi96, &hi92, &hi92, &hi92, &hi92 };
        var out: [6]usize = undefined;
        var census: AllocCensus = .{};
        allocateGroupWidthsWithCensus(6, 32, 56.0, 2.5, &mins, &maxs, &probs, &out, &census);
        try t.expectEqual([6]usize{ 6, 6, 5, 5, 5, 5 }, out);
        for (0..6) |i| try t.expect(!census.cap_blocked_first_draft[i]);
    }

    // 5. Genuinely low-acceptance (<40%) slots are still pruned to 1 row:
    //    mixed batch lets high slots spill all the way to rows=6 in Pass 2 while low slots stay 1.
    {
        const mins: [8]usize = @splat(1);
        const maxs: [8]usize = @splat(6);
        const probs_mixed = [_][]const f32{ &hi96, &hi96, &hi96, &hi96, &low35, &low35, &low35, &low35 };
        var out: [8]usize = undefined;
        var census: AllocCensus = .{};
        allocateGroupWidthsWithCensus(8, 32, 64.0, 3.0, &mins, &maxs, &probs_mixed, &out, &census);
        try t.expectEqual([8]usize{ 6, 6, 6, 6, 1, 1, 1, 1 }, out);
        for (4..8) |i| try t.expect(!census.cap_blocked_first_draft[i]);

        // All-low batch (<40%) prunes every slot to 1 row.
        const probs_low: [8][]const f32 = @splat(&low35);
        allocateGroupWidthsWithCensus(8, 32, 64.0, 3.4, &mins, &maxs, &probs_low, &out, &census);
        try t.expectEqual([8]usize{ 1, 1, 1, 1, 1, 1, 1, 1 }, out);
    }
}

test "group spec policy: GroupCost.plainAt extrapolates across concurrencies and cliff_rows resists flat-curve noise" {
    const t = std.testing;

    // 1. Cross-concurrency plainAt extrapolation prevents cold-prior over-pruning on deeper trunks (e.g. Loop3 64L):
    //    only plain_ms[7] is measured (60.15ms); n=6 and n=8 extrapolate cleanly instead of falling back to 24 + 2*n.
    const flat_policy: CostPolicy = .{
        .resident = .{ .base_ms = 24.0, .row_ms = 2.0, .draft_ms = 4.5, .cliff_rows = 0 },
        .streamed = .{ .base_ms = 35.0, .row_ms = 14.0, .draft_ms = 5.0, .cliff_rows = 16 },
        .plain_row_drift = 0.02,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
    };
    var cost = GroupCost.forLoad(flat_policy, true);
    try t.expectEqual(@as(usize, 0), cost.cliff_rows);
    try t.expectEqual(@as(usize, 16), GroupCost.forLoad(flat_policy, false).cliff_rows);
    cost.observePlain(7, 60.15);
    // Train row_ms on n=7 flat Loop3 curve (36 + 3.45 * total_rows).
    for (0..20) |_| {
        cost.observeVerify(7, 32, 36.0 + 32.0 * 3.45, 0.5, 4.9);
    }
    try t.expectApproxEqAbs(@as(f64, 3.45), cost.row_ms, 0.25);
    try t.expectApproxEqAbs(@as(f64, 60.15 + cost.row_ms), cost.plainAt(8), 1e-6);
    try t.expectApproxEqAbs(@as(f64, 60.15 - cost.row_ms), cost.plainAt(6), 1e-6);
    try t.expect(cost.plainAt(8) > 62.0 and cost.plainAt(6) > 55.0);

    // 1b. plainAt(n) stays strictly positive and monotonic when plain_ms[k] < base_ms (e.g. TP2/TP4)
    //     and under extreme downward extrapolation with large row_ms.
    {
        var fast_tp = GroupCost.forLoad(flat_policy, true);
        fast_tp.observePlain(4, 16.0); // < base_ms (24.0)
        fast_tp.row_ms = 1.0;
        try t.expectApproxEqAbs(@as(f64, 15.0), fast_tp.plainAt(3), 1e-9);
        try t.expectApproxEqAbs(@as(f64, 16.0), fast_tp.plainAt(4), 1e-9);
        try t.expectApproxEqAbs(@as(f64, 17.0), fast_tp.plainAt(5), 1e-9);
        try t.expect(fast_tp.plainAt(2) < fast_tp.plainAt(3));
        try t.expect(fast_tp.plainAt(3) < fast_tp.plainAt(4));
        try t.expect(fast_tp.plainAt(4) < fast_tp.plainAt(5));

        // Extreme n < k with large row_ms (est = 40 - 6*8 = -8) floors cleanly at proportional = 40 * (2/8) = 10.
        var steep = GroupCost.forLoad(flat_policy, true);
        steep.observePlain(8, 40.0);
        steep.row_ms = 8.0;
        try t.expectApproxEqAbs(@as(f64, 10.0), steep.plainAt(2), 1e-9);
        try t.expectApproxEqAbs(@as(f64, 5.0), steep.plainAt(1), 1e-9);
        try t.expect(steep.plainAt(1) < steep.plainAt(2) and steep.plainAt(2) < steep.plainAt(8));
    }

    // Sustained n=6, 7, 8 ticks at 92-96% acceptance sustain full 32-row allocation with 0 plain_gain and 0 plain_cap.
    const p93 = [_]f32{ 0.93, 0.93, 0.93, 0.93, 0.93 };
    const probs8: [8][]const f32 = @splat(&p93);
    const mins8: [8]usize = @splat(1);
    const maxs8: [8]usize = @splat(6);
    for ([_]usize{ 6, 7, 8 }) |n| {
        var out: [8]usize = @splat(0);
        var census: AllocCensus = .{};
        allocateGroupWidthsWithCensus(n, 32, cost.plainAt(n), cost.row_ms, mins8[0..n], maxs8[0..n], probs8[0..n], out[0..n], &census);
        var sum: usize = 0;
        for (0..n) |i| {
            try t.expect(out[i] >= 4); // sustained d>=3 without plain_gain oscillation
            try t.expect(!census.cap_blocked_first_draft[i]);
            sum += out[i];
        }
        try t.expectEqual(@as(usize, 32), sum);
    }

    // 2. Even when cliff_rows = 16 is enabled, a flat 17..32 curve with zero-mean +/-6ms jitter does not
    //    accumulate a phantom cliff or trap piecewise allocation in narrow_rows (cap=16) -- both for
    //    varying total_rows and for constant total_rows = 32 (where |diff_extra| == 0 every tick).
    {
        var noisy = GroupCost.forLoad(cliff_test_policy, true);
        noisy.observePlain(8, 64.0);
        noisy.observeVerify(8, 16, 64.0 + 8.0 * 2.6, 0.5, 4.9);
        const jitter = [_]f64{ 6.0, -6.0, 5.0, -5.0, 4.0, -4.0, 6.0, -6.0 };
        const totals = [_]usize{ 24, 28, 32, 24, 30, 26, 32, 24 };
        for (0..40) |step| {
            const tot = totals[step % totals.len];
            const j = jitter[step % jitter.len];
            noisy.observeVerify(8, tot, 64.0 + @as(f64, @floatFromInt(tot - 8)) * 2.6 + j, 0.5, 4.9);
        }
        try t.expect(noisy.cliff_ms < 4.0);
        var out_pw: [8]usize = undefined;
        allocateGroupWidthsPiecewise(&noisy, 8, 32, &mins8, &maxs8, &probs8, &out_pw);
        try t.expectEqual([8]usize{ 4, 4, 4, 4, 4, 4, 4, 4 }, out_pw);
    }
    {
        var const_m = GroupCost.forLoad(cliff_test_policy, true);
        const_m.observePlain(8, 64.0);
        for (0..10) |_| const_m.observeVerify(8, 16, 64.0 + 8.0 * 2.6, 0.5, 4.9);
        // Constant total_rows = 32 with alternating +/-6ms jitter starting positive (would previously latch
        // cliff_ms > 1e-6 and lock wide_row_ms into one-sided downward drift).
        const jitter = [_]f64{ 6.0, -6.0, 5.0, -5.0, 4.0, -4.0, 6.0, -6.0 };
        for (0..500) |step| {
            const j = jitter[step % jitter.len];
            const_m.observeVerify(8, 32, 64.0 + 24.0 * 2.6 + j, 0.5, 4.9);
        }
        try t.expect(const_m.wide_row_ms > 2.45 and const_m.wide_row_ms < 2.75);
        try t.expect(const_m.cliff_ms < 2.5);
        var out_pw: [8]usize = undefined;
        allocateGroupWidthsPiecewise(&const_m, 8, 32, &mins8, &maxs8, &probs8, &out_pw);
        try t.expectEqual([8]usize{ 4, 4, 4, 4, 4, 4, 4, 4 }, out_pw);
    }
}

test "group spec policy: GroupCost.plainAt interpolates between measured anchors and stays monotone on a flat curve" {
    const t = std.testing;
    var cost = GroupCost.forLoad(fast_test_policy, true);
    cost.observePlain(4, 55.0);
    cost.observePlain(8, 60.0);
    cost.row_ms = 5.0;

    // Both anchors exist for 5..7: interpolate instead of extrapolating from the nearest one, which priced
    // plainAt(6) = 65 above plainAt(7) = 55 on this flat curve.
    try t.expectApproxEqAbs(@as(f64, 56.25), cost.plainAt(5), 1e-9);
    try t.expectApproxEqAbs(@as(f64, 57.5), cost.plainAt(6), 1e-9);
    try t.expectApproxEqAbs(@as(f64, 58.75), cost.plainAt(7), 1e-9);
    try t.expectApproxEqAbs(@as(f64, 60.0), cost.plainAt(8), 1e-9);

    // Only the upper anchor exists below 4: keep the downward extrapolation with its proportional floor.
    try t.expectApproxEqAbs(@as(f64, 50.0), cost.plainAt(3), 1e-9);
    try t.expectApproxEqAbs(@as(f64, 45.0), cost.plainAt(2), 1e-9);
    try t.expectApproxEqAbs(@as(f64, 40.0), cost.plainAt(1), 1e-9);

    var prev = cost.plainAt(1);
    for (2..9) |n| {
        const now = cost.plainAt(n);
        try t.expect(now >= prev);
        prev = now;
    }
    try t.expect(cost.plainAt(7) <= cost.plainAt(8));
}

test "group spec policy: CostPolicy.default streamed row_ms avoids cold-start c=4 plain_gain lockout" {
    const t = std.testing;
    const resident = GroupCost.forLoad(CostPolicy.default, true);
    try t.expectApproxEqAbs(@as(f64, 12.5), resident.base_ms, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 3.8), resident.row_ms, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 4.0), resident.draft_ms, 1e-9);

    var streamed = GroupCost.forLoad(CostPolicy.default, false);
    try t.expectApproxEqAbs(@as(f64, 35.0), streamed.base_ms, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 5.0), streamed.row_ms, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 5.0), streamed.draft_ms, 1e-9);

    // Partial-resident streamed c=4 (plain_ms[4] = 55ms): old row_ms=14.0 gave q_min = 56/55 > 1.0 (total
    // plain_gain lockout even at 99% acceptance); row_ms=5.0 gives q_min = 20/55 ≈ 0.364, admitting
    // high-hit drafts while still pruning <35% slots to 1 row.
    streamed.observePlain(4, 55.0);
    const hi = [_]f32{ 0.90, 0.88, 0.86 };
    const lo = [_]f32{ 0.30, 0.25, 0.20 };
    const mins4: [4]usize = @splat(1);
    const maxs4: [4]usize = @splat(4);
    var out4: [4]usize = undefined;

    const probs_hi: [4][]const f32 = @splat(&hi);
    allocateGroupWidths(4, 16, streamed.plainAt(4), streamed.row_ms, &mins4, &maxs4, &probs_hi, &out4);
    for (out4) |w| try t.expect(w >= 2);

    const probs_lo: [4][]const f32 = @splat(&lo);
    allocateGroupWidths(4, 16, streamed.plainAt(4), streamed.row_ms, &mins4, &maxs4, &probs_lo, &out4);
    try t.expectEqual([4]usize{ 1, 1, 1, 1 }, out4);
}

test "group spec policy: plain_gain ticks with prior strike/window do not lock streamed c=4 to .plain before tick-8 probe" {
    const t = std.testing;
    const policy: CostPolicy = .{
        .resident = .{ .base_ms = 24.0, .row_ms = 2.0, .draft_ms = 4.5, .cliff_rows = 0 },
        .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0, .cliff_rows = 16 },
        .plain_row_drift = 0.02,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
    };
    const mins4: [4]usize = @splat(1);
    const maxs4: [4]usize = @splat(4);
    const p95 = [_]f32{ 0.95, 0.95, 0.95 };
    const probs95: [4][]const f32 = @splat(&p95);

    var gs: GroupSchedState = .{};
    gs.ensure(policy, false);
    gs.cost.observePlain(4, 55.0);
    gs.gates[4].serial_ms = 55.0 / 4.0;
    gs.gates[4].strike = true;
    gs.gates[4].window = 2;
    gs.cost.row_ms = 14.0;

    for (0..12) |_| {
        try t.expect(gs.gates[4].next() != .plain);
        var out4: [4]usize = @splat(1);
        allocateGroupWidthsPiecewise(&gs.cost, 4, 16, &mins4, &maxs4, &probs95, &out4);
        var any_v = false;
        for (out4) |w| if (w >= 2) {
            any_v = true;
            break;
        };
        if (!any_v) {
            if (!gs.maybeProbePlainGain(4, 16, &maxs4, &probs95, &out4)) {
                gs.observePlain(4, 55.0, 5.0, false);
                continue;
            }
        }
        var total_rows: usize = 0;
        for (out4) |w| total_rows += w;
        gs.observeVerify(4, total_rows, 5.0, 55.0 + @as(f64, @floatFromInt(total_rows - 4)) * 4.0, 1.5, 7, false, false);
    }
    try t.expect(gs.cost.row_ms < 8.0);
}

test "group spec policy: 7 plain_gain ticks do not poison trial window so profitable tick-8 probe avoids doubling retrial" {
    const t = std.testing;
    const policy: CostPolicy = .{
        .resident = .{ .base_ms = 24.0, .row_ms = 2.0, .draft_ms = 4.5, .cliff_rows = 0 },
        .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0, .cliff_rows = 16 },
        .plain_row_drift = 0.02,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
    };
    const mins4: [4]usize = @splat(1);
    const maxs4: [4]usize = @splat(4);
    // p70 keeps plain_gain pruned for all 7 ticks (0..6) even as plain_row_drift decays 14.0 -> ~10.65,
    // advancing EpisodeGate.window from 0 -> 7 with losing 0-draft ticks before tick 8's probe fires.
    const p70 = [_]f32{ 0.70, 0.68, 0.65 };
    const probs70: [4][]const f32 = @splat(&p70);

    var gs: GroupSchedState = .{};
    gs.ensure(policy, false);
    gs.cost.observePlain(4, 55.0);
    gs.gates[4].serial_ms = 55.0 / 4.0;
    gs.gates[4].trial = true;
    gs.gates[4].retrial = 64;
    gs.cost.row_ms = 14.0;
    for (0..16) |_| gs.cost.observePlain(4, 55.0);

    for (0..8) |_| {
        try t.expectEqual(spec_cost_gate.Action.round, gs.gates[4].next());
        var out4: [4]usize = @splat(1);
        allocateGroupWidthsPiecewise(&gs.cost, 4, 16, &mins4, &maxs4, &probs70, &out4);
        var any_v = false;
        for (out4) |w| if (w >= 2) {
            any_v = true;
            break;
        };
        if (!any_v) {
            if (!gs.maybeProbePlainGain(4, 16, &maxs4, &probs70, &out4)) {
                gs.observePlain(4, 55.0, 5.0, false);
                continue;
            }
        }
        var total_rows: usize = 0;
        for (out4) |w| total_rows += w;
        // Tick 8 probes total_rows=7; 2/3 drafts accepted => 6 tokens in 74ms (12.33 ms/tok < 13.75 serial).
        gs.observeVerify(4, total_rows, 5.0, 55.0 + @as(f64, @floatFromInt(total_rows - 4)) * 4.0, 2.0, 6, false, false);
    }
    try t.expect(gs.gates[4].mode != .plain);
    try t.expectEqual(@as(u32, 64), gs.gates[4].retrial);
}

test "group spec policy: GroupCost.observeVerify adapts wide_row_ms upward on flat 7.5 ms/row curve without cliff inflation" {
    const t = std.testing;
    const streamed_cliff_policy: CostPolicy = .{
        .resident = .{ .base_ms = 24.0, .row_ms = 2.0, .draft_ms = 4.5, .cliff_rows = 0 },
        .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0, .cliff_rows = 16 },
        .plain_row_drift = 0.02,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
    };

    const mins8: [8]usize = @splat(1);
    const maxs8: [8]usize = @splat(4);
    const p90 = [_]f32{ 0.90, 0.90, 0.90 };
    const probs8: [8][]const f32 = @splat(&p90);

    var cost = GroupCost.forLoad(streamed_cliff_policy, false);
    cost.observePlain(8, 60.0);
    for (0..50) |_| {
        cost.observeVerify(8, 32, 60.0 + 24.0 * 7.5, 1.0, 5.0);
    }
    try t.expect(cost.wide_row_ms > 6.5);
    try t.expect(cost.cliff_ms < 10.0);
    try t.expectApproxEqAbs(@as(f64, 60.0 + 24.0 * 7.5), cost.expectedMs(8, 32), 5.0);

    // At realistic streamed plain_ms[8]=110.0 where 8x4 @ 7.5 ms/row beats narrow 8x2, piecewise
    // allocation must sustain full 8x4 = 32 instead of hallucinating a +60ms cliff and collapsing to 8x2.
    var cost_wide = GroupCost.forLoad(streamed_cliff_policy, false);
    cost_wide.observePlain(8, 110.0);
    for (0..50) |_| {
        cost_wide.observeVerify(8, 32, 110.0 + 24.0 * 7.5, 1.0, 5.0);
    }
    try t.expect(cost_wide.wide_row_ms > 6.5);
    try t.expect(cost_wide.cliff_ms < 10.0);
    var out_pw: [8]usize = undefined;
    allocateGroupWidthsPiecewise(&cost_wide, 8, 32, &mins8, &maxs8, &probs8, &out_pw);
    var sum: usize = 0;
    for (out_pw) |w| sum += w;
    try t.expectEqual(@as(usize, 32), sum);
}

test "group spec policy: GroupCost.observeVerify adapts wide_row_ms upward on slow 14.0 ms/row SSD-bound wide batches" {
    const t = std.testing;
    const streamed_cliff_policy: CostPolicy = .{
        .resident = .{ .base_ms = 24.0, .row_ms = 2.0, .draft_ms = 4.5, .cliff_rows = 0 },
        .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0, .cliff_rows = 16 },
        .plain_row_drift = 0.02,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
    };

    var slow = GroupCost.forLoad(streamed_cliff_policy, false);
    slow.observePlain(8, 60.0);
    for (0..50) |_| {
        slow.observeVerify(8, 24, 60.0 + 16.0 * 14.0, 1.0, 5.0);
    }
    try t.expect(slow.wide_row_ms > 10.0);
    try t.expect(slow.cliff_ms < 10.0);

    // Genuine slow SSD contention also adapts wide_row_ms upward even after narrow row_samples > 0
    // (or prior pair_slope), while a real +30 ms cliff learned via pair_slope stays decomposed.
    var shifted = GroupCost.forLoad(streamed_cliff_policy, false);
    shifted.observePlain(8, 60.0);
    shifted.observeVerify(8, 16, 60.0 + 8.0 * 5.0, 1.0, 5.0); // row_samples = 1, row_ms = 5.0
    for (0..50) |_| {
        shifted.observeVerify(8, 32, 60.0 + 24.0 * 14.0, 1.0, 5.0);
    }
    try t.expect(shifted.wide_row_ms > 10.0);
    try t.expect(shifted.cliff_ms < 10.0);

    var real_cliff = GroupCost.forLoad(cliff_test_policy, true);
    real_cliff.observePlain(8, 38.0);
    for (0..4) |_| {
        real_cliff.observeVerify(8, 24, 38.0 + 30.0 + 16.0 * 2.0, 1.0, 4.4);
        real_cliff.observeVerify(8, 32, 38.0 + 30.0 + 24.0 * 2.0, 1.0, 4.4); // pair_slope = 2.0
    }
    for (0..30) |_| {
        real_cliff.observeVerify(8, 32, 38.0 + 30.0 + 24.0 * 2.0, 1.0, 4.4);
    }
    try t.expect(real_cliff.wide_row_ms < 2.8);
    try t.expect(real_cliff.cliff_ms > 12.0);
}

test "group spec policy: plain_gain shields transient spikes and trials while genuine slow probes still trip .plain" {
    const t = std.testing;
    const policy: CostPolicy = .{
        .resident = .{ .base_ms = 24.0, .row_ms = 2.0, .draft_ms = 4.5, .cliff_rows = 0 },
        .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0, .cliff_rows = 16 },
        .plain_row_drift = 0.02,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
    };
    const mins4: [4]usize = @splat(1);
    const maxs4: [4]usize = @splat(4);
    const p45 = [_]f32{ 0.45, 0.40, 0.35 };
    const probs45: [4][]const f32 = @splat(&p45);

    var gs: GroupSchedState = .{};
    gs.ensure(policy, false);
    gs.cost.observePlain(4, 60.0);
    gs.gates[4].serial_ms = 15.0;
    gs.cost.row_ms = 14.0;

    // Sustained 14 ms/row SSD-bound load at 45% acceptance (>= 0.35 probe floor): tick-8 probe loses
    // without lowering row_ms, so subsequent plain_gain ticks trip .plain; once .plain finishes,
    // the recovery trial shields ticks 0..6 until the trial's tick-8 probe runs.
    var saw_plain = false;
    var saw_trial = false;
    var tick: usize = 0;
    while (tick < 60) : (tick += 1) {
        if (gs.gates[4].next() == .plain) {
            saw_plain = true;
            gs.observePlain(4, 60.0, null, false);
            continue;
        }
        if (gs.gates[4].trial) {
            saw_trial = true;
            // Verify ticks 0..6 of the trial remain shielded (window stays 0 until tick-8 probe).
            for (0..GroupSchedState.plain_gain_probe_interval - 1) |_| {
                try t.expectEqual(spec_cost_gate.Action.round, gs.gates[4].next());
                var out_t: [4]usize = @splat(1);
                allocateGroupWidthsPiecewise(&gs.cost, 4, 16, &mins4, &maxs4, &probs45, &out_t);
                try t.expect(!gs.maybeProbePlainGain(4, 16, &maxs4, &probs45, &out_t));
                gs.observePlain(4, 60.0, 5.0, false);
                try t.expectEqual(@as(u32, 0), gs.gates[4].window);
            }
            break;
        }
        var out4: [4]usize = @splat(1);
        allocateGroupWidthsPiecewise(&gs.cost, 4, 16, &mins4, &maxs4, &probs45, &out4);
        var any_v = false;
        for (out4) |w| if (w >= 2) {
            any_v = true;
            break;
        };
        if (!any_v) {
            if (!gs.maybeProbePlainGain(4, 16, &maxs4, &probs45, &out4)) {
                gs.observePlain(4, 60.0, 5.0, false);
                continue;
            }
        }
        var total_rows: usize = 0;
        for (out4) |w| total_rows += w;
        gs.observeVerify(4, total_rows, 5.0, 60.0 + @as(f64, @floatFromInt(total_rows - 4)) * 14.0, 1.5, 5, false, false);
    }
    try t.expect(saw_plain);
    try t.expect(saw_trial);
}

test "group spec policy: observeVerify clears plain_gain_probed on epoch_moved early return" {
    const t = std.testing;
    const policy: CostPolicy = .{
        .resident = .{ .base_ms = 12.5, .row_ms = 3.8, .draft_ms = 4.0, .cliff_rows = 16 },
        .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0, .cliff_rows = 16 },
        .plain_row_drift = 0.02,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
    };
    var gs: GroupSchedState = .{};
    gs.ensure(policy, false);
    gs.cost.observePlain(4, 60.0);
    gs.gates[4].serial_ms = 15.0;
    gs.plain_gain_streak = GroupSchedState.plain_gain_probe_interval - 1;

    const maxs4: [4]usize = @splat(4);
    const p80 = [_]f32{ 0.80, 0.70, 0.60 };
    const probs80: [4][]const f32 = @splat(&p80);
    var out4: [4]usize = @splat(1);
    try t.expect(gs.maybeProbePlainGain(4, 16, &maxs4, &probs80, &out4));
    try t.expect(gs.plain_gain_probed);

    // An epoch_moved verify tick skips cost/gate updates, but MUST still consume plain_gain_probed
    // so a later unrelated normal verify tick cannot run with was_probe == true and latch probe_lost.
    gs.observeVerify(4, 7, 5.0, 90.0, 1.0, 5, false, true);
    try t.expect(!gs.plain_gain_probed);

    gs.plain_gain_streak = 3;
    gs.observeVerify(4, 7, 5.0, 110.0, 1.0, 4, false, false);
    try t.expectEqual(@as(u32, 0), gs.plain_gain_streak);
    try t.expect(!gs.plain_gain_probe_lost);
}

test "group spec policy: GroupCost regime shift re-anchors last_wide_extra and last_wide_excess" {
    const t = std.testing;
    const policy: CostPolicy = .{
        .resident = .{ .base_ms = 12.5, .row_ms = 3.8, .draft_ms = 4.0, .cliff_rows = 16 },
        .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0, .cliff_rows = 16 },
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
    };
    var cost = GroupCost.forLoad(policy, false);
    cost.observePlain(4, 60.0);

    // Establish an initial wide anchor at extra_rows = 16 (total_rows = 20) in a 5 ms/row regime (excess = 80 ms).
    cost.observeVerify(4, 20, 140.0, 1.0, 5.0);
    // Add a pair sample at extra_rows = 20 (total_rows = 24, excess = 100 ms) so wide_pair_samples = 1.
    cost.observeVerify(4, 24, 160.0, 1.0, 5.0);
    try t.expectEqual(@as(u32, 1), cost.wide_pair_samples);
    try t.expectEqual(@as(usize, 20), cost.last_wide_extra);

    // Regime shift to 15 ms/row observed at extra_rows = 21 (|21 - 20| = 1 < 4, excess = 315 ms -> res > 60).
    cost.observeVerify(4, 25, 375.0, 1.0, 5.0);
    try t.expectEqual(@as(u32, 0), cost.wide_pair_samples);
    try t.expectEqual(@as(usize, 21), cost.last_wide_extra);
    try t.expectApproxEqAbs(@as(f64, 315.0), cost.last_wide_excess, 1e-6);

    // Subsequent wide tick at extra_rows = 25 (|25 - 21| = 4 >= 4, excess = 375 ms in same 15 ms/row regime):
    // must measure pair_slope = (375 - 315) / 4 = 15.0 ms/row, NOT (375 - 100) / 5 = 55.0 ms/row.
    const before_wide = cost.wide_row_ms;
    cost.observeVerify(4, 29, 435.0, 1.0, 5.0);
    try t.expect(cost.wide_row_ms > before_wide);
    try t.expect(cost.wide_row_ms < 16.0);
}

test "group spec policy: all-copy grouped tick skips GPU draft (draft_ms == 0), updates row_ms without poisoning cost.draft_ms or EpisodeGate" {
    const t = std.testing;
    const TestLines = struct {
        pub fn hasNewline(_: @This(), id: u32) bool {
            return id == 0;
        }
    };

    // Build an index with a strong 34-token repeating span followed by 10 continuation tokens.
    var idx = mtp_lookup.Index.init(t.allocator);
    defer idx.deinit();
    var prefix: [44]u32 = undefined;
    for (&prefix, 0..) |*v, i| v.* = @intCast(100 + i);
    try idx.extend(&prefix, TestLines{});
    // Append separator + matching 33-token prefix so t1 = prefix[33] yields suffix=34 >= STRONG_SUFFIX.
    try idx.extend(&.{ 9999, 9998 }, TestLines{});
    try idx.extend(prefix[0..33], TestLines{});
    const t1 = prefix[33];

    // 8 concurrent slots in cap=32, planned verify_rows_cap=6 (block=5): every slot hits copy.
    var backoffs: [8]mtp_lookup.CopyBackoff = @splat(.{});
    var drafts: [8][16]u32 = undefined;
    var copy_lens: [8]usize = undefined;
    var n_copy: usize = 0;
    for (0..8) |i| {
        const res = probeGroupCopy(&idx, t1, &backoffs[i], .{
            .verify_rows_cap = 6,
            .rem_tokens = 128,
            .cap = 32,
            .n = 8,
            .stage_max_d = 5,
            .min_d = 1,
            .copy_narrow = 7,
            .max_drafts_cap = 16,
            .copy_only = false,
        }, &drafts[i]);
        try t.expectEqual(@as(usize, 5), res.len);
        try t.expect(res.strong);
        try t.expectEqualSlices(u32, prefix[34..39], drafts[i][0..5]);
        copy_lens[n_copy] = res.len;
        n_copy += 1;
    }
    try t.expectEqual(@as(usize, 8), n_copy);
    // All 8 slots satisfied by copy -> n_dspark == 0 -> dsparkDraftCapWithCopy == 0 (draftBatch skipped, draft_ms = 0).
    try t.expectEqual(@as(usize, 0), dsparkDraftCapWithCopy(32, 8, 0, copy_lens[0..n_copy]));

    // Width allocation with strong copy probability gives all 8 slots 4 verify rows (total = 32).
    var gs: GroupSchedState = .{};
    gs.ensure(bounded_test_policy, true);
    gs.cost.observePlain(8, 44.0);
    gs.gates[8].serial_ms = 5.5;
    const draft_ms_before = gs.cost.draft_ms;
    const calib_seen_before = gs.calib.seen;

    const p_strong = gs.copy_accept.probability(true);
    try t.expectApproxEqAbs(@as(f32, 0.96), p_strong, 1e-5);
    var p_buf: [8][5]f32 = @splat(@splat(p_strong));
    var probs: [8][]const f32 = undefined;
    for (0..8) |i| probs[i] = &p_buf[i];
    const mins: [8]usize = @splat(1);
    const maxs: [8]usize = @splat(6);
    var out_rows: [8]usize = undefined;
    allocateGroupWidthsPiecewise(&gs.cost, 8, 32, &mins, &maxs, &probs, &out_rows);
    var sum_rows: usize = 0;
    for (out_rows) |w| {
        try t.expectEqual(@as(usize, 4), w);
        sum_rows += w;
    }
    try t.expectEqual(@as(usize, 32), sum_rows);

    // Observe all-copy verify tick with draft_ms = 0.0 and lookup_only = true:
    // updates row_ms and finish_ms from real trunk verify and advances gate.since_probe via observeLookup,
    // without poisoning draft_ms, EpisodeGate.ms/tokens/window, or calib.
    gs.observeVerifyWithLookup(8, 32, 0.0, 44.0 + 24.0 * 3.5, 1.2, 30, false, true, false);
    try t.expectEqual(@as(u32, 1), gs.cost.row_samples);
    try t.expect(gs.cost.row_ms > 2.5);
    try t.expectApproxEqAbs(@as(f64, 1.2), gs.cost.finish_ms, 1e-9);
    try t.expectApproxEqAbs(draft_ms_before, gs.cost.draft_ms, 1e-12);
    try t.expectEqual(@as(u32, 0), gs.gates[8].window);
    try t.expectEqual(@as(f64, 0.0), gs.gates[8].ms);
    try t.expectEqual(@as(u32, 30), gs.gates[8].since_probe);
    try t.expectEqual(calib_seen_before, gs.calib.seen);

    // CopyAcceptTracker updates smoothly on copy outcomes without touching gs.calib.
    for (0..8) |_| gs.copy_accept.observe(3, 3);
    try t.expect(gs.copy_accept.probability(false) > CopyAcceptTracker.prior_prob);
    try t.expectEqual(calib_seen_before, gs.calib.seen);
}

test "group spec policy: mixed copy + DSpark shrinks DSpark draft cap, respects cap <= 32, and supports copy-extension" {
    const t = std.testing;
    const TestLines = struct {
        pub fn hasNewline(_: @This(), id: u32) bool {
            return id == 0;
        }
    };

    // Mixed c=8, cap=32: 3 copy slots (5 drafts each) + 5 DSpark slots.
    // Fair share across 8 slots is 24/8 = 3, so copy slots reserve 3*3 = 9 drafts, leaving 15 for DSpark (3 each).
    try t.expectEqual(@as(usize, 15), dsparkDraftCapWithCopy(32, 8, 5, &.{ 5, 5, 5 }));
    // When copy_draft_lens is empty, matches groupDraftCap identically.
    try t.expectEqual(@as(usize, 24), dsparkDraftCapWithCopy(32, 8, 8, &.{}));
    try t.expectEqual(@as(usize, 10), dsparkDraftCapWithCopy(16, 10, 10, &.{}));
    // Mixed c=4, cap=32: 2 copy slots (5 drafts each) + 2 DSpark slots -> fair share = 7, copy reserves 10, DSpark gets 18.
    try t.expectEqual(@as(usize, 18), dsparkDraftCapWithCopy(32, 4, 2, &.{ 5, 5 }));
    // Tight cap=16, n=8, 4 copy + 4 DSpark -> floors at n_dspark = 4 so no DSpark slot gets width 0.
    try t.expectEqual(@as(usize, 4), dsparkDraftCapWithCopy(16, 8, 4, &.{ 5, 5, 5, 5 }));

    // Mixed verify allocation inside cap=32: 3 copy slots (p=0.96) + 5 DSpark slots (3 high @ 0.85, 2 low @ 0.30).
    var gs: GroupSchedState = .{};
    gs.ensure(bounded_test_policy, true);
    gs.cost.observePlain(8, 50.0);
    gs.cost.row_ms = 3.0;
    const p_copy = [_]f32{ 0.96, 0.96, 0.96, 0.96, 0.96 };
    const p_hi = [_]f32{ 0.85, 0.82, 0.80 };
    const p_lo = [_]f32{ 0.30, 0.25, 0.20 };
    const probs = [8][]const f32{ &p_copy, &p_copy, &p_copy, &p_hi, &p_hi, &p_hi, &p_lo, &p_lo };
    const mins: [8]usize = @splat(1);
    const maxs = [8]usize{ 6, 6, 6, 4, 4, 4, 4, 4 };
    var out: [8]usize = undefined;
    allocateGroupWidthsPiecewise(&gs.cost, 8, 32, &mins, &maxs, &probs, &out);
    var total_rows: usize = 0;
    for (out) |w| total_rows += w;
    try t.expect(total_rows <= 32);
    // Copy slots (q_5 = 0.96^5 = 0.815) get full 6 rows, high DSpark slots take 3 rows (q_3 = 0.558 < cutoff),
    // and low DSpark slots prune to 1 row: 3*6 + 3*3 + 2*1 = 29 <= 32.
    try t.expectEqual([8]usize{ 6, 6, 6, 3, 3, 3, 1, 1 }, out);

    // Copy-extension (`probeGroupCopyExtend`):
    var idx = mtp_lookup.Index.init(t.allocator);
    defer idx.deinit();
    var span: [30]u32 = undefined;
    for (&span, 0..) |*v, i| v.* = @intCast(500 + i);
    try idx.extend(&span, TestLines{});
    try idx.extend(&.{ 8888, 8887 }, TestLines{});
    // Put 6 matching tokens into committed history before the DSpark block starts at span[6].
    try idx.extend(span[0..6], TestLines{});

    // 1. Planned load (verify_rows_cap=6): 3-draft DSpark block (4 rows = span[6..10]) agrees 10 tokens back (>= MIN_SUFFIX=8)
    //    and extends by +2 free context tokens (span[10..12]) to reach verify_rows_cap = 6.
    var ext_plan: [16]u32 = undefined;
    const r_plan = probeGroupCopyExtend(&idx, span[6..10], 5, 6, 64, 32, 8, 16, &ext_plan);
    try t.expectEqual(@as(usize, 2), r_plan.len);
    try t.expectEqualSlices(u32, span[10..12], ext_plan[0..2]);

    // 2. Unplanned load (verify_rows_cap=16, c=2, cap=32): full 5-draft DSpark block (6 rows = span[6..12]) extends past
    //    block=5 by +5 free tokens (span[12..17]) up to 11 rows total.
    var ext_unplan: [16]u32 = undefined;
    const r_unplan = probeGroupCopyExtend(&idx, span[6..12], 5, 16, 64, 32, 2, 16, &ext_unplan);
    try t.expectEqual(@as(usize, 5), r_unplan.len);
    try t.expectEqualSlices(u32, span[12..17], ext_unplan[0..5]);

    // 3. Respects remaining token budget (`rem_tokens = 8` -> at most 2 extra rows past 6).
    const r_rem = probeGroupCopyExtend(&idx, span[6..12], 5, 16, 8, 32, 2, 16, &ext_unplan);
    try t.expectEqual(@as(usize, 2), r_rem.len);
    try t.expectEqualSlices(u32, span[12..14], ext_unplan[0..2]);
}

test "group spec policy: plain_gain does not starve high-confidence copy slots while bad copies decay and back off" {
    const t = std.testing;
    const TestLines = struct {
        pub fn hasNewline(_: @This(), id: u32) bool {
            return id == 0;
        }
    };

    // High row_ms regime (e.g. streamed SSD jitter): plain_ms[4]=55, row_ms=9.5 -> cutoff q > (4/55)*9.5 = 0.691.
    // Medium/low DSpark slots (p=0.55) get pruned to 1 row (plain_gain), while copy slots (p=0.92..0.96) keep speculating!
    var gs: GroupSchedState = .{};
    gs.ensure(bounded_test_policy, false);
    gs.cost.observePlain(4, 55.0);
    gs.cost.row_ms = 9.5;
    gs.cost.wide_row_ms = 9.5;

    const p_copy_strong = gs.copy_accept.probability(true);
    const p_copy_ord = gs.copy_accept.probability(false);
    const copy_s = [_]f32{ p_copy_strong, p_copy_strong, p_copy_strong, p_copy_strong, p_copy_strong };
    const copy_o = [_]f32{ p_copy_ord, p_copy_ord, p_copy_ord, p_copy_ord, p_copy_ord };
    const dspark_med = [_]f32{ 0.55, 0.50, 0.45, 0.40, 0.35 };
    const probs = [4][]const f32{ &copy_s, &copy_o, &dspark_med, &dspark_med };
    const mins: [4]usize = @splat(1);
    const maxs: [4]usize = @splat(6);
    var out: [4]usize = undefined;
    allocateGroupWidthsPiecewise(&gs.cost, 4, 32, &mins, &maxs, &probs, &out);
    try t.expect(out[0] >= 4); // strong copy slot NOT starved by plain_gain
    try t.expect(out[1] >= 3); // ordinary copy slot NOT starved by plain_gain
    try t.expectEqual(@as(usize, 1), out[2]); // genuinely unprofitable DSpark slot still pruned
    try t.expectEqual(@as(usize, 1), out[3]);

    // Repeated bad copy misses decay CopyAcceptTracker toward min_prob AND trigger CopyBackoff skip.
    var tracker: CopyAcceptTracker = .{};
    for (0..30) |_| tracker.observe(5, 0);
    try t.expect(tracker.probability(false) < 0.35);
    try t.expect(tracker.probability(false) >= CopyAcceptTracker.min_prob);

    // Non-finite / zero safety on CopyAcceptTracker.
    var bad: CopyAcceptTracker = .{ .hits = std.math.nan(f32), .trials = 1.0 };
    try t.expectEqual(CopyAcceptTracker.prior_prob, bad.probability(false));
    bad.observe(0, 5); // no-op

    // Backoff skip + copy_only during `.plain` cooldown + short/ambiguous match guards.
    var idx = mtp_lookup.Index.init(t.allocator);
    defer idx.deinit();
    var seq: [24]u32 = undefined;
    for (&seq, 0..) |*v, i| v.* = @intCast(200 + i);
    try idx.extend(&seq, TestLines{});
    try idx.extend(&.{7777}, TestLines{});
    // Match 18 tokens back (COPY_SUFFIX = 16), leaving 5 continuation tokens (seq[19..24]).
    try idx.extend(seq[0..18], TestLines{});

    var backoff: mtp_lookup.CopyBackoff = .{};
    for (0..6) |_| backoff.observeStage(3, 9.0); // 3 ms/tok stage baseline
    var buf: [16]u32 = undefined;
    const hit = probeGroupCopy(&idx, seq[18], &backoff, .{
        .verify_rows_cap = 6,
        .rem_tokens = 32,
        .cap = 32,
        .n = 4,
        .stage_max_d = 5,
        .min_d = 1,
        .copy_narrow = 7,
        .max_drafts_cap = 16,
    }, &buf);
    try t.expectEqual(@as(usize, 5), hit.len);
    try t.expect(!hit.strong);

    // Losing copy round triggers CopyBackoff (`owed = 1`): next probe skips without copying, then retries.
    backoff.observeCopy(5, 0, 15.0, 7);
    try t.expectEqual(@as(u32, 1), backoff.owed);
    const skipped = probeGroupCopy(&idx, seq[18], &backoff, .{
        .verify_rows_cap = 6,
        .rem_tokens = 32,
        .cap = 32,
        .n = 4,
        .stage_max_d = 5,
        .min_d = 1,
        .copy_narrow = 7,
        .max_drafts_cap = 16,
    }, &buf);
    try t.expectEqual(@as(usize, 0), skipped.len);
    const retried = probeGroupCopy(&idx, seq[18], &backoff, .{
        .verify_rows_cap = 6,
        .rem_tokens = 32,
        .cap = 32,
        .n = 4,
        .stage_max_d = 5,
        .min_d = 1,
        .copy_narrow = 7,
        .max_drafts_cap = 16,
    }, &buf);
    try t.expect(retried.len >= 2);

    // Remaining budget of 3 tokens (2 drafts max): rejected when stage_max_d=5 (min_copy=3), accepted when copy_only=true (min_copy=2)!
    const short_stage = probeGroupCopy(&idx, seq[18], &backoff, .{
        .verify_rows_cap = 6,
        .rem_tokens = 3,
        .cap = 32,
        .n = 4,
        .stage_max_d = 5,
        .min_d = 1,
        .copy_narrow = 7,
        .max_drafts_cap = 16,
        .copy_only = false,
    }, &buf);
    try t.expectEqual(@as(usize, 0), short_stage.len);
    const short_copy_only = probeGroupCopy(&idx, seq[18], &backoff, .{
        .verify_rows_cap = 6,
        .rem_tokens = 3,
        .cap = 32,
        .n = 4,
        .stage_max_d = 5,
        .min_d = 1,
        .copy_narrow = 7,
        .max_drafts_cap = 16,
        .copy_only = true,
    }, &buf);
    try t.expectEqual(@as(usize, 2), short_copy_only.len);
    try t.expectEqualSlices(u32, seq[19..21], buf[0..2]);
}

test "group spec policy: copy_only_gate respects 3-tick episode_reprice and advances .plain cooldown via observeLookup" {
    const t = std.testing;
    var gs: GroupSchedState = .{};
    gs.ensure(bounded_test_policy, true);

    // Put gates[8] into `.plain` cooldown (`retrial = 64`).
    gs.gates[8] = .{
        .cfg = .{ .episode_reprice = true },
        .mode = .plain,
        .ms = 560.0,
        .tokens = 80.0, // 7.0 ms/tok (loses to 5.0 ms/tok plain)
        .serial_ms = 5.0,
        .retrial = 64,
        .reprobe_scale = 8,
    };

    // Ticks 1..3 of `.plain` (plain_tokens = 0, 8, 16 < 24 = 3 * 8): copyOnlyAllowedDuringPlain is FALSE
    // so episode_reprice always runs 3 clean plain ticks first.
    try t.expect(!gs.copyOnlyAllowedDuringPlain(8));
    gs.observePlain(8, 40.0, null, false); // plain_tokens = 8
    try t.expect(!gs.copyOnlyAllowedDuringPlain(8));
    gs.observePlain(8, 40.0, null, false); // plain_tokens = 16 (captures reprice_first)
    try t.expect(!gs.copyOnlyAllowedDuringPlain(8));
    gs.observePlain(8, 40.0, null, false); // plain_tokens = 24 (completes reprice; still loses 7.0 > 5.0 * 1.05)
    try t.expectEqual(@TypeOf(gs.gates[8].mode).plain, gs.gates[8].mode);
    try t.expect(gs.copyOnlyAllowedDuringPlain(8));

    // Continuous copy-only ticks during `.plain` advance `plain_tokens` via `observeLookup` without distorting
    // `ms`/`tokens`, guaranteeing `.plain` exits cleanly to a `.rounds` trial instead of freezing forever.
    const ms_before = gs.gates[8].ms;
    const toks_before = gs.gates[8].tokens;
    var exited = false;
    for (0..10) |_| {
        if (gs.gates[8].next() == .round) {
            exited = true;
            break;
        }
        gs.observeVerifyWithLookup(8, 12, 0.0, 52.0, 1.0, 12, false, true, false);
    }
    try t.expect(exited);
    try t.expectEqual(@TypeOf(gs.gates[8].mode).rounds, gs.gates[8].mode);
    try t.expect(gs.gates[8].trial);
    try t.expectEqual(@as(f64, 0.0), gs.gates[8].ms); // reset for fresh trial
    try t.expect(ms_before > 0 and toks_before > 0);

    // Deferred PendingTickObs.verify preserves lookup_only through completePendingTick.
    gs.pending_tick_obs = .{ .verify = .{
        .n = 4,
        .total_rows = 12,
        .draft_ms = 0.0,
        .verify_only_ms = 32.0,
        .finish_overhead_ms = 1.0,
        .pre_ns = 33_000_000,
        .total_tokens = 11,
        .any_forced = false,
        .lookup_only = true,
        .epoch_moved = false,
    } };
    gs.completePendingTick(34_000_000);
    try t.expectEqual(@as(u32, 11), gs.gates[4].since_probe);
    try t.expectEqual(@as(u32, 0), gs.gates[4].window);
}

test "group spec policy: pruned all-copy ticks preserve plain_gain_streak through tick-8 maybeProbePlainGain" {
    const t = std.testing;
    var gs: GroupSchedState = .{};
    gs.ensure(bounded_test_policy, false);
    gs.cost.observePlain(4, 55.0);
    gs.gates[4].serial_ms = 55.0 / 4.0;
    // Extreme transient row_ms spike so even copy probability 0.92 gets pruned (cutoff = (4/55)*15 = 1.09 > 0.92).
    gs.cost.row_ms = 15.0;
    gs.cost.wide_row_ms = 15.0;

    const p92 = [_]f32{ 0.92, 0.92, 0.92, 0.92, 0.92 };
    const probs: [4][]const f32 = @splat(&p92);
    const mins: [4]usize = @splat(1);
    const maxs: [4]usize = @splat(6);

    var probed_tick: ?usize = null;
    for (0..GroupSchedState.plain_gain_probe_interval) |tick| {
        var out: [4]usize = @splat(1);
        allocateGroupWidthsPiecewise(&gs.cost, 4, 16, &mins, &maxs, &probs, &out);
        for (out) |w| try t.expectEqual(@as(usize, 1), w);
        if (gs.maybeProbePlainGain(4, 16, &maxs, &probs, &out)) {
            probed_tick = tick;
            var total_rows: usize = 0;
            for (out) |w| total_rows += w;
            try t.expect(total_rows >= 4 + GroupCost.minDenseExtraRows(4));
            // Probe re-measures real 4.0 ms/row via observeVerifyWithLookup(lookup_only = true).
            gs.observeVerifyWithLookup(4, total_rows, 0.0, 55.0 + @as(f64, @floatFromInt(total_rows - 4)) * 4.0, 1.0, @intCast(total_rows), false, true, false);
            break;
        }
        // Deferred lookup_plain path preserves plain_gain_streak instead of resetting it to 0.
        gs.pending_tick_obs = .{ .plain = .{ .n = 4, .round_draft_ms = null, .lookup_plain = true, .epoch_moved = false } };
        gs.completePendingTick(55_000_000);
        try t.expectEqual(@as(u32, @intCast(tick + 1)), gs.plain_gain_streak);
    }
    try t.expectEqual(@as(?usize, GroupSchedState.plain_gain_probe_interval - 1), probed_tick);
    try t.expectEqual(@as(u32, 1), gs.cost.row_samples);
    try t.expect(gs.cost.row_ms < 12.5); // real 4.0 ms/row probe pulled row_ms downward from 15.0 -> ~12.15 on sample 1
    try t.expect(gs.gates[4].since_probe >= 4 * (GroupSchedState.plain_gain_probe_interval - 1));
    try t.expectEqual(@as(u32, 0), gs.gates[4].window);
}

test "group spec policy: streamed outlier resistance prevents fwd=2112 plain_gain death spiral while preserving genuine slowdowns and bit-exact resident parity" {
    const t = std.testing;
    const streamed_policy: CostPolicy = .{
        .resident = .{ .base_ms = 24.0, .row_ms = 2.0, .draft_ms = 4.5, .cliff_rows = 0 },
        .streamed = .{
            .base_ms = 35.0,
            .row_ms = 5.0,
            .draft_ms = 5.0,
            .cliff_rows = 16,
            .plain_row_drift = 0.08,
            .outlier_cap_mult = 2.0,
        },
        .plain_row_drift = 0.02,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
    };

    // 1. Live failure mode: n=3, plain_ms[3]=60ms, steady 5 ms/row at 86.3% acceptance, hit by
    //    back-to-back 59.3 ms/row SSD cold-miss spikes (fwd=2112: rows=6, wall=238ms, fill=46.8ms)
    //    AND by a round-1 cold-start spike before steady-state fills the 5-sample window.
    {
        const mins3: [3]usize = @splat(1);
        const maxs3: [3]usize = @splat(4);
        const p86 = [_]f32{ 0.863, 0.863, 0.863 };
        const probs3: [3][]const f32 = @splat(&p86);

        // 1a. Steady 5 ms/row hit by 2 consecutive 59.3 ms/row spikes (with and without fill_ms):
        //     5-sample median rejects both spikes completely with zero plain_gain collapse.
        for ([_]bool{ false, true }) |with_fill| {
            var gs: GroupSchedState = .{};
            gs.ensure(streamed_policy, false);
            gs.cost.observePlain(3, 60.0);
            gs.gates[3].serial_ms = 20.0;

            for (0..4) |_| {
                const f: ?f64 = if (with_fill) 6.0 else null;
                gs.observeVerifyWithLookupFill(3, 6, 5.0, 60.0 + 3.0 * 5.0, 1.0, f, 5, false, false, false);
            }
            const before_spikes = gs.cost.row_ms;
            try t.expectApproxEqAbs(@as(f64, 5.0), before_spikes, 0.05);

            // Inject two back-to-back fwd=2112 spikes (rows=6, wall=238ms -> 59.33 ms/row raw, fill=46.8ms).
            const spike_fill: ?f64 = if (with_fill) 46.8 else null;
            gs.observeVerifyWithLookupFill(3, 6, 5.0, 238.0, 1.0, spike_fill, 5, false, false, false);
            gs.observeVerifyWithLookupFill(3, 6, 5.0, 230.0, 1.0, spike_fill, 5, false, false, false);
            try t.expectApproxEqAbs(before_spikes, gs.cost.row_ms, 0.05);

            var out3: [3]usize = undefined;
            allocateGroupWidthsPiecewise(&gs.cost, 3, 16, &mins3, &maxs3, &probs3, &out3);
            for (out3) |w| try t.expect(w >= 2);
        }

        // 1b. Cold-start spike on the VERY FIRST verify round (recent_len == 1, alpha == 0.25):
        //     raw EMA would jump 5.0 -> 18.58 ms/row (q_min=0.93 > 0.863 lockout!);
        //     winsorization caps the single-round jump to 6.25 ms/row -> zero lockout.
        var cold = GroupCost.forLoad(streamed_policy, false);
        cold.observePlain(3, 60.0);
        cold.observeVerify(3, 6, 238.0, 1.0, 5.0);
        try t.expectApproxEqAbs(@as(f64, 6.25), cold.row_ms, 1e-9);
        var out3: [3]usize = undefined;
        allocateGroupWidthsPiecewise(&cold, 3, 16, &mins3, &maxs3, &probs3, &out3);
        for (out3) |w| try t.expect(w >= 2);
        // Immediate clean round restores the window cleanly.
        cold.observeVerify(3, 6, 75.0, 1.0, 5.0);
        try t.expect(cold.row_ms < 6.1);

        // 1c. Excess fill_ms stripping: once steady fill (6ms on 6 rows = 1ms/row) is learned,
        //     a 3-round burst of moderate 36ms SSD fill spikes (wall=105ms) is stripped cleanly
        //     before median/EMA so row_ms stays near steady compute cost.
        var fill_cost = GroupCost.forLoad(streamed_policy, false);
        fill_cost.observePlain(3, 60.0);
        for (0..5) |_| fill_cost.observeVerifyWithFill(3, 6, 78.0, 1.0, 5.0, 6.0);
        for (0..3) |_| fill_cost.observeVerifyWithFill(3, 6, 108.0, 1.0, 5.0, 36.0);
        try t.expect(fill_cost.row_ms < 7.5);
    }

    // 2. Wide-regime (total_rows > cliff_rows) transient SSD spikes do not poison wide_row_ms,
    //    cliff_ms, or last_wide_excess.
    {
        var wide = GroupCost.forLoad(streamed_policy, false);
        wide.observePlain(8, 110.0);
        for (0..6) |_| wide.observeVerifyWithFill(8, 32, 110.0 + 24.0 * 7.5, 1.0, 5.0, 12.0);
        const wide_before = wide.wide_row_ms;
        const cliff_before = wide.cliff_ms;
        // Inject 2 massive wide SSD spikes (600ms -> 20.4 ms/row, fill=120ms).
        wide.observeVerifyWithFill(8, 32, 600.0, 1.0, 5.0, 120.0);
        wide.observeVerifyWithFill(8, 32, 580.0, 1.0, 5.0, 115.0);
        try t.expect(wide.wide_row_ms <= wide_before + 0.5);
        try t.expect(wide.cliff_ms <= cliff_before + 2.0);
    }

    // 2b. Wide-regime real hardware kernel cliff (`cliff = 60ms`, `wide_row_ms = 3.0`): varying wide batch
    //     widths (`M=32` and `M=20`) preserve exact `wide_row_ms` and `cliff_ms` without false outlier clipping,
    //     while SSD spikes on top of the cliff are still rejected.
    {
        var cliff_wide = GroupCost.forLoad(streamed_policy, false);
        cliff_wide.observePlain(8, 60.0);
        cliff_wide.cliff_ms = 60.0;
        cliff_wide.wide_row_ms = 3.0;
        cliff_wide.wide_samples = 6;
        cliff_wide.wide_slope_samples = 4;
        cliff_wide.wide_pair_samples = 2;
        for (0..4) |_| cliff_wide.observeVerifyWithFill(8, 32, 60.0 + 60.0 + 24.0 * 3.0, 1.0, 5.0, 12.0);
        // Switch to narrower wide batch M=20 (extra=12): raw_avg_slope=8.0 > 5.5, but net slope is 3.0.
        cliff_wide.observeVerifyWithFill(8, 20, 60.0 + 60.0 + 12.0 * 3.0, 1.0, 5.0, 6.0);
        try t.expectApproxEqAbs(@as(f64, 3.0), cliff_wide.wide_row_ms, 0.15);
        try t.expectApproxEqAbs(@as(f64, 60.0), cliff_wide.cliff_ms, 2.0);
        // Inject a massive SSD spike on M=20: rejected without poisoning wide_row_ms or cliff_ms.
        cliff_wide.observeVerifyWithFill(8, 20, 480.0, 1.0, 5.0, 120.0);
        try t.expect(cliff_wide.wide_row_ms <= 3.3);
        try t.expect(cliff_wide.cliff_ms <= 63.0);
    }

    // 3. Fast recovery via streamed plain_row_drift (0.08) + stale window reset on observePlain:
    //    even if a prolonged burst pushed row_ms to 18.0 with stale 18.0 samples in the window,
    //    plain_row_drift drops below the 86.3% cutoff (17.26) in 1-2 ticks and a clean verify
    //    sample pulls row_ms down immediately without being blocked by stale window entries.
    {
        var rec = GroupCost.forLoad(streamed_policy, false);
        rec.observePlain(3, 60.0);
        for (0..5) |_| _ = GroupCost.pushWindowMedian(&rec.recent_rows, &rec.recent_len, &rec.recent_idx, 18.0);
        rec.row_ms = 18.0;
        rec.row_samples = 4;

        rec.observePlain(3, 60.0);
        try t.expectEqual(@as(u8, 0), rec.recent_len);
        try t.expectApproxEqAbs(@as(f64, 18.0 + 0.08 * (5.0 - 18.0)), rec.row_ms, 1e-9);
        const after_plain = rec.row_ms; // 16.96 < 17.26 -> already exits plain_gain!
        try t.expect(after_plain < 17.26);
        rec.observeVerify(3, 6, 60.0 + 3.0 * 5.0, 1.0, 5.0);
        try t.expect(rec.row_ms < after_plain - 1.0);
    }

    // 4. Sustained genuine slowdown (every round truly 20 ms/row, including genuine steady fill_ms):
    //    converges row_ms upward cleanly and triggers plain_gain at 86% acceptance (no blind disable!).
    {
        const mins3: [3]usize = @splat(1);
        const maxs3: [3]usize = @splat(4);
        const p86 = [_]f32{ 0.86, 0.86, 0.86 };
        const probs3: [3][]const f32 = @splat(&p86);

        var slow = GroupCost.forLoad(streamed_policy, false);
        slow.observePlain(3, 60.0);
        for (0..30) |_| {
            // Every round genuinely takes 60 + 3*20 = 120ms with genuine 36ms steady SSD fill.
            slow.observeVerifyWithFill(3, 6, 120.0, 1.0, 5.0, 36.0);
        }
        try t.expect(slow.row_ms > 17.5);
        var out3: [3]usize = undefined;
        allocateGroupWidthsPiecewise(&slow, 3, 16, &mins3, &maxs3, &probs3, &out3);
        try t.expectEqual([3]usize{ 1, 1, 1 }, out3);
    }

    // 5. Full-resident policy behavior is 100% bit-identical to a baseline policy with default fields,
    //    even if observeVerifyWithFill is called with non-null fill_ms.
    {
        const baseline_policy: CostPolicy = .{
            .resident = .{ .base_ms = 24.0, .row_ms = 2.0, .draft_ms = 4.5, .cliff_rows = 0 },
            .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0, .cliff_rows = 16 },
            .plain_row_drift = 0.02,
            .require_measured_plain = true,
            .guard_sparse_verify = true,
            .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
        };
        var res_new = GroupCost.forLoad(streamed_policy, true);
        var res_old = GroupCost.forLoad(baseline_policy, true);
        try t.expectEqual(@as(f64, 0.0), res_new.outlier_cap_mult);
        try t.expectEqual(res_old.plain_row_drift, res_new.plain_row_drift);

        res_new.observePlain(4, 38.0);
        res_old.observePlain(4, 38.0);
        const seq = [_]struct { rows: usize, ms: f64, fill: ?f64 }{
            .{ .rows = 12, .ms = 62.0, .fill = 5.0 },
            .{ .rows = 16, .ms = 180.0, .fill = 45.0 },
            .{ .rows = 12, .ms = 60.0, .fill = 0.0 },
        };
        for (seq) |s| {
            res_new.observeVerifyWithFill(4, s.rows, s.ms, 1.0, 4.5, s.fill);
            res_old.observeVerify(4, s.rows, s.ms, 1.0, 4.5);
            try t.expectEqual(res_old.row_ms, res_new.row_ms);
            try t.expectEqual(res_old.wide_row_ms, res_new.wide_row_ms);
            try t.expectEqual(res_old.cliff_ms, res_new.cliff_ms);
        }
        res_new.observePlain(4, 39.0);
        res_old.observePlain(4, 39.0);
        try t.expectEqual(res_old.row_ms, res_new.row_ms);
        try t.expectEqual(res_old.plain_ms[4], res_new.plain_ms[4]);
        try t.expectEqual(@as(u8, 0), res_new.recent_len);
        try t.expectEqual(@as(u32, 0), res_new.fill_samples);
    }

    // 6. PendingTickObs.verify preserves fill_ms through completePendingTick.
    {
        var gs: GroupSchedState = .{};
        gs.ensure(streamed_policy, false);
        gs.cost.observePlain(3, 60.0);
        gs.gates[3].serial_ms = 20.0;
        for (0..3) |_| {
            gs.pending_tick_obs = .{ .verify = .{
                .n = 3,
                .total_rows = 6,
                .draft_ms = 5.0,
                .verify_only_ms = 78.0,
                .finish_overhead_ms = 1.0,
                .fill_ms = 6.0,
                .pre_ns = 84_000_000,
                .total_tokens = 5,
                .any_forced = false,
                .epoch_moved = false,
            } };
            gs.completePendingTick(85_000_000);
        }
        try t.expectEqual(@as(u32, 3), gs.cost.fill_samples);
        try t.expectApproxEqAbs(@as(f64, 1.0), gs.cost.fill_row_ms, 0.05);

        // Non-finite or negative fill_ms is ignored safely without corrupting fill_row_ms or row_ms.
        for ([_]f64{ std.math.nan(f64), std.math.inf(f64), -5.0 }) |bad_fill| {
            gs.cost.observeVerifyWithFill(3, 6, 78.0, 1.0, 5.0, bad_fill);
        }
        try t.expectEqual(@as(u32, 3), gs.cost.fill_samples);
        try t.expect(std.math.isFinite(gs.cost.fill_row_ms));
        try t.expect(std.math.isFinite(gs.cost.row_ms));
    }
}

test "group spec policy: Wave-4B stripExcessFill isolates rows=8 14.1ms SSD thrash and keeps row_ms ~11.8ms for rows=4..6" {
    const t = std.testing;
    const wave3_policy: CostPolicy = .{
        .resident = .{ .base_ms = 24.0, .row_ms = 2.0, .draft_ms = 4.5, .cliff_rows = 0 },
        .streamed = .{
            .base_ms = 35.0,
            .row_ms = 5.0,
            .draft_ms = 5.4,
            .cliff_rows = 16,
            .plain_row_drift = 0.08,
            .outlier_cap_mult = 2.0,
        },
        .plain_row_drift = 0.02,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
    };

    // 1. Live Wave-3 DS4.1 B=3 curve:
    //    rows=3 (plain): 63.1ms fill=3.4ms
    //    rows=6 (+3):    98.6ms fill=4.2ms (true slope 11.83 ms/row -> q_min = 0.562)
    //    rows=8 (+5):   139.3ms fill=14.1ms (non-linear SSD thrash!)
    //    Even with frequent rows=8 rounds mixed in, fill_row_ms stays pinned at ~0.70 ms/row and
    //    GroupCost.row_ms stays in [11.5, 12.2] ms/row instead of drifting up to 14-15 ms/row.
    {
        var cost = GroupCost.forLoad(wave3_policy, false);
        try t.expect(cost.stream_mode);
        cost.observePlainWithFill(3, 63.1, 3.4);
        try t.expect(cost.plainReady(3));
        try t.expect(!cost.verifyReady());
        try t.expectApproxEqAbs(@as(f64, 3.4), cost.plain_fill_ms[3], 1e-9);

        // Warm up steady rows=6 slope, then run a realistic mix (3x rows=6, 2x rows=8 repeating).
        for (0..20) |_| cost.observeVerifyWithFill(3, 6, 98.6, 1.0, 5.4, 4.2);
        try t.expect(cost.verifyReady());
        for (0..30) |step| {
            if (step % 5 < 3) {
                cost.observeVerifyWithFill(3, 6, 98.6, 1.0, 5.4, 4.2);
            } else {
                cost.observeVerifyWithFill(3, 8, 139.3, 1.0, 5.4, 14.1);
            }
        }
        try t.expectApproxEqAbs(@as(f64, 0.70), cost.fill_row_ms, 0.05);
        try t.expect(cost.row_ms >= 11.5 and cost.row_ms <= 12.2);
        // Profitable p=0.65 drafts at rows=6 stay approved (q_min ~ 0.56 < 0.65).
        const q_min = cost.minRowAcceptProb(3);
        try t.expect(q_min >= 0.54 and q_min <= 0.59);

        const mins3: [3]usize = @splat(1);
        const maxs3: [3]usize = @splat(4);
        const p65 = [_]f32{ 0.65, 0.45, 0.35 };
        const probs65: [3][]const f32 = @splat(&p65);
        var out3: [3]usize = undefined;
        allocateGroupWidthsPiecewise(&cost, 3, 16, &mins3, &maxs3, &probs65, &out3);
        try t.expectEqual([3]usize{ 2, 2, 2 }, out3);
    }

    // 2. Cold-start rows=8 on round 1 still strips excess fill via plain_fill_ms[3] = 3.4ms.
    {
        var cold = GroupCost.forLoad(wave3_policy, false);
        cold.observePlainWithFill(3, 63.1, 3.4);
        cold.observeVerifyWithFill(3, 8, 139.3, 1.0, 5.4, 14.1);
        // Plain-scaled baseline = 3.4 * 8 / 3 = 9.07ms + 1.0ms = 10.07ms -> strips ~4.03ms on round 1.
        try t.expect(cold.row_ms < 7.6);
    }

    // 3. Full-resident load (`resident = true`) keeps `stream_mode == false` and ignores plain_fill_ms / stripExcessFill.
    {
        var res = GroupCost.forLoad(wave3_policy, true);
        try t.expect(!res.stream_mode);
        res.observePlainWithFill(3, 30.0, 3.4);
        try t.expectEqual(@as(f64, 0.0), res.plain_fill_ms[3]);
        res.observeVerifyWithFill(3, 6, 36.0, 1.0, 4.5, 14.1);
        try t.expectEqual(@as(u32, 0), res.fill_samples);
    }
}

test "group spec policy: Wave-4B streamed pre-draft batch/slot gating, draft_ms gate, anti-death-spiral probe, and resident parity" {
    const t = std.testing;
    const wave3_policy: CostPolicy = .{
        .resident = .{ .base_ms = 24.0, .row_ms = 2.0, .draft_ms = 4.5, .cliff_rows = 0 },
        .streamed = .{
            .base_ms = 35.0,
            .row_ms = 5.0,
            .draft_ms = 5.4,
            .cliff_rows = 16,
            .plain_row_drift = 0.08,
            .outlier_cap_mult = 2.0,
        },
        .plain_row_drift = 0.02,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
    };

    // 1. Full-resident model: pre-draft gating is ALWAYS disabled and plain_gain_probe_interval stays 8.
    {
        var gs_res: GroupSchedState = .{};
        gs_res.ensure(wave3_policy, true);
        gs_res.cost.observePlain(3, 30.0);
        gs_res.cost.observeVerify(3, 6, 36.0, 1.0, 4.5);
        try t.expect(!gs_res.predraftGatingReady(3));
        try t.expectEqual(GroupSchedState.plain_gain_probe_interval, gs_res.plainGainProbeInterval());
        try t.expect(!gs_res.shouldSkipPredraftBatch(3, 16, &.{ 0.10, 0.10, 0.10 }, &.{ 5, 5, 5 }, false));
        try t.expectEqual(@as(f64, 0.0), gs_res.predraftSlotMinPrior(3, false));
    }

    // 2. Streamed B=3: calibrated plain=63.1ms, row_ms=11.83ms, draft_ms=5.4ms -> q_min=0.562, q_draft=0.257.
    var gs: GroupSchedState = .{};
    gs.ensure(wave3_policy, false);
    gs.cost.observePlainWithFill(3, 63.1, 3.4);
    gs.gates[3].serial_ms = 63.1 / 3.0;
    // Before first verify sample, predraft gating stays unarmed.
    try t.expect(!gs.predraftGatingReady(3));
    try t.expect(!gs.shouldSkipPredraftBatch(3, 16, &.{ 0.30, 0.30, 0.30 }, &.{ 5, 5, 5 }, false));

    gs.cost.row_ms = 11.83;
    gs.cost.row_samples = 8;
    gs.cost.draft_ms = 5.4;
    try t.expect(gs.predraftGatingReady(3));
    try t.expectEqual(GroupSchedState.streamed_plain_gain_probe_interval, gs.plainGainProbeInterval());

    // 2a. allocationBeatsPlainWithDraft: rejects unprofitable rows=4 (5.4 + 74.93 = 80.33ms for 3.65 tok = 45.4 tok/s
    //     < plain 47.5 tok/s), approves profitable rows=6 (p=0.65..0.85), and allows zero-draft all-copy (draft_ms=0).
    const p65 = [_]f32{ 0.65, 0.40, 0.30 };
    const p40 = [_]f32{ 0.40, 0.30, 0.20 };
    const p85 = [_]f32{ 0.85, 0.80, 0.75 };
    try t.expect(!allocationBeatsPlainWithDraft(&gs.cost, 3, &.{ 2, 1, 1 }, &.{ &p65, &p40, &p40 }, 5.4));
    try t.expect(allocationBeatsPlainWithDraft(&gs.cost, 3, &.{ 2, 1, 1 }, &.{ &p65, &p40, &p40 }, 0.0)); // all-copy
    try t.expect(allocationBeatsPlainWithDraft(&gs.cost, 3, &.{ 2, 2, 2 }, &.{ &p65, &p65, &p65 }, 5.4));
    try t.expect(allocationBeatsPlainWithDraft(&gs.cost, 3, &.{ 2, 2, 2 }, &.{ &p85, &p85, &p85 }, 5.4));

    // 2b. Pre-draft batch gating skips low-prior & marginal single-slot batches for 9/10 ticks, probes on tick 10,
    //     and unshields EpisodeGate on failed pre-draft probe.
    const low_priors = [_]f32{ 0.42, 0.40, 0.38 };
    const max5 = [_]usize{ 5, 5, 5 };
    var skipped: usize = 0;
    var probed: usize = 0;
    for (0..GroupSchedState.predraft_probe_interval) |tick| {
        const skip = gs.shouldSkipPredraftBatch(3, 16, &low_priors, &max5, false);
        if (tick + 1 < GroupSchedState.predraft_probe_interval) {
            try t.expect(skip);
            skipped += 1;
            // Deferred predraft_plain updates plain_ms + plain_fill_ms while preserving predraft_skip_streak.
            gs.pending_tick_obs = .{ .plain = .{
                .n = 3,
                .round_draft_ms = null,
                .fill_ms = 3.4,
                .predraft_plain = true,
                .epoch_moved = false,
            } };
            gs.completePendingTick(63_100_000);
            try t.expectEqual(@as(u32, @intCast(tick + 1)), gs.predraft_skip_streak);
            try t.expectApproxEqAbs(@as(f64, 11.83), gs.cost.row_ms, 1e-9);
        } else {
            try t.expect(!skip);
            try t.expect(gs.predraft_probed);
            // Periodic probe forces min_prior = 0.0 so ALL slots get drafted.
            try t.expectEqual(@as(f64, 0.0), gs.predraftSlotMinPrior(3, false));
            probed += 1;
            // Failed probe bypasses shield_probe and feeds EpisodeGate immediately.
            gs.plain_gain_streak = 1;
            gs.observePlain(3, 63.1, 5.4, false);
            try t.expectEqual(@as(u32, 1), gs.gates[3].window);
            try t.expect(!gs.predraft_probed);
        }
    }
    try t.expectEqual(@as(usize, GroupSchedState.predraft_probe_interval - 1), skipped);
    try t.expectEqual(@as(usize, 1), probed);

    // 2c. Marginal single-slot prior ([0.65, 0.40, 0.35]) skips drafting; profitable 3x0.65 or 1x0.85+2x0.35 drafts immediately.
    try t.expect(gs.shouldSkipPredraftBatch(3, 16, &.{ 0.65, 0.40, 0.35 }, &max5, false));
    try t.expect(!gs.shouldSkipPredraftBatch(3, 16, &.{ 0.65, 0.65, 0.65 }, &max5, false));
    try t.expectEqual(@as(u32, 0), gs.predraft_skip_streak);
    try t.expect(!gs.shouldSkipPredraftBatch(3, 16, &.{ 0.85, 0.35, 0.35 }, &max5, false));

    // 2d. Batch change resets predraft_skip_streak immediately (anti-death-spiral when a new request joins).
    _ = gs.shouldSkipPredraftBatch(3, 16, &low_priors, &max5, false);
    try t.expectEqual(@as(u32, 1), gs.predraft_skip_streak);
    gs.resetGateOnBatchChange(3, 0xCAFE_BABE);
    try t.expectEqual(@as(u32, 0), gs.predraft_skip_streak);

    // 2e. Periodic per-slot exploration returns 0.0 every predraft_probe_interval ticks so suppressed low-prior
    //     slots in mixed batches re-enter speculation when their context shifts.
    var slot_zero_probes: usize = 0;
    for (0..GroupSchedState.predraft_probe_interval) |_| {
        const floor = gs.predraftSlotMinPrior(3, false);
        if (floor == 0.0) {
            slot_zero_probes += 1;
        } else {
            try t.expectApproxEqAbs(gs.cost.minRowAcceptProb(3) * GroupSchedState.predraft_slot_margin, floor, 1e-9);
        }
    }
    try t.expectEqual(@as(usize, 1), slot_zero_probes);

    // 2f. Anti-double-lockout on EpisodeGate `.plain` -> `trial` exit: tick 1 (`trial and window == 0`) probes
    //     immediately instead of skipping 9 more ticks on stale pre-cooldown priors, then resumes skipping at window >= 1.
    gs.gates[3].mode = .plain;
    gs.gates[3].plain_tokens = gs.gates[3].retrial;
    gs.resetPredraftGate();
    try t.expectEqual(spec_cost_gate.Action.round, gs.gates[3].next());
    try t.expect(gs.gates[3].trial and gs.gates[3].window == 0);
    try t.expect(!gs.shouldSkipPredraftBatch(3, 16, &low_priors, &max5, false));
    try t.expect(gs.predraft_probed);
    try t.expectEqual(@as(f64, 0.0), gs.predraftSlotMinPrior(3, false));
    // Once tick 1 completes and advances `window` to 1, subsequent low-prior ticks skip normally.
    gs.observePlainWithFill(3, 63.1, 3.4, 5.4, false);
    try t.expectEqual(@as(u32, 1), gs.gates[3].window);
    try t.expect(!gs.predraft_probed);
    try t.expect(gs.shouldSkipPredraftBatch(3, 16, &low_priors, &max5, false));

    // 2g. `observePlainPredraft` advances `since_probe` (preventing stale `serial_ms` over long stretches),
    //     preserves `row_ms` when `q_min <= 0.85`, decays `row_ms` when `q_min > 0.85`, and `completePendingTick(0)`
    //     clears stale probe flags.
    const sp_before = gs.gates[3].since_probe;
    gs.observePlainPredraft(3, 63.1, 3.4, false);
    try t.expectEqual(sp_before + 3, gs.gates[3].since_probe);
    gs.cost.row_ms = 20.0; // q_min = 3/63.1 * 20.0 = 0.95 > 0.85 lockout territory
    gs.observePlainPredraft(3, 63.1, 3.4, false);
    try t.expect(gs.cost.row_ms < 20.0);

    gs.predraft_probed = true;
    gs.plain_gain_probed = true;
    gs.pending_tick_obs = .{ .plain = .{ .n = 3, .round_draft_ms = 5.4, .epoch_moved = false } };
    gs.completePendingTick(0);
    try t.expect(!gs.predraft_probed);
    try t.expect(!gs.plain_gain_probed);

    // 2h. Cold-start round-1 massive SSD fill spike does NOT poison `fill_row_ms` for round 2 when `plain_fill_ms[n]` is known,
    //     while a genuinely sustained SSD-bound load still converges upward.
    {
        var cold = GroupCost.forLoad(wave3_policy, false);
        cold.observePlainWithFill(3, 63.1, 3.4); // 1.133 ms/row baseline
        cold.observeVerifyWithFill(3, 6, 63.1 + 3.0 * 11.8 + 120.0, 1.0, 5.4, 120.0);
        try t.expect(cold.fill_row_ms <= 1.2);
        // Second consecutive cold-miss spike is still stripped instead of escaping via poisoned `fill_row_ms = 20.0`.
        cold.observeVerifyWithFill(3, 6, 63.1 + 3.0 * 11.8 + 120.0, 1.0, 5.4, 120.0);
        try t.expect(cold.row_ms < 14.0);

        // Genuine SSD-bound load (`plain_fill_ms[3] = 18.0` -> 6.0 ms/row) initializes at 6.0 immediately,
        // and a 5.3x regime shift from `plain_fill_ms[3] = 3.4` to sustained `fill_ms = 36.0` still converges upward.
        var ssd_steady = GroupCost.forLoad(wave3_policy, false);
        ssd_steady.observePlainWithFill(3, 80.0, 18.0);
        ssd_steady.observeVerifyWithFill(3, 6, 80.0 + 3.0 * 12.0 + 18.0, 1.0, 5.4, 36.0);
        try t.expectApproxEqAbs(@as(f64, 6.0), ssd_steady.fill_row_ms, 1e-6);

        var ssd_shift = GroupCost.forLoad(wave3_policy, false);
        ssd_shift.observePlainWithFill(3, 63.1, 3.4);
        for (0..45) |_| ssd_shift.observeVerifyWithFill(3, 6, 63.1 + 3.0 * 12.0 + 36.0, 1.0, 5.4, 36.0);
        try t.expect(ssd_shift.fill_row_ms > 5.2);
    }

    // 2i. Slice-bounds and non-finite guards on `expectedAllocationRateWithDraft` / `allocationBeatsPlainWithDraft`.
    try t.expectEqual(@as(f64, 0.0), expectedAllocationRateWithDraft(&gs.cost, 3, &.{ 2, 2 }, &.{ &p65, &p65, &p65 }, 5.4));
    try t.expect(!allocationBeatsPlainWithDraft(&gs.cost, 3, &.{ 2, 2 }, &.{ &p65, &p65, &p65 }, 5.4));
    try t.expect(!allocationBeatsPlainWithDraft(&gs.cost, 3, &.{ 2, 2, 2 }, &.{ &p65, &p65 }, std.math.nan(f64)));
}

test "group_spec_policy: warm-cache zero plain_fill_ms is tracked for round-1 excess fill stripping and EMA smoothing" {
    const t = std.testing;
    const policy: CostPolicy = .{
        .resident = .{ .base_ms = 12.5, .row_ms = 3.8, .draft_ms = 4.0 },
        .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0, .plain_row_drift = 0.08, .outlier_cap_mult = 2.0 },
    };

    // 1. Warm streamed cache observes plain fill_ms == 0.0: a round-1 verify cold-miss spike (120 ms)
    //    must be stripped against the 0.0 baseline instead of poisoning fill_row_ms to 20.0.
    var warm = GroupCost.forLoad(policy, false);
    warm.observePlainWithFill(3, 60.0, 0.0);
    try t.expect(warm.plainFillSeen(3));
    warm.observeVerifyWithFill(3, 6, 60.0 + 3.0 * 10.0 + 120.0, 1.0, 5.0, 120.0);
    try t.expect(warm.fill_row_ms <= 0.25 + 1e-9);
    try t.expect(warm.row_ms < 12.0);

    // 2. Subsequent single plain SSD spike after warm 0.0 plain ticks must smooth with 0.2 EMA weight
    //    rather than overwriting plain_fill_ms[3] at 100%.
    warm.observePlainWithFill(3, 70.0, 10.0);
    try t.expectApproxEqAbs(@as(f64, 2.0), warm.plain_fill_ms[3], 1e-9);
}

test "group_spec_policy: sparse downward recovery breaks inflated deadlock without jitter ratchet or fast-policy collapse" {
    const t = std.testing;
    const bounded_policy: CostPolicy = .{
        .resident = .{ .base_ms = 24.0, .row_ms = 2.0, .draft_ms = 4.5, .cliff_rows = 0 },
        .streamed = .{
            .base_ms = 35.0,
            .row_ms = 5.0,
            .draft_ms = 5.0,
            .cliff_rows = 16,
            .plain_row_drift = 0.08,
            .outlier_cap_mult = 2.0,
        },
        .plain_row_drift = 0.02,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
    };

    // (a) Inflated `row_ms` deadlock recovery at c=4 `[2,2,1,1]` (`extra_rows = 2 < minDenseExtraRows(4) = 3`):
    //     sustained fast sparse verify rounds pull `row_ms` down toward `prior_row_ms = 5.0` without touching `row_samples`.
    {
        var cost = GroupCost.forLoad(bounded_policy, false);
        cost.observePlain(4, 55.0);
        cost.row_ms = 14.0;
        cost.wide_row_ms = 14.0;
        // First two sparse ticks only populate the rolling window (no premature drop).
        for (0..2) |_| cost.observeVerify(4, 6, 55.0 + 2.0 * 4.0, 0.5, 5.0);
        try t.expectApproxEqAbs(@as(f64, 14.0), cost.row_ms, 1e-9);
        try t.expectEqual(@as(u32, 0), cost.row_samples);
        // Sustained fast sparse ticks recover smoothly down toward `prior_row_ms = 5.0` (never below it).
        for (0..20) |_| cost.observeVerify(4, 6, 55.0 + 2.0 * 4.0, 0.5, 5.0);
        try t.expect(cost.row_ms < 7.0);
        try t.expect(cost.row_ms >= cost.prior_row_ms - 1e-9);
        try t.expectEqual(@as(u32, 0), cost.row_samples);
        try t.expect(!cost.verifyReady());
    }

    // (b) Zero-mean jitter on steady sparse c=4 (`extra=2`) and c=8 (`extra=4 < minDenseExtraRows(8)=6`)
    //     must NOT ratchet `row_ms` down when true slope equals current `row_ms`.
    for ([_]struct { n: usize, total: usize }{
        .{ .n = 4, .total = 6 },
        .{ .n = 8, .total = 12 },
    }) |case| {
        var cost = GroupCost.forLoad(bounded_policy, false);
        cost.observePlain(case.n, 60.0);
        cost.row_ms = 8.0; // above prior_row_ms=5.0 so recovery window is active
        cost.wide_row_ms = 8.0;
        const extra: f64 = @floatFromInt(case.total - case.n);
        const jitter = [_]f64{ -3.0, 3.0, -2.5, 2.5, -1.5, 1.5 };
        for (0..60) |step| {
            const v_ms = 60.0 + extra * 8.0 + jitter[step % jitter.len];
            cost.observeVerify(case.n, case.total, v_ms, 0.5, 5.0);
        }
        try t.expectApproxEqAbs(@as(f64, 8.0), cost.row_ms, 1e-9);
        try t.expectEqual(@as(u32, 0), cost.row_samples);
    }

    // (c) Single fast sparse tick at `row_samples == 0` on default `.fast` policy (`stepAlpha(1) == 1.0`)
    //     must NOT collapse `row_ms` to 0.05 or flip `verifyReady()`.
    {
        const fast_policy: CostPolicy = .{
            .resident = .{ .base_ms = 24.0, .row_ms = 2.0, .draft_ms = 4.5, .cliff_rows = 0 },
            .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0, .cliff_rows = 16, .outlier_cap_mult = 2.0 },
            .require_measured_plain = true,
            .guard_sparse_verify = true,
            .row_alpha = CostPolicy.default.row_alpha, // .fast
        };
        var cost = GroupCost.forLoad(fast_policy, false);
        cost.observePlain(4, 55.0);
        cost.row_ms = 12.0;
        cost.wide_row_ms = 12.0;
        // Single fast sparse tick (`verify_only_ms <= base_n` -> raw_sample clamps to 0.05).
        cost.observeVerify(4, 6, 54.0, 0.5, 5.0);
        try t.expectApproxEqAbs(@as(f64, 12.0), cost.row_ms, 1e-9);
        try t.expectEqual(@as(u32, 0), cost.row_samples);
        try t.expect(!cost.verifyReady());
        // Even 3 consecutive fast sparse ticks step by at most 0.2 toward `prior_row_ms = 5.0` (never 0.05) and keep `verifyReady() == false`.
        cost.observeVerify(4, 6, 54.0, 0.5, 5.0);
        cost.observeVerify(4, 6, 54.0, 0.5, 5.0);
        try t.expectApproxEqAbs(@as(f64, 12.0 * 0.8 + 5.0 * 0.2), cost.row_ms, 1e-9);
        try t.expectEqual(@as(u32, 0), cost.row_samples);
        try t.expect(!cost.verifyReady());
    }
}

test "joinedGroupProbeSlots clamps max_batch_slots == 0 and oversized bounds cleanly" {
    const t = std.testing;
    var out: [max_rows]usize = @splat(0);
    try t.expectEqual(@as(usize, 0), joinedGroupProbeSlots(16, 0, &out).len);
    try t.expectEqual(@as(usize, 0), joinedGroupProbeSlots(16, 1, &out).len);
    const wide = joinedGroupProbeSlots(256, 128, &out);
    try t.expectEqual(max_rows, wide.len);
    try t.expectEqual(@as(usize, 2), wide[0]);
    try t.expectEqual(@as(usize, max_rows + 1), wide[wide.len - 1]);
}
