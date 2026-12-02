//! Shared, MLX-free grouped-speculation policy: marginal-gain verify width allocator, online linear batch
//! row-cost model (`GroupCost` parameterized by `CostPolicy`), plain-tick classifier, and per-model
//! grouped-scheduler state (`GroupSchedState`). Pure data, host tier.
const std = @import("std");
const spec_cost_gate = @import("spec_cost_gate.zig");
const dflash_policy = @import("dflash_policy.zig");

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
    const max_sl = @min(joined / 2, max_batch_slots);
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
    while (total_rows < cap) {
        var best_i: ?usize = null;
        var best_q: f64 = 0;
        for (0..n) |i| {
            const next_j = out_rows[i] - 1;
            if (out_rows[i] >= max_rows_slot[i] or next_j >= probs[i].len) continue;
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

/// Initial latency priors (ms) for a grouped-speculation load class (resident or streamed).
pub const CostPriors = struct {
    base_ms: f64,
    row_ms: f64,
    draft_ms: f64,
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
    /// Per-plain-tick drift pulling `row_ms` toward its load prior (`0` disables drift).
    plain_row_drift: f64 = 0.0,
    /// Require a measured `plain_ms[n] > 0` before fitting `row_ms` from verify batches.
    require_measured_plain: bool = false,
    /// Skip sparse verify rounds (`extra_rows < max(2, (n * 3) / 4)`) when fitting `row_ms`.
    guard_sparse_verify: bool = false,
    /// Adaptation step-size schedule for `row_ms`.
    row_alpha: RowAlpha = .{ .fast = .{} },

    pub const default: CostPolicy = .{
        .resident = .{ .base_ms = 12.5, .row_ms = 3.8, .draft_ms = 4.0 },
        .streamed = .{ .base_ms = 35.0, .row_ms = 14.0, .draft_ms = 5.0 },
    };
};

/// Online linear batch row-cost model for grouped speculative verify width allocation.
pub const GroupCost = struct {
    policy: CostPolicy = CostPolicy.default,
    base_ms: f64 = CostPolicy.default.resident.base_ms,
    row_ms: f64 = CostPolicy.default.resident.row_ms,
    prior_row_ms: f64 = CostPolicy.default.resident.row_ms,
    draft_ms: f64 = CostPolicy.default.resident.draft_ms,
    finish_ms: f64 = 0,
    row_samples: u32 = 0,
    plain_ms: [max_rows + 1]f64 = @splat(0),

    pub fn forLoad(policy: CostPolicy, resident: bool) GroupCost {
        const p = if (resident) policy.resident else policy.streamed;
        return .{
            .policy = policy,
            .base_ms = p.base_ms,
            .row_ms = p.row_ms,
            .prior_row_ms = p.row_ms,
            .draft_ms = p.draft_ms,
        };
    }

    pub fn observePlain(self: *GroupCost, n: usize, ms: f64) void {
        if (!std.math.isFinite(ms) or ms <= 0 or n == 0 or n > max_rows) return;
        self.plain_ms[n] = if (self.plain_ms[n] > 0) 0.8 * self.plain_ms[n] + 0.2 * ms else ms;
        if (self.policy.plain_row_drift > 0) {
            // Gently drift `row_ms` toward its load prior during plain stretches so outlier verify batches never
            // lock out future speculative rounds indefinitely (mirroring `drafter_rows.Cost.tick`).
            self.row_ms += self.policy.plain_row_drift * (self.prior_row_ms - self.row_ms);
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
        if (n == 0 or n > max_rows) return;
        if (std.math.isFinite(draft_ms) and draft_ms > 0) self.draft_ms = 0.8 * self.draft_ms + 0.2 * draft_ms;
        if (std.math.isFinite(finish_overhead_ms) and finish_overhead_ms >= 0) {
            self.finish_ms = if (self.finish_ms > 0) 0.8 * self.finish_ms + 0.2 * finish_overhead_ms else finish_overhead_ms;
        }
        if (!std.math.isFinite(verify_only_ms) or verify_only_ms <= 0 or total_rows <= n) return;
        if (self.policy.require_measured_plain and self.plain_ms[n] == 0) return;
        const extra_rows = total_rows - n;
        if (self.policy.guard_sparse_verify and extra_rows < @max(@as(usize, 2), (n * 3) / 4)) return;
        const base_n = self.plainAt(n);
        const extra: f64 = @floatFromInt(extra_rows);
        const sample = std.math.clamp((verify_only_ms - base_n) / extra, 0.05, 80.0);
        self.row_samples +|= 1;
        const alpha: f64 = switch (self.policy.row_alpha) {
            .fast => |f| if (self.row_samples <= f.fast_steps) 1.0 / @as(f64, @floatFromInt(self.row_samples)) else f.steady_alpha,
            .bounded => |b| 1.0 / @as(f64, @floatFromInt(@min(self.row_samples +| b.prior_weight, @max(b.max_denom, 1)))),
        };
        self.row_ms = (1.0 - alpha) * self.row_ms + alpha * sample;
    }

    pub fn plainAt(self: *const GroupCost, n: usize) f64 {
        if (n <= max_rows and self.plain_ms[n] > 0) return self.plain_ms[n];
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
        epoch_moved: bool,
    },
    verify: struct {
        n: usize,
        total_rows: usize,
        draft_ms: f64,
        verify_only_ms: f64,
        finish_overhead_ms: f64,
        pre_ns: u64,
        total_tokens: u32,
        any_forced: bool,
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

/// Per-model grouped-speculation scheduler state: per-concurrency cost gates (carrying batch signature
/// and `.plain` episode reprice state), online row-cost model, confidence calibration, round-robin draft
/// tie-breaker, first-engagement log flags, and deferred post-sample tick observation.
pub const GroupSchedState = struct {
    inited: bool = false,
    gates: [max_rows + 1]spec_cost_gate.EpisodeGate = initGroupGates(),
    cost: GroupCost = .{},
    calib: dflash_policy.Calibration = identityCalibration(),
    draft_rr: usize = 0,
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
        self.draft_rr = 0;
        self.rows_logged = false;
        self.group_logged = false;
        self.pending_tick_obs = null;
    }

    /// When a new set of requests enters concurrency `n`, clears any stale `.plain` cooldown inherited from an
    /// earlier low-acceptance batch while keeping the calibrated `serial_ms` baseline.
    pub fn resetGateOnBatchChange(self: *GroupSchedState, n: usize, sig: u64) void {
        if (n == 0 or n > max_rows) return;
        self.gates[n].resetOnBatchChange(sig);
    }

    /// Feeds one verified grouped tick into `cost` and `gates[n]`. Skips both when `epoch_moved`, and guards
    /// `gates[n].observeRound` on `!any_forced`, `total_tokens > 0`, and finite non-negative timings with positive total
    /// so zero-token or non-finite rounds never corrupt the gate.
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
        if (epoch_moved or n == 0 or n > max_rows) return;
        self.cost.observeVerify(n, total_rows, verify_only_ms, finish_overhead_ms, draft_ms);
        if (!any_forced and total_tokens > 0) {
            const round_ms = draft_ms + verify_only_ms + finish_overhead_ms;
            if (std.math.isFinite(draft_ms) and draft_ms >= 0 and
                std.math.isFinite(verify_only_ms) and verify_only_ms >= 0 and
                std.math.isFinite(finish_overhead_ms) and finish_overhead_ms >= 0 and
                std.math.isFinite(round_ms) and round_ms > 0)
            {
                self.gates[n].observeRound(round_ms, total_tokens);
            }
        }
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
        if (epoch_moved or n == 0 or n > max_rows) return;
        if (!std.math.isFinite(ms) or ms <= 0) return;
        self.cost.observePlain(n, ms);
        const gate = &self.gates[n];
        if (round_draft_ms) |draft_ms| {
            gate.reprice_first = 0;
            const round_ms = draft_ms + ms;
            if (std.math.isFinite(draft_ms) and draft_ms >= 0 and std.math.isFinite(round_ms) and round_ms > 0) {
                gate.observeRound(round_ms, @intCast(n));
            }
        } else {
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
                if (tick_ns == 0) return;
                if (p.round_draft_ms) |d| {
                    if (!std.math.isFinite(d) or d < 0) return;
                }
                const ms_total: f64 = @as(f64, @floatFromInt(tick_ns)) / 1e6;
                const plain_only_ms: f64 = if (p.round_draft_ms) |d| @max(0.1, ms_total - d) else ms_total;
                self.observePlain(p.n, plain_only_ms, p.round_draft_ms, p.epoch_moved);
            },
            .verify => |v| {
                const post_ms: f64 = @max(0.0, @as(f64, @floatFromInt(tick_ns -| v.pre_ns)) / 1e6);
                self.observeVerify(v.n, v.total_rows, v.draft_ms, v.verify_only_ms, v.finish_overhead_ms + post_ms, v.total_tokens, v.any_forced, v.epoch_moved);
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

    // Plain ticks gently drift row_ms back toward prior_row_ms (drift = 0.02).
    const high_row_ms = cost.row_ms;
    cost.observePlain(8, 50.0);
    try std.testing.expect(cost.row_ms < high_row_ms);
    try std.testing.expectApproxEqAbs(high_row_ms + 0.02 * (2.5 - high_row_ms), cost.row_ms, 1e-9);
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
