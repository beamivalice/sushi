//! DFlash round policy for a sparse target, where a verify row is not free: a round drafts once,
//! then verifies only the first R rows (t1 and R - 1 drafts), the R that maximizes emitted tokens
//! per ms under a per-position acceptance probability learned online from the drafter's own
//! confidence. Pure data, no MLX.
//!
//! The confidence calibration and the row choice follow mlx-serve's `dflash_policy.zig`
//! (https://github.com/ddalcu/mlx-serve, MIT); per-arch verify cost ladders are passed via
//! `CostLadder` (with a neutral fallback ladder here).
const std = @import("std");
const round_cost = @import("round_cost.zig");
const spec_cost_gate = @import("spec_cost_gate.zig");

/// t1 plus the drafts of the widest block a drafter serves.
pub const MAX_ROWS: u32 = 16;
pub const MAX_DRAFTS: u32 = MAX_ROWS - 1;

/// Round cost by verify rows relative to a one-row round; index = rows, 0 unused.
pub const Costs = [MAX_ROWS + 1]f32;

/// Parameterized sparse-target verify-cost ladder: measured verify forward ms by row count
/// (index = rows, 0 unused; rows past `verify_ms.len - 1` extrapolate at the `2..last` slope)
/// plus the fixed per-round overhead (`fixed_ms`: drafter, head/selector, accept and append).
pub const CostLadder = struct {
    verify_ms: []const f32,
    fixed_ms: f32,

    /// Neutral default sparse-target ladder when an arch supplies no calibrated table:
    /// 1-row verify = 1.0, +0.20 per extra row, fixed round overhead = 0.20.
    pub const neutral_verify_ms = [_]f32{ 0, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4 };
    pub const neutral: CostLadder = .{ .verify_ms = &neutral_verify_ms, .fixed_ms = 0.2 };

    pub fn verifyMs(self: CostLadder, rows: usize) f32 {
        if (self.verify_ms.len == 0) return 0;
        if (rows < self.verify_ms.len) return self.verify_ms[rows];
        const last = self.verify_ms.len - 1;
        if (last < 2) return self.verify_ms[last];
        const slope = if (last == 2)
            self.verify_ms[last] - self.verify_ms[last - 1]
        else
            (self.verify_ms[last] - self.verify_ms[2]) / @as(f32, @floatFromInt(last - 2));
        return self.verify_ms[last] + slope * @as(f32, @floatFromInt(rows - last));
    }

    pub fn costs(self: CostLadder) Costs {
        var out: Costs = undefined;
        out[0] = 0;
        const one = self.verifyMs(1) + self.fixed_ms;
        for (1..MAX_ROWS + 1) |r| out[r] = (self.verifyMs(r) + self.fixed_ms) / one;
        return out;
    }

    /// Accepted drafts per round at which a round of `rows` rows (fractional for a mean) costs the same
    /// per token as a serial step (`verifyMs(1)`).
    pub fn breakEvenDrafts(self: CostLadder, rows: f32) f32 {
        const c = self.costs();
        const r = std.math.clamp(rows, 1, @as(f32, MAX_ROWS));
        const lo: usize = @intFromFloat(@floor(r));
        const hi: usize = @min(lo + 1, MAX_ROWS);
        const cost = c[lo] + (c[hi] - c[lo]) * (r - @as(f32, @floatFromInt(lo)));
        return cost * (self.verifyMs(1) + self.fixed_ms) / self.verifyMs(1) - 1;
    }
};

pub fn ladderFor(spec: CostLadder) Costs {
    return spec.costs();
}

pub fn ladder() Costs {
    return CostLadder.neutral.costs();
}

pub fn breakEvenDraftsFor(spec: CostLadder, rows: f32) f32 {
    return spec.breakEvenDrafts(rows);
}

/// Accepted drafts per round at which a round of `rows` rows (fractional for a mean) costs the same per
/// token as a serial step, under the neutral default ladder.
pub fn breakEvenDrafts(rows: f32) f32 {
    return CostLadder.neutral.breakEvenDrafts(rows);
}

pub const Choice = struct {
    /// Rows to verify, t1 included (1 = no draft is worth its row).
    rows: u32,
    /// Expected tokens the round emits.
    tokens: f32,
};

/// A row count within this fraction of the best rate loses to the cheaper one: the model is not that
/// exact, and a verify's cost is certain where its tokens are not.
const ROW_TIE: f32 = 0.02;

/// The row count with the best expected tokens per unit cost. `p[k]` is the probability that draft k is
/// accepted given drafts 0..k-1 were.
pub fn chooseRows(p: []const f32, costs: *const Costs) Choice {
    const n: usize = @min(p.len, MAX_DRAFTS);
    var tokens: [MAX_ROWS + 1]f32 = undefined;
    tokens[1] = 1;
    var alive: f32 = 1;
    for (p[0..n], 0..) |pk, k| {
        alive *= if (pk >= 0) @min(pk, 1) else 0; // a NaN is no acceptance
        tokens[k + 2] = tokens[k + 1] + alive;
    }
    return bestRows(&tokens, n, costs);
}

fn bestRows(tokens: *const [MAX_ROWS + 1]f32, n: usize, costs: *const Costs) Choice {
    var best: f32 = 0;
    for (1..n + 2) |r| best = @max(best, tokens[r] / costs[r]);
    for (1..n + 2) |r| {
        if (tokens[r] / costs[r] >= best * (1 - ROW_TIE)) return .{ .rows = @intCast(r), .tokens = tokens[r] };
    }
    return .{ .rows = 1, .tokens = 1 };
}

/// Round cost for a ladder that starts at `first` for one row and adds `step` per row.
pub fn linearLadder(first: f32, step: f32) Costs {
    var out: Costs = undefined;
    out[0] = 0;
    for (1..MAX_ROWS + 1) |r| out[r] = first + step * @as(f32, @floatFromInt(r - 1));
    return out;
}

/// Rows for a tree of drafts in the order taken (`parents[k]` is a draft index before k, or -1 under t1; `conf[k]`
/// the drafter's probability of draft k among its siblings): a draft adds the probability that the accepted path
/// runs through it, since at most one sibling does.
pub fn chooseTreeRows(calib: *const Calibration, parents: []const i32, conf: []const f32, costs: *const Costs) Choice {
    const n: usize = @min(@min(parents.len, conf.len), MAX_DRAFTS);
    var tokens: [MAX_ROWS + 1]f32 = undefined;
    var path: [MAX_DRAFTS]f32 = undefined;
    tokens[1] = 1;
    for (0..n) |k| {
        const own = calib.probability(conf[k]);
        path[k] = (if (own >= 0) @min(own, 1) else 0) * (if (parents[k] < 0) 1 else path[@intCast(parents[k])]);
        tokens[k + 2] = tokens[k + 1] + path[k];
    }
    return bestRows(&tokens, n, costs);
}

/// Probability that a draft is accepted given its predecessors were, by the drafter's confidence in it:
/// online bins over `-log10(1 - conf)`, each pulled toward a logistic prior by a few pseudo-counts and
/// forgetting its old rounds, so a change of content class re-calibrates in a few rounds.
pub const Calibration = struct {
    const BINS = 12;
    const PER_UNIT: f32 = 4;
    /// Pseudo-observations the prior is worth.
    const PRIOR_WEIGHT: f32 = 3;
    /// A bin forgets this share of its history per observation it takes.
    const KEEP: f32 = 0.97;

    /// Start from the draft's own confidence and learn a bin's correction to it (outcome - confidence), so a bin's
    /// low and high confidences stay apart; off, a bin's hit rate prices every confidence in it alike.
    identity_prior: bool = false,
    hit: [BINS]f32 = @splat(0),
    seen: [BINS]f32 = @splat(0),

    /// 0 at a coin flip's confidence, 1 at 0.9, 2 at 0.99, capped at 3.
    fn axis(conf: f32) f32 {
        return -std.math.log10(@max(1 - std.math.clamp(conf, 0, 1), 1e-3));
    }

    fn bin(conf: f32) usize {
        return @min(BINS - 1, @as(usize, @intFromFloat(axis(conf) * PER_UNIT)));
    }

    fn prior(conf: f32) f32 {
        return 1 / (1 + @exp(-(-1.15 + 1.58 * axis(conf))));
    }

    pub fn probability(self: *const Calibration, conf: f32) f32 {
        const b = bin(conf);
        if (self.identity_prior) return std.math.clamp(conf + self.hit[b] / (self.seen[b] + PRIOR_WEIGHT), 0, 1);
        return (self.hit[b] + PRIOR_WEIGHT * prior(conf)) / (self.seen[b] + PRIOR_WEIGHT);
    }

    pub fn observe(self: *Calibration, conf: f32, accepted: bool) void {
        const b = bin(conf);
        const outcome: f32 = if (accepted) 1 else 0;
        const sample = if (self.identity_prior) outcome - conf else outcome;
        self.hit[b] = self.hit[b] * KEEP + sample;
        self.seen[b] = self.seen[b] * KEEP + 1;
    }

    /// A round that verified `drafts` drafts with confidences `conf` and kept `accepted` of them: it reached
    /// every position up to the first rejection and no further.
    pub fn observeRound(self: *Calibration, conf: []const f32, drafts: u32, accepted: u32) void {
        const m: usize = @min(@min(drafts, conf.len), MAX_DRAFTS);
        for (0..m) |k| {
            if (k > accepted) break;
            self.observe(conf[k], k < accepted);
        }
    }

    /// A verified tree: row k (parent row `parents[k]`, 0 = t1) was reached when its parent was accepted, and is
    /// accepted when it is on the path `accepted` (rows in order, t1 first).
    pub fn observeTree(self: *Calibration, conf: []const f32, parents: []const i32, count: usize, accepted: []const u32) void {
        var on_path: [16]bool = @splat(false);
        for (accepted) |row| on_path[row] = true;
        for (1..@min(count, @min(conf.len, 16))) |row| {
            if (on_path[@intCast(parents[row])]) self.observe(conf[row], on_path[row]);
        }
    }
};

/// Rows (t1 included) for a tree of drafts in the order taken, kept inside `min..max`.
pub fn pickTreeRows(calib: *const Calibration, parents: []const i32, conf: []const f32, min: u32, max: u32, costs: *const Costs) u32 {
    return std.math.clamp(chooseTreeRows(calib, parents, conf, costs).rows, min, max);
}

/// Rows (t1 included) for a round whose drafts carry confidences `conf` under `costs`, kept inside `min..max`.
pub fn pickRowsFor(calib: *const Calibration, conf: []const f32, min: u32, max: u32, costs: *const Costs) u32 {
    var p: [MAX_DRAFTS]f32 = undefined;
    const n = @min(conf.len, p.len);
    for (conf[0..n], p[0..n]) |c, *out| out.* = calib.probability(c);
    return std.math.clamp(chooseRows(p[0..n], costs).rows, min, max);
}

/// Rows (t1 included) for a round whose drafts carry confidences `conf`, kept inside `min..max`.
pub fn pickRows(calib: *const Calibration, conf: []const f32, min: u32, max: u32) u32 {
    const costs = ladder();
    return pickRowsFor(calib, conf, min, max, &costs);
}

/// Initial per-position acceptance prior for zero-sync lazy rounds: sits between
/// prose and structured code so round 0 starts mid-block and adapts within 2-3 rounds.
pub const LAZY_PRIOR: f32 = 0.78;
/// Exponential forgetting factor per reached position in lazy acceptance EMA.
pub const LAZY_KEEP: f32 = 0.85;
/// Pseudo-count weight pulling empty positions toward `LAZY_PRIOR`.
pub const LAZY_PRIOR_WEIGHT: f32 = 1.5;
/// Consecutive full-block accepts needed before probing a wider draft width.
pub const LAZY_PROBE_STREAK: u8 = 2;
/// Minimum current draft width and overall acceptance EMA to jump straight to `m_max`.
pub const LAZY_WIDE_JUMP_MIN_M: u32 = 3;
pub const LAZY_WIDE_JUMP_MIN_ACC: f32 = 0.70;

/// Online per-position acceptance tracker + width planner for zero-sync lazy GPU
/// selector rounds (no mid-round sync to read per-token confidences; ported from
/// mlx-serve#1537).
pub const LazyWidthState = struct {
    hit: [MAX_DRAFTS]f32 = @splat(0),
    seen: [MAX_DRAFTS]f32 = @splat(0),
    overall_hit: f32 = 0,
    overall_seen: f32 = 0,
    probe_m: u32 = 0,
    full_streak: u8 = 0,

    pub fn posProb(self: *const LazyWidthState, k: usize) f32 {
        return (self.hit[k] + LAZY_PRIOR_WEIGHT * LAZY_PRIOR) / (self.seen[k] + LAZY_PRIOR_WEIGHT);
    }

    pub fn overall(self: *const LazyWidthState) f32 {
        return (self.overall_hit + LAZY_PRIOR_WEIGHT * LAZY_PRIOR) / (self.overall_seen + LAZY_PRIOR_WEIGHT);
    }

    /// Choose draft count `m` inside `[min_rows - 1, max_rows - 1]` from online EMA + cost ladder.
    pub fn planWidth(self: *LazyWidthState, min_rows: u32, max_rows: u32, costs: *const Costs) u32 {
        const min_m: u32 = @max(min_rows, 2) - 1;
        const max_m: u32 = @max(max_rows, @max(min_rows, 2)) - 1;
        if (min_m >= max_m) {
            self.probe_m = 0;
            return max_m;
        }
        var p_acc: [MAX_DRAFTS]f32 = undefined;
        const n: usize = @min(@as(usize, max_m), MAX_DRAFTS);
        for (0..n) |k| p_acc[k] = self.posProb(k);
        var c = costs.*;
        // Once drafting is committed for this round, verify at least one draft row (R >= 2).
        c[1] = std.math.inf(f32);
        var chosen = chooseRows(p_acc[0..n], &c).rows;
        if (self.probe_m > 0) {
            chosen = @max(chosen, @min(self.probe_m, max_m) + 1);
            self.probe_m = 0;
        }
        return std.math.clamp(chosen - 1, min_m, max_m);
    }

    /// Record a lazy round's outcome (`accepted` out of `m` verified drafts) and arm a
    /// width probe after `LAZY_PROBE_STREAK` consecutive full-block accepts.
    pub fn observe(self: *LazyWidthState, m: u32, max_m: u32, accepted: u32) void {
        const limit: usize = @min(@as(usize, m), MAX_DRAFTS);
        for (0..limit) |k| {
            if (k > accepted) break;
            const ok: f32 = if (k < accepted) 1.0 else 0.0;
            self.hit[k] = self.hit[k] * LAZY_KEEP + ok;
            self.seen[k] = self.seen[k] * LAZY_KEEP + 1.0;
            self.overall_hit = self.overall_hit * LAZY_KEEP + ok;
            self.overall_seen = self.overall_seen * LAZY_KEEP + 1.0;
        }
        if (accepted == m and m < max_m) {
            self.full_streak +|= 1;
            if (self.full_streak >= LAZY_PROBE_STREAK) {
                self.probe_m = if (m >= LAZY_WIDE_JUMP_MIN_M and self.overall() >= LAZY_WIDE_JUMP_MIN_ACC)
                    max_m
                else
                    @min(max_m, m + 1);
            }
        } else {
            self.full_streak = 0;
        }
    }
};

const testing = std.testing;

pub const DFLASH_GATE_WARMUP: u64 = 8;
/// A DFlash round that costs more per emitted token than this multiple of a serial step is dropped.
pub const DFLASH_GATE_MARGIN: f32 = @floatCast(spec_cost_gate.DEFAULT_MARGIN);

/// Accepted drafts per round at which a round of `rows` verifier rows costs one serial step per
/// token under `spec`, used while the request's context bucket holds no serial sample.
pub fn dflashBreakEvenAcceptedFor(spec: CostLadder, rows: f32) f32 {
    return spec.breakEvenDrafts(rows);
}

/// Accepted drafts per round at which a round of `rows` verifier rows costs one serial step per
/// token under the neutral default ladder.
pub fn dflashBreakEvenAccepted(rows: f32) f32 {
    return CostLadder.neutral.breakEvenDrafts(rows);
}

/// Does the request's DFlash yield lose to serial decoding? Delegates to `spec_cost_gate.StickyWarmupGate`:
/// with a measured serial price the test is ms per emitted token; without one it is `spec`'s break-even yield.
pub fn dflashGateShouldDisableFor(attempted: u64, accepted: u64, wall_ms: f64, rows: f32, serial_ms_tok: ?f32, spec: CostLadder) bool {
    return spec_cost_gate.StickyWarmupGate.windowShouldDisable(
        DFLASH_GATE_WARMUP,
        spec_cost_gate.DEFAULT_MARGIN,
        attempted,
        accepted,
        wall_ms,
        serial_ms_tok,
        spec.breakEvenDrafts(rows),
    );
}

pub fn dflashGateShouldDisable(attempted: u64, accepted: u64, wall_ms: f64, rows: f32, serial_ms_tok: ?f32) bool {
    return dflashGateShouldDisableFor(attempted, accepted, wall_ms, rows, serial_ms_tok, CostLadder.neutral);
}

/// The rounds the gate judges: those after the warmup. Delegates the 2-phase warmup snapshot
/// and profitability verdict to `spec_cost_gate.StickyWarmupGate`.
pub const DflashGateWindow = struct {
    gate: spec_cost_gate.StickyWarmupGate = .{
        .warmup_rounds = DFLASH_GATE_WARMUP,
        .margin = spec_cost_gate.DEFAULT_MARGIN,
    },
    /// Rounds and accepted tokens from rounds without an intervening epoch move (matching `dflash_wall_ms`).
    clean_attempted: u64 = 0,
    clean_accepted: u64 = 0,

    pub fn shouldDisable(self: *DflashGateWindow, attempted: u64, accepted: u64, wall_ms: f64, rows: f32, serial_ms_tok: ?f32) bool {
        return self.shouldDisableFor(attempted, accepted, wall_ms, rows, serial_ms_tok, CostLadder.neutral);
    }

    pub fn shouldDisableFor(self: *DflashGateWindow, attempted: u64, accepted: u64, wall_ms: f64, rows: f32, serial_ms_tok: ?f32, spec: CostLadder) bool {
        return self.gate.shouldDisable(attempted, accepted, wall_ms, serial_ms_tok, spec.breakEvenDrafts(rows));
    }

    pub fn baseAttempted(self: *const DflashGateWindow) u64 {
        return self.gate.base_attempted;
    }

    pub fn baseAccepted(self: *const DflashGateWindow) u64 {
        return self.gate.base_accepted;
    }

    pub fn baseWallMs(self: *const DflashGateWindow) f64 {
        return self.gate.base_wall_ms;
    }
};

/// The serial price a DFlash request is held to: the plain-tick cell at width 0, which this
/// path's own fallback ticks feed, else the serial row MTP's adaptive serial feeds.
pub fn dflashSerialPrice(t: *const round_cost.Table, bucket: usize) ?f32 {
    return t.msPerTok(0, bucket) orelse t.serialMsPerTok(bucket);
}

test "ladder: priced from the verify ladder and fixed round cost, never cheaper for more rows" {
    const c = ladder();
    try testing.expectEqual(@as(f32, 1), c[1]);
    try testing.expectApproxEqAbs(@as(f32, 1.167), c[2], 0.01);
    try testing.expectApproxEqAbs(@as(f32, 1.50), c[4], 0.01);
    try testing.expectApproxEqAbs(@as(f32, 2.167), c[8], 0.01);
    var r: u32 = 2;
    while (r <= MAX_ROWS) : (r += 1) try testing.expect(c[r] >= c[r - 1]);

    // Parameterized ladder honors caller-supplied verify_ms and fixed_ms.
    const custom_verify = [_]f32{ 0, 10.0, 12.0, 14.0, 16.0 };
    const custom = CostLadder{ .verify_ms = &custom_verify, .fixed_ms = 2.0 };
    const cc = ladderFor(custom);
    try testing.expectEqual(@as(f32, 1.0), cc[1]);
    try testing.expectApproxEqAbs(@as(f32, 14.0 / 12.0), cc[2], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 20.0 / 12.0), cc[5], 1e-5);
}

test "breakEvenDrafts: the yield at which a round of N rows matches a serial step, rising with rows" {
    try testing.expectApproxEqAbs(@as(f32, 0.40), breakEvenDrafts(2), 0.01);
    try testing.expectApproxEqAbs(@as(f32, 0.80), breakEvenDrafts(4), 0.01);
    try testing.expectApproxEqAbs(@as(f32, 1.60), breakEvenDrafts(8), 0.01);
    try testing.expectApproxEqAbs((breakEvenDrafts(4) + breakEvenDrafts(5)) / 2, breakEvenDrafts(4.5), 1e-4);
    // Every row a round verifies must pay for itself: the bar never exceeds the drafts it carries.
    var r: u32 = 2;
    while (r <= MAX_ROWS) : (r += 1) try testing.expect(breakEvenDrafts(@floatFromInt(r)) < @as(f32, @floatFromInt(r - 1)));
}

test "chooseRows: sure drafts buy every row, a weak first draft buys none, a poor draft hides the ones behind it" {
    const costs = ladder();
    const sure: [7]f32 = @splat(0.97);
    try testing.expectEqual(@as(u32, 8), chooseRows(&sure, &costs).rows);
    try testing.expectEqual(@as(u32, 1), chooseRows(&[_]f32{ 0.1, 0.1, 0.1 }, &costs).rows);
    // Draft 1 almost never lands, so draft 2 is reached 5% of the time: two rows.
    try testing.expectEqual(@as(u32, 2), chooseRows(&[_]f32{ 0.95, 0.05, 0.99, 0.99 }, &costs).rows);
    // 80% a draft: every row pays.
    try testing.expectEqual(@as(u32, 4), chooseRows(&[_]f32{ 0.8, 0.8, 0.8 }, &costs).rows);
    // 40% a draft: one draft pays, deeper ones do not on the neutral ladder.
    try testing.expectEqual(@as(u32, 2), chooseRows(&[_]f32{ 0.4, 0.4, 0.4 }, &costs).rows);
    try testing.expectEqual(@as(u32, 1), chooseRows(&[_]f32{ 0.15, 0.15, 0.15 }, &costs).rows);
}

test "chooseRows: a poisoned input still answers" {
    const costs = ladder();
    const bad: [3]f32 = .{ std.math.nan(f32), 0.9, 0.9 };
    try testing.expect(chooseRows(&bad, &costs).rows >= 1);
}

test "Calibration: no data answers the prior, then the data takes over bin by bin, and an old regime fades" {
    var c = Calibration{};
    try testing.expectApproxEqAbs(@as(f32, 0.606), c.probability(0.9), 0.02);
    for (0..40) |_| c.observe(0.9, false);
    try testing.expect(c.probability(0.9) < 0.3);
    try testing.expectApproxEqAbs(@as(f32, 0.269), c.probability(0.2), 0.02);
    var d = Calibration{};
    for (0..80) |_| d.observe(0.7, true);
    try testing.expect(d.probability(0.7) > 0.9);
    for (0..80) |_| d.observe(0.7, false);
    try testing.expect(d.probability(0.7) < 0.2);
}

test "Calibration.observeRound counts only the positions a round reached" {
    var c = Calibration{};
    // three drafts, the second rejected: positions 0 and 1 were reached, 2 never. The second
    // observation shares the first's bin and so ages it once.
    c.observeRound(&[_]f32{ 0.9, 0.9, 0.99 }, 3, 1);
    var total: f32 = 0;
    for (c.seen) |v| total += v;
    try testing.expectApproxEqAbs(@as(f32, 1 + Calibration.KEEP), total, 1e-4);
    var hits: f32 = 0;
    for (c.hit) |v| hits += v;
    try testing.expectApproxEqAbs(Calibration.KEEP, hits, 1e-4);
}

test "pickRows: the calibrated choice, held inside min..max" {
    var c = Calibration{};
    const sure: [7]f32 = @splat(0.995);
    const unsure: [7]f32 = @splat(0.4);
    try testing.expect(pickRows(&c, &sure, 2, 8) >= 6);
    try testing.expectEqual(@as(u32, 4), pickRows(&c, &sure, 2, 4));
    try testing.expectEqual(@as(u32, 2), pickRows(&c, &unsure, 2, 8));
    try testing.expectEqual(@as(u32, 3), pickRows(&c, &unsure, 3, 8));
    // A regime where confident drafts keep failing pulls the choice down.
    for (0..200) |_| c.observeRound(&sure, 7, 0);
    try testing.expectEqual(@as(u32, 2), pickRows(&c, &sure, 2, 8));
}

test "linearLadder: a first row, then a fixed step per row" {
    const c = linearLadder(35, 8.5);
    try testing.expectApproxEqAbs(@as(f32, 35), c[1], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 43.5), c[2], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 94.5), c[8], 1e-3);
}

test "chooseTreeRows: a chain is chooseRows, a sibling adds only its own odds" {
    const costs = ladder();
    const calib = Calibration{};
    const conf = [_]f32{ 0.95, 0.9, 0.5, 0.2 };
    var p: [conf.len]f32 = undefined;
    for (conf, &p) |c, *out| out.* = calib.probability(c);
    const chain = chooseTreeRows(&calib, &.{ -1, 0, 1, 2 }, &conf, &costs);
    const want = chooseRows(&p, &costs);
    try testing.expectEqual(want.rows, chain.rows);
    try testing.expectApproxEqAbs(want.tokens, chain.tokens, 1e-5);
    // Two siblings under t1: the second row buys the second sibling's odds, not the chain's product.
    const forks = chooseTreeRows(&calib, &.{ -1, -1 }, conf[0..2], &costs);
    try testing.expect(forks.rows >= 1);
    const both = 1 + p[0] + p[1];
    var wide = Costs{ 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 };
    wide[1] = 1;
    try testing.expectApproxEqAbs(both, chooseTreeRows(&calib, &.{ -1, -1 }, conf[0..2], &wide).tokens, 1e-5);
}

test "Calibration.observeTree: only drafts whose parent was accepted are reached" {
    var c = Calibration{};
    const prior_hit = c.probability(0.9);
    const prior_miss = c.probability(0.5);
    // rows: 0 = t1, 1 and 2 under t1, 3 under 1, 4 under 2 (never reached).
    const conf = [_]f32{ 1, 0.9, 0.5, 0.99, 0.2 };
    const parents = [_]i32{ -1, 0, 0, 1, 2 };
    for (0..30) |_| c.observeTree(&conf, &parents, 5, &.{ 0, 1 });
    try testing.expect(c.probability(0.9) > prior_hit);
    try testing.expect(c.probability(0.5) < prior_miss);
    try testing.expectEqual(@as(f32, 0), c.seen[Calibration.bin(0.2)]);
    try testing.expect(c.probability(0.99) < Calibration.prior(0.99));
}

test "CostLadder.verifyMs: short ladders with len <= 2 do not index out of bounds" {
    const empty: CostLadder = .{ .verify_ms = &.{}, .fixed_ms = 0.2 };
    try testing.expectEqual(@as(f32, 0.0), empty.verifyMs(2));

    const short2: CostLadder = .{ .verify_ms = &.{ 0.0, 1.0 }, .fixed_ms = 0.2 };
    const ms2 = short2.verifyMs(2);
    try testing.expect(std.math.isFinite(ms2) and ms2 > 0);
}

test "CostLadder.verifyMs: len == 3 extrapolates cleanly without 0/0 NaN" {
    const short3: CostLadder = .{ .verify_ms = &.{ 0.0, 1.0, 1.2 }, .fixed_ms = 0.2 };
    const ms3 = short3.verifyMs(3);
    try testing.expect(std.math.isFinite(ms3) and ms3 > 0);
    try testing.expectApproxEqAbs(@as(f32, 1.4), ms3, 1e-5);
}

test "LazyWidthState: probes wider on full-accept streak, jumps to max on high EMA, resets on reject" {
    var st = LazyWidthState{};
    const costs = ladder();
    const min_r: u32 = 2;
    const max_r: u32 = 8; // max_m = 7

    // One full accept at m=2 does not arm a probe yet.
    st.observe(2, 7, 2);
    try testing.expectEqual(@as(u8, 1), st.full_streak);
    try testing.expectEqual(@as(u32, 0), st.probe_m);

    // Second consecutive full accept at m=2 (< LAZY_WIDE_JUMP_MIN_M) steps probe to 3.
    st.observe(2, 7, 2);
    try testing.expectEqual(@as(u8, 2), st.full_streak);
    try testing.expectEqual(@as(u32, 3), st.probe_m);
    const planned = st.planWidth(min_r, max_r, &costs);
    try testing.expect(planned >= 3);
    try testing.expectEqual(@as(u32, 0), st.probe_m);

    // Two consecutive full accepts at m >= 3 with high overall EMA jump straight to max_m=7.
    st.full_streak = 0;
    st.observe(3, 7, 3);
    st.observe(3, 7, 3);
    try testing.expectEqual(@as(u32, 7), st.probe_m);
    try testing.expectEqual(@as(u32, 7), st.planWidth(min_r, max_r, &costs));

    // Any partial accept resets streak and clears probe.
    st.observe(7, 7, 1);
    try testing.expectEqual(@as(u8, 0), st.full_streak);
    try testing.expectEqual(@as(u32, 0), st.probe_m);
}
