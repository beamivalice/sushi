//! A drafter round's verify width: how many of a drafted block's rows a round verifies, and when a request stops
//! drafting. Pure data, no MLX; the generator's drafter-round state is typed by it, the rounds themselves are the
//! drafting arch's.
//!
//! The row choice and the confidence calibration are `dflash_policy`'s, the stop switch is `spec_cost_gate`'s. The
//! drafter's own part is the price of a verify, which grows with context and with every added row (each row's routed
//! experts are their own GEMVs), so it is fitted from the rounds the request runs.
const std = @import("std");
const dflash_policy = @import("dflash_policy.zig");
const spec_cost_gate = @import("spec_cost_gate.zig");
const depth_bounds = @import("mtp_depth_bounds.zig");
const mtp_plan = @import("mtp_plan.zig");
const sampler = @import("sampler.zig");

const max_rows = dflash_policy.MAX_ROWS;

/// Drafts a sampled drafter round can verify, with room past a stage block.
pub const max_drafts = 16;

/// The block a drafter-round policy assumes before a model says its own.
pub const default_block: u32 = 5;

/// Forces the verify width of a request's rounds (the arch's diagnostic switch, and the tests).
pub const Diag = union(enum) { off, log, sweep, rows: u8 };

/// Parses a block-drafter diagnostic env value (`sweep`, `log`, or a clamped row count).
pub fn parseDiag(v: []const u8, max_verify_rows: u8) Diag {
    if (std.mem.eql(u8, v, "sweep")) return .sweep;
    if (std.mem.eql(u8, v, "log")) return .log;
    return if (std.fmt.parseInt(u8, v, 10)) |n| .{ .rows = std.math.clamp(n, 1, max_verify_rows) } else |_| .off;
}

/// How a forced commit leaves a drafter-round request.
pub const Resume = union(enum) {
    /// The slot decodes plain: not a drafter-round slot, its rounds already off, or a grammar owns the ticks.
    refused,
    stopped,
    /// The closer `commitForcedTokens` left pending, published now: drafter rounds follow.
    resumed: u32,
};

/// A block drafter drafts argmax tokens, a point mass the verify rows accept exactly at any temperature. Penalties
/// shift the rows as in an MTP round, and a thinking bound fires between rounds (`thinkBoundTick`), after which the
/// request decodes serially.
pub fn eligible(sampling: sampler.SamplingParams) bool {
    return !mtp_plan.mtpUnsupported(sampling);
}

/// Verify ms: `plain_ms` for the one-row step and `step_ms` for each row added to it (the decode kernels and the routed
/// experts both scale with rows from one row up). Each estimate moves by a bounded share per sample, so a cold
/// expert cache or a stall cannot pose as the machine's speed, and `step_ms` drifts back to its prior while no round
/// is measuring it, so a bad estimate cannot keep every wider verify out of reach.
pub const Cost = struct {
    plain_ms: f32 = 28,
    verify_overhead_ms: ?f32 = null,
    pipelined_plain: bool = false,
    step_ms: f32 = prior_step,
    draft_ms: f32 = 6,
    /// The step `tick` drifts back to.
    prior: f32 = prior_step,

    /// One added row on the real pack at 1k to 16k of context.
    const prior_step: f32 = 9;
    const ema: f32 = 0.85;
    const drift: f32 = 0.03;

    fn bounded(old: f32, sample: f32) f32 {
        return ema * old + (1 - ema) * std.math.clamp(sample, old * 0.7, old * 1.5);
    }

    pub fn verifyBase(self: *const Cost) f32 {
        return self.plain_ms + (self.verify_overhead_ms orelse 0);
    }

    /// A one-row step's wall ms.
    pub fn observePlain(self: *Cost, ms: f32) void {
        if (!std.math.isFinite(ms) or ms <= 0) return;
        if (self.pipelined_plain) {
            self.observeVerifyBase(ms);
            return;
        }
        self.plain_ms = bounded(self.plain_ms, ms);
    }

    pub fn observePipelinedPlain(self: *Cost, ms: f32) void {
        if (!std.math.isFinite(ms) or ms <= 0) return;
        self.plain_ms = bounded(self.plain_ms, ms);
        self.pipelined_plain = true;
    }

    pub fn observeVerifyBase(self: *Cost, ms: f32) void {
        if (!std.math.isFinite(ms) or ms <= 0) return;
        if (!self.pipelined_plain) {
            self.plain_ms = bounded(self.plain_ms, ms);
            return;
        }
        const overhead = @min(@max(ms - self.plain_ms, 0), self.plain_ms * 0.5);
        self.verify_overhead_ms = if (self.verify_overhead_ms) |old|
            ema * old + (1 - ema) * overhead
        else
            overhead;
    }

    /// A drafted round that verified `rows` rows in `verify_ms` after a draft of `draft_ms`.
    pub fn observeRound(self: *Cost, rows: u32, verify_ms: f32, draft_ms: f32) void {
        if (std.math.isFinite(draft_ms) and draft_ms > 0) self.draft_ms = bounded(self.draft_ms, draft_ms);
        if (!std.math.isFinite(verify_ms) or verify_ms <= 0) return;
        if (rows < 2) {
            self.observeVerifyBase(verify_ms);
            return;
        }
        const step = (verify_ms - self.verifyBase()) / @as(f32, @floatFromInt(rows - 1));
        self.step_ms = std.math.clamp(bounded(self.step_ms, @max(step, 1)), 1, 40);
    }

    /// Any tick: the step moves back toward its prior.
    pub fn tick(self: *Cost) void {
        self.step_ms += drift * (self.prior - self.step_ms);
    }

    /// Round ms by rows of a block that is already drafted: the draft is spent whatever the row choice, so the
    /// one-row round carries it too.
    pub fn costs(self: *const Cost) dflash_policy.Costs {
        var out: dflash_policy.Costs = undefined;
        out[0] = 0;
        out[1] = self.plain_ms + self.draft_ms;
        const base = self.verifyBase();
        for (2..max_rows + 1) |r| out[r] = self.draft_ms + base + self.step_ms * @as(f32, @floatFromInt(r - 1));
        return out;
    }

    /// The ms of a `rows`-row verify forward, as this cost models it.
    pub fn verifyMs(self: *const Cost, rows: u32) f32 {
        return self.verifyBase() + self.step_ms * @as(f32, @floatFromInt(rows -| 1));
    }
};

/// The verify widths `--mtp-min-depth` / `--mtp-max-depth` leave a round: depth is the drafts a round verifies, so a
/// width is depth + 1. A depth past the checkpoint's block clamps to it (`clamped`), never an error.
pub const Range = struct {
    min_rows: u32 = 1,
    max_rows: u32,
    clamped: bool = false,

    pub fn of(b: depth_bounds.Bounds, block_drafts: u32) Range {
        const cap = if (b.max == 0) block_drafts else @min(b.max, block_drafts);
        if (b.pinned()) |d| {
            const rows = @min(d, block_drafts) + 1;
            return .{ .min_rows = rows, .max_rows = rows, .clamped = d > block_drafts };
        }
        const floor: u32 = if (b.min <= 1) 0 else @min(b.min, cap);
        return .{ .min_rows = floor + 1, .max_rows = cap + 1, .clamped = (b.max > block_drafts) or (b.min > block_drafts) };
    }

    /// A floor above one row: every drafted round verifies at least that, so no plain step is ever scheduled.
    fn floored(self: Range) bool {
        return self.min_rows > 1;
    }
};

/// Optional initial cost priors for `Policy.initWithPriors` (e.g. resident loads with lower marginal row cost).
pub const CostPriors = struct {
    plain_ms: f32 = 28,
    step_ms: f32 = Cost.prior_step,
    draft_ms: f32 = 6,
};

pub const Policy = struct {
    pub const short_drafts: u32 = 2;
    /// Adaptive solo draft-width ladder used when a model's block exceeds `default_block` (5),
    /// starting at rung 1 (5 drafts) so prose/cold starts pay low draft latency and widening up
    /// to full block only on high-acceptance streaks.
    pub const draft_ladder = [_]u32{ 2, 5, 8, 12, 15 };
    const ladder_up_thresh = [_]u32{ 2, 3, 5, 8, std.math.maxInt(u32) };
    const ladder_down_thresh = [_]u32{ 0, 1, 3, 5, 8 };
    const ladder_start_rung: u8 = 1;
    const ladder_down_streak: u8 = 3;

    pub const gate_cfg: spec_cost_gate.EpisodeConfig = .{
        .episode_reprice = true,
        .fast_backoff = .{},
    };

    low_stages: u2 = 0,
    draft_rung: u8 = ladder_start_rung,
    rung_low_streak: u8 = 0,
    gate: spec_cost_gate.EpisodeGate = spec_cost_gate.EpisodeGate.init(gate_cfg),
    calib: dflash_policy.Calibration = identityCalibration(),
    cost: Cost = .{},
    /// Online acceptance prior across grouped DSpark rounds, tracked as decayed hits/trials to avoid stopping-time bias.
    group_prior_hits: f32 = group_prior_init,
    group_prior_trials: f32 = 1.0,
    group_accept_prior: f32 = group_prior_init,
    range: Range = .{ .max_rows = default_block + 1 },

    const group_prior_init: f32 = 0.75;
    const group_prior_min: f32 = 0.05;
    const group_prior_max: f32 = 0.98;
    const group_prior_ema: f32 = 0.75;

    pub fn init(bounds: depth_bounds.Bounds, block_drafts: u32) Policy {
        return initWithPriors(bounds, block_drafts, null);
    }

    pub fn initWithPriors(bounds: depth_bounds.Bounds, block_drafts: u32, priors: ?CostPriors) Policy {
        var p: Policy = .{ .range = Range.of(bounds, block_drafts) };
        if (priors) |pr| {
            p.cost.plain_ms = pr.plain_ms;
            p.cost.step_ms = pr.step_ms;
            p.cost.prior = pr.step_ms;
            p.cost.draft_ms = pr.draft_ms;
        }
        return p;
    }

    fn ladderTopRung(max_drafts_allowed: u32) u8 {
        for (draft_ladder, 0..) |w, i| {
            if (w >= max_drafts_allowed) return @intCast(i);
        }
        return @intCast(draft_ladder.len - 1);
    }

    fn updateDraftLadder(self: *Policy, accepted: u32) void {
        const max_d: u32 = self.range.max_rows -| 1;
        if (max_d <= default_block or self.range.min_rows != 1) return;
        const top = ladderTopRung(max_d);
        if (self.draft_rung > top) self.draft_rung = top;
        const r = self.draft_rung;
        if (r < top and accepted >= ladder_up_thresh[r]) {
            self.draft_rung = r + 1;
            self.rung_low_streak = 0;
        } else if (r > 0 and accepted < ladder_down_thresh[r]) {
            self.rung_low_streak +|= 1;
            if (self.rung_low_streak >= ladder_down_streak) {
                self.draft_rung = r - 1;
                self.rung_low_streak = 0;
            }
        } else {
            self.rung_low_streak = 0;
        }
    }

    /// Whether this tick drafts a block or is a plain one-row step. A draft costs its forward whether or not any
    /// row is kept, so drafts that lose against plain steps back the next ones off, doubling to a cap. One
    /// dismissed block does not: blocks are bimodal, and the next one pays whatever the plain steps in between.
    pub fn next(self: *Policy) spec_cost_gate.Action {
        self.cost.tick();
        if (self.range.floored()) return .round;
        return self.gate.next();
    }

    pub fn draftLimit(self: *const Policy) ?u32 {
        if (self.range.min_rows != 1) return null;
        const max_d: u32 = self.range.max_rows -| 1;
        if (max_d > default_block) {
            const top = ladderTopRung(max_d);
            const r = @min(self.draft_rung, top);
            return if (r >= top) null else draft_ladder[r];
        }
        return if (self.low_stages == 3) short_drafts else null;
    }

    /// Pre-draft limit for a solo round: honors `draftLimit()` (when `forced == null`), clamps to
    /// `range.max_rows -| 1` when `--mtp-max-depth` sits below `block_drafts`, and clamps to
    /// `rem_tokens -| 1` when the remaining generation budget leaves fewer drafts than `block_drafts`.
    /// Return contract:
    /// - `null`: draft the full block (`.rows`/`.sweep` diagnostics, or uncapped).
    /// - `0`: skip drafting and run a plain 1-row step (callers must not pass `0` to `draftMeasured`).
    /// - `1..block_drafts`: clamp the solo draft width to this many drafts.
    pub fn draftCap(self: *const Policy, diag: Diag, forced: ?usize, block_drafts: u32, rem_tokens: ?u32) ?u32 {
        return switch (diag) {
            .rows, .sweep => null,
            .off, .log => {
                var lim: ?u32 = if (forced == null) self.draftLimit() else null;
                var cap_d: u32 = self.range.max_rows -| 1;
                if (rem_tokens) |rem| cap_d = @min(cap_d, rem -| 1);
                if (cap_d < block_drafts) {
                    lim = if (lim) |l| @min(l, cap_d) else cap_d;
                }
                return lim;
            },
        };
    }

    /// Rows (t1 included) to verify of a block whose drafts carry confidence logits `conf`.
    pub fn rows(self: *const Policy, conf: []const f32) u32 {
        var p: [dflash_policy.MAX_DRAFTS]f32 = undefined;
        const n = @min(conf.len, p.len);
        for (conf[0..n], p[0..n]) |c, *o| o.* = self.calib.probability(sigmoid(c));
        const costs = self.cost.costs();
        const chosen = dflash_policy.chooseRows(p[0..@min(n, self.range.max_rows - 1)], &costs).rows;
        return std.math.clamp(chosen, self.range.min_rows, self.range.max_rows);
    }

    /// A drafted round that verified `verified` rows and kept `accepted` of their drafts.
    pub fn observeRound(self: *Policy, conf: []const f32, verified: u32, accepted: u32, draft_ms: f32, verify_ms: f32) void {
        var p: [dflash_policy.MAX_DRAFTS]f32 = undefined;
        const n = @min(conf.len, p.len);
        for (conf[0..n], p[0..n]) |c, *o| o.* = sigmoid(c);
        self.low_stages = if (accepted < short_drafts) self.low_stages +| 1 else 0;
        self.updateDraftLadder(accepted);
        self.calib.observeRound(p[0..n], verified - 1, accepted);
        self.cost.observeRound(verified, verify_ms, draft_ms);
        const round_ms: f32 = draft_ms + verify_ms;
        self.gate.observeRoundWithRef(round_ms, 1 + accepted, self.cost.plain_ms);
    }

    /// A grouped drafted round that verified `verified` rows and kept `accepted` of their drafts: calibrates the
    /// request's acceptance model without feeding N-slot batch wall times into its solo cost model or solo cost gate.
    pub fn observeGroupedRound(self: *Policy, conf: []const f32, verified: u32, accepted: u32) void {
        var p: [dflash_policy.MAX_DRAFTS]f32 = undefined;
        const n = @min(conf.len, p.len);
        for (conf[0..n], p[0..n]) |c, *o| o.* = sigmoid(c);
        self.low_stages = if (accepted < short_drafts) self.low_stages +| 1 else 0;
        self.updateDraftLadder(accepted);
        if (verified > 1) self.calib.observeRound(p[0..n], verified - 1, accepted);
    }

    /// Updates the slot's grouped draft acceptance prior via decayed hits/trials, ignoring invalid samples.
    pub fn observeGroupPrior(self: *Policy, hits: f32, trials: f32) void {
        if (!std.math.isFinite(hits) or !std.math.isFinite(trials) or trials <= 0) return;
        const h = std.math.clamp(hits, @as(f32, 0.0), trials);
        self.group_prior_hits = self.group_prior_hits * group_prior_ema + h;
        self.group_prior_trials = self.group_prior_trials * group_prior_ema + trials;
        self.group_accept_prior = std.math.clamp(
            self.group_prior_hits / self.group_prior_trials,
            group_prior_min,
            group_prior_max,
        );
    }

    /// A plain one-row step.
    pub fn observePlain(self: *Policy, ms: f32) void {
        self.cost.observePlain(ms);
        self.gate.observePlain(ms);
    }

    pub fn observePipelinedPlain(self: *Policy, ms: f32) void {
        self.cost.observePipelinedPlain(ms);
        self.gate.observePlain(ms);
    }

    pub fn nextIsPlainAfter(self: *const Policy, steps: u32) bool {
        if (self.range.floored()) return false;
        return self.gate.nextIsPlainAfter(steps);
    }

    pub fn nextIsPlainAfterPlain(self: *const Policy) bool {
        return self.nextIsPlainAfter(1);
    }

    pub fn resetGate(self: *Policy) void {
        self.gate = spec_cost_gate.EpisodeGate.init(gate_cfg);
    }
};

/// The confidence head's logit is a calibrated probability (the rounds measured bins of it landing within a few
/// points), so each bin starts as that many pseudo-rounds at its centre instead of the selector's fitted prior.
fn identityCalibration() dflash_policy.Calibration {
    return .{ .identity_prior = true, .seen = @splat(30) };
}

fn sigmoid(x: f32) f32 {
    return 1 / (1 + @exp(-x));
}

const testing = std.testing;

test "drafter rows: sure drafts buy the whole block, doubtful ones none" {
    const p = Policy{};
    try testing.expectEqual(@as(u32, 6), p.rows(&.{ 5, 5, 5, 5, 5 }));
    try testing.expectEqual(@as(u32, 1), p.rows(&.{ -2, -2, -2, -2, -2 }));
    try testing.expectEqual(@as(u32, 1), p.rows(&.{}));
}

test "drafter rows: a doubt mid-block cuts the verify there" {
    const p = Policy{};
    try testing.expectEqual(@as(u32, 3), p.rows(&.{ 5, 5, -3, 5, 5 }));
}

test "drafter rows: a dearer row verifies fewer drafts" {
    var cheap = Policy{};
    var dear = Policy{};
    for (0..40) |_| cheap.cost.observeRound(4, 60, 6);
    for (0..40) |_| dear.cost.observeRound(4, 300, 6);
    const conf = [_]f32{ 1.2, 1.2, 1.2, 1.2, 1.2 };
    try testing.expect(cheap.rows(&conf) > dear.rows(&conf));
}

test "drafter rows: the cost follows the rounds, a row at a time" {
    var c = Cost{};
    for (0..200) |i| {
        c.observePlain(30);
        c.observeRound(2 + @as(u32, @intCast(i % 5)), 30 + 10 * @as(f32, @floatFromInt(1 + i % 5)), 6);
    }
    const costs = c.costs();
    try testing.expectApproxEqAbs(@as(f32, 30 + 6), costs[1], 1);
    try testing.expectApproxEqAbs(@as(f32, 6 + 30 + 30), costs[4], 3);
}

test "drafter rows: a cold step moves the cost by a bounded share, and an unmeasured step drifts back" {
    var c = Cost{};
    c.observePlain(2000);
    c.observeRound(6, 2400, 900);
    try testing.expect(c.plain_ms < 42 * 1.5 and c.draft_ms < 6 * 1.5 and c.step_ms < 13 * 1.5);
    var p = Policy{};
    for (0..40) |_| p.cost.observeRound(3, 400, 6);
    const high = p.cost.step_ms;
    for (0..200) |_| _ = p.next();
    try testing.expect(p.cost.step_ms < high and p.cost.step_ms < 16);
}

test "drafter rows: the confidence is a probability until the rounds say otherwise" {
    var p = Policy{};
    try testing.expectApproxEqAbs(@as(f32, 0.88), p.calib.probability(0.88), 0.04);
    for (0..60) |_| p.calib.observe(0.88, false);
    try testing.expect(p.calib.probability(0.88) < 0.3);
}

test "drafter rows: drafts that keep losing back the next ones off, doubling to a cap, and a paying block clears it" {
    var p = Policy{};
    var owed_seen: [12]u32 = undefined;
    for (&owed_seen) |*o| {
        while (p.next() == .plain) p.observePlain(40);
        p.observeRound(&.{ -3, -3, -3, -3, -3 }, 1, 0, 6, 40);
        o.* = p.gate.owed;
    }
    try testing.expectEqualSlices(u32, &.{ 0, 0, 1, 2, 4, 8, 16, 16, 16, 16, 16, 16 }, &owed_seen);
    var cleared = false;
    for (0..8) |_| {
        while (p.next() == .plain) p.observePlain(40);
        p.observeRound(&.{ 4, 4, 4, 4, 4 }, 6, 5, 6, 108);
        cleared = cleared or p.gate.period == 1;
    }
    try testing.expect(cleared);
}

test "drafter rows: one dismissed block among paying ones owes no plain step" {
    var p = Policy{};
    for (0..30) |i| {
        while (p.next() == .plain) p.observePlain(25);
        if (i % 4 == 3) p.observeRound(&.{ -3, -3, -3, -3, -3 }, 1, 0, 5.5, 25) else p.observeRound(&.{ 2, 2, 2, 2, 2 }, 4, 3, 5.5, 53.5);
        try testing.expectEqual(@as(u32, 0), p.gate.owed);
    }
}

test "drafter rows: a request whose drafts never pay is sent to plain steps, and a paying one is not" {
    var dry = Policy{};
    var plain_after: ?usize = null;
    for (0..200) |i| {
        switch (dry.next()) {
            .plain => {
                dry.observePlain(50);
                plain_after = plain_after orelse i;
            },
            .round => dry.observeRound(&.{ -1, -1, -1, -1, -1 }, 3, 0, 6, 95),
        }
    }
    try testing.expect(plain_after != null);

    var paying = Policy{};
    var plain_ticks: usize = 0;
    for (0..200) |_| {
        switch (paying.next()) {
            .plain => {
                paying.observePlain(50);
                plain_ticks += 1;
            },
            .round => paying.observeRound(&.{ 4, 4, 4, 4, 4 }, 6, 5, 6, 110),
        }
    }
    // Three probe ticks at the start and one set per 512 tokens are all a paying request spends on plain steps.
    try testing.expect(plain_ticks <= 12);
}

// Verify ms by forced rows on the shipped STQ pack after the routed chain is queued from the GPU cache map
// (median of a forced-width sweep run), and the draft ms of the same run.
const verify_table = [_]f32{ 0, 24.9, 36.4, 44.0, 53.5, 61.9, 68.2, 76.0, 84.9 };
const table_draft_ms: f32 = 5.5;

fn warm(p: *Policy) void {
    for (0..20) |_| {
        p.observePlain(verify_table[1]);
        for (2..7) |r| p.cost.observeRound(@intCast(r), verify_table[r], table_draft_ms);
    }
}

fn logit(a: f32) f32 {
    return @log(a / (1 - a));
}

test "drafter rows: at the cheap verify costs a block with 80-88% drafts verifies three rows or more" {
    for ([_]f32{ 0.8, 0.88 }) |a| {
        var p = Policy{};
        warm(&p);
        const l = logit(a);
        try testing.expect(p.rows(&.{ l, l, l, l, l }) >= 3);
    }
}

const Sim = struct {
    rng: std.Random.DefaultPrng = std.Random.DefaultPrng.init(7),
    tokens: u64 = 0,
    ms: f64 = 0,
    plain_ticks: u64 = 0,

    /// `paying` of the blocks carry confidence `hi` and accept each draft with probability `hi_p`; the rest are
    /// dismissed ones (`lo` confidence, nothing accepted).
    fn run(self: *Sim, p: *Policy, paying: f32, hi: f32, lo: f32, budget: u64) void {
        const r = self.rng.random();
        while (self.tokens < budget) {
            if (p.next() == .plain) {
                p.observePlain(verify_table[1]);
                self.tokens += 1;
                self.ms += verify_table[1];
                self.plain_ticks += 1;
                continue;
            }
            const good = r.float(f32) < paying;
            const conf: [5]f32 = @splat(if (good) logit(hi) else lo);
            const rows = p.rows(&conf);
            var accepted: u32 = 0;
            if (good) while (accepted + 1 < rows and r.float(f32) < hi) : (accepted += 1) {};
            const verify = verify_table[@min(rows, 8)];
            p.observeRound(&conf, rows, accepted, table_draft_ms, verify);
            self.tokens += 1 + accepted;
            self.ms += table_draft_ms + verify;
            if (rows == 1) self.plain_ticks += 1;
        }
    }

    fn tokPerS(self: Sim) f64 {
        return @as(f64, @floatFromInt(self.tokens)) / self.ms * 1000;
    }
};

test "drafter rows: mostly paying blocks with a dismissed one now and then keep drafting, as fast as the cheap verify allows" {
    var cur = Policy{};
    var a = Sim{};
    a.run(&cur, 0.75, 0.88, -3, 3000);
    try testing.expect(a.plain_ticks * 8 < a.tokens);
    try testing.expect(a.tokPerS() > 1.15 * 1000 / verify_table[1]);
}

test "drafter rows: novel text, where drafts are worth what their rows cost, stays on plain steps" {
    var p = Policy{};
    var s = Sim{};
    s.run(&p, 1.0, 0.3, -3, 3000);
    try testing.expect(s.plain_ticks * 2 > s.tokens);
    try testing.expect(s.tokPerS() >= 0.97 * 1000 / verify_table[1]);
}

/// One logged round of a greedy request (`SUSHI_DSV41_DSPARK_ROWS=log`): rows verified, drafts kept, draft ms, verify ms.
/// A draft ms of 0 is a plain step.
const Logged = struct { u32, u32, f32, f32 };

/// The first 93 rounds of the first greedy request on a fresh prompt, after the last of which the gate went plain: its
/// serial probe (three plain steps at rounds 8 to 10) read 18 ms, the verifies then ran 10 to 25 percent above the same
/// text's next run (experts not yet cached), and the rounds still paid 16 to 20 ms a token against a plain step's 24.
const fresh_prompt = [_]Logged{
    .{ 3, 1, 4.8, 33.6 }, .{ 2, 0, 4.7, 25.7 }, .{ 2, 0, 4.6, 25.9 }, .{ 3, 0, 4.6, 31.9 },
    .{ 3, 2, 4.6, 33.2 }, .{ 4, 0, 4.7, 39.9 }, .{ 3, 2, 4.6, 30.8 }, .{ 3, 2, 4.7, 32.5 },
    .{ 1, 0, 0, 17.7 },   .{ 1, 0, 0, 18.8 },   .{ 1, 0, 0, 17.6 },   .{ 3, 2, 4.5, 31.4 },
    .{ 3, 1, 4.8, 32.3 }, .{ 3, 0, 4.8, 34.0 }, .{ 2, 0, 4.8, 23.1 }, .{ 3, 2, 5.0, 39.4 },
    .{ 4, 3, 4.7, 56.2 }, .{ 2, 0, 4.8, 25.0 }, .{ 2, 1, 4.8, 24.7 }, .{ 2, 1, 4.8, 26.7 },
    .{ 3, 2, 4.7, 37.7 }, .{ 3, 2, 4.8, 31.4 }, .{ 3, 1, 4.9, 32.4 }, .{ 2, 0, 4.7, 23.3 },
    .{ 2, 0, 4.8, 26.5 }, .{ 2, 1, 4.8, 27.0 }, .{ 3, 1, 4.7, 37.6 }, .{ 2, 0, 4.7, 33.2 },
    .{ 2, 0, 4.7, 25.9 }, .{ 3, 2, 4.8, 31.8 }, .{ 3, 0, 5.0, 30.5 }, .{ 2, 1, 4.8, 25.1 },
    .{ 3, 2, 5.1, 33.9 }, .{ 2, 1, 4.7, 29.8 }, .{ 5, 4, 5.0, 67.1 }, .{ 3, 1, 4.8, 36.6 },
    .{ 5, 4, 4.8, 52.1 }, .{ 3, 1, 4.9, 33.0 }, .{ 3, 2, 5.0, 32.8 }, .{ 4, 1, 5.0, 48.8 },
    .{ 3, 2, 5.0, 38.7 }, .{ 3, 2, 5.1, 35.4 }, .{ 4, 3, 5.0, 58.3 }, .{ 4, 2, 4.8, 47.7 },
    .{ 5, 1, 4.7, 55.1 }, .{ 6, 5, 5.1, 74.6 }, .{ 6, 5, 5.0, 64.0 }, .{ 3, 0, 4.8, 29.1 },
    .{ 3, 2, 5.0, 35.2 }, .{ 6, 0, 5.2, 66.9 }, .{ 6, 5, 4.8, 63.6 }, .{ 5, 4, 5.0, 48.5 },
    .{ 2, 1, 4.9, 27.1 }, .{ 2, 1, 5.2, 33.7 }, .{ 2, 0, 4.9, 26.4 }, .{ 2, 1, 5.1, 27.2 },
    .{ 2, 0, 4.9, 24.1 }, .{ 2, 0, 4.8, 24.6 }, .{ 2, 1, 5.1, 30.6 }, .{ 2, 0, 4.8, 24.2 },
    .{ 2, 0, 5.1, 26.4 }, .{ 3, 2, 4.9, 36.1 }, .{ 6, 5, 4.9, 59.0 }, .{ 3, 0, 5.1, 34.2 },
    .{ 6, 5, 5.0, 57.5 }, .{ 3, 2, 5.1, 39.9 }, .{ 3, 2, 5.0, 39.4 }, .{ 2, 0, 4.9, 30.1 },
    .{ 2, 1, 5.0, 27.2 }, .{ 3, 1, 5.0, 33.3 }, .{ 2, 1, 5.0, 24.8 }, .{ 2, 0, 5.0, 23.8 },
    .{ 2, 1, 4.8, 24.9 }, .{ 2, 0, 5.0, 27.0 }, .{ 2, 0, 5.0, 30.6 }, .{ 2, 0, 4.8, 23.9 },
    .{ 3, 1, 5.2, 35.0 }, .{ 3, 0, 5.1, 32.2 }, .{ 3, 2, 5.0, 37.4 }, .{ 2, 1, 5.0, 26.3 },
    .{ 2, 0, 4.7, 30.1 }, .{ 3, 2, 5.0, 39.3 }, .{ 4, 0, 5.0, 75.0 }, .{ 1, 0, 0, 19.4 },
    .{ 4, 3, 4.7, 48.6 }, .{ 4, 0, 4.8, 57.6 }, .{ 1, 0, 0, 23.4 },   .{ 2, 1, 4.6, 29.1 },
    .{ 3, 2, 4.8, 45.4 }, .{ 3, 2, 4.8, 35.3 }, .{ 2, 1, 4.8, 31.1 }, .{ 2, 0, 4.9, 25.8 },
    .{ 2, 0, 4.7, 25.7 },
};

test "drafter rows: a stretch of plain steps ends after the three that price the step afresh when the tripping window pays against them" {
    var p = Policy{};
    const conf: [5]f32 = @splat(0);
    for (fresh_prompt) |r| {
        const want: spec_cost_gate.Action = if (r[2] == 0) .plain else .round;
        try testing.expectEqual(want, p.next());
        if (r[2] == 0) p.observePlain(r[3]) else p.observeRound(&conf, r[0], r[1], r[2], r[3]);
    }
    // The gate trips here on its early probe's 18 ms; the stretch's own plain steps (the log's next three) price the
    // step at 22.5 ms, which the 20 ms a token the window paid beats, so the stretch ends after them.
    for ([_]f32{ 18.5, 20.7, 24.3 }) |ms| {
        try testing.expectEqual(spec_cost_gate.Action.plain, p.next());
        p.observePlain(ms);
    }
    try testing.expectEqual(spec_cost_gate.Action.round, p.next());
}

test "drafter rows: rounds dearer per token than the plain step it measures stop drafting for the whole stretch" {
    var p = Policy{};
    const conf: [5]f32 = @splat(0);
    // Rounds of 35.5 ms for one or two tokens (21.3 ms a token) against a measured plain step of 18.5 ms.
    var n: usize = 0;
    while (p.gate.mode != .plain) : (n += 1) {
        try testing.expect(n < 40);
        switch (p.next()) {
            .plain => p.observePlain(18.5),
            .round => p.observeRound(&conf, 3, if (n % 3 == 0) 0 else 1, 5, 30.5),
        }
    }
    var plain: usize = 0;
    while (p.next() == .plain) : (plain += 1) p.observePlain(18.5);
    try testing.expect(plain >= 60);
}

test "drafter rows: the depth flags give a verify width of depth + 1, clamped to the block" {
    const r = Range.of;
    try testing.expectEqual(Range{ .min_rows = 1, .max_rows = 6 }, r(.{}, 5));
    try testing.expectEqual(Range{ .min_rows = 1, .max_rows = 4 }, r(.{ .max = 3 }, 5));
    try testing.expectEqual(Range{ .min_rows = 1, .max_rows = 6, .clamped = true }, r(.{ .max = 8 }, 5));
    try testing.expectEqual(Range{ .min_rows = 3, .max_rows = 6 }, r(.{ .min = 2 }, 5));
    try testing.expectEqual(Range{ .min_rows = 6, .max_rows = 6, .clamped = true }, r(.{ .min = 8 }, 5));
    try testing.expectEqual(Range{ .min_rows = 3, .max_rows = 6 }, r(.{ .min = 2, .max = 5 }, 5));
    try testing.expectEqual(Range{ .min_rows = 3, .max_rows = 3 }, r(.{ .min = 2, .max = 2 }, 5));
    try testing.expectEqual(Range{ .min_rows = 2, .max_rows = 2 }, r(.{ .min = 1, .max = 1 }, 5));
    try testing.expectEqual(Range{ .min_rows = 6, .max_rows = 6, .clamped = true }, r(.{ .min = 7, .max = 7 }, 5));
}

test "drafter rows: a max depth caps the verify width, a min depth floors it, equal values pin it" {
    const sure = [_]f32{ 5, 5, 5, 5, 5 };
    const doubtful = [_]f32{ -3, -3, -3, -3, -3 };
    const capped = Policy.init(.{ .max = 2 }, 5);
    try testing.expectEqual(@as(u32, 3), capped.rows(&sure));
    try testing.expectEqual(@as(u32, 1), capped.rows(&doubtful));
    const floored = Policy.init(.{ .min = 3 }, 5);
    try testing.expectEqual(@as(u32, 6), floored.rows(&sure));
    try testing.expectEqual(@as(u32, 4), floored.rows(&doubtful));
    const pinned = Policy.init(.{ .min = 2, .max = 2 }, 5);
    try testing.expectEqual(@as(u32, 3), pinned.rows(&sure));
    try testing.expectEqual(@as(u32, 3), pinned.rows(&doubtful));
}

test "drafter rows: a floored width never schedules a plain step, however badly the drafts lose" {
    var p = Policy.init(.{ .min = 2 }, 5);
    for (0..200) |_| {
        try testing.expectEqual(spec_cost_gate.Action.round, p.next());
        p.observeRound(&.{ -3, -3, -3, -3, -3 }, 3, 0, 5.5, 44);
    }
    var free = Policy{};
    var plain: usize = 0;
    for (0..200) |_| {
        switch (free.next()) {
            .plain => {
                free.observePlain(25);
                plain += 1;
            },
            .round => free.observeRound(&.{ -3, -3, -3, -3, -3 }, 1, 0, 5.5, 25),
        }
    }
    try testing.expect(plain > 100);
}

test "drafter rows: confidence distinguishes cheap second rows from unlikely proposals within a calibration bin" {
    var p = Policy{};
    p.cost = .{ .plain_ms = 15, .step_ms = 3.3, .draft_ms = 2.7 };
    try testing.expectEqual(@as(u32, 1), p.rows(&.{logit(0.05)}));
    try testing.expectEqual(@as(u32, 2), p.rows(&.{logit(0.4)}));
}

test "drafter rows: modelled timings keep the injected cost fixed while the gate still decides rounds vs plain" {
    const dear_cost: Cost = .{ .plain_ms = 900, .step_ms = 3, .draft_ms = 1, .prior = 3 };
    const cheap_cost: Cost = .{ .plain_ms = 5, .step_ms = 40, .draft_ms = 1, .prior = 40 };
    const conf = [_]f32{ 0, 0, 0, 0, 0 };
    var dear = Policy{};
    dear.cost = dear_cost;
    var cheap = Policy{};
    cheap.cost = cheap_cost;
    var dear_plain: usize = 0;
    var cheap_plain: usize = 0;
    for (0..60) |_| {
        switch (dear.next()) {
            .plain => {
                dear.observePlain(dear_cost.plain_ms);
                dear_plain += 1;
            },
            .round => {
                const r = dear.rows(&conf);
                dear.observeRound(&conf, r, 0, dear_cost.draft_ms, dear_cost.verifyMs(r));
            },
        }
        switch (cheap.next()) {
            .plain => {
                cheap.observePlain(cheap_cost.plain_ms);
                cheap_plain += 1;
            },
            .round => {
                const r = cheap.rows(&conf);
                cheap.observeRound(&conf, r, 0, cheap_cost.draft_ms, cheap_cost.verifyMs(r));
            },
        }
    }
    try testing.expectApproxEqAbs(dear_cost.plain_ms, dear.cost.plain_ms, 1e-3);
    try testing.expectApproxEqAbs(dear_cost.step_ms, dear.cost.step_ms, 1e-3);
    try testing.expectApproxEqAbs(dear_cost.draft_ms, dear.cost.draft_ms, 1e-3);
    try testing.expectEqual(@TypeOf(dear.gate.mode).rounds, dear.gate.mode);
    try testing.expectApproxEqAbs(cheap_cost.plain_ms, cheap.cost.plain_ms, 1e-3);
    try testing.expectApproxEqAbs(cheap_cost.step_ms, cheap.cost.step_ms, 1e-3);
    try testing.expectApproxEqAbs(cheap_cost.draft_ms, cheap.cost.draft_ms, 1e-3);
    try testing.expectEqual(@TypeOf(cheap.gate.mode).plain, cheap.gate.mode);
    try testing.expect(dear.rows(&conf) > 1);
    try testing.expectEqual(@as(u32, 1), cheap.rows(&conf));
    try testing.expect(cheap_plain > 0);
    try testing.expect(cheap.gate.plain_tokens > 0);
}

test "drafter rows: nextIsPlainAfterPlain is true only when the following tick is guaranteed plain" {
    var p = Policy{};
    p.gate.mode = .probe;
    p.gate.probe_seen = 0;
    try testing.expectEqual(spec_cost_gate.Action.plain, p.next());
    try testing.expect(p.nextIsPlainAfterPlain());
    p.observePlain(20);
    try testing.expectEqual(spec_cost_gate.Action.plain, p.next());
    try testing.expect(p.nextIsPlainAfterPlain());
    p.observePlain(20);
    try testing.expectEqual(spec_cost_gate.Action.plain, p.next());
    try testing.expect(!p.nextIsPlainAfterPlain());
    p.observePlain(20);
    try testing.expectEqual(spec_cost_gate.Action.round, p.next());

    var q = Policy{};
    q.gate.mode = .plain;
    q.gate.retrial = 6;
    q.gate.plain_tokens = 0;
    q.gate.ms = 1000;
    q.gate.tokens = 1;
    const want = [_]bool{ true, true, false, true, true, false };
    for (want) |w| {
        try testing.expectEqual(spec_cost_gate.Action.plain, q.next());
        try testing.expectEqual(w, q.nextIsPlainAfterPlain());
        q.observePlain(20);
    }
    try testing.expectEqual(spec_cost_gate.Action.round, q.next());

    var r = Policy{};
    r.gate.owed = 2;
    try testing.expectEqual(spec_cost_gate.Action.plain, r.next());
    try testing.expect(r.nextIsPlainAfterPlain());
    r.observePlain(20);
    try testing.expectEqual(spec_cost_gate.Action.plain, r.next());
    try testing.expect(!r.nextIsPlainAfterPlain());
    r.observePlain(20);
    try testing.expectEqual(spec_cost_gate.Action.round, r.next());
}

test "drafter rows: nextIsPlainAfter(2) is false one tick before any probe, reprice, retrial or owed boundary" {
    var p = Policy{};
    p.gate.mode = .probe;
    p.gate.probe_seen = 0;
    const want_probe = [_]bool{ true, false, false };
    for (want_probe) |w| {
        try testing.expectEqual(spec_cost_gate.Action.plain, p.next());
        try testing.expectEqual(w, p.nextIsPlainAfter(2));
        p.observePlain(20);
    }

    var q = Policy{};
    q.gate.mode = .plain;
    q.gate.retrial = 6;
    q.gate.plain_tokens = 0;
    q.gate.ms = 1000;
    q.gate.tokens = 1;
    const want_plain = [_]bool{ true, false, false, true, false, false };
    for (want_plain) |w| {
        try testing.expectEqual(spec_cost_gate.Action.plain, q.next());
        try testing.expectEqual(w, q.nextIsPlainAfter(2));
        q.observePlain(20);
    }

    var r = Policy{};
    r.gate.owed = 3;
    const want_owed = [_]bool{ true, false, false };
    for (want_owed) |w| {
        try testing.expectEqual(spec_cost_gate.Action.plain, r.next());
        try testing.expectEqual(w, r.nextIsPlainAfter(2));
        r.observePlain(20);
    }
}

test "drafter rows: pipelined plain ticks do not inflate serial verify step_ms or cut drafted rows" {
    var p = Policy{};
    const hi = logit(0.85);
    for (0..40) |_| {
        p.observePipelinedPlain(15.4);
        p.observePipelinedPlain(15.4);
        p.observePipelinedPlain(15.4);
        p.observeRound(&.{ -3, -3, -3, -3, -3 }, 1, 0, 3.6, 17.9);
        p.observeRound(&.{ hi, hi, hi, hi, hi }, 3, 2, 3.6, 22.6);
    }
    const l = logit(0.75);
    const chosen = p.rows(&.{ l, l, l, l, l });
    errdefer std.debug.print("drafter rows cost: plain_ms={d:.3} step_ms={d:.3} chosen={d}\n", .{ p.cost.plain_ms, p.cost.step_ms, chosen });
    try testing.expect(p.cost.step_ms < 2.8);
    try testing.expect(chosen >= 5);
    try testing.expectApproxEqAbs(@as(f32, 15.4), p.cost.plain_ms, 0.1);
    try testing.expectApproxEqAbs(@as(f32, 17.9), p.cost.verifyBase(), 0.1);
}

test "drafter rows: serial plain growth keeps verifyBase equal to plain_ms so doubtful blocks stay 1-row" {
    var p = Policy{};
    const hi = logit(0.85);
    const doubtful = [_]f32{ -5, -5, -5, -5, -5 };
    for (0..80) |_| p.calib.observe(sigmoid(-5), false);
    for (0..20) |_| {
        p.observePlain(20);
        p.observeRound(&doubtful, 1, 0, 6, 20);
        p.observeRound(&.{ hi, hi, hi, hi, hi }, 3, 2, 6, 38);
    }
    for (0..40) |_| p.observePlain(55);
    const costs = p.cost.costs();
    const chosen = p.rows(&doubtful);
    errdefer std.debug.print("serial growth: plain_ms={d:.2} verify_base={d:.2} costs[1]={d:.2} costs[2]={d:.2} chosen={d}\n", .{ p.cost.plain_ms, p.cost.verifyBase(), costs[1], costs[2], chosen });
    try testing.expectEqual(p.cost.plain_ms, p.cost.verifyBase());
    try testing.expect(costs[2] > costs[1]);
    try testing.expectEqual(@as(u32, 1), chosen);
}

test "drafter rows: pipelined plain growth keeps verifyBase at least plain_ms so doubtful blocks stay 1-row" {
    var p = Policy{};
    const hi = logit(0.85);
    const doubtful = [_]f32{ -5, -5, -5, -5, -5 };
    for (0..80) |_| p.calib.observe(sigmoid(-5), false);
    for (0..40) |_| {
        p.observePipelinedPlain(15.4);
        p.observeRound(&doubtful, 1, 0, 3.6, 17.9);
        p.observeRound(&.{ hi, hi, hi, hi, hi }, 3, 2, 3.6, 22.6);
    }
    for (0..40) |_| p.observePipelinedPlain(55);
    const costs = p.cost.costs();
    const chosen = p.rows(&doubtful);
    errdefer std.debug.print("pipelined growth: plain_ms={d:.2} verify_base={d:.2} costs[1]={d:.2} costs[2]={d:.2} chosen={d}\n", .{ p.cost.plain_ms, p.cost.verifyBase(), costs[1], costs[2], chosen });
    try testing.expectApproxEqAbs(p.cost.plain_ms + 2.5, p.cost.verifyBase(), 0.2);
    try testing.expect(p.cost.verifyBase() >= p.cost.plain_ms);
    try testing.expect(costs[2] > costs[1]);
    try testing.expectEqual(@as(u32, 1), chosen);
}

test "drafter rows: observeGroupPrior converges high and low, clamps to [0.05, 0.98], and ignores non-finite samples" {
    var p = Policy{};
    try testing.expectApproxEqAbs(@as(f32, 0.75), p.group_accept_prior, 1e-6);

    // Non-finite or non-positive trials must be no-ops.
    p.observeGroupPrior(std.math.nan(f32), 1.0);
    try testing.expectApproxEqAbs(@as(f32, 0.75), p.group_accept_prior, 1e-6);
    p.observeGroupPrior(std.math.inf(f32), 1.0);
    try testing.expectApproxEqAbs(@as(f32, 0.75), p.group_accept_prior, 1e-6);
    p.observeGroupPrior(0.5, std.math.nan(f32));
    try testing.expectApproxEqAbs(@as(f32, 0.75), p.group_accept_prior, 1e-6);
    p.observeGroupPrior(0.5, 0.0);
    try testing.expectApproxEqAbs(@as(f32, 0.75), p.group_accept_prior, 1e-6);
    p.observeGroupPrior(0.5, -1.0);
    try testing.expectApproxEqAbs(@as(f32, 0.75), p.group_accept_prior, 1e-6);

    // Converge high and clamp at 0.98 even when hits > trials.
    for (0..40) |_| p.observeGroupPrior(2.0, 1.0);
    try testing.expectApproxEqAbs(@as(f32, 0.98), p.group_accept_prior, 1e-4);
    try testing.expect(p.group_accept_prior <= 0.98);

    // Invalid sample after convergence remains a no-op.
    const high_before = p.group_accept_prior;
    p.observeGroupPrior(std.math.nan(f32), 1.0);
    try testing.expectEqual(high_before, p.group_accept_prior);

    // Converge low and clamp at 0.05 even for negative hits.
    for (0..40) |_| p.observeGroupPrior(-1.0, 1.0);
    try testing.expectApproxEqAbs(@as(f32, 0.05), p.group_accept_prior, 1e-4);
    try testing.expect(p.group_accept_prior >= 0.05);
}

test "drafter rows: observeGroupPrior avoids stopping-time downward bias on multi-draft verified streams" {
    var prng = std.Random.DefaultPrng.init(0x5eed1234);
    const rng = prng.random();
    var p_verified = Policy{};
    var p_unverified = Policy{};

    // Verified stream: true per-token acceptance p=0.80 with D=4 drafts; unverified stream: p=0.68 with trials=1.0.
    for (0..200) |_| {
        var accepted: u32 = 0;
        for (0..4) |_| {
            if (rng.float(f32) < 0.80) accepted += 1 else break;
        }
        const trials: u32 = @min(accepted + 1, 4);
        p_verified.observeGroupPrior(@floatFromInt(accepted), @floatFromInt(trials));
        p_unverified.observeGroupPrior(0.68, 1.0);
    }

    try testing.expectApproxEqAbs(@as(f32, 0.68), p_unverified.group_accept_prior, 1e-3);
    try testing.expect(p_verified.group_accept_prior > p_unverified.group_accept_prior);
    try testing.expect(p_verified.group_accept_prior > 0.72);
}

test "drafter rows: draftCap clamps solo drafting to --mtp-max-depth, remaining budget, and draftLimit while leaving .rows/.sweep diagnostics unclamped" {
    var unbounded = Policy.init(.{}, 5);
    try testing.expectEqual(@as(?u32, null), unbounded.draftCap(.off, null, 5, null));
    try testing.expectEqual(@as(?u32, null), unbounded.draftCap(.log, null, 5, 6));
    try testing.expectEqual(@as(?u32, null), unbounded.draftCap(.off, 3, 5, 16));

    // Remaining token budget clamps to `rem_tokens -| 1` (returning `0` when only t1 remains).
    try testing.expectEqual(@as(?u32, 3), unbounded.draftCap(.off, null, 5, 4));
    try testing.expectEqual(@as(?u32, 1), unbounded.draftCap(.off, 3, 5, 2));
    try testing.expectEqual(@as(?u32, 0), unbounded.draftCap(.off, null, 5, 1));
    try testing.expectEqual(@as(?u32, 0), unbounded.draftCap(.off, null, 5, 0));
    try testing.expectEqual(@as(?u32, null), unbounded.draftCap(.{ .rows = 6 }, 6, 5, 1));
    try testing.expectEqual(@as(?u32, null), unbounded.draftCap(.sweep, 6, 5, 1));

    unbounded.low_stages = 3;
    try testing.expectEqual(@as(?u32, Policy.short_drafts), unbounded.draftCap(.off, null, 5, null));
    try testing.expectEqual(@as(?u32, Policy.short_drafts), unbounded.draftCap(.off, null, 5, 4));
    try testing.expectEqual(@as(?u32, 1), unbounded.draftCap(.off, null, 5, 2));
    try testing.expectEqual(@as(?u32, null), unbounded.draftCap(.off, 3, 5, null));

    var capped = Policy.init(.{ .max = 3 }, 5);
    try testing.expectEqual(@as(?u32, 3), capped.draftCap(.off, null, 5, null));
    try testing.expectEqual(@as(?u32, 3), capped.draftCap(.log, null, 5, 16));
    try testing.expectEqual(@as(?u32, 3), capped.draftCap(.off, 3, 5, 16));
    try testing.expectEqual(@as(?u32, 2), capped.draftCap(.off, null, 5, 3));
    capped.low_stages = 3;
    try testing.expectEqual(@as(?u32, Policy.short_drafts), capped.draftCap(.off, null, 5, null));

    var tighter = Policy.init(.{ .max = 1 }, 5);
    tighter.low_stages = 3;
    try testing.expectEqual(@as(?u32, 1), tighter.draftCap(.off, null, 5, null));

    // `range.max_rows == 1` returns `0` (plain 1-row step; caller must skip drafting).
    var plain_only = Policy.init(.{}, 5);
    plain_only.range.max_rows = 1;
    try testing.expectEqual(@as(?u32, 0), plain_only.draftCap(.off, null, 5, 16));

    // Pinned depth below block clamps pre-drafting too, while .rows and .sweep diagnostics stay unclamped.
    const pinned = Policy.init(.{ .min = 2, .max = 2 }, 5);
    try testing.expectEqual(@as(?u32, 2), pinned.draftCap(.off, null, 5, null));
    try testing.expectEqual(@as(?u32, null), pinned.draftCap(.{ .rows = 6 }, 6, 5, null));
    try testing.expectEqual(@as(?u32, null), pinned.draftCap(.sweep, 6, 5, null));
    try testing.expectEqual(@as(?u32, null), tighter.draftCap(.{ .rows = 5 }, 5, 5, null));
    try testing.expectEqual(@as(?u32, null), tighter.draftCap(.sweep, 5, 5, null));
}

test "drafter rows: wide block (B=15) adaptive draftLimit ladder starts at 5, climbs on high acceptance, and steps down after 3 misses" {
    var p = Policy.init(.{}, 15);
    const conf = [_]f32{ 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0 };
    // Starts at rung 1 (5 drafts) so prose & cold starts pay low draft cost.
    try testing.expectEqual(@as(?u32, 5), p.draftLimit());
    try testing.expectEqual(@as(?u32, 5), p.draftCap(.off, null, 15, null));
    try testing.expectEqual(@as(?u32, null), p.draftCap(.{ .rows = 16 }, 16, 15, null));
    try testing.expectEqual(@as(?u32, null), p.draftCap(.sweep, 16, 15, null));

    // Plateau at rung 5 (accepted = 1..2) holds at 5 and clears low streak; 3 consecutive 0-accept rounds drop to 2.
    p.observeRound(&conf, 6, 0, 2.1, 20);
    p.observeRound(&conf, 6, 0, 2.1, 20);
    try testing.expectEqual(@as(?u32, 5), p.draftLimit()); // 2 low rounds do not drop
    p.observeRound(&conf, 6, 1, 2.1, 20);
    try testing.expectEqual(@as(?u32, 5), p.draftLimit()); // resets streak
    p.observeRound(&conf, 6, 0, 2.1, 20);
    p.observeRound(&conf, 6, 0, 2.1, 20);
    try testing.expectEqual(@as(?u32, 5), p.draftLimit());
    p.observeRound(&conf, 6, 0, 2.1, 20);
    try testing.expectEqual(@as(?u32, 2), p.draftLimit()); // 3 consecutive < 1 -> drops to 2

    // Climb back up: 2 -> 5 -> 8 -> 12 -> null (full 15).
    p.observeRound(&conf, 3, 1, 1.8, 18);
    try testing.expectEqual(@as(?u32, 2), p.draftLimit()); // < 2 stays at 2
    p.observeRound(&conf, 3, 2, 1.8, 18);
    try testing.expectEqual(@as(?u32, 5), p.draftLimit());
    p.observeRound(&conf, 6, 3, 2.2, 22);
    try testing.expectEqual(@as(?u32, 8), p.draftLimit());
    p.observeRound(&conf, 9, 5, 2.6, 26);
    try testing.expectEqual(@as(?u32, 12), p.draftLimit());
    p.observeRound(&conf, 13, 8, 3.1, 32);
    try testing.expectEqual(@as(?u32, null), p.draftLimit()); // top rung = full 15

    // Step down 1 rung per 3 consecutive rounds below prev threshold: 15 -> 12 -> 8 -> 5.
    p.observeRound(&conf, 16, 7, 3.5, 36);
    p.observeRound(&conf, 16, 7, 3.5, 36);
    try testing.expectEqual(@as(?u32, null), p.draftLimit());
    p.observeRound(&conf, 16, 7, 3.5, 36);
    try testing.expectEqual(@as(?u32, 12), p.draftLimit());

    p.observeRound(&conf, 13, 4, 3.1, 32);
    p.observeRound(&conf, 13, 4, 3.1, 32);
    p.observeRound(&conf, 13, 4, 3.1, 32);
    try testing.expectEqual(@as(?u32, 8), p.draftLimit());

    p.observeRound(&conf, 9, 2, 2.6, 26);
    p.observeRound(&conf, 9, 2, 2.6, 26);
    p.observeRound(&conf, 9, 2, 2.6, 26);
    try testing.expectEqual(@as(?u32, 5), p.draftLimit());

    // Grouped rounds also advance and step down the adaptive ladder (never frozen at 5 in grouped mode).
    var pg = Policy.init(.{}, 15);
    try testing.expectEqual(@as(?u32, 5), pg.draftLimit());
    pg.observeGroupedRound(&conf, 6, 3);
    try testing.expectEqual(@as(?u32, 8), pg.draftLimit());
    pg.observeGroupedRound(&conf, 9, 5);
    try testing.expectEqual(@as(?u32, 12), pg.draftLimit());
    pg.observeGroupedRound(&conf, 13, 8);
    try testing.expectEqual(@as(?u32, null), pg.draftLimit());
    pg.observeGroupedRound(&conf, 16, 7);
    pg.observeGroupedRound(&conf, 16, 7);
    pg.observeGroupedRound(&conf, 16, 7);
    try testing.expectEqual(@as(?u32, 12), pg.draftLimit());

    // Intermediate block (B=8): starts at 5, climbs to null (full 8) on accepted >= 3.
    var p8 = Policy.init(.{}, 8);
    try testing.expectEqual(@as(?u32, 5), p8.draftLimit());
    p8.observeRound(&conf, 6, 3, 2.2, 22);
    try testing.expectEqual(@as(?u32, null), p8.draftLimit());

    // Floored min depth disables adaptive draftLimit shrinking.
    const floored = Policy.init(.{ .min = 4 }, 15);
    try testing.expectEqual(@as(?u32, null), floored.draftLimit());
}

test "drafter rows: initWithPriors keeps resident step_ms drift near resident prior instead of streamed 9 ms" {
    var res = Policy.initWithPriors(.{}, 15, .{ .plain_ms = 24, .step_ms = 2.5, .draft_ms = 3.0 });
    var def = Policy.init(.{}, 15);
    try testing.expectApproxEqAbs(@as(f32, 2.5), res.cost.step_ms, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 2.5), res.cost.prior, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 9.0), def.cost.prior, 1e-6);

    // After many ticks without multi-row verify observations, resident step_ms stays at 2.5 ms while default stays at 9 ms.
    for (0..100) |_| {
        _ = res.next();
        _ = def.next();
    }
    try testing.expectApproxEqAbs(@as(f32, 2.5), res.cost.step_ms, 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 9.0), def.cost.step_ms, 1e-3);

    // On a high-confidence B=15 block (~88% per draft), resident priors select a wide verify (>= 8 rows).
    const hi = logit(0.88);
    const conf15: [15]f32 = @splat(hi);
    try testing.expect(res.rows(&conf15) >= 8);
    try testing.expect(res.rows(&conf15) > def.rows(&conf15));
}
