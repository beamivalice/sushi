//! A drafter round's verify width and solo cost policy. Pure data, no MLX; canonical types,
//! cost model, and width picker live in `src/spec/{types,cost_model,planner}.zig`.
const std = @import("std");
const cost_model = @import("spec/cost_model.zig");
const planner = @import("spec/planner.zig");
const sampler_types = @import("sampler_types.zig");
const spec_cost_gate = @import("spec_cost_gate.zig");
const spec_types = @import("spec/types.zig");

pub const max_drafts = spec_types.max_drafts;
pub const default_block = spec_types.default_block;
pub const Diag = spec_types.Diag;
pub const parseDiag = spec_types.parseDiag;
pub const Resume = spec_types.Resume;

/// A block drafter drafts argmax tokens, a point mass the verify rows accept exactly at any temperature. Penalties
/// shift the rows as in an MTP round, and a thinking bound fires between rounds (`thinkBoundTick`), after which the
/// request decodes serially.
pub fn eligible(sampling: sampler_types.SamplingParams) bool {
    return !sampler_types.mtpUnsupported(sampling);
}

pub const Cost = cost_model.SoloCost;
pub const Range = planner.Range;
pub const CostPriors = cost_model.SoloCostPriors;
pub const Policy = planner.SoloPolicy;
pub const ConfLogit = planner.ConfLogit;
pub const UnitProb = planner.UnitProb;
pub const DraftCount = planner.DraftCount;
pub const VerifyRows = planner.VerifyRows;
pub const survivalDraftCount = planner.survivalDraftCount;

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
    const p88 = UnitProb.clamp(0.88);
    try testing.expectApproxEqAbs(@as(f32, 0.88), p.calib.probability(p88).raw, 0.04);
    for (0..60) |_| p.calib.observe(p88, false);
    try testing.expect(p.calib.probability(p88).raw < 0.3);
}

test "drafter rows: drafts that keep losing back the next ones off, doubling to a cap, and a paying block clears it" {
    var p = Policy{};
    // Establish a measured plain baseline (post-probe) so fast-backoff is active without relying on pre-probe leaks.
    p.observePlain(40);
    p.cost.plain_ms = 40;
    p.cost.plain_measured = true;
    p.gate.serial_ms = 40;
    p.gate.edge = 0;
    var owed_seen: [10]u32 = undefined;
    for (&owed_seen) |*o| {
        while (p.next() == .plain) p.observePlain(40);
        p.observeRound(&.{ -3, -3, -3, -3, -3 }, 1, 0, 6, 40);
        o.* = p.gate.owed;
    }
    // Requires min_loss_streak (3) consecutive losing rounds before backing off, then doubles 1 -> 2 -> 4 -> 8 -> 16.
    try testing.expectEqualSlices(u32, &.{ 0, 0, 1, 2, 4, 8, 16, 16, 16, 16 }, &owed_seen);
    // A single paying block immediately clears period back to 1 under only_on_loss.
    while (p.next() == .plain) p.observePlain(40);
    p.observeRound(&.{ 4, 4, 4, 4, 4 }, 6, 5, 6, 108);
    try testing.expectEqual(@as(u32, 1), p.gate.period);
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
    const conf: [5]f32 = @splat(0);
    // 1. On the logged fresh_prompt trace, isolated single-round SSD-miss spikes (rounds 82 & 85) no longer
    //    inject spurious 1-tick fast_backoff plain steps, and warm-probe margin keeps the paying stream in `.rounds`.
    {
        var p = Policy{};
        var plain_count: usize = 0;
        for (fresh_prompt) |r| {
            if (r[2] == 0) continue; // replay only the drafted rounds; let policy schedule its own probes
            while (p.next() == .plain) {
                p.observePlain(18.2);
                plain_count += 1;
            }
            p.observeRound(&conf, r[0], r[1], r[2], r[3]);
        }
        try testing.expectEqual(@as(usize, 3), plain_count); // only the 3-tick serial probe
        try testing.expectEqual(@TypeOf(p.gate.mode).rounds, p.gate.mode);
    }

    // 2. When a genuinely slow window (22 ms/tok) trips `.plain` against a warm early probe (18 ms),
    //    three fresh plain steps pricing at 23.5 ms trigger `episode_reprice` and resume `.round` on tick 4.
    var q = Policy{};
    var steps: usize = 0;
    while (q.gate.mode != .plain) : (steps += 1) {
        try testing.expect(steps < 40);
        switch (q.next()) {
            .plain => q.observePlain(18.0),
            .round => q.observeRound(&conf, 3, 1, 5.0, 39.0), // 44 ms / 2 tok = 22 ms/tok > 18 * 1.12
        }
    }
    for ([_]f32{ 18.5, 22.5, 24.5 }) |ms| {
        try testing.expectEqual(spec_cost_gate.Action.plain, q.next());
        q.observePlain(ms);
    }
    try testing.expectEqual(spec_cost_gate.Action.round, q.next());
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
    for (0..80) |_| p.calib.observe(UnitProb.fromLogit(ConfLogit.fromRaw(-5)), false);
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
    for (0..80) |_| p.calib.observe(UnitProb.fromLogit(ConfLogit.fromRaw(-5)), false);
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

test "drafter rows: wide block (B=15) adaptive draftLimit ladder starts at 5, climbs on burst saturation, and steps down after 2 misses" {
    var p = Policy.init(.{}, 15);
    const conf = [_]f32{ 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0 };
    // Starts at rung 1 (5 drafts) so prose & cold starts pay low draft cost.
    try testing.expectEqual(@as(?u32, 5), p.draftLimit());
    try testing.expectEqual(@as(?u32, 5), p.draftCap(.off, null, 15, null));
    try testing.expectEqual(@as(?u32, null), p.draftCap(.{ .rows = 16 }, 16, 15, null));
    try testing.expectEqual(@as(?u32, null), p.draftCap(.sweep, 16, 15, null));

    // Plateau at rung 5 (accepted = 1..4) holds at 5 and clears low streak; 2 consecutive 0-accept rounds drop to 2.
    p.observeRound(&conf, 6, 0, 2.1, 20);
    try testing.expectEqual(@as(?u32, 5), p.draftLimit()); // 1 low round does not drop
    p.observeRound(&conf, 6, 4, 2.1, 20);
    try testing.expectEqual(@as(?u32, 5), p.draftLimit()); // 4/5 resets streak without widening past 5
    p.observeRound(&conf, 6, 0, 2.1, 20);
    try testing.expectEqual(@as(?u32, 5), p.draftLimit());
    p.observeRound(&conf, 6, 0, 2.1, 20);
    try testing.expectEqual(@as(?u32, 2), p.draftLimit()); // 2 consecutive < 1 -> drops to 2

    // Climb back up: 2 -> 5 -> 8 -> 12 -> null (full 15) on full 5/5 & burst saturation.
    p.observeRound(&conf, 3, 1, 1.8, 18);
    try testing.expectEqual(@as(?u32, 2), p.draftLimit()); // < 2 stays at 2
    p.observeRound(&conf, 3, 2, 1.8, 18);
    try testing.expectEqual(@as(?u32, 5), p.draftLimit());
    p.observeRound(&conf, 6, 5, 2.2, 22);
    try testing.expectEqual(@as(?u32, 8), p.draftLimit());
    p.observeRound(&conf, 9, 7, 2.6, 26);
    try testing.expectEqual(@as(?u32, 12), p.draftLimit());
    p.observeRound(&conf, 13, 10, 3.1, 32);
    try testing.expectEqual(@as(?u32, null), p.draftLimit()); // top rung = full 15

    // Step down 1 rung per 2 consecutive rounds below down threshold: 15 -> 12 -> 8 -> 5.
    p.observeRound(&conf, 16, 8, 3.5, 36);
    try testing.expectEqual(@as(?u32, null), p.draftLimit());
    p.observeRound(&conf, 16, 8, 3.5, 36);
    try testing.expectEqual(@as(?u32, 12), p.draftLimit());

    p.observeRound(&conf, 13, 5, 3.1, 32);
    p.observeRound(&conf, 13, 5, 3.1, 32);
    try testing.expectEqual(@as(?u32, 8), p.draftLimit());

    p.observeRound(&conf, 9, 3, 2.6, 26);
    p.observeRound(&conf, 9, 3, 2.6, 26);
    try testing.expectEqual(@as(?u32, 5), p.draftLimit());

    // Grouped rounds also advance and step down the adaptive ladder (never frozen at 5 in grouped mode).
    var pg = Policy.init(.{}, 15);
    try testing.expectEqual(@as(?u32, 5), pg.draftLimit());
    pg.observeGroupedRound(&conf, 6, 5);
    try testing.expectEqual(@as(?u32, 8), pg.draftLimit());
    pg.observeGroupedRound(&conf, 9, 7);
    try testing.expectEqual(@as(?u32, 12), pg.draftLimit());
    pg.observeGroupedRound(&conf, 13, 10);
    try testing.expectEqual(@as(?u32, null), pg.draftLimit());
    pg.observeGroupedRound(&conf, 16, 8);
    pg.observeGroupedRound(&conf, 16, 8);
    try testing.expectEqual(@as(?u32, 12), pg.draftLimit());

    // Intermediate block (B=8): starts at 5, climbs to null (full 8) on accepted >= 5.
    var p8 = Policy.init(.{}, 8);
    try testing.expectEqual(@as(?u32, 5), p8.draftLimit());
    p8.observeRound(&conf, 6, 5, 2.2, 22);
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

test "drafter rows: split calib (k=0) and calib_tail (k>=1) learn tail under-confidence without corrupting k=0 and widen rows" {
    var p = Policy.initWithPriors(.{}, 5, .{ .plain_ms = 24.0, .step_ms = 2.5, .draft_ms = 3.0 });
    // Start neutral on both to isolate pure online split learning from the initial tail prior.
    p.calib = planner.identityCalibration();
    p.calib_tail = .{ .identity_prior = true, .seen = @splat(6) };
    const c_mid = logit(0.55);
    const block = [_]f32{ c_mid, c_mid, c_mid, c_mid, c_mid };
    const before_rows = p.rows(&block);

    // 16 rounds where k=0 accepts 50% (matching raw ~0.55) while reached tail drafts (k>=1) accept 100%.
    for (0..16) |i| {
        if (i % 2 == 0) {
            p.observeRound(&block, 6, 5, 3.0, 24.0 + 5 * 2.5);
        } else {
            p.observeRound(&block, 6, 0, 3.0, 24.0 + 5 * 2.5);
        }
    }
    const p55 = UnitProb.clamp(0.55);
    try testing.expectApproxEqAbs(@as(f32, 0.55), p.calib.probability(p55).raw, 0.06);
    try testing.expect(p.calib_tail.probability(p55).raw > 0.80);
    try testing.expect(p.rows(&block) > before_rows);

    // Stopping-time isolation on resident priors: accepted == 0 updates only k=0 (calib); accepted == 1 updates k=0 and k=1 only.
    var iso = Policy.initWithPriors(.{}, 5, .{ .plain_ms = 24.0, .step_ms = 2.5, .draft_ms = 3.0 });
    const c0 = logit(0.95);
    const c1 = logit(0.55);
    const c2 = logit(0.20);
    const tail_seen_before = iso.calib_tail.seen;
    iso.observeRound(&.{ c0, c1, c2 }, 4, 0, 3.0, 31.5);
    try testing.expectEqual(tail_seen_before, iso.calib_tail.seen);
    const tail_bin0_before = iso.calib_tail.seen[0];
    iso.observeRound(&.{ c0, c1, c2 }, 4, 1, 3.0, 31.5);
    try testing.expectEqual(tail_bin0_before, iso.calib_tail.seen[0]);
    try testing.expect(iso.calib_tail.seen[1] > tail_seen_before[1]);

    // Unbiased tail prior on a fresh resident Policy starts at raw confidence and adapts downward when tail drafts miss.
    var over = Policy.initWithPriors(.{}, 5, .{ .plain_ms = 24.0, .step_ms = 2.5, .draft_ms = 3.0 });
    try testing.expectApproxEqAbs(@as(f32, 0.55), over.calib_tail.probability(p55).raw, 1e-4);
    for (0..20) |_| over.observeRound(&.{ c0, c1, c1 }, 4, 1, 3.0, 31.5);
    try testing.expect(over.calib_tail.probability(p55).raw < 0.40);

    // Streamed priors (default prior_step = 9 ms) keep unified calibration so low k=0 acceptance cools tail widths.
    var streamed = Policy{};
    const s_tail_before = streamed.calib_tail.seen;
    for (0..20) |_| streamed.observeRound(&.{ c1, c1, c1 }, 4, 0, 3.2, 35.0);
    try testing.expectEqual(s_tail_before, streamed.calib_tail.seen);
    try testing.expect(streamed.calib.probability(p55).raw < 0.40);
}

test "drafter rows: draftLimit skips short_drafts clamping on fast resident drafters and clamps streamed loads" {
    const conf = [_]f32{ 0.5, 0.5, 0.5, 0.5, 0.5 };
    // Fast TP4 resident drafter (prior = 0.65, draft_ms / plain_ms < 0.20): only counts accepted == 0 and never clamps.
    var tp4 = Policy.initWithPriors(.{}, 5, .{ .plain_ms = 11.5, .step_ms = 0.65, .draft_ms = 1.4 });
    for (0..6) |_| tp4.observeRound(&conf, 4, 1, 1.2, 13.5);
    try testing.expectEqual(@as(u2, 0), tp4.low_stages);
    for (0..5) |_| tp4.observeRound(&conf, 4, 0, 1.2, 13.5);
    try testing.expectEqual(@as(u2, 3), tp4.low_stages);
    try testing.expectEqual(@as(?u32, null), tp4.draftLimit());

    // Streamed drafter (default prior_step = 9 ms): healthy accepted == 1 rounds do NOT advance low_stages
    // (avoiding trapping ~1.0-1.5 tok/round prompts at short_drafts = 2), while 3 consecutive accepted == 0
    // rounds still clamp even when draft_ms is ~3.2 ms (< 0.20 * plain_ms) and a single accepted == 1 clears it.
    var slow = Policy.init(.{}, 5);
    for (0..4) |_| slow.observeRound(&conf, 4, 1, 3.2, 35.0);
    try testing.expectEqual(@as(u2, 0), slow.low_stages);
    try testing.expectEqual(@as(?u32, null), slow.draftLimit());
    for (0..3) |_| slow.observeRound(&conf, 4, 0, 3.2, 35.0);
    try testing.expectEqual(@as(u2, 3), slow.low_stages);
    try testing.expectEqual(@as(?u32, Policy.short_drafts), slow.draftLimit());
    slow.observeRound(&conf, 3, 1, 3.2, 32.0);
    try testing.expectEqual(@as(u2, 0), slow.low_stages);
    try testing.expectEqual(@as(?u32, null), slow.draftLimit());
}

test "drafter rows: long-context serial probe syncs plain_ms upward and clears pre-probe step_ms inflation" {
    // Request starts at 32k context with 4k TP4 priors (plain=11.5, step=0.65, draft=1.4),
    // while actual 32k timings are plain=16.0, step=0.65, draft=1.2.
    var p = Policy.initWithPriors(.{}, 5, .{ .plain_ms = 11.5, .step_ms = 0.65, .draft_ms = 1.4 });
    const conf = [_]f32{ logit(0.75), logit(0.55), logit(0.55), logit(0.55), logit(0.55) };
    for (0..25) |_| {
        switch (p.next()) {
            .plain => p.observePipelinedPlain(16.0),
            .round => {
                const r = p.rows(&conf);
                const verify_ms = 16.0 + 0.65 * @as(f32, @floatFromInt(r - 1));
                p.observeRound(&conf, r, @min(r - 1, 3), 1.2, verify_ms);
            },
        }
    }
    try testing.expectApproxEqAbs(@as(f32, 16.0), p.cost.plain_ms, 0.2);
    try testing.expect(p.cost.step_ms < 0.85);
    try testing.expect(p.rows(&conf) >= 5);
}

test "drafter rows: observeRound tolerates verified == 0 without underflow and non-finite conf logits" {
    var p = Policy{};
    p.observeRound(&.{ std.math.nan(f32), 2.0 }, 0, 0, 5.0, 20.0);
    p.observeRound(&.{ std.math.nan(f32), 2.0 }, 3, 0, 5.0, 25.0);
    for (p.calib.hit) |h| try testing.expect(std.math.isFinite(h));
    for (p.calib_tail.hit) |h| try testing.expect(std.math.isFinite(h));
}

test "drafter planner: warm probes preserve streamed fast backoff across plain and dismissed rounds" {
    inline for (.{ false, true }) |pipeline| {
        var p = Policy{};
        var reference = Cost{};
        p.gate.mode = .probe;
        for (0..p.gate.cfg.probe_ticks) |_| {
            if (pipeline) {
                p.observePipelinedPlain(14);
                reference.observePipelinedPlain(14);
            } else {
                p.observePlain(14);
                reference.observePlain(14);
            }
        }
        try testing.expectEqual(@as(f32, 14), p.cost.plain_ms);
        p.gate.edge = 0;
        p.observeRound(&.{0}, 2, 1, 4, 36);
        try testing.expectEqual(@as(u32, 0), p.gate.owed);
        reference.observeRound(1, 36, 4);
        p.observeRound(&.{0}, 1, 0, 4, 36);
        try testing.expectEqual(reference.plain_ms, p.cost.streamed_backoff_ms.?);
    }
}

test "drafter planner: serial probes correct stale plain and marginal costs in both directions" {
    inline for (.{ 14.0, 36.0 }) |ms| {
        var p = Policy.initWithPriors(.{}, 5, .{ .plain_ms = 24, .step_ms = 2.5, .draft_ms = 3 });
        p.cost.step_ms = if (ms < 24) 1.1 else 4;
        p.gate.mode = .probe;
        for (0..p.gate.cfg.probe_ticks) |_| p.observePipelinedPlain(ms);
        try testing.expectEqual(@as(f32, ms), p.cost.plain_ms);
        try testing.expectEqual(p.cost.prior, p.cost.step_ms);
    }
}

test "drafter planner: probe clamp is relative to the smoothed baseline" {
    inline for (.{ 0.01, 1000.0 }, .{ 0.125, 8.0 }) |ms, factor| {
        var p = Policy.initWithPriors(.{}, 3, .{ .plain_ms = 14, .step_ms = 2.8, .draft_ms = 4.5 });
        var baseline = p.cost;
        p.gate.mode = .probe;
        for (0..p.gate.cfg.probe_ticks) |_| {
            baseline.observePlain(ms);
            p.observePlain(ms);
        }
        try testing.expectEqual(baseline.plain_ms * factor, p.cost.plain_ms);
        try testing.expectEqual(null, p.cost.streamed_backoff_ms);
    }
}

test "drafter planner: streamed cold start defers fast-backoff and step fit until probe and avoids winning-round backoff" {
    var p = Policy.init(.{}, 5);
    const conf = [_]f32{ logit(0.65), logit(0.55), logit(0.45), logit(0.35), logit(0.30) };

    // 1. Before the first serial probe on a high-latency streamed load (plain ~70 ms, 3-row round ~97 ms),
    //    neither a clamped 1-row dismissed round nor 3-row rounds may mark plain_measured, trigger backoff,
    //    or inflate step_ms.
    try testing.expectEqual(spec_cost_gate.Action.round, p.next());
    p.observeRound(&conf, 1, 0, 5.0, 70.0);
    try testing.expect(!p.cost.plain_measured);
    try testing.expectEqual(@as(u32, 0), p.gate.owed);
    try testing.expect(p.cost.step_ms <= p.cost.prior);
    for (1..8) |i| {
        try testing.expectEqual(spec_cost_gate.Action.round, p.next());
        const acc: u32 = if (i % 2 == 1) 1 else 0;
        p.observeRound(&conf, 3, acc, 5.0, 92.0);
        try testing.expect(!p.cost.plain_measured);
        try testing.expectEqual(@as(u32, 0), p.gate.owed);
        try testing.expect(p.cost.step_ms <= p.cost.prior);
    }

    // 2. The serial probe measures 70 ms, syncing plain_ms + streamed_backoff_ms and scaling edge to plain_ms.
    for (0..p.gate.cfg.probe_ticks) |_| {
        try testing.expectEqual(spec_cost_gate.Action.plain, p.next());
        p.observePlain(70.0);
    }
    try testing.expectEqual(@TypeOf(p.gate.mode).rounds, p.gate.mode);
    try testing.expect(p.cost.plain_measured);
    try testing.expectApproxEqAbs(@as(f32, 70.0), p.cost.plain_ms, 0.01);
    try testing.expectApproxEqAbs(@as(f32, 70.0), p.cost.streamed_backoff_ms.?, 0.01);
    try testing.expect(p.cost.step_ms <= p.cost.prior);
    try testing.expect(p.gate.edge >= 35.0);
    try testing.expectEqual(@as(u32, 0), p.gate.owed);

    // 3. While edge is recovering from negative, a winning round (2 * 70 - 97 = +43 ms) does not schedule new backoff.
    p.gate.edge = -20.0;
    p.gate.period = 4;
    p.gate.owed = 0;
    p.observeRound(&conf, 3, 1, 5.0, 92.0);
    try testing.expect(p.gate.edge < 0);
    try testing.expectEqual(@as(u32, 0), p.gate.owed);

    // 4. An upward re-probe clears stale negative edge and backoff period.
    p.gate.mode = .probe;
    p.gate.probe_seen = 0;
    p.gate.probe_sum = 0;
    p.gate.owed = 8;
    for (0..p.gate.cfg.probe_ticks) |_| p.observePlain(95.0);
    try testing.expect(p.gate.edge >= 47.5);
    try testing.expectEqual(@as(u32, 0), p.gate.owed);
    try testing.expectEqual(@as(u32, 1), p.gate.period);

    // 5. Genuinely losing streamed rounds after the probe (0 accepted) still trigger fast-backoff promptly.
    for (0..5) |_| p.observeRound(&conf, 3, 0, 5.0, 120.0);
    try testing.expect(p.gate.edge < 0);
    try testing.expect(p.gate.owed > 0);
}

test "drafter planner: resident priors disable fast_backoff on bimodal prose while EpisodeGate still gates 0%-accept runs" {
    const res_priors = CostPriors{ .plain_ms = 14.5, .step_ms = 2.5, .draft_ms = 2.1 };
    const conf = [_]f32{ logit(0.45), logit(0.30), logit(0.20), logit(0.15), logit(0.10) };

    var p = Policy.initWithPriors(.{}, 5, res_priors);
    try testing.expect(p.gate.cfg.fast_backoff == null);
    p.resetGate();
    try testing.expect(p.gate.cfg.fast_backoff == null);

    // Streamed policy keeps fast_backoff across init and resetGate.
    var streamed = Policy.init(.{}, 5);
    try testing.expect(streamed.gate.cfg.fast_backoff != null);
    streamed.resetGate();
    try testing.expect(streamed.gate.cfg.fast_backoff != null);

    // Profitable bimodal prose (~40% accept, 3-miss streaks interleaved with 1..2-accept hits):
    // never accumulates fast_backoff debt and spends only probe ticks on plain.
    var plain_ticks: usize = 0;
    const pattern = [_]u32{ 0, 0, 0, 1, 2, 0, 0, 0, 1, 1 };
    for (0..80) |i| {
        switch (p.next()) {
            .plain => {
                p.observePlain(14.5);
                plain_ticks += 1;
            },
            .round => {
                const acc = pattern[i % pattern.len];
                const rows: u32 = if (acc >= 2) 3 else 2;
                p.observeRound(&conf, rows, acc, 2.1, 14.5 + 2.5 * @as(f32, @floatFromInt(rows - 1)));
                try testing.expectEqual(@as(u32, 0), p.gate.owed);
            },
        }
    }
    try testing.expect(plain_ticks <= 6);
    try testing.expectEqual(@TypeOf(p.gate.mode).rounds, p.gate.mode);

    // Genuinely unprofitable 0%-accept resident workload still transitions to .plain via EpisodeGate.verdict().
    var dry = Policy.initWithPriors(.{}, 5, res_priors);
    var dry_plain: usize = 0;
    for (0..120) |_| {
        switch (dry.next()) {
            .plain => {
                dry.observePlain(14.5);
                dry_plain += 1;
            },
            .round => dry.observeRound(&conf, 2, 0, 2.1, 17.0),
        }
    }
    try testing.expectEqual(@TypeOf(dry.gate.mode).plain, dry.gate.mode);
    try testing.expect(dry_plain >= 60);
}

test "drafter rows: PLD-extended rounds preserve draft_ladder promotions without falsely demoting on short agreed prefixes" {
    const conf = [_]f32{ 2.0, 2.0, 2.0, 2.0, 2.0 };
    var p = Policy.initWithPriors(.{}, 15, .{ .plain_ms = 14.5, .step_ms = 2.5, .draft_ms = 2.1 });
    try testing.expectEqual(@as(?u32, 5), p.draftLimit());

    // 1. Full 5/5 neural block extended by PLD to 11 rows (10/10 accepted) STILL promotes B=5 -> B=8.
    p.observeRound(&conf, 11, 10, 2.1, 39.0);
    try testing.expectEqual(@as(?u32, 8), p.draftLimit());

    // 2. BlindZoneAssist rounds where neural agreed on 2 drafts and every neural draft accepted
    //    (both accepted > n and exact boundary accepted == n) do NOT demote B=8 -> B=5.
    p.observeRound(conf[0..2], 10, 9, 2.5, 36.0);
    p.observeRound(conf[0..2], 10, 2, 2.5, 36.0);
    try testing.expectEqual(@as(?u32, 8), p.draftLimit());

    // 3. A PLD-extended round does not erase an existing low streak: 1 real miss + 1 PLD-extended round + 1 real miss demotes 8 -> 5.
    p.observeRound(conf[0..2], 10, 1, 2.5, 36.0);
    try testing.expectEqual(@as(?u32, 8), p.draftLimit());
    p.observeRound(conf[0..2], 10, 9, 2.5, 36.0);
    try testing.expectEqual(@as(?u32, 8), p.draftLimit());
    p.observeRound(conf[0..2], 10, 1, 2.5, 36.0);
    try testing.expectEqual(@as(?u32, 5), p.draftLimit());

    // 4. Grouped path preserves the same promotion, exact accepted == n boundary, and streak semantics.
    var pg = Policy.initWithPriors(.{}, 15, .{ .plain_ms = 14.5, .step_ms = 2.5, .draft_ms = 2.1 });
    pg.observeGroupedRound(&conf, 11, 10);
    try testing.expectEqual(@as(?u32, 8), pg.draftLimit());
    pg.observeGroupedRound(conf[0..2], 10, 9);
    pg.observeGroupedRound(conf[0..2], 10, 2);
    try testing.expectEqual(@as(?u32, 8), pg.draftLimit());
    pg.observeGroupedRound(conf[0..2], 10, 1);
    pg.observeGroupedRound(conf[0..2], 10, 9);
    pg.observeGroupedRound(conf[0..2], 10, 1);
    try testing.expectEqual(@as(?u32, 5), pg.draftLimit());
}

test "issue #1147: streamed fast_backoff resets period on winning rounds under only_on_loss and ignores isolated SSD-miss spikes" {
    const conf = [_]f32{ logit(0.65), logit(0.55), logit(0.45), logit(0.35), logit(0.30) };

    // 1. Under only_on_loss, a winning round while edge < 0 MUST reset period to 1 so the next loss cannot jump to 8/16.
    var p = Policy.init(.{}, 5);
    p.cost.plain_ms = 70.0;
    p.cost.plain_measured = true;
    p.cost.streamed_backoff_ms = 70.0;
    p.gate.serial_ms = 70.0;
    p.gate.edge = -30.0;
    p.gate.period = 8;
    p.gate.owed = 0;
    p.gate.loss_streak = 4;
    // Winning 1-accept round (2 * 70 - 95 = +45 ms): edge remains negative (-30*0.8 + 45*0.2 = -15), but period & loss_streak reset!
    p.observeRound(&conf, 3, 1, 5.0, 90.0);
    try testing.expect(p.gate.edge < 0);
    try testing.expectEqual(@as(u32, 0), p.gate.owed);
    try testing.expectEqual(@as(u32, 1), p.gate.period);
    try testing.expectEqual(@as(u32, 0), p.gate.loss_streak);
    // Subsequent single SSD-miss losing round does not fire owed because min_loss_streak == 3.
    p.observeRound(&conf, 3, 0, 5.0, 150.0);
    try testing.expectEqual(@as(u32, 0), p.gate.owed);
    try testing.expectEqual(@as(u32, 1), p.gate.period);

    // 2. Interleaved 1-2 round SSD-miss spikes on healthy streamed prose never trigger fast_backoff debt.
    var q = Policy.init(.{}, 5);
    q.cost.plain_ms = 70.0;
    q.cost.plain_measured = true;
    q.cost.streamed_backoff_ms = 70.0;
    q.gate.serial_ms = 70.0;
    q.gate.edge = 35.0;
    const misses = [_]struct { acc: u32, vms: f32 }{
        .{ .acc = 0, .vms = 160.0 },
        .{ .acc = 0, .vms = 155.0 },
        .{ .acc = 1, .vms = 90.0 },
        .{ .acc = 2, .vms = 92.0 },
        .{ .acc = 0, .vms = 165.0 },
        .{ .acc = 1, .vms = 88.0 },
    };
    for (0..30) |i| {
        const s = misses[i % misses.len];
        q.observeRound(&conf, 3, s.acc, 5.0, s.vms);
        try testing.expectEqual(@as(u32, 0), q.gate.owed);
    }
}

test "issue #1147: dismissed 1-row drafted blocks never leak plain_measured pre-probe and avoid dismissing profitable d1" {
    // 1. Pre-probe dismissed round with verify_ms = 38 ms (inside [0.7*28, 1.5*28]) must NOT set plain_measured,
    //    must NOT enable pre-probe fast_backoff, and must NOT fit step_ms on the next multi-row round.
    var p = Policy.init(.{}, 5);
    const conf = [_]f32{ logit(0.55), logit(0.45), logit(0.35), logit(0.25), logit(0.20) };
    p.observeRound(&conf, 1, 0, 5.0, 38.0);
    try testing.expect(!p.cost.plain_measured);
    try testing.expectEqual(@as(u32, 0), p.gate.owed);
    p.observeRound(&conf, 3, 1, 5.0, 100.0);
    try testing.expect(!p.cost.plain_measured);
    try testing.expectApproxEqAbs(p.cost.prior, p.cost.step_ms, 1e-4);

    // Direct observeVerifyBase (dismissed drafted block) also must not flip plain_measured on unpipelined SoloCost.
    var c = Cost{};
    c.observeVerifyBase(35.0);
    try testing.expect(!c.plain_measured);
    c.observePlain(35.0);
    try testing.expect(c.plain_measured);

    // 2. Pre-probe streamed Policy avoids dismissing moderate-confidence blocks (p0 = 0.30) to 1 row,
    //    while still dismissing genuinely hopeless blocks (logit(-2) ~ 0.12).
    const fresh = Policy.init(.{}, 5);
    try testing.expectEqual(@as(u32, 2), fresh.rows(&.{ logit(0.30), -3, -3, -3, -3 }));
    try testing.expectEqual(@as(u32, 1), fresh.rows(&.{ -2, -2, -2, -2, -2 }));

    // 3. Post-probe: when d1 strictly beats 1-row throughput (even within ROW_TIE = 2%), verify 2 rows instead of dismissing.
    var probed = Policy.init(.{}, 5);
    probed.cost.plain_ms = 65.0;
    probed.cost.draft_ms = 5.0;
    probed.cost.step_ms = 10.0;
    probed.cost.plain_measured = true;
    probed.gate.serial_ms = 65.0;
    // costs[1] = 70, costs[2] = 80 -> break-even p0 = 10/70 = 0.1429; at p0 = 0.155, r2 beats r1 by ~1% (inside ROW_TIE).
    try testing.expectEqual(@as(u32, 2), probed.rows(&.{ logit(0.155), -4, -4, -4, -4 }));
    try testing.expectEqual(@as(u32, 1), probed.rows(&.{ logit(0.10), -4, -4, -4, -4 }));
}

test "issue #1147: streamed SoloCost 5-sample median rejects SSD-miss spikes and healthy bimodal prose stays in rounds" {
    var p = Policy.init(.{}, 5);
    const conf = [_]f32{ logit(0.60), logit(0.50), logit(0.40), logit(0.30), logit(0.25) };

    // Simulate 160 rounds of healthy streamed DSv4.1 bimodal prose (~1.15 avg accepted/round) with:
    // - warm-biased 1-row prefetched serial probe (58 ms vs true ~65 ms steady plain),
    // - normal 3-row verify = 85 ms (step ~10 ms),
    // - 20% cold SSD-miss verify spikes (+55 ms -> 140 ms).
    const pattern = [_]struct { acc: u32, spike: bool }{
        .{ .acc = 0, .spike = false },
        .{ .acc = 1, .spike = false },
        .{ .acc = 2, .spike = false },
        .{ .acc = 0, .spike = true },
        .{ .acc = 2, .spike = false },
        .{ .acc = 1, .spike = false },
        .{ .acc = 0, .spike = false },
        .{ .acc = 3, .spike = false },
        .{ .acc = 1, .spike = true },
        .{ .acc = 2, .spike = false },
    };
    var plain_ticks: usize = 0;
    var clamped_rounds: usize = 0;
    for (0..160) |i| {
        switch (p.next()) {
            .plain => {
                p.observePlain(58.0);
                plain_ticks += 1;
            },
            .round => {
                const pat = pattern[i % pattern.len];
                const r = p.rows(&conf);
                try testing.expect(r >= 2);
                const acc = @min(pat.acc, r - 1);
                const verify_ms = 65.0 + 10.0 * @as(f32, @floatFromInt(r - 1)) + (if (pat.spike) @as(f32, 55.0) else 0.0);
                p.observeRound(&conf, r, acc, 5.0, verify_ms);
                if (p.draftLimit() != null) clamped_rounds += 1;
            },
        }
    }
    try testing.expectEqual(@TypeOf(p.gate.mode).rounds, p.gate.mode);
    try testing.expect(p.cost.step_ms < 16.0);
    try testing.expect(plain_ticks <= 9); // initial probe + periodic reprobes only; zero .plain collapses
    try testing.expectEqual(@as(usize, 0), clamped_rounds);
}
