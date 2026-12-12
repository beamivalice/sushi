const std = @import("std");
const spec_cost_gate = @import("spec_cost_gate.zig");
const testing = std.testing;

pub const MAX_ROWS = 16;
pub const MAX_DEPTH = 16;
pub const MIN_SAMPLES = 3;

pub const History = struct {
    trials: [MAX_DEPTH]u16 = @splat(0),
    accepted: [MAX_DEPTH]u16 = @splat(0),
    rounds: u32 = 0,

    pub fn observe(self: *History, drafted: u32, retained_drafts: u32) void {
        const count = @min(drafted, MAX_DEPTH);
        if (count == 0) return;
        const retained = @min(retained_drafts, count);
        for (0..count) |j| {
            if (self.trials[j] >= 64) {
                self.trials[j] /= 2;
                self.accepted[j] /= 2;
            }
            self.trials[j] += 1;
            if (j < retained) self.accepted[j] += 1;
        }
        self.rounds +|= 1;
    }

    pub fn expected(self: *const History, depth: u8) f32 {
        var result: f32 = 1;
        var survival: f32 = 1;
        for (0..@min(depth, MAX_DEPTH)) |j| {
            const probability = (@as(f32, @floatFromInt(self.accepted[j])) + 0.5) / (@as(f32, @floatFromInt(self.trials[j])) + 1);
            survival = @min(survival, probability);
            result += survival;
        }
        return result;
    }
};

/// A probe round needs this many tokens left, not the 96 the per-request planner first asked for: a short stream
/// could never calibrate, so every two-stream tick ran plain batched decode (2 users 201 -> 242-249 tok/s).
pub const PROBE_MIN_ROOM: u32 = 32;

/// `probeWidth` with the 32-token room floor: stage 1 anchors depth 1/2, stage 2 explores depth 3/4.
pub fn probeWidthAtRoom(rounds: u8, remaining: u32, cap: u8) ?u8 {
    if (remaining < PROBE_MIN_ROOM or rounds >= CALIBRATION_DONE or cap == 0) return null;
    if (rounds < CALIBRATION_WIDE_START) return @min(@as(u8, 2), cap);
    if (cap <= 2) return null;
    return @min(@as(u8, 4), cap);
}

/// The model's pooled acceptance across every grouped round (warm-up requests excluded), owned by `Trunk.SpecState`
/// so its lifetime matches the loaded model and a request the planner takes over starts from what the model measured
/// instead of spending three trials per depth on its own.
pub const PooledAcceptance = struct {
    /// A prior is trusted up to this many trials per depth; past it a request's own rounds take over.
    pub const PRIOR_CAP: u16 = 8;

    trials: [MAX_DEPTH]u16 = @splat(0),
    accepted: [MAX_DEPTH]u16 = @splat(0),

    pub fn observe(self: *PooledAcceptance, drafted: u32, retained: u32) void {
        const count: usize = @min(drafted, MAX_DEPTH);
        if (count == 0) return;
        const kept: usize = @min(retained, count);
        for (0..count) |j| {
            if (self.trials[j] >= 64) {
                self.trials[j] /= 2;
                self.accepted[j] /= 2;
            }
            self.trials[j] += 1;
            if (j < kept) self.accepted[j] += 1;
        }
    }

    /// The pooled trials and acceptances a fresh request starts from: scaled proportionally to `PRIOR_CAP` trials
    /// per depth so the measured acceptance rate is preserved while the request's own rounds take over within ticks.
    pub fn prior(self: PooledAcceptance, trials: *[MAX_DEPTH]u16, accepted: *[MAX_DEPTH]u16) void {
        for (0..MAX_DEPTH) |j| {
            const raw_t = self.trials[j];
            const raw_a = @min(self.accepted[j], raw_t);
            if (raw_t <= PRIOR_CAP) {
                trials[j] = raw_t;
                accepted[j] = raw_a;
            } else {
                trials[j] = PRIOR_CAP;
                const scaled: u32 = (@as(u32, raw_a) * PRIOR_CAP + raw_t / 2) / raw_t;
                accepted[j] = @intCast(@min(PRIOR_CAP, scaled));
            }
        }
    }

    /// Whether the pool measured the narrow widths a probe would price (depth 1 and 2).
    pub fn calibratedNarrow(self: PooledAcceptance) bool {
        return self.trials[0] >= PRIOR_CAP and self.trials[1] >= PRIOR_CAP;
    }
};

pub const Row = struct {
    history: *const History,
    cap: u8 = 4,
    /// The longest a round may hold this row's next token back (`sched_policy.STALL_CEILING_MS` on a served row).
    latency_ms: f32,
};

/// A round's measured cost: its own work, never the time the scheduler spent between two rounds.
pub const Price = struct {
    ms: f32,
    variance: f32 = 0,
    samples: u32 = MIN_SAMPLES,
    /// Throughput estimates the mean; variance still bounds an individual round.
    mean_upper_ms: ?f32 = null,
    mean_lower_ms: ?f32 = null,
};

pub const Decision = struct {
    widths: [MAX_ROWS]u8 = @splat(0),
    n: usize = 0,
    rate: f32 = 0,
    plain_rate: f32 = 0,
    upper_ms: f32 = 0,
};

/// Sigma multiplier for the *combined* mean uncertainty in the plain-vs-spec
/// comparison: `combined = sqrt(plain_sem^2 + spec_sem^2)` of the two means,
/// applied once (quadrature), never as plain `-2σ` plus spec `+2σ` (4σ).
/// At `n≈19` EMA samples a ±6 ms verify jitter gives SEM≈±1.4 ms, a ~2% band.
pub const MEAN_COMPARE_SIGMA: f32 = 2;

/// Combined uncertainty on the *difference* of two price means, in ms:
/// root-sum-square of each mean's standard error (`2σ` at `MEAN_COMPARE_SIGMA`).
/// `plain` contributes its `mean_lower_ms` SEM (or `variance` fallback),
/// `spec` contributes its `mean_upper_ms` SEM (or `variance` fallback).
pub fn combinedMeanSigma(plain: Price, spec: Price) f32 {
    const p_sem: f32 = if (plain.mean_lower_ms) |lo| @max(@as(f32, 0), plain.ms - lo) * 0.5 else @sqrt(@max(@as(f32, 0), plain.variance));
    const s_sem: f32 = if (spec.mean_upper_ms) |up| @max(@as(f32, 0), up - spec.ms) * 0.5 else @sqrt(@max(@as(f32, 0), spec.variance));
    return @sqrt(p_sem * p_sem + s_sem * s_sem);
}

fn validPrice(price: Price) bool {
    if (price.mean_upper_ms) |bound| if (!std.math.isFinite(bound) or bound < price.ms) return false;
    if (price.mean_lower_ms) |bound| if (!std.math.isFinite(bound) or bound > price.ms) return false;
    return price.samples >= MIN_SAMPLES and std.math.isFinite(price.ms) and price.ms > 0 and
        std.math.isFinite(price.variance) and price.variance >= 0;
}

/// Relative rate improvement required to switch away from a valid, profitable incumbent speculative
/// width vector to a different speculative vector (prevents tick-by-tick chatter on 0.1 tok/s noise).
pub const SWITCH_HYSTERESIS: f32 = 0.04;

fn considerWith(
    rows: []const Row,
    provider: anytype,
    widths: []const u8,
    plain: Price,
    margin: f32,
    min_rate: f32,
    decision: *Decision,
) bool {
    var tokens: f32 = 0;
    var speculative = false;
    for (rows, widths) |row, width| {
        if (width > row.cap or width > MAX_DEPTH) return false;
        if (width > 0) {
            speculative = true;
            if (row.history.trials[width - 1] < MIN_SAMPLES) return false;
        }
        tokens += row.history.expected(width);
    }
    if (!speculative) return false;
    const price = provider.price(widths) orelse return false;
    if (!validPrice(price)) return false;
    const upper = price.ms + 2 * @sqrt(price.variance);
    var stall_ceiling: f32 = std.math.inf(f32);
    for (rows) |row| stall_ceiling = @min(stall_ceiling, row.latency_ms);
    // Profits are judged on means with ONE combined (quadrature) SEM of the
    // plain/spec difference — never plain's -2σ against spec's +2σ (4σ).
    // Comparison: spec_mean + 2*SEM_diff vs plain_mean*(1+margin). Tick prices
    // carry `mean_*_ms` SEMs (~1.5-2ms at n=19), so a ±6ms jittered-but-profitable
    // c=4 MoE stream stays speculative; providers without mean bounds fall back
    // to raw single-round σ (conservative, as before). The stall ceiling still
    // uses the raw single-round `ms + 2σ` envelope.
    const penalized_ms = price.ms + MEAN_COMPARE_SIGMA * combinedMeanSigma(plain, price);
    const plain_mean_ms_per_tok = plain.ms / @as(f32, @floatFromInt(rows.len));
    if (!spec_cost_gate.Profitability.boundedRateBeats(
        penalized_ms / tokens,
        plain_mean_ms_per_tok,
        upper,
        stall_ceiling,
        margin,
    )) return false;
    const rate = 1000 * tokens / penalized_ms;
    if (rate <= decision.rate or rate <= min_rate) return false;
    @memcpy(decision.widths[0..rows.len], widths);
    decision.rate = rate;
    decision.upper_ms = upper;
    return true;
}

pub fn choose(rows: []const Row, provider: anytype) Decision {
    return chooseWithIncumbent(rows, provider, null);
}

/// Like `choose`, with switching hysteresis around an incumbent non-plain width vector:
/// - Staying on a valid, latency-safe `incumbent` requires only beating plain (`margin = 0`),
///   preventing boundary thrash right around the 5% entry threshold while still bailing to plain
///   immediately whenever the incumbent truly loses to plain.
/// - Switching from a retained `incumbent` to a different speculative vector requires beating the
///   incumbent's current rate by strictly more than `SWITCH_HYSTERESIS` (in addition to clearing
///   the 5% plain entry margin).
pub fn chooseWithIncumbent(rows: []const Row, provider: anytype, incumbent: ?[]const u8) Decision {
    if (rows.len == 0 or rows.len > MAX_ROWS) return .{};
    var decision = Decision{ .n = rows.len };
    for (rows) |row| if (!std.math.isFinite(row.latency_ms) or row.latency_ms <= 0) return decision;
    const plain = provider.price(decision.widths[0..rows.len]) orelse return decision;
    if (!validPrice(plain)) return decision;
    if (plain.ms <= 0) return decision;
    decision.plain_rate = 1000 * @as(f32, @floatFromInt(rows.len)) / plain.ms;
    decision.rate = decision.plain_rate;
    decision.upper_ms = plain.ms + 2 * @sqrt(plain.variance);
    var retained_incumbent: ?[]const u8 = null;
    var challenger_min_rate: f32 = 0;
    if (incumbent) |inc| if (inc.len == rows.len) {
        if (considerWith(rows, provider, inc, plain, 0, 0, &decision)) {
            retained_incumbent = inc;
            challenger_min_rate = decision.rate * (1.0 + SWITCH_HYSTERESIS);
        }
    };
    const entry_margin: f32 = @floatCast(spec_cost_gate.DEFAULT_MARGIN);
    var max_cap: u8 = 0;
    for (rows) |row| max_cap = @max(max_cap, row.cap);
    for ([_]u8{ 1, 2, 3, 4, 6, 8, 16 }) |width| {
        var base: [MAX_ROWS]u8 = @splat(0);
        for (rows, 0..) |row, i| base[i] = @min(width, row.cap);
        if (retained_incumbent == null or !std.mem.eql(u8, base[0..rows.len], retained_incumbent.?)) {
            _ = considerWith(rows, provider, base[0..rows.len], plain, entry_margin, challenger_min_rate, &decision);
        }
        for (rows, 0..) |row, i| {
            for ([_]u8{ base[i] -| 1, @min(base[i] + 1, row.cap), 0 }) |near| {
                var candidate = base;
                candidate[i] = near;
                if (retained_incumbent == null or !std.mem.eql(u8, candidate[0..rows.len], retained_incumbent.?)) {
                    _ = considerWith(rows, provider, candidate[0..rows.len], plain, entry_margin, challenger_min_rate, &decision);
                }
            }
        }
        for ([_]bool{ false, true }) |drop| {
            var scores: [MAX_ROWS]f32 = @splat(0);
            var order: [MAX_ROWS]usize = undefined;
            for (rows, 0..) |row, i| {
                order[i] = i;
                scores[i] = if (drop) 1 - row.history.expected(base[i]) else row.history.expected(@min(width * 2, @min(row.cap, MAX_DEPTH))) - row.history.expected(base[i]);
            }
            std.sort.insertion(usize, order[0..rows.len], scores, struct {
                fn before(values: [MAX_ROWS]f32, a: usize, b: usize) bool {
                    return values[a] > values[b];
                }
            }.before);
            var candidate = base;
            for (order[0 .. rows.len - 1]) |i| {
                candidate[i] = if (drop) 0 else @min(width * 2, @min(rows[i].cap, MAX_DEPTH));
                if (retained_incumbent == null or !std.mem.eql(u8, candidate[0..rows.len], retained_incumbent.?)) {
                    _ = considerWith(rows, provider, candidate[0..rows.len], plain, entry_margin, challenger_min_rate, &decision);
                }
            }
        }
        if (width >= max_cap) break;
    }
    return decision;
}

const Fixture = struct {
    mode: enum { ordinary, noisy, marginal, ragged, zero, unknown } = .ordinary,
    calls: usize = 0,

    fn price(self: *Fixture, widths: []const u8) ?Price {
        self.calls += 1;
        var plain = true;
        for (widths) |width| plain = plain and width == 0;
        if (plain) return .{ .ms = 20, .samples = 100 };
        if (self.mode == .unknown) return .{ .ms = 10, .samples = 2 };
        if (widths.len == 4) {
            if (std.mem.eql(u8, widths, &.{ 0, 0, 2, 2 }) and self.mode == .zero) return .{ .ms = 31 };
            if (std.mem.eql(u8, widths, &.{ 1, 1, 2, 2 })) return .{ .ms = 40 };
            if (std.mem.eql(u8, widths, &.{ 1, 1, 1, 1 })) return .{ .ms = 45 };
            if (std.mem.eql(u8, widths, &.{ 2, 2, 2, 2 })) return .{ .ms = 60 };
            return null;
        }
        if (std.mem.eql(u8, widths, &.{ 1, 1 })) return switch (self.mode) {
            .noisy => .{ .ms = 35, .variance = 25 },
            .marginal => .{ .ms = 38 },
            else => .{ .ms = 21 },
        };
        if (std.mem.eql(u8, widths, &.{ 2, 2 })) return .{ .ms = 70 };
        if (std.mem.eql(u8, widths, &.{ 4, 4 })) return .{ .ms = 100 };
        return null;
    }
};

/// The tests' own ceiling: the prices of `Fixture` are written against it.
const test_ceiling: f32 = 100;

fn healthy() History {
    var history: History = .{};
    for (0..100) |_| history.observe(4, 4);
    return history;
}

test "acceptance history is per request and width zero emits one token" {
    var a = healthy();
    const b: History = .{};
    try testing.expectEqual(@as(f32, 1), a.expected(0));
    try testing.expectEqual(@as(f32, 3), b.expected(4));
    try testing.expect(a.expected(4) > 4.9);
    for (0..100) |_| a.observe(4, 0);
    try testing.expect(a.expected(4) < 3.1);
    try testing.expectEqual(@as(f32, 3), b.expected(4));
}

test "prices a shared round once and selects a profitable narrower width" {
    const history = healthy();
    const rows = [_]Row{ .{ .history = &history, .latency_ms = test_ceiling }, .{ .history = &history, .latency_ms = test_ceiling } };
    var fixture: Fixture = .{};
    const decision = choose(&rows, &fixture);
    try testing.expectEqualSlices(u8, &.{ 1, 1 }, decision.widths[0..2]);
    try testing.expect(decision.rate > decision.plain_rate);
    try testing.expect(fixture.calls <= 256);
}

test "poor acceptance selects the real plain candidate" {
    var history: History = .{};
    for (0..100) |_| history.observe(4, 0);
    const rows = [_]Row{ .{ .history = &history, .latency_ms = test_ceiling }, .{ .history = &history, .latency_ms = test_ceiling } };
    var fixture: Fixture = .{};
    const decision = choose(&rows, &fixture);
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, decision.widths[0..2]);
    try testing.expectEqual(@as(f32, 100), decision.plain_rate);
}

test "rejects a mean win inside measured noise or the switching margin" {
    const history = healthy();
    const rows = [_]Row{ .{ .history = &history, .latency_ms = test_ceiling }, .{ .history = &history, .latency_ms = test_ceiling } };
    var fixture = Fixture{ .mode = .noisy };
    var decision = choose(&rows, &fixture);
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, decision.widths[0..2]);
    fixture.mode = .marginal;
    decision = choose(&rows, &fixture);
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, decision.widths[0..2]);
    fixture.mode = .ordinary;
    decision = choose(&rows, &fixture);
    try testing.expectEqualSlices(u8, &.{ 1, 1 }, decision.widths[0..2]);
}

test "applies each user's latency constraint to an aggregate winner" {
    const history = healthy();
    var rows = [_]Row{ .{ .history = &history, .latency_ms = 20 }, .{ .history = &history, .latency_ms = test_ceiling } };
    var fixture: Fixture = .{};
    var decision = choose(&rows, &fixture);
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, decision.widths[0..2]);
    rows[0].latency_ms = 22;
    decision = choose(&rows, &fixture);
    try testing.expectEqualSlices(u8, &.{ 1, 1 }, decision.widths[0..2]);
}

test "mean cost confidence can confirm a win without narrowing the latency envelope" {
    const Provider = struct {
        bound: f32 = 37,
        samples: u32 = 100,
        pub fn price(self: *@This(), widths: []const u8) ?Price {
            if (std.mem.allEqual(u8, widths, 0)) return .{ .ms = 20, .samples = 100 };
            if (std.mem.allEqual(u8, widths, 1)) return .{ .ms = 35, .variance = 25, .samples = self.samples, .mean_upper_ms = self.bound };
            return null;
        }
    };
    const history = healthy();
    var rows = [_]Row{ .{ .history = &history, .latency_ms = test_ceiling }, .{ .history = &history, .latency_ms = test_ceiling } };
    var provider: Provider = .{};
    var decision = choose(&rows, &provider);
    try testing.expectEqualSlices(u8, &.{ 1, 1 }, decision.widths[0..2]);
    try testing.expectEqual(@as(f32, 45), decision.upper_ms);
    rows[0].latency_ms = 44;
    decision = choose(&rows, &provider);
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, decision.widths[0..2]);
    rows[0].latency_ms = test_ceiling;
    provider.samples = 2;
    decision = choose(&rows, &provider);
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, decision.widths[0..2]);
    provider.samples = 100;
    for ([_]f32{ 34, std.math.nan(f32), std.math.inf(f32) }) |bad| {
        provider.bound = bad;
        decision = choose(&rows, &provider);
        try testing.expectEqualSlices(u8, &.{ 0, 0 }, decision.widths[0..2]);
    }
}

test "mean cost compares against the optimistic ordinary mean rather than a single fast round" {
    const Provider = struct {
        lower: f32 = 19,
        pub fn price(self: *@This(), widths: []const u8) ?Price {
            if (std.mem.allEqual(u8, widths, 0)) return .{ .ms = 20, .variance = 4, .samples = 100, .mean_lower_ms = self.lower };
            if (std.mem.allEqual(u8, widths, 1)) return .{ .ms = 34, .variance = 4, .samples = 100, .mean_upper_ms = 36 };
            return null;
        }
    };
    const history = healthy();
    var rows = [_]Row{ .{ .history = &history, .latency_ms = test_ceiling }, .{ .history = &history, .latency_ms = test_ceiling } };
    var provider: Provider = .{};
    var decision = choose(&rows, &provider);
    try testing.expectEqualSlices(u8, &.{ 1, 1 }, decision.widths[0..2]);
    rows[0].latency_ms = 37;
    decision = choose(&rows, &provider);
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, decision.widths[0..2]);
    rows[0].latency_ms = test_ceiling;
    for ([_]f32{ -1, 0, 21, std.math.nan(f32), std.math.inf(f32) }) |bad| {
        provider.lower = bad;
        decision = choose(&rows, &provider);
        try testing.expectEqualSlices(u8, &.{ 0, 0 }, decision.widths[0..2]);
    }
}

test "considers bounded width cohorts and zero-width members" {
    var histories: [4]History = @splat(.{});
    var rows: [4]Row = undefined;
    for (&histories, 0..) |*history, i| {
        for (0..100) |_| history.observe(4, if (i < 2) 1 else 4);
        rows[i] = .{ .history = history, .cap = 2, .latency_ms = test_ceiling };
    }
    var fixture = Fixture{ .mode = .ragged };
    var decision = choose(&rows, &fixture);
    try testing.expectEqualSlices(u8, &.{ 1, 1, 2, 2 }, decision.widths[0..4]);
    try testing.expect(fixture.calls <= 256);
    fixture = .{ .mode = .zero };
    decision = choose(&rows, &fixture);
    try testing.expectEqualSlices(u8, &.{ 0, 0, 2, 2 }, decision.widths[0..4]);
    try testing.expect(fixture.calls <= 256);
}

test "declines unmeasured rounds and row counts above MAX_ROWS" {
    const history = healthy();
    const rows: [MAX_ROWS + 1]Row = @splat(.{ .history = &history, .latency_ms = test_ceiling });
    var fixture = Fixture{ .mode = .unknown };
    const decision = choose(rows[0..2], &fixture);
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, decision.widths[0..2]);
    fixture.calls = 0;
    _ = choose(&rows, &fixture);
    try testing.expectEqual(@as(usize, 0), fixture.calls);
}

test "c=4 noisy MoE (pm6ms jitter, 80% acceptance) stays speculative at draft 2-3, not plain_gain" {
    // Live trace shape: plain c=4 = 69ms (~58 tok/s/row => 232 agg), spec {2,2,2,2}
    // ~79ms for ~2.34 tok/row at 80% acceptance => ~118 agg tok/s*... prices below
    // are round-trip means; SEM = 2*sqrt(var/mws) with var 36, mws 1/19 => ~2.75ms.
    const Provider = struct {
        low_acc: bool = false,
        pub fn price(self: *@This(), widths: []const u8) ?Price {
            if (std.mem.allEqual(u8, widths, 0)) return .{ .ms = 69, .variance = 36, .samples = 100, .mean_lower_ms = 66.25 };
            if (std.mem.allEqual(u8, widths, 1)) return .{ .ms = 74, .variance = 36, .samples = 100, .mean_upper_ms = 76.75 };
            if (std.mem.allEqual(u8, widths, 2)) return .{ .ms = if (self.low_acc) 130 else 79, .variance = 36, .samples = 100, .mean_upper_ms = if (self.low_acc) 132.75 else 81.75 };
            if (std.mem.allEqual(u8, widths, 3)) return .{ .ms = if (self.low_acc) 150 else 88, .variance = 36, .samples = 100, .mean_upper_ms = if (self.low_acc) 152.75 else 90.75 };
            return null;
        }
    };
    var history: History = .{};
    for (0..100) |_| history.observe(3, 2); // ~67% per-position; expected(2)~2.6/row
    const rows: [4]Row = @splat(.{ .history = &history, .cap = 4, .latency_ms = 250 });
    var provider: Provider = .{};
    const decision = choose(&rows, &provider);
    // Must NOT fall back to plain: profitable speculative width wins.
    var any_spec = false;
    for (decision.widths[0..4]) |w| any_spec = any_spec or w > 0;
    try testing.expect(any_spec);
    try testing.expect(decision.rate > decision.plain_rate);
    // Truly low-acceptance prices that lose on mean must still bail to plain.
    var poor: History = .{};
    for (0..100) |_| poor.observe(4, 0);
    const poor_rows: [4]Row = @splat(.{ .history = &poor, .cap = 4, .latency_ms = 250 });
    provider.low_acc = true;
    const bail = choose(&poor_rows, &provider);
    try testing.expectEqualSlices(u8, &.{ 0, 0, 0, 0 }, bail.widths[0..4]);
}

test "combinedMeanSigma is quadrature, not additive 4-sigma" {
    const plain: Price = .{ .ms = 69, .mean_lower_ms = 66.25, .samples = 100 };
    const spec: Price = .{ .ms = 79, .mean_upper_ms = 81.75, .samples = 100 };
    // sems 1.375 each => combined 1.94, vs additive 2.75.
    try testing.expectApproxEqAbs(@as(f32, 1.944), combinedMeanSigma(plain, spec), 0.01);
    try testing.expect(combinedMeanSigma(plain, spec) < 2.75);
}

pub const Action = enum { plain, prime, speculate };

pub fn action(width: u8, hidden_stale: bool) Action {
    return if (width == 0) .plain else if (hidden_stale) .prime else .speculate;
}

/// Recorded probe count where stage-1 (width 2, anchoring depth-1/2 history and the grouped
/// marginal row-cost slope) ends and stage-2 (wider depth 3..4 exploration) begins.
pub const CALIBRATION_WIDE_START: u8 = MIN_SAMPLES;
/// The probe count at which a row's calibration is over (`probeWidth`); a row whose probe a measured price refused
/// is set to it.
pub const CALIBRATION_DONE: u8 = 2 * MIN_SAMPLES;

pub fn probeWidth(rounds: u8, remaining: u32, cap: u8) ?u8 {
    if (remaining < 96 or rounds >= CALIBRATION_DONE or cap == 0) return null;
    if (rounds < CALIBRATION_WIDE_START) return @min(@as(u8, 2), cap);
    if (cap <= 2) return null;
    return @min(@as(u8, 4), cap);
}

/// Narrow a latency-blocked calibration probe one step by reducing every row at the current
/// maximum width by 1 (e.g. `{4,4,2,2} -> {3,3,2,2} -> {2,2,2,2} -> {1,1,1,1}`).
/// Returns false once no narrower positive width exists (`max <= 1`).
pub fn stepDownProbe(widths: []u8) bool {
    var widest: u8 = 0;
    for (widths) |w| widest = @max(widest, w);
    if (widest <= 1) return false;
    for (widths) |*w| {
        if (w.* == widest) w.* -= 1;
    }
    return true;
}

pub fn shouldProbe(decision: Decision, rounds: u8) bool {
    if (rounds < CALIBRATION_WIDE_START) return true;
    if (rounds < CALIBRATION_DONE) {
        // Stage 2 (width 3..4): run when choose() is still plain or capped at <= 2 so
        // high-acceptance rows can discover whether wider widths beat width 2.
        for (decision.widths[0..decision.n]) |width| if (width > 2) return false;
        return true;
    }
    // Past calibration: only plain decisions may trigger recovery probes.
    for (decision.widths[0..decision.n]) |width| if (width > 0) return false;
    return true;
}

/// Adjusts a slot's calibration probe counter when the group's cohort (row count `n` or max KV bucket)
/// changes from the cohort the slot previously calibrated.
/// - Within the same cohort (`!cohort_changed`), returns `probes` untouched so completed or refused
///   calibrations never re-probe.
/// - On a cohort transition (`4->3`, `2->1`, growing group, or KV-bucket shift):
///   - If `choose` fell back to plain (`max_chosen == 0`) and stage-1 (`<= 2`) is unmeasured in the
///     cost table (`!has_narrow`), resets to `0` so the new cohort calibrates instead of deadlocking.
///   - If stage-1 is already measured (or `choose` selected width `<= 2`) and wider widths (`> 2`) are
///     feasible yet unmeasured (`any_wide and !has_wide`), lowers to at most `CALIBRATION_WIDE_START`
///     so stage-2 can explore wider widths.
///   - Otherwise (already measured or already running width `> 2`), leaves `probes` untouched.
pub fn probesForCohort(
    probes: u8,
    cohort_changed: bool,
    max_chosen: u8,
    has_narrow: bool,
    any_wide: bool,
    has_wide: bool,
) u8 {
    if (!cohort_changed) return probes;
    if (max_chosen == 0) {
        if (!has_narrow) return 0;
        if (any_wide and !has_wide) return @min(probes, CALIBRATION_WIDE_START);
        return probes;
    }
    if (max_chosen <= 2 and any_wide and !has_wide) return @min(probes, CALIBRATION_WIDE_START);
    return probes;
}

pub const Recovery = struct {
    last_spec_tokens: u32 = 0,
    rounds: u8 = 0,
    burst: u8 = 0,

    pub fn width(self: Recovery, completed: u32, remaining: u32, cap: u8, probes: u8) ?u8 {
        if (probes < CALIBRATION_WIDE_START or remaining < 96 or cap == 0 or self.rounds >= 8) return null;
        if (self.burst == 0 and completed -| self.last_spec_tokens < 48) return null;
        return @min(2, cap);
    }

    pub fn observe(self: *Recovery, completed: u32, recovering: bool) void {
        self.last_spec_tokens = completed;
        if (recovering) self.rounds +|= 1;
        // Four rounds leave three recurring observations after the transition.
        self.burst = if (recovering) (self.burst + 1) % 4 else 0;
    }
};

test "zero dispatches plain and stale hidden must prime before speculation" {
    try testing.expectEqual(Action.plain, action(0, false));
    try testing.expectEqual(Action.plain, action(0, true));
    try testing.expectEqual(Action.prime, action(2, true));
    try testing.expectEqual(Action.speculate, action(2, false));
}

test "calibration is bounded and declines near the token budget" {
    try testing.expectEqual(@as(?u8, 2), probeWidth(0, 300, 4));
    try testing.expectEqual(@as(?u8, 2), probeWidth(CALIBRATION_WIDE_START - 1, 300, 4));
    try testing.expectEqual(@as(?u8, 4), probeWidth(CALIBRATION_WIDE_START, 300, 4));
    try testing.expectEqual(@as(?u8, 3), probeWidth(CALIBRATION_WIDE_START, 300, 3));
    try testing.expectEqual(@as(?u8, 1), probeWidth(0, 300, 1));
    try testing.expect(probeWidth(CALIBRATION_DONE, 300, 4) == null);
    try testing.expect(probeWidth(0, 95, 4) == null);
    try testing.expect(probeWidth(CALIBRATION_WIDE_START, 300, 1) == null);
    try testing.expect(probeWidth(CALIBRATION_WIDE_START, 300, 2) == null);
}

test "stepDownProbe narrows the widest rows step by step until width one" {
    var w = [_]u8{ 4, 4, 2, 2 };
    try testing.expect(stepDownProbe(&w));
    try testing.expectEqualSlices(u8, &.{ 3, 3, 2, 2 }, &w);
    try testing.expect(stepDownProbe(&w));
    try testing.expectEqualSlices(u8, &.{ 2, 2, 2, 2 }, &w);
    try testing.expect(stepDownProbe(&w));
    try testing.expectEqualSlices(u8, &.{ 1, 1, 1, 1 }, &w);
    try testing.expect(!stepDownProbe(&w));
    try testing.expectEqualSlices(u8, &.{ 1, 1, 1, 1 }, &w);
}

test "calibration probes width two then wider widths until choose climbs or calibration finishes" {
    var decision = Decision{ .n = 4 };
    try testing.expect(shouldProbe(decision, 0));
    try testing.expect(shouldProbe(decision, CALIBRATION_WIDE_START - 1));
    decision.widths[0] = 2;
    try testing.expect(shouldProbe(decision, CALIBRATION_WIDE_START));
    try testing.expect(!shouldProbe(decision, CALIBRATION_DONE));
    decision.widths[0] = 3;
    try testing.expect(!shouldProbe(decision, CALIBRATION_WIDE_START));
    decision.widths[0] = 0;
    try testing.expect(shouldProbe(decision, CALIBRATION_WIDE_START));
    try testing.expect(shouldProbe(decision, CALIBRATION_DONE));
}

test "group recovery retries narrow depths after ordinary output and bounds its work" {
    var recovery: Recovery = .{};
    recovery.observe(30, false);
    try testing.expect(recovery.width(77, 200, 4, CALIBRATION_WIDE_START) == null);
    try testing.expectEqual(@as(?u8, 2), recovery.width(78, 200, 4, CALIBRATION_WIDE_START));
    for (0..4) |round| {
        const completed: u32 = 78 + @as(u32, @intCast(round)) * 2;
        try testing.expectEqual(@as(?u8, 2), recovery.width(completed, 200, 4, CALIBRATION_WIDE_START));
        recovery.observe(completed + 2, true);
    }
    try testing.expect(recovery.width(86, 200, 4, CALIBRATION_WIDE_START) == null);
    try testing.expectEqual(@as(?u8, 2), recovery.width(134, 160, 4, CALIBRATION_WIDE_START));
    for (0..4) |round| recovery.observe(136 + @as(u32, @intCast(round)) * 2, true);
    try testing.expect(recovery.width(200, 100, 4, CALIBRATION_WIDE_START) == null);
}

test "group recovery respects calibration caps and remaining output" {
    const recovery: Recovery = .{};
    try testing.expect(recovery.width(100, 200, 4, CALIBRATION_WIDE_START - 1) == null);
    try testing.expect(recovery.width(100, 95, 4, CALIBRATION_WIDE_START) == null);
    try testing.expect(recovery.width(100, 200, 0, CALIBRATION_WIDE_START) == null);
    try testing.expectEqual(@as(?u8, 1), recovery.width(100, 96, 1, CALIBRATION_WIDE_START));
    try testing.expectEqual(@as(?u8, 2), recovery.width(100, 96, 2, CALIBRATION_WIDE_START));
}

test "sustained speculation ends a recovery burst and restarts the idle requirement" {
    var recovery: Recovery = .{};
    recovery.observe(100, true);
    try testing.expectEqual(@as(?u8, 2), recovery.width(101, 200, 4, CALIBRATION_WIDE_START));
    recovery.observe(103, false);
    try testing.expect(recovery.width(104, 200, 4, CALIBRATION_WIDE_START) == null);
    try testing.expectEqual(@as(?u8, 2), recovery.width(151, 200, 4, CALIBRATION_WIDE_START));
    try testing.expectEqual(@as(u8, 1), recovery.rounds);
}

/// Test seam: `false` runs the solo-slot path the planner does not own.
pub var enabled_override: ?bool = null;

pub fn enabled() bool {
    return enabled_override orelse true;
}

pub const Execution = struct {
    n: usize = 0,
    prime: bool = false,
    plain: [MAX_ROWS]usize = undefined,
    speculative: [MAX_ROWS]usize = undefined,
    plain_n: usize = 0,
    speculative_n: usize = 0,
    capture: [MAX_ROWS]bool = @splat(false),
};

pub fn execution(widths: []const u8, stale: []const bool) Execution {
    if (widths.len == 0 or widths.len > MAX_ROWS or stale.len != widths.len) return .{};
    var result = Execution{ .n = widths.len };
    for (widths, stale) |width, hidden_stale| {
        if (width > MAX_DEPTH) return .{};
        result.prime = result.prime or action(width, hidden_stale) == .prime;
    }
    for (widths, 0..) |width, row| {
        if (result.prime or width == 0) {
            result.plain[result.plain_n] = row;
            result.plain_n += 1;
            result.capture[row] = result.prime and width > 0;
        } else {
            result.speculative[result.speculative_n] = row;
            result.speculative_n += 1;
        }
    }
    return result;
}

test "execution keeps zero rows in one plain tick and positive rows in one verify group" {
    const plan = execution(&.{ 0, 2, 0, 4 }, &.{ true, false, true, false });
    try testing.expectEqual(@as(usize, 2), plan.plain_n);
    try testing.expectEqual(@as(usize, 2), plan.speculative_n);
    try testing.expectEqualSlices(usize, &.{ 0, 2 }, plan.plain[0..plan.plain_n]);
    try testing.expectEqualSlices(usize, &.{ 1, 3 }, plan.speculative[0..plan.speculative_n]);
    try testing.expect(!plan.prime);
    try testing.expectEqualSlices(bool, &.{ false, false, false, false }, plan.capture[0..4]);
}

test "execution primes fresh hidden before any selected row speculates" {
    const plan = execution(&.{ 0, 2, 4 }, &.{ false, true, false });
    try testing.expect(plan.prime);
    try testing.expectEqual(@as(usize, 0), plan.speculative_n);
    try testing.expectEqualSlices(usize, &.{ 0, 1, 2 }, plan.plain[0..plan.plain_n]);
    try testing.expectEqualSlices(bool, &.{ false, true, true }, plan.capture[0..3]);
    const overflow: [MAX_ROWS + 1]u8 = @splat(1);
    const stale: [MAX_ROWS + 1]bool = @splat(false);
    try testing.expectEqual(@as(usize, 0), execution(&overflow, &stale).n);
}

pub const Entry = enum { wait_predraft, drain, choose };

pub fn entry(pending_pipeline: bool, pending_draft: bool) Entry {
    return if (pending_draft) .wait_predraft else if (pending_pipeline) .drain else .choose;
}

test "entry drains a returning plain pipeline so new MTP rows can regroup" {
    try testing.expectEqual(Entry.drain, entry(true, false));
    try testing.expectEqual(Entry.wait_predraft, entry(false, true));
    try testing.expectEqual(Entry.wait_predraft, entry(true, true));
    try testing.expectEqual(Entry.choose, entry(false, false));
}

test "chooseWithIncumbent applies switching hysteresis and deadband while bailing out when losing to plain" {
    const Provider = struct {
        ms_11: f32 = 30.0,
        ms_12: f32 = 36.7, // ~+2% faster than {1,1} with healthy() -> inside SWITCH_HYSTERESIS
        ms_22: f32 = 55.0,
        pub fn price(self: *@This(), widths: []const u8) ?Price {
            if (std.mem.allEqual(u8, widths, 0)) return .{ .ms = 20, .samples = 100 };
            if (std.mem.eql(u8, widths, &.{ 1, 1 })) return .{ .ms = self.ms_11, .samples = 100 };
            if (std.mem.eql(u8, widths, &.{ 1, 2 })) return .{ .ms = self.ms_12, .samples = 100 };
            if (std.mem.eql(u8, widths, &.{ 2, 2 })) return .{ .ms = self.ms_22, .samples = 100 };
            return null;
        }
    };
    const history = healthy();
    // expected(1) ~= 1.985, expected(2) ~= 2.971 -> {1,1}=3.97 tok, {1,2}=4.956 tok, {2,2}=5.94 tok.
    var rows = [_]Row{ .{ .history = &history, .cap = 2, .latency_ms = test_ceiling }, .{ .history = &history, .cap = 2, .latency_ms = test_ceiling } };
    var provider: Provider = .{};

    // 1. Fresh choose (no incumbent) picks the marginally faster {1,2} (~135.0 vs ~132.3 tok/s, +2%).
    const fresh = choose(&rows, &provider);
    try testing.expectEqualSlices(u8, &.{ 1, 2 }, fresh.widths[0..2]);

    // 2. With incumbent {1,1}, a +2% challenger {1,2} is below SWITCH_HYSTERESIS (4%), so {1,1} holds.
    const held = chooseWithIncumbent(&rows, &provider, &.{ 1, 1 });
    try testing.expectEqualSlices(u8, &.{ 1, 1 }, held.widths[0..2]);

    // 3. When {2,2} clearly beats {1,1} (> 4%), chooseWithIncumbent switches cleanly.
    provider.ms_22 = 40.0; // 5.94 / 40ms = 148.5 tok/s (+12% over 132.3)
    const switched = chooseWithIncumbent(&rows, &provider, &.{ 1, 1 });
    try testing.expectEqualSlices(u8, &.{ 2, 2 }, switched.widths[0..2]);

    // 4. Deadband around the 5% entry margin: {1,1} beats plain by ~+2.5% (< 5% entry, > 0% stay).
    provider.ms_11 = 38.7; // 3.97 / 38.7ms = 102.6 tok/s vs plain 100 tok/s
    provider.ms_12 = 100.0;
    provider.ms_22 = 100.0;
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, choose(&rows, &provider).widths[0..2]);
    try testing.expectEqualSlices(u8, &.{ 1, 1 }, chooseWithIncumbent(&rows, &provider, &.{ 1, 1 }).widths[0..2]);

    // 5. Once incumbent actually loses to plain (<= 100 tok/s), it bails out to plain immediately.
    provider.ms_11 = 40.0; // 3.97 / 40ms = 99.25 tok/s < 100 tok/s
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, chooseWithIncumbent(&rows, &provider, &.{ 1, 1 }).widths[0..2]);

    // 6. Latency violation on incumbent forces immediate bailout even if throughput beats plain.
    provider.ms_11 = 30.0;
    rows[0].latency_ms = 25.0;
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, chooseWithIncumbent(&rows, &provider, &.{ 1, 1 }).widths[0..2]);
    rows[0].latency_ms = test_ceiling;

    // 7. Infeasible incumbent (exceeds row.cap) falls back to normal search.
    rows[1].cap = 1;
    try testing.expectEqualSlices(u8, &.{ 1, 1 }, chooseWithIncumbent(&rows, &provider, &.{ 1, 2 }).widths[0..2]);
}

test "probeWidthAtRoom: short streams calibrate once 32 tokens remain, not 96" {
    try testing.expectEqual(@as(?u8, null), probeWidthAtRoom(0, PROBE_MIN_ROOM - 1, 4));
    try testing.expectEqual(@as(?u8, 2), probeWidthAtRoom(0, PROBE_MIN_ROOM, 4));
    try testing.expectEqual(@as(?u8, 2), probeWidthAtRoom(CALIBRATION_WIDE_START - 1, 64, 4));
    try testing.expectEqual(@as(?u8, 4), probeWidthAtRoom(CALIBRATION_WIDE_START, 64, 4));
    try testing.expectEqual(@as(?u8, null), probeWidthAtRoom(CALIBRATION_WIDE_START, 64, 2));
    try testing.expectEqual(@as(?u8, null), probeWidthAtRoom(CALIBRATION_DONE, 64, 4));
    try testing.expectEqual(@as(?u8, null), probeWidthAtRoom(0, 64, 0));
}

test "PooledAcceptance: caps prior trials proportionally so low-acceptance models are never inflated to 100%" {
    var pool: PooledAcceptance = .{};
    try testing.expect(!pool.calibratedNarrow());
    // 64 trials with 12.5% acceptance at depth 1 (8/64) and 0% at depth 2 (0/64):
    // prior() must scale 8/64 -> 1/8 (not min(8, 8) = 8/8 = 100%).
    for (0..8) |_| pool.observe(2, 1);
    for (0..56) |_| pool.observe(2, 0);
    try testing.expect(pool.calibratedNarrow());
    var trials: [MAX_DEPTH]u16 = @splat(0);
    var accepted: [MAX_DEPTH]u16 = @splat(0);
    pool.prior(&trials, &accepted);
    try testing.expectEqual(PooledAcceptance.PRIOR_CAP, trials[0]);
    try testing.expectEqual(@as(u16, 1), accepted[0]);
    try testing.expectEqual(PooledAcceptance.PRIOR_CAP, trials[1]);
    try testing.expectEqual(@as(u16, 0), accepted[1]);

    // Exact copy below PRIOR_CAP and 100% preservation above PRIOR_CAP.
    var high: PooledAcceptance = .{};
    for (0..5) |_| high.observe(2, 1);
    high.prior(&trials, &accepted);
    try testing.expectEqual(@as(u16, 5), trials[0]);
    try testing.expectEqual(@as(u16, 5), accepted[0]);
    try testing.expectEqual(@as(u16, 5), trials[1]);
    try testing.expectEqual(@as(u16, 0), accepted[1]);
    for (0..30) |_| high.observe(2, 2);
    high.prior(&trials, &accepted);
    try testing.expectEqual(PooledAcceptance.PRIOR_CAP, trials[0]);
    try testing.expectEqual(PooledAcceptance.PRIOR_CAP, accepted[0]);
    try testing.expectEqual(PooledAcceptance.PRIOR_CAP, trials[1]);
    try testing.expectEqual(@as(u16, 7), accepted[1]); // 30/35 * 8 = 6.86 -> 7
}

test "probesForCohort resets exhausted calibration only on unmeasured cohort transitions" {
    // Same cohort: never resets, whether done or mid-calibration.
    try testing.expectEqual(CALIBRATION_DONE, probesForCohort(CALIBRATION_DONE, false, 0, false, true, false));
    try testing.expectEqual(CALIBRATION_WIDE_START, probesForCohort(CALIBRATION_WIDE_START, false, 0, false, true, false));
    // Cohort changed, plain decision, narrow unmeasured -> full reset to 0.
    try testing.expectEqual(@as(u8, 0), probesForCohort(CALIBRATION_DONE, true, 0, false, true, false));
    try testing.expectEqual(@as(u8, 0), probesForCohort(CALIBRATION_DONE, true, 0, false, false, false));
    // Cohort changed, plain decision, narrow measured & wide unmeasured -> stage-2 only.
    try testing.expectEqual(CALIBRATION_WIDE_START, probesForCohort(CALIBRATION_DONE, true, 0, true, true, false));
    // Cohort changed, plain decision, narrow measured & no wide room (or wide also measured) -> no re-probe.
    try testing.expectEqual(CALIBRATION_DONE, probesForCohort(CALIBRATION_DONE, true, 0, true, false, false));
    try testing.expectEqual(CALIBRATION_DONE, probesForCohort(CALIBRATION_DONE, true, 0, true, true, true));
    // Cohort changed, choose already picked width <= 2: explore wide if unmeasured, else keep.
    try testing.expectEqual(CALIBRATION_WIDE_START, probesForCohort(CALIBRATION_DONE, true, 2, false, true, false));
    try testing.expectEqual(CALIBRATION_DONE, probesForCohort(CALIBRATION_DONE, true, 2, false, true, true));
    try testing.expectEqual(CALIBRATION_DONE, probesForCohort(CALIBRATION_DONE, true, 2, false, false, false));
    // Cohort changed, choose already picked width > 2: keep without downgrading.
    try testing.expectEqual(CALIBRATION_DONE, probesForCohort(CALIBRATION_DONE, true, 4, false, true, false));
}
