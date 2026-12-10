//! DFlash round policy for a sparse target. Re-exports shared ladder, calibration, and width-picker
//! primitives from `src/spec/{cost_model,planner}.zig` alongside DFlash2 gate window helpers.
const std = @import("std");
const cost_model = @import("spec/cost_model.zig");
const planner = @import("spec/planner.zig");
const round_cost = @import("round_cost.zig");
const spec_cost_gate = @import("spec_cost_gate.zig");

pub const MAX_ROWS = cost_model.MAX_ROWS;
pub const MAX_DRAFTS = cost_model.MAX_DRAFTS;
pub const Costs = cost_model.Costs;
pub const CostLadder = cost_model.CostLadder;
pub const ladderFor = cost_model.ladderFor;
pub const ladder = cost_model.ladder;
pub const breakEvenDrafts = cost_model.breakEvenDrafts;
pub const linearLadder = cost_model.linearLadder;

pub const Choice = planner.Choice;
pub const chooseRows = planner.chooseRows;
pub const chooseTreeRows = planner.chooseTreeRows;
pub const Calibration = planner.Calibration;
pub const pickTreeRows = planner.pickTreeRows;
pub const pickRowsFor = planner.pickRowsFor;
pub const pickRows = planner.pickRows;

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

test "Calibration: non-finite confidence does not NaN-poison identityCalibration bins" {
    var c = planner.identityCalibration();
    c.observe(std.math.nan(f32), false);
    c.observe(std.math.inf(f32), false);
    c.observe(-std.math.inf(f32), true);
    for (c.hit) |h| try testing.expect(std.math.isFinite(h));
    for (c.seen) |s| try testing.expect(std.math.isFinite(s));
    try testing.expectEqual(@as(usize, 0), planner.Calibration.bin(std.math.nan(f32)));
    try testing.expectEqual(@as(usize, 0), planner.Calibration.bin(std.math.inf(f32)));
    try testing.expectEqual(@as(f32, 0.0), c.probability(std.math.nan(f32)));
    try testing.expectEqual(@as(f32, 0.0), c.probability(std.math.inf(f32)));
    // High-confidence bin remains calibratable after repeated rejections.
    for (0..80) |_| c.observe(0.999, false);
    try testing.expect(c.probability(0.999) < 0.3);
}
