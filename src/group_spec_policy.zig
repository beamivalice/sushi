//! Shared, MLX-free grouped-speculation policy re-exported from `src/spec/{types,cost_model,planner}.zig`.
//! Pure data, host tier.
const std = @import("std");
const cost_model = @import("spec/cost_model.zig");
const mtp_lookup = @import("mtp_lookup.zig");
const planner = @import("spec/planner.zig");
const spec_cost_gate = @import("spec_cost_gate.zig");
const spec_types = @import("spec/types.zig");

pub const max_rows = spec_types.max_rows;
pub const default_block = spec_types.default_block;
pub const PlainReason = spec_types.PlainReason;
pub const AllocCensus = spec_types.AllocCensus;
pub const SlotDraftPolicy = spec_types.SlotDraftPolicy;

pub const CostPriors = cost_model.CostPriors;
pub const RowAlpha = cost_model.RowAlpha;
pub const CostPolicy = cost_model.CostPolicy;
pub const GroupCost = cost_model.GroupCost;
pub const TpSpecDescriptor = @import("tp/contract.zig").TpSpecDescriptor;

pub const ConfLogit = planner.ConfLogit;
pub const UnitProb = planner.UnitProb;
pub const DraftCount = planner.DraftCount;
pub const VerifyRows = planner.VerifyRows;
pub const unitProb = planner.unitProb;
pub const unitProbF32 = planner.unitProbF32;
pub const sigmoidF32 = planner.sigmoidF32;
pub const survivalDraftCount = planner.survivalDraftCount;
pub const classifyGroupPlain = planner.classifyGroupPlain;
pub const expectedTemplateRate = planner.expectedTemplateRate;
pub const expectedTemplateRateProbs = planner.expectedTemplateRateProbs;
pub const pickPlannedTemplate = planner.pickPlannedTemplate;
pub const sortPermByDesired = planner.sortPermByDesired;
pub const TemplateList = planner.TemplateList;
pub const maxTemplateWidth = planner.maxTemplateWidth;
pub const groupDraftWidthFrom = planner.groupDraftWidthFrom;
pub const joinedGroupProbeSlots = planner.joinedGroupProbeSlots;
pub const ProbeTemplatePicks = planner.ProbeTemplatePicks;
pub const selectGroupProbeTemplates = planner.selectGroupProbeTemplates;
pub const slotWantsGroupDraft = planner.slotWantsGroupDraft;
pub const allocateGroupWidths = planner.allocateGroupWidths;
pub const allocateGroupWidthsWithCensus = planner.allocateGroupWidthsWithCensus;
pub const expectedAllocationRate = planner.expectedAllocationRate;
pub const expectedAllocationRateWithDraft = planner.expectedAllocationRateWithDraft;
pub const allocationBeatsPlainWithDraft = planner.allocationBeatsPlainWithDraft;
pub const predraftBatchProfitable = planner.predraftBatchProfitable;
pub const allocateGroupWidthsPiecewise = planner.allocateGroupWidthsPiecewise;
pub const fair_draft_min_prior = planner.fair_draft_min_prior;
pub const allocateDraftWidths = planner.allocateDraftWidths;
pub const allocateDraftWidthsWithFloor = planner.allocateDraftWidthsWithFloor;
pub const observeVerifyConf = planner.observeVerifyConf;
pub const shouldSkipPredraft = planner.shouldSkipPredraft;
pub const PendingTickObs = planner.PendingTickObs;
pub const initGroupGates = planner.initGroupGates;
pub const identityCalibration = planner.identityCalibration;
pub const CopyAcceptTracker = planner.CopyAcceptTracker;
pub const GroupCopyResult = planner.GroupCopyResult;
pub const GroupCopyOpts = planner.GroupCopyOpts;
pub const dsparkDraftCapWithCopy = planner.dsparkDraftCapWithCopy;
pub const probeGroupCopy = planner.probeGroupCopy;
pub const probeGroupCopyExtend = planner.probeGroupCopyExtend;
pub const GroupSchedState = planner.GroupSchedState;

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

    const p_hi_up = [_]UnitProb{
        UnitProb.clamp(0.95),
        UnitProb.clamp(0.92),
        UnitProb.clamp(0.90),
        UnitProb.clamp(0.85),
        UnitProb.clamp(0.80),
    };
    const p_lo_up = [_]UnitProb{
        UnitProb.clamp(0.10),
        UnitProb.clamp(0.10),
        UnitProb.clamp(0.10),
    };
    const unit_probs = [_][]const UnitProb{ &p_lo_up, &p_hi_up, &p_lo_up, &p_hi_up };
    const best = pickPlannedTemplate(4, buf[0..list.count], null, &perm, &.{ 1, 1, 1, 1 }, &.{ 6, 6, 6, 6 }, &unit_probs, 30.0, 4.0, true).?;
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
    const raw_p = UnitProb.clamp(0.72);
    var probes: usize = 0;
    var resumed = false;
    for (0..300) |_| {
        const cal_p = gs.calib.probability(raw_p).raw;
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
            for (out) |w| if (w >= 2) gs.calib.observeRoundProbs(&.{raw_p}, .{ .n = 1 }, 1);
        }
    }
    try t.expect(probes >= 1);
    try t.expect(resumed);
    try t.expect(gs.calib.probability(raw_p).raw > 0.80);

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

test "group spec policy: two-cliff piecewise GroupCost isolates cliff_rows and cliff_rows_2 cleanly" {
    const t = std.testing;
    const two_cliff_policy: CostPolicy = .{
        .resident = .{
            .base_ms = 10.5,
            .row_ms = 1.9,
            .draft_ms = 1.5,
            .cliff_rows = 4,
            .cliff_rows_2 = 32,
            .rdma_zero_credit_max_rows = 34,
            .plain_row_drift = 0.08,
            .outlier_cap_mult = 1.5,
        },
        .streamed = .{ .base_ms = 30.0, .row_ms = 5.0, .draft_ms = 3.0, .cliff_rows = 16 },
        .plain_row_drift = 0.02,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .stale_plain_rounds = 16,
        .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
    };

    var cost = GroupCost.forLoad(two_cliff_policy, true);
    try t.expect(cost.hasSecondCliff());
    try t.expectEqual(@as(usize, 4), cost.cliff_rows);
    try t.expectEqual(@as(usize, 32), cost.cliff_rows_2);
    try t.expectEqual(@as(usize, 34), cost.rdma_zero_credit_max_rows);
    try t.expectEqual(@as(usize, 34), cost.effectiveRowCap(8, 64));
    try t.expectEqual(@as(usize, 32), cost.effectiveRowCap(8, 32));
    try t.expectEqual(@as(usize, 40), cost.effectiveRowCap(40, 64));

    // At n = 8 (> cliff_1 = 4, <= cliff_2 = 32): rows <= 32 train narrow row_ms, rows > 32 train cliff2_ms + wide2_row_ms.
    cost.observePlain(8, 25.0);
    cost.observeVerify(8, 24, 25.0 + 1.5 * 16.0, 0.5, 1.5);
    try t.expectEqual(@as(u32, 1), cost.row_samples);
    try t.expectEqual(@as(u32, 0), cost.wide2_samples);

    // Crossing cliff_rows_2 = 32 with a +24ms RDMA/tile step at T=40 must NOT contaminate row_ms.
    const row_ms_before = cost.row_ms;
    cost.observeVerify(8, 40, 25.0 + 24.0 + 1.6 * 32.0, 0.5, 1.5);
    cost.observeVerify(8, 40, 25.0 + 24.0 + 1.6 * 32.0, 0.5, 1.5);
    try t.expectApproxEqAbs(row_ms_before, cost.row_ms, 1e-12);
    try t.expectEqual(@as(u32, 2), cost.wide2_samples);
    try t.expect(cost.cliff2_ms > 10.0);
    try t.expect(cost.expectedMs(8, 40) > cost.expectedMs(8, 32) + 15.0);

    // At moderate confidence (0.72), two-cliff allocator stops cleanly at cliff_rows_2 = 32 instead of crossing into +24ms cliff2.
    const mins8: [8]usize = @splat(1);
    const maxs8: [8]usize = @splat(6);
    const p72 = [_]f32{ 0.72, 0.72, 0.72, 0.72, 0.72 };
    const probs8: [8][]const f32 = @splat(&p72);
    var out8: [8]usize = undefined;
    allocateGroupWidthsPiecewise(&cost, 8, 48, &mins8, &maxs8, &probs8, &out8);
    var sum8: usize = 0;
    for (out8) |w| sum8 += w;
    try t.expect(sum8 <= 32);
    try t.expect(sum8 > 8);

    // Plain drift decays cliff2_ms downward cleanly.
    const cliff2_before = cost.cliff2_ms;
    cost.observePlain(8, 25.0);
    try t.expect(cost.cliff2_ms < cliff2_before);

    // At n = 4 (<= cliff_1 = 4 < cliff_2 = 32): crossing both cliffs sums cliff_ms + cliff2_ms.
    cost.observePlain(4, 16.0);
    cost.cliff_ms = 6.0;
    cost.wide_row_ms = 1.6;
    cost.cliff2_ms = 20.0;
    cost.wide2_row_ms = 1.7;
    try t.expectApproxEqAbs(@as(f64, 16.0 + 6.0 + 1.6 * 12.0), cost.expectedMs(4, 16), 1e-9);
    try t.expectApproxEqAbs(@as(f64, 16.0 + 6.0 + 20.0 + 1.7 * 32.0), cost.expectedMs(4, 36), 1e-9);

    // effectiveRowCap caps high-confidence allocation at rdma_zero_credit_max_rows (34) under cap = 48,
    // while still honoring forced min_rows > 34 and allowing crossing cliff2 up to 48 when rdma_max = 48.
    cost.cliff2_ms = 0.5;
    cost.wide2_row_ms = 1.2;
    const p98 = [_]f32{ 0.98, 0.98, 0.98, 0.98, 0.98 };
    const probs8_hi: [8][]const f32 = @splat(&p98);
    allocateGroupWidthsPiecewise(&cost, 8, 48, &mins8, &maxs8, &probs8_hi, &out8);
    var sum_rdma: usize = 0;
    for (out8) |w| sum_rdma += w;
    try t.expectEqual(@as(usize, 34), sum_rdma);

    // Forced min_rows (min_sum = 40 > 34) is preserved cleanly.
    const forced_mins8: [8]usize = @splat(5);
    allocateGroupWidthsPiecewise(&cost, 8, 48, &forced_mins8, &maxs8, &probs8_hi, &out8);
    var sum_forced: usize = 0;
    for (out8) |w| sum_forced += w;
    try t.expectEqual(@as(usize, 40), sum_forced);

    // predraftBatchProfitable stops drafting once n >= rdma_zero_credit_max_rows.
    const p98_34: [34]f32 = @splat(0.98);
    const maxd_34: [34]usize = @splat(3);
    try t.expect(!predraftBatchProfitable(&cost, 34, 64, &p98_34, &maxd_34, 0.85));

    // With DS4.1 rdma_zero_credit_max_rows = 48 and small cliff2_ms, high confidence crosses cliff2 = 32 up to 48.
    cost.rdma_zero_credit_max_rows = 48;
    allocateGroupWidthsPiecewise(&cost, 8, 64, &mins8, &maxs8, &probs8_hi, &out8);
    var sum_48: usize = 0;
    for (out8) |w| sum_48 += w;
    try t.expect(sum_48 > 32 and sum_48 <= 48);
}

test "group spec policy: observeVerifyConf skips non-finite logits and allocateDraftWidthsWithFloor respects floor" {
    const t = std.testing;
    var gs: GroupSchedState = .{};
    gs.ensure(fast_test_policy, true);
    const seen_before = gs.calib.seen;
    observeVerifyConf(&gs, &.{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }, 3);
    try t.expectEqualSlices(f32, &seen_before, &gs.calib.seen);

    const mins = [_]usize{ 1, 1, 1, 1 };
    const maxs = [_]usize{ 5, 5, 5, 5 };
    const priors = [_]f32{ 0.90, 0.20, 0.85, 0.25 };
    const forced = [_]bool{ false, false, false, true };
    var widths: [4]u32 = undefined;
    allocateDraftWidthsWithFloor(4, 12, &mins, &maxs, &priors, &forced, 0.50, 0, &widths);
    try t.expect(widths[0] >= 4);
    try t.expectEqual(@as(u32, 0), widths[1]);
    try t.expect(widths[2] >= 4);
    try t.expect(widths[3] >= 1); // forced slot bypasses floor
    try t.expectEqual(@as(u32, 12), widths[0] + widths[1] + widths[2] + widths[3]);
}

test "group spec policy: calibrated resident slope prior prevents fake cliff inflation and preserves <20% predraft abort" {
    const t = std.testing;
    const calibrated_policy: CostPolicy = .{
        .resident = .{
            .base_ms = 14.5,
            .row_ms = 1.35,
            .draft_ms = 2.7,
            .cliff_rows = 16,
            .outlier_cap_mult = 1.5,
            .plain_row_drift = 0.08,
            .moe_row_decay = 496.0 / 512.0,
        },
        .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0 },
        .plain_row_drift = 0.02,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .stale_plain_rounds = GroupSchedState.plain_gain_probe_interval,
        .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
    };

    // Under realistic plain=26.5ms, verify(24)=47.0ms, draft=2.6ms, calibrated row_ms=1.35 keeps
    // cliff_ms near the real ~4-5ms step instead of inflating >10ms as a 0.7 ms/row under-prior does.
    var cal = GroupCost.forLoad(calibrated_policy, true);
    var under_pol = calibrated_policy;
    under_pol.resident.row_ms = 0.7;
    var under = GroupCost.forLoad(under_pol, true);

    cal.observePlain(8, 26.5);
    under.observePlain(8, 26.5);
    for (0..6) |_| {
        cal.observeVerify(8, 24, 47.0, 0.2, 2.6);
        under.observeVerify(8, 24, 47.0, 0.2, 2.6);
    }
    try t.expect(cal.cliff_ms < 7.0);
    try t.expect(under.cliff_ms > 10.0);
    try t.expect(cal.cliff_ms + 4.0 < under.cliff_ms);

    // predraftBatchProfitable accepts 65% acceptance batches and rejects <20% low-acceptance batches.
    const max_d: [8]usize = @splat(5);
    const priors_65: [8]f32 = @splat(0.65);
    const priors_15: [8]f32 = @splat(0.15);
    try t.expect(predraftBatchProfitable(&cal, 8, 64, &priors_65, &max_d, GroupSchedState.predraft_draft_margin));
    try t.expect(!predraftBatchProfitable(&cal, 8, 64, &priors_15, &max_d, GroupSchedState.predraft_draft_margin));
}
