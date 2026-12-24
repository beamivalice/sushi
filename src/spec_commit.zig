//! Shared Rank 2 pure speculation commit, acceptance, prompt-lookup, round-cost observation,
//! and constrained-pending helpers. Re-exported from `src/spec/commit.zig`.
const std = @import("std");
const commit = @import("spec/commit.zig");
const decode_constraints = @import("text_chat.zig").decode_constraints;
const mtp_lookup = @import("mtp_lookup.zig");
const round_cost = @import("round_cost.zig");
const rp_mod = @import("text_chat.zig").reasoning_protocol;
const sampler = @import("sampler.zig");
const sched_policy = @import("sched_policy.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;

const Constraint = decode_constraints.Constraint;
const Tokenizer = tokenizer_mod.Tokenizer;

pub const StopPrefix = commit.StopPrefix;
pub const capAcceptedForBudget = commit.capAcceptedForBudget;
pub const stopPrefix = commit.stopPrefix;
pub const maxCtxExceeded = commit.maxCtxExceeded;
pub const acceptProb = commit.acceptProb;
pub const positionDraw = commit.positionDraw;
pub const positionDrawAt = commit.positionDrawAt;
pub const LookupLines = commit.LookupLines;
pub const ensureLookupIndex = commit.ensureLookupIndex;
pub const mtpRegimeWallMs = commit.mtpRegimeWallMs;
pub const specObserveRound = commit.specObserveRound;
pub const ConstraintPendingAction = commit.ConstraintPendingAction;
pub const judgeConstraintPending = commit.judgeConstraintPending;
pub const rowGrammarView = commit.rowGrammarView;
pub const advanceConstraintToken = commit.advanceConstraintToken;
pub const DRAFT_DRAW_SALT = commit.DRAFT_DRAW_SALT;
pub const ACCEPT_DRAW_SALT = commit.ACCEPT_DRAW_SALT;
pub const RESIDUAL_DRAW_SALT = commit.RESIDUAL_DRAW_SALT;
pub const BONUS_DRAW_SALT = commit.BONUS_DRAW_SALT;
pub const drawUniform = commit.drawUniform;
pub const stochasticSpecEligible = commit.stochasticSpecEligible;
pub const ProbEntry = commit.ProbEntry;
pub const FilteredRow = commit.FilteredRow;
pub const sampleResidualFromRows = commit.sampleResidualFromRows;
pub const sampleFromLogits = commit.sampleFromLogits;
pub const RejectionVerdict = commit.RejectionVerdict;
pub const rejectionSampleVerdict = commit.rejectionSampleVerdict;

const testing = std.testing;

test "spec_commit: capAcceptedForBudget, stopPrefix, maxCtxExceeded, and acceptProb" {
    try testing.expectEqual(@as(u32, 15), capAcceptedForBudget(15, 0, 400));
    try testing.expectEqual(@as(u32, 2), capAcceptedForBudget(15, 397, 400));
    try testing.expectEqual(@as(u32, 0), capAcceptedForBudget(15, 399, 400));
    try testing.expectEqual(@as(u32, 0), capAcceptedForBudget(15, 400, 400));

    const eos = [_]u32{ 2, 3 };
    const drafts = [_]u32{ 11, 2, 12 };
    const mid = stopPrefix(&drafts, 3, &eos);
    try testing.expectEqual(@as(u32, 1), mid.accepted);
    try testing.expectEqual(@as(?u32, 2), mid.stop);
    const none = stopPrefix(&drafts, 1, &eos);
    try testing.expectEqual(@as(u32, 1), none.accepted);
    try testing.expectEqual(@as(?u32, null), none.stop);

    try testing.expect(!maxCtxExceeded(0, 1_000_000));
    try testing.expect(!maxCtxExceeded(1024, 1024));
    try testing.expect(maxCtxExceeded(1024, 1025));

    try testing.expectApproxEqAbs(@as(f32, 1.0), acceptProb(0.8, 0.4), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.5), acceptProb(0.2, 0.4), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.0), acceptProb(0.1, 0.0), 1e-6);
}

test "spec_commit: positionDraw advances only on stochastic params and positionDrawAt offsets" {
    var counter: u64 = 5;
    const greedy = positionDraw(&counter, .{ .temperature = 0.0 });
    try testing.expectEqual(@as(u64, 0), greedy.draw);
    try testing.expectEqual(@as(u64, 5), counter);

    const d0 = positionDraw(&counter, .{ .temperature = 0.8 });
    const d1 = positionDraw(&counter, .{ .temperature = 0.8 });
    try testing.expectEqual(@as(u64, 5), d0.draw);
    try testing.expectEqual(@as(u64, 6), d1.draw);
    try testing.expectEqual(@as(u64, 7), counter);

    const at = positionDrawAt(10, .{ .temperature = 0.8 }, 3);
    try testing.expectEqual(@as(u64, 13), at.draw);
}

test "spec_commit: ensureLookupIndex indexes prompt once and incrementally appends generated tokens" {
    var tok = Tokenizer.initEmpty(testing.allocator);
    defer tok.deinit();
    var idx_slot: ?mtp_lookup.Index = null;
    defer if (idx_slot) |*idx| idx.deinit();
    var indexed: usize = 0;

    const prompt = [_]u32{ 10, 20, 30, 40, 50 };
    var gen = [_]u32{ 60, 70 };
    _ = try ensureLookupIndex(&idx_slot, &indexed, &tok, &prompt, gen[0..1], testing.allocator);
    try testing.expectEqual(@as(usize, 1), indexed);
    _ = try ensureLookupIndex(&idx_slot, &indexed, &tok, &prompt, &gen, testing.allocator);
    try testing.expectEqual(@as(usize, 2), indexed);
}

test "spec_commit: mtpRegimeWallMs and specObserveRound track epochs and width transitions" {
    var clock = sched_policy.EpochClock{};
    try testing.expectEqual(@as(f32, 7.5), mtpRegimeWallMs(&clock, 10_000_000, 1, 7.5));
    try testing.expectApproxEqAbs(@as(f32, 12.0), mtpRegimeWallMs(&clock, 22_000_000, 1, 7.5), 1e-4);
    try testing.expectEqual(@as(f32, 9.25), mtpRegimeWallMs(&clock, 30_000_000, 2, 9.25));

    var table = round_cost.Table{ .layout = .long };
    var prev1: ?u32 = null;
    var prev2: ?u32 = null;
    // First two rounds at width=3 are transitions (prev widths unknown); third folds cleanly.
    specObserveRound(&table, &prev1, &prev2, 1000, true, 3, 20.0, 2.0, true, false);
    specObserveRound(&table, &prev1, &prev2, 1000, true, 3, 20.0, 2.0, true, false);
    try testing.expectEqual(@as(u64, 0), table.folded);
    specObserveRound(&table, &prev1, &prev2, 1000, true, 3, 20.0, 2.0, true, false);
    try testing.expectEqual(@as(u64, 1), table.folded);
}

test "spec_commit: judgeConstraintPending distinguishes reasoning force_boundary, stop, and pad runs" {
    const eos = [_]u32{ 2, 9 };
    var proto = rp_mod.Protocol{ .closer_atomic = 9 };
    var c = Constraint{
        .grammar = undefined,
        .token_bytes = undefined,
        .mask_buf = &.{},
        .proto = &proto,
        .pstate = .{ .phase = .reasoning },
    };
    var pads: u32 = 0;

    // Premature non-closer EOS inside reasoning forces boundary without mutating pad count.
    try testing.expectEqual(ConstraintPendingAction.force_boundary, judgeConstraintPending(2, &eos, &pads, &c));
    // Atomic closer EOS commits inside reasoning.
    try testing.expectEqual(ConstraintPendingAction.commit, judgeConstraintPending(9, &eos, &pads, &c));
    // Three consecutive pad tokens inside reasoning force boundary on the third.
    try testing.expectEqual(ConstraintPendingAction.commit, judgeConstraintPending(0, &eos, &pads, &c));
    try testing.expectEqual(ConstraintPendingAction.commit, judgeConstraintPending(0, &eos, &pads, &c));
    try testing.expectEqual(@as(u32, 2), pads);
    try testing.expectEqual(ConstraintPendingAction.force_boundary, judgeConstraintPending(0, &eos, &pads, &c));

    // Outside reasoning, EOS or 3rd pad stops cleanly.
    c.pstate.phase = .json_body;
    try testing.expectEqual(ConstraintPendingAction.stop, judgeConstraintPending(2, &eos, &pads, &c));
    try testing.expectEqual(ConstraintPendingAction.stop, judgeConstraintPending(0, &eos, &pads, &c));
    try testing.expectEqual(ConstraintPendingAction.commit, judgeConstraintPending(42, &eos, &pads, &c));
    try testing.expectEqual(@as(u32, 0), pads);
}

test "spec_commit: stochasticSpecEligible gates greedy, seeded, degenerate filters, penalties, and grammar" {
    try testing.expect(stochasticSpecEligible(.{ .temperature = 0.8, .top_p = 0.95 }));
    try testing.expect(stochasticSpecEligible(.{ .temperature = 1.0, .top_k = 40, .top_p = 0.95, .min_p = 0.05 }));
    try testing.expect(!stochasticSpecEligible(.{ .temperature = 0.0 }));
    try testing.expect(!stochasticSpecEligible(.{ .temperature = 0.005 }));
    try testing.expect(!stochasticSpecEligible(.{ .temperature = std.math.nan(f32) }));
    try testing.expect(!stochasticSpecEligible(.{ .temperature = 0.8, .seed = 7 }));
    try testing.expect(!stochasticSpecEligible(.{ .temperature = 0.8, .top_k = 1 }));
    try testing.expect(!stochasticSpecEligible(.{ .temperature = 0.8, .top_p = 0.0 }));
    try testing.expect(!stochasticSpecEligible(.{ .temperature = 0.8, .min_p = 1.0 }));
    try testing.expect(!stochasticSpecEligible(.{ .temperature = 0.8, .repeat_penalty = 1.2 }));
    try testing.expect(!stochasticSpecEligible(.{ .temperature = 0.8, .presence_penalty = 0.3 }));
    var dummy_c: Constraint = undefined;
    try testing.expect(!stochasticSpecEligible(.{ .temperature = 0.8, .constraint = &dummy_c }));
    var dummy_cf: sampler.CallForce = undefined;
    try testing.expect(!stochasticSpecEligible(.{ .temperature = 0.8, .call_force = &dummy_cf }));
}

test "spec_commit: rejectionSampleVerdict recovers exact target marginal P across mismatched Q and filters" {
    const a = testing.allocator;
    const V: usize = 8;
    // Distinct target P and mismatched proposal Q (peaks on different tokens).
    const p_logits = [_]f32{ 2.1, 1.4, 0.9, 0.2, -0.4, -1.0, 1.8, -0.7 };
    const q_logits = [_]f32{ 0.5, 2.3, 1.6, -0.1, 0.8, -0.5, 0.3, 1.1 };
    const mask = [_]bool{ false, false, false, false, true, false, false, false };

    const cases = [_]struct {
        sampling: sampler.SamplingParams,
        suppress: ?[]const bool,
    }{
        .{ .sampling = .{ .temperature = 0.9, .top_p = 1.0, .top_k = 0, .min_p = 0.0 }, .suppress = null },
        .{ .sampling = .{ .temperature = 0.8, .top_p = 0.9, .top_k = 5, .min_p = 0.0 }, .suppress = null },
        .{ .sampling = .{ .temperature = 0.7, .top_p = 0.95, .top_k = 0, .min_p = 0.1 }, .suppress = &mask },
    };

    const trials: usize = 40_000;
    for (cases, 0..) |tc, ci| {
        var p_ref = try FilteredRow.init(a, &p_logits, tc.suppress, tc.sampling);
        defer p_ref.deinit(a);
        var q_ref = try FilteredRow.init(a, &q_logits, tc.suppress, tc.sampling);
        defer q_ref.deinit(a);

        // Build 2-row verify logits: row 0 = p_logits (verified), row 1 = p_logits (bonus, unused for position 0 marginal).
        const verify_buf = p_logits ++ p_logits;
        var counts: [V]usize = @splat(0);
        var accepted_n: usize = 0;

        for (0..trials) |t| {
            const root: u64 = 0x1000_0001 + @as(u64, ci) * 0x10000 + t;
            const d0 = try sampleFromLogits(a, &q_logits, tc.suppress, tc.sampling, root, 0);
            const v = try rejectionSampleVerdict(a, &verify_buf, &q_logits, &.{d0}, V, tc.sampling, tc.suppress, root, 0);
            const emitted = if (v.accepted == 1) d0 else v.pending;
            if (v.accepted == 1) accepted_n += 1;
            counts[emitted] += 1;
        }

        // Exact acceptance rate E[accept] = sum_x min(P(x), Q(x)) = 1 - TV(P, Q).
        var expected_acc: f64 = 0.0;
        var l1: f64 = 0.0;
        var chi2: f64 = 0.0;
        for (0..V) |id| {
            const p_i = p_ref.probOf(&p_logits, tc.suppress, @intCast(id));
            const q_i = q_ref.probOf(&q_logits, tc.suppress, @intCast(id));
            expected_acc += @min(p_i, q_i);
            const emp = @as(f64, @floatFromInt(counts[id])) / @as(f64, @floatFromInt(trials));
            if (p_i == 0.0) {
                try testing.expectEqual(@as(usize, 0), counts[id]);
            } else {
                const exp_cnt = p_i * @as(f64, @floatFromInt(trials));
                const diff = @as(f64, @floatFromInt(counts[id])) - exp_cnt;
                chi2 += (diff * diff) / exp_cnt;
            }
            l1 += @abs(emp - p_i);
        }
        const emp_acc = @as(f64, @floatFromInt(accepted_n)) / @as(f64, @floatFromInt(trials));
        try testing.expectApproxEqAbs(expected_acc, emp_acc, 0.015);
        try testing.expect(l1 < 0.025);
        // 7 degrees of freedom: chi2 < 35 has p > 1e-5, catches any systematic bias immediately.
        try testing.expect(chi2 < 35.0);
    }
}

test "spec_commit: Q == P accepts 100% of drafts and beats point-mass argmax acceptance" {
    const a = testing.allocator;
    const V: usize = 6;
    // Flat distribution where argmax has ~25% mass (< 100%).
    const logits = [_]f32{ 1.0, 0.9, 0.8, 0.7, 0.6, 0.5 };
    const bonus = [_]f32{ -10.0, -10.0, -10.0, 20.0, -10.0, -10.0 };
    const verify_buf = logits ++ logits ++ logits ++ bonus;
    const draft_buf = logits ++ logits ++ logits;
    const sampling: sampler.SamplingParams = .{ .temperature = 1.0, .top_p = 0.95 };

    var p_row = try FilteredRow.init(a, &logits, null, sampling);
    defer p_row.deinit(a);
    const p_argmax = p_row.probOf(&logits, null, 0);
    try testing.expect(p_argmax < 0.35);

    for (0..200) |t| {
        const root: u64 = 0x5555_0000 + t;
        var drafts: [3]u32 = undefined;
        for (0..3) |k| drafts[k] = try sampleFromLogits(a, &logits, null, sampling, root, k);
        const v = try rejectionSampleVerdict(a, &verify_buf, &draft_buf, &drafts, V, sampling, null, root, 0);
        // Exact Q == P accepts all 3 drafts and draws bonus token 3 from P_{rows-1}.
        try testing.expectEqual(@as(u32, 3), v.accepted);
        try testing.expectEqual(@as(u32, 3), v.pending);
    }
}

test "spec_commit: rejectionSampleVerdict handles q==0, p==0, top_k/top_p/min_p truncation, and point-mass suffix" {
    const a = testing.allocator;
    const V: usize = 6;
    const sampling: sampler.SamplingParams = .{ .temperature = 1.0, .top_k = 2 };

    // Target keeps only {0, 1}; draft keeps only {2, 3}.
    const p_row0 = [_]f32{ 5.0, 4.0, 0.0, 0.0, -5.0, -5.0 };
    const q_row0 = [_]f32{ 0.0, 0.0, 5.0, 4.0, -5.0, -5.0 };
    const bonus_row = [_]f32{ -10.0, -10.0, -10.0, -10.0, 10.0, -10.0 };
    const verify2 = p_row0 ++ bonus_row;

    // 1. p(d) == 0 with q(d) > 0: NEVER accepts; correction must be in target support {0, 1}.
    for (0..64) |t| {
        const v = try rejectionSampleVerdict(a, &verify2, &q_row0, &.{2}, V, sampling, null, 0x9000 + t, 0);
        try testing.expectEqual(@as(u32, 0), v.accepted);
        try testing.expect(v.pending == 0 or v.pending == 1);
    }

    // 2. q(d) == 0 with p(d) > 0: ALWAYS accepts (min(1, p/0) = 1), draws bonus token 4.
    for (0..32) |t| {
        const v = try rejectionSampleVerdict(a, &verify2, &q_row0, &.{0}, V, sampling, null, 0xA000 + t, 0);
        try testing.expectEqual(@as(u32, 1), v.accepted);
        try testing.expectEqual(@as(u32, 4), v.pending);
    }

    // 3. Both p(d) == 0 and q(d) == 0 (token 5 outside both top_k=2 supports): NEVER accepts!
    for (0..32) |t| {
        const v = try rejectionSampleVerdict(a, &verify2, &q_row0, &.{5}, V, sampling, null, 0xB000 + t, 0);
        try testing.expectEqual(@as(u32, 0), v.accepted);
        try testing.expect(v.pending == 0 or v.pending == 1);
    }

    // 4. Mixed stochastic prefix (row 0 has Q) + point-mass suffix (row 1 has no Q, e.g. copy extension).
    const p_row1 = [_]f32{ -10.0, -10.0, 10.0, -10.0, -10.0, -10.0 };
    const verify3 = p_row0 ++ p_row1 ++ bonus_row;
    const v_mix = try rejectionSampleVerdict(a, &verify3, &p_row0, &.{ 0, 2 }, V, sampling, null, 0xC000, 0);
    try testing.expectEqual(@as(u32, 2), v_mix.accepted);
    try testing.expectEqual(@as(u32, 4), v_mix.pending);

    // Point-mass suffix mismatch rejects at position 1 and emits target's token 2.
    const v_mix_rej = try rejectionSampleVerdict(a, &verify3, &p_row0, &.{ 0, 1 }, V, sampling, null, 0xC001, 0);
    try testing.expectEqual(@as(u32, 1), v_mix_rej.accepted);
    try testing.expectEqual(@as(u32, 2), v_mix_rej.pending);

    // 5. Shortlist path vs full-sort fallback produce identical probabilities on wide vocab (> inline_cap).
    const wide_v: usize = 2048;
    const wide_logits = try a.alloc(f32, wide_v);
    defer a.free(wide_logits);
    for (wide_logits, 0..) |*x, i| {
        x.* = if (i < 20) 20.0 - @as(f32, @floatFromInt(i)) * 0.4 else -5.0 + @as(f32, @floatFromInt(i % 7)) * 0.1;
    }
    const wide_sp: sampler.SamplingParams = .{ .temperature = 0.8, .top_p = 0.95, .min_p = 0.02 };
    var via_init = try FilteredRow.init(a, wide_logits, null, wide_sp);
    defer via_init.deinit(a);
    const inv_t = 1.0 / wide_sp.temperature;
    var via_full = try FilteredRow.buildFullSorted(a, wide_logits, null, wide_sp, inv_t, 20.0 * inv_t, false, true, true);
    defer via_full.deinit(a);
    try testing.expectEqual(via_full.entries().len, via_init.entries().len);
    for (via_full.entries(), via_init.entries()) |e_full, e_init| {
        try testing.expectEqual(e_full.id, e_init.id);
        try testing.expectApproxEqAbs(e_full.prob, e_init.prob, 1e-6);
    }

    // 6. Signed-zero parity with GPU `sushi_float_key`: -0.0 and +0.0 tie-break by ascending token id.
    const signed_zeros = [_]f32{ -0.0, 0.0, -5.0, -5.0 };
    const sz_sp: sampler.SamplingParams = .{ .temperature = 1.0, .top_k = 1 };
    var sz_short = try FilteredRow.init(a, &signed_zeros, null, sz_sp);
    defer sz_short.deinit(a);
    try testing.expectEqual(@as(usize, 1), sz_short.entries().len);
    try testing.expectEqual(@as(u32, 0), sz_short.entries()[0].id);
    var sz_full = try FilteredRow.buildFullSorted(a, &signed_zeros, null, sz_sp, 1.0, 0.0, true, false, false);
    defer sz_full.deinit(a);
    try testing.expectEqual(@as(usize, 1), sz_full.entries().len);
    try testing.expectEqual(@as(u32, 0), sz_full.entries()[0].id);
}

test "sampler draw rejectionVerdict: Q == P accepts 100%, p==0/q==0/point-mass/bonus match exact rules, and mismatched Q recovers P on GPU" {
    const mlx = @import("tensor.zig");
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const sampler_draw = @import("sampler_draw.zig");
    const random = @import("tensor/random.zig");
    const expectError = @import("test_expect.zig").expectError;
    const a = testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("tensor_helpers_test.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    {
        const V: usize = 8;
        const flat = [_]f32{ 1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5 };
        const bonus = [_]f32{ -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, 10.0 };
        const v_data = flat ++ flat ++ flat ++ bonus;
        const d_data = flat ++ flat ++ flat;
        const v_arr = try mlx.newData(&v_data, &[_]c_int{ 4, V }, .float32);
        defer _ = mlx.mlx_array_free(v_arr);
        const d_arr = try mlx.newData(&d_data, &[_]c_int{ 3, V }, .float32);
        defer _ = mlx.mlx_array_free(d_arr);

        const inf_keys = [_][6]u32{ .{ 1, 2, 3, 4, 5, 6 }, .{ 1, 2, 3, 4, 5, 6 }, .{ 1, 2, 3, 4, 5, 6 }, .{ 1, 2, 3, 4, 5, 6 } };
        try expectError(error.SamplerDrawUnsupported, sampler_draw.rejectionVerdict(v_arr, d_arr, &.{ 0, 0, 0, 0 }, 3, std.math.inf(f32), 1.0, 0, 0, &inf_keys, s));

        for (0..32) |t| {
            const root: u64 = 0x7777_0000 + t;
            var d_ids = [_]u32{ 0, 0, 0, 0 };
            for (0..3) |k| d_ids[k] = try sampleFromLogits(a, &flat, null, .{ .temperature = 1.0, .top_p = 0.95 }, root, k);
            var keys: [4][6]u32 = undefined;
            for (0..4) |r| {
                const ak = random.drawKey(root ^ ACCEPT_DRAW_SALT, r);
                const rk = random.drawKey(root ^ RESIDUAL_DRAW_SALT, r);
                const bk = random.drawKey(root ^ BONUS_DRAW_SALT, r);
                keys[r] = .{ ak[0], ak[1], rk[0], rk[1], bk[0], bk[1] };
            }
            const out_arr = try sampler_draw.rejectionVerdict(v_arr, d_arr, &d_ids, 3, 1.0, 0.95, 0, 0, &keys, s);
            defer _ = mlx.mlx_array_free(out_arr);
            try mlx.check(mlx.mlx_array_eval(out_arr));
            const res = try mlx.hostResult(u32, out_arr, null);
            for (0..3) |k| {
                try testing.expectEqual(@as(u32, 1), res[k * 2]);
                try testing.expectEqual(d_ids[k], res[k * 2 + 1]);
            }
            try testing.expectEqual(@as(u32, 0), res[6]);
            try testing.expectEqual(@as(u32, 7), res[7]);
        }
    }

    {
        const V: usize = 6;
        const p_row0 = [_]f32{ 5.0, 4.0, 0.0, 0.0, -5.0, -5.0 };
        const q_row0 = [_]f32{ 0.0, 0.0, 5.0, 4.0, -5.0, -5.0 };
        const p_row1 = [_]f32{ -10.0, -10.0, 10.0, -10.0, -10.0, -10.0 };
        const bonus_row = [_]f32{ -10.0, -10.0, -10.0, -10.0, 10.0, -10.0 };
        const v3 = p_row0 ++ p_row1 ++ bonus_row;
        const v_arr = try mlx.newData(&v3, &[_]c_int{ 3, V }, .float32);
        defer _ = mlx.mlx_array_free(v_arr);
        const d_arr = try mlx.newData(&q_row0, &[_]c_int{ 1, V }, .float32);
        defer _ = mlx.mlx_array_free(d_arr);

        var keys: [3][6]u32 = undefined;
        for (0..3) |r| {
            const ak = random.drawKey(0xBEEF ^ ACCEPT_DRAW_SALT, r);
            const rk = random.drawKey(0xBEEF ^ RESIDUAL_DRAW_SALT, r);
            const bk = random.drawKey(0xBEEF ^ BONUS_DRAW_SALT, r);
            keys[r] = .{ ak[0], ak[1], rk[0], rk[1], bk[0], bk[1] };
        }
        {
            const out_arr = try sampler_draw.rejectionVerdict(v_arr, d_arr, &.{ 2, 2, 0 }, 1, 1.0, 1.0, 2, 0, &keys, s);
            defer _ = mlx.mlx_array_free(out_arr);
            try mlx.check(mlx.mlx_array_eval(out_arr));
            const res = try mlx.hostResult(u32, out_arr, null);
            try testing.expectEqual(@as(u32, 0), res[0]);
            try testing.expect(res[1] == 0 or res[1] == 1);
            try testing.expectEqual(@as(u32, 1), res[2]);
            try testing.expectEqual(@as(u32, 2), res[3]);
            try testing.expectEqual(@as(u32, 0), res[4]);
            try testing.expectEqual(@as(u32, 4), res[5]);
        }
        {
            const out_arr = try sampler_draw.rejectionVerdict(v_arr, d_arr, &.{ 0, 1, 0 }, 1, 1.0, 1.0, 2, 0, &keys, s);
            defer _ = mlx.mlx_array_free(out_arr);
            try mlx.check(mlx.mlx_array_eval(out_arr));
            const res = try mlx.hostResult(u32, out_arr, null);
            try testing.expectEqual(@as(u32, 1), res[0]);
            try testing.expectEqual(@as(u32, 0), res[1]);
            try testing.expectEqual(@as(u32, 0), res[2]);
            try testing.expectEqual(@as(u32, 2), res[3]);
        }
    }

    {
        const V: usize = 8;
        const p_logits = [_]f32{ 2.1, 1.4, 0.9, 0.2, -std.math.inf(f32), -1.0, 1.8, -0.7 };
        const q_logits = [_]f32{ 0.5, 2.3, 1.6, -0.1, -std.math.inf(f32), -0.5, 0.3, 1.1 };
        const batch_n: usize = 15;
        const rounds: usize = 800;
        const v_batch = try a.alloc(f32, (batch_n + 1) * V);
        defer a.free(v_batch);
        const d_batch = try a.alloc(f32, batch_n * V);
        defer a.free(d_batch);
        for (0..batch_n + 1) |r| @memcpy(v_batch[r * V .. (r + 1) * V], &p_logits);
        for (0..batch_n) |r| @memcpy(d_batch[r * V .. (r + 1) * V], &q_logits);
        const v_arr = try mlx.newData(v_batch.ptr, &[_]c_int{ batch_n + 1, V }, .float32);
        defer _ = mlx.mlx_array_free(v_arr);
        const d_arr = try mlx.newData(d_batch.ptr, &[_]c_int{ batch_n, V }, .float32);
        defer _ = mlx.mlx_array_free(d_arr);

        const cases = [_]struct { temp: f32, top_p: f32, top_k: u32, min_p: f32 }{
            .{ .temp = 0.9, .top_p = 1.0, .top_k = 0, .min_p = 0.0 },
            .{ .temp = 0.8, .top_p = 0.9, .top_k = 5, .min_p = 0.0 },
            .{ .temp = 0.7, .top_p = 0.95, .top_k = 0, .min_p = 0.1 },
        };
        for (cases, 0..) |tc, ci| {
            const sp = sampler.SamplingParams{ .temperature = tc.temp, .top_p = tc.top_p, .top_k = tc.top_k, .min_p = tc.min_p };
            var p_ref = try FilteredRow.init(a, &p_logits, null, sp);
            defer p_ref.deinit(a);
            var q_ref = try FilteredRow.init(a, &q_logits, null, sp);
            defer q_ref.deinit(a);

            var counts: [V]usize = @splat(0);
            var accepted_n: usize = 0;
            var d_ids: [batch_n + 1]u32 = @splat(0);
            var keys: [batch_n + 1][6]u32 = undefined;
            for (0..rounds) |ri| {
                for (0..batch_n) |r| {
                    const trial_root: u64 = 0x3000_0001 + @as(u64, ci) * 0x100_000 + @as(u64, ri) * batch_n + r;
                    d_ids[r] = try sampleFromLogits(a, &q_logits, null, sp, trial_root, 0);
                    const ak = random.drawKey(trial_root ^ ACCEPT_DRAW_SALT, 0);
                    const rk = random.drawKey(trial_root ^ RESIDUAL_DRAW_SALT, 0);
                    const bk = random.drawKey(trial_root ^ BONUS_DRAW_SALT, 0);
                    keys[r] = .{ ak[0], ak[1], rk[0], rk[1], bk[0], bk[1] };
                }
                keys[batch_n] = .{ 1, 2, 3, 4, 5, 6 };
                const out_arr = try sampler_draw.rejectionVerdict(v_arr, d_arr, &d_ids, batch_n, tc.temp, tc.top_p, tc.top_k, tc.min_p, &keys, s);
                defer _ = mlx.mlx_array_free(out_arr);
                try mlx.check(mlx.mlx_array_eval(out_arr));
                const res = try mlx.hostResult(u32, out_arr, null);
                for (0..batch_n) |r| {
                    if (res[r * 2] != 0) accepted_n += 1;
                    counts[res[r * 2 + 1]] += 1;
                }
            }
            const total_trials: f64 = @floatFromInt(rounds * batch_n);
            var expected_acc: f64 = 0.0;
            var l1: f64 = 0.0;
            for (0..V) |id| {
                const p_i = p_ref.probOf(&p_logits, null, @intCast(id));
                const q_i = q_ref.probOf(&q_logits, null, @intCast(id));
                expected_acc += @min(p_i, q_i);
                const emp = @as(f64, @floatFromInt(counts[id])) / total_trials;
                if (p_i == 0.0) try testing.expectEqual(@as(usize, 0), counts[id]);
                l1 += @abs(emp - p_i);
            }
            const emp_acc = @as(f64, @floatFromInt(accepted_n)) / total_trials;
            try testing.expectApproxEqAbs(expected_acc, emp_acc, 0.02);
            try testing.expect(l1 < 0.035);
        }
    }
}
