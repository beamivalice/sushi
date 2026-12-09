//! Shared Rank 2 pure speculation commit, acceptance, prompt-lookup, round-cost observation,
//! and constrained-pending helpers. Re-exported from `src/spec/commit.zig`.
const std = @import("std");
const commit = @import("spec/commit.zig");
const decode_constraints = @import("text/decode_constraints.zig");
const mtp_lookup = @import("mtp_lookup.zig");
const round_cost = @import("round_cost.zig");
const rp_mod = @import("reasoning_protocol.zig");
const sched_policy = @import("sched_policy.zig");
const tokenizer_mod = @import("text/tokenizer.zig");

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
