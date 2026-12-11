//! Hy4-Flash's samples on the arena (D97 everywhere), backed by `sample_binding`.
const std = @import("std");
const api = @import("../tensor/api.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const sample_arena = plan.sample_arena;
const sample_binding = @import("../tensor/plan/sample_binding.zig");
const hy4_model = @import("hy4_model.zig");
const fwd = @import("hy4_forward.zig");

const Spec = struct {
    pub const Model = hy4_model.Model;
    pub const Plans = @import("hy4_plan.zig").Plans;
    pub const Rounds = @import("hy4_drafter.zig").rounds;
    pub const max_verdict_rows: usize = @import("hy4_drafter.zig").max_rows;
    pub const probe_mix_err = error.Hy4SampleProbeMix;
    pub const joined_samples = true;
    pub const token_cfg: sample_arena.TokenConfig = .{
        .probe_grammar_off = true,
        .flat_logits = false,
        .log_tag = "[plan]",
    };

    pub fn vocabOf(m: *const Model) u32 {
        return m.config.vocab;
    }

    pub fn rowsMax(m: *const Model, p: *const Plans) u8 {
        return sample_arena.sampleRowsMax(
            p.drafter != null,
            @min(@as(usize, @intCast(fwd.verify_rows_max)), Spec.max_verdict_rows),
            p.joined,
            m.logits_rows,
            Binding.max_group_verdict_rows,
        );
    }

    pub fn groupedVerdictSpec(m: *const Model, p: *const Plans) ?sample_binding.GroupedVerdictSpec {
        if (p.drafter == null or p.joined < 4 or m.config.dfly.draft == 0) return null;
        return .{ .draft = m.config.dfly.draft, .verify_cap = @intCast(fwd.verify_rows_max), .logits_rows = m.logits_rows };
    }
};

const Binding = sample_binding.Bind(Spec);

pub const token_slots = Binding.token_slots;
pub const max_verdict_rows = Binding.max_verdict_rows;
pub const max_group_verdict_rows = Binding.max_group_verdict_rows;
pub const State = Binding.State;
pub const Masks = Binding.Masks;
pub const Probe = Binding.Probe;
pub const Inputs = Binding.Inputs;
pub const Drawn = Binding.Drawn;
pub const begin = Binding.begin;
pub const end = Binding.end;
pub const fail = Binding.fail;
pub const token = Binding.token;
pub const forced = Binding.forced;
pub const mixes = Binding.mixes;
pub const makeInputs = Binding.makeInputs;
pub const draw = Binding.draw;
pub const makeTokens = Binding.makeTokens;
pub const sampleRowsMax = Binding.sampleRowsMax;
pub const initCached = Binding.initCached;
pub const record = Binding.record;

test "hy4 sample plan: sampleRowsMax covers grouped joined rows without clamping to verify_rows_max and fillAscendingCuts fits cap" {
    const testing = std.testing;
    const s = api.stream();
    var m = hy4_model.Model{
        .gpa = testing.allocator,
        .config = .{ .layers = 0, .window = 4 },
        .s = s,
        .embed = api.empty(),
        .lm_head = api.empty(),
        .final_norm = api.empty(),
        .head_mix = .{ .fn_ = api.empty(), .base = api.empty(), .scale = api.empty() },
        .logits_rows = 16,
    };
    var p = Spec.Plans{
        .gpa = testing.allocator,
        .reach = 64,
        .joined = 16,
        .kv = .engine_default,
        .drafter = null,
    };
    try testing.expectEqual(@as(u8, 0), sampleRowsMax(&m, &p));

    const dummy_drafter: @import("hy4_dfly.zig").Drafter = undefined;
    p.drafter = &dummy_drafter;
    try testing.expectEqual(@as(u8, 16), sampleRowsMax(&m, &p));

    // Grouped DFly2 verdicts widen up to NAX_ROWS_MAX (64) while solo `mixes` stays capped at `max_verdict_rows` (16).
    p.joined = 32;
    try testing.expectEqual(@as(u8, 32), sampleRowsMax(&m, &p));
    p.joined = 64;
    try testing.expectEqual(@as(u8, 64), sampleRowsMax(&m, &p));
    p.joined = 128;
    try testing.expectEqual(@as(u8, @intCast(max_group_verdict_rows)), sampleRowsMax(&m, &p));
    var st_64: State = .{ .rows_max = 64, .planned = true };
    const solo_mixes = try mixes(testing.allocator, &st_64);
    defer testing.allocator.free(solo_mixes);
    for (solo_mixes) |mx| try testing.expect(mx.rows <= max_verdict_rows);

    p.joined = 0;
    m.logits_rows = fwd.verify_rows_max;
    try testing.expectEqual(@as(u8, @intCast(fwd.verify_rows_max)), sampleRowsMax(&m, &p));

    var cuts: [max_group_verdict_rows]usize = undefined;
    const n = sample_arena.fillAscendingCuts(16, 8, &cuts);
    try testing.expectEqualSlices(usize, &.{ 2, 3, 4, 5 }, cuts[0..n]);
    const n32 = sample_arena.fillAscendingCuts(32, 6, &cuts);
    try testing.expectEqualSlices(usize, &.{ 2, 3, 4, 5, 6 }, cuts[0..n32]);
}

test "hy4 sample plan: recordJoinedSamples clamps rows to logits_rows and skips sub-2-row inputs" {
    const testing = std.testing;
    try api.requireGpu();
    const s = api.stream();
    const eng_was = api.engine.enabled;
    api.engine.enable();
    defer @import("../test_support.zig").restoreEngine(eng_was);
    const scope = api.enter(s);
    defer scope.end();

    const vocab: c_int = 64;
    const logits_rows: c_int = 8;
    const logits_blk = try api.zeros(&[_]c_int{ logits_rows, vocab }, .float32);
    defer api.free(logits_blk);

    var empty_need: plan.region.Need = .{};
    try sample_arena.recordJoinedSamples("[plan]", logits_blk, @intCast(vocab), s, testing.allocator, &empty_need, plan.region.default_alignment, plan.region.test_guard, 0, logits_rows, 16, 16, .{});
    try sample_arena.recordJoinedSamples("[plan]", logits_blk, @intCast(vocab), s, testing.allocator, &empty_need, plan.region.default_alignment, plan.region.test_guard, 16, 0, 16, 16, .{});
    try sample_arena.recordJoinedSamples("[plan]", logits_blk, @intCast(vocab), s, testing.allocator, &empty_need, plan.region.default_alignment, plan.region.test_guard, 16, logits_rows, 16, 1, .{});
    try testing.expectEqual(@as(u64, 0), empty_need.scratch);

    var narrow_need: plan.region.Need = .{};
    try sample_arena.recordJoinedSamples(
        "[plan]",
        logits_blk,
        @intCast(vocab),
        s,
        testing.allocator,
        &narrow_need,
        plan.region.default_alignment,
        plan.region.test_guard,
        16,
        logits_rows,
        16,
        16,
        .{},
    );
    try testing.expect(narrow_need.scratch > 0);
}
