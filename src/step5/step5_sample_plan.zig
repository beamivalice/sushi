//! Step-5 samples on the D97 narrow arena, backed by `sample_binding`.
const std = @import("std");
const api = @import("../tensor/api.zig");
const plan_host = @import("../tensor/plan/plan_host.zig");
const sample_arena = plan_host.sample_arena;
const sample_binding = @import("../tensor/plan/sample_binding.zig");
const step5_model = @import("step5_model.zig");
const fwd = @import("step5_forward.zig");

const Spec = struct {
    pub const Model = step5_model.Model;
    pub const Plans = @import("step5_plan.zig").Plans;
    pub const Rounds = @import("step5_drafter.zig").rounds;
    pub const max_verdict_rows: usize = 16;
    pub const probe_mix_err = error.Step5SampleProbeMix;
    pub const joined_samples = true;
    pub const token_cfg: sample_arena.TokenConfig = .{
        .probe_grammar_off = true,
        .flat_logits = false,
        .log_tag = "[step5-plan]",
    };

    pub fn vocabOf(m: *const Model) u32 {
        return m.config.vocab_size;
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
        const d = p.drafter orelse return null;
        if (p.joined < 4 or d.num_layers == 0) return null;
        return .{ .draft = d.num_layers, .verify_cap = @intCast(fwd.verify_rows_max), .logits_rows = m.logits_rows };
    }
};

const Binding = sample_binding.Bind(Spec);

pub const token_slots = Binding.token_slots;
pub const max_verdict_rows = Binding.max_verdict_rows;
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
pub const sampleRowsMax = Binding.sampleRowsMax;
pub const initCached = Binding.initCached;
pub const record = Binding.record;

test "step5 sample plan: sampleRowsMax covers solo verify_rows_max and grouped joined rows" {
    const testing = std.testing;
    const s = api.nonGpuStream();
    var m = step5_model.Model{
        .gpa = testing.allocator,
        .config = .{ .num_hidden_layers = 0, .sliding_window = 8, .vocab_size = 256, .hidden_size = 128 },
        .s = s,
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

    const dummy_drafter: @import("step5_mtp.zig").Drafter = .{ .gpa = testing.allocator, .num_layers = 3 };
    p.drafter = &dummy_drafter;
    try testing.expectEqual(@as(u8, 16), sampleRowsMax(&m, &p));

    // Grouped MTP verdicts widen up to NAX_ROWS_MAX (64) while solo mixes stay capped at max_verdict_rows (16).
    p.joined = 32;
    try testing.expectEqual(@as(u8, 32), sampleRowsMax(&m, &p));
    p.joined = 64;
    try testing.expectEqual(@as(u8, 64), sampleRowsMax(&m, &p));
    p.joined = 128;
    try testing.expectEqual(@as(u8, @intCast(Binding.max_group_verdict_rows)), sampleRowsMax(&m, &p));
    const st64: State = .{ .rows_max = 64 };
    const ms = try mixes(testing.allocator, &st64);
    defer testing.allocator.free(ms);
    for (ms) |mx| try testing.expect(mx.rows <= max_verdict_rows);

    p.joined = 0;
    m.logits_rows = fwd.verify_rows_max;
    try testing.expectEqual(@as(u8, @intCast(fwd.verify_rows_max)), sampleRowsMax(&m, &p));
}
