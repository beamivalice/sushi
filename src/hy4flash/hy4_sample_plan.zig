//! Hy4.1-Flash's samples on the arena (D97 everywhere), backed by `sample_binding`.
const sample_arena = @import("../tensor/plan/plan_host.zig").sample_arena;
const sample_binding = @import("../tensor/plan/sample_binding.zig");
const hy4_model = @import("hy4_model.zig");
const fwd = @import("hy4_forward_call.zig").fwd;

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
        const solo_verify = @max(@as(usize, @intCast(fwd.verify_rows_max)), @as(usize, m.verify_rows_cap));
        return sample_arena.sampleRowsMax(
            p.drafter != null,
            @min(solo_verify, Spec.max_verdict_rows),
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
