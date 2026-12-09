//! DeepSeek-V4.1's samples on the static arena (D97 Everywhere), backed by `sample_binding`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const sample_arena = plan.sample_arena;
const sample_binding = @import("../tensor/plan/sample_binding.zig");
const cfg_mod = @import("dsv41_config.zig");
const dsv41_model = @import("dsv41_model.zig");
const dsv41_dspark = @import("dsv41_dspark.zig");
const dsv41_plan = @import("dsv41_plan.zig");

const Spec = struct {
    pub const Model = dsv41_model.Model;
    pub const Plans = dsv41_plan.Plans;
    pub const Rounds = dsv41_dspark;
    pub const max_verdict_rows: usize = cfg_mod.ring_slack;
    pub const probe_mix_err = error.Dsv41SampleProbeMix;
    pub const token_cfg: sample_arena.TokenConfig = .{
        .probe_grammar_off = false,
        .flat_logits = false,
        .settle_bf16 = false,
        .log_tag = "[dsv41-plan]",
    };

    pub fn streamOf(m: *const Model) mlx.mlx_stream {
        return dsv41_model.stateStream(m);
    }

    pub fn vocabOf(m: *const Model) u32 {
        return m.cfg.vocab;
    }

    pub fn rowsMax(m: *const Model, p: *const Plans) u8 {
        return sample_arena.sampleRowsMax(m.dspark != null, dsv41_plan.verifyMax(m), p.joined, m.logits_rows, Binding.max_group_verdict_rows);
    }

    pub fn groupedVerdictSpec(m: *const Model, p: *const Plans) ?sample_binding.GroupedVerdictSpec {
        if (m.dspark == null or p.joined < 4 or m.cfg.dspark.block == 0) return null;
        return .{ .draft = m.cfg.dspark.block, .verify_cap = cfg_mod.ring_slack, .logits_rows = m.logits_rows };
    }
};

const Binding = sample_binding.Bind(Spec);

pub const token_slots = Binding.token_slots;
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
pub const initCached = Binding.initCached;
pub const record = Binding.record;

test "dsv41 sample plan: State.deinit clears planned flag and sampledDraws rejects zero rows" {
    var st: State = .{ .planned = true };
    st.deinit();
    try std.testing.expect(!st.planned);
    const dsv41_serving = @import("dsv41_serving.zig");
    try std.testing.expectError(error.SpecDecodeUnsupported, dsv41_serving.sampledDraws(.{}, mlx.mlx_array_new(), 0, mlx.engine.stream()));
}
