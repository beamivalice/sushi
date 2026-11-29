//! DeepSeek-V4.1's samples on the static arena (D97 Everywhere), backed by `sample_arena`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const sample_arena = plan.sample_arena;
const sampler = @import("../sampler.zig");
const cfg_mod = @import("dsv41_config.zig");
const dsv41_model = @import("dsv41_model.zig");
const dsv41_dspark = @import("dsv41_dspark.zig");
const dsv41_plan = @import("dsv41_plan.zig");

const Plans = dsv41_plan.Plans;
const Model = dsv41_model.Model;
const Mix = sampler.Mix;
const Arr = mlx.mlx_array;

pub const token_slots = sample_arena.token_slots;
pub const State = sample_arena.State;
pub const Masks = sample_arena.Masks;
pub const Probe = sample_arena.Probe;
pub const Inputs = sample_arena.Inputs(cfg_mod.ring_slack);

const token_cfg: sample_arena.TokenConfig = .{
    .probe_grammar_off = false,
    .flat_logits = false,
    .settle_bf16 = false,
    .log_tag = "[dsv41-plan]",
};

pub fn begin(m: *Model, mix: Mix) !bool {
    const p = m.plans orelse return false;
    return sample_arena.begin(&p.sample, &p.host, dsv41_model.stateStream(m), mix);
}

pub fn end(m: *Model) !void {
    try sample_arena.end(&m.plans.?.sample);
}

pub fn fail(m: *Model) void {
    sample_arena.fail(&m.plans.?.sample);
}

pub fn token(m: *Model, lazy: Arr) !Arr {
    return sample_arena.token(&m.plans.?.sample, dsv41_model.stateStream(m), lazy);
}

pub fn forced(m: *Model, id: u32) !?Arr {
    const p = m.plans orelse return null;
    return sample_arena.forced(&p.sample, dsv41_model.stateStream(m), id);
}

pub fn mixes(gpa: std.mem.Allocator, st: *const State) ![]Mix {
    return sample_arena.mixes(gpa, st);
}

pub fn makeInputs(m: *Model, st: *const State, gpa: std.mem.Allocator, probe: Probe) !Inputs {
    return sample_arena.makeInputs(
        cfg_mod.ring_slack,
        token_cfg.flat_logits,
        m.logits_fixed[0].?,
        m.cfg.vocab,
        dsv41_model.stateStream(m),
        st,
        gpa,
        probe,
    );
}

pub const Drawn = union(enum) {
    step: Arr,
    sync: sampler.SampleResult,
    verdict: Verdict,

    pub fn deinit(d: Drawn) void {
        switch (d) {
            .step => |a| _ = mlx.mlx_array_free(a),
            .sync, .verdict => {},
        }
    }
};

const Verdict = dsv41_dspark.Verdict;

pub fn draw(m: *Model, st: *State, in: *const Inputs, mix: Mix) !Drawn {
    const s = dsv41_model.stateStream(m);
    switch (mix.entry) {
        .step => {
            const step: sampler.Step = .{
                .logits = in.logits,
                .sampling = in.sampling,
                .generated = in.generated,
                .grammar = if (in.masks) |b| b else null,
            };
            if (!std.meta.eql(step.mix(), mix)) return error.Dsv41SampleProbeMix;
            return .{ .step = try sample_arena.kept(st, s, try sampler.sampleStep(std.heap.page_allocator, step, s)) };
        },
        .sync => {
            if (!std.meta.eql(sampler.syncMix(in.sampling, in.generated), mix)) return error.Dsv41SampleProbeMix;
            return .{ .sync = try sampler.sampleToken(in.logits, in.sampling, in.generated, s) };
        },
        .verdict => {
            const v: dsv41_dspark.VerdictIn = .{
                .logits = in.logits,
                .ids = in.ids[0..mix.rows],
                .sampling = in.sampling,
                .committed = if (mix.repeat or mix.additive) in.generated else null,
                .masks = if (in.masks) |b| b else null,
                .streams = .{ .ops = s, .greedy = s, .draws = s },
            };
            if (!std.meta.eql(v.mix(), mix)) return error.Dsv41SampleProbeMix;
            return .{ .verdict = try dsv41_dspark.verdictOf(v) };
        },
    }
}

pub fn makeTokens(m: *Model, st: *State) !void {
    try sample_arena.makeTokens(st, dsv41_model.stateStream(m));
}

/// Initializes sample state (logits blocks, sampler draw kernels, fixed token ring) without dry probes
/// when a verified cached plan envelope supplies `p.narrow`.
pub fn initCached(m: *Model, p: *Plans, masks: Masks) !void {
    const rows_max: u8 = if (m.dspark != null) @intCast(@min(@as(usize, m.cfg.dspark.block) + 1, cfg_mod.ring_slack)) else 0;
    if (m.logits_fixed[0] == null) try m.makeLogitsBlocks();
    try sample_arena.initState(token_cfg, &p.sample, m.cfg.vocab, dsv41_model.stateStream(m), masks, rows_max);
}

/// Measures worst-case D97 sample demand and folds it into `p.narrow`.
pub fn record(m: *Model, p: *Plans, masks: Masks) !void {
    const rows_max: u8 = if (m.dspark != null) @intCast(@min(@as(usize, m.cfg.dspark.block) + 1, cfg_mod.ring_slack)) else 0;
    if (m.logits_fixed[0] == null) try m.makeLogitsBlocks();
    try sample_arena.recordEnvelopes(
        cfg_mod.ring_slack,
        token_cfg,
        &p.sample,
        &p.narrow,
        p.alignment,
        p.guard,
        m.logits_fixed[0].?,
        m.cfg.vocab,
        dsv41_model.stateStream(m),
        p.gpa,
        masks,
        rows_max,
        m,
        draw,
    );
}

test "dsv41 sample plan: State.deinit clears planned flag and sampledDraws rejects zero rows" {
    var st: State = .{ .planned = true };
    st.deinit();
    try std.testing.expect(!st.planned);
    const dsv41_serving = @import("dsv41_serving.zig");
    try std.testing.expectError(error.SpecDecodeUnsupported, dsv41_serving.sampledDraws(.{}, mlx.mlx_array_new(), 0, mlx.engine.stream()));
}
