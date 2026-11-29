//! Hy4-Flash's samples on the arena (D97 everywhere), backed by `sample_arena`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const sample_arena = plan.sample_arena;
const sampler = @import("../sampler.zig");
const hy4_model = @import("hy4_model.zig");
const fwd = @import("hy4_forward.zig");
const Plans = @import("hy4_plan.zig").Plans;
const Model = hy4_model.Model;
const Mix = sampler.Mix;
const Arr = mlx.mlx_array;

pub const token_slots = sample_arena.token_slots;
pub const State = sample_arena.State;
pub const Masks = sample_arena.Masks;
pub const Probe = sample_arena.Probe;
pub const Inputs = sample_arena.Inputs(@intCast(fwd.verify_rows_max));

const token_cfg: sample_arena.TokenConfig = .{
    .probe_grammar_off = true,
    .flat_logits = false,
    .log_tag = "[plan]",
};

/// A served draw of `mix` begins: a narrow execution on the arena where the load planned it (`true`), or `false` on a
/// load without planned samples. Verdicts wider than a verify block run on the pool past the seal (`State.wide`).
pub fn begin(m: *Model, mix: Mix) !bool {
    const p = m.plans orelse return false;
    return sample_arena.begin(&p.sample, &p.host, m.s, mix);
}

/// Ends the active sample execution.
pub fn end(m: *Model) !void {
    try sample_arena.end(&m.plans.?.sample);
}

/// Aborts the active sample execution on error.
pub fn fail(m: *Model) void {
    sample_arena.fail(&m.plans.?.sample);
}

/// A step's token `lazy` (owned) kept past its execution, which ends: written into the token block of this turn, the
/// caller handed a view of it in `lazy`'s shape.
pub fn token(m: *Model, lazy: Arr) !Arr {
    return sample_arena.token(&m.plans.?.sample, m.s, lazy);
}

/// A forced call's token `id` kept as a draw's is (D36): null on a load that plans no samples.
pub fn forced(m: *Model, id: u32) !?Arr {
    const p = m.plans orelse return null;
    return sample_arena.forced(&p.sample, m.s, id);
}

/// Mixes used to envelope sample demand (`hy4_sample_plan.record`) and verified by tests.
pub fn mixes(gpa: std.mem.Allocator, st: *const State) ![]Mix {
    return sample_arena.mixes(gpa, st);
}

pub fn makeInputs(m: *Model, st: *const State, gpa: std.mem.Allocator, probe: Probe) !Inputs {
    return sample_arena.makeInputs(
        @intCast(fwd.verify_rows_max),
        token_cfg.flat_logits,
        m.logits_fixed[0].?,
        m.config.vocab,
        m.s,
        st,
        gpa,
        probe,
    );
}

/// What a draw hands back: a step's token (a view of its block), a serial draw's token, or a verdict.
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

const Verdict = @import("hy4_drafter.zig").rounds.Verdict;

/// A draw of `mix` over `in`, as a served draw of its mix runs it.
pub fn draw(m: *Model, st: *State, in: *const Inputs, mix: Mix) !Drawn {
    const s = m.s;
    switch (mix.entry) {
        .step => {
            const step: sampler.Step = .{ .logits = in.logits, .sampling = in.sampling, .generated = in.generated, .grammar = if (in.masks) |b| b else null };
            if (!std.meta.eql(step.mix(), mix)) return error.Hy4SampleProbeMix;
            return .{ .step = try sample_arena.kept(st, s, try sampler.sampleStep(std.heap.page_allocator, step, s)) };
        },
        .sync => {
            if (!std.meta.eql(sampler.syncMix(in.sampling, in.generated), mix)) return error.Hy4SampleProbeMix;
            return .{ .sync = try sampler.sampleToken(in.logits, in.sampling, in.generated, s) };
        },
        .verdict => {
            const rounds = @import("hy4_drafter.zig").rounds;
            const v: rounds.VerdictIn = .{ .logits = in.logits, .ids = in.ids[0..mix.rows], .sampling = in.sampling, .committed = if (mix.repeat or mix.additive) in.generated else null, .masks = if (in.masks) |b| b else null, .streams = .{ .ops = s, .greedy = s, .draws = s } };
            if (!std.meta.eql(v.mix(), mix)) return error.Hy4SampleProbeMix;
            return .{ .verdict = try rounds.verdictOf(v) };
        },
    }
}

pub fn makeTokens(m: *Model, st: *State) !void {
    try sample_arena.makeTokens(st, m.s);
}

/// Initializes sample state (settling sampler draw kernels and allocating the fixed token ring) without dry probes
/// when a verified cached plan envelope supplies `p.narrow`.
pub fn initCached(m: *Model, p: *Plans, masks: Masks) !void {
    const rows_max: u8 = if (p.drafter != null) @intCast(fwd.verify_rows_max) else 0;
    try sample_arena.initState(token_cfg, &p.sample, m.config.vocab, m.s, masks, rows_max);
}

/// Measures worst-case D97 sample demand and folds it into `p.narrow`.
pub fn record(m: *Model, p: *Plans, masks: Masks) !void {
    const rows_max: u8 = if (p.drafter != null) @intCast(fwd.verify_rows_max) else 0;
    try sample_arena.recordEnvelopes(
        @intCast(fwd.verify_rows_max),
        token_cfg,
        &p.sample,
        &p.narrow,
        p.alignment,
        p.guard,
        m.logits_fixed[0].?,
        m.config.vocab,
        m.s,
        p.gpa,
        masks,
        rows_max,
        m,
        draw,
    );
}
