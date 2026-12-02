//! DeepSeek-V4.1's samples on the static arena (D97 Everywhere), backed by `sample_arena`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const exl3 = @import("sushi_exl3");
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
    var solo = st.*;
    solo.rows_max = @min(st.rows_max, @as(u8, @intCast(cfg_mod.ring_slack)));
    return sample_arena.mixes(gpa, &solo);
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

pub const Drawn = sample_arena.DrawnWith(dsv41_dspark.Verdict);

pub fn draw(m: *Model, st: *State, in: *const Inputs, mix: Mix) !Drawn {
    return sample_arena.drawWith(cfg_mod.ring_slack, dsv41_dspark, error.Dsv41SampleProbeMix, dsv41_model.stateStream(m), st, in, mix);
}

pub fn makeTokens(m: *Model, st: *State) !void {
    try sample_arena.makeTokens(st, dsv41_model.stateStream(m));
}

const max_group_verdict_rows: usize = @intCast(exl3.project_rows.NAX_ROWS_MAX);

fn sampleRowsMax(m: *const Model, joined: usize) u8 {
    if (m.dspark == null) return 0;
    const single: usize = @min(@as(usize, m.cfg.dspark.block) + 1, cfg_mod.ring_slack);
    const group: usize = if (joined > 1 and m.logits_rows >= 2) @min(joined, max_group_verdict_rows) else 0;
    return @intCast(@max(single, group));
}

fn recordGroupedVerdicts(m: *Model, p: *Plans, masks: Masks) !void {
    if (m.dspark == null or p.joined < 4 or m.cfg.dspark.block == 0) return;
    const cap = @min(p.joined, max_group_verdict_rows);
    const v_max = @min(
        @min(@as(usize, m.cfg.dspark.block) + 1, cfg_mod.ring_slack),
        @min(cap, @as(usize, @intCast(@max(m.logits_rows, 0)))),
    );
    try sample_arena.recordGroupedVerdicts(
        max_group_verdict_rows,
        token_cfg,
        dsv41_dspark,
        m.logits_fixed[0].?,
        m.cfg.vocab,
        dsv41_model.stateStream(m),
        p.gpa,
        &p.narrow,
        p.alignment,
        p.guard,
        cap,
        v_max,
        masks,
    );
}

/// Initializes sample state (logits blocks, sampler draw kernels, fixed token ring) without dry probes
/// when a verified cached plan envelope supplies `p.narrow`.
pub fn initCached(m: *Model, p: *Plans, masks: Masks) !void {
    if (m.logits_fixed[0] == null) try m.makeLogitsBlocks();
    const rows_max = sampleRowsMax(m, p.joined);
    try sample_arena.initState(token_cfg, &p.sample, m.cfg.vocab, dsv41_model.stateStream(m), masks, rows_max);
}

/// Measures worst-case D97 sample demand and folds it into `p.narrow`.
pub fn record(m: *Model, p: *Plans, masks: Masks) !void {
    if (m.logits_fixed[0] == null) try m.makeLogitsBlocks();
    const rows_max = sampleRowsMax(m, p.joined);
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
    try recordGroupedVerdicts(m, p, masks);
}

test "dsv41 sample plan: State.deinit clears planned flag and sampledDraws rejects zero rows" {
    var st: State = .{ .planned = true };
    st.deinit();
    try std.testing.expect(!st.planned);
    const dsv41_serving = @import("dsv41_serving.zig");
    try std.testing.expectError(error.SpecDecodeUnsupported, dsv41_serving.sampledDraws(.{}, mlx.mlx_array_new(), 0, mlx.engine.stream()));
}
