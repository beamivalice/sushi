//! Hy4-Flash's samples on the arena (D97 everywhere), backed by `sample_arena`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const exl3 = @import("sushi_exl3");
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
pub const max_verdict_rows: usize = @import("hy4_drafter.zig").max_rows;
pub const max_group_verdict_rows: usize = @intCast(exl3.project_rows.NAX_ROWS_MAX);
pub const State = sample_arena.State;
pub const Masks = sample_arena.Masks;
pub const Probe = sample_arena.Probe;
pub const Inputs = sample_arena.Inputs(max_verdict_rows);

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
    var solo = st.*;
    solo.rows_max = @min(st.rows_max, @as(u8, @intCast(max_verdict_rows)));
    return sample_arena.mixes(gpa, &solo);
}

pub fn makeInputs(m: *Model, st: *const State, gpa: std.mem.Allocator, probe: Probe) !Inputs {
    return sample_arena.makeInputs(
        max_verdict_rows,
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
pub const Drawn = sample_arena.DrawnWith(@import("hy4_drafter.zig").rounds.Verdict);

/// A draw of `mix` over `in`, as a served draw of its mix runs it.
pub fn draw(m: *Model, st: *State, in: *const Inputs, mix: Mix) !Drawn {
    return sample_arena.drawWith(max_verdict_rows, @import("hy4_drafter.zig").rounds, error.Hy4SampleProbeMix, m.s, st, in, mix);
}

pub fn makeTokens(m: *Model, st: *State) !void {
    try sample_arena.makeTokens(st, m.s);
}

/// Maximum verdict rows sized into the narrow sample arena (`verify_rows_max` solo, `p.joined` grouped up to 32).
pub fn sampleRowsMax(m: *const Model, p: *const Plans) u8 {
    return sample_arena.sampleRowsMax(
        p.drafter != null,
        @min(@as(usize, @intCast(fwd.verify_rows_max)), max_verdict_rows),
        p.joined,
        m.logits_rows,
        max_group_verdict_rows,
    );
}

fn recordGroupedVerdicts(m: *Model, p: *Plans, masks: Masks) !void {
    if (p.drafter == null or p.joined < 4 or m.config.dfly.draft == 0) return;
    const caps = sample_arena.groupedVerdictCaps(m.config.dfly.draft, @intCast(fwd.verify_rows_max), p.joined, m.logits_rows, max_group_verdict_rows);
    try sample_arena.recordGroupedVerdicts(
        max_group_verdict_rows,
        token_cfg,
        @import("hy4_drafter.zig").rounds,
        m.logits_fixed[0].?,
        m.config.vocab,
        m.s,
        p.gpa,
        &p.narrow,
        p.alignment,
        p.guard,
        caps.cap,
        caps.v_max,
        masks,
    );
}

fn recordJoinedSamples(m: *Model, p: *Plans, masks: Masks) !void {
    try sample_arena.recordJoinedSamples(
        token_cfg.log_tag,
        m.logits_fixed[0].?,
        m.config.vocab,
        m.s,
        p.gpa,
        &p.narrow,
        p.alignment,
        p.guard,
        p.joined,
        m.logits_rows,
        p.sample.rows_max,
        max_verdict_rows,
        masks,
    );
}

/// Initializes sample state (settling sampler draw kernels and allocating the fixed token ring) without dry probes
/// when a verified cached plan envelope supplies `p.narrow`.
pub fn initCached(m: *Model, p: *Plans, masks: Masks) !void {
    if (m.logits_fixed[0] == null) try m.makeLogitsBlocks();
    const rows_max = sampleRowsMax(m, p);
    try sample_arena.initState(token_cfg, &p.sample, m.config.vocab, m.s, masks, rows_max);
}

/// Measures worst-case D97 sample demand and folds it into `p.narrow`.
pub fn record(m: *Model, p: *Plans, masks: Masks) !void {
    if (m.logits_fixed[0] == null) try m.makeLogitsBlocks();
    const rows_max = sampleRowsMax(m, p);
    try sample_arena.recordEnvelopes(
        max_verdict_rows,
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
    try recordGroupedVerdicts(m, p, masks);
    try recordJoinedSamples(m, p, masks);
}

test "hy4 sample plan: sampleRowsMax covers grouped joined rows without clamping to verify_rows_max and fillAscendingCuts fits cap" {
    const testing = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var m = hy4_model.Model{
        .gpa = testing.allocator,
        .config = .{ .layers = 0, .window = 4 },
        .s = s,
        .embed = mlx.mlx_array_new(),
        .lm_head = mlx.mlx_array_new(),
        .final_norm = mlx.mlx_array_new(),
        .head_mix = .{ .fn_ = mlx.mlx_array_new(), .base = mlx.mlx_array_new(), .scale = mlx.mlx_array_new() },
        .logits_rows = 16,
    };
    var p = Plans{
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

    // Grouped DFly2 verdicts widen to 32 rows while solo `mixes` stays capped at `max_verdict_rows` (16).
    p.joined = 32;
    try testing.expectEqual(@as(u8, 32), sampleRowsMax(&m, &p));
    var st_32: State = .{ .rows_max = 32, .planned = true };
    const solo_mixes = try mixes(testing.allocator, &st_32);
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
