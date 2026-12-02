//! Hy4-Flash's samples on the arena (D97 everywhere), backed by `sample_arena`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const exl3 = @import("sushi_exl3");
const core = @import("../tensor/core.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_trace = @import("../tensor/plan/plan_trace.zig");
const sample_arena = plan.sample_arena;
const sampler = @import("../sampler.zig");
const log = @import("../log.zig");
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
    if (p.drafter == null) return 0;
    const single: usize = @min(@as(usize, @intCast(fwd.verify_rows_max)), max_verdict_rows);
    const group: usize = if (p.joined > 1 and m.logits_rows >= 2) @min(p.joined, max_group_verdict_rows) else 0;
    return @intCast(@max(single, group));
}

fn recordGroupedVerdicts(m: *Model, p: *Plans, masks: Masks) !void {
    if (p.drafter == null or p.joined < 4 or m.config.dfly.draft == 0) return;
    const cap = @min(p.joined, max_group_verdict_rows);
    const v_max = @min(
        @min(@as(usize, m.config.dfly.draft) + 1, @as(usize, @intCast(fwd.verify_rows_max))),
        @min(cap, @as(usize, @intCast(@max(m.logits_rows, 0)))),
    );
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
        cap,
        v_max,
        masks,
    );
}

fn recordJoinedSamplesPass(
    m: *Model,
    n_rows: usize,
    masks: Masks,
    gpa: std.mem.Allocator,
    fill: core.Fill,
    batched: bool,
    greedy: bool,
) !plan_trace.Trace {
    const s = m.s;
    const vocab: c_int = @intCast(m.config.vocab);
    const logits_block = m.logits_fixed[0].?;
    var logits_views: [max_verdict_rows]Arr = @splat(mlx.mlx_array_new());
    defer for (logits_views[0..n_rows]) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    for (0..n_rows) |i| {
        var row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row);
        try mlx.check(mlx.mlx_slice(&row, logits_block, &[_]c_int{ @intCast(i), 0 }, 2, &[_]c_int{ @intCast(i + 1), vocab }, 2, &[_]c_int{ 1, 1 }, 2, s));
        try mlx.check(mlx.mlx_reshape(&logits_views[i], row, &[_]c_int{ 1, 1, vocab }, 3, s));
    }
    var params: [max_verdict_rows]sampler.SamplingParams = undefined;
    for (params[0..n_rows], 0..) |*sp, i| {
        sp.* = .{
            .draw_root = 1 + @as(u64, i),
            .suppress_mask = masks.suppress,
            .temperature = if (greedy) 0.0 else 1.0,
        };
        if (!batched and !greedy) {
            sp.top_k = 40;
            sp.top_p = 0.9;
            sp.min_p = 0.05;
            sp.seed = 7;
            sp.repeat_penalty = 1.1;
            sp.presence_penalty = 0.5;
        }
    }
    const few_ids = [_]u32{ 1, 2, 3 };

    var driver: plan.Driver = .{ .gpa = gpa };
    defer driver.deinit();
    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = &driver, .fill = fill } }, &rec);
        defer core.endRecording() catch {};
        if (batched) {
            const lazy = try sampler.sampleRowsLazy(logits_views[0..n_rows], params[0..n_rows], s);
            defer _ = mlx.mlx_array_free(lazy);
            try mlx.check(mlx.mlx_array_eval(lazy));
        } else {
            var lazies: [max_verdict_rows]Arr = @splat(mlx.mlx_array_new());
            var made: usize = 0;
            defer for (lazies[0..made]) |a| if (a.ctx != null) {
                _ = mlx.mlx_array_free(a);
            };
            for (0..n_rows) |i| {
                const step: sampler.Step = .{ .logits = logits_views[i], .sampling = params[i], .generated = &few_ids };
                lazies[i] = try sampler.sampleStep(std.heap.page_allocator, step, s);
                made = i + 1;
            }
            const eval_vec = mlx.mlx_vector_array_new_data(&lazies, made);
            defer _ = mlx.mlx_vector_array_free(eval_vec);
            try mlx.check(mlx.mlx_eval(eval_vec));
        }
    }
    return rec.end() catch |e| {
        if (e == error.PlanEscape) {
            const at = rec.escape.?;
            log.err("{s} PlanEscape in joined sample rows={d} batched={any} at ordinal {d} ({d} B)\n", .{
                token_cfg.log_tag,
                n_rows,
                batched,
                at,
                rec.asks.items[at].bytes,
            });
        }
        return e;
    };
}

fn recordJoinedSamplesChecked(m: *Model, p: *Plans, n_rows: usize, masks: Masks, batched: bool, greedy: bool) !void {
    var zeros = try recordJoinedSamplesPass(m, n_rows, masks, p.gpa, .zeros, batched, greedy);
    defer zeros.deinit();
    var ramp = try recordJoinedSamplesPass(m, n_rows, masks, p.gpa, .ramp, batched, greedy);
    defer ramp.deinit();
    if (plan_trace.firstDifference(zeros.view(), ramp.view())) |d| {
        log.err("{s} joined sample ({d} rows, batched={any}) records two shapes under two fills ({t} at {d})\n", .{
            token_cfg.log_tag,
            n_rows,
            batched,
            d.what,
            d.at,
        });
        return error.PlanReadbackSteers;
    }
    p.narrow = p.narrow.max(try plan.region.needWithGuard(p.gpa, &zeros, p.alignment, p.guard));
}

fn recordJoinedSamples(m: *Model, p: *Plans, masks: Masks) !void {
    if (p.joined < 2 or m.logits_rows < 2) return;
    const row_cap: usize = if (p.sample.rows_max >= 2) @as(usize, p.sample.rows_max) else @as(usize, @intCast(m.logits_rows));
    const n_rows = @min(@min(p.joined, max_verdict_rows), row_cap);
    if (n_rows < 2) return;
    try recordJoinedSamplesChecked(m, p, n_rows, masks, true, false);
    try recordJoinedSamplesChecked(m, p, n_rows, masks, true, true);
    const n_hetero = @min(n_rows, token_slots / 2);
    try recordJoinedSamplesChecked(m, p, n_hetero, masks, false, false);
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
