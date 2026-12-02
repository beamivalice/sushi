//! Step-5 samples on the D97 narrow arena, backed by shared `plan.sample_arena`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const exl3 = @import("sushi_exl3");
const core = @import("../tensor/core.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_trace = @import("../tensor/plan/plan_trace.zig");
const sample_arena = plan.sample_arena;
const sampler = @import("../sampler.zig");
const log = @import("../log.zig");
const step5_model = @import("step5_model.zig");
const fwd = @import("step5_forward.zig");
const Plans = @import("step5_plan.zig").Plans;
const Model = step5_model.Model;
const Mix = sampler.Mix;
const Arr = mlx.mlx_array;

pub const token_slots = sample_arena.token_slots;
pub const max_verdict_rows: usize = 16;
pub const State = sample_arena.State;
pub const Masks = sample_arena.Masks;
pub const Probe = sample_arena.Probe;
pub const Inputs = sample_arena.Inputs(max_verdict_rows);

const token_cfg: sample_arena.TokenConfig = .{
    .probe_grammar_off = true,
    .flat_logits = false,
    .log_tag = "[step5-plan]",
};

pub fn begin(m: *Model, mix: Mix) !bool {
    const p = m.plans orelse return false;
    return sample_arena.begin(&p.sample, &p.host, m.s, mix);
}

pub fn end(m: *Model) !void {
    try sample_arena.end(&m.plans.?.sample);
}

pub fn fail(m: *Model) void {
    sample_arena.fail(&m.plans.?.sample);
}

pub fn token(m: *Model, lazy: Arr) !Arr {
    return sample_arena.token(&m.plans.?.sample, m.s, lazy);
}

pub fn forced(m: *Model, id: u32) !?Arr {
    const p = m.plans orelse return null;
    return sample_arena.forced(&p.sample, m.s, id);
}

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
        m.config.vocab_size,
        m.s,
        st,
        gpa,
        probe,
    );
}

pub const Drawn = sample_arena.DrawnWith(@import("step5_drafter.zig").rounds.Verdict);

pub fn draw(m: *Model, st: *State, in: *const Inputs, mix: Mix) !Drawn {
    return sample_arena.drawWith(
        max_verdict_rows,
        @import("step5_drafter.zig").rounds,
        error.Step5SampleProbeMix,
        m.s,
        st,
        in,
        mix,
    );
}

const max_group_verdict_rows: usize = @intCast(exl3.project_rows.NAX_ROWS_MAX);

/// Maximum verdict rows sized into the narrow sample arena (`verify_rows_max` solo, `p.joined` grouped up to 32).
pub fn sampleRowsMax(m: *const Model, p: *const Plans) u8 {
    if (p.drafter == null) return 0;
    const single: usize = @min(@as(usize, @intCast(fwd.verify_rows_max)), max_verdict_rows);
    const group: usize = if (p.joined > 1 and m.logits_rows >= 2) @min(p.joined, max_group_verdict_rows) else 0;
    return @intCast(@max(single, group));
}

fn recordGroupedVerdicts(m: *Model, p: *Plans, masks: Masks) !void {
    const d = p.drafter orelse return;
    if (p.joined < 4 or d.num_layers == 0) return;
    const cap = @min(p.joined, max_group_verdict_rows);
    const v_max = @min(
        @min(d.num_layers + 1, @as(usize, @intCast(fwd.verify_rows_max))),
        @min(cap, @as(usize, @intCast(@max(m.logits_rows, 0)))),
    );
    try sample_arena.recordGroupedVerdicts(
        max_group_verdict_rows,
        token_cfg,
        @import("step5_drafter.zig").rounds,
        m.logits_fixed[0].?,
        m.config.vocab_size,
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
    const vocab: c_int = @intCast(m.config.vocab_size);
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
                token_cfg.log_tag, n_rows, batched, at, rec.asks.items[at].bytes,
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
            token_cfg.log_tag, n_rows, batched, d.what, d.at,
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

pub fn initCached(m: *Model, p: *Plans, masks: Masks) !void {
    if (m.logits_fixed[0] == null) try m.makeLogitsBlocks();
    const rows_max = sampleRowsMax(m, p);
    try sample_arena.initState(token_cfg, &p.sample, m.config.vocab_size, m.s, masks, rows_max);
}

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
        m.config.vocab_size,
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

test "step5 sample plan: sampleRowsMax covers solo verify_rows_max and grouped joined rows" {
    const testing = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var m = step5_model.Model{
        .gpa = testing.allocator,
        .config = .{ .num_hidden_layers = 0, .sliding_window = 8, .vocab_size = 256, .hidden_size = 128 },
        .s = s,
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

    const dummy_drafter: @import("step5_mtp.zig").Drafter = .{ .gpa = testing.allocator, .num_layers = 3 };
    p.drafter = &dummy_drafter;
    try testing.expectEqual(@as(u8, 16), sampleRowsMax(&m, &p));

    // At joined = 32 on NAX (with m.logits_rows decoupled at 16), sampleRowsMax widens to 32 while solo mixes stay <= 16.
    p.joined = 32;
    try testing.expectEqual(@as(u8, 32), sampleRowsMax(&m, &p));
    const st32: State = .{ .rows_max = 32 };
    const ms = try mixes(testing.allocator, &st32);
    defer testing.allocator.free(ms);
    for (ms) |mx| try testing.expect(mx.rows <= max_verdict_rows);

    p.joined = 0;
    m.logits_rows = fwd.verify_rows_max;
    try testing.expectEqual(@as(u8, @intCast(fwd.verify_rows_max)), sampleRowsMax(&m, &p));
}
