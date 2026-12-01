//! Hy4-Flash's samples on the arena (D97 everywhere), backed by `sample_arena`.
const std = @import("std");
const mlx = @import("../mlx.zig");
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
    return sample_arena.mixes(gpa, st);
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

/// Maximum verdict rows sized into the narrow sample arena (`verify_rows_max` solo, `p.joined` grouped).
pub fn sampleRowsMax(m: *const Model, p: *const Plans) u8 {
    if (p.drafter == null) return 0;
    const single: usize = @min(@as(usize, @intCast(fwd.verify_rows_max)), max_verdict_rows);
    const group: usize = if (p.joined > 1 and m.logits_rows >= 2) @min(p.joined, max_verdict_rows) else 0;
    return @intCast(@max(single, group));
}

pub fn fillAscendingCuts(cap: usize, v_max: usize, out: *[max_verdict_rows]usize) usize {
    var n: usize = 0;
    var rem = cap;
    var w: usize = 2;
    while (w <= v_max and w <= rem) : (w += 1) {
        out[n] = w;
        n += 1;
        rem -= w;
    }
    return n;
}

const GroupVerdictMode = enum { sampled, greedy, mixed };

fn recordGroupedVerdictPass(
    m: *Model,
    cuts: []const usize,
    masks: Masks,
    gpa: std.mem.Allocator,
    fill: core.Fill,
    mode: GroupVerdictMode,
) !plan_trace.Trace {
    const s = m.s;
    const vocab: c_int = @intCast(m.config.vocab);
    const logits_block = m.logits_fixed[0].?;
    const n_slots = cuts.len;
    var logits_views: [max_verdict_rows]Arr = @splat(mlx.mlx_array_new());
    defer for (logits_views[0..n_slots]) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    for (cuts, 0..) |cut, vi| {
        var head = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(head);
        try mlx.check(mlx.mlx_slice(&head, logits_block, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(cut), vocab }, 2, &[_]c_int{ 1, 1 }, 2, s));
        try mlx.check(mlx.mlx_reshape(&logits_views[vi], head, &[_]c_int{ 1, @intCast(cut), vocab }, 3, s));
    }
    var ids_buf: [max_verdict_rows]u32 = undefined;
    for (&ids_buf, 0..) |*id, i| id.* = @intCast(i + 1);

    var driver: plan.Driver = .{ .gpa = gpa };
    defer driver.deinit();
    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = &driver, .fill = fill } }, &rec);
        defer core.endRecording() catch {};
        const rounds = @import("hy4_drafter.zig").rounds;
        var lvs: [max_verdict_rows]rounds.LazyVerdict = @splat(.{});
        var lv_made: usize = 0;
        defer for (lvs[0..lv_made]) |*lv| lv.deinit();
        var lazy_arrs: [max_verdict_rows]Arr = undefined;
        for (cuts, 0..) |cut, vi| {
            const greedy = switch (mode) {
                .sampled => false,
                .greedy => true,
                .mixed => (vi % 2 == 0),
            };
            var sp: sampler.SamplingParams = .{
                .draw_root = 1 + @as(u64, vi),
                .suppress_mask = masks.suppress,
                .temperature = if (greedy) 0.0 else 1.3,
            };
            if (!greedy) {
                sp.top_k = 40;
                sp.top_p = 0.9;
                sp.min_p = 0.05;
                sp.seed = 7;
            }
            lvs[vi] = try rounds.verdictBegin(.{
                .logits = logits_views[vi],
                .ids = ids_buf[0..cut],
                .sampling = sp,
                .committed = null,
                .masks = null,
                .streams = .{ .ops = s, .greedy = s, .draws = s },
            });
            lv_made = vi + 1;
            lazy_arrs[vi] = lvs[vi].lazy();
        }
        const eval_vec = mlx.mlx_vector_array_new_data(&lazy_arrs, n_slots);
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        try mlx.check(mlx.mlx_eval(eval_vec));
        for (cuts, 0..) |cut, vi| {
            _ = try lvs[vi].read(ids_buf[1..cut]);
        }
    }
    return rec.end() catch |e| {
        if (e == error.PlanEscape) {
            const at = rec.escape.?;
            log.err("{s} PlanEscape in grouped verdict slots={d} at ordinal {d} ({d} B)\n", .{
                token_cfg.log_tag,
                n_slots,
                at,
                rec.asks.items[at].bytes,
            });
        }
        return e;
    };
}

fn recordGroupedVerdictChecked(m: *Model, p: *Plans, cuts: []const usize, masks: Masks, mode: GroupVerdictMode) !void {
    var zeros = try recordGroupedVerdictPass(m, cuts, masks, p.gpa, .zeros, mode);
    defer zeros.deinit();
    var ramp = try recordGroupedVerdictPass(m, cuts, masks, p.gpa, .ramp, mode);
    defer ramp.deinit();
    if (plan_trace.firstDifference(zeros.view(), ramp.view())) |d| {
        log.err("{s} grouped verdict ({d} slots) records two shapes under two fills ({t} at {d})\n", .{
            token_cfg.log_tag,
            cuts.len,
            d.what,
            d.at,
        });
        return error.PlanReadbackSteers;
    }
    p.narrow = p.narrow.max(try plan.region.needWithGuard(p.gpa, &zeros, p.alignment, p.guard));
}

fn recordGroupedVerdicts(m: *Model, p: *Plans, masks: Masks) !void {
    if (p.drafter == null or p.joined < 4 or m.config.dfly.draft == 0) return;
    const cap = @min(p.joined, max_verdict_rows);
    if (cap < 4) return;
    const v_max = @min(
        @min(@as(usize, m.config.dfly.draft) + 1, @as(usize, @intCast(fwd.verify_rows_max))),
        @min(cap, @as(usize, @intCast(@max(m.logits_rows, 0)))),
    );
    if (v_max < 2) return;

    // 1. Max verifying slots (`cap / 2` x 2 rows): worst-case host ring asks and simultaneous `LazyVerdict` count.
    var max_slots_cuts: [max_verdict_rows]usize = undefined;
    const n_max = cap / 2;
    @memset(max_slots_cuts[0..n_max], 2);
    for ([_]GroupVerdictMode{ .sampled, .greedy, .mixed }) |mode| {
        try recordGroupedVerdictChecked(m, p, max_slots_cuts[0..n_max], masks, mode);
    }

    // 2. Strictly ascending cuts `[2, 3, 4, ...]` up to `v_max`: each slot misses earlier scratch gaps.
    var asc_cuts: [max_verdict_rows]usize = undefined;
    const n_asc = fillAscendingCuts(cap, v_max, &asc_cuts);
    if (n_asc >= 2) {
        for ([_]GroupVerdictMode{ .sampled, .greedy, .mixed }) |mode| {
            try recordGroupedVerdictChecked(m, p, asc_cuts[0..n_asc], masks, mode);
        }
    }
    if (n_asc == 0 or (asc_cuts[n_asc - 1] < v_max and 2 + v_max <= cap)) {
        const pair = [2]usize{ 2, v_max };
        for ([_]GroupVerdictMode{ .sampled, .greedy, .mixed }) |mode| {
            try recordGroupedVerdictChecked(m, p, &pair, masks, mode);
        }
    }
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

    p.joined = 0;
    m.logits_rows = fwd.verify_rows_max;
    try testing.expectEqual(@as(u8, @intCast(fwd.verify_rows_max)), sampleRowsMax(&m, &p));

    var cuts: [max_verdict_rows]usize = undefined;
    const n = fillAscendingCuts(16, 8, &cuts);
    try testing.expectEqualSlices(usize, &.{ 2, 3, 4, 5 }, cuts[0..n]);
}
