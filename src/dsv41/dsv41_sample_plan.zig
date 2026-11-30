//! DeepSeek-V4.1's samples on the static arena (D97 Everywhere), backed by `sample_arena`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const core = @import("../tensor/core.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_trace = @import("../tensor/plan/plan_trace.zig");
const sample_arena = plan.sample_arena;
const sampler = @import("../sampler.zig");
const log = @import("../log.zig");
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

fn sampleRowsMax(m: *const Model, joined: usize) u8 {
    if (m.dspark == null) return 0;
    const single: usize = @min(@as(usize, m.cfg.dspark.block) + 1, cfg_mod.ring_slack);
    const group: usize = if (joined > 1 and m.logits_rows >= 2) @min(joined, cfg_mod.ring_slack) else 0;
    return @intCast(@max(single, group));
}

pub fn fillAscendingCuts(cap: usize, v_max: usize, out: *[cfg_mod.ring_slack]usize) usize {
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
    const s = dsv41_model.stateStream(m);
    const vocab: c_int = @intCast(m.cfg.vocab);
    const logits_block = m.logits_fixed[0].?;
    const n_slots = cuts.len;
    var logits_views: [cfg_mod.ring_slack]Arr = @splat(mlx.mlx_array_new());
    defer for (logits_views[0..n_slots]) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    for (cuts, 0..) |cut, vi| {
        var head = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(head);
        try mlx.check(mlx.mlx_slice(&head, logits_block, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(cut), vocab }, 2, &[_]c_int{ 1, 1 }, 2, s));
        try mlx.check(mlx.mlx_reshape(&logits_views[vi], head, &[_]c_int{ 1, @intCast(cut), vocab }, 3, s));
    }
    var ids_buf: [cfg_mod.ring_slack]u32 = undefined;
    for (&ids_buf, 0..) |*id, i| id.* = @intCast(i + 1);

    var driver: plan.Driver = .{ .gpa = gpa };
    defer driver.deinit();
    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = &driver, .fill = fill } }, &rec);
        defer core.endRecording() catch {};
        var lvs: [cfg_mod.ring_slack]dsv41_dspark.LazyVerdict = @splat(.{});
        var lv_made: usize = 0;
        defer for (lvs[0..lv_made]) |*lv| lv.deinit();
        var lazy_arrs: [cfg_mod.ring_slack]Arr = undefined;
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
            lvs[vi] = try dsv41_dspark.verdictBegin(.{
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
    if (m.dspark == null or p.joined < 4 or m.cfg.dspark.block == 0) return;
    const cap = @min(p.joined, cfg_mod.ring_slack);
    if (cap < 4) return;
    const v_max = @min(@as(usize, m.cfg.dspark.block) + 1, @min(cap, @as(usize, @intCast(@max(m.logits_rows, 0)))));
    if (v_max < 2) return;

    // 1. Max verifying slots (`cap / 2` x 2 rows): worst-case host ring asks and simultaneous `LazyVerdict` count.
    var max_slots_cuts: [cfg_mod.ring_slack]usize = undefined;
    const n_max = cap / 2;
    @memset(max_slots_cuts[0..n_max], 2);
    for ([_]GroupVerdictMode{ .sampled, .greedy, .mixed }) |mode| {
        try recordGroupedVerdictChecked(m, p, max_slots_cuts[0..n_max], masks, mode);
    }

    // 2. Strictly ascending cuts `[2, 3, 4, ...]` up to `v_max`: each slot misses earlier scratch gaps.
    var asc_cuts: [cfg_mod.ring_slack]usize = undefined;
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
