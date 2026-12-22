//! DeepSeek-V4.1's samples on the static arena (D97 Everywhere), backed by `sample_binding`.
const std = @import("std");
const mlx = @import("../tensor.zig");
const core = @import("../tensor/core.zig");
const log = @import("../log.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_host = @import("../tensor/plan/plan_host.zig");
const plan_trace = @import("../tensor/plan/plan_trace.zig");
const sample_arena = plan_host.sample_arena;
const sample_binding = @import("../tensor/plan/sample_binding.zig");
const sampler = @import("../sampler.zig");
const sampler_draw = @import("../sampler_draw.zig");
const spec_types = @import("../spec_types.zig");
const cfg_mod = @import("dsv41_config.zig");
const dsv41_model = @import("dsv41_model.zig");
const dsv41_dspark = @import("dsv41_dspark.zig");
const dsv41_plan = @import("dsv41_plan.zig");
const dsv41_serving = @import("dsv41_serving.zig");
const expectError = @import("../test_expect.zig").expectError;

const Spec = struct {
    pub const Model = dsv41_model.Model;
    pub const Plans = dsv41_plan.Plans;
    pub const Rounds = dsv41_dspark;
    pub const max_verdict_rows: usize = cfg_mod.ring_slack;
    pub const max_group_verdict_rows: usize = @intCast(@import("sushi_trellis").policy.NAX_WIDE_JOINED_MAX);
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
        return sample_arena.sampleRowsMax(m.hasVerifySlack(), dsv41_plan.verifyMax(m), p.joined, m.logits_rows, Binding.max_group_verdict_rows);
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

fn recordRejectionVerdictPass(
    logits_block: mlx.mlx_array,
    draft_block: mlx.mlx_array,
    vocab_size: usize,
    v_rows: usize,
    s: mlx.mlx_stream,
    masks: Masks,
    gpa: std.mem.Allocator,
    fill: core.Fill,
) !plan_trace.Trace {
    const vocab: c_int = @intCast(vocab_size);
    const rows_c: c_int = @intCast(v_rows);
    var head = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(head);
    try mlx.check(mlx.mlx_slice(&head, logits_block, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ rows_c, vocab }, 2, &[_]c_int{ 1, 1 }, 2, s));
    var logits_view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logits_view);
    try mlx.check(mlx.mlx_reshape(&logits_view, head, &[_]c_int{ 1, rows_c, vocab }, 3, s));

    var d_view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d_view);
    try mlx.check(mlx.mlx_slice(&d_view, draft_block, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ rows_c - 1, vocab }, 2, &[_]c_int{ 1, 1 }, 2, s));

    var draft_ids: [sampler_draw.max_rows]u32 = @splat(0);
    for (0..v_rows - 1) |r| draft_ids[r] = @intCast(r + 1);
    var keys: [sampler_draw.max_rows][6]u32 = undefined;
    for (0..v_rows) |r| {
        const b: u32 = @intCast(r + 1);
        keys[r] = .{ b, b + 1, b + 2, b + 3, b + 4, b + 5 };
    }

    var driver: plan.Driver = .{ .gpa = gpa };
    defer driver.deinit();
    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = &driver, .fill = fill } }, &rec);
        defer core.endRecording() catch {};
        const host = mlx.engine.enter(s);
        defer host.end();
        var masked = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(masked);
        const cur = if (masks.suppress) |sm| blk: {
            try sampler.applySuppressMask(&masked, logits_view, sm, s);
            break :blk masked;
        } else logits_view;
        const rows2d = try spec_types.verifyRows2d(cur, @intCast(v_rows - 1), s);
        defer _ = mlx.mlx_array_free(rows2d);
        const out_arr = try sampler_draw.rejectionVerdict(
            rows2d,
            d_view,
            draft_ids[0..v_rows],
            @intCast(v_rows - 1),
            1.3,
            0.9,
            40,
            0.05,
            keys[0..v_rows],
            s,
        );
        defer _ = mlx.mlx_array_free(out_arr);
        try mlx.check(mlx.mlx_array_eval(out_arr));
        _ = try mlx.hostResult(u32, out_arr, null);
    }
    return rec.end() catch |e| {
        if (e == error.PlanEscape) {
            const at = rec.escape.?;
            log.err("[dsv41-plan] PlanEscape in rejectionVerdict rows={d} at ordinal {d} ({d} B)\n", .{
                v_rows,
                at,
                rec.asks.items[at].bytes,
            });
        }
        return e;
    };
}

fn recordRejectionVerdict(m: *dsv41_model.Model, p: *dsv41_plan.Plans, masks: Masks) !void {
    const logits_blk = m.logits_fixed[0] orelse return;
    const draft_blk = m.logits_fixed[1] orelse logits_blk;
    const logits_rows: usize = if (m.logits_rows > 0) @intCast(m.logits_rows) else return;
    const v_rows = @min(@as(usize, p.sample.rows_max), @min(Spec.max_verdict_rows, @min(sampler_draw.max_rows, logits_rows)));
    if (v_rows < 2) return;
    const s = Spec.streamOf(m);
    const vocab = Spec.vocabOf(m);
    var zeros = try recordRejectionVerdictPass(logits_blk, draft_blk, vocab, v_rows, s, masks, p.gpa, .zeros);
    defer zeros.deinit();
    var ramp = try recordRejectionVerdictPass(logits_blk, draft_blk, vocab, v_rows, s, masks, p.gpa, .ramp);
    defer ramp.deinit();
    if (plan_trace.firstDifference(zeros.view(), ramp.view())) |d| {
        log.err("[dsv41-plan] rejectionVerdict ({d} rows) records two shapes under two fills ({t} at {d})\n", .{
            v_rows,
            d.what,
            d.at,
        });
        return error.PlanReadbackSteers;
    }
    p.narrow = p.narrow.max(try plan.region.needWithGuard(p.gpa, &zeros, p.alignment, p.guard));
}

pub fn record(m: *dsv41_model.Model, p: *dsv41_plan.Plans, masks: Masks) !void {
    try Binding.record(m, p, masks);
    errdefer p.sample.deinit();
    if (m.dspark != null and dsv41_serving.stochasticDraftEnabled()) {
        try recordRejectionVerdict(m, p, masks);
    }
}

test "dsv41 sample plan: State.deinit clears planned flag and sampledDraws rejects zero rows" {
    var st: State = .{ .planned = true };
    st.deinit();
    try std.testing.expect(!st.planned);
    try expectError(error.SpecDecodeUnsupported, dsv41_serving.sampledDraws(.{}, mlx.mlx_array_new(), 0, mlx.engine.stream()));
}
