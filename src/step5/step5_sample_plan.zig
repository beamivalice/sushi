//! Step-5 samples on the D97 narrow arena, backed by shared `plan.sample_arena`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const exl3 = @import("sushi_exl3");
const plan = @import("../tensor/plan/plan_api.zig");
const sample_arena = plan.sample_arena;
const sampler = @import("../sampler.zig");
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
    return sample_arena.sampleRowsMax(
        p.drafter != null,
        @min(@as(usize, @intCast(fwd.verify_rows_max)), max_verdict_rows),
        p.joined,
        m.logits_rows,
        max_group_verdict_rows,
    );
}

fn recordGroupedVerdicts(m: *Model, p: *Plans, masks: Masks) !void {
    const d = p.drafter orelse return;
    if (p.joined < 4 or d.num_layers == 0) return;
    const caps = sample_arena.groupedVerdictCaps(d.num_layers, @intCast(fwd.verify_rows_max), p.joined, m.logits_rows, max_group_verdict_rows);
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
        caps.cap,
        caps.v_max,
        masks,
    );
}

fn recordJoinedSamples(m: *Model, p: *Plans, masks: Masks) !void {
    try sample_arena.recordJoinedSamples(
        token_cfg.log_tag,
        m.logits_fixed[0].?,
        m.config.vocab_size,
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
