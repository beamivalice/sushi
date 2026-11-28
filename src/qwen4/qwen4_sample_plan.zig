//! Qwen4's samples on the arena (D97 everywhere): every served draw runs as one narrow
//! execution inside the shared arena region sized by dry-probing sample mixes beside forwards.
const std = @import("std");
const mlx = @import("../mlx.zig");
const core = @import("../tensor/core.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_trace = @import("../tensor/plan/plan_trace.zig");
const mlx_pages = @import("../mlx_pages.zig");
const log = @import("../log.zig");
const sampler = @import("../sampler.zig");
const mtp_mod = @import("../mtp.zig");
const trunk_mod = @import("../trunk.zig");
const qwen4_plan = @import("qwen4_plan.zig");

const Trunk = trunk_mod.Trunk;
const Plans = qwen4_plan.Plans;
const Mix = sampler.Mix;
const Arr = mlx.mlx_array;

pub const token_slots = 32;

pub const Masks = struct {
    suppress: ?Arr = null,
};

pub const State = struct {
    planned: bool = false,
    masks: Masks = .{},
    tokens: [token_slots]?Arr = @splat(null),
    turn: usize = 0,
    open: bool = false,
    wide: ?core.Wide = null,
    rows_max: u8 = 0,
    draws: u64 = 0,

    pub fn deinit(st: *State) void {
        freeTokens(&st.tokens);
    }
};

fn freeTokens(tokens: *[token_slots]?Arr) void {
    for (tokens) |*b| if (b.*) |a| {
        _ = mlx.mlx_array_free(a);
        b.* = null;
    };
}

pub fn begin(xfm: *Trunk, mix: Mix) !bool {
    const p = xfm.arch_state.qwen4.plans orelse return false;
    const st = &p.sample;
    if (!st.planned) return false;
    try remakeTokens(st, xfm.s);
    if (mix.rows > @max(st.rows_max, 1)) {
        st.wide = core.widePhase();
        return true;
    }
    try p.releaseAliasLease();
    try core.beginNarrow();
    st.open = true;
    st.draws += 1;
    return true;
}

fn endWide(st: *State) bool {
    const w = st.wide orelse return false;
    w.end();
    st.wide = null;
    return true;
}

pub fn end(xfm: *Trunk) !void {
    const st = &xfm.arch_state.qwen4.plans.?.sample;
    if (endWide(st)) return;
    st.open = false;
    try core.endNarrow();
}

pub fn fail(xfm: *Trunk) void {
    const st = &xfm.arch_state.qwen4.plans.?.sample;
    if (endWide(st)) return;
    if (!st.open) return;
    st.open = false;
    core.abortNarrow();
}

pub fn token(xfm: *Trunk, lazy: Arr) !Arr {
    const p = xfm.arch_state.qwen4.plans.?;
    if (endWide(&p.sample)) return lazy;
    const view = kept(xfm, p, lazy) catch |e| {
        fail(xfm);
        return e;
    };
    errdefer _ = mlx.mlx_array_free(view);
    try end(xfm);
    return view;
}

pub fn forced(xfm: *Trunk, id: u32) !?Arr {
    const p = xfm.arch_state.qwen4.plans orelse return null;
    if (!p.sample.planned) return null;
    const st = &p.sample;
    try remakeTokens(st, xfm.s);
    const turn = try freeToken(st, true);
    const host = std.mem.bytesAsSlice(u32, try mlx.engine.hostWritable(st.tokens[turn].?));
    host[0] = id;
    var view = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_reshape(&view, st.tokens[turn].?, &[_]c_int{1}, 1, xfm.s));
    return view;
}

fn freeToken(st: *State, sole_only: bool) !usize {
    var pick: ?usize = if (sole_only) null else st.turn % token_slots;
    for (0..token_slots) |off| {
        const idx = (st.turn + off) % token_slots;
        if (st.tokens[idx]) |b| {
            if (try mlx.engine.sole(b)) {
                pick = idx;
                break;
            }
        } else if (!sole_only) {
            pick = idx;
            break;
        }
    }
    const chosen = pick orelse return error.Qwen4SampleTokensHeld;
    st.turn = (chosen + 1) % token_slots;
    return chosen;
}

fn kept(xfm: *Trunk, p: *Plans, lazy: Arr) !Arr {
    defer _ = mlx.mlx_array_free(lazy);
    const st = &p.sample;
    const turn = try freeToken(st, true);
    const s = xfm.s;
    const prev_block = st.tokens[turn] orelse return error.Qwen4SampleTokensHeld;
    var one = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(one);
    try mlx.check(mlx.mlx_reshape(&one, lazy, &[_]c_int{1}, 1, s));
    const next = blk: {
        var updated = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(updated);
        break :blk try mlx_pages.InPlace.adopt(prev_block, .ring).write(&updated, one, &.{0}, &.{1}, s);
    };
    _ = mlx.mlx_array_free(prev_block);
    st.tokens[turn] = next.array;
    try next.landed(s);
    var view = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(view);
    const sh = mlx.getShape(lazy);
    try mlx.check(mlx.mlx_reshape(&view, next.array, sh.ptr, sh.len, s));
    return view;
}

const Probe = struct { mix: Mix, other: bool };

fn envelopeMixes(gpa: std.mem.Allocator, st: *const State) ![]Mix {
    const suppress = st.masks.suppress != null;
    var list: std.ArrayList(Mix) = .empty;
    errdefer list.deinit(gpa);
    for ([_]bool{ false, true }) |greedy| {
        try list.append(gpa, .{
            .entry = .step,
            .suppress = suppress,
            .greedy = greedy,
            .repeat = true,
            .additive = true,
            .grammar = true,
        });
        try list.append(gpa, .{
            .entry = .sync,
            .suppress = suppress,
            .greedy = greedy,
            .repeat = true,
            .additive = true,
        });
        if (st.rows_max > 0) {
            try list.append(gpa, .{
                .entry = .verdict,
                .rows = st.rows_max,
                .suppress = suppress,
                .greedy = greedy,
                .repeat = true,
                .additive = true,
                .grammar = true,
            });
            if (st.rows_max > 1) {
                try list.append(gpa, .{
                    .entry = .verdict,
                    .rows = 1,
                    .suppress = suppress,
                    .greedy = greedy,
                    .repeat = true,
                    .additive = true,
                    .grammar = true,
                });
            }
        }
    }
    return list.toOwnedSlice(gpa);
}

const Inputs = struct {
    gpa: std.mem.Allocator,
    logits: Arr,
    masks: ?[]bool = null,
    sampling: sampler.SamplingParams,
    generated: []const u32,

    pub fn deinit(in: *Inputs) void {
        _ = mlx.mlx_array_free(in.logits);
        if (in.masks) |b| in.gpa.free(b);
    }
};

const few_ids = [_]u32{ 1, 2, 3 };
const many_ids: [40]u32 = @splat(7);

fn makeInputs(xfm: *Trunk, p: *const Plans, st: *const State, gpa: std.mem.Allocator, probe: Probe) !Inputs {
    const mix = probe.mix;
    const s = xfm.s;
    const vocab: c_int = @intCast(xfm.config.vocab_size);
    const rows: c_int = mix.rows;
    var head = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(head);
    try mlx.check(mlx.mlx_slice(&head, p.verify_logits_fixed[0].?, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ rows * vocab, 1 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    var in: Inputs = .{
        .gpa = gpa,
        .logits = mlx.mlx_array_new(),
        .sampling = .{ .draw_root = 1 },
        .generated = if (probe.other) &many_ids else &few_ids,
    };
    errdefer in.deinit();
    try mlx.check(mlx.mlx_reshape(&in.logits, head, &[_]c_int{ 1, rows, vocab }, 3, s));
    var sp = &in.sampling;
    sp.suppress_mask = if (mix.suppress) st.masks.suppress else null;
    sp.temperature = if (mix.greedy) 0 else if (probe.other) 1.3 else 0.7;
    if (!mix.greedy and probe.other) {
        sp.top_k = 40;
        sp.top_p = 0.9;
        sp.min_p = 0.05;
        sp.seed = 7;
    }
    if (mix.repeat) sp.repeat_penalty = 1.1;
    if (mix.additive) {
        sp.presence_penalty = 0.5;
        if (probe.other) sp.frequency_penalty = 0.25;
    }
    if (mix.grammar) {
        in.masks = try gpa.alloc(bool, @as(usize, mix.rows) * @as(usize, xfm.config.vocab_size));
        @memset(in.masks.?, true);
    }
    return in;
}

const Drawn = union(enum) {
    step: Arr,
    sync: sampler.SampleResult,

    fn deinit(d: Drawn) void {
        switch (d) {
            .step => |a| _ = mlx.mlx_array_free(a),
            .sync => {},
        }
    }
};

fn draw(xfm: *Trunk, p: *Plans, in: *const Inputs, mix: Mix) !Drawn {
    const s = xfm.s;
    switch (mix.entry) {
        .step, .verdict => {
            var sl_logits = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sl_logits);
            var target_logits = in.logits;
            if (mix.rows > 1) {
                const vocab: c_int = @intCast(xfm.config.vocab_size);
                try mlx.check(mlx.mlx_slice(&sl_logits, in.logits, &[_]c_int{ 0, mix.rows - 1, 0 }, 3, &[_]c_int{ 1, mix.rows, vocab }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                target_logits = sl_logits;
            }
            const step: sampler.Step = .{
                .logits = target_logits,
                .sampling = in.sampling,
                .generated = in.generated,
                .grammar = if (in.masks) |b| b[0..@as(usize, xfm.config.vocab_size)] else null,
            };
            return .{ .step = try kept(xfm, p, try sampler.sampleStep(std.heap.page_allocator, step, s)) };
        },
        .sync => {
            return .{ .sync = try sampler.sampleToken(in.logits, in.sampling, in.generated, s) };
        },
    }
}

fn recordPass(xfm: *Trunk, p: *Plans, gpa: std.mem.Allocator, probe: Probe, fill: core.Fill) !plan_trace.Trace {
    const st = &p.sample;
    var in = try makeInputs(xfm, p, st, gpa, probe);
    defer in.deinit();
    const held = st.tokens;
    const turn = st.turn;
    st.tokens = @splat(null);
    defer {
        freeTokens(&st.tokens);
        st.tokens = held;
        st.turn = turn;
    }
    var driver: plan.Driver = .{ .gpa = gpa };
    defer driver.deinit();
    {
        var rec = plan.Recorder.begin(gpa);
        defer rec.deinit();
        var prep_driver: plan.Driver = .{ .gpa = gpa };
        defer prep_driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &prep_driver } }, &rec);
        defer core.endRecording() catch {};
        try makeTokens(xfm, st);
    }
    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = &driver, .fill = fill } }, &rec);
        defer core.endRecording() catch {};
        (try draw(xfm, p, &in, probe.mix)).deinit();
    }
    return rec.end() catch |e| {
        if (e == error.PlanEscape) {
            const at = rec.escape.?;
            log.err("[qwen4-sample] PlanEscape in {t} rows={d} at ordinal {d} ({d} B)\n", .{ probe.mix.entry, probe.mix.rows, at, rec.asks.items[at].bytes });
        }
        return e;
    };
}

pub fn makeTokens(xfm: *Trunk, st: *State) !void {
    freeTokens(&st.tokens);
    st.turn = 0;
    const wide = core.widePhase();
    defer wide.end();
    try fillTokens(st, xfm.s);
}

fn fillTokens(st: *State, s: mlx.mlx_stream) !void {
    for (&st.tokens) |*b| if (b.* == null) {
        b.* = (try mlx_pages.ringBuffer(&.{1}, .uint32, s)).array;
    };
}

fn remakeTokens(st: *State, s: mlx.mlx_stream) !void {
    for (st.tokens) |b| if (b == null) {
        const wide = core.widePhase();
        defer wide.end();
        try fillTokens(st, s);
        return;
    };
}

fn recordChecked(xfm: *Trunk, p: *Plans, gpa: std.mem.Allocator, probe: Probe) !plan_trace.Trace {
    var zeros = try recordPass(xfm, p, gpa, probe, .zeros);
    errdefer zeros.deinit();
    var ramp = try recordPass(xfm, p, gpa, probe, .ramp);
    defer ramp.deinit();
    if (plan_trace.firstDifference(zeros.view(), ramp.view())) |d| {
        log.err("[qwen4-plan] a sample ({t}, {d} rows) records two shapes under two fills ({t} at {d})\n", .{ probe.mix.entry, probe.mix.rows, d.what, d.at });
        return error.Qwen4PlanReadbackSteers;
    }
    return zeros;
}

/// Measures worst-case D97 sample demand and folds it into `p.narrow`.
pub fn record(xfm: *Trunk, p: *Plans, masks: Masks) !void {
    const t0 = @import("../load_clock.zig").now();
    const gpa = p.gpa;
    const st = &p.sample;
    const rows_max: u8 = if (xfm.arch_state.qwen4.mtp != null) @intCast(@min(mtp_mod.MAX_DEPTH + 1, 17)) else 0;
    st.* = .{ .planned = true, .masks = masks, .rows_max = rows_max };
    errdefer st.deinit();
    if (p.verify_logits_fixed[0] == null) try p.makeLogitsBlocks(xfm);
    try @import("../sampler_draw.zig").settle(xfm.config.vocab_size, .float32, xfm.s);
    try @import("../sampler_draw.zig").settle(xfm.config.vocab_size, .bfloat16, xfm.s);
    try makeTokens(xfm, st);
    const envs = try envelopeMixes(gpa, st);
    defer gpa.free(envs);
    var sample_need: plan.region.Need = .{};
    for (envs) |mix| {
        for ([_]bool{ false, true }) |other| {
            var tr = try recordChecked(xfm, p, gpa, .{ .mix = mix, .other = other });
            defer tr.deinit();
            sample_need = sample_need.max(try plan.region.needWithGuard(gpa, &tr, p.alignment, p.guard));
        }
    }
    p.narrow = p.narrow.max(sample_need);
    const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
    log.info("[qwen4-plan] samples: {d} envelopes, verdicts to {d} rows; scratch {d} KB, host ring {d} KB in {d} ms\n", .{ envs.len, st.rows_max, sample_need.scratch >> 10, sample_need.host >> 10, ms });
}
