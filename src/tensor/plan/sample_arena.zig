//! Shared D97 static-arena sample execution and dry-probe envelope measurement across Cooler architectures.
//!
//! All served narrow draws enter through `ArenaHost.beginNarrow()`, guaranteeing any held wide-arena tail alias
//! lease is released before a narrow sample execution starts. Per-architecture probing/ring-layout knobs are
//! expressed as explicit comptime `TokenConfig` fields (`probe_grammar_off`, `flat_logits`, `settle_bf16`, `log_tag`)
//! rather than drifting copy-paste.
const std = @import("std");
const mlx = @import("../../tensor.zig");
const core = @import("../core.zig");
const fixed_ring = @import("fixed_ring.zig");
const log = @import("../../log.zig");
const sampler = @import("../../sampler.zig");
const sampler_draw = @import("../../sampler_draw.zig");
const load_clock = @import("../../load_clock.zig");
const plan = @import("plan_api.zig");
const plan_trace = @import("plan_trace.zig");
const arena_host = @import("arena_host.zig");

const ArenaHost = arena_host.ArenaHost;
const Mix = sampler.Mix;
const Arr = mlx.mlx_array;

pub const token_slots = 32;

/// Reserved-token mask borrowed from the load (`Trunk.suppress_mask`).
pub const Masks = struct {
    suppress: ?Arr = null,
};

/// Explicit per-architecture behavior knobs for sample ring layout and envelope probing.
pub const TokenConfig = struct {
    /// When true, `envelopeMixes` probes both `grammar = false` and `grammar = true`; when false,
    /// probes worst-case `grammar = true` only.
    probe_grammar_off: bool = false,
    /// When true, `logits_fixed[0]` is a flat `[cap * vocab, 1]` ring; when false, `[cap, vocab]`.
    flat_logits: bool = false,
    /// When true, settle `.bfloat16` sampler draw kernels in addition to `.float32`.
    settle_bf16: bool = false,
    /// Diagnostic prefix for log lines (e.g. `"[plan]"`).
    log_tag: []const u8 = "[plan]",
};

/// What a load's samples hold beside its forwards' plans (`Plans.sample`).
pub const State = struct {
    planned: bool = false,
    masks: Masks = .{},
    tokens: [token_slots]?Arr = @splat(null),
    turn: usize = 0,
    narrow: ArenaHost.NarrowGuard = .{},
    wide: ?core.Wide = null,
    rows_max: u8 = 0,
    /// Maximum solo `.verdict` rows recorded in the narrow arena (`0` falls back to `rows_max`).
    /// Solo verdicts wider than this (e.g. wide BurstEdit `17..64` rows when `joined > 16`) enter `widePhase()`.
    solo_rows_max: u8 = 0,
    draws: u64 = 0,

    pub fn deinit(st: *State) void {
        freeTokens(&st.tokens);
        st.planned = false;
    }
};

pub fn freeTokens(tokens: *[token_slots]?Arr) void {
    fixed_ring.freeSlice(tokens);
}

/// Begins a planned sample execution on the narrow arena (releasing any held wide-arena tail lease via `host`),
/// or opens a pool `widePhase` when `mix.rows` exceeds the planned verify width.
pub fn begin(st: *State, host: *const ArenaHost, s: mlx.mlx_stream, mix: Mix) !bool {
    if (!st.planned) return false;
    // An arena execution is already open: a sample cannot remake its token ring in arena scratch.
    if (plan.current().mode != .off) return false;
    try remakeTokens(st, s);
    const row_cap: u8 = if (mix.entry == .verdict and !mix.grouped and st.solo_rows_max > 0)
        @min(st.rows_max, st.solo_rows_max)
    else
        st.rows_max;
    if (mix.rows > @max(row_cap, 1)) {
        st.wide = core.widePhase();
        return true;
    }
    st.narrow = try host.beginNarrow();
    st.draws += 1;
    return true;
}

fn endWide(st: *State) bool {
    const w = st.wide orelse return false;
    w.end();
    st.wide = null;
    return true;
}

/// Ends the active sample execution.
pub fn end(st: *State) !void {
    if (endWide(st)) return;
    try st.narrow.finish();
}

/// Aborts the active sample execution on error.
pub fn fail(st: *State) void {
    if (endWide(st)) return;
    st.narrow.deinit();
}

/// Keeps a lazy sampled token `lazy` (owned) in the fixed token ring and ends the sample execution.
pub fn token(st: *State, s: mlx.mlx_stream, lazy: Arr) !Arr {
    if (endWide(st)) return lazy;
    const view = kept(st, s, lazy) catch |e| {
        fail(st);
        return e;
    };
    errdefer _ = mlx.mlx_array_free(view);
    try end(st);
    return view;
}

/// Writes a forced token `id` in place into a sole token ring slot without touching the closed pool.
pub fn forced(st: *State, s: mlx.mlx_stream, id: u32) !?Arr {
    if (!st.planned) return null;
    // A fixed token ring slot cannot be remade inside an open arena execution: the caller's `tokenArray(id)` serves.
    if (plan.current().mode != .off and needsRemake(st)) return null;
    try remakeTokens(st, s);
    const turn = try freeToken(st);
    const host = std.mem.bytesAsSlice(u32, try mlx.engine.hostWritable(st.tokens[turn].?));
    host[0] = id;
    var view = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_reshape(&view, st.tokens[turn].?, &[_]c_int{1}, 1, s));
    return view;
}

/// Picks the first sole token ring slot in ring order, or refuses with `SampleTokenBlocksHeld` when all slots have
/// live external views (preventing clobbering a live token or escaping onto the arena).
pub fn freeToken(st: *State) !usize {
    for (0..token_slots) |off| {
        const idx = (st.turn + off) % token_slots;
        const b = st.tokens[idx] orelse continue;
        if (try mlx.engine.sole(b)) {
            st.turn = (idx + 1) % token_slots;
            return idx;
        }
    }
    return error.SampleTokenBlocksHeld;
}

/// Copies `lazy` (owned, freed on every path) into a sole ring slot and returns a view outside the arena preserving
/// `lazy`'s exact shape.
pub fn kept(st: *State, s: mlx.mlx_stream, lazy: Arr) !Arr {
    defer _ = mlx.mlx_array_free(lazy);
    const turn = try freeToken(st);
    // A write that fails inside an execution may leave its block owing arena bytes, which the execution's end
    // reclaims: drop the slot and let `remakeTokens` rebuild it outside an execution.
    errdefer {
        st.turn = turn;
        if (st.tokens[turn]) |b| _ = mlx.mlx_array_free(b);
        st.tokens[turn] = null;
    }
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, lazy, &[_]c_int{1}, 1, s));
    try fixed_ring.writeFixed(&st.tokens[turn], flat, &.{1}, s);
    var view = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(view);
    const sh = mlx.getShape(lazy);
    try mlx.check(mlx.mlx_reshape(&view, st.tokens[turn].?, sh.ptr, sh.len, s));
    return view;
}

pub fn makeTokens(st: *State, s: mlx.mlx_stream) !void {
    freeTokens(&st.tokens);
    st.turn = 0;
    const wide = core.widePhase();
    defer wide.end();
    try fillTokens(st, s);
}

fn fillTokens(st: *State, s: mlx.mlx_stream) !void {
    try fixed_ring.ensureShapeSlice(&st.tokens, &.{1}, .uint32, s);
}

fn remakeTokens(st: *State, s: mlx.mlx_stream) !void {
    if (!needsRemake(st)) return;
    const wide = core.widePhase();
    defer wide.end();
    try fillTokens(st, s);
}

/// Whether any token ring slot is missing, so `remakeTokens` would allocate fixed ring blocks.
fn needsRemake(st: *const State) bool {
    for (st.tokens) |b| if (b == null) return true;
    return false;
}

// ── Probes & Dry Envelope Recording ──

pub const Probe = struct { mix: Mix, other: bool = false };

/// Full cartesian mix sweep for parity tests.
pub fn mixes(gpa: std.mem.Allocator, st: *const State) ![]Mix {
    const suppress = st.masks.suppress != null;
    var list: std.ArrayList(Mix) = .empty;
    errdefer list.deinit(gpa);
    const bools = [_]bool{ false, true };
    for (bools) |greedy| for (bools) |repeat| for (bools) |additive| {
        const base: Mix = .{
            .entry = .step,
            .suppress = suppress,
            .greedy = greedy,
            .repeat = repeat,
            .additive = additive,
        };
        for (bools) |grammar| {
            var step = base;
            step.grammar = grammar;
            try list.append(gpa, step);
            if (st.rows_max == 0) continue;
            for (1..@as(usize, st.rows_max) + 1) |rows| {
                var v = step;
                v.entry = .verdict;
                v.rows = @intCast(rows);
                try list.append(gpa, v);
            }
        }
        var sync = base;
        sync.entry = .sync;
        try list.append(gpa, sync);
    };
    return list.toOwnedSlice(gpa);
}

/// Worst-case envelope mixes probed at load time to size the narrow arena quickly.
/// When `solo_rows_cap > 0`, solo `.verdict` probes are capped at `solo_rows_cap` so architectures whose grouped
/// verify ceiling `st.rows_max` exceeds one request's solo block (e.g. `rows_max = 32` with solo
/// `ring_slack = 16`) keep solo envelopes within per-request logits/ids storage while `recordGroupedVerdicts`
/// covers grouped rows up to `st.rows_max`.
pub fn envelopeMixes(gpa: std.mem.Allocator, st: *const State, comptime probe_grammar_off: bool, comptime solo_rows_cap: usize) ![]Mix {
    const suppress = st.masks.suppress != null;
    const solo_max: u8 = if (solo_rows_cap > 0) @min(st.rows_max, @as(u8, @intCast(solo_rows_cap))) else st.rows_max;
    var list: std.ArrayList(Mix) = .empty;
    errdefer list.deinit(gpa);
    const grammars: []const bool = if (probe_grammar_off) &.{ false, true } else &.{true};
    for ([_]bool{ false, true }) |greedy| {
        for (grammars) |grammar| {
            try list.append(gpa, .{
                .entry = .step,
                .suppress = suppress,
                .greedy = greedy,
                .repeat = true,
                .additive = true,
                .grammar = grammar,
            });
            if (solo_max > 0) {
                try list.append(gpa, .{
                    .entry = .verdict,
                    .rows = 1,
                    .suppress = suppress,
                    .greedy = greedy,
                    .repeat = true,
                    .additive = true,
                    .grammar = grammar,
                });
                if (solo_max > 1) {
                    try list.append(gpa, .{
                        .entry = .verdict,
                        .rows = solo_max,
                        .suppress = suppress,
                        .greedy = greedy,
                        .repeat = true,
                        .additive = true,
                        .grammar = grammar,
                    });
                }
            }
        }
        try list.append(gpa, .{
            .entry = .sync,
            .suppress = suppress,
            .greedy = greedy,
            .repeat = true,
            .additive = true,
        });
    }
    return list.toOwnedSlice(gpa);
}

pub fn Inputs(comptime max_verdict_rows: usize) type {
    return struct {
        gpa: std.mem.Allocator,
        logits: Arr,
        masks: ?[]bool = null,
        sampling: sampler.SamplingParams,
        generated: []const u32,
        ids: [max_verdict_rows]u32 = undefined,

        pub fn deinit(in: *@This()) void {
            _ = mlx.mlx_array_free(in.logits);
            if (in.masks) |b| in.gpa.free(b);
        }
    };
}

const few_ids = [_]u32{ 1, 2, 3 };
const many_ids: [40]u32 = @splat(7);

pub fn makeInputs(
    comptime max_verdict_rows: usize,
    comptime flat_logits: bool,
    logits_block: Arr,
    vocab_size: usize,
    s: mlx.mlx_stream,
    st: *const State,
    gpa: std.mem.Allocator,
    probe: Probe,
) !Inputs(max_verdict_rows) {
    const mix = probe.mix;
    const vocab: c_int = @intCast(vocab_size);
    const rows: c_int = mix.rows;
    var head = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(head);
    const stop: [2]c_int = if (flat_logits) .{ rows * vocab, 1 } else .{ rows, vocab };
    try mlx.check(mlx.mlx_slice(&head, logits_block, &[_]c_int{ 0, 0 }, 2, &stop, 2, &[_]c_int{ 1, 1 }, 2, s));
    var in: Inputs(max_verdict_rows) = .{
        .gpa = gpa,
        .logits = mlx.mlx_array_new(),
        .sampling = .{ .draw_root = 1 },
        .generated = if (probe.other) &many_ids else &few_ids,
    };
    errdefer in.deinit();
    try mlx.check(mlx.mlx_reshape(&in.logits, head, &[_]c_int{ 1, rows, vocab }, 3, s));
    if (comptime max_verdict_rows > 0) {
        for (&in.ids, 0..) |*id, i| id.* = @intCast(i + 1);
    }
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
        in.masks = try gpa.alloc(bool, @as(usize, mix.rows) * vocab_size);
        @memset(in.masks.?, true);
    }
    return in;
}

/// Records one dry pass of `draw_fn(ctx, st, &in, probe.mix)` under `fill`, isolating the token ring during probing.
pub fn recordPass(
    comptime max_verdict_rows: usize,
    comptime cfg: TokenConfig,
    st: *State,
    logits_block: Arr,
    vocab_size: usize,
    s: mlx.mlx_stream,
    gpa: std.mem.Allocator,
    probe: Probe,
    fill: core.Fill,
    ctx: anytype,
    comptime draw_fn: anytype,
) !plan_trace.Trace {
    var in = try makeInputs(max_verdict_rows, cfg.flat_logits, logits_block, vocab_size, s, st, gpa, probe);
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
        try makeTokens(st, s);
    }
    var rec = plan.Recorder.begin(gpa);
    defer rec.deinit();
    {
        try core.beginRecording(.{ .dry = .{ .driver = &driver, .fill = fill } }, &rec);
        defer core.endRecording() catch {};
        (try draw_fn(ctx, st, &in, probe.mix)).deinit();
    }
    return rec.end() catch |e| {
        if (e == error.PlanEscape) {
            const at = rec.escape.?;
            log.err("{s} PlanEscape in sample {t} rows={d} at ordinal {d} ({d} B)\n", .{
                cfg.log_tag,
                probe.mix.entry,
                probe.mix.rows,
                at,
                rec.asks.items[at].bytes,
            });
        }
        return e;
    };
}

/// Records `probe` under `.zeros` and `.ramp` fills, verifying readbacks never steer allocation shapes.
pub fn recordChecked(
    comptime max_verdict_rows: usize,
    comptime cfg: TokenConfig,
    st: *State,
    logits_block: Arr,
    vocab_size: usize,
    s: mlx.mlx_stream,
    gpa: std.mem.Allocator,
    probe: Probe,
    ctx: anytype,
    comptime draw_fn: anytype,
) !plan_trace.Trace {
    var zeros = try recordPass(max_verdict_rows, cfg, st, logits_block, vocab_size, s, gpa, probe, .zeros, ctx, draw_fn);
    errdefer zeros.deinit();
    var ramp = try recordPass(max_verdict_rows, cfg, st, logits_block, vocab_size, s, gpa, probe, .ramp, ctx, draw_fn);
    defer ramp.deinit();
    if (plan_trace.firstDifference(zeros.view(), ramp.view())) |d| {
        log.err("{s} a sample ({t}, {d} rows) records two shapes under two fills ({t} at {d})\n", .{
            cfg.log_tag,
            probe.mix.entry,
            probe.mix.rows,
            d.what,
            d.at,
        });
        return error.PlanReadbackSteers;
    }
    return zeros;
}

/// Initializes `st` (settling sampler draw kernels and allocating the fixed token ring) without running dry probes,
/// used when a verified cached plan envelope supplies `narrow_need`.
pub fn initState(
    comptime cfg: TokenConfig,
    st: *State,
    vocab_size: usize,
    s: mlx.mlx_stream,
    masks: Masks,
    rows_max: u8,
) !void {
    st.* = .{ .planned = true, .masks = masks, .rows_max = rows_max };
    errdefer st.deinit();
    try sampler_draw.settle(vocab_size, .float32, s);
    if (comptime cfg.settle_bf16) try sampler_draw.settle(vocab_size, .bfloat16, s);
    try makeTokens(st, s);
}

/// Settles sampler draw kernels, creates the token ring, dry-probes all worst-case envelopes, and folds demand into
/// `narrow_need`.
pub fn recordEnvelopes(
    comptime max_verdict_rows: usize,
    comptime cfg: TokenConfig,
    st: *State,
    narrow_need: *plan.region.Need,
    alignment: u64,
    guard: u64,
    logits_block: Arr,
    vocab_size: usize,
    s: mlx.mlx_stream,
    gpa: std.mem.Allocator,
    masks: Masks,
    rows_max: u8,
    ctx: anytype,
    comptime draw_fn: anytype,
) !void {
    const t0 = load_clock.now();
    try initState(cfg, st, vocab_size, s, masks, rows_max);
    st.solo_rows_max = if (max_verdict_rows > 0) @min(rows_max, @as(u8, @intCast(max_verdict_rows))) else rows_max;
    errdefer st.deinit();
    const envs = try envelopeMixes(gpa, st, cfg.probe_grammar_off, max_verdict_rows);
    defer gpa.free(envs);
    var sample_need: plan.region.Need = .{};
    for (envs) |mix| {
        for ([_]bool{ false, true }) |other| {
            var tr = try recordChecked(max_verdict_rows, cfg, st, logits_block, vocab_size, s, gpa, .{ .mix = mix, .other = other }, ctx, draw_fn);
            defer tr.deinit();
            sample_need = sample_need.max(try plan.region.needWithGuard(gpa, &tr, alignment, guard));
        }
    }
    narrow_need.* = narrow_need.max(sample_need);
    const ms = (load_clock.now() - t0) / std.time.ns_per_ms;
    log.info("{s} samples: {d} envelopes, verdicts to {d} rows; scratch {d} KB, host ring {d} KB in {d} ms\n", .{
        cfg.log_tag,
        envs.len,
        st.rows_max,
        sample_need.scratch >> 10,
        sample_need.host >> 10,
        ms,
    });
}

/// Draw output union for architectures with speculative round verdicts.
pub fn DrawnWith(comptime Verdict: type) type {
    return union(enum) {
        step: Arr,
        sync: sampler.SampleResult,
        verdict: Verdict,

        pub fn deinit(d: @This()) void {
            switch (d) {
                .step => |a| _ = mlx.mlx_array_free(a),
                .sync, .verdict => {},
            }
        }
    };
}

/// Shared sample/sync/verdict draw probe executor over a `drafter_round` module (`Rounds`).
pub fn drawWith(
    comptime max_verdict_rows: usize,
    comptime Rounds: type,
    comptime mix_err: anyerror,
    s: mlx.mlx_stream,
    st: *State,
    in: *const Inputs(max_verdict_rows),
    mix: Mix,
) !DrawnWith(Rounds.Verdict) {
    switch (mix.entry) {
        .step => {
            const step: sampler.Step = .{
                .logits = in.logits,
                .sampling = in.sampling,
                .generated = in.generated,
                .grammar = if (in.masks) |b| b else null,
            };
            if (!std.meta.eql(step.mix(), mix)) return mix_err;
            return .{ .step = try kept(st, s, try sampler.sampleStep(std.heap.page_allocator, step, s)) };
        },
        .sync => {
            if (!std.meta.eql(sampler.syncMix(in.sampling, in.generated), mix)) return mix_err;
            return .{ .sync = try sampler.sampleToken(in.logits, in.sampling, in.generated, s) };
        },
        .verdict => {
            const v: Rounds.VerdictIn = .{
                .logits = in.logits,
                .ids = in.ids[0..mix.rows],
                .sampling = in.sampling,
                .committed = if (mix.repeat or mix.additive) in.generated else null,
                .masks = if (in.masks) |b| b else null,
                .streams = .{ .ops = s, .greedy = s, .draws = s },
            };
            if (!std.meta.eql(v.mix(), mix)) return mix_err;
            return .{ .verdict = try Rounds.verdictOf(v) };
        },
    }
}

/// Fills `out` with strictly ascending verify cut widths `[2, 3, 4, ...]` up to `v_max` whose sum fits `cap`.
pub fn fillAscendingCuts(cap: usize, v_max: usize, out: []usize) usize {
    var n: usize = 0;
    var rem = cap;
    var w: usize = 2;
    while (w <= v_max and w <= rem and n < out.len) : (w += 1) {
        out[n] = w;
        n += 1;
        rem -= w;
    }
    return n;
}

const GroupVerdictMode = enum { sampled, greedy, mixed };

fn recordGroupedVerdictPass(
    comptime max_verdict_rows: usize,
    comptime cfg: TokenConfig,
    comptime Rounds: type,
    logits_block: Arr,
    vocab_size: usize,
    s: mlx.mlx_stream,
    cuts: []const usize,
    masks: Masks,
    gpa: std.mem.Allocator,
    fill: core.Fill,
    mode: GroupVerdictMode,
) !plan_trace.Trace {
    const vocab: c_int = @intCast(vocab_size);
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
        var lvs: [max_verdict_rows]Rounds.LazyVerdict = @splat(.{});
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
            lvs[vi] = try Rounds.verdictBegin(.{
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
                cfg.log_tag,
                n_slots,
                at,
                rec.asks.items[at].bytes,
            });
        }
        return e;
    };
}

fn recordGroupedVerdictChecked(
    comptime max_verdict_rows: usize,
    comptime cfg: TokenConfig,
    comptime Rounds: type,
    logits_block: Arr,
    vocab_size: usize,
    s: mlx.mlx_stream,
    gpa: std.mem.Allocator,
    narrow_need: *plan.region.Need,
    alignment: u64,
    guard: u64,
    cuts: []const usize,
    masks: Masks,
    mode: GroupVerdictMode,
) !void {
    var zeros = try recordGroupedVerdictPass(max_verdict_rows, cfg, Rounds, logits_block, vocab_size, s, cuts, masks, gpa, .zeros, mode);
    defer zeros.deinit();
    var ramp = try recordGroupedVerdictPass(max_verdict_rows, cfg, Rounds, logits_block, vocab_size, s, cuts, masks, gpa, .ramp, mode);
    defer ramp.deinit();
    if (plan_trace.firstDifference(zeros.view(), ramp.view())) |d| {
        log.err("{s} grouped verdict ({d} slots) records two shapes under two fills ({t} at {d})\n", .{
            cfg.log_tag,
            cuts.len,
            d.what,
            d.at,
        });
        return error.PlanReadbackSteers;
    }
    narrow_need.* = narrow_need.max(try plan.region.needWithGuard(gpa, &zeros, alignment, guard));
}

/// Maximum verdict rows sized into the narrow sample arena (`solo_max` solo, `joined` grouped up to `max_group_rows`).
pub fn sampleRowsMax(
    has_drafter: bool,
    solo_max: usize,
    joined: usize,
    logits_rows: c_int,
    max_group_rows: usize,
) u8 {
    if (!has_drafter) return 0;
    const group: usize = if (joined > 1 and logits_rows >= 2) @min(joined, max_group_rows) else 0;
    return @intCast(@max(solo_max, group));
}

/// Grouped verdict `(cap, v_max)` bounds for `recordGroupedVerdicts`.
pub fn groupedVerdictCaps(
    drafts: usize,
    verify_rows_max: usize,
    joined: usize,
    logits_rows: c_int,
    max_group_rows: usize,
) struct { cap: usize, v_max: usize } {
    const cap = @min(joined, max_group_rows);
    const v_max = @min(
        @min(drafts + 1, verify_rows_max),
        @min(cap, @as(usize, @intCast(@max(logits_rows, 0)))),
    );
    return .{ .cap = cap, .v_max = v_max };
}

fn recordJoinedSamplesPass(
    log_tag: []const u8,
    logits_block: Arr,
    vocab_size: usize,
    s: mlx.mlx_stream,
    n_rows: usize,
    masks: Masks,
    gpa: std.mem.Allocator,
    fill: core.Fill,
    batched: bool,
    greedy: bool,
) !plan_trace.Trace {
    std.debug.assert(n_rows <= token_slots);
    const vocab: c_int = @intCast(vocab_size);
    var logits_views: [token_slots]Arr = @splat(mlx.mlx_array_new());
    defer for (logits_views[0..n_rows]) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    for (0..n_rows) |i| {
        var row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row);
        try mlx.check(mlx.mlx_slice(&row, logits_block, &[_]c_int{ @intCast(i), 0 }, 2, &[_]c_int{ @intCast(i + 1), vocab }, 2, &[_]c_int{ 1, 1 }, 2, s));
        try mlx.check(mlx.mlx_reshape(&logits_views[i], row, &[_]c_int{ 1, 1, vocab }, 3, s));
    }
    var params: [token_slots]sampler.SamplingParams = undefined;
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
            var lazies: [token_slots]Arr = @splat(mlx.mlx_array_new());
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
                log_tag,
                n_rows,
                batched,
                at,
                rec.asks.items[at].bytes,
            });
        }
        return e;
    };
}

fn recordJoinedSamplesChecked(
    log_tag: []const u8,
    logits_block: Arr,
    vocab_size: usize,
    s: mlx.mlx_stream,
    gpa: std.mem.Allocator,
    narrow_need: *plan.region.Need,
    alignment: u64,
    guard: u64,
    n_rows: usize,
    masks: Masks,
    batched: bool,
    greedy: bool,
) !void {
    var zeros = try recordJoinedSamplesPass(log_tag, logits_block, vocab_size, s, n_rows, masks, gpa, .zeros, batched, greedy);
    defer zeros.deinit();
    var ramp = try recordJoinedSamplesPass(log_tag, logits_block, vocab_size, s, n_rows, masks, gpa, .ramp, batched, greedy);
    defer ramp.deinit();
    if (plan_trace.firstDifference(zeros.view(), ramp.view())) |d| {
        log.err("{s} joined sample ({d} rows, batched={any}) records two shapes under two fills ({t} at {d})\n", .{
            log_tag,
            n_rows,
            batched,
            d.what,
            d.at,
        });
        return error.PlanReadbackSteers;
    }
    narrow_need.* = narrow_need.max(try plan.region.needWithGuard(gpa, &zeros, alignment, guard));
}

/// Maximum joined decode rows probed by `recordJoinedSamples` and eligible for batched narrow sampling:
/// bounded by `joined`, `logits_rows`, `max_rows_cap`, `token_slots`, and (when set) `sample_rows_max`.
/// Returns 0 when fewer than 2 rows can be batched.
pub fn joinedSampleCap(
    joined: usize,
    logits_rows: c_int,
    sample_rows_max: u8,
    max_rows_cap: usize,
) usize {
    if (joined < 2 or logits_rows < 2) return 0;
    const logits_cap: usize = @intCast(logits_rows);
    const row_cap: usize = if (sample_rows_max >= 2) @min(@as(usize, sample_rows_max), logits_cap) else logits_cap;
    const n_rows = @min(@min(joined, @min(max_rows_cap, token_slots)), row_cap);
    return if (n_rows < 2) 0 else n_rows;
}

/// Measures worst-case batched and heterogeneous joined-row sampling envelopes and folds demand
/// into `narrow_need`.
pub fn recordJoinedSamples(
    log_tag: []const u8,
    logits_block: Arr,
    vocab_size: usize,
    s: mlx.mlx_stream,
    gpa: std.mem.Allocator,
    narrow_need: *plan.region.Need,
    alignment: u64,
    guard: u64,
    joined: usize,
    logits_rows: c_int,
    sample_rows_max: u8,
    max_rows_cap: usize,
    masks: Masks,
) !void {
    const n_rows = joinedSampleCap(joined, logits_rows, sample_rows_max, max_rows_cap);
    if (n_rows < 2) return;
    try recordJoinedSamplesChecked(log_tag, logits_block, vocab_size, s, gpa, narrow_need, alignment, guard, n_rows, masks, true, false);
    try recordJoinedSamplesChecked(log_tag, logits_block, vocab_size, s, gpa, narrow_need, alignment, guard, n_rows, masks, true, true);
    const n_hetero = @min(n_rows, token_slots / 2);
    try recordJoinedSamplesChecked(log_tag, logits_block, vocab_size, s, gpa, narrow_need, alignment, guard, n_hetero, masks, false, false);
}

/// Measures worst-case grouped speculative verdict demand across max-slot (`cap / 2` x 2), ascending-cut
/// (`[2, 3, 4, ...]`), and `[2, v_max]` envelopes under `.sampled`, `.greedy`, and `.mixed` modes, folding into
/// `narrow_need`.
pub fn recordGroupedVerdicts(
    comptime max_verdict_rows: usize,
    comptime cfg: TokenConfig,
    comptime Rounds: type,
    logits_block: Arr,
    vocab_size: usize,
    s: mlx.mlx_stream,
    gpa: std.mem.Allocator,
    narrow_need: *plan.region.Need,
    alignment: u64,
    guard: u64,
    cap: usize,
    v_max: usize,
    masks: Masks,
) !void {
    if (cap < 4 or v_max < 2) return;
    std.debug.assert(cap <= max_verdict_rows and v_max <= max_verdict_rows);

    // 1. Max verifying slots (`cap / 2` x 2 rows): worst-case host ring asks and simultaneous `LazyVerdict` count.
    var max_slots_cuts: [max_verdict_rows]usize = undefined;
    const n_max = cap / 2;
    @memset(max_slots_cuts[0..n_max], 2);
    for ([_]GroupVerdictMode{ .sampled, .greedy, .mixed }) |mode| {
        try recordGroupedVerdictChecked(max_verdict_rows, cfg, Rounds, logits_block, vocab_size, s, gpa, narrow_need, alignment, guard, max_slots_cuts[0..n_max], masks, mode);
    }

    // 1b. Max wide verifying slots (`(cap / v_max)` x `v_max` rows): covers full-block wide grouped rounds (e.g. 32 x 6 = 192).
    if (v_max > 2) {
        const n_wide = cap / v_max;
        if (n_wide >= 2) {
            @memset(max_slots_cuts[0..n_wide], v_max);
            for ([_]GroupVerdictMode{ .sampled, .greedy, .mixed }) |mode| {
                try recordGroupedVerdictChecked(max_verdict_rows, cfg, Rounds, logits_block, vocab_size, s, gpa, narrow_need, alignment, guard, max_slots_cuts[0..n_wide], masks, mode);
            }
        }
    }

    // 2. Strictly ascending cuts `[2, 3, 4, ...]` up to `v_max`: each slot misses earlier scratch gaps.
    var asc_cuts: [max_verdict_rows]usize = undefined;
    const n_asc = fillAscendingCuts(cap, v_max, &asc_cuts);
    if (n_asc >= 2) {
        for ([_]GroupVerdictMode{ .sampled, .greedy, .mixed }) |mode| {
            try recordGroupedVerdictChecked(max_verdict_rows, cfg, Rounds, logits_block, vocab_size, s, gpa, narrow_need, alignment, guard, asc_cuts[0..n_asc], masks, mode);
        }
    }
    if (n_asc == 0 or (asc_cuts[n_asc - 1] < v_max and 2 + v_max <= cap)) {
        const pair = [2]usize{ 2, v_max };
        for ([_]GroupVerdictMode{ .sampled, .greedy, .mixed }) |mode| {
            try recordGroupedVerdictChecked(max_verdict_rows, cfg, Rounds, logits_block, vocab_size, s, gpa, narrow_need, alignment, guard, &pair, masks, mode);
        }
    }
}
