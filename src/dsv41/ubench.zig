//! DeepSeek-V4.1-Flash's indexer, attention span and top-k kernels at the release's shapes (32 index heads x 128,
//! top-512, blocks of 8; 64 attention heads x 512, window 128), on synthetic rows: the decode indexer's stages, the
//! indexer's and the row stores' working set, the attention span arms, and the decode top-k. Run by `sushi-ubench`,
//! never by a test.
const std = @import("std");
const arch_msl = @import("msl.zig");
const mlx = @import("../tensor.zig");
const io_util = @import("../io_util.zig");
const report = @import("../ubench_report.zig");
const cfg_mod = @import("dsv41_config.zig");
const sc_mod = @import("dsv41_scope.zig");
const qat_mod = @import("dsv41_qat.zig");
const kernels = @import("dsv41_kernels.zig");
const w_mod = @import("dsv41_weights.zig");
const mla = @import("dsv41_mla.zig");
const store_mod = @import("dsv41_store.zig");
const trellis_ubench = @import("sushi_trellis_ubench").ubench;

const ubench_joined = @import("ubench_joined.zig");

pub const benches = [_]report.Bench{ index_decode, index_peak, index_block_peak, rows_growth, attn_span, attn_decode, picks_span, attn_epilogue, picks_glue, topk, topk_splits, hc_expand, hc_expand_decode, hc_stages, launch_fusions, markov_chain, reduce_expand, settle_redo, seg_ffn_decode, ubench_joined.bench, ubench_joined.shape_bench, @import("ubench_experts.zig").bench };

const A = sc_mod.A;
const Scope = sc_mod.Scope;
const none = sc_mod.none;
const ci = sc_mod.ci;
const evalAll = sc_mod.evalAll;

const alloc = std.heap.page_allocator;
const neg_inf = -std.math.inf(f32);

fn io() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}

fn axisInts(run: *const report.Run, name: []const u8, out: []usize) ![]const usize {
    const values = run.axis(name);
    for (values, 0..) |text, i| out[i] = try std.fmt.parseInt(usize, text, 10);
    return out[0..values.len];
}

fn listed(values: []const []const u8, v: []const u8) bool {
    for (values) |x| if (std.mem.eql(u8, x, v)) return true;
    return false;
}

/// The lowest and highest peak over a bench's samples: a peak read once is raised by when freed buffers are
/// released, so the floor and the worst case differ from run to run.
const Range = struct {
    lo: usize = std.math.maxInt(usize),
    hi: usize = 0,

    fn add(r: *Range, v: usize) void {
        r.lo = @min(r.lo, v);
        r.hi = @max(r.hi, v);
    }

    fn metrics(r: Range, run: *report.Run, arm: []const u8, name: []const u8) !void {
        if (!run.hasArm(arm)) return;
        const lo = try std.fmt.allocPrint(run.a, "{s} min", .{name});
        const hi = try std.fmt.allocPrint(run.a, "{s} max", .{name});
        try run.metric(arm, lo, "MB", mb(r.lo));
        try run.metric(arm, hi, "MB", mb(r.hi));
    }
};

/// MLX bytes beyond the active ones that a sample's builds and evaluations hold at their peak.
const Peak = struct {
    active: usize = 0,

    fn begin(gpu: mlx.mlx_stream) Peak {
        _ = mlx.mlx_synchronize(gpu);
        _ = mlx.mlx_clear_cache();
        _ = mlx.mlx_reset_peak_memory();
        var p: Peak = .{};
        _ = mlx.mlx_get_active_memory(&p.active);
        return p;
    }

    fn end(p: Peak) usize {
        var pk: usize = 0;
        _ = mlx.mlx_get_peak_memory(&pk);
        return pk -| p.active;
    }
};

fn mb(bytes: usize) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 20);
}

// ── dsv41.index_decode ──────────────────────────────────────────────────

pub const index_decode: report.Bench = .{
    .name = "dsv41.index_decode",
    .scope = .dsv41,
    .what = "a decode block's indexer stages over packed keys: scores (scalar and integer matrix kernels), a later layer's gather of the candidate blocks (both), candidate mask applied, top-512, candidate-source blocks, scores + top-k",
    .unit = .us,
    .steps = 1,
    .axes = &.{
        .{ .name = "keys", .values = &.{ "32768", "131072", "524288", "1048576" } },
        .{ .name = "rows", .values = &.{ "1", "4", "6", "16" } },
    },
    .arms = &.{ "scores", "scores_nax", "gather", "gather_nax", "mask", "topk", "cand", "scores_topk" },
    .ref = "scores",
    .run = runIndexDecode,
};

const IndexStage = enum { scores, scores_nax, gather, gather_nax, mask, topk, cand, scores_topk };

const IndexDecode = struct {
    gpu: mlx.mlx_stream,
    nb: usize,
    L: usize,
    q: A,
    w: A,
    lens: A,
    codes: A,
    scl: A,
    ids: A,
    mode: qat_mod.Qat,
    group: usize,
    full: A,
    mask: A,
    masked: A,
};

fn sampleIndexDecode(c: *const IndexDecode, arm: usize) anyerror!f64 {
    var t = Scope.plain(alloc, c.gpu);
    defer t.deinit();
    var sw = io_util.Stopwatch.init(io());
    switch (@as(IndexStage, @fromBackingInt(@intCast(arm)))) {
        .scores => try evalAll(&.{try kernels.indexScoresPacked(&t, c.q, c.codes, c.scl, c.w, 0.01, c.nb - c.L, 1, c.mode, c.group)}),
        .scores_nax => try evalAll(&.{try kernels.indexScoresPackedNax(&t, c.q, c.codes, c.scl, c.w, 0.01, c.nb - c.L, 1, c.mode, c.group)}),
        .gather => try evalAll(&.{try kernels.indexScoresGather(&t, c.q, c.codes, c.scl, c.w, 0.01, c.nb - c.L, 1, c.mode, c.group, c.ids, 8)}),
        .gather_nax => try evalAll(&.{try kernels.indexScoresGatherNax(&t, c.q, c.codes, c.scl, c.w, 0.01, c.nb - c.L, 1, c.mode, c.group, c.ids, 8)}),
        .mask => {
            var o = mlx.mlx_array_new();
            const rep = try t.res(mlx.mlx_repeat_axis(&o, c.mask, 8, -1, t.s), &o);
            try evalAll(&.{try t.where(try t.slice(rep, -1, 0, c.nb), c.full, try t.f(neg_inf))});
        },
        .topk => try evalAll(&.{try w_mod.topkRows(&t, true, c.masked, 512)}),
        .cand => try evalAll(&.{try mla.candidateBlocks(&t, true, null, 0, c.full, c.lens, 8, 2048)}),
        .scores_topk => {
            const scores = try kernels.indexScoresPacked(&t, c.q, c.codes, c.scl, c.w, 0.01, c.nb - c.L, 1, c.mode, c.group);
            try evalAll(&.{try w_mod.topkRows(&t, true, scores, 512)});
        },
    }
    return @floatFromInt(sw.read());
}

fn runIndexDecode(run: *report.Run) anyerror!void {
    const gpu = mlx.gpuStream();
    var keys_buf: [8]usize = undefined;
    var rows_buf: [8]usize = undefined;
    for (try axisInts(run, "keys", &keys_buf)) |nb| {
        var sc = Scope.plain(alloc, gpu);
        defer sc.deinit();
        var rows = try mla.streamKeys(&sc, nb, 4096, 0x4d0);
        defer rows.deinit();
        const pk = rows.pack.?;
        for (try axisInts(run, "rows", &rows_buf)) |L| {
            if (!kernels.indexNaxFits(pk.mode, pk.group, 32, 128)) return error.NoMatrixUnits;
            const q = try qat_mod.qat(&sc, try sc.astype(try mla.sc_mod_randn(&sc, &.{ ci(L), 32, 128 }, 0x5d0), .float32), pk.mode, pk.group);
            const w = try sc.astype(try mla.sc_mod_randn(&sc, &.{ ci(L), 32 }, 0x6d0), .bfloat16);
            const lens_h = try alloc.alloc(i32, L);
            defer alloc.free(lens_h);
            for (lens_h, 0..) |*v, i| v.* = @intCast(nb - L + i + 1);
            const lens = try sc.ints(lens_h, &.{ ci(L), 1 });
            const codes = try sc.slice(rows.buf.array, 0, 0, nb);
            const scl = try sc.slice(rows.sbuf.array, 0, 0, nb);
            const full = try kernels.indexScoresPacked(&sc, q, codes, scl, w, 0.01, nb - L, 1, pk.mode, pk.group);
            const mask = try mla.candidateBlocks(&sc, true, null, 0, full, lens, 8, 2048);
            if (mask.ctx == null) return error.KeysUnderTheCandidateBlocks;
            const ids = try mla.candidateBlockIds(&sc, true, null, 0, full, lens, 8, 2048);
            const nax = try kernels.indexScoresPackedNax(&sc, q, codes, scl, w, 0.01, nb - L, 1, pk.mode, pk.group);
            if (!std.mem.eql(u8, std.mem.sliceAsBytes(try sc_mod.hostF32(full)), std.mem.sliceAsBytes(try sc_mod.hostF32(nax)))) return error.NaxScoresDiffer;
            const gather = try kernels.indexScoresGather(&sc, q, codes, scl, w, 0.01, nb - L, 1, pk.mode, pk.group, ids, 8);
            const gather_nax = try kernels.indexScoresGatherNax(&sc, q, codes, scl, w, 0.01, nb - L, 1, pk.mode, pk.group, ids, 8);
            if (!std.mem.eql(u8, std.mem.sliceAsBytes(try sc_mod.hostF32(gather)), std.mem.sliceAsBytes(try sc_mod.hostF32(gather_nax)))) return error.NaxGatherDiffers;
            var o = mlx.mlx_array_new();
            const rep = try sc.res(mlx.mlx_repeat_axis(&o, mask, 8, -1, sc.s), &o);
            const masked = try sc.where(try sc.slice(rep, -1, 0, nb), full, try sc.f(neg_inf));
            try evalAll(&.{ q, w, lens, codes, scl, ids, full, mask, masked });
            const c: IndexDecode = .{ .gpu = gpu, .nb = nb, .L = L, .q = q, .w = w, .lens = lens, .codes = codes, .scl = scl, .ids = ids, .mode = pk.mode, .group = pk.group, .full = full, .mask = mask, .masked = masked };
            const label = try std.fmt.allocPrint(run.a, "keys {d} rows {d}", .{ nb, L });
            try run.interleave(label, &c, sampleIndexDecode);
        }
    }
}

// ── dsv41.index_peak ────────────────────────────────────────────────────

pub const index_peak: report.Bench = .{
    .name = "dsv41.index_peak",
    .scope = .dsv41,
    .what = "one wide span's indexer at the release shapes: the whole scores against the streamed top-k, MLX peak beyond the inputs",
    .unit = .ms,
    .steps = 1,
    .axes = &.{
        .{ .name = "span", .values = &.{ "enc", "ced" }, .numeric = false },
        .{ .name = "ctx", .values = &.{ "16384", "65536", "262144", "524288", "1048576" } },
    },
    .arms = &.{ "whole", "streamed" },
    .ref = "whole",
    .run = runIndexPeak,
};

const SpanArgs = struct { rows: *const store_mod.Rows, nb: usize, q: A, w: A, wscale: f32, p0: usize, r: usize, k: usize, bs: usize, with_blocks: bool, lens: A };

const SpanSample = struct { gpu: mlx.mlx_stream, a: SpanArgs, tile: usize, peak: [2]Range = @splat(.{}) };

fn sampleSpan(c: *SpanSample, arm: usize) anyerror!f64 {
    const p = Peak.begin(c.gpu);
    var t = Scope.plain(alloc, c.gpu);
    defer t.deinit();
    const a = c.a;
    var sw = io_util.Stopwatch.init(io());
    if (arm == 0) {
        const keys = try a.rows.rows(&t, a.nb);
        const scores = try mla.indexScores(&t, true, a.q, keys, a.w, a.wscale, a.p0, a.r);
        const idx = try w_mod.topkRows(&t, true, scores, a.k);
        try evalAll(&.{ idx, if (a.with_blocks) try mla.candidateBlocks(&t, true, null, 0, scores, a.lens, a.bs, 2048) else idx });
    } else {
        const got = try mla.indexStream(&t, a.rows, a.nb, a.q, a.w, a.wscale, a.p0, a.r, a.k, c.tile, none, a.bs, if (a.with_blocks) 2048 else 0, a.lens);
        try evalAll(&.{ got.idx, if (a.with_blocks) got.cand else got.idx });
    }
    const ns = sw.read();
    c.peak[arm].add(p.end());
    return @floatFromInt(ns);
}

fn runIndexPeak(run: *report.Run) anyerror!void {
    const gpu = mlx.gpuStream();
    const tile: usize = @intCast(cfg_mod.index_stream_tile);
    var ctx_buf: [8]usize = undefined;
    // Encoder owners (ratio 2, the 256-row span) and decoder owners (ratio 1, the 128-row CED tail).
    const Span = struct { name: []const u8, L: usize, r: usize };
    for ([_]Span{ .{ .name = "enc", .L = 256, .r = 2 }, .{ .name = "ced", .L = 128, .r = 1 } }) |g| {
        if (!listed(run.axis("span"), g.name)) continue;
        for (try axisInts(run, "ctx", &ctx_buf)) |ctx| {
            const nb = ctx / g.r;
            var sc = Scope.plain(alloc, gpu);
            defer sc.deinit();
            var rows = try mla.streamKeys(&sc, nb, 4096, 0x4d0);
            defer rows.deinit();
            const q = try sc.astype(try mla.sc_mod_randn(&sc, &.{ ci(g.L), 32, 128 }, 0x5d0), .float32);
            const w = try sc.astype(try mla.sc_mod_randn(&sc, &.{ ci(g.L), 32 }, 0x6d0), .bfloat16);
            const lens_h = try alloc.alloc(i32, g.L);
            defer alloc.free(lens_h);
            for (lens_h, 0..) |*v, i| v.* = @intCast((ctx - g.L + i + 1) / g.r);
            const lens = try sc.ints(lens_h, &.{ ci(g.L), 1 });
            try evalAll(&.{ q, w, rows.buf.array, rows.sbuf.array, lens });
            const a: SpanArgs = .{ .rows = &rows, .nb = nb, .q = q, .w = w, .wscale = 0.01, .p0 = ctx - g.L, .r = g.r, .k = 512, .bs = 8, .with_blocks = nb / 8 > 2048, .lens = lens };
            var c: SpanSample = .{ .gpu = gpu, .a = a, .tile = tile };
            const label = try std.fmt.allocPrint(run.a, "{s} ctx {d}", .{ g.name, ctx });
            try run.interleave(label, &c, sampleSpan);
            try c.peak[0].metrics(run, "whole", "peak");
            try c.peak[1].metrics(run, "streamed", "peak");
        }
    }
}

// ── dsv41.index_block_peak ──────────────────────────────────────────────

pub const index_block_peak: report.Bench = .{
    .name = "dsv41.index_block_peak",
    .scope = .dsv41,
    .what = "a 16-row decode or verify block's indexer over every packed key, with and without the candidate mask a later layer applies: MLX peak beyond the inputs",
    .unit = .ms,
    .steps = 1,
    .axes = &.{.{ .name = "ctx", .values = &.{ "65536", "262144", "524288", "1048576" } }},
    .arms = &.{ "packed", "masked" },
    .ref = "packed",
    .run = runIndexBlockPeak,
};

const block_rows = 16;

const BlockSample = struct { gpu: mlx.mlx_stream, a: SpanArgs, mask: A, peak: [2]Range = @splat(.{}) };

fn sampleBlock(c: *BlockSample, arm: usize) anyerror!f64 {
    const p = Peak.begin(c.gpu);
    var t = Scope.plain(alloc, c.gpu);
    defer t.deinit();
    const a = c.a;
    const pk = a.rows.pack.?;
    var sw = io_util.Stopwatch.init(io());
    var scores = try kernels.indexScoresPacked(&t, a.q, try t.slice(a.rows.buf.array, 0, 0, a.nb), try t.slice(a.rows.sbuf.array, 0, 0, a.nb), a.w, a.wscale, a.p0, a.r, pk.mode, pk.group);
    if (arm == 1) {
        var o = mlx.mlx_array_new();
        const rep = try t.res(mlx.mlx_repeat_axis(&o, c.mask, ci(a.bs), -1, t.s), &o);
        scores = try t.where(try t.slice(rep, -1, 0, a.nb), scores, try t.f(neg_inf));
    }
    try evalAll(&.{try w_mod.topkRows(&t, true, scores, a.k)});
    const ns = sw.read();
    c.peak[arm].add(p.end());
    return @floatFromInt(ns);
}

fn runIndexBlockPeak(run: *report.Run) anyerror!void {
    const gpu = mlx.gpuStream();
    var ctx_buf: [8]usize = undefined;
    for (try axisInts(run, "ctx", &ctx_buf)) |ctx| {
        var sc = Scope.plain(alloc, gpu);
        defer sc.deinit();
        const L = block_rows;
        var rows = try mla.streamKeys(&sc, ctx, 4096, 0x4d0);
        defer rows.deinit();
        const q = try sc.astype(try mla.sc_mod_randn(&sc, &.{ L, 32, 128 }, 0x5d0), .float32);
        const w = try sc.astype(try mla.sc_mod_randn(&sc, &.{ L, 32 }, 0x6d0), .bfloat16);
        var lens_h: [L]i32 = undefined;
        for (&lens_h, 0..) |*v, i| v.* = @intCast(ctx - L + i + 1);
        const lens = try sc.ints(&lens_h, &.{ L, 1 });
        const pk = rows.pack.?;
        const full = try kernels.indexScoresPacked(&sc, q, try sc.slice(rows.buf.array, 0, 0, ctx), try sc.slice(rows.sbuf.array, 0, 0, ctx), w, 0.01, ctx - L, 1, pk.mode, pk.group);
        const mask = try mla.candidateBlocks(&sc, true, null, 0, full, lens, 8, 2048);
        if (mask.ctx == null) return error.KeysUnderTheCandidateBlocks;
        try evalAll(&.{ q, w, rows.buf.array, rows.sbuf.array, lens, mask });
        const a: SpanArgs = .{ .rows = &rows, .nb = ctx, .q = q, .w = w, .wscale = 0.01, .p0 = ctx - L, .r = 1, .k = 512, .bs = 8, .with_blocks = false, .lens = lens };
        var c: BlockSample = .{ .gpu = gpu, .a = a, .mask = mask };
        const label = try std.fmt.allocPrint(run.a, "ctx {d}", .{ctx});
        try run.interleave(label, &c, sampleBlock);
        try c.peak[0].metrics(run, "packed", "peak");
        try c.peak[1].metrics(run, "masked", "peak");
    }
}

// ── dsv41.rows_growth ───────────────────────────────────────────────────

pub const rows_growth: report.Bench = .{
    .name = "dsv41.rows_growth",
    .scope = .dsv41,
    .what = "a full row store growing by one 2048-row chunk: the time, the bytes it holds and the peak beyond them",
    .unit = .ms,
    .steps = 1,
    .axes = &.{
        .{ .name = "store", .values = &.{ "comp", "index" }, .numeric = false },
        .{ .name = "used", .values = &.{ "262144", "1048576" } },
    },
    .arms = &.{"grow"},
    .ref = "grow",
    .run = runRowsGrowth,
};

const GrowSample = struct { gpu: mlx.mlx_stream, base: *const store_mod.Rows, chunk: A, peak: Range = .{} };

/// The store's rows are shared, not copied: growing frees only the copy's own handles.
fn sampleGrow(c: *GrowSample, _: usize) anyerror!f64 {
    var rows = c.base.*;
    rows.buf = c.base.buf.share();
    rows.sbuf = c.base.sbuf.share();
    defer rows.deinit();
    const p = Peak.begin(c.gpu);
    var t = Scope.plain(alloc, c.gpu);
    defer t.deinit();
    var sw = io_util.Stopwatch.init(io());
    try rows.append(&t, c.chunk);
    try evalAll(&.{ rows.buf.array, rows.sbuf.array });
    const ns = sw.read();
    c.peak.add(p.end());
    return @floatFromInt(ns);
}

fn runRowsGrowth(run: *report.Run) anyerror!void {
    const gpu = mlx.gpuStream();
    const Store = struct { name: []const u8, width: usize, mode: qat_mod.Qat, group: usize };
    var used_buf: [8]usize = undefined;
    for ([_]Store{ .{ .name = "comp", .width = 512, .mode = .fp4_e4m3, .group = 16 }, .{ .name = "index", .width = 128, .mode = .fp4_ue8m0, .group = 32 } }) |g| {
        if (!listed(run.axis("store"), g.name)) continue;
        for (try axisInts(run, "used", &used_buf)) |n| {
            var sc = Scope.plain(alloc, gpu);
            defer sc.deinit();
            var rows: store_mod.Rows = .{ .width = g.width, .dtype = .bfloat16, .pack = .{ .mode = g.mode, .group = g.group } };
            defer rows.deinit();
            const base = try sc.astype(try mla.sc_mod_randn(&sc, &.{ 4096, ci(g.width) }, 0x7d0), .bfloat16);
            const full = try sc.broadcast(try sc.expand(base, 0), &.{ ci(n / 4096), 4096, ci(g.width) });
            try rows.append(&sc, try sc.reshape(full, &.{ ci(n), ci(g.width) }));
            const chunk = try sc.slice(base, 0, 0, 2048);
            try evalAll(&.{ rows.buf.array, rows.sbuf.array, chunk });
            var c: GrowSample = .{ .gpu = gpu, .base = &rows, .chunk = chunk };
            const label = try std.fmt.allocPrint(run.a, "{s} used {d}", .{ g.name, n });
            try run.interleave(label, &c, sampleGrow);
            try run.metric("grow", "held", "MB", mb(n * (g.width / 2 + g.width / g.group)));
            try c.peak.metrics(run, "grow", "peak beyond held");
        }
    }
}

// ── dsv41.attn_span ─────────────────────────────────────────────────────

pub const attn_span: report.Bench = .{
    .name = "dsv41.attn_span",
    .scope = .dsv41,
    .what = "one attention span at the release geometry (64 heads x 512, window 128): the f32 composed core, the f16 wide arm, the fused kernel, the fused kernel on the matrix units (NAX GPUs); MLX peak beyond the inputs",
    .unit = .ms,
    .steps = 1,
    .axes = &.{.{ .name = "span", .values = &.{ "256k512", "128k512", "256k0" }, .numeric = false }},
    .arms = &.{ "core", "wide", "fused", "nax" },
    .ref = "core",
    .run = runAttnSpan,
};

const AttnArm = enum { core, wide, fused, nax };

const AttnSample = struct { gpu: mlx.mlx_stream, d: mla.AttnData, c: mla.AttnCase, peak: [4]Range = @splat(.{}) };

fn sampleAttn(s: *AttnSample, arm: usize) anyerror!f64 {
    const scale = 1.0 / @sqrt(@as(f32, 512));
    const d = s.d;
    const c = s.c;
    var sc = Scope.plain(alloc, s.gpu);
    defer sc.deinit();
    const p = Peak.begin(s.gpu);
    var sw = io_util.Stopwatch.init(io());
    if (arm == @backingInt(AttnArm.nax) and !kernels.attnNaxFits(c.H, c.hd)) return error.NaxUnavailable;
    const y = try switch (@as(AttnArm, @fromBackingInt(@intCast(arm)))) {
        .core => mla.attnCore(&sc, d.sink, d.q, d.keys, d.band, d.comp, d.topk, scale, .bfloat16),
        .wide => kernels.attnWide(&sc, d.sink, d.q, d.keys, c.wp, c.window, d.comp, d.topk, scale, .bfloat16),
        .fused => kernels.attnFused(&sc, d.sink, d.q, d.keys, c.wp, c.window, d.comp, d.topk, scale, .bfloat16, null, false),
        .nax => kernels.attnFused(&sc, d.sink, d.q, d.keys, c.wp, c.window, d.comp, d.topk, scale, .bfloat16, null, true),
    };
    try mlx.check(mlx.mlx_array_eval(y));
    const ns = sw.read();
    s.peak[arm].add(p.end());
    return @floatFromInt(ns);
}

fn runAttnSpan(run: *report.Run) anyerror!void {
    const gpu = mlx.gpuStream();
    const Case = struct { name: []const u8, c: mla.AttnCase };
    const cases = [_]Case{
        .{ .name = "256k512", .c = .{ .L = 256, .wp = 127, .K = 512, .nc = 4096, .holes = false } },
        .{ .name = "128k512", .c = .{ .L = 128, .wp = 127, .K = 512, .nc = 4096, .holes = false } },
        .{ .name = "256k0", .c = .{ .L = 256, .wp = 127, .K = 0, .nc = 0 } },
    };
    for (cases) |cs| {
        if (!listed(run.axis("span"), cs.name)) continue;
        var base = Scope.plain(alloc, gpu);
        defer base.deinit();
        const d = try mla.attnCaseData(&base, cs.c, 0xa77);
        try evalAll(&.{ d.q, d.keys, d.band, d.sink });
        if (cs.c.K > 0) try evalAll(&.{ d.comp, d.topk });
        var s: AttnSample = .{ .gpu = gpu, .d = d, .c = cs.c };
        const label = try std.fmt.allocPrint(run.a, "span {d} K {d}", .{ cs.c.L, cs.c.K });
        try run.interleave(label, &s, sampleAttn);
        for (std.enums.values(AttnArm)) |arm| try s.peak[@backingInt(arm)].metrics(run, @tagName(arm), "peak");
    }
}

// ── dsv41.attn_decode ───────────────────────────────────────────────────

pub const attn_decode: report.Bench = .{
    .name = "dsv41.attn_decode",
    .scope = .dsv41,
    .what = "one decode token's attention core (1 row, 64 heads x 512, window 128, sink, folded inverse rotation and fp8 round trip, bf16) at the release's split count; dependent calls, each reading the last's heads",
    .unit = .us,
    .steps = 40,
    .axes = &.{.{ .name = "keys", .values = &.{ "k512c4k", "k512c250k", "k64c4k" }, .numeric = false }},
    .arms = &.{"decode"},
    .ref = "decode",
    .run = runAttnDecode,
};

const AttnDecodeSample = struct { gpu: mlx.mlx_stream, q: A, ring: A, comp: A, topk: A, sink: A, freqs: A, steps: usize, splits: usize };

fn sampleAttnDecode(s: *const AttnDecodeSample, _: usize) anyerror!f64 {
    var sc = Scope.plain(alloc, s.gpu);
    defer sc.deinit();
    var sw = io_util.Stopwatch.init(io());
    var q = s.q;
    for (0..s.steps) |_| q = try kernels.attnDecodeSplit(&sc, .{
        .q = q,
        .ring = s.ring,
        .comp = s.comp,
        .topk = s.topk,
        .sink = s.sink,
        .p0 = 100000,
        .window = 128,
        .scale = 1.0 / @sqrt(@as(f32, 512)),
        .freqs = s.freqs,
        .rd = 64,
        .qat_fp8 = true,
        .out_dt = .bfloat16,
    }, s.splits);
    try evalAll(&.{q});
    return @as(f64, @floatFromInt(sw.read())) / @as(f64, @floatFromInt(s.steps));
}

fn runAttnDecode(run: *report.Run) anyerror!void {
    const gpu = mlx.gpuStream();
    const Case = struct { name: []const u8, k: usize, nc: usize };
    const cases = [_]Case{
        .{ .name = "k512c4k", .k = 512, .nc = 4096 },
        .{ .name = "k512c250k", .k = 512, .nc = 250000 },
        .{ .name = "k64c4k", .k = 64, .nc = 4096 },
    };
    var f: [32]f32 = undefined;
    qat_mod.invFreqs(&f, 64, 65536, 160000, 16, 32, 1);
    const f32t = mlx.mlx_dtype.float32;
    for (cases) |cs| {
        if (!listed(run.axis("keys"), cs.name)) continue;
        var sc = Scope.plain(alloc, gpu);
        defer sc.deinit();
        var picks: [512]i32 = undefined;
        for (picks[0..cs.k], 0..) |*v, i| v.* = @intCast((i * 7919 + 3) % cs.nc);
        const d: AttnDecodeSample = .{
            .gpu = gpu,
            .q = try sc.astype(try kernels.randn(&sc, &.{ 1, 64, 512 }, f32t, 301, 1.5), .bfloat16),
            .ring = try sc.astype(try kernels.randn(&sc, &.{ 128, 512 }, f32t, 302, 1.5), .bfloat16),
            .comp = try sc.astype(try kernels.randn(&sc, &.{ ci(cs.nc), 512 }, f32t, 303, 1.5), .bfloat16),
            .topk = try sc.ints(picks[0..cs.k], &.{ 1, ci(cs.k) }),
            .sink = try kernels.randn(&sc, &.{ 1, 64, 1 }, f32t, 304, 1.0),
            .freqs = try sc.floats(&f, &.{32}),
            .steps = run.steps(40),
            .splits = kernels.attnSplits(128 + cs.k),
        };
        try evalAll(&.{ d.q, d.ring, d.comp, d.topk, d.sink, d.freqs });
        const label = try std.fmt.allocPrint(run.a, "keys {s}", .{cs.name});
        try run.interleave(label, &d, sampleAttnDecode);
    }
}

// ── dsv41.attn_epilogue ─────────────────────────────────────────────────

pub const attn_epilogue: report.Bench = .{
    .name = "dsv41.attn_epilogue",
    .scope = .dsv41,
    .what = "one prefill span's heads as the grouped wo_a takes them, at the release geometry (64 heads x 512, 8 groups, QAT on, span at 30,720): the fused kernel then the rotation, fp8 round trip and transpose as ops, against the kernel's store doing all three; MLX peak beyond the inputs",
    .unit = .ms,
    .steps = 1,
    .axes = &.{.{ .name = "span", .values = &.{ "256k512", "128k512", "256k0" }, .numeric = false }},
    .arms = &.{ "chain", "fold" },
    .ref = "chain",
    .run = runAttnEpilogue,
};

const epi_pos0: usize = 30720;
const epi_groups = 8;

const EpiSample = struct { gpu: mlx.mlx_stream, d: mla.AttnData, c: mla.AttnCase, rows: ?*const store_mod.Rows, freqs: A, pos: A, peak: [2]Range = @splat(.{}) };

fn sampleEpilogue(s: *EpiSample, arm: usize) anyerror!f64 {
    const scale = 1.0 / @sqrt(@as(f32, 512));
    const c = s.c;
    var sc = Scope.plain(alloc, s.gpu);
    defer sc.deinit();
    const p = Peak.begin(s.gpu);
    var sw = io_util.Stopwatch.init(io());
    const picks: mla.Picks = if (s.rows) |r| try mla.packedPicks(&sc, r, s.d.topk, true) else .{};
    const epi: kernels.Epilogue = .{ .freqs = s.freqs, .rd = 64, .pos0 = epi_pos0, .qat = true, .og = epi_groups };
    const y = if (arm == 1)
        try mla.fusedHeads(&sc, s.d.sink, s.d.q, s.d.keys, c.wp, c.window, picks, scale, .bfloat16, epi, false)
    else blk: {
        const heads = try mla.fusedHeads(&sc, s.d.sink, s.d.q, s.d.keys, c.wp, c.window, picks, scale, .bfloat16, null, false);
        const rot = try kernels.ropeTail(&sc, heads, s.freqs, s.pos, 64, true, .none, null);
        const grouped = try sc.reshape(rot, &.{ ci(c.L), epi_groups, ci(c.H * c.hd / epi_groups) });
        break :blk try sc.transpose(try qat_mod.qat(&sc, grouped, .fp8_ue8m0, 32), &.{ 1, 0, 2 });
    };
    try mlx.check(mlx.mlx_array_eval(y));
    const ns = sw.read();
    s.peak[arm].add(p.end());
    return @floatFromInt(ns);
}

fn runAttnEpilogue(run: *report.Run) anyerror!void {
    const gpu = mlx.gpuStream();
    const Case = struct { name: []const u8, c: mla.AttnCase };
    const cases = [_]Case{
        .{ .name = "256k512", .c = .{ .L = 256, .wp = 127, .K = 512, .nc = 4096, .holes = false } },
        .{ .name = "128k512", .c = .{ .L = 128, .wp = 127, .K = 512, .nc = 4096, .holes = false } },
        .{ .name = "256k0", .c = .{ .L = 256, .wp = 127, .K = 0, .nc = 0 } },
    };
    var f: [32]f32 = undefined;
    qat_mod.invFreqs(&f, 64, 65536, 160000, 16, 32, 1);
    for (cases) |cs| {
        if (!listed(run.axis("span"), cs.name)) continue;
        var base = Scope.plain(alloc, gpu);
        defer base.deinit();
        const d = try mla.attnCaseData(&base, cs.c, 0xa77);
        var store: ?store_mod.Rows = if (cs.c.K > 0) try mla.packedStore(&base, d.comp) else null;
        defer if (store) |*r| r.deinit();
        const freqs = try base.floats(&f, &.{32});
        const pos = try w_mod.posArray(&base, epi_pos0, cs.c.L, 1);
        try evalAll(&.{ d.q, d.keys, d.sink, freqs, pos });
        if (store) |r| try evalAll(&.{ d.topk, r.buf.array, r.sbuf.array });
        var s: EpiSample = .{ .gpu = gpu, .d = d, .c = cs.c, .rows = if (store) |*r| r else null, .freqs = freqs, .pos = pos };
        const label = try std.fmt.allocPrint(run.a, "span {d} K {d}", .{ cs.c.L, cs.c.K });
        try run.interleave(label, &s, sampleEpilogue);
        try s.peak[0].metrics(run, "chain", "peak");
        try s.peak[1].metrics(run, "fold", "peak");
    }
}

// ── dsv41.picks_span ────────────────────────────────────────────────────

pub const picks_span: report.Bench = .{
    .name = "dsv41.picks_span",
    .scope = .dsv41,
    .what = "one prefill span's compressed picks and fused attention at the release geometry: the picked rows unpacked and gathered first, against the kernel reading packed rows or pre-unpacked values, on the SIMD or the matrix units (NAX GPUs); MLX peak beyond the inputs",
    .unit = .ms,
    .steps = 1,
    .axes = &.{
        .{ .name = "span", .values = &.{ "256k512", "128k512" }, .numeric = false },
        .{ .name = "rows", .values = &.{ "8192", "262144" } },
    },
    .arms = &.{ "gather", "packed", "packed_nax", "unpacked_nax" },
    .ref = "gather",
    .run = runPicksSpan,
};

const PicksSample = struct { gpu: mlx.mlx_stream, d: mla.AttnData, c: mla.AttnCase, rows: *const store_mod.Rows, unpacked: mlx.mlx_array, peak: [4]Range = @splat(.{}) };

fn samplePicks(s: *PicksSample, arm: usize) anyerror!f64 {
    const scale = 1.0 / @sqrt(@as(f32, 512));
    var sc = Scope.plain(alloc, s.gpu);
    defer sc.deinit();
    const p = Peak.begin(s.gpu);
    var sw = io_util.Stopwatch.init(io());
    const nax = arm >= 2;
    if (nax and !kernels.attnNaxFits(s.c.H, s.c.hd)) return error.NaxUnavailable;
    const picks: mla.Picks = if (arm == 3)
        .{ .topk = s.d.topk, .comp_rows = s.unpacked }
    else
        try mla.packedPicks(&sc, s.rows, s.d.topk, arm >= 1);
    const y = try mla.fusedHeads(&sc, s.d.sink, s.d.q, s.d.keys, s.c.wp, s.c.window, picks, scale, .bfloat16, null, nax);
    try mlx.check(mlx.mlx_array_eval(y));
    const ns = sw.read();
    s.peak[arm].add(p.end());
    return @floatFromInt(ns);
}

fn runPicksSpan(run: *report.Run) anyerror!void {
    const gpu = mlx.gpuStream();
    var rows_buf: [8]usize = undefined;
    const Case = struct { name: []const u8, L: usize };
    for ([_]Case{ .{ .name = "256k512", .L = 256 }, .{ .name = "128k512", .L = 128 } }) |cs| {
        if (!listed(run.axis("span"), cs.name)) continue;
        for (try axisInts(run, "rows", &rows_buf)) |nc| {
            const c: mla.AttnCase = .{ .L = cs.L, .wp = 127, .K = 512, .nc = nc, .holes = false };
            var base = Scope.plain(alloc, gpu);
            defer base.deinit();
            const d = try mla.attnCaseData(&base, c, 0xa77);
            var store = try mla.packedStore(&base, d.comp);
            defer store.deinit();
            try evalAll(&.{ d.q, d.keys, d.sink, d.topk, store.buf.array, store.sbuf.array });
            const unpacked = if (run.hasArm("unpacked_nax")) blk: {
                const values = try store.rows(&base, nc);
                try mlx.check(mlx.mlx_array_eval(values));
                break :blk values;
            } else mlx.mlx_array{ .ctx = null };
            var s: PicksSample = .{ .gpu = gpu, .d = d, .c = c, .rows = &store, .unpacked = unpacked };
            const label = try std.fmt.allocPrint(run.a, "span {d} rows {d}", .{ cs.L, nc });
            try run.interleave(label, &s, samplePicks);
            try s.peak[0].metrics(run, "gather", "peak");
            try s.peak[1].metrics(run, "packed", "peak");
            try s.peak[2].metrics(run, "packed_nax", "peak");
            try s.peak[3].metrics(run, "unpacked_nax", "peak");
        }
    }
}

// ── dsv41.picks_glue ────────────────────────────────────────────────────

pub const picks_glue: report.Bench = .{
    .name = "dsv41.picks_glue",
    .scope = .dsv41,
    .what = "a decode layer's picks glue at the release geometry (512 picks of 512-wide FP4 rows, some -1) as a chain of dependent layers: the op chain (clamp, two gathers, unpack, mask, arange, select) against one kernel, and the link between layers alone",
    .unit = .us,
    .steps = 40,
    .axes = &.{
        .{ .name = "rows", .values = &.{ "1024", "16384", "262144" } },
        .{ .name = "L", .values = &.{ "1", "4" } },
    },
    .arms = &.{ "chain", "kernel", "link" },
    .ref = "chain",
    .run = runPicksGlue,
};

pub const LINK_SOURCE = arch_msl.ub.LINK_SOURCE;

var link_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// `prev` again, but only once `rows` and `ids` exist: the next layer's picks, so the layers run one after another.
fn picksLink(sc: *Scope, prev: A, rows: A, ids: A) !A {
    const k = try qat_mod.kernelNew(&link_kernel, "dsv41_ubench_picks_link", &.{ "topk", "rows", "ids" }, &.{"out"}, LINK_SOURCE, "");
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const sh = mlx.getShape(prev);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, sh.len, .int32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(@max(mlx.mlx_array_size(prev), 1)), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    var o: [1]A = undefined;
    try qat_mod.applyKernel(sc, k, &.{ prev, rows, ids }, cfg, &o);
    return o[0];
}

const PicksGlueSample = struct { gpu: mlx.mlx_stream, rows: *const store_mod.Rows, topk: A, steps: usize };

fn samplePicksGlue(s: *PicksGlueSample, arm: usize) anyerror!f64 {
    var sc = Scope.plain(alloc, s.gpu);
    defer sc.deinit();
    const pk = s.rows.pack.?;
    const fixed = try qat_mod.unpackPicks(&sc, s.rows.buf.array, s.rows.sbuf.array, s.topk, pk.mode, pk.group, s.rows.dtype);
    try evalAll(&.{ fixed.rows, fixed.ids });
    var x = s.topk;
    var sw = io_util.Stopwatch.init(io());
    for (0..s.steps) |_| {
        const p: mla.Picks = switch (arm) {
            0 => try mla.packedPicksOps(&sc, s.rows, x),
            1 => blk: {
                const u = try qat_mod.unpackPicks(&sc, s.rows.buf.array, s.rows.sbuf.array, x, pk.mode, pk.group, s.rows.dtype);
                break :blk .{ .topk = u.ids, .comp_rows = u.rows };
            },
            else => .{ .topk = fixed.ids, .comp_rows = fixed.rows },
        };
        x = try picksLink(&sc, s.topk, p.comp_rows, p.topk);
    }
    try mlx.check(mlx.mlx_array_eval(x));
    return @as(f64, @floatFromInt(sw.read())) / @as(f64, @floatFromInt(s.steps));
}

fn runPicksGlue(run: *report.Run) anyerror!void {
    const gpu = mlx.gpuStream();
    var rows_buf: [8]usize = undefined;
    var l_buf: [8]usize = undefined;
    for (try axisInts(run, "rows", &rows_buf)) |nc| for (try axisInts(run, "L", &l_buf)) |L| {
        const c: mla.AttnCase = .{ .L = L, .wp = 127, .K = 512, .nc = nc };
        var base = Scope.plain(alloc, gpu);
        defer base.deinit();
        const d = try mla.attnCaseData(&base, c, 0xa77);
        var store = try mla.packedStore(&base, d.comp);
        defer store.deinit();
        try evalAll(&.{ d.topk, store.buf.array, store.sbuf.array });
        const pk = store.pack.?;
        const want = try mla.packedPicksOps(&base, &store, d.topk);
        const got = try qat_mod.unpackPicks(&base, store.buf.array, store.sbuf.array, d.topk, pk.mode, pk.group, store.dtype);
        const wr = try sc_mod.hostF32(try base.astype(want.comp_rows, .float32));
        const gr = try sc_mod.hostF32(try base.astype(got.rows, .float32));
        const wi = try sc_mod.hostI32(want.topk);
        const gi = try sc_mod.hostI32(got.ids);
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(wr), std.mem.sliceAsBytes(gr)) or !std.mem.eql(i32, wi, gi)) run.invalid("the kernel's rows or ids differ from the op chain's");
        var s: PicksGlueSample = .{ .gpu = gpu, .rows = &store, .topk = d.topk, .steps = run.steps(40) };
        const label = try std.fmt.allocPrint(run.a, "rows {d} L {d}", .{ nc, L });
        try run.interleave(label, &s, samplePicksGlue);
    };
}

// ── dsv41.topk ──────────────────────────────────────────────────────────

pub const topk: report.Bench = .{
    .name = "dsv41.topk",
    .scope = .dsv41,
    .what = "the decode top-k over index scores: one threadgroup a row against the served split, per row of work in one eval of one or eight",
    .unit = .us,
    .steps = 1,
    .axes = &.{
        .{ .name = "ctx", .values = &.{ "65536", "262144", "524288" } },
        .{ .name = "shape", .values = &.{ "ratio2", "ratio1", "blocks", "gathered" }, .numeric = false },
        .{ .name = "rows", .values = &.{ "1", "4", "16" } },
        .{ .name = "batch", .values = &.{ "1", "8" } },
    },
    .arms = &.{ "one", "served" },
    .ref = "one",
    .run = runTopk,
};

const TopkSample = struct { gpu: mlx.mlx_stream, xs: *const [8]A, batch: usize, k: usize };

fn sampleTopk(c: *const TopkSample, arm: usize) anyerror!f64 {
    var t = Scope.plain(alloc, c.gpu);
    defer t.deinit();
    var outs: [8]A = undefined;
    var sw = io_util.Stopwatch.init(io());
    for (outs[0..c.batch], c.xs[0..c.batch]) |*o, x| o.* = if (arm == 0) try kernels.topkIndicesSplit(&t, x, c.k, 1) else try kernels.topkIndices(&t, x, c.k);
    try evalAll(outs[0..c.batch]);
    return @as(f64, @floatFromInt(sw.read())) / @as(f64, @floatFromInt(c.batch));
}

fn runTopk(run: *report.Run) anyerror!void {
    const gpu = mlx.gpuStream();
    var ctx_buf: [8]usize = undefined;
    var rows_buf: [8]usize = undefined;
    var batch_buf: [8]usize = undefined;
    const ctxs = try axisInts(run, "ctx", &ctx_buf);
    const Shape = struct { name: []const u8, n: usize, k: usize };
    for (ctxs, 0..) |ctx, ci_| {
        // The candidate source's block maxima and a later source's gathered keys, then the two score widths.
        const shapes = [_]Shape{ .{ .name = "ratio2", .n = ctx / 2, .k = 512 }, .{ .name = "ratio1", .n = ctx, .k = 512 }, .{ .name = "blocks", .n = ctx / 8, .k = 2048 }, .{ .name = "gathered", .n = 16384, .k = 512 } };
        for (shapes) |sh| {
            if (!listed(run.axis("shape"), sh.name)) continue;
            // The gathered width does not depend on the context: time it once.
            if (std.mem.eql(u8, sh.name, "gathered") and ci_ > 0) continue;
            for (try axisInts(run, "rows", &rows_buf)) |L| {
                var sc = Scope.plain(alloc, gpu);
                defer sc.deinit();
                var xs: [8]A = undefined;
                for (&xs, 0..) |*x, i| x.* = try sc.add(try kernels.randn(&sc, &.{ ci(L), ci(sh.n) }, .float32, 90 + i, 1.0), try sc.f(@floatFromInt(i)));
                try evalAll(&xs);
                for (try axisInts(run, "batch", &batch_buf)) |batch| {
                    if (batch > xs.len) return error.BatchOverEight;
                    const c: TopkSample = .{ .gpu = gpu, .xs = &xs, .batch = batch, .k = sh.k };
                    const ctx_label = if (std.mem.eql(u8, sh.name, "gathered")) "" else try std.fmt.allocPrint(run.a, "ctx {d} ", .{ctx});
                    const label = try std.fmt.allocPrint(run.a, "{s}{s} rows {d} x{d}", .{ ctx_label, sh.name, L, batch });
                    try run.interleave(label, &c, sampleTopk);
                }
            }
        }
    }
}

// ── dsv41.topk_splits ───────────────────────────────────────────────────

pub const topk_splits: report.Bench = .{
    .name = "dsv41.topk_splits",
    .scope = .dsv41,
    .what = "the wide decode top-k (k=2048) split across 1, 2, 4 or 8 chunks a row on token-width (n=ctx) and block-width (n=ctx/8) scores, one or eight slots in one eval, bit-identical outputs checked",
    .unit = .us,
    .steps = 1,
    .axes = &.{
        .{ .name = "ctx", .values = &.{ "32768", "65536", "131072", "262144", "524288", "1048576" } },
        .{ .name = "shape", .values = &.{ "token", "blocks" }, .numeric = false },
        .{ .name = "rows", .values = &.{ "1", "2", "4", "8", "16" } },
        .{ .name = "batch", .values = &.{ "1", "8" } },
    },
    .arms = &.{ "s1", "s2", "s4", "s8", "served" },
    .ref = "s1",
    .run = runTopkSplits,
};

const topk_split_arms = [_]usize{ 1, 2, 4, 8 };

const TopkSplitsSample = struct { gpu: mlx.mlx_stream, xs: *const [8]A, batch: usize, rows: usize, k: usize };

fn sampleTopkSplits(c: *const TopkSplitsSample, arm: usize) anyerror!f64 {
    var t = Scope.plain(alloc, c.gpu);
    defer t.deinit();
    var outs: [8]A = undefined;
    var sw = io_util.Stopwatch.init(io());
    for (outs[0..c.batch], c.xs[0..c.batch]) |*o, x| o.* = if (arm < topk_split_arms.len)
        try kernels.topkIndicesSplit(&t, x, c.k, topk_split_arms[arm])
    else
        try kernels.topkIndices(&t, x, c.k);
    try evalAll(outs[0..c.batch]);
    return @as(f64, @floatFromInt(sw.read())) / @as(f64, @floatFromInt(c.batch));
}

fn runTopkSplits(run: *report.Run) anyerror!void {
    const gpu = mlx.gpuStream();
    const k: usize = 2048;
    var ctx_buf: [8]usize = undefined;
    var rows_buf: [8]usize = undefined;
    var batch_buf: [8]usize = undefined;
    for (try axisInts(run, "ctx", &ctx_buf)) |ctx| {
        const shapes = [_]struct { name: []const u8, n: usize }{
            .{ .name = "token", .n = ctx },
            .{ .name = "blocks", .n = ctx / 8 },
        };
        for (shapes) |sh| {
            if (!listed(run.axis("shape"), sh.name)) continue;
            // Each chunk needs at least k scores: skip a rung an arm in force cannot serve.
            var fits = true;
            for (run.plan.arms) |ai| if (ai < topk_split_arms.len and topk_split_arms[ai] * k > sh.n) {
                fits = false;
                break;
            };
            if (!fits) continue;
            for (try axisInts(run, "rows", &rows_buf)) |L| {
                var sc = Scope.plain(alloc, gpu);
                defer sc.deinit();
                var xs: [8]A = undefined;
                for (&xs, 0..) |*x, i| x.* = try sc.add(try kernels.randn(&sc, &.{ ci(L), ci(sh.n) }, .float32, 90 + i, 1.0), try sc.f(@floatFromInt(i)));
                try evalAll(&xs);
                // The harness times arms without reading them back: check every arm on every sample and row against one threadgroup here.
                for (xs) |x| {
                    const ref = try sc_mod.hostI32(try kernels.topkIndicesSplit(&sc, x, k, 1));
                    for (run.plan.arms) |ai| {
                        const got = try sc_mod.hostI32(if (ai < topk_split_arms.len)
                            try kernels.topkIndicesSplit(&sc, x, k, topk_split_arms[ai])
                        else
                            try kernels.topkIndices(&sc, x, k));
                        if (got.len != ref.len or !std.mem.eql(i32, ref, got)) run.invalid("a split arm's picks differ from one threadgroup's");
                    }
                }
                for (try axisInts(run, "batch", &batch_buf)) |batch| {
                    if (batch > xs.len) return error.BatchOverEight;
                    const c: TopkSplitsSample = .{ .gpu = gpu, .xs = &xs, .batch = batch, .rows = L, .k = k };
                    const label = try std.fmt.allocPrint(run.a, "ctx {d} {s} rows {d} x{d}", .{ ctx, sh.name, L, batch });
                    try run.interleave(label, &c, sampleTopkSplits);
                }
            }
        }
    }
}

// ── dsv41.hc_expand ─────────────────────────────────────────────────────

pub const hc_expand: report.Bench = .{
    .name = "dsv41.hc_expand",
    .scope = .dsv41,
    .what = "the hyper-connection expand of a wide chunk (hc 4 x 5120, bf16 stream): the op chain against the fused kernel, alone (the layer tail) and followed by the stage's mix and norm kernels (the FFN stage)",
    .unit = .ms,
    .steps = 1,
    .axes = &.{
        .{ .name = "rows", .values = &.{ "512", "2048" } },
        .{ .name = "stage", .values = &.{ "expand", "ffn" }, .numeric = false },
    },
    .arms = &.{ "chain", "fused" },
    .ref = "chain",
    .run = runHcExpand,
};

const HcExpandData = struct { x: A, y: A, post: A, comb: A, cpre: A, w: A, hw: kernels.HcWeights, eps: A };

const HcExpandSample = struct { gpu: mlx.mlx_stream, d: HcExpandData, ffn: bool };

fn sampleHcExpand(s: *HcExpandSample, arm: usize) anyerror!f64 {
    const d = s.d;
    var sc = Scope.plain(alloc, s.gpu);
    defer sc.deinit();
    var sw = io_util.Stopwatch.init(io());
    const x1 = if (arm == 0) try w_mod.hcExpandOps(&sc, d.x, d.y, d.post, d.comb) else try kernels.hcExpandFused(&sc, d.x, d.y, d.post, d.comb);
    var ev: [2]A = .{ x1, x1 };
    if (s.ffn) {
        const n = try kernels.hcNorm(&sc, try kernels.hcMix(&sc, x1, d.hw, d.eps), x1, d.cpre, d.w, 20, d.eps);
        ev[1] = n.h;
    }
    try evalAll(&ev);
    return @floatFromInt(sw.read());
}

fn runHcExpand(run: *report.Run) anyerror!void {
    const gpu = mlx.gpuStream();
    const D = 5120;
    const mix = 24;
    try kernels.probeHc(alloc, gpu, 4, D, 20);
    var rows_buf: [8]usize = undefined;
    for (try axisInts(run, "rows", &rows_buf)) |L| {
        var sc = Scope.plain(alloc, gpu);
        defer sc.deinit();
        const l: c_int = ci(L);
        const f32t = mlx.mlx_dtype.float32;
        const d: HcExpandData = .{
            .x = try sc.astype(try kernels.randn(&sc, &.{ l, 4, D }, f32t, 201, 1.5), .bfloat16),
            .y = try sc.astype(try kernels.randn(&sc, &.{ l, D }, f32t, 202, 1.0), .bfloat16),
            .post = try kernels.randn(&sc, &.{ l, 4 }, f32t, 203, 0.7),
            .comb = try kernels.randn(&sc, &.{ l, 4, 4 }, f32t, 204, 0.5),
            .cpre = try sc.op1(mlx.mlx_abs, try kernels.randn(&sc, &.{ l, 4 }, f32t, 205, 0.6)),
            .w = try sc.astype(try sc.add(try kernels.randn(&sc, &.{D}, f32t, 206, 0.2), try sc.f(1.0)), .bfloat16),
            .hw = .{ .fn_w = try kernels.randn(&sc, &.{ mix, 4 * D }, f32t, 207, 0.02), .scale = try sc.floats(&.{ 0.3, 0.5, 0.7 }, &.{3}), .base = try kernels.randn(&sc, &.{mix}, f32t, 208, 0.5) },
            .eps = try kernels.hcEps(&sc, 1e-6, 1e-6),
        };
        try evalAll(&.{ d.x, d.y, d.post, d.comb, d.cpre, d.w, d.hw.fn_w, d.hw.scale, d.hw.base, d.eps });
        const want = try sc_mod.hostF32(try sc.astype(try w_mod.hcExpandOps(&sc, d.x, d.y, d.post, d.comb), f32t));
        const got = try sc_mod.hostF32(try sc.astype(try kernels.hcExpandFused(&sc, d.x, d.y, d.post, d.comb), f32t));
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got))) run.invalid("the fused expand's bytes differ from the chain's");
        for ([_][]const u8{ "expand", "ffn" }) |stage| {
            if (!listed(run.axis("stage"), stage)) continue;
            var s: HcExpandSample = .{ .gpu = gpu, .d = d, .ffn = std.mem.eql(u8, stage, "ffn") };
            const label = try std.fmt.allocPrint(run.a, "{s} rows {d}", .{ stage, L });
            try run.interleave(label, &s, sampleHcExpand);
        }
    }
}

// ── dsv41.hc_expand_decode ──────────────────────────────────────────────

pub const hc_expand_decode: report.Bench = .{
    .name = "dsv41.hc_expand_decode",
    .scope = .dsv41,
    .what = "the hyper-connection expand of one decode row (hc 4 x 5120, bf16 stream), 40 chained calls: a thread a column against a thread an output element",
    .unit = .ms,
    .steps = 1,
    .axes = &.{.{ .name = "rows", .values = &.{"1"} }},
    .arms = &.{ "column", "element", "copy" },
    .ref = "column",
    .run = runHcExpandDecode,
};

const hc_decode_chain = 40;

const HcExpandDecodeSample = struct { gpu: mlx.mlx_stream, d: HcExpandData };

fn sampleHcExpandDecode(s: *HcExpandDecodeSample, arm: usize) anyerror!f64 {
    const d = s.d;
    var sc = Scope.plain(alloc, s.gpu);
    defer sc.deinit();
    var sw = io_util.Stopwatch.init(io());
    var x = d.x;
    const one = try sc.astype(try sc.f(1.0), .bfloat16);
    for (0..hc_decode_chain) |_| x = switch (arm) {
        0 => try kernels.hcExpandPerColumn(&sc, x, d.y, d.post, d.comb),
        1 => try kernels.hcExpandFused(&sc, x, d.y, d.post, d.comb),
        else => try sc.add(x, one),
    };
    try evalAll(&.{x});
    return @as(f64, @floatFromInt(sw.read())) / hc_decode_chain;
}

fn runHcExpandDecode(run: *report.Run) anyerror!void {
    const gpu = mlx.gpuStream();
    const D = 5120;
    try kernels.probeHc(alloc, gpu, 4, D, 20);
    var sc = Scope.plain(alloc, gpu);
    defer sc.deinit();
    const f32t = mlx.mlx_dtype.float32;
    const d: HcExpandData = .{
        .x = try sc.astype(try kernels.randn(&sc, &.{ 1, 4, D }, f32t, 201, 1.5), .bfloat16),
        .y = try sc.astype(try kernels.randn(&sc, &.{ 1, D }, f32t, 202, 1.0), .bfloat16),
        .post = try kernels.randn(&sc, &.{ 1, 4 }, f32t, 203, 0.3),
        .comb = try kernels.randn(&sc, &.{ 1, 4, 4 }, f32t, 204, 0.45),
        .cpre = undefined,
        .w = undefined,
        .hw = undefined,
        .eps = undefined,
    };
    try evalAll(&.{ d.x, d.y, d.post, d.comb });
    var a = d.x;
    var b = d.x;
    for (0..hc_decode_chain) |_| {
        a = try kernels.hcExpandPerColumn(&sc, a, d.y, d.post, d.comb);
        b = try kernels.hcExpandFused(&sc, b, d.y, d.post, d.comb);
    }
    const want = try sc_mod.hostF32(try sc.astype(a, f32t));
    const got = try sc_mod.hostF32(try sc.astype(b, f32t));
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got))) run.invalid("the per-element expand's bytes differ from the per-column's");
    var s: HcExpandDecodeSample = .{ .gpu = gpu, .d = d };
    try run.interleave("expand 1 row x40", &s, sampleHcExpandDecode);
}

// ── dsv41.hc_stages ─────────────────────────────────────────────────────

pub const hc_stages: report.Bench = .{
    .name = "dsv41.hc_stages",
    .scope = .dsv41,
    .what = "the wide chunk's hyper-connection dispatches one by one (hc 4 x 5120, bf16 stream): mix, norm, split, expand, the attention stage (mix + norm) and the FFN stage (expand + mix + norm), against a copy of the stream; the arms are the mix kernel, on the ALUs or on the matrix units",
    .unit = .ms,
    .steps = 1,
    .axes = &.{
        .{ .name = "rows", .values = &.{ "512", "2048" } },
        .{ .name = "stage", .values = &.{ "copy", "mix", "norm", "split", "expand", "attn", "ffn" }, .numeric = false },
    },
    .arms = &.{ "alu", "nax" },
    .ref = "alu",
    .run = runHcStages,
};

const hc_stage_names = [_][]const u8{ "copy", "mix", "norm", "split", "expand", "attn", "ffn" };
const hc_reps = 8;

fn hcStagesMix(sc: *Scope, x: A, d: HcExpandData, arm: usize) !A {
    return if (arm == 1) kernels.hcMixNax(sc, x, d.hw, d.eps) else kernels.hcMix(sc, x, d.hw, d.eps);
}

const HcStagesSample = struct { gpu: mlx.mlx_stream, d: HcExpandData, z: A, stage: []const u8 };

fn sampleHcStages(s: *HcStagesSample, arm: usize) anyerror!f64 {
    const d = s.d;
    var sc = Scope.plain(alloc, s.gpu);
    defer sc.deinit();
    var ev: [hc_reps]A = undefined;
    var sw = io_util.Stopwatch.init(io());
    for (&ev) |*e| {
        if (std.mem.eql(u8, s.stage, "copy")) {
            e.* = try sc.add(d.x, try sc.astype(try sc.f(1.0), .bfloat16));
        } else if (std.mem.eql(u8, s.stage, "mix")) {
            e.* = try hcStagesMix(&sc, d.x, d, arm);
        } else if (std.mem.eql(u8, s.stage, "norm")) {
            e.* = (try kernels.hcNorm(&sc, s.z, d.x, d.cpre, d.w, 20, d.eps)).h;
        } else if (std.mem.eql(u8, s.stage, "split")) {
            e.* = (try kernels.hcSplitZ(&sc, s.z, 4, 20, d.eps)).comb;
        } else if (std.mem.eql(u8, s.stage, "expand")) {
            e.* = try kernels.hcExpandFused(&sc, d.x, d.y, d.post, d.comb);
        } else {
            const x1 = if (std.mem.eql(u8, s.stage, "ffn")) try kernels.hcExpandFused(&sc, d.x, d.y, d.post, d.comb) else d.x;
            e.* = (try kernels.hcNorm(&sc, try hcStagesMix(&sc, x1, d, arm), x1, d.cpre, d.w, 20, d.eps)).h;
        }
    }
    try evalAll(&ev);
    return @as(f64, @floatFromInt(sw.read())) / hc_reps;
}

fn runHcStages(run: *report.Run) anyerror!void {
    const gpu = mlx.gpuStream();
    const D = 5120;
    const mix = 24;
    try kernels.probeHc(alloc, gpu, 4, D, 20);
    if (!try kernels.hcMixNaxTrial(alloc, gpu, 4, D, kernels.hc_mix_nax_bar)) run.invalid("the matrix-unit mix does not serve here, or is outside its bar of the ALU kernel");
    var rows_buf: [8]usize = undefined;
    for (try axisInts(run, "rows", &rows_buf)) |L| {
        var sc = Scope.plain(alloc, gpu);
        defer sc.deinit();
        const l: c_int = ci(L);
        const f32t = mlx.mlx_dtype.float32;
        const d: HcExpandData = .{
            .x = try sc.astype(try kernels.randn(&sc, &.{ l, 4, D }, f32t, 201, 1.5), .bfloat16),
            .y = try sc.astype(try kernels.randn(&sc, &.{ l, D }, f32t, 202, 1.0), .bfloat16),
            .post = try kernels.randn(&sc, &.{ l, 4 }, f32t, 203, 0.7),
            .comb = try kernels.randn(&sc, &.{ l, 4, 4 }, f32t, 204, 0.5),
            .cpre = try sc.op1(mlx.mlx_abs, try kernels.randn(&sc, &.{ l, 4 }, f32t, 205, 0.6)),
            .w = try sc.astype(try sc.add(try kernels.randn(&sc, &.{D}, f32t, 206, 0.2), try sc.f(1.0)), .bfloat16),
            .hw = .{ .fn_w = try kernels.randn(&sc, &.{ mix, 4 * D }, f32t, 207, 0.02), .scale = try sc.floats(&.{ 0.3, 0.5, 0.7 }, &.{3}), .base = try kernels.randn(&sc, &.{mix}, f32t, 208, 0.5) },
            .eps = try kernels.hcEps(&sc, 1e-6, 1e-6),
        };
        const z = try kernels.hcMix(&sc, d.x, d.hw, d.eps);
        try evalAll(&.{ d.x, d.y, d.post, d.comb, d.cpre, d.w, d.hw.fn_w, d.hw.scale, d.hw.base, d.eps, z });
        for (hc_stage_names) |stage| {
            if (!listed(run.axis("stage"), stage)) continue;
            var s: HcStagesSample = .{ .gpu = gpu, .d = d, .z = z, .stage = stage };
            const label = try std.fmt.allocPrint(run.a, "{s} rows {d}", .{ stage, L });
            try run.interleave(label, &s, sampleHcStages);
        }
    }
}

// ── dsv41.markov_chain ──────────────────────────────────────────────────

pub const markov_chain: report.Bench = .{
    .name = "dsv41.markov_chain",
    .scope = .dsv41,
    .what = "a draft block's Markov chain at the release geometry (vocab 129280, rank 256, block 5, dim 5120): the op chain a token at a time over an f32 head (take, matmul, add, the confidence concat and matmul, argmax) against one kernel a token over the head as stored (bf16)",
    .unit = .us,
    .steps = 1,
    .arms = &.{ "ops", "kernel" },
    .ref = "ops",
    .run = runMarkovChain,
};

const markov_block = 5;

const MarkovSample = struct { gpu: mlx.mlx_stream, logits: A, head: A, head32: A, embed: A, hout: A, cw: A };

fn sampleMarkov(c: *const MarkovSample, arm: usize) anyerror!f64 {
    var t = Scope.plain(alloc, c.gpu);
    defer t.deinit();
    var outs: [2 * markov_block]A = undefined;
    var sw = io_util.Stopwatch.init(io());
    var cur = try t.ints(&.{11}, &.{1});
    for (0..markov_block) |k| {
        if (arm == 1) {
            const step = try kernels.markovStep(&t, c.logits, c.head, c.embed, cur, c.hout, c.cw, k);
            cur = step.pick;
            outs[markov_block + k] = step.conf;
        } else {
            const me = try t.astype(try t.take(c.embed, cur, 0), .float32);
            const row = try t.add(try t.slice(c.logits, 0, k, k + 1), try t.matmul(me, try t.t2(c.head32)));
            outs[markov_block + k] = try t.matmul(try t.concat(&.{ try t.slice(try t.astype(c.hout, .float32), 0, k, k + 1), me }, -1), try t.t2(c.cw));
            var am = mlx.mlx_array_new();
            cur = try t.astype(try t.reshape(try t.res(mlx.mlx_argmax_axis(&am, row, -1, false, t.s), &am), &.{1}), .int32);
        }
        outs[k] = cur;
    }
    try evalAll(&outs);
    return @floatFromInt(sw.read());
}

fn runMarkovChain(run: *report.Run) anyerror!void {
    const gpu = mlx.gpuStream();
    var sc = Scope.plain(alloc, gpu);
    defer sc.deinit();
    const vocab = 129280;
    const rank = 256;
    const width = 5120;
    const head = try sc.astype(try kernels.randn(&sc, &.{ vocab, rank }, .float32, 171, 0.05), .bfloat16);
    const c: MarkovSample = .{
        .gpu = gpu,
        .logits = try kernels.randn(&sc, &.{ markov_block, vocab }, .float32, 170, 2.0),
        .head = head,
        .head32 = try sc.astype(head, .float32),
        .embed = try sc.astype(try kernels.randn(&sc, &.{ vocab, rank }, .float32, 172, 0.5), .bfloat16),
        .hout = try sc.astype(try kernels.randn(&sc, &.{ markov_block, width }, .float32, 173, 1.0), .bfloat16),
        .cw = try kernels.randn(&sc, &.{ 1, width + rank }, .float32, 174, 0.02),
    };
    try evalAll(&.{ c.logits, c.head, c.head32, c.embed, c.hout, c.cw });
    try run.interleave("block of 5", &c, sampleMarkov);
    for ([_][]const u8{ "ops", "kernel" }, [_]f64{ 4, 2 }) |arm, bytes_per| {
        if (!listed(run.plan.bench.arms, arm)) continue;
        try run.metric(arm, "head read", "MB", bytes_per * vocab * rank * markov_block / 1e6);
    }
}

// ── dsv41.launch_fusions ────────────────────────────────────────────────

pub const launch_fusions: report.Bench = .{
    .name = "dsv41.launch_fusions",
    .scope = .dsv41,
    .what = "pairs of decode kernels that became one launch, as 40 dependent layers at the release geometry: the router and the FFN hc split (E384, top-6); the query rotation and the window row (64 heads x 512, bf16); the chain's link between layers alone",
    .unit = .us,
    .steps = 40,
    .axes = &.{
        .{ .name = "fusion", .values = &.{ "route_split", "rope_kv" }, .numeric = false },
        .{ .name = "L", .values = &.{ "1", "4" } },
    },
    .arms = &.{ "separate", "fused", "link" },
    .ref = "separate",
    .run = runLaunchFusions,
};

pub const FUSION_LINK_SOURCE = arch_msl.ub.FUSION_LINK_SOURCE;

var fusion_link_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// `base` again (`[rows, cols]`), but only once `dep_a` and `dep_b` exist: the next layer's input.
fn fusionLink(sc: *Scope, base: A, dep_a: A, dep_b: A) !A {
    const k = try qat_mod.kernelNew(&fusion_link_kernel, "dsv41_ubench_fusion_link", &.{ "base", "dep_a", "dep_b" }, &.{"out"}, FUSION_LINK_SOURCE, "");
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const sh = mlx.getShape(base);
    const dt = mlx.mlx_array_dtype(base);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, sh.len, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", ci(mlx.mlx_array_size(base))));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(@max(mlx.mlx_array_size(base), 1)), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    var o: [1]A = undefined;
    try qat_mod.applyKernel(sc, k, &.{ base, dep_a, dep_b }, cfg, &o);
    return o[0];
}

const FusionData = struct {
    gpu: mlx.mlx_stream,
    rope: bool,
    steps: usize,
    logits: A,
    bias: A,
    z: A,
    eps: A,
    q: A,
    kv: A,
    w: A,
    freqs: A,
    pos: A,
};

fn sampleFusion(d: *FusionData, arm: usize) anyerror!f64 {
    var sc = Scope.plain(alloc, d.gpu);
    defer sc.deinit();
    var sw = io_util.Stopwatch.init(io());
    var ev: [2]A = undefined;
    if (d.rope) {
        var q = d.q;
        var kv = d.kv;
        for (0..d.steps) |_| {
            switch (arm) {
                0 => {
                    ev[0] = try kernels.ropeTail(&sc, q, d.freqs, d.pos, 64, false, .none, null);
                    ev[1] = try kernels.kvRow(&sc, kv, d.w, d.freqs, d.pos, 64, 1e-6, true);
                },
                1 => {
                    const r = try kernels.ropeKv(&sc, q, kv, d.w, d.freqs, d.pos, 64, 1e-6, true);
                    ev = .{ r.q, r.kv };
                },
                else => ev = .{ q, kv },
            }
            q = try fusionLink(&sc, d.q, ev[0], ev[1]);
            kv = try fusionLink(&sc, d.kv, ev[1], ev[0]);
        }
        try evalAll(&.{ q, kv });
    } else {
        var logits = d.logits;
        var all: std.ArrayList(A) = .empty;
        defer all.deinit(alloc);
        for (0..d.steps) |_| {
            switch (arm) {
                0 => {
                    const r = try kernels.route(&sc, logits, d.bias, 6, true, 1.5);
                    ev = .{ r.wts, (try kernels.hcSplitZ(&sc, d.z, 4, 20, d.eps)).comb };
                },
                1 => {
                    const r = try kernels.routeSplit(&sc, logits, d.bias, 6, true, 1.5, d.z, 4, 20, d.eps);
                    ev = .{ r.routes.wts, r.split.comb };
                },
                else => ev = .{ logits, d.z },
            }
            logits = try fusionLink(&sc, d.logits, ev[0], ev[1]);
        }
        try evalAll(&.{logits});
    }
    return @as(f64, @floatFromInt(sw.read())) / @as(f64, @floatFromInt(d.steps));
}

fn runLaunchFusions(run: *report.Run) anyerror!void {
    const gpu = mlx.gpuStream();
    var l_buf: [8]usize = undefined;
    const f32t = mlx.mlx_dtype.float32;
    for (try axisInts(run, "L", &l_buf)) |L| {
        var sc = Scope.plain(alloc, gpu);
        defer sc.deinit();
        const l: c_int = ci(L);
        var f: [32]f32 = undefined;
        qat_mod.invFreqs(&f, 64, 65536, 160000, 16, 32, 1);
        var p: [8]i32 = undefined;
        for (0..L) |i| p[i] = 4000 + @as(i32, @intCast(i));
        var d: FusionData = .{
            .gpu = gpu,
            .rope = false,
            .steps = run.steps(40),
            .logits = try kernels.randn(&sc, &.{ l, 384 }, f32t, 41, 2.5),
            .bias = try kernels.randn(&sc, &.{ 1, 384 }, f32t, 42, 0.3),
            .z = try kernels.randn(&sc, &.{ l, 24 }, f32t, 43, 2.0),
            .eps = try kernels.hcEps(&sc, 1e-6, 1e-6),
            .q = try sc.astype(try kernels.randn(&sc, &.{ l, 64, 512 }, f32t, 191, 3.0), .bfloat16),
            .kv = try sc.astype(try kernels.randn(&sc, &.{ l, 512 }, f32t, 192, 5.0), .bfloat16),
            .w = try sc.astype(try sc.add(try kernels.randn(&sc, &.{512}, f32t, 193, 0.3), try sc.f(1.0)), .bfloat16),
            .freqs = try sc.floats(&f, &.{32}),
            .pos = try sc.ints(p[0..L], &.{l}),
        };
        try evalAll(&.{ d.logits, d.bias, d.z, d.eps, d.q, d.kv, d.w, d.freqs, d.pos });
        for ([_][]const u8{ "route_split", "rope_kv" }) |name| {
            if (!listed(run.axis("fusion"), name)) continue;
            d.rope = std.mem.eql(u8, name, "rope_kv");
            if (d.rope) {
                const wq = try sc_mod.hostF32(try sc.astype(try kernels.ropeTail(&sc, d.q, d.freqs, d.pos, 64, false, .none, null), f32t));
                const wk = try sc_mod.hostF32(try sc.astype(try kernels.kvRow(&sc, d.kv, d.w, d.freqs, d.pos, 64, 1e-6, true), f32t));
                const g = try kernels.ropeKv(&sc, d.q, d.kv, d.w, d.freqs, d.pos, 64, 1e-6, true);
                if (!std.mem.eql(u8, std.mem.sliceAsBytes(wq), std.mem.sliceAsBytes(try sc_mod.hostF32(try sc.astype(g.q, f32t)))) or
                    !std.mem.eql(u8, std.mem.sliceAsBytes(wk), std.mem.sliceAsBytes(try sc_mod.hostF32(try sc.astype(g.kv, f32t))))) run.invalid("the fused launch's bytes differ from the two kernels'");
            } else {
                const wr = try kernels.route(&sc, d.logits, d.bias, 6, true, 1.5);
                const ws = try kernels.hcSplitZ(&sc, d.z, 4, 20, d.eps);
                const g = try kernels.routeSplit(&sc, d.logits, d.bias, 6, true, 1.5, d.z, 4, 20, d.eps);
                if (!std.mem.eql(u8, std.mem.sliceAsBytes(try sc_mod.hostF32(wr.wts)), std.mem.sliceAsBytes(try sc_mod.hostF32(g.routes.wts))) or
                    !std.mem.eql(u8, std.mem.sliceAsBytes(try sc_mod.hostF32(ws.comb)), std.mem.sliceAsBytes(try sc_mod.hostF32(g.split.comb)))) run.invalid("the fused launch's bytes differ from the two kernels'");
            }
            const label = try std.fmt.allocPrint(run.a, "{s} L {d}", .{ name, L });
            try run.interleave(label, &d, sampleFusion);
        }
    }
}

// ── dsv41.reduce_expand ─────────────────────────────────────────────────

pub const reduce_expand: report.Bench = .{
    .name = "dsv41.reduce_expand",
    .scope = .dsv41,
    .what = "the plan's layer 2 chain with the shared expert (top-6, 5120): its reduce, the sum's bf16 cast and the hyper-connection expand kernel as three launches, against the reduce writing the stream itself; the chain alone",
    .unit = .us,
    .steps = 16,
    .axes = &.{.{ .name = "rows", .values = &.{ "1", "2", "4", "8" } }},
    .arms = &.{ "reduce_cast_expand", "reduce_expand", "reduce" },
    .ref = "reduce_cast_expand",
    .run = trellis_ubench.runReduceExpand,
};

pub const settle_redo: report.Bench = .{
    .name = "dsv41.settle_redo",
    .scope = .dsv41,
    .what = "a route-spec settle at the plan's layers: the whole chain over the resolved slots, only the missed picks over the queued chain's planes, and the queued chain with and without keeping its planes",
    .unit = .us,
    .axes = &.{
        .{ .name = "layout", .values = &.{ "L2", "L23" }, .numeric = false },
        .{ .name = "rows", .values = &.{ "1", "2", "4" } },
        .{ .name = "bad", .values = &.{ "1", "2", "3" } },
    },
    .arms = &.{ "full", "redo", "queued", "queued_keep" },
    .ref = "full",
    .run = trellis_ubench.runSettleRedo,
};

// ── dsv41.seg_ffn_decode ────────────────────────────────────────────────

pub const seg_ffn_decode: report.Bench = .{
    .name = "dsv41.seg_ffn_decode",
    .scope = .dsv41,
    .what = "cold-weight 40-layer DSV4.1 decode FFN/attn entry kernels (D=5120, E=384, top-6, HC=4, 24 distinct layers > L2/SLC) on Cooler's engine stream: segFfnIn(expand) vs hcStageFastEx vs hcStageFast vs 3-dispatch separate",
    .unit = .us,
    .steps = 40,
    .axes = &.{.{ .name = "rows", .values = &.{ "1", "2", "3", "4", "6" } }},
    .arms = &.{ "seg_ffn_exp", "two_stage_fused", "hc_stage_ex", "hc_stage_plain", "separate_3" },
    .ref = "seg_ffn_exp",
    .run = runSegFfnDecode,
};

const seg_ffn_layers = 24;

const SegFfnLayer = struct {
    hw: kernels.HcWeights,
    norm_w: A,
    gate_w: A,
    bias: A,
};

const SegFfnDecodeSample = struct {
    s: mlx.mlx_stream,
    steps: usize,
    x: A,
    y: A,
    sa: kernels.HcSplit,
    eps: A,
    map: A,
    layers: []const SegFfnLayer,
};

fn sampleSegFfnDecode(d: *SegFfnDecodeSample, arm: usize) anyerror!f64 {
    const host = mlx.engine.enter(d.s);
    defer host.end();
    var sc = Scope.plain(alloc, d.s);
    defer sc.deinit();
    var sw = io_util.Stopwatch.init(io());
    var x = d.x;
    var sa = d.sa;
    var last_out = d.y;
    for (0..d.steps) |step| {
        const ly = d.layers[step % d.layers.len];
        switch (arm) {
            0 => {
                const got = try kernels.segFfnIn(&sc, x, d.y, sa, ly.hw, ly.norm_w, ly.gate_w, ly.bias, 6, true, 1.5, 20, d.eps, d.map);
                x = got.x1;
                sa = got.split;
                last_out = got.routes.wts;
            },
            1 => {
                const st = try kernels.hcStageFastEx(&sc, x, d.y, sa.post, sa.comb, sa.pre, ly.norm_w, ly.hw, d.eps);
                const rs = try kernels.segGateRouteSplit(&sc, st.h, ly.gate_w, ly.bias, 6, true, 1.5, st.z, 4, 20, d.eps, d.map);
                x = st.x1;
                sa = rs.split;
                last_out = rs.routes.wts;
            },
            2 => {
                const st = try kernels.hcStageFastEx(&sc, x, d.y, sa.post, sa.comb, sa.pre, ly.norm_w, ly.hw, d.eps);
                x = st.x1;
                last_out = st.h;
            },
            3 => {
                const st = try kernels.hcStageFast(&sc, x, sa.pre, ly.norm_w, ly.hw, d.eps);
                last_out = st.h;
            },
            else => {
                const st = try kernels.hcStageFastEx(&sc, x, d.y, sa.post, sa.comb, sa.pre, ly.norm_w, ly.hw, d.eps);
                const logits = try kernels.gateLogits(&sc, st.h, ly.gate_w);
                const rs = try kernels.routeSplitSlots(&sc, logits, ly.bias, 6, true, 1.5, st.z, 4, 20, d.eps, d.map);
                x = st.x1;
                sa = rs.split;
                last_out = rs.routes.wts;
            },
        }
    }
    try evalAll(&.{ x, last_out });
    return @as(f64, @floatFromInt(sw.read())) / @as(f64, @floatFromInt(d.steps));
}

fn runSegFfnDecode(run: *report.Run) anyerror!void {
    mlx.engine.enable();
    const s = mlx.engine.stream();

    const D: c_int = 5120;
    const E: c_int = 384;
    const HC: c_int = 4;
    const MIX: c_int = 24;
    const f32t = mlx.mlx_dtype.float32;

    const gpu = mlx.gpuStream();
    var wsc = Scope.plain(alloc, gpu);
    defer wsc.deinit();
    var layers: [seg_ffn_layers]SegFfnLayer = undefined;
    var to_eval: std.ArrayList(A) = .empty;
    defer to_eval.deinit(alloc);
    const scale = try wsc.floats(&.{ 0.3, 0.5, 0.7 }, &.{3});
    try to_eval.append(alloc, scale);
    const eps = try kernels.hcEps(&wsc, 1e-6, 1e-6);
    try to_eval.append(alloc, eps);
    var map_vals: [384]i32 = undefined;
    for (&map_vals, 0..) |*v, i| v.* = @intCast(i);
    const map = try wsc.ints(&map_vals, &.{E});
    try to_eval.append(alloc, map);
    for (&layers, 0..) |*ly, li| {
        const seed: u64 = 900 + li * 10;
        ly.* = .{
            .hw = .{
                .fn_w = try kernels.randn(&wsc, &.{ MIX, HC * D }, f32t, seed + 1, 0.02),
                .scale = scale,
                .base = try kernels.randn(&wsc, &.{MIX}, f32t, seed + 2, 0.25),
            },
            .norm_w = try wsc.astype(try wsc.add(try kernels.randn(&wsc, &.{D}, f32t, seed + 3, 0.1), try wsc.f(1.0)), .bfloat16),
            .gate_w = try wsc.astype(try kernels.randn(&wsc, &.{ E, D }, f32t, seed + 4, 0.05), .bfloat16),
            .bias = try kernels.randn(&wsc, &.{ 1, E }, f32t, seed + 5, 0.05),
        };
        try to_eval.appendSlice(alloc, &.{ ly.hw.fn_w, ly.hw.base, ly.norm_w, ly.gate_w, ly.bias });
    }
    try evalAll(to_eval.items);

    var rows_buf: [8]usize = undefined;
    for (try axisInts(run, "rows", &rows_buf)) |R| {
        var sc = Scope.plain(alloc, gpu);
        defer sc.deinit();
        const r: c_int = ci(R);
        const x = try sc.astype(try kernels.randn(&sc, &.{ r, HC, D }, f32t, 801 + R, 0.5), .bfloat16);
        const y = try sc.astype(try kernels.randn(&sc, &.{ r, D }, f32t, 811 + R, 0.5), .bfloat16);
        const sa: kernels.HcSplit = .{
            .pre = try sc.op1(mlx.mlx_abs, try kernels.randn(&sc, &.{ r, HC }, f32t, 821 + R, 0.4)),
            .post = try kernels.randn(&sc, &.{ r, HC }, f32t, 831 + R, 0.4),
            .comb = try kernels.randn(&sc, &.{ r, HC, HC }, f32t, 841 + R, 0.2),
        };
        try evalAll(&.{ x, y, sa.pre, sa.post, sa.comb });
        var sample: SegFfnDecodeSample = .{
            .s = s,
            .steps = run.steps(40),
            .x = x,
            .y = y,
            .sa = sa,
            .eps = eps,
            .map = map,
            .layers = &layers,
        };
        const label = try std.fmt.allocPrint(run.a, "rows {d}", .{R});
        try run.interleave(label, &sample, sampleSegFfnDecode);
    }
}
