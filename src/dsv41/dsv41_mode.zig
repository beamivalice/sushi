const slicing = @import("../tp/slice_plan.zig");

pub const ModeSlice = struct { rank: u32, size: u32 };

pub const Geometry = struct {
    heads: u32,
    groups: slicing.GrainRange,
    inter: slicing.GrainRange,
    vocab: slicing.GrainRange,
    plan: ?slicing.SlicePlan,
};

pub fn geometry(mode: ModeSlice, heads: u32, groups: u32, inter: u32, vocab: u32) !Geometry {
    if ((mode.size != 1 and mode.size != 2 and mode.size != 4) or mode.rank >= mode.size)
        return error.SushiTpGeometry;
    if (groups == 0 or heads == 0 or heads % groups != 0 or inter == 0 or vocab == 0)
        return error.SushiTpGeometry;
    const full_vocab: slicing.GrainRange = .{ .lo = 0, .hi = vocab };
    if (mode.size == 1) return .{
        .heads = heads,
        .groups = .{ .lo = 0, .hi = groups },
        .inter = .{ .lo = 0, .hi = inter },
        .vocab = full_vocab,
        .plan = null,
    };
    const plan = try slicing.SlicePlan.initWithVocab(mode.rank, mode.size, groups, inter, vocab);
    const attn = try plan.attnRange();
    return .{
        .heads = (attn.hi - attn.lo) * (heads / groups),
        .groups = attn,
        .inter = channels(try plan.moeRange()),
        .vocab = if (plan.headShardActive()) channels(try plan.headRange()) else full_vocab,
        .plan = plan,
    };
}

fn channels(grains: slicing.GrainRange) slicing.GrainRange {
    return .{ .lo = grains.lo * 128, .hi = grains.hi * 128 };
}

const std = @import("std");
const model = @import("dsv41_model.zig");
const weights = @import("dsv41_weights.zig");
const exl3 = @import("sushi_trellis");
const mlx = @import("../tensor.zig");
const Ragged = exl3.Ragged;
const A = mlx.mlx_array;
const Range = slicing.GrainRange;

const View = struct {
    layers: []weights.Layer,
    head: weights.Lin,
    geo: Geometry,
    banks: ?[]Ragged = null,
    ds_stq: ?[]Ragged = null,
    markov_head: A = .{ .ctx = null },
    suppress: ?A = null,
    suppress_src: ?*anyopaque = null,
    // Speculative routing queues the full expert bank. Sharded views use the resident synchronous route.
    route_spec: bool = false,
};

pub fn dsparkSharded(m: *const model.Model) bool {
    const ds = &(m.dspark orelse return false);
    return m.adaptive_tp and m.cfg.n_mtp > 0 and m.layers.len >= m.cfg.layers + m.cfg.n_mtp and ds.stq.len == m.cfg.n_mtp;
}

pub const Modes = struct {
    views: [7]?View = @splat(null),
    active: usize = 0,
    local_depth: usize = 0,
    warmed: bool = false,
};

fn index(rank: u32, size: u32) !usize {
    if ((size != 1 and size != 2 and size != 4) or rank >= size) return error.SushiTpGeometry;
    return size - 1 + rank;
}

fn cut(lc: *weights.LoadCtx, a: A, axis: usize, r: Range) !A {
    const shape = mlx.getShape(a);
    var start: [4]c_int = @splat(0);
    var stop: [4]c_int = undefined;
    if (shape.len > stop.len or axis >= shape.len or r.lo >= r.hi or r.hi > shape[axis]) return error.Dsv41WeightLayout;
    if (r.lo == 0 and r.hi == shape[axis]) return a;
    @memcpy(stop[0..shape.len], shape);
    start[axis] = @intCast(r.lo);
    stop[axis] = @intCast(r.hi);
    return lc.ownSlice(a, start[0..shape.len], stop[0..shape.len]);
}

fn times(r: Range, n: u32) Range {
    return .{ .lo = r.lo * n, .hi = r.hi * n };
}

fn projection(lc: *weights.LoadCtx, lin: *weights.Lin, axis: enum { group, input, output }, r: Range) !void {
    const q = if (lin.stq) |*q| q else return error.Dsv41AdaptiveRequiresResidentStq;
    q.geo = null;
    const p = &q.p;
    if (axis == .group) {
        inline for (.{ "trellis", "svh", "suh" }) |name| @field(p, name) = try cut(lc, @field(p, name), 0, r);
        return;
    }
    if ((r.lo | r.hi) % 16 != 0) return error.SushiTpGeometry;
    if (axis == .input) {
        p.trellis = try cut(lc, p.trellis, 1, .{ .lo = r.lo / 16, .hi = r.hi / 16 });
        p.suh = try cut(lc, p.suh, 1, r);
    } else {
        p.svh = try cut(lc, p.svh, 1, r);
        p.columns = .{ .it = mlx.getShape(p.trellis)[1], .ot = @intCast((r.hi - r.lo) / 16), .ot_lo = @intCast(r.lo / 16) };
    }
}

fn hook(m: *model.Model) !weights.Experts.Hook {
    return switch (m.experts) {
        .hook => |h| if (h.resident_views != null) h else error.Dsv41AdaptiveRequiresResidentStq,
        else => error.Dsv41AdaptiveRequiresResidentStq,
    };
}

fn shardLayer(lc: *weights.LoadCtx, c: *const @import("dsv41_config.zig").Config, ly: *weights.Layer, heads: Range, geo: Geometry) !void {
    ly.sink = try cut(lc, ly.sink, 1, heads);
    try projection(lc, &ly.wq_b, .output, times(heads, c.head_dim));
    try projection(lc, &ly.wo_a, .group, geo.groups);
    try projection(lc, &ly.wo_b, .input, times(geo.groups, c.o_lora));
    for (ly.shared[0..2]) |*lin| try projection(lc, lin, .output, geo.inter);
    try projection(lc, &ly.shared[2], .input, geo.inter);
    ly.shared_lane = null;
    if (weights.sharedBank(ly)) |se| ly.shared_lane = exl3.rate_groups.SharedLane.of(se.bank);
}

fn shardBank(lc: *weights.LoadCtx, s: mlx.mlx_stream, full: *const Ragged, expected_inter: u32, geo: Geometry, prior_views: []const ?View, comptime field: []const u8, idx: usize) !Ragged {
    var rb = full.*;
    if (rb.inter != expected_inter) return error.Dsv41WeightLayout;
    rb.inter_stride = rb.inter;
    rb.inter_lo = @intCast(geo.inter.lo);
    rb.inter = @intCast(geo.inter.hi - geo.inter.lo);
    if (geo.inter.lo != 0) {
        for (prior_views) |prior| {
            if (prior.?.geo.inter.lo == geo.inter.lo) {
                rb.meta = @field(prior.?, field).?[idx].meta;
                break;
            }
        } else rb.meta = try lc.own(try full.shardMeta(s, geo.inter.lo));
    }
    return rb;
}

fn stage(m: *model.Model) !*Modes {
    if (!m.adaptive_tp) return error.Dsv41AdaptiveRequiresResidentStq;
    if (m.adaptive_modes) |modes| return @ptrCast(@alignCast(modes.ctx));
    if (!exl3.kernels.gemmNaxOn()) return error.Dsv41AdaptiveRequiresNax;
    const h = try hook(m);
    const modes = try m.gpa.create(Modes);
    modes.* = .{};
    errdefer m.gpa.destroy(modes);
    const c = &m.cfg;
    const shard_ds = dsparkSharded(m);
    const full = try geometry(.{ .rank = 0, .size = 1 }, c.heads, c.o_groups, c.moe_inter, c.vocab);
    modes.views[0] = .{
        .layers = m.layers,
        .head = m.head,
        .geo = full,
        .ds_stq = if (shard_ds) m.dspark.?.stq else null,
        .markov_head = if (shard_ds) m.dspark.?.markov_head else .{ .ctx = null },
        .route_spec = m.route_spec,
    };
    const owned_count = m.owned.items.len;
    errdefer {
        for (m.owned.items[owned_count..]) |a| _ = mlx.mlx_array_free(a);
        m.owned.shrinkRetainingCapacity(owned_count);
        for (modes.views[1..]) |maybe| if (maybe) |v| {
            m.gpa.free(v.layers);
            m.gpa.free(v.banks.?);
            if (v.ds_stq) |s| m.gpa.free(s);
        };
    }
    const was = model.ownBegin(m);
    defer model.ownEnd(m, was);
    var lc = m.loadCtx();
    for ([_]u32{ 2, 4 }) |size| for (0..size) |rank| {
        const slot = try index(@intCast(rank), size);
        const geo = try geometry(.{ .rank = @intCast(rank), .size = size }, c.heads, c.o_groups, c.moe_inter, c.vocab);
        const layers = try m.gpa.dupe(weights.Layer, m.layers);
        const banks = m.gpa.alloc(Ragged, c.layers) catch |e| {
            m.gpa.free(layers);
            return e;
        };
        const ds_stq: ?[]Ragged = if (shard_ds) m.gpa.alloc(Ragged, c.n_mtp) catch |e| {
            m.gpa.free(banks);
            m.gpa.free(layers);
            return e;
        } else null;
        modes.views[slot] = .{
            .layers = layers,
            .head = m.head,
            .geo = geo,
            .banks = banks,
            .ds_stq = ds_stq,
            .markov_head = if (shard_ds) m.dspark.?.markov_head else .{ .ctx = null },
        };
        const heads = times(geo.groups, c.heads / c.o_groups);
        for (layers[0..c.layers], banks, 0..) |*ly, *rb, li| {
            rb.* = try shardBank(&lc, m.s, try h.resident_views.?.full_bank(h.ctx, li), c.moe_inter, geo, modes.views[1..slot], "banks", li);
            try shardLayer(&lc, c, ly, heads, geo);
        }
        if (shard_ds) {
            const ds = &m.dspark.?;
            for (layers[c.layers .. c.layers + c.n_mtp], ds_stq.?, 0..) |*ly, *rb, si| {
                rb.* = try shardBank(&lc, m.s, &ds.stq[si], c.moe_inter, geo, modes.views[1..slot], "ds_stq", si);
                try shardLayer(&lc, c, ly, heads, geo);
            }
            if (geo.vocab.hi - geo.vocab.lo != c.vocab)
                modes.views[slot].?.markov_head = try cut(&lc, ds.markov_head, 0, geo.vocab);
        }
        if (geo.vocab.hi - geo.vocab.lo != c.vocab)
            try projection(&lc, &modes.views[slot].?.head, .output, geo.vocab);
    };
    if (h.resident_views.?.pin) |pin| pin(h.ctx);
    m.adaptive_modes = .{
        .ctx = modes,
        .full_inter = full.inter.hi,
        .full_markov_head = if (shard_ds) modes.views[0].?.markov_head else .{ .ctx = null },
        .release = releaseModes,
    };
    return modes;
}

fn install(m: *model.Model, modes: *Modes, slot: usize) void {
    const prev = &modes.views[modes.active].?;
    prev.suppress = m.suppress_slice;
    prev.suppress_src = m.suppress_src;
    prev.route_spec = m.route_spec;
    const v = &modes.views[slot].?;
    m.layers = v.layers;
    m.head = v.head;
    if (m.dspark) |*ds| if (v.ds_stq) |stq| {
        ds.stq = stq;
        ds.markov_head = v.markov_head;
    };
    m.cfg.heads = v.geo.heads;
    m.cfg.o_groups = v.geo.groups.hi - v.geo.groups.lo;
    m.cfg.moe_inter = v.geo.inter.hi - v.geo.inter.lo;
    m.vocab_lo = v.geo.vocab.lo;
    m.vocab_hi = v.geo.vocab.hi;
    m.head_plan = if (m.vocab_hi - m.vocab_lo < m.cfg.vocab) v.geo.plan else null;
    m.route_spec = v.route_spec;
    m.suppress_slice = v.suppress;
    m.suppress_src = v.suppress_src;
    modes.active = slot;
}

fn switchTo(m: *model.Model, modes: *Modes, slot: usize) !void {
    if (modes.active == slot) return;
    const h = try hook(m);
    try h.resident_views.?.bind(h.ctx, modes.views[slot].?.banks);
    install(m, modes, slot);
}

pub fn rebindTpMode(m: *model.Model, rank: u32, size: u32) !void {
    const slot = try index(rank, size);
    const modes = try stage(m);
    if (modes.active == slot) return;
    if (modes.local_depth != 0 or m.bound != null or m.lessee != null) return error.Dsv41AdaptiveBusy;
    if (m.dec_state) |st| if (st.verify != null) return error.Dsv41AdaptiveBusy;
    for (m.seats) |seat| {
        if (seat.holder != null) return error.Dsv41AdaptiveBusy;
        if (seat.req.state) |st| if (st.verify != null) return error.Dsv41AdaptiveBusy;
    }
    try @import("dsv41_moe.zig").pipeDrain(m.pipeCtx());
    try switchTo(m, modes, slot);
    m.skip_head = false;
    m.greedy_head = false;
    m.use_suppress = false;
    m.dropAhead();
    if (m.dec_state) |*st| st.tp_sync_needed = size > 1 and st.n != 0;
    for (m.seats) |*seat| {
        if (seat.req.state) |*st| st.tp_sync_needed = size > 1 and st.n != 0;
    }
}

pub const LocalWidth = @import("dsv41_types.zig").LocalWidth;

pub fn endLocalFullWidth(m: *model.Model, prior: usize, prior_local: bool) void {
    _ = @import("../tp_types.zig").setLocalForward(prior_local);
    const modes: *Modes = @ptrCast(@alignCast(m.adaptive_modes.?.ctx));
    switchTo(m, modes, prior) catch @panic("lost resident bank during local draft");
    modes.local_depth -= 1;
}

pub fn pushLocalFullWidth(m: *model.Model) !LocalWidth {
    const modes = try stage(m);
    const prior = modes.active;
    try switchTo(m, modes, 0);
    modes.local_depth += 1;
    return .{ .m = m, .prior = prior, .prior_local = @import("../tp_types.zig").setLocalForward(true) };
}

pub fn releaseModes(m: *model.Model) void {
    const modes: *Modes = @ptrCast(@alignCast((m.adaptive_modes orelse return).ctx));
    install(m, modes, 0);
    if (m.experts == .hook) if (m.experts.hook.resident_views) |r| r.bind(m.experts.hook.ctx, null) catch unreachable;
    for (modes.views[1..]) |maybe| if (maybe) |v| {
        if (v.suppress) |a| _ = mlx.mlx_array_free(a);
        m.gpa.free(v.layers);
        m.gpa.free(v.banks.?);
        if (v.ds_stq) |s| m.gpa.free(s);
    };
    m.gpa.destroy(modes);
    m.adaptive_modes = null;
}

fn warmTrunk(m: *model.Model, q: weights.Stq, grouped: bool, warm_rope: bool, in_dt: mlx.mlx_dtype) !void {
    const shape = mlx.getShape(q.p.trellis);
    var sc = @import("dsv41_scope.zig").Scope.plain(m.gpa, m.s);
    defer sc.deinit();
    var ev_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev_vec);
    var queued_bytes: u64 = 0;
    try warmTrunkRows(m, q, grouped, warm_rope, in_dt, 1, .step, &sc, &ev_vec, &queued_bytes);
    for (1..m.servedJoinedRows() + 1) |rows|
        try warmTrunkRows(m, q, grouped, warm_rope, in_dt, @intCast(rows), .rows, &sc, &ev_vec, &queued_bytes);
    for (1..m.exactVerifyRows() + 1) |rows|
        try warmTrunkRows(m, q, grouped, warm_rope, in_dt, @intCast(rows), .verify, &sc, &ev_vec, &queued_bytes);
    try warmTrunkRows(m, q, grouped, false, in_dt, 64, .prefill, &sc, &ev_vec, &queued_bytes);
    const gemm = exl3.trunk_gemm;
    const trunk_decoded_max_weights = @import("dsv41_config.zig").trunk_decoded_max_weights;
    if (gemm.decodedServesWith(true, gemm.DECODED_MIN_ROWS, shape[1] * 16, @intCast(q.outDim()), @intCast(shape[0]), gemm.DECODED_MIN_ROWS, trunk_decoded_max_weights))
        try warmTrunkRows(m, q, grouped, false, in_dt, gemm.DECODED_MIN_ROWS, .prefill, &sc, &ev_vec, &queued_bytes);
    if (queued_bytes > 0) try mlx.check(mlx.mlx_eval(ev_vec));
}

fn warmTrunkRows(m: *model.Model, q: weights.Stq, grouped: bool, warm_rope: bool, in_dt: mlx.mlx_dtype, rows: c_int, kind: model.Model.Forward, sc: *@import("dsv41_scope.zig").Scope, ev_vec: *mlx.mlx_vector_array, queued_bytes: *u64) !void {
    const shape = mlx.getShape(q.p.trellis);
    const max_batch_bytes: u64 = 32 << 20;
    const est: u64 = @as(u64, @intCast(rows)) * (@as(u64, @intCast(shape[1] * 16)) + q.outDim()) * 4 * (if (grouped) @as(u64, @intCast(shape[0])) * 2 else 1);
    const rmode = m.rowsOf(kind);
    const want_rope = warm_rope and !grouped and m.cfg.rope_dim > 0 and rows <= exl3.project_rows.rowsMax(rmode);
    const need: u64 = if (want_rope) est * 2 else est;
    if (queued_bytes.* > 0 and queued_bytes.* + need > max_batch_bytes) {
        try mlx.check(mlx.mlx_eval(ev_vec.*));
        _ = mlx.mlx_vector_array_free(ev_vec.*);
        ev_vec.* = mlx.mlx_vector_array_new();
        sc.deinit();
        sc.* = @import("dsv41_scope.zig").Scope.plain(m.gpa, m.s);
        queued_bytes.* = 0;
    }
    sc.rows = rmode;
    const input = if (grouped)
        try sc.zeros(&.{ shape[0], rows, shape[1] * 16 }, in_dt)
    else
        try sc.zeros(&.{ rows, shape[1] * 16 }, in_dt);
    const output = if (grouped) try q.applyGrouped(sc, input) else try q.apply(sc, input);
    try mlx.check(mlx.mlx_vector_array_append_value(ev_vec.*, output));
    queued_bytes.* += est;
    if (want_rope) {
        const freqs = try sc.zeros(&.{@intCast(m.cfg.rope_dim / 2)}, .float32);
        const pos = try sc.zeros(&.{rows}, .int32);
        if (try exl3.linear.linearRope(sc.s, input, q.p, q.dec, .{ .rows = sc.rows }, .{ .freqs = freqs, .pos = pos, .hd = @intCast(m.cfg.head_dim), .rd = @intCast(m.cfg.rope_dim) })) |rq| {
            _ = try sc.keep(rq);
            try mlx.check(mlx.mlx_vector_array_append_value(ev_vec.*, rq));
            queued_bytes.* += est;
        }
    }
    if (grouped and rows > 1) {
        if (try exl3.linear.linearGroupedRows(sc.s, input, q.p, q.dec, .{ .rows = sc.rows, .decoded_billed = true, .decoded_max_weights = @import("dsv41_config.zig").trunk_decoded_max_weights })) |rm| {
            _ = try sc.keep(rm);
            try mlx.check(mlx.mlx_vector_array_append_value(ev_vec.*, rm));
        }
    }
}

fn warmSegFfnInLayer(m: *model.Model, ly: *const weights.Layer, top_k: usize, max_rows: usize, with_map: bool) !void {
    const c = &m.cfg;
    if (top_k == 0 or max_rows == 0) return;
    if (ly.gate_w.ctx == null or ly.hc_ffn.fn_w.ctx == null) return;
    const gate_sh = mlx.getShape(ly.gate_w);
    const fn_sh = mlx.getShape(ly.hc_ffn.fn_w);
    if (gate_sh.len != 2 or gate_sh[0] <= 0 or fn_sh.len == 0 or fn_sh[0] <= 0) return;
    if (ly.gate_bias.ctx == null or ly.hc_ffn.scale.ctx == null or ly.hc_ffn.base.ctx == null or ly.ffn_norm.ctx == null) return;
    const kernels = @import("dsv41_kernels.zig");
    const E: usize = @intCast(gate_sh[0]);
    const mix: usize = @intCast(fn_sh[0]);
    for (1..max_rows + 1) |rows| {
        var sc = @import("dsv41_scope.zig").Scope.plain(m.gpa, m.s);
        defer sc.deinit();
        const x = try sc.zeros(&.{ @intCast(rows), @intCast(c.hc_mult), @intCast(c.dim) }, m.act);
        if (!kernels.segFfnInServes(sc.s, rows, c.dim, E, top_k, c.hc_mult, mix, x, ly.ffn_norm, ly.gate_w)) continue;
        const y = try sc.zeros(&.{ @intCast(rows), @intCast(c.dim) }, m.act);
        const sa = kernels.HcSplit{
            .pre = try sc.zeros(&.{ @intCast(rows), @intCast(c.hc_mult) }, .float32),
            .post = try sc.zeros(&.{ @intCast(rows), @intCast(c.hc_mult) }, .float32),
            .comb = try sc.zeros(&.{ @intCast(rows), @intCast(c.hc_mult), @intCast(c.hc_mult) }, .float32),
        };
        const eps = try kernels.hcEps(&sc, c.eps, c.hc_eps);
        const map = if (with_map) try sc.zeros(&.{@intCast(E)}, .int32) else mlx.mlx_array_new();
        const sfi = try kernels.segFfnIn(&sc, x, y, sa, .{ .fn_w = ly.hc_ffn.fn_w, .scale = ly.hc_ffn.scale, .base = ly.hc_ffn.base }, ly.ffn_norm, ly.gate_w, ly.gate_bias, top_k, c.norm_topk and top_k > 1, c.route_scale, c.hc_iters, eps, map);
        const ev_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev_vec);
        try mlx.check(mlx.mlx_vector_array_append_value(ev_vec, sfi.x1));
        try mlx.check(mlx.mlx_vector_array_append_value(ev_vec, sfi.h2));
        try mlx.check(mlx.mlx_vector_array_append_value(ev_vec, sfi.split.pre));
        try mlx.check(mlx.mlx_vector_array_append_value(ev_vec, sfi.routes.wts));
        try mlx.check(mlx.mlx_eval(ev_vec));
    }
}

pub fn warmDsparkSegFfnIn(m: *model.Model) !void {
    if (!dsparkSharded(m) or !m.fused) return;
    const c = &m.cfg;
    // DSpark layers run with `map = none` (`HAS_MAP = 0`) across `1..8` (`seg_max_rows = 8`, covering grouped `draftBatch` even when `block < 8`).
    if (c.dspark.top_k > 0 and c.dspark.block > 0 and m.layers.len > c.layers) {
        try warmSegFfnInLayer(m, &m.layers[c.layers], c.dspark.top_k, 8, false);
    }
    // Main resident layers run with `slot_map` (`HAS_MAP = 1`) across `1..8` (`seg_max_rows = 8`).
    if (c.top_k > 0 and c.layers > 0 and m.layers.len > 0) {
        try warmSegFfnInLayer(m, &m.layers[0], c.top_k, 8, true);
    }
}

pub fn warmDsparkSlotKernels(m: *model.Model, seen_og: *[7]u32, seen_og_n: *usize, warmed_markov: *bool) !void {
    if (!dsparkSharded(m) or !m.fused) return;
    const c = &m.cfg;
    const kernels = @import("dsv41_kernels.zig");
    var sc = @import("dsv41_scope.zig").Scope.plain(m.gpa, m.s);
    defer sc.deinit();
    const ev_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev_vec);
    var n_ev: usize = 0;

    // 1. `attnDsparkNax` and `attnDsparkNax_ride` specialize on `OG = c.o_groups` (`8 -> 4 / 2` under TP2/TP4).
    const ds_ly = &m.layers[c.layers];
    var og_dup = false;
    for (seen_og[0..seen_og_n.*]) |prev| if (prev == c.o_groups) {
        og_dup = true;
        break;
    };
    if (!og_dup and m.attn_nax and c.rope_dim > 0 and c.rope_dim <= c.head_dim and c.rope_dim % 2 == 0 and
        m.act == .bfloat16 and ds_ly.sink.ctx != null and
        kernels.attnDecodeNaxFits(c.heads, c.head_dim, m.act, m.act, false, 0) and
        kernels.attnEpilogueFits(c.heads, c.head_dim, c.o_groups))
    {
        if (seen_og_n.* < seen_og.len) {
            seen_og[seen_og_n.*] = c.o_groups;
            seen_og_n.* += 1;
        }
        const q = try sc.zeros(&.{ 1, @intCast(c.heads), @intCast(c.head_dim) }, m.act);
        const win = try sc.zeros(&.{ 1, @intCast(c.head_dim) }, m.act);
        const blk = try sc.zeros(&.{ 1, @intCast(c.head_dim) }, m.act);
        const sink = try sc.zeros(&.{ 1, @intCast(c.heads), 1 }, mlx.mlx_array_dtype(ds_ly.sink));
        const freqs = try sc.zeros(&.{@intCast(c.rope_dim / 2)}, .float32);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
        const plain = try kernels.attnDsparkNax(&sc, q, win, blk, sink, 0, scale, freqs, c.rope_dim, m.qat_on, c.o_groups, null, null);
        try mlx.check(mlx.mlx_vector_array_append_value(ev_vec, plain));
        n_ev += 1;
        if (c.hc_mult > 0 and c.hc_mult <= 5 and c.hc_iters > 0) {
            const z = try sc.zeros(&.{ 1, @intCast((2 + c.hc_mult) * c.hc_mult) }, .float32);
            const eps = try kernels.hcEps(&sc, c.eps, c.hc_eps);
            var sp: ?kernels.HcSplit = null;
            const ridden = try kernels.attnDsparkNax(&sc, q, win, blk, sink, 0, scale, freqs, c.rope_dim, m.qat_on, c.o_groups, .{ .z = z, .hc = c.hc_mult, .iters = c.hc_iters, .eps = eps }, &sp);
            try mlx.check(mlx.mlx_vector_array_append_value(ev_vec, ridden));
            n_ev += 1;
        }
    }

    // 2. Sharded Markov pack + global pick (`markovStepPack` / `markovPickGlobal`) only run when `vocabSharded()`.
    if (!warmed_markov.* and m.vocabSharded()) {
        const ds = &m.dspark.?;
        const mh_sh = mlx.getShape(ds.markov_head);
        const me_sh = mlx.getShape(ds.markov_embed);
        const cw_sh = mlx.getShape(ds.conf);
        if (mh_sh.len == 2 and mh_sh[0] > 0 and mh_sh[1] > 0 and
            me_sh.len == 2 and me_sh[0] > 0 and me_sh[1] == mh_sh[1] and
            cw_sh.len == 2 and cw_sh[0] > 0 and cw_sh[1] == @as(c_int, @intCast(c.dim)) + mh_sh[1] and
            mlx.mlx_array_dtype(ds.markov_head) == mlx.mlx_array_dtype(ds.markov_embed) and
            mlx.mlx_array_dtype(ds.conf) == .float32)
        {
            const lg = try sc.zeros(&.{ 1, mh_sh[0] }, .float32);
            const prev = try sc.ints(&.{0}, &.{1});
            const hout = try sc.zeros(&.{ 1, @intCast(c.dim) }, m.act);
            const step = try kernels.markovStepPack(&sc, lg, ds.markov_head, ds.markov_embed, prev, hout, ds.conf, 0, m.vocab_lo);
            const gathered = try sc.zeros(&.{ 2, 2 }, .uint32);
            const pick = try kernels.markovPickGlobal(&sc, gathered);
            try mlx.check(mlx.mlx_vector_array_append_value(ev_vec, step.packed_pair));
            try mlx.check(mlx.mlx_vector_array_append_value(ev_vec, step.conf));
            try mlx.check(mlx.mlx_vector_array_append_value(ev_vec, pick));
            n_ev += 3;
            warmed_markov.* = true;
        }
    }

    if (n_ev > 0) try mlx.check(mlx.mlx_eval(ev_vec));
}

pub fn prewarmAdaptivePsos(m: *model.Model) !void {
    const modes = try stage(m);
    if (modes.warmed) return;
    if (modes.local_depth != 0 or m.bound != null or m.lessee != null) return error.Dsv41AdaptiveBusy;
    const original = modes.active;
    defer switchTo(m, modes, original) catch @panic("lost resident bank during warm");
    const h = try hook(m);
    const was = model.ownBegin(m);
    defer model.ownEnd(m, was);
    const phase = mlx.engine.widePhase();
    defer phase.end();
    var seen_ds_og: [7]u32 = undefined;
    var seen_ds_og_n: usize = 0;
    var warmed_markov = false;
    for (0..modes.views.len) |slot| {
        try switchTo(m, modes, slot);
        try h.resident_views.?.warm(h.ctx, m);
        if (m.fused and m.cfg.layers > 0) {
            try @import("dsv41_mla_joined.zig").warmSpanPipelines(m.gpa, m.s, .{
                .heads = m.cfg.heads,
                .head_dim = m.cfg.head_dim,
                .rope_dim = m.cfg.rope_dim,
                .o_groups = m.cfg.o_groups,
                .act = m.act,
                .sink_dt = mlx.mlx_array_dtype(m.layers[0].sink),
                .qat_on = m.qat_on,
                .attn_nax = m.attn_nax,
            });
        }
        try warmDsparkSlotKernels(m, &seen_ds_og, &seen_ds_og_n, &warmed_markov);
        var seen: std.AutoHashMapUnmanaged(struct { dec: exl3.format.Decode, dims: [4]c_int, ot: usize, lo: c_int, grouped: bool, warm_rope: bool, in_dt: mlx.mlx_dtype }, void) = .empty;
        defer seen.deinit(m.gpa);
        const warm_layers = if (dsparkSharded(m)) m.layers else m.layers[0..m.cfg.layers];
        for (warm_layers) |ly| {
            for ([_]weights.Lin{ ly.wq_b, ly.wo_a, ly.wo_b, ly.shared[0], ly.shared[1], ly.shared[2], m.head }, 0..) |lin, i| {
                const q = lin.stq orelse return error.Dsv41AdaptiveRequiresResidentStq;
                const dims = mlx.getShape(q.p.trellis);
                if (dims.len != 4) return error.Dsv41WeightLayout;
                const in_dt: mlx.mlx_dtype = if (i == 6) .float32 else m.act;
                const entry = try seen.getOrPut(m.gpa, .{ .dec = q.dec, .dims = dims[0..4].*, .ot = q.outDim(), .lo = if (q.p.columns) |col| col.ot_lo else 0, .grouped = i == 1, .warm_rope = i == 0, .in_dt = in_dt });
                if (!entry.found_existing) try warmTrunk(m, q, i == 1, i == 0, in_dt);
            }
        }
    }
    try warmDsparkSegFfnIn(m);
    modes.warmed = true;
}
