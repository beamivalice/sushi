//! Hy4-Flash MoE & FFN execution, streamed STQ rate-group batching, cache-bias penalties, and speculative prefetch.
//!
//! Tier-1 leaf of the `src/hy4flash/` model split: imports only Tier-0 `hy4_weights.zig` plus existing lower leaves;
//! disjoint from `hy4_kv.zig` and never imports `hy4_model`, `hy4_joined`, `hy4_warm`, `hy4_plan`, `hy4_prefix`,
//! `hy4_dfly`, `hy4_sched`, or other architecture folders.
const std = @import("std");
const plan = @import("../tensor/plan/plan_api.zig");
const mlx = @import("../mlx.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const expert_stream = @import("../expert_stream.zig");
const fwd = @import("hy4_forward.zig");
const hy4_config = @import("hy4_config.zig");
const hy4_stq = @import("hy4_stq.zig");
const hy4_weights = @import("hy4_weights.zig");
const exl3 = @import("sushi_exl3");
const prefetch_rows_max: usize = @import("../expert_stream/prefetch.zig").Prefetcher.rows_max;
const prefetch_cand_max: usize = @import("../expert_stream/prefetch.zig").Prefetcher.cand_max;

const Arr = mlx.mlx_array;
const max_layers = hy4_config.max_layers;
const Layer = hy4_weights.Layer;

pub const Pinned = struct { layer: u16, prepared: expert_stream.Prepared };

/// Reusable host scratch buffers owned by `Model` for `moeStqStreamed`, eliminating per-layer heap allocations.
pub const StreamScratch = struct {
    picks: std.ArrayList(u32) = .empty,
    occurrences: std.ArrayList(u16) = .empty,
    slots: std.ArrayList(u32) = .empty,
    groups: std.ArrayList(u32) = .empty,
    seen: std.ArrayList(u32) = .empty,
    row_ids: std.ArrayList(u32) = .empty,
    mask_v: std.ArrayList(f32) = .empty,
    penalty: std.ArrayList(f32) = .empty,
    in_use: bool = false,

    pub fn ensure(comptime T: type, list: *std.ArrayList(T), gpa: std.mem.Allocator, n: usize) ![]T {
        list.clearRetainingCapacity();
        try list.ensureTotalCapacity(gpa, n);
        list.items.len = n;
        return list.items;
    }

    pub fn deinit(self: *StreamScratch, gpa: std.mem.Allocator) void {
        self.picks.deinit(gpa);
        self.occurrences.deinit(gpa);
        self.slots.deinit(gpa);
        self.groups.deinit(gpa);
        self.seen.deinit(gpa);
        self.row_ids.deinit(gpa);
        self.mask_v.deinit(gpa);
        self.penalty.deinit(gpa);
        self.* = .{};
    }
};

pub const StqBatches = struct {
    max_groups: u32,
    groups: []u32,
};

/// Execution context for Hy4 FFN/MoE dispatch, borrowing the model's weight, stream, and scratch state.
pub const MoeCtx = struct {
    gpa: std.mem.Allocator,
    config: hy4_config.Config,
    s: mlx.mlx_stream,
    layers: *const [max_layers]Layer,
    experts: ?*expert_stream.Engine,
    stq_experts: *const [max_layers]?exl3.Ragged,
    quant: hy4_stq.Quant,
    pinned: ?*const Pinned,
    stream_scratch: *StreamScratch,
    last_moe_acc: *?Arr,
    router_bias_host: *const [max_layers]?[]f32,
    prefetch_lead_rows: u8,
    prefetch_n: u8,
    prefetch_m: u8,
    tap: ?*const fwd.Tap,
    /// Allows `9..16`-row routed MoE calls to take the sorted BF16 NAX path (false keeps SIMD exactness).
    routed_nax: bool = true,
};

pub fn dropLastMoeAcc(last_moe_acc: *?Arr) void {
    if (last_moe_acc.*) |a| {
        _ = mlx.mlx_array_free(a);
        last_moe_acc.* = null;
    }
}

pub fn moeGeometry(config: hy4_config.Config) fwd.MoeGeometry {
    return .{
        .top_k = @intCast(config.top_k),
        .inter = @intCast(config.moe_inter),
        .scale = config.route_scale,
        .swiglu_limit = config.swiglu_limit,
        .eps = config.eps,
    };
}

/// Phase 4: layer `l`'s FFN over the FFN input `x` of one piece (a MoE runs each routed expert in a scope of its
/// own). The caller frees the result.
pub fn ffnOne(ctx: MoeCtx, l: usize, x: Arr) !Arr {
    return (try ffnFor(ctx, l, x, null)).y;
}

/// `ffnOne`, and with `back` the streams after the write-back where the FFN's last launch writes them (a resident
/// STQ MoE's combine norm); `expanded` says which the result is. The caller frees it.
pub fn ffnFor(ctx: MoeCtx, l: usize, x: Arr, back: ?fwd.Back) !fwd.Fin {
    const exact = mlx.engine.exactF32();
    defer exact.end();
    const at: ?fwd.At = if (ctx.tap) |tp| .{ .tap = tp, .layer = l } else null;
    var o: Ops = .{ .s = ctx.s };
    defer o.deinit();
    const fin: fwd.Fin = switch (ctx.layers[l].ffn) {
        .dense => |d| .{ .y = try fwd.swigluNormed(&o, x, d.sw, d.post_norm, ctx.config.eps, at), .expanded = false },
        .moe => |m| try moeLayerImpl(ctx, &o, l, x, m, at, back),
    };
    const next: ?fwd.Mixed = if (fin.next) |nx| .{ .post = try o.result(nx.post), .x = try o.result(nx.x) } else null;
    errdefer if (next) |v| inline for (.{ v.post, v.x }) |a| {
        _ = mlx.mlx_array_free(a);
    };
    return .{ .y = try o.result(fin.y), .expanded = fin.expanded, .next = next };
}

/// Whether `ffnBatch` takes layer `l`'s FFN: the BF16-bank MoE of a layer whose experts are all pinned.
pub fn ffnBatched(
    pinned: ?*const Pinned,
    layers: *const [max_layers]Layer,
    stq_experts: *const [max_layers]?exl3.Ragged,
    quant: hy4_stq.Quant,
    s: mlx.mlx_stream,
    l: usize,
) bool {
    const p = pinned orelse return false;
    return p.layer == l and layers[l].ffn == .moe and stq_experts[l] == null and quant.expert == null and
        mlx.streamIsGpu(s);
}

/// Phase 4 over several pieces of layer `l` at once (`ffnBatched`), each piece's `fy[i]` the bytes `ffnOne` gives it: the
/// route and latent per piece, the routed experts over every piece's rows together, the tail per piece. The taps see
/// the pieces in order; the caller frees `fy`.
pub fn ffnBatch(ctx: MoeCtx, l: usize, x: []const Arr, fy: []Arr) !void {
    const exact = mlx.engine.exactF32();
    defer exact.end();
    const gpa = ctx.gpa;
    const at: ?fwd.At = if (ctx.tap) |tp| .{ .tap = tp, .layer = l } else null;
    const m = ctx.layers[l].ffn.moe;
    const g = moeGeometry(ctx.config);
    const prepared = ctx.pinned.?.prepared;
    const Piece = struct { picks: Arr = .{ .ctx = null }, weights: Arr = .{ .ctx = null }, lat: Arr = .{ .ctx = null }, sum: Arr = .{ .ctx = null } };
    const pieces = try gpa.alloc(Piece, x.len);
    defer gpa.free(pieces);
    @memset(pieces, .{});
    defer for (pieces) |p| inline for (.{ p.picks, p.weights, p.lat, p.sum }) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    for (x, pieces) |xi, *p| {
        var o: Ops = .{ .s = ctx.s };
        defer o.deinit();
        const r = try fwd.route(&o, xi, m.router, g.top_k, g.scale);
        p.picks = try o.result(try o.contiguous(try o.cast(r.picks, .int32)));
        p.weights = try o.result(r.weights);
        p.lat = try o.result(try fwd.linear(&o, xi, m.lat_down));
    }
    {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        for (pieces) |p| for ([_]Arr{ p.picks, p.weights, p.lat }) |a| try mlx.check(mlx.mlx_vector_array_append_value(vec, a));
        try mlx.check(mlx.mlx_eval(vec));
    }
    const lats = try gpa.alloc(Arr, x.len);
    defer gpa.free(lats);
    const weights = try gpa.alloc(Arr, x.len);
    defer gpa.free(weights);
    const sums = try gpa.alloc(Arr, x.len);
    defer gpa.free(sums);
    var picks: usize = 0;
    for (pieces, lats, weights) |p, *lat, *w| {
        lat.* = p.lat;
        w.* = p.weights;
        picks += mlx.mlx_array_size(p.picks);
    }
    const experts = try gpa.alloc(u32, picks);
    defer gpa.free(experts);
    const rows = try gpa.alloc(u32, picks);
    defer gpa.free(rows);
    var off: usize = 0;
    for (pieces) |p| {
        const host = (mlx.mlx_array_data_int32(p.picks) orelse return error.HostRead)[0..mlx.mlx_array_size(p.picks)];
        for (host, experts[off..][0..host.len], rows[off..][0..host.len]) |e, *d, *r| {
            d.* = @intCast(e);
            r.* = prepared.remapped[d.*];
        }
        if (at) |a| {
            try a.tap.routes(a.tap.ctx, a.layer, experts[off..][0..host.len], p.weights);
            try fwd.At.input(at, .expert_in, p.lat);
        }
        off += host.len;
    }
    try fwd.routedBatched(gpa, ctx.s, lats, weights, rows, experts, g, prepared.raw_gate_up, prepared.raw_down, at, sums);
    defer for (sums) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var fy_made: usize = 0;
    errdefer for (fy[0..fy_made]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (x, sums, fy) |xi, sum, *out| {
        var o: Ops = .{ .s = ctx.s };
        defer o.deinit();
        out.* = try o.result(try o.contiguous(try fwd.moeFinish(&o, xi, m, g, sum, at)));
        fy_made += 1;
    }
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (fy) |a| try mlx.check(mlx.mlx_vector_array_append_value(vec, a));
    try mlx.check(mlx.mlx_eval(vec));
}

/// The MoE layer `l` over `x`: its banks resident, or its picks' slots from the expert stream (the picks read to the
/// host, a sync the composed path takes each MoE layer).
fn moeLayerImpl(ctx: MoeCtx, o: *Ops, l: usize, x: Arr, m: fwd.Moe, at: ?fwd.At, back: ?fwd.Back) !fwd.Fin {
    const g = moeGeometry(ctx.config);
    if (ctx.stq_experts[l]) |*rb| return moeStqRouted(ctx, o, x, m, g, rb, null, at, back);
    const engine = ctx.experts orelse return .{ .y = (try fwd.moe(ctx.gpa, o, x, m, g, at)).y, .expanded = false };
    if (ctx.quant.expert != null) {
        // A resident layer's slots never move: its picks map to them on the GPU, with no host read.
        if (engine.residentRoute(@intCast(l))) |rr| return moeStqRouted(ctx, o, x, m, g, rr.bank, rr.map, at, back);
        return .{ .y = try moeStqStreamed(ctx, o, l, x, m, g, engine, at), .expanded = false };
    }
    return .{ .y = try moeLayerRest(ctx, o, l, x, m, g, engine, at), .expanded = false };
}

/// `moeLayerImpl` over a BF16 bank's experts from the stream.
fn moeLayerRest(ctx: MoeCtx, o: *Ops, l: usize, x: Arr, m: fwd.Moe, g: fwd.MoeGeometry, engine: *expert_stream.Engine, at: ?fwd.At) !Arr {
    const r = try fwd.route(o, x, m.router, g.top_k, g.scale);
    const experts: usize = @intCast(mlx.getShape(m.router.weight)[0]);
    // The picks steer the groups: a dry recording makes them up and plans the most groups and picks there can be (D20).
    const host = try fwd.hostPicks(ctx.gpa, o, r.picks, @intCast(experts));
    defer ctx.gpa.free(host);
    if (at) |a| try a.tap.routes(a.tap.ctx, a.layer, host, r.weights);
    const lat = try fwd.linear(o, x, m.lat_down);
    try fwd.At.input(at, .expert_in, lat);
    const tap_all: ?fwd.ExpertTap = if (at) |a| .{ .at = a, .experts = host } else null;
    // A pinned layer's picks run as one group over its held slots.
    if (ctx.pinned) |p| if (p.layer == l) {
        const rows = try ctx.gpa.alloc(u32, host.len);
        defer ctx.gpa.free(rows);
        for (host, rows) |e, *d| d.* = p.prepared.remapped[e];
        const acc = try o.own(try fwd.routedExperts(ctx.gpa, o.s, lat, r.weights, null, rows, g, p.prepared.raw_gate_up, p.prepared.raw_down, tap_all));
        return moeEnd(o, x, m, g, acc, at);
    };
    const acc = try o.own(try streamedSum(ctx, o.s, l, lat, r.weights, host, experts, g, engine, at));
    return moeEnd(o, x, m, g, acc, at);
}

/// A streamed route's routed sum [T, L] f32. The stream holds no union workspace: each route asks for at most a layer's
/// cache slots of distinct experts. The picks go in groups of distinct experts that fit; one group reads its slots in
/// place, more each land their picks at their positions in one [T·k, L] sum: a `plan.choose` arm each. The sum is made
/// before the arm and written in place, and all else an arm makes dies inside it, so either arm leaves first fit as the
/// other does (`choicesAgree`).
fn streamedSum(ctx: MoeCtx, s: mlx.mlx_stream, l: usize, lat: Arr, weights: Arr, host: []const u32, experts: usize, g: fwd.MoeGeometry, engine: *expert_stream.Engine, at: ?fwd.At) !Arr {
    const slots = engine.slotsPerLayer();
    const groups = try expertGroups(ctx.gpa, host, slots);
    defer ctx.gpa.free(groups);
    const n_groups = plan.bound(groupCount(groups), mostGroups(host.len, experts, slots));
    const occurrences = try ctx.gpa.alloc(u16, host.len);
    defer ctx.gpa.free(occurrences);
    // A group's expert ids for the tap, kept only when tapped.
    const tapped = try ctx.gpa.alloc(u32, if (at != null) host.len else 0);
    defer ctx.gpa.free(tapped);
    const picks = try ctx.gpa.alloc(u32, host.len);
    defer ctx.gpa.free(picks);
    const rows = try ctx.gpa.alloc(u32, host.len);
    defer ctx.gpa.free(rows);
    const t = mlx.getShape(lat)[0];
    const row_ids = try ctx.gpa.alloc(u32, @intCast(t));
    defer ctx.gpa.free(row_ids);
    for (row_ids, 0..) |*d, i| d.* = @intCast(i);
    var acc = try fwd.placedZeros(s, t, 1, mlx.getShape(lat)[1]);
    errdefer _ = mlx.mlx_array_free(acc);
    const many = if (mostGroups(host.len, experts, slots) > 1) plan.choose(@src(), bool, n_groups > 1) else false;
    // The groups land their picks in one sum made before them.
    var placed: ?Arr = null;
    defer if (placed) |p| {
        _ = mlx.mlx_array_free(p);
    };
    if (many) placed = try fwd.placedZeros(s, t, g.top_k, mlx.getShape(lat)[1]);
    var gi: u32 = 0;
    while (gi < (if (many) n_groups else 1)) : (gi += 1) {
        var picked: usize = 0;
        for (host, groups, 0..) |v, gv, i| if (gv == gi) {
            occurrences[picked] = @intCast(v);
            if (at != null) tapped[picked] = v;
            picks[picked] = @intCast(i);
            picked += 1;
        };
        // A dry recording's made-up picks fill the widest group there can be: every pick.
        const n = plan.bound(picked, host.len);
        for (picked..n) |i| {
            occurrences[i] = @intCast(host[i]);
            if (at != null) tapped[i] = host[i];
            picks[i] = @intCast(i);
        }
        var prepared = try prepareRoute(engine, @intCast(l), occurrences[0..n], @min(n, slots));
        defer prepared.deinit();
        for (prepared.remapped, rows[0..n]) |v, *d| d.* = v;
        const tap: ?fwd.ExpertTap = if (at) |ta| .{ .at = ta, .experts = tapped[0..n] } else null;
        // Read from the route's slots: landed (and so evaluated) before they are given back.
        if (!many) {
            var one: Ops = .{ .s = s };
            defer one.deinit();
            try fwd.landRows(&one, &acc, try one.own(try fwd.routedExperts(ctx.gpa, s, lat, weights, null, rows[0..n], g, prepared.raw_gate_up, prepared.raw_down, tap)), row_ids);
            return acc;
        }
        try fwd.placeExperts(ctx.gpa, s, &placed.?, lat, weights, picks[0..n], rows[0..n], g, prepared.raw_gate_up, prepared.raw_down, tap);
    }
    var sum: Ops = .{ .s = s };
    defer sum.deinit();
    try fwd.landRows(&sum, &acc, try sum.own(try fwd.sumPlaced(s, placed.?, t, g.top_k)), row_ids);
    return acc;
}

/// The MoE layer's end after its routed sum `acc` (in the latent): `moeFinish`, evaluated.
fn moeEnd(o: *Ops, x: Arr, m: fwd.Moe, g: fwd.MoeGeometry, acc: Arr, at: ?fwd.At) !Arr {
    const y = try o.contiguous(try fwd.moeFinish(o, x, m, g, acc, at));
    try mlx.check(mlx.mlx_array_eval(y));
    return y;
}

/// An STQ layer's MoE over resident banks `rb`: the route, then the routed experts through the clamped trellis chain
/// over the layer's rate groups, then the latent up, the shared expert and the combine norm (`fwd.moeFinish`), as the
/// BF16 path. The picks index `rb`, or map through `slot_map` [experts] int32 first (a resident stream's slots); they
/// stay on the GPU and nothing waits for the layer.
fn moeStqRouted(ctx: MoeCtx, o: *Ops, x: Arr, m: fwd.Moe, g: fwd.MoeGeometry, rb: *const exl3.Ragged, slot_map: ?Arr, at: ?fwd.At, back: ?fwd.Back) !fwd.Fin {
    const rm = try fwd.routeMapped(o, x, m.router, g.top_k, g.scale, slot_map);
    const r = rm.routed;
    if (at) |a| {
        const host = try fwd.hostPicks(ctx.gpa, o, r.picks, @intCast(mlx.getShape(m.router.weight)[0]));
        defer ctx.gpa.free(host);
        try a.tap.routes(a.tap.ctx, a.layer, host, r.weights);
    }
    const share_bf = mlx.getShape(x)[0] > 1 and at == null and fwd.linearInputDtype(m.lat_down) == .bfloat16 and
        fwd.linearInputDtype(m.shared.gate) == .bfloat16 and fwd.linearInputDtype(m.shared.up) == .bfloat16;
    const x_bf = if (share_bf) try o.cast(x, .bfloat16) else x;
    const lat = try fwd.expertLatent(o, x_bf, m.lat_down, at);
    try fwd.At.input(at, .expert_in, lat);
    const picks = rm.slots orelse r.picks;
    const routed_dt: mlx.mlx_dtype = if (mlx.getShape(x)[0] > 1 and at == null and fwd.linearInputDtype(m.lat_up) == .bfloat16) .bfloat16 else .float32;
    const routed = try o.own(try hy4_stq.routedAsWith(o.s, ctx.quant.expert.?, g.swiglu_limit, rb, lat, picks, r.weights, routed_dt, ctx.routed_nax));
    const fin = try fwd.moeFinishBack(o, x_bf, m, g, routed, at, back);
    return .{ .y = try o.contiguous(fin.y), .expanded = fin.expanded, .next = fin.next };
}

/// `--expert-cache-bias`'s penalty on layer `l`'s route as the forward's own host array, its bytes the same whatever the
/// cache holds, so a planned forward asks it of its host ring (D102); null where the stream scores none.
pub fn cachePenalty(gpa: std.mem.Allocator, scratch: *StreamScratch, o: *Ops, engine: *expert_stream.Engine, l: usize, router: fwd.Router) !?Arr {
    if (!(engine.cache_bias > 0)) return null;
    const experts: usize = @intCast(mlx.getShape(router.weight)[0]);
    const host = try StreamScratch.ensure(f32, &scratch.penalty, gpa, experts);
    if (!try engine.cachePenaltyHost(@intCast(l), host)) return null;
    return try o.own(try mlx.newData(host.ptr, &[_]c_int{@intCast(experts)}, .float32));
}

pub fn prefillSplitAsync(use_split: bool, rows: c_int, on_engine: bool, dry: bool, has_drop: bool, warm_cache_only: bool) bool {
    // `Engine.startPrefillSplit` declines dropped-expert geometries (`error.ExpertDropped`) and speculatively reads
    // every expert from SSD; fall back to `prepareHostWide` when dropped or under cached-only warm clamping.
    return use_split and rows >= 512 and on_engine and !dry and !has_drop and !warm_cache_only;
}

pub fn rankHy4Picks(logits: []const f32, bias: []const f32, penalty: ?[]const f32, out: []u16, best: []f32) void {
    if (out.len == 0) return;
    var filled: usize = 0;
    for (logits, bias, 0..) |x, b, e| {
        const sig = 1.0 / (1.0 + std.math.exp(-x));
        const score = sig + b + (if (penalty) |p| p[e] else 0);
        if (std.math.isNan(score)) continue;
        if (filled == out.len and score <= best[filled - 1]) continue;
        var at_i = if (filled < out.len) filled else filled - 1;
        while (at_i > 0 and best[at_i - 1] < score) : (at_i -= 1) {
            best[at_i] = best[at_i - 1];
            out[at_i] = out[at_i - 1];
        }
        best[at_i] = score;
        out[at_i] = @intCast(e);
        if (filled < out.len) filled += 1;
    }
    // Sentinel out-of-range expert IDs are skipped as held by `Engine.rankedWanted`.
    for (filled..out.len) |i| {
        out[i] = std.math.maxInt(u16);
        best[i] = -std.math.inf(f32);
    }
}

fn issueHy4Prefetch(ctx: MoeCtx, engine: *expert_stream.Engine, pred_layer: usize, pred_logits: Arr, top_k: usize) void {
    if (mlx.engine.dryOn()) return;
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error);
    if (!mlx.engine.isStream(ctx.s)) mlx.check(mlx.mlx_array_eval(pred_logits)) catch return;
    const logits = mlx.hostResult(f32, pred_logits, null) catch return;
    const bias = ctx.router_bias_host[pred_layer] orelse return;
    const rows: usize = @intCast(mlx.getShape(pred_logits)[0]);
    const E = bias.len;
    const max_prefetch_rows: usize = @min(@as(usize, @intCast(exl3.project_rows.NAX_ROWS_MAX)), prefetch_rows_max);
    if (rows == 0 or rows > max_prefetch_rows or logits.len != rows * E) return;
    var pen_stack: [512]f32 = undefined;
    const pen: ?[]const f32 = if (E <= pen_stack.len and engine.prefetchPenalty(@intCast(pred_layer), pen_stack[0..E])) pen_stack[0..E] else null;
    const cand_max: usize = prefetch_cand_max;
    const n: usize = @min(if (pen != null) @min(@as(usize, ctx.prefetch_n), top_k) else @as(usize, ctx.prefetch_n), cand_max, E);
    if (n == 0) return;
    var cand: [max_prefetch_rows * cand_max]u16 = undefined;
    var score: [max_prefetch_rows * cand_max]f32 = undefined;
    for (0..rows) |r| rankHy4Picks(logits[r * E ..][0..E], bias, pen, cand[r * n ..][0..n], score[r * n ..][0..n]);
    engine.prefetch(@intCast(pred_layer), cand[0 .. rows * n], score[0 .. rows * n], rows, n, ctx.prefetch_m);
}

/// A streamed STQ layer's MoE: the picks in groups of distinct experts the layer's cache slots hold (no union
/// workspace), each group's experts filled into slots of the stream's rate-group bank (`Prepared.ragged`, indexed by
/// the slot ids in `remapped`); every [T, k] pick runs the clamped chain, a pick outside the group on the group's first
/// slot at weight 0 (it adds exactly nothing), and the groups' sums add.
fn moeStqStreamed(ctx: MoeCtx, o: *Ops, l: usize, x: Arr, m: fwd.Moe, g: fwd.MoeGeometry, engine: *expert_stream.Engine, at: ?fwd.At) !Arr {
    std.debug.assert(!ctx.stream_scratch.in_use);
    ctx.stream_scratch.in_use = true;
    defer ctx.stream_scratch.in_use = false;
    const dry = mlx.engine.dryOn();
    const rows_in: usize = @intCast(mlx.getShape(x)[0]);
    const joined_max: usize = @intCast(fwd.joinedRowsMax());
    const pred_rows_max: usize = @min(joined_max, prefetch_rows_max);
    const pred_layer: ?usize = blk: {
        if (at != null or ctx.prefetch_lead_rows == 0 or rows_in == 0 or rows_in > pred_rows_max) break :blk null;
        const target = l + ctx.prefetch_lead_rows;
        if (target >= ctx.config.layers or ctx.layers[target].ffn != .moe) break :blk null;
        if (!dry and !engine.canPrefetch(@intCast(target))) break :blk null;
        break :blk target;
    };
    // `--expert-cache-bias`: a decode-width pick favours the experts the layer's cache holds; a prefill chunk is exact.
    if (mlx.engine.isStream(o.s) and !dry and rows_in <= joined_max and engine.cache_bias > 0 and ctx.prefetch_lead_rows > 0 and engine.prefetchPending(@intCast(l))) try mlx.engine.submit();
    const pen = if (rows_in <= joined_max) try cachePenalty(ctx.gpa, ctx.stream_scratch, o, engine, l, m.router) else null;
    const r = try fwd.route(o, x, try fwd.cacheBiased(o, m.router, pen), g.top_k, g.scale);
    const picks_c = if (mlx.mlx_array_dtype(r.picks) == .uint32) try o.contiguous(r.picks) else try o.contiguous(try o.cast(r.picks, .uint32));
    // Predict layer `l + prefetch_lead_rows` router logits in pass 1 alongside `route(l)` so reading them after
    // `prepareRoute(l)` needs zero GPU wait and lets background SSD prefetch overlap with GPU `routed(l) + Attn(l+1)`.
    const pred_logits: ?Arr = if (pred_layer) |pl|
        try o.contiguous(try fwd.linearF32(o, x, ctx.layers[pl].ffn.moe.router.weight))
    else
        null;
    if (mlx.engine.isStream(o.s) and !dry) {
        // Flush router before encoding `lat_down` + `moeShared` so `hostPicksAsyncInto` wakes as soon as `router` finishes,
        // overlapping `lat_down` + `moeShared` on GPU with `hostPicksAsyncInto` and SSD fills.
        try mlx.engine.submit();
    }
    const experts: usize = @intCast(mlx.getShape(m.router.weight)[0]);
    const lat = try fwd.expertLatent(o, x, m.lat_down, at);
    try fwd.At.input(at, .expert_in, lat);
    const shape = mlx.getShape(r.weights);
    const dec = ctx.quant.expert.?;
    const is_wide = shape[0] > fwd.joinedRowsMax();
    const use_split = at == null and is_wide and engine.grouped_union.len == expert_stream.quant.component_count;
    // Start the independent shared expert before blocking on `hostPicksAsyncInto` so GPU runs it alongside router/SSD wait.
    const shared_opt: ?Arr = if (at == null) try fwd.moeShared(o, x, m, null) else null;
    if (mlx.engine.isStream(o.s) and !mlx.engine.dryOn()) try mlx.engine.submit();
    const pre_async = prefillSplitAsync(use_split, shape[0], mlx.engine.isStream(o.s), dry, engine.geometry.drop != null, engine.warm_cache_only);
    if (pre_async) {
        if (ctx.last_moe_acc.*) |prev| {
            ctx.last_moe_acc.* = null;
            defer _ = mlx.mlx_array_free(prev);
            try mlx.engine.waitWritten(prev);
        } else if (engine.pendingReaders() > 0) {
            try mlx.check(mlx.mlx_synchronize(o.s));
        }
        engine.drainPendingReaders();
        try engine.startPrefillSplit(@intCast(l));
    }
    errdefer if (pre_async) engine.cancelPrefillSplit();
    // The picks steer the groups: a dry recording makes them up and plans the most groups there can be (D20).
    // Wide prefill calls `hostPicksInto` (with `evalPoint`) so the arena host ring reclaims per-layer host asks
    // across all streamed paths; decode/verify calls `hostPicksAsyncInto` to leave `lat_down` + `moeShared` in flight during SSD fills.
    const host = if (is_wide)
        try fwd.hostPicksInto(ctx.gpa, &ctx.stream_scratch.picks, o, picks_c, @intCast(experts))
    else
        try fwd.hostPicksAsyncInto(ctx.gpa, &ctx.stream_scratch.picks, o, picks_c, @intCast(experts));
    if (at) |a| try a.tap.routes(a.tap.ctx, a.layer, host, r.weights);
    const occurrences = try StreamScratch.ensure(u16, &ctx.stream_scratch.occurrences, ctx.gpa, host.len);
    const slots = try StreamScratch.ensure(u32, &ctx.stream_scratch.slots, ctx.gpa, host.len);
    if (use_split) {
        for (host, occurrences) |v, *d| d.* = @intCast(v);
        var prepared = if (dry)
            try engine.prepareDrySplit(@intCast(l), occurrences)
        else if (pre_async)
            try engine.finishPrefillSplit(occurrences)
        else
            try engine.prepareHostWide(@intCast(l), occurrences);
        defer prepared.deinit();
        const rb = prepared.ragged orelse {
            std.log.err("hy_v4_flash: layer {d}'s streamed experts are not a rate-group bank", .{l});
            return error.Hy4ExpertLayout;
        };
        for (prepared.remapped, slots) |v, *d| d.* = v;
        var ko: Ops = .{ .s = o.s };
        defer ko.deinit();
        const pk = try ko.own(try mlx.newData(slots.ptr, &[_]c_int{ shape[0], shape[1] }, .uint32));
        const acc = try o.own(try hy4_stq.routed(ko.s, dec, g.swiglu_limit, rb, lat, pk, r.weights));
        if (pre_async and l + 1 < ctx.config.layers) {
            var keep_acc = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(keep_acc);
            try mlx.check(mlx.mlx_array_set(&keep_acc, acc));
            try mlx.engine.submit();
            dropLastMoeAcc(ctx.last_moe_acc);
            ctx.last_moe_acc.* = keep_acc;
        }
        return o.contiguous(try fwd.moeFinishWithShared(o, x, m, g, acc, shared_opt.?, null));
    }
    const pools = engine.layerPools(@intCast(l));
    const batches = try planStqBatches(ctx.gpa, ctx.stream_scratch, pools, host);
    const max_groups = batches.max_groups;
    const groups = batches.groups;
    const real_groups = groupCount(groups);
    // Narrow forwards skip per-layer `hostPicks` (`evalPoint`), so dry recording explores both the zero-wait
    // `n_groups == 1` path and the multi-batch path when `max_groups > 1`.
    const n_groups: u32 = if (!is_wide and max_groups > 1)
        if (plan.choose(@src(), bool, real_groups > 1)) @intCast(plan.bound(real_groups, max_groups)) else 1
    else
        @intCast(plan.bound(real_groups, max_groups));
    // Single-group decode fast path (`max_groups == 1`): deferred slab release (`deferReader`) lets `acc`
    // run directly with no zero-init, putAlong, or per-layer GPU wait, synchronized at the next layer's `hostPicks` or readout.
    if (max_groups == 1 and at == null) {
        for (host, occurrences) |v, *d| d.* = @intCast(v);
        var prepared = try prepareRoute(engine, @intCast(l), occurrences, @min(host.len, pools.minSlots()));
        defer prepared.deinit();
        const rb = prepared.ragged orelse {
            std.log.err("hy_v4_flash: layer {d}'s streamed experts are not a rate-group bank", .{l});
            return error.Hy4ExpertLayout;
        };
        for (prepared.remapped, slots) |v, *d| d.* = v;
        var go: Ops = .{ .s = o.s };
        defer go.deinit();
        const pk = try go.own(try mlx.newData(slots.ptr, &[_]c_int{ shape[0], shape[1] }, .uint32));
        const acc = try o.own(try hy4_stq.routedAsWith(o.s, dec, g.swiglu_limit, rb, lat, pk, r.weights, .float32, ctx.routed_nax));
        const fin = try o.contiguous(try fwd.moeFinishWithShared(o, x, m, g, acc, shared_opt.?, null));
        if (pred_logits) |pl_arr| {
            if (mlx.engine.isStream(o.s) and !dry) try mlx.engine.submit();
            issueHy4Prefetch(ctx, engine, pred_layer.?, pl_arr, @intCast(g.top_k));
        }
        return fin;
    }
    const row_ids = try StreamScratch.ensure(u32, &ctx.stream_scratch.row_ids, ctx.gpa, @intCast(shape[0]));
    for (row_ids, 0..) |*d, i| d.* = @intCast(i);
    const mask_v = try StreamScratch.ensure(f32, &ctx.stream_scratch.mask_v, ctx.gpa, host.len);
    var sum = try fwd.placedZeros(o.s, shape[0], 1, mlx.getShape(lat)[1]);
    var handed = false;
    errdefer if (!handed) {
        _ = mlx.mlx_array_free(sum);
    };
    if (mlx.engine.isStream(o.s) and !mlx.engine.dryOn()) try mlx.engine.submit();
    // Every group runs the static [T, k] pick tensors, masking out-of-group picks to sentinel `rb.experts` and weight 0
    // so the prefill sort/window/GEMM chain executes active picks only.
    var gi: u32 = 0;
    while (gi < n_groups) : (gi += 1) {
        var first: u16 = 0;
        for (host, groups) |v, gv| if (gv == gi) {
            first = @intCast(v);
            break;
        };
        for (host, groups, occurrences, mask_v) |v, gv, *d, *mv| {
            d.* = if (gv == gi) @intCast(v) else first;
            mv.* = if (gv == gi) 1 else 0;
        }
        const distinct = @min(host.len, pools.minSlots());
        var prepared = try prepareRoute(engine, @intCast(l), occurrences, distinct);
        defer prepared.deinit();
        const rb = prepared.ragged orelse {
            std.log.err("hy_v4_flash: layer {d}'s streamed experts are not a rate-group bank", .{l});
            return error.Hy4ExpertLayout;
        };
        const skip_slot: ?u32 = if (@as(usize, @intCast(shape[0])) > exl3.kernels.DECODE_ROWS_MAX) @intCast(rb.experts) else null;
        for (prepared.remapped, groups, slots) |v, gv, *d| d.* = if (gv == gi) v else (skip_slot orelse v);
        {
            var go: Ops = .{ .s = o.s };
            defer go.deinit();
            const pk = try go.own(try mlx.newData(slots.ptr, &[_]c_int{ shape[0], shape[1] }, .uint32));
            const mask = try go.own(try mlx.newData(mask_v.ptr, &[_]c_int{ shape[0], shape[1] }, .float32));
            const w = try go.binary(.mul, r.weights, mask);
            var ko: Ops = .{ .s = o.s };
            defer ko.deinit();
            const part = try ko.own(try hy4_stq.routedAsWith(ko.s, dec, g.swiglu_limit, rb, lat, pk, w, .float32, ctx.routed_nax));
            const val = try ko.binary(.add, sum, part);
            try fwd.landRowsAsync(&ko, &sum, val, row_ids);
        }
        // Wait after `go`/`ko` free their host asks so `evalPoint` reclaims this batch's host-ring slice
        // before `gi + 1` refills the layer's cache; the last group defers via `pending`.
        if (gi + 1 < n_groups and mlx.engine.isStream(o.s)) try mlx.check(mlx.mlx_array_eval(sum));
    }
    handed = true;
    const acc = try o.own(sum);
    if (shared_opt) |sh| {
        const fin = try o.contiguous(try fwd.moeFinishWithShared(o, x, m, g, acc, sh, null));
        if (pred_logits) |pl_arr| {
            if (mlx.engine.isStream(o.s) and !dry) try mlx.engine.submit();
            issueHy4Prefetch(ctx, engine, pred_layer.?, pl_arr, @intCast(g.top_k));
        }
        return fin;
    }
    return o.contiguous(try fwd.moeFinish(o, x, m, g, acc, at));
}

/// The most groups `picks` picks over `experts` experts can make (`expertGroups`): each group but the last holds `slots`
/// distinct experts, each at least one pick.
fn mostGroups(picks: usize, experts: usize, slots: u16) u32 {
    return @intCast(@max(1, (@min(picks, experts) + slots - 1) / slots));
}

/// A streamed route's experts in the stream's slots, filled; in a dry recording, the slots an all-hit route takes, or
/// where a rate group can overflow its pool (`Engine.routeMayOverflow`) the union workspace's as `plan.choose` holds it,
/// with no fill and the cache untouched (`Engine.prepareDry`). `distinct` is the most distinct experts it names.
fn prepareRoute(engine: *expert_stream.Engine, layer: u16, occurrences: []const u16, distinct: usize) !expert_stream.Prepared {
    if (plan.session.mode != .dry) return engine.prepareHost(layer, occurrences);
    const workspace = engine.routeMayOverflow(layer, distinct) and plan.choose(@src(), bool, false);
    return engine.prepareDry(layer, occurrences, workspace);
}

/// Each pick's group: the distinct experts in order of first pick, `slots` to a group, so an expert's picks are one
/// group's and a route's groups are its experts over `slots`, however many picks it has: every group runs every pick.
pub fn expertGroups(gpa: std.mem.Allocator, picks: []const u32, slots: u16) ![]u32 {
    const out = try gpa.alloc(u32, picks.len);
    errdefer gpa.free(out);
    var seen = std.AutoHashMap(u32, u32).init(gpa);
    defer seen.deinit();
    for (picks, out) |p, *d| {
        const e = try seen.getOrPut(p);
        if (!e.found_existing) e.value_ptr.* = seen.count() - 1;
        d.* = e.value_ptr.* / slots;
    }
    return out;
}

pub fn groupCount(groups: []const u32) u32 {
    var n: u32 = 0;
    for (groups) |g| n = @max(n, g + 1);
    return n;
}

/// The most batches `picks` picks can make against a layer's per-rate-group pools:
/// `max_g ceil(min(picks, keptOf(g)) / slotsOf(g))`, at least 1.
fn mostGroupsForPools(picks: usize, pools: expert_stream.Engine.LayerPools) u32 {
    var most: u32 = 1;
    for (0..pools.groupCount()) |g| {
        const cap = @max(@as(u32, 1), pools.slotsOf(g));
        const bound = @min(picks, @as(usize, pools.keptOf(g)));
        if (bound == 0) continue;
        most = @max(most, @as(u32, @intCast((bound + cap - 1) / cap)));
    }
    return most;
}

/// Each pick's batch against a layer's per-rate-group pools: distinct experts of rate group `g` are assigned in order
/// of first pick, `pools.slotsOf(g)` to a batch (`distinct_in_g / pools.slotsOf(g)`), so every pick of an expert lands
/// in one batch and no batch asks any rate group for more distinct experts than its pool holds.
fn expertGroupsForPools(
    gpa: std.mem.Allocator,
    pools: expert_stream.Engine.LayerPools,
    picks: []const u32,
    seen_buf: *std.ArrayList(u32),
    out: []u32,
) !void {
    std.debug.assert(out.len == picks.len);
    if (picks.len == 0) return;
    var pool_experts: usize = 0;
    for (0..pools.groupCount()) |g| {
        pool_experts = @max(pool_experts, @as(usize, pools.groups.base[g]) + pools.groups.experts[g]);
    }
    var max_p: u32 = 0;
    for (picks) |p| max_p = @max(max_p, p);
    const active_len: usize = @as(usize, max_p) + 1;
    const seen_all = try StreamScratch.ensure(u32, seen_buf, gpa, @max(pool_experts, active_len));
    const seen = seen_all[0..active_len];
    const unseen = std.math.maxInt(u32);
    @memset(seen, unseen);
    var in_group: [expert_stream.quant.rate_group_limit]u32 = @splat(0);
    for (picks, out) |p, *d| {
        const idx: usize = @intCast(p);
        if (seen[idx] == unseen) {
            const g: usize = pools.groupOf(@intCast(p));
            const cap = @max(@as(u32, 1), pools.slotsOf(g));
            seen[idx] = in_group[g] / cap;
            in_group[g] += 1;
        }
        d.* = seen[idx];
    }
}

pub fn planStqBatches(
    gpa: std.mem.Allocator,
    scratch: *StreamScratch,
    pools: expert_stream.Engine.LayerPools,
    picks: []const u32,
) !StqBatches {
    const groups = try StreamScratch.ensure(u32, &scratch.groups, gpa, picks.len);
    try expertGroupsForPools(gpa, pools, picks, &scratch.seen, groups);
    return .{
        .max_groups = mostGroupsForPools(picks.len, pools),
        .groups = groups,
    };
}
