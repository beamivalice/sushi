//! Hy4.1-Flash MoE & FFN execution, streamed STQ 4-group PAIR1 rate-group batching, NAX prefill,
//! cache-bias penalties, and overlapping split prefill + speculative prefetch.
//!
//! Tier-1 leaf of the `src/hy4flash/` model split: imports only Tier-0 `hy4_weights.zig` plus lower leaves;
//! disjoint from `hy4_kv.zig` and never imports `hy4_model`, `hy4_joined`, `hy4_warm`, `hy4_plan`, `hy4_prefix`,
//! `hy4_dfly`, `hy4_sched`, or other architecture folders.
const std = @import("std");
const plan = @import("../tensor/plan/plan_api.zig");
const api = @import("../tensor/api.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const expert_bias_ctrl = @import("../expert_bias/controller.zig");
const expert_stream = @import("../expert_stream_types.zig");
const fwd = @import("hy4_forward.zig");
const hy4_config = @import("hy4_config.zig");
const hy4_stq = @import("hy4_stq.zig");
const hy4_weights = @import("hy4_weights.zig");
const types = @import("hy4_forward_types.zig");
const trellis = @import("sushi_trellis");
const prefetch_rows_max: usize = expert_stream.Prefetcher.rows_max;

const Arr = api.Arr;
const max_layers = hy4_config.max_layers;
const Layer = hy4_weights.Layer;

pub const Pinned = types.Pinned;
pub const StreamScratch = types.StreamScratch;
pub const StqBatches = types.StqBatches;
pub const MoeCtx = types.MoeCtx;

pub fn dropLastMoeAcc(last_moe_acc: *?Arr) void {
    if (last_moe_acc.*) |a| {
        api.free(a);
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

/// Phase 4: layer `l`'s FFN over the FFN input `x` of one piece. The caller frees the result.
pub fn ffnOne(ctx: MoeCtx, l: usize, x: Arr) !Arr {
    return (try ffnFor(ctx, l, x, null)).y;
}

/// `ffnOne`, and with `back` the streams after the write-back where the FFN's last launch writes them (a resident
/// STQ MoE's combine norm); `expanded` says which the result is. The caller frees it.
pub fn ffnFor(ctx: MoeCtx, l: usize, x: Arr, back: ?fwd.Back) !fwd.Fin {
    const exact = api.engine.exactF32();
    defer exact.end();
    const at: ?fwd.At = if (ctx.tap) |tp| .{ .tap = tp, .layer = l } else null;
    var o: Ops = .{ .s = ctx.s };
    defer o.deinit();
    const fin: fwd.Fin = switch (ctx.layers[l].ffn) {
        .dense => |d| .{ .y = try fwd.swigluNormed(&o, x, d.sw, d.post_norm, ctx.config.eps, at), .expanded = false },
        .moe => |m| try moeLayerImpl(ctx, &o, l, x, m, at, back),
    };
    const next: ?fwd.Mixed = if (fin.next) |nx| blk: {
        const post = try o.result(nx.post);
        errdefer api.free(post);
        break :blk .{ .post = post, .x = try o.result(nx.x) };
    } else null;
    errdefer if (next) |v| inline for (.{ v.post, v.x }) |a| {
        api.free(a);
    };
    return .{ .y = try o.result(fin.y), .expanded = fin.expanded, .next = next };
}

/// Whether `ffnBatch` takes layer `l`'s FFN: the BF16-bank MoE of a layer whose experts are all pinned.
pub fn ffnBatched(
    pinned: ?*const Pinned,
    layers: *const [max_layers]Layer,
    stq_experts: *const [max_layers]?trellis.Ragged,
    quant: hy4_stq.Quant,
    s: api.Stream,
    l: usize,
) bool {
    const p = pinned orelse return false;
    return p.layer == l and layers[l].ffn == .moe and stq_experts[l] == null and quant.expert == null and
        api.streamIsGpu(s);
}

/// Phase-A router (+ optional `expertLatent`) split for layer-major streamed STQ macro prefill (`hy4_macro.zig`):
/// computes contiguous `[T, top_k]` uint32 global expert picks, float32 routing weights, and optionally
/// `expertLatent(x)` matching wide `moeStqStreamed` bit-for-bit. Caller frees via `MoeFrontSplit.deinit()`.
pub fn moeFrontSplit(ctx: MoeCtx, l: usize, x: Arr, want_lat: bool) !types.MoeFrontSplit {
    const exact = api.engine.exactF32();
    defer exact.end();
    if (ctx.layers[l].ffn != .moe) return error.Hy4ExpertLayout;
    const m = ctx.layers[l].ffn.moe;
    const g = moeGeometry(ctx.config);
    var o: Ops = .{ .s = ctx.s };
    defer o.deinit();
    const r = try fwd.route(&o, x, m.router, g.top_k, g.scale);
    const picks_c = if (api.dtype(r.picks) == .uint32) try o.contiguous(r.picks) else try o.contiguous(try o.cast(r.picks, .uint32));
    const weights_c = try o.contiguous(r.weights);
    const lat_c: ?Arr = if (want_lat) try o.contiguous(try fwd.expertLatent(&o, x, m.lat_down, null)) else null;
    const picks = try o.result(picks_c);
    errdefer api.free(picks);
    const weights = try o.result(weights_c);
    errdefer api.free(weights);
    const lat = if (lat_c) |lc| try o.result(lc) else api.none;
    return .{ .picks = picks, .weights = weights, .lat = lat };
}

/// One wave's routed STQ contribution for wave-major macro prefill (`hy4_macro.zig`):
/// multiplies `weights` by `mask` when `mask.ctx != null`, then executes `hy4_stq.routedAsWith`
/// into FP32 `[T, moe_inter]` matching wide `moeStqStreamed`'s in-cache `planStqBatches` branch.
pub fn moeWavePart(ctx: MoeCtx, l: usize, lat: Arr, slots: Arr, weights: Arr, mask: Arr, rb: *const trellis.Ragged) !Arr {
    const exact = api.engine.exactF32();
    defer exact.end();
    if (ctx.layers[l].ffn != .moe) return error.Hy4ExpertLayout;
    const g = moeGeometry(ctx.config);
    const dec = ctx.quant.expert orelse return error.Hy4ExpertLayout;
    var o: Ops = .{ .s = ctx.s };
    defer o.deinit();
    const eff_w = if (mask.ctx != null) try o.binary(.mul, weights, mask) else weights;
    return hy4_stq.routedAsWith(o.s, dec, g.swiglu_limit, rb, lat, slots, eff_w, .float32, ctx.routed_nax);
}

/// Phase-B shared expert + `moeFinishWithShared` completion for wave-major macro prefill (`hy4_macro.zig`):
/// consumes accumulated routed FP32 `[T, moe_inter]` and returns contiguous `[T, dim]` FFN output.
pub fn moeWaveFinish(ctx: MoeCtx, l: usize, x: Arr, acc: Arr) !Arr {
    const exact = api.engine.exactF32();
    defer exact.end();
    if (ctx.layers[l].ffn != .moe) return error.Hy4ExpertLayout;
    const m = ctx.layers[l].ffn.moe;
    const g = moeGeometry(ctx.config);
    var o: Ops = .{ .s = ctx.s };
    defer o.deinit();
    const shared = try fwd.moeShared(&o, x, m, null);
    const y = try o.contiguous(try fwd.moeFinishWithShared(&o, x, m, g, acc, shared, null));
    return o.result(y);
}

/// Phase-B routed + shared MoE completion for layer-major streamed STQ macro prefill (`hy4_macro.zig`):
/// executes `expertLatent` + `moeShared` + `hy4_stq.routed` + `moeFinishWithShared` in the exact
/// op order and dtypes of wide `moeStqStreamed`'s `use_split` branch (0-ULP bit-exact parity).
pub fn moeBackSplit(ctx: MoeCtx, l: usize, x: Arr, slots: Arr, weights: Arr, rb: *const trellis.Ragged) !Arr {
    const exact = api.engine.exactF32();
    defer exact.end();
    if (ctx.layers[l].ffn != .moe) return error.Hy4ExpertLayout;
    const m = ctx.layers[l].ffn.moe;
    const g = moeGeometry(ctx.config);
    const dec = ctx.quant.expert orelse return error.Hy4ExpertLayout;
    var o: Ops = .{ .s = ctx.s };
    defer o.deinit();
    const lat = try fwd.expertLatent(&o, x, m.lat_down, null);
    const shared = try fwd.moeShared(&o, x, m, null);
    const acc = try o.own(try hy4_stq.routed(o.s, dec, g.swiglu_limit, rb, lat, slots, weights));
    const y = try o.contiguous(try fwd.moeFinishWithShared(&o, x, m, g, acc, shared, null));
    return o.result(y);
}

/// Phase 4 over several pieces of layer `l` at once (`ffnBatched`), each piece's `fy[i]` the bytes `ffnOne` gives it.
pub fn ffnBatch(ctx: MoeCtx, l: usize, x: []const Arr, fy: []Arr) !void {
    const exact = api.engine.exactF32();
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
        api.free(a);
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
        const evals = try gpa.alloc(Arr, pieces.len * 3);
        defer gpa.free(evals);
        for (pieces, 0..) |p, idx| {
            evals[idx * 3 + 0] = p.picks;
            evals[idx * 3 + 1] = p.weights;
            evals[idx * 3 + 2] = p.lat;
        }
        try api.evalAll(evals);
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
        picks += api.size(p.picks);
    }
    const experts = try gpa.alloc(u32, picks);
    defer gpa.free(experts);
    const rows = try gpa.alloc(u32, picks);
    defer gpa.free(rows);
    var off: usize = 0;
    for (pieces) |p| {
        const host = try api.data(i32, p.picks);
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
        api.free(a);
    };
    var fy_made: usize = 0;
    errdefer for (fy[0..fy_made]) |a| {
        api.free(a);
    };
    for (x, sums, fy) |xi, sum, *out| {
        var o: Ops = .{ .s = ctx.s };
        defer o.deinit();
        out.* = try o.result(try o.contiguous(try fwd.moeFinish(&o, xi, m, g, sum, at)));
        fy_made += 1;
    }
    try api.evalAll(fy);
}

fn moeLayerImpl(ctx: MoeCtx, o: *Ops, l: usize, x: Arr, m: fwd.Moe, at: ?fwd.At, back: ?fwd.Back) !fwd.Fin {
    const g = moeGeometry(ctx.config);
    if (ctx.stq_experts[l]) |*rb| return moeStqRouted(ctx, o, x, m, g, rb, null, at, back);
    const engine = ctx.experts orelse {
        if (ctx.tp_expert_hi > ctx.tp_expert_lo) {
            return .{ .y = try moeDenseSharded(ctx, o, x, m, g, at), .expanded = false };
        }
        return .{ .y = (try fwd.moe(ctx.gpa, o, x, m, g, at)).y, .expanded = false };
    };
    if (ctx.quant.expert != null) {
        if (engine.residentRoute(@intCast(l))) |rr| return moeStqRouted(ctx, o, x, m, g, rr.bank, rr.map, at, back);
        if (ctx.tp_expert_hi > ctx.tp_expert_lo) return error.SushiTpUnsupportedArch;
        return .{ .y = try moeStqStreamed(ctx, o, l, x, m, g, engine, at), .expanded = false };
    }
    return .{ .y = try moeLayerRest(ctx, o, l, x, m, g, engine, at), .expanded = false };
}

/// Expert-ID sharded BF16 MoE fallback: filters router picks to `[ctx.tp_expert_lo .. ctx.tp_expert_hi)`,
/// shifts in-range picks by `-tp_expert_lo`, and zeros routing weights for out-of-range picks before `moeFinish`.
fn moeDenseSharded(ctx: MoeCtx, o: *Ops, x: Arr, m: fwd.Moe, g: fwd.MoeGeometry, at: ?fwd.At) !Arr {
    const r = try fwd.route(o, x, m.router, g.top_k, g.scale);
    const experts: u32 = @intCast(api.getShape(m.router.weight)[0]);
    const host = try fwd.hostPicks(ctx.gpa, o, r.picks, experts);
    defer ctx.gpa.free(host);
    if (at) |a| try a.tap.routes(a.tap.ctx, a.layer, host, r.weights);
    const lat = try fwd.expertLatent(o, x, m.lat_down, at);
    try fwd.At.input(at, .expert_in, lat);
    const local_rows = try ctx.gpa.alloc(u32, host.len);
    defer ctx.gpa.free(local_rows);
    const mask_vals = try ctx.gpa.alloc(f32, host.len);
    defer ctx.gpa.free(mask_vals);
    for (host, local_rows, mask_vals) |e, *dst_r, *dst_m| {
        if (e >= ctx.tp_expert_lo and e < ctx.tp_expert_hi) {
            dst_r.* = e - ctx.tp_expert_lo;
            dst_m.* = 1.0;
        } else {
            dst_r.* = 0;
            dst_m.* = 0.0;
        }
    }
    const wsh = api.getShape(r.weights);
    const mask_arr = try o.own(try api.newData(mask_vals.ptr, wsh, .float32));
    const masked_w = try o.binary(.mul, r.weights, mask_arr);
    const tap_all: ?fwd.ExpertTap = if (at) |a| .{ .at = a, .experts = host } else null;
    const acc = try o.own(try fwd.routedExperts(ctx.gpa, o.s, lat, masked_w, null, local_rows, g, m.gate_up, m.down, tap_all));
    return fwd.moeFinish(o, x, m, g, acc, at);
}

fn moeLayerRest(ctx: MoeCtx, o: *Ops, l: usize, x: Arr, m: fwd.Moe, g: fwd.MoeGeometry, engine: *expert_stream.Engine, at: ?fwd.At) !Arr {
    const r = try fwd.route(o, x, m.router, g.top_k, g.scale);
    const experts: usize = @intCast(api.getShape(m.router.weight)[0]);
    const host = try fwd.hostPicks(ctx.gpa, o, r.picks, @intCast(experts));
    defer ctx.gpa.free(host);
    if (at) |a| try a.tap.routes(a.tap.ctx, a.layer, host, r.weights);
    const lat = try fwd.linear(o, x, m.lat_down);
    try fwd.At.input(at, .expert_in, lat);
    const tap_all: ?fwd.ExpertTap = if (at) |a| .{ .at = a, .experts = host } else null;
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

fn streamedSum(ctx: MoeCtx, s: api.Stream, l: usize, lat: Arr, weights: Arr, host: []const u32, experts: usize, g: fwd.MoeGeometry, engine: *expert_stream.Engine, at: ?fwd.At) !Arr {
    const slots = engine.slotsPerLayer();
    const groups = try expertGroups(ctx.gpa, host, slots);
    defer ctx.gpa.free(groups);
    const n_groups = plan.bound(groupCount(groups), mostGroups(host.len, experts, slots));
    const occurrences = try ctx.gpa.alloc(u16, host.len);
    defer ctx.gpa.free(occurrences);
    const tapped = try ctx.gpa.alloc(u32, if (at != null) host.len else 0);
    defer ctx.gpa.free(tapped);
    const picks = try ctx.gpa.alloc(u32, host.len);
    defer ctx.gpa.free(picks);
    const rows = try ctx.gpa.alloc(u32, host.len);
    defer ctx.gpa.free(rows);
    const t = api.getShape(lat)[0];
    const row_ids = try ctx.gpa.alloc(u32, @intCast(t));
    defer ctx.gpa.free(row_ids);
    for (row_ids, 0..) |*d, i| d.* = @intCast(i);
    var acc = try fwd.placedZeros(s, t, 1, api.getShape(lat)[1]);
    errdefer api.free(acc);
    const many = if (mostGroups(host.len, experts, slots) > 1) plan.choose(@src(), bool, n_groups > 1) else false;
    var placed: ?Arr = null;
    defer if (placed) |p| {
        api.free(p);
    };
    if (many) placed = try fwd.placedZeros(s, t, g.top_k, api.getShape(lat)[1]);
    var gi: u32 = 0;
    while (gi < (if (many) n_groups else 1)) : (gi += 1) {
        var picked: usize = 0;
        for (host, groups, 0..) |v, gv, i| if (gv == gi) {
            occurrences[picked] = @intCast(v);
            if (at != null) tapped[picked] = v;
            picks[picked] = @intCast(i);
            picked += 1;
        };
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

fn moeEnd(o: *Ops, x: Arr, m: fwd.Moe, g: fwd.MoeGeometry, acc: Arr, at: ?fwd.At) !Arr {
    const y = try o.contiguous(try fwd.moeFinish(o, x, m, g, acc, at));
    try api.eval(y);
    return y;
}

fn moeStqRouted(ctx: MoeCtx, o: *Ops, x: Arr, m: fwd.Moe, g: fwd.MoeGeometry, rb: *const trellis.Ragged, slot_map: ?Arr, at: ?fwd.At, back: ?fwd.Back) !fwd.Fin {
    const share_bf = api.getShape(x)[0] > 1 and at == null and fwd.linearInputDtype(m.lat_down) == .bfloat16 and
        fwd.linearInputDtype(m.shared.gate) == .bfloat16 and fwd.linearInputDtype(m.shared.up) == .bfloat16;
    const x_bf = if (share_bf) try o.cast(x, .bfloat16) else x;
    const router_x = if (api.getShape(x)[0] >= 64 and api.dtype(m.router.weight) == .bfloat16) x_bf else x;
    const eff_map = slot_map orelse ctx.tp_expert_map;
    const rm = try fwd.routeMapped(o, router_x, m.router, g.top_k, g.scale, eff_map);
    const r = rm.routed;
    if (at) |a| {
        const host = try fwd.hostPicks(ctx.gpa, o, r.picks, @intCast(api.getShape(m.router.weight)[0]));
        defer ctx.gpa.free(host);
        try a.tap.routes(a.tap.ctx, a.layer, host, r.weights);
    }
    const lat = try fwd.expertLatent(o, x_bf, m.lat_down, at);
    try fwd.At.input(at, .expert_in, lat);
    const picks = rm.slots orelse r.picks;
    const routed_dt: api.Dtype = if (api.getShape(x)[0] > 1 and at == null and fwd.linearInputDtype(m.lat_up) == .bfloat16) .bfloat16 else .float32;
    const routed = try o.own(try hy4_stq.routedAsWith(o.s, ctx.quant.expert.?, g.swiglu_limit, rb, lat, picks, r.weights, routed_dt, ctx.routed_nax));
    const fin = try fwd.moeFinishBack(o, x_bf, m, g, routed, at, back);
    return .{ .y = try o.contiguous(fin.y), .expanded = fin.expanded, .next = fin.next };
}

pub fn cachePenalty(gpa: std.mem.Allocator, scratch: *StreamScratch, o: *Ops, engine: *expert_stream.Engine, l: usize, router: fwd.Router) !?Arr {
    if (!(engine.cache_bias > 0)) return null;
    const experts: usize = @intCast(api.getShape(router.weight)[0]);
    const host = try StreamScratch.ensure(f32, &scratch.penalty, gpa, experts);
    if (!try engine.cachePenaltyHost(@intCast(l), host)) return null;
    return try o.own(try api.newData(host.ptr, &[_]c_int{@intCast(experts)}, .float32));
}

pub fn prefillSplitKeepAccLive(use_split: bool, rows: c_int, on_engine: bool, has_drop: bool, warm_cache_only: bool) bool {
    return use_split and rows >= 512 and on_engine and !has_drop and !warm_cache_only;
}

pub fn prefillSplitAsync(use_split: bool, rows: c_int, on_engine: bool, dry: bool, has_drop: bool, warm_cache_only: bool) bool {
    return !dry and prefillSplitKeepAccLive(use_split, rows, on_engine, has_drop, warm_cache_only);
}

fn issueHy4Prefetch(ctx: MoeCtx, engine: *expert_stream.Engine, pred_layer: usize, pred_logits: Arr, top_k: usize) void {
    const bias = ctx.router_bias_host[pred_layer] orelse return;
    engine.issueRankedPrefetch(.sigmoid, ctx.s, pred_layer, pred_logits, bias, top_k, ctx.prefetch_n, ctx.prefetch_m);
}

fn packedBiasRouter(
    ctx: MoeCtx,
    o: *Ops,
    engine: *expert_stream.Engine,
    l: usize,
    router: fwd.Router,
    rows_in: usize,
    joined_max: usize,
    dry: bool,
) !fwd.Router {
    if (rows_in == 0 or rows_in > joined_max) return router;
    const delta_pre = engine.layerDelta(l);
    if (!(delta_pre > 0.0)) return router;
    const experts: usize = @intCast(api.getShape(router.weight)[0]);
    // Only a verify's rows have deltas of their own: a wider pass shares one bias row.
    const rows = if (rows_in > expert_bias_ctrl.decode_max_rows) 1 else rows_in;
    const shape = [_]c_int{ @intCast(rows), @intCast(2 * experts) };
    if (dry) {
        const expert_plan = @import("../expert_plan_types.zig");
        if (engine.plan.resident or expert_plan.shared().pick_tolerance > 0 or l >= engine.layers.len) return router;
        const st = &engine.layers[l];
        if (!st.active or st.borrowed or st.resident_map.ctx != null) return router;
        const packed_buf = try StreamScratch.ensure(f32, &ctx.stream_scratch.packed_bias, ctx.gpa, rows * 2 * experts);
        @memset(packed_buf, 0);
        const packed_arr = try o.own(try api.newData(packed_buf.ptr, &shape, .float32));
        return .{ .weight = router.weight, .bias = packed_arr };
    }
    if (ctx.router_bias_host[l]) |base_bias| {
        if (base_bias.len == experts) {
            const packed_buf = try StreamScratch.ensure(f32, &ctx.stream_scratch.packed_bias, ctx.gpa, rows * 2 * experts);
            if (!try engine.fillPackedBiasHost(@intCast(l), base_bias, ctx.router_bias_b0[l], packed_buf)) return router;
            const packed_arr = try o.own(try api.newData(packed_buf.ptr, &shape, .float32));
            return .{ .weight = router.weight, .bias = packed_arr };
        }
    }
    const pen_buf = try StreamScratch.ensure(f32, &ctx.stream_scratch.penalty, ctx.gpa, experts);
    if (!try engine.cachePenaltyHost(@intCast(l), pen_buf)) return router;
    const pen_arr = try o.own(try api.newData(pen_buf.ptr, &[_]c_int{@intCast(experts)}, .float32));
    return fwd.cacheBiased(o, router, pen_arr);
}

fn sampleHy4RouterGaps(
    ctx: MoeCtx,
    o: *Ops,
    engine: *expert_stream.Engine,
    l: usize,
    logits: Arr,
    experts: usize,
) void {
    if (experts < 2) return;
    const bias = ctx.router_bias_host[l] orelse return;
    if (bias.len != experts) return;
    const had = api.engine.errorPending();
    defer api.engine.dropLatchedErrorUnless(had);
    const vals: []const f32 = if (api.isStream(o.s) and api.isOurs(logits)) blk: {
        api.engine.waitWritten(logits) catch return;
        break :blk api.hostResult(f32, logits, null) catch return;
    } else blk: {
        api.eval(logits) catch return;
        break :blk api.data(f32, logits) catch return;
    };
    const total = api.size(logits);
    if (total == 0 or total % experts != 0 or vals.len < total) return;
    const scores = StreamScratch.ensure(f32, &ctx.stream_scratch.gap_scores, ctx.gpa, total) catch return;
    for (vals[0..total], scores) |xv, *sv| {
        const y = 1.0 / (1.0 + @exp(@abs(xv)));
        sv.* = if (xv < 0.0) y else 1.0 - y;
    }
    engine.biasAutoSampleDelta(l, scores, bias, ctx.router_bias_b0[l], experts);
}

fn moeStqStreamed(ctx: MoeCtx, o: *Ops, l: usize, x: Arr, m: fwd.Moe, g: fwd.MoeGeometry, engine: *expert_stream.Engine, at: ?fwd.At) !Arr {
    std.debug.assert(!ctx.stream_scratch.in_use);
    ctx.stream_scratch.in_use = true;
    defer ctx.stream_scratch.in_use = false;
    const dry = api.engine.dryOn();
    const rows_in: usize = @intCast(api.getShape(x)[0]);
    const joined_max: usize = @intCast(fwd.joinedRowsMax());
    const pred_rows_max: usize = @min(joined_max, prefetch_rows_max);
    const pred_layer: ?usize = blk: {
        if (at != null or ctx.prefetch_lead_rows == 0 or rows_in == 0 or rows_in > pred_rows_max) break :blk null;
        const target = l + ctx.prefetch_lead_rows;
        if (target >= ctx.config.layers or ctx.layers[target].ffn != .moe) break :blk null;
        if (!dry and !engine.canPrefetch(@intCast(target))) break :blk null;
        break :blk target;
    };
    if (api.isStream(o.s) and !dry and rows_in <= joined_max and engine.layerDelta(l) > 0.0 and ctx.prefetch_lead_rows > 0 and engine.prefetchPending(@intCast(l))) try api.engine.submit();
    const biased_router = try packedBiasRouter(ctx, o, engine, l, m.router, rows_in, joined_max, dry);
    const sample_gaps = !dry and at == null and rows_in > 0 and rows_in <= joined_max and !engine.warming and ctx.router_bias_host[l] != null and engine.biasAutoActive(l);
    var gap_logits: ?Arr = null;
    const r = if (sample_gaps) blk: {
        const logits = try o.contiguous(try fwd.linearF32(o, x, m.router.weight));
        gap_logits = logits;
        break :blk try fwd.routeFromLogits(o, logits, biased_router, g.top_k, g.scale);
    } else try fwd.route(o, x, biased_router, g.top_k, g.scale);
    const picks_c = if (api.dtype(r.picks) == .uint32) try o.contiguous(r.picks) else try o.contiguous(try o.cast(r.picks, .uint32));
    const pred_logits: ?Arr = if (pred_layer) |pl|
        try o.contiguous(try fwd.linearF32(o, x, ctx.layers[pl].ffn.moe.router.weight))
    else
        null;
    if (api.isStream(o.s) and !dry) {
        try api.engine.submit();
    }
    const experts: usize = @intCast(api.getShape(m.router.weight)[0]);
    const lat = try fwd.expertLatent(o, x, m.lat_down, at);
    try fwd.At.input(at, .expert_in, lat);
    const shape = api.getShape(r.weights);
    const dec = ctx.quant.expert.?;
    const is_wide = shape[0] > fwd.joinedRowsMax();
    const use_split = at == null and is_wide and engine.grouped_union.len == expert_stream.quant.component_count;
    const shared_opt: ?Arr = if (at == null) try fwd.moeShared(o, x, m, null) else null;
    if (api.isStream(o.s) and !api.engine.dryOn()) try api.engine.submit();
    const keep_acc_live = prefillSplitKeepAccLive(use_split, shape[0], api.isStream(o.s), engine.geometry.drop != null, engine.warm_cache_only);
    const pre_async = prefillSplitAsync(use_split, shape[0], api.isStream(o.s), dry, engine.geometry.drop != null, engine.warm_cache_only);
    if (keep_acc_live) {
        if (ctx.last_moe_acc.*) |prev| {
            ctx.last_moe_acc.* = null;
            defer api.free(prev);
            if (pre_async) try api.engine.waitWritten(prev);
        } else if (pre_async and engine.pendingReaders() > 0) {
            try api.synchronize(o.s);
        }
        if (pre_async) {
            engine.drainPendingReaders();
            try engine.startPrefillSplit(@intCast(l));
        }
    }
    errdefer if (pre_async) engine.cancelPrefillSplit();
    const host = if (is_wide)
        try fwd.hostPicksInto(ctx.gpa, &ctx.stream_scratch.picks, o, picks_c, @intCast(experts))
    else
        try fwd.hostPicksAsyncInto(ctx.gpa, &ctx.stream_scratch.picks, o, picks_c, @intCast(experts));
    if (gap_logits) |gl| sampleHy4RouterGaps(ctx, o, engine, l, gl, experts);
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
        const pk = try ko.own(try api.newData(slots.ptr, &[_]c_int{ shape[0], shape[1] }, .uint32));
        const acc = try o.own(try hy4_stq.routed(ko.s, dec, g.swiglu_limit, rb, lat, pk, r.weights));
        if (keep_acc_live and l + 1 < ctx.config.layers) {
            const keep_acc = try api.retain(acc);
            errdefer api.free(keep_acc);
            if (pre_async) try api.engine.submit();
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
    const n_groups: u32 = if (!is_wide and max_groups > 1)
        if (plan.choose(@src(), bool, real_groups > 1)) @intCast(plan.bound(real_groups, max_groups)) else 1
    else
        @intCast(plan.bound(real_groups, max_groups));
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
        const pk = try go.own(try api.newData(slots.ptr, &[_]c_int{ shape[0], shape[1] }, .uint32));
        const acc = try o.own(try hy4_stq.routedAsWith(o.s, dec, g.swiglu_limit, rb, lat, pk, r.weights, .float32, ctx.routed_nax));
        const fin = try o.contiguous(try fwd.moeFinishWithShared(o, x, m, g, acc, shared_opt.?, null));
        if (pred_logits) |pl_arr| {
            if (api.isStream(o.s) and !dry) try api.engine.submit();
            issueHy4Prefetch(ctx, engine, pred_layer.?, pl_arr, @intCast(g.top_k));
        }
        return fin;
    }
    const row_ids = try StreamScratch.ensure(u32, &ctx.stream_scratch.row_ids, ctx.gpa, @intCast(shape[0]));
    for (row_ids, 0..) |*d, i| d.* = @intCast(i);
    const mask_v = try StreamScratch.ensure(f32, &ctx.stream_scratch.mask_v, ctx.gpa, host.len);
    var sum = try fwd.placedZeros(o.s, shape[0], 1, api.getShape(lat)[1]);
    var handed = false;
    errdefer if (!handed) {
        api.free(sum);
    };
    if (api.isStream(o.s) and !api.engine.dryOn()) try api.engine.submit();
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
        const skip_slot: ?u32 = if (@as(usize, @intCast(shape[0])) > trellis.kernels.DECODE_ROWS_MAX) @intCast(rb.experts) else null;
        for (prepared.remapped, groups, slots) |v, gv, *d| d.* = if (gv == gi) v else (skip_slot orelse v);
        {
            var go: Ops = .{ .s = o.s };
            defer go.deinit();
            const pk = try go.own(try api.newData(slots.ptr, &[_]c_int{ shape[0], shape[1] }, .uint32));
            const mask = try go.own(try api.newData(mask_v.ptr, &[_]c_int{ shape[0], shape[1] }, .float32));
            const w = try go.binary(.mul, r.weights, mask);
            var ko: Ops = .{ .s = o.s };
            defer ko.deinit();
            const part = try ko.own(try hy4_stq.routedAsWith(ko.s, dec, g.swiglu_limit, rb, lat, pk, w, .float32, ctx.routed_nax));
            const val = try ko.binary(.add, sum, part);
            try fwd.landRowsAsync(&ko, &sum, val, row_ids);
        }
        if (gi + 1 < n_groups and api.isStream(o.s)) try api.eval(sum);
    }
    handed = true;
    const acc = try o.own(sum);
    if (shared_opt) |sh| {
        const fin = try o.contiguous(try fwd.moeFinishWithShared(o, x, m, g, acc, sh, null));
        if (pred_logits) |pl_arr| {
            if (api.isStream(o.s) and !dry) try api.engine.submit();
            issueHy4Prefetch(ctx, engine, pred_layer.?, pl_arr, @intCast(g.top_k));
        }
        return fin;
    }
    return o.contiguous(try fwd.moeFinish(o, x, m, g, acc, at));
}

fn mostGroups(picks: usize, experts: usize, slots: u16) u32 {
    return @intCast(@max(1, (@min(picks, experts) + slots - 1) / slots));
}

fn prepareRoute(engine: *expert_stream.Engine, layer: u16, occurrences: []const u16, distinct: usize) !expert_stream.Prepared {
    if (plan.current().mode != .dry) return engine.prepareHost(layer, occurrences);
    const workspace = engine.routeMayOverflow(layer, distinct) and plan.choose(@src(), bool, false);
    return engine.prepareDry(layer, occurrences, workspace);
}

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

test "hy4 moe: each row of a verify gets a packed cache bias of its own, a wider pass one for all" {
    const t = std.testing;
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const experts = 6;
    const geom: expert_stream.Geometry = .{ .layers = 1, .experts = experts, .hidden = 32, .intermediate = 16 };
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    t.allocator.free(try @import("../expert_stream_fixtures_test.zig").writeTinyExpertCheckpoint(t.allocator, tmp.dir, experts, geom.hidden, geom.intermediate));
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];
    const per_expert = try @import("../expert_plan_types.zig").expertBytesFor(t.allocator, path, geom, .bf16_fused);
    var engine = try expert_stream.Engine.initWithOptions(t.allocator, path, geom, 2 * per_expert, api.stream(), .{ .io_workers = 1, .bounce_size = 1 << 20, .layout = .bf16_fused, .cache_bias = 0.5 });
    defer engine.deinit();
    try engine.warmCache();

    var scratch: StreamScratch = .{};
    defer scratch.deinit(t.allocator);
    var base: [experts]f32 = @splat(0.0);
    var bias_host: [max_layers]?[]f32 = @splat(null);
    bias_host[0] = &base;
    const b0: [max_layers]f32 = @splat(0.0);
    var ctx: MoeCtx = undefined;
    ctx.gpa = t.allocator;
    ctx.stream_scratch = &scratch;
    ctx.router_bias_host = &bias_host;
    ctx.router_bias_b0 = &b0;
    var o: Ops = .{ .s = api.stream() };
    defer o.deinit();
    const weight = try o.own(try api.newData(&@as([experts]f32, @splat(0.0)), &.{ experts, 1 }, .float32));
    const router: fwd.Router = .{ .weight = weight, .bias = weight };
    for ([_]usize{ 1, 16, 17, 64 }, [_]c_int{ 1, 16, 1, 1 }) |rows_in, rows| {
        const got = try packedBiasRouter(ctx, &o, &engine, 0, router, rows_in, 64, false);
        try t.expectEqualSlices(c_int, &.{ rows, 2 * experts }, api.getShape(got.bias));
    }

    engine.bias_ctrl.armRows(2, &.{ 0.95, 0.4 });
    const armed = try packedBiasRouter(ctx, &o, &engine, 0, router, 2, 64, false);
    // The cache holds expert 0 alone, so the last multiplier of each row is one of its discounts.
    const got = try api.data(f32, armed.bias);
    try t.expect(got[2 * experts - 1] < got[4 * experts - 1] and got[4 * experts - 1] < 1.0);
}
