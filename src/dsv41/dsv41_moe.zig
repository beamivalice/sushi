//! DeepSeek-V4.1-Flash MoE routing, routed/STQ/shared experts, speculative routing & prefetch,
//! async layer-pipeline drain, and Engram layer write.
//!
//! Tier-1 leaf of the `src/dsv41/` model split: imports Tier-0 (`dsv41_weights.zig`) and existing leaves;
//! never imports peer `dsv41_mla.zig`, `dsv41_model.zig`, Tier-3 orchestrators, or upper modules.
const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../mlx.zig");
const log = @import("../log.zig");
const cfg_mod = @import("dsv41_config.zig");
const sc_mod = @import("dsv41_scope.zig");
const kernels = @import("dsv41_kernels.zig");
const qat_mod = @import("dsv41_qat.zig");
const exl3 = @import("sushi_exl3");
const plan_api = @import("../tensor/plan/plan_api.zig");
const tp = @import("../tp.zig");
const prefetch_mod = @import("../expert_stream/prefetch.zig");
const prefetch_cand_max = prefetch_mod.Prefetcher.cand_max;
const loop_mod = @import("dsv41_loop.zig");
const loop_ops = @import("../tensor/loop_ops.zig");
const w_mod = @import("dsv41_weights.zig");

const A = sc_mod.A;
const S = sc_mod.S;
const Scope = sc_mod.Scope;
const none = sc_mod.none;
const dim = sc_mod.dim;
const ci = sc_mod.ci;
const Config = cfg_mod.Config;

const Bank = w_mod.Bank;
const Layer = w_mod.Layer;
const EngramLayer = w_mod.EngramLayer;
const DsparkW = w_mod.DsparkW;
const Experts = w_mod.Experts;
const Expand = w_mod.Expand;
const SharedLayer = w_mod.SharedLayer;
const SharedOp = w_mod.SharedOp;
const Shared = w_mod.Shared;
const HcMix = w_mod.HcMix;
const Unresolved = w_mod.Unresolved;
const Inflight = w_mod.Inflight;
const Trace = w_mod.Trace;
const Profile = w_mod.Profile;
const TapSink = w_mod.TapSink;
const NARROW_ROWS = w_mod.NARROW_ROWS;
const JOINED_NARROW_ROWS = w_mod.JOINED_NARROW_ROWS;

/// Layers whose queued or resident routed chain wrote the new stream itself (`foldsExpand`); a test counts a pass's.
pub var expands_folded: u64 = 0;
/// Decode-width layers whose shared expert ran on the routed chain's launches.
pub var shared_rides: u64 = 0;
pub var spec_kept: u64 = 0;
pub var spec_rebuilt: u64 = 0;
/// Rebuilt layers that recomputed only the picks that missed, and the picks of the rebuilt layers that were recomputed.
pub var spec_redone: u64 = 0;
pub var spec_redo_picks: u64 = 0;
pub var spec_rebuilt_picks: u64 = 0;
/// Prefetch predictions computed (`predictLogits`); a test reads it to see that unprefetchable targets cost none.
pub var prefetch_predicted: u64 = 0;

/// Read-only view of `Model` carried into router, MoE, Engram, and speculative settle operations so
/// `dsv41_moe.zig` stays strictly below `dsv41_model.zig`.
pub const MoeCtx = struct {
    ablation: ?@import("../ablation.zig").Active = null,
    gpa: std.mem.Allocator,
    s: S,
    cfg: *const Config,
    layers: []const Layer,
    experts: *const Experts,
    dspark: ?*const DsparkW,
    act: mlx.mlx_dtype,
    fused: bool,
    shared_fold: bool,
    sync_layers: bool,
    route_spec: bool,
    route_spec_rebuilds: u32,
    prefetch_lead_rows: u8,
    prefetch_n: u8,
    prefetch_m: u8,
    pipe_depth: usize,
    rows: exl3.project_rows.Mode,
    prefill_int8: bool,
    trace: ?*Trace,
    tap: ?TapSink,
    profile: ?*Profile,
    loop_meta: ?loop_mod.Meta = null,
    loop_depth: usize = 1,

    pub fn scope(self: MoeCtx) Scope {
        return .{ .a = self.gpa, .s = self.s, .rows = self.rows, .prefill_int8 = self.prefill_int8 };
    }

    pub fn fusedOn(self: MoeCtx, sc: *const Scope) bool {
        return self.fused and mlx.streamIsGpu(sc.s);
    }

    pub fn prof(self: MoeCtx, rows_n: usize) ?*Profile {
        return w_mod.profFor(self.profile, rows_n);
    }

    pub fn sharedLayer(self: MoeCtx, li: usize, expand: ?Expand) SharedLayer {
        return .{
            .ly = &self.layers[li],
            .li = li,
            .act = self.act,
            .fused = self.fused,
            .swiglu_limit = self.cfg.swiglu_limit,
            .tap = self.tap,
            .expand = expand,
        };
    }
};

/// Mutable pipeline ring view for async layer submission and draining.
pub const PipeCtx = struct {
    s: S,
    pipe: *Inflight,
    pipe_depth: usize,
    drain_fault: if (builtin.is_test) *?anyerror else void,
};

/// The router's picks `idx` (`[L, k]` ids) and their weights `wts` (`[L, k]` f32): sqrt-softplus scores, the f32
/// bias picks only, normalized, times the routed scale.
/// `queued`: the layer's routed chain is queued from the cache map (`Hook.Spec.queue`), whose slots the router then gives.
pub fn router(sc: *Scope, ctx: MoeCtx, li: usize, h: A, img: A, mix: ?*HcMix, queued: bool) !kernels.Routes {
    const c = ctx.cfg;
    const ly = &ctx.layers[li];
    const K = ly.top_k;
    const norm = c.norm_topk and K > 1;
    const rows = dim(h, 0);
    // `img` rows pick by the image bias; the kernel reads a `[L, E]` bias row by row.
    // Scoped to the router so the `[L, E]` bias does not stay pinned in the layer scope through `moe`.
    var bsc = sc.child();
    defer bsc.deinit();
    var bias = if (img.ctx != null and ly.gate_bias_vl.ctx != null) try bsc.where(try bsc.expand(img, -1), ly.gate_bias_vl, ly.gate_bias) else ly.gate_bias;
    // An expert the layer's cache lacks scores lower in a decode-width text pick; the weights stay unbiased.
    if (img.ctx == null and li < c.layers and rows <= exl3.kernels.DECODE_ROWS_MAX) switch (ctx.experts.*) {
        .hook => |hk| if (mlx.engine.isStream(sc.s)) {
            if (hk.penalty_host) |pen_host| {
                const want = if (plan_api.session.mode == .dry) (if (hk.has_penalty) |f| f(hk.ctx, li) else false) else true;
                if (want) {
                    const pen_buf = try sc.a.alloc(f32, c.experts);
                    defer sc.a.free(pen_buf);
                    const applied = if (plan_api.session.mode == .dry) blk: {
                        @memset(pen_buf, 0);
                        break :blk true;
                    } else try pen_host(hk.ctx, li, pen_buf);
                    if (applied) bias = try bsc.add(bias, try bsc.floats(pen_buf, &.{ci(c.experts)}));
                }
            } else if (hk.penalty) |pen_fn| {
                if (plan_api.session.mode != .dry) if (try pen_fn(hk.ctx, li)) |pen| {
                    bias = try bsc.add(bias, pen);
                };
            }
        } else if (hk.penalty) |pen_fn| {
            if (try pen_fn(hk.ctx, li)) |pen| bias = try bsc.add(bias, pen);
        },
        .resident => {},
    };
    if (ctx.fusedOn(sc) and c.experts <= 1024) {
        const gate_rows = if (sc.rows.i8_row32) JOINED_NARROW_ROWS else NARROW_ROWS;
        const logits = if (rows <= gate_rows and c.dim % 8 == 0)
            try kernels.gateLogits(sc, h, ly.gate_w)
        else
            try gateLogitsWide(sc, h, ly.gate_w);
        var r = if (mix) |mx| blk: {
            if (mx.sp != null or mx.z.ctx == null) break :blk try kernels.route(sc, logits, bias, K, norm, c.route_scale);
            // The FFN stage's mixes are split in the router's launch, and a resident layer's slots are mapped in it.
            const eps = try kernels.hcEps(sc, c.eps, c.hc_eps);
            const map = if (li < c.layers) switch (ctx.experts.*) {
                .hook => |hk| if (hk.slot_map) |f| f(hk.ctx, li, queued) else none,
                .resident => none,
            } else none;
            const rs = if (map.ctx != null)
                try kernels.routeSplitSlots(sc, logits, bias, K, norm, c.route_scale, mx.z, c.hc_mult, c.hc_iters, eps, map)
            else
                try kernels.routeSplit(sc, logits, bias, K, norm, c.route_scale, mx.z, c.hc_mult, c.hc_iters, eps);
            mx.sp = .{ .pre = rs.split.pre, .post = rs.split.post, .comb = rs.split.comb };
            break :blk rs.routes;
        } else try kernels.route(sc, logits, bias, K, norm, c.route_scale);
        r.logits = logits;
        try traceRoutes(ctx, li, logits, r);
        try tapRoutes(sc, ctx, li, r);
        return r;
    }
    const logits = try gateLogitsWide(sc, h, ly.gate_w); // [L, E]
    const scores = try sc.op1(mlx.mlx_sqrt, try sc.op2(mlx.mlx_logaddexp, logits, try sc.f(0)));
    const idx = try w_mod.topkRows(sc, ctx.fused, try sc.add(scores, bias), K);
    var wts = try sc.takeAlong(scores, idx, -1);
    if (norm) wts = try sc.div(wts, try sc.add(try sc.sum(wts, -1, true), try sc.f(1e-20)));
    const r: kernels.Routes = .{ .idx = idx, .wts = try sc.mul(wts, try sc.f(c.route_scale)), .logits = logits };
    try traceRoutes(ctx, li, logits, r);
    try tapRoutes(sc, ctx, li, r);
    return r;
}

/// The router's logits of a chunk, `[L, E]` f32: `h` times the router rows `w`, a tile of `gate_tile_rows` rows at a
/// time. The dense product picks its kernel and its k split by the row count (MLX's `steel_matmul`, and the engine's
/// twin of it), and those sum in different orders: with every tile launched as a full one, a row's logits are the
/// same bits whatever the width of the chunk it came in. The engine launches a short tile as a full one over its
/// own rows; MLX offers no such launch, so there the tile is padded by zero rows.
pub fn gateLogitsWide(sc: *Scope, h: A, w: A) !A {
    const L = dim(h, 0);
    const T: usize = @intCast(cfg_mod.gate_tile_rows);
    const hf = try sc.astype(h, .float32);
    const wt = try sc.t2(try sc.astype(w, .float32));
    const n_tiles = (L + T - 1) / T;
    const tiles = try sc.a.alloc(A, n_tiles);
    defer sc.a.free(tiles);
    for (tiles, 0..) |*tile, i| {
        const lo = i * T;
        const hi = @min(L, lo + T);
        const rows = if (lo == 0 and hi == L) hf else try sc.slice(hf, 0, lo, hi);
        if (hi - lo == T) {
            tile.* = try sc.matmul(rows, wt);
            continue;
        }
        if (mlx.engine.isStream(sc.s)) {
            var o = mlx.mlx_array_new();
            tile.* = try sc.res(mlx.engine.matmulRowsAs(&o, rows, wt, T), &o);
            continue;
        }
        const padded = try sc.concat(&.{ rows, try sc.zeros(&.{ ci(T - (hi - lo)), ci(dim(h, 1)) }, .float32) }, 0);
        tile.* = try sc.slice(try sc.matmul(padded, wt), 0, 0, hi - lo);
    }
    return if (n_tiles == 1) tiles[0] else sc.concat(tiles, 0);
}

/// The router's logits and picks, for tests that compare two forwards: a pick may differ only where scores tie.
fn traceRoutes(ctx: MoeCtx, li: usize, logits: A, r: kernels.Routes) !void {
    if (ctx.trace) |t| {
        try t.put("route_logits_{d}", .{li}, logits);
        try t.put("route_idx_{d}", .{li}, r.idx);
    }
}

fn tapRoutes(sc: *Scope, ctx: MoeCtx, li: usize, r: kernels.Routes) !void {
    if (ctx.tap) |t| try t.routes(t.ctx, li, try sc.astype(r.idx, .int32), try sc.astype(r.wts, .float32));
}

/// The layer's banks for the picks `idx`: its stacked experts, or the slabs the expert stream leased (the caller
/// `releaseBanks` once the arrays reading them are evaluated).
fn leaseBanks(sc: *Scope, ctx: MoeCtx, li: usize, idx: A) !Experts.Lease {
    // A DSpark stage's experts are always resident.
    if (li >= ctx.cfg.layers) return .{ .banks = ctx.dspark.?.banks[li - ctx.cfg.layers], .local = idx };
    return switch (ctx.experts.*) {
        .resident => |banks| .{ .banks = banks[li], .local = idx },
        .hook => |hk| hk.lease(hk.ctx, sc, li, idx),
    };
}

fn releaseBanks(ctx: MoeCtx, li: usize) void {
    if (li >= ctx.cfg.layers) return;
    switch (ctx.experts.*) {
        .resident => {},
        .hook => |hk| hk.release(hk.ctx),
    }
}

fn sharedQuant(ly: *const Layer) ?kernels.SharedLins {
    for (ly.shared) |l| if (l.s.ctx == null or l.stq != null) return null;
    return .{
        .gate = .{ .w = ly.shared[0].w, .s = ly.shared[0].s },
        .up = .{ .w = ly.shared[1].w, .s = ly.shared[1].s },
        .down = .{ .w = ly.shared[2].w, .s = ly.shared[2].s },
    };
}

pub const SegFfnIn = struct { x1: A, h2: A, r: kernels.Routes, sf: qat_mod.Split };

/// Fused segment FFN-in (HC-expand + FFN norm + routing with optional expert-stream penalty/slot_map).
pub fn segFfnIn(sc: *Scope, ctx: MoeCtx, li: usize, x_attn: A, a: A, expanded: bool, sa: qat_mod.Split, spec_on: bool) !SegFfnIn {
    const c = ctx.cfg;
    const ly = &ctx.layers[li];
    const rows = dim(x_attn, 0);
    const K = ly.top_k;
    var bias = ly.gate_bias;
    if (li < c.layers and rows <= exl3.kernels.DECODE_ROWS_MAX) switch (ctx.experts.*) {
        .hook => |hk| if (hk.penalty_host) |pen_host| {
            const want = if (plan_api.session.mode == .dry) (if (hk.has_penalty) |f| f(hk.ctx, li) else false) else true;
            if (want) {
                const pen_buf = try sc.a.alloc(f32, c.experts);
                defer sc.a.free(pen_buf);
                const applied = if (plan_api.session.mode == .dry) pen: {
                    @memset(pen_buf, 0);
                    break :pen true;
                } else try pen_host(hk.ctx, li, pen_buf);
                if (applied) bias = try sc.add(bias, try sc.floats(pen_buf, &.{ci(c.experts)}));
            }
        } else if (hk.penalty) |pen_fn| {
            if (plan_api.session.mode != .dry) if (try pen_fn(hk.ctx, li)) |pen| {
                bias = try sc.add(bias, pen);
            };
        },
        .resident => {},
    };
    const map = if (li < c.layers) switch (ctx.experts.*) {
        .hook => |hk| if (hk.slot_map) |f| f(hk.ctx, li, spec_on) else none,
        .resident => none,
    } else none;
    const eps = try kernels.hcEps(sc, c.eps, c.hc_eps);
    const sfi = try kernels.segFfnIn(
        sc,
        if (expanded) a else x_attn,
        if (expanded) null else a,
        .{ .pre = sa.pre, .post = sa.post, .comb = sa.comb },
        .{ .fn_w = ly.hc_ffn.fn_w, .scale = ly.hc_ffn.scale, .base = ly.hc_ffn.base },
        ly.ffn_norm,
        ly.gate_w,
        bias,
        K,
        c.norm_topk and K > 1,
        c.route_scale,
        c.hc_iters,
        eps,
        map,
    );
    return .{
        .x1 = sfi.x1,
        .h2 = sfi.h2,
        .r = sfi.routes,
        .sf = .{ .pre = sfi.split.pre, .post = sfi.split.post, .comb = sfi.split.comb },
    };
}

/// One token's FFN as two kernels (routed and shared gate-up, then routed and shared down summed and expanded
/// into `x1` by `sf`): the new stream, or null where they do not apply.
pub fn ffnDecode(sc: *Scope, ctx: MoeCtx, li: usize, h: A, x1: A, mix: *HcMix) !?A {
    const c = ctx.cfg;
    if (tp.on() or c.expert_dec != null or ctx.tap != null or !ctx.fusedOn(sc) or dim(h, 0) != 1 or !kernels.moeDecodeFits(c.dim, c.moe_inter) or w_mod.sharedLora(&ctx.layers[li])) return null;
    const sh = sharedQuant(&ctx.layers[li]) orelse return null;
    const r = try router(sc, ctx, li, h, none, mix, false);
    const sf = try mix.splitOnce(sc, c);
    const lease = try leaseBanks(sc, ctx, li, r.idx);
    defer releaseBanks(ctx, li);
    errdefer _ = mlx.mlx_synchronize(sc.s);
    const inds = try sc.reshape(lease.local, &.{ci(ctx.layers[li].top_k)});
    const act = try kernels.moeGateUp(sc, h, lease.banks, sh, inds, try sc.reshape(r.wts, &.{ci(ctx.layers[li].top_k)}), c.swiglu_limit);
    const out = try kernels.moeDownExpand(sc, act, lease.banks, sh, inds, x1, try sc.reshape(sf.post, &.{ci(c.hc_mult)}), try sc.reshape(sf.comb, &.{ ci(c.hc_mult), ci(c.hc_mult) }));
    // Every slab reader completes before another layer can refill the union.
    try mlx.check(mlx.mlx_array_eval(out));
    if (ctx.prof(1)) |p| try p.mark(.routed, &.{out});
    return try sc.reshape(out, mlx.getShape(x1));
}

fn gatherSorted(sc: *Scope, x: A, b: Bank, sidx: A) !A {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_gather_qmm(&o, x, b.w, b.s, none, none, sidx, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(4), "mxfp4", true, sc.s), &o);
}

/// The routed experts over many rows at once, sorted by expert so each bank streams once, plus the shared expert
/// `sy`: `[L, dim]` in the activation dtype.
fn moeWide(sc: *Scope, ctx: MoeCtx, li: usize, h: A, r: kernels.Routes, sy: A) !A {
    const c = ctx.cfg;
    const L = dim(h, 0);
    const k = ctx.layers[li].top_k;
    const n = L * k;
    const lease = try leaseBanks(sc, ctx, li, r.idx);
    defer releaseBanks(ctx, li);
    errdefer _ = mlx.mlx_synchronize(sc.s);
    const flat = try sc.reshape(try sc.astype(lease.local, .uint32), &.{ci(n)});
    const order = try sc.argsort(flat);
    const inv = try sc.argsort(order);
    const rows = try sc.op2(mlx.mlx_floor_divide, order, try sc.astype(try sc.i(@intCast(k)), .uint32));
    const sidx = try sc.take(flat, order, 0);
    const xs = try sc.reshape(try sc.take(h, rows, 0), &.{ ci(n), 1, ci(dim(h, 1)) });
    const g = try gatherSorted(sc, xs, lease.banks.gate, sidx);
    const u = try gatherSorted(sc, xs, lease.banks.up, sidx);
    const w_sorted = try sc.take(try sc.reshape(r.wts, &.{ci(n)}), order, 0);
    const act = try kernels.moeAct(sc, g, u, w_sorted, c.swiglu_limit);
    if (ctx.tap) |t| {
        const global = try sc.take(try sc.reshape(try sc.astype(r.idx, .uint32), &.{ci(n)}), order, 0);
        try t.expert_act(t.ctx, li, try sc.reshape(act, &.{ ci(n), ci(c.moe_inter) }), try sc.reshape(try sc.astype(global, .int32), &.{ ci(n), 1 }));
    }
    const dn = try gatherSorted(sc, act, lease.banks.down, sidx);
    const out = try kernels.moeCombine(sc, try sc.reshape(dn, &.{ ci(n), ci(dim(h, 1)) }), inv, sy, k);
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

/// `routedSum` over the layer's banks or leased slabs with the tap reading the activations, for the composed chains
/// (`moeWide` taps the fused arm).
fn routedTapped(sc: *Scope, ctx: MoeCtx, t: TapSink, li: usize, h: A, r: kernels.Routes) !A {
    const lease = try leaseBanks(sc, ctx, li, r.idx);
    defer releaseBanks(ctx, li);
    errdefer _ = mlx.mlx_synchronize(sc.s);
    const out = try w_mod.routedSumTapped(sc, ctx.cfg, ctx.act, h, lease.banks, lease.local, r.wts, .{ .tap = t, .li = li, .ids = r.idx });
    // Every slab reader completes before another layer can refill the union.
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

/// Raw trellis shared-expert bank without `dsv41_weights.sharedBank`'s `sharedLora` exclusion.
fn sharedBankRaw(ly: *const Layer) ?exl3.rate_groups.SharedExpert {
    const q = [3]w_mod.Stq{
        ly.shared[0].stq orelse return null,
        ly.shared[1].stq orelse return null,
        ly.shared[2].stq orelse return null,
    };
    if (!std.meta.eql(q[0].dec, q[1].dec) or !std.meta.eql(q[0].dec, q[2].dec)) return null;
    return .{
        .bank = .{ .gate = q[0].p, .up = q[1].p, .down = q[2].p },
        .dec = q[0].dec,
        .lane = if (ly.shared_lane) |*l| l else null,
    };
}

fn routedWithShared(sc: *Scope, sl: SharedLayer, out_dt: mlx.mlx_dtype, limit: c_int, rb: *const exl3.Ragged, x: A, flat: A, scores: A, k: c_int, expand: ?Expand, keep: ?*exl3.rate_groups.Kept, allow_shared_lora: bool) !?A {
    const ly = sl.ly;
    const has_lora = w_mod.sharedLora(ly);
    if (has_lora and (!allow_shared_lora or keep != null or sl.act != .bfloat16 or mlx.mlx_array_dtype(x) != .bfloat16 or sl.tap != null)) return null;
    const se = (if (has_lora) sharedBankRaw(ly) else w_mod.sharedBank(ly)) orelse return null;
    const epi: ?exl3.rate_groups.StreamExpand = if (expand) |e| .{ .x = e.x, .post = e.post, .comb = e.comb } else null;
    var shared_lora: ?exl3.rate_groups.SharedLora = null;
    var msc = sc.child();
    defer msc.deinit();
    if (has_lora) {
        const l = ly.lora.?;
        var cfg: exl3.rate_groups.SharedLora = .{ .down_fn = loop_ops.loraDown };
        if (l.ffn_in_stack) |stk| {
            const p0 = l.sh[0].?;
            const p1 = l.sh[1].?;
            const mid = try msc.keep(try loop_ops.loraDown(sc.s, x, stk.a_t));
            cfg.mid_g = mid;
            cfg.mid_u = mid;
            cfg.b_g = p0.b;
            cfg.b_u = p1.b;
            cfg.scale_g = p0.scale;
            cfg.scale_u = p1.scale;
            cfg.sushi_g = p0.round == .sushi;
            cfg.sushi_u = p1.round == .sushi;
            cfg.mg_off = 0;
            cfg.mu_off = @intCast(stk.r0);
        } else {
            if (l.sh[0]) |p0| if (!p0.zero and p0.scale != 0.0) {
                cfg.mid_g = try msc.keep(try loop_ops.loraDown(sc.s, x, p0.a_t));
                cfg.b_g = p0.b;
                cfg.scale_g = p0.scale;
                cfg.sushi_g = p0.round == .sushi;
            };
            if (l.sh[1]) |p1| if (!p1.zero and p1.scale != 0.0) {
                cfg.mid_u = try msc.keep(try loop_ops.loraDown(sc.s, x, p1.a_t));
                cfg.b_u = p1.b;
                cfg.scale_u = p1.scale;
                cfg.sushi_u = p1.round == .sushi;
            };
        }
        if (l.sh[2]) |p2| if (!p2.zero and p2.scale != 0.0) {
            cfg.a_t_down = p2.a_t;
            cfg.b_down = p2.b;
            cfg.scale_down = p2.scale;
            cfg.sushi_down = p2.round == .sushi;
        };
        shared_lora = cfg;
    }
    // The multi-row shared NAX reduction has a different sum order from the one-row chain.
    // Unlock NAX shared (and unfolded routed NAX) at 9..16 rows when the caller explicitly opted the joined
    // batch into non-bit-exact NAX (`lm_head_nax`, i.e., unseeded non-greedy serving or `draftBatch`), keeping
    // greedy/seeded/1..8-row passes strictly bit-exact.
    const allow_shared_nax = sc.rows.lm_head_nax and dim(x, 0) > @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX));
    const y = try exl3.rate_groups.moeDecodeClampedSharedFusedWith(sc.s, x, rb, flat, scores, k, out_dt, se, limit, .{
        .expand = epi,
        .keep = keep,
        .shared_nax_off = sc.rows.exact and !allow_shared_nax,
        .shared_lora = shared_lora,
    }) orelse return null;
    shared_rides += 1;
    return try sc.keep(y);
}

fn prefillWithShared(sc: *Scope, ly: *const Layer, limit: c_int, rb: *const exl3.Ragged, x: A, flat: A, scores: A, k: c_int, early: ?*exl3.rate_groups.EarlyPlanes) !?A {
    const se = w_mod.sharedBank(ly) orelse return null;
    const y = try exl3.rate_groups.moePrefillSharedFusedEarly(sc.s, x, rb, flat, scores, k, limit, se, early) orelse return null;
    return try sc.keep(y);
}

/// `x` `[L, dim]` through the trellis banks `rb` at the picks `slots` (`[L, k]` ids of `rb`) weighted `wts`: the clamped
/// SwiGLU of each, summed, plus the shared expert's output (`[L, dim]`, f32). Decode-width chunks ride the
/// one-dispatch-per-stage decode chain, whose reduce adds the shared expert, wider ones the grouped GEMM.
pub fn stqRouted(sc: *Scope, dec: exl3.format.Decode, limit: c_int, rb: *const exl3.Ragged, x: A, slots: A, wts: A, shared: SharedOp) !A {
    return stqRoutedEarlyWith(sc, dec, limit, rb, x, slots, wts, shared, null, null, true, true);
}

/// `stqRouted` at decode width, keeping the down planes of the fused chain in `keep` where that chain runs.
pub fn stqRoutedKept(sc: *Scope, dec: exl3.format.Decode, limit: c_int, rb: *const exl3.Ragged, x: A, slots: A, wts: A, shared: SharedOp, keep: *exl3.rate_groups.Kept) !A {
    return stqRoutedEarlyWith(sc, dec, limit, rb, x, slots, wts, shared, null, keep, true, false);
}

/// `stqRouted` over the slots `host_slots` (flat, as `slots`), reusing the planes `kept` holds for every pick not in `bad`
/// (flat positions): the same bytes, with only the picks that changed recomputed. Null where the chain keeps no planes.
pub fn stqRoutedRedo(sc: *Scope, dec: exl3.format.Decode, limit: c_int, rb: *const exl3.Ragged, x: A, slots: A, host_slots: []const u16, wts: A, shared: SharedOp, kept: exl3.rate_groups.Kept, bad: []const u32) !?A {
    if (shared != .layer or dim(x, 0) > exl3.kernels.DECODE_ROWS_MAX) return null;
    const sl = shared.layer;
    const se = w_mod.sharedBank(sl.ly) orelse return null;
    const L = dim(x, 0);
    const k: c_int = @intCast(dim(slots, 1));
    const flat = try sc.reshape(try sc.astype(slots, .uint32), &.{ci(L) * k});
    const scores = try sc.reshape(try sc.astype(wts, .float32), &.{ci(L) * k});
    try dec.requireTable();
    exl3.kernels.setDecodeParams(dec);
    const out_dt: mlx.mlx_dtype = if (tp.on()) sl.act else .float32;
    const y = try exl3.rate_groups.moeDecodeClampedSharedRedo(sc.s, x, rb, flat, host_slots, scores, k, out_dt, se, limit, kept, bad) orelse return null;
    return try sc.reshape(try sc.keep(y), &.{ ci(L), ci(dim(x, 1)) });
}

/// `stqRouted` with shared-folded LoRA disabled (used by speculative settle on streamed layers so
/// `route_spec=true` matches `route_spec=false` bit-for-bit on adapted non-resident layers).
pub fn stqRoutedNoLora(sc: *Scope, dec: exl3.format.Decode, limit: c_int, rb: *const exl3.Ragged, x: A, slots: A, wts: A, shared: SharedOp) !A {
    return stqRoutedEarlyWith(sc, dec, limit, rb, x, slots, wts, shared, null, null, false, false);
}

/// `stqRouted`, a wide chunk keeping each pool's gate and up planes in `early` (`rate_groups.EarlyPlanes`).
pub fn stqRoutedEarly(sc: *Scope, dec: exl3.format.Decode, limit: c_int, rb: *const exl3.Ragged, x: A, slots: A, wts: A, shared: SharedOp, early: ?*exl3.rate_groups.EarlyPlanes, keep: ?*exl3.rate_groups.Kept) !A {
    return stqRoutedEarlyWith(sc, dec, limit, rb, x, slots, wts, shared, early, keep, true, false);
}

/// Whether a `17..JOINED_NARROW_ROWS` joined `.rows` pass stays on the decode MoE entry
/// (`moeDecodeClampedWith`, which redirects `17..32` NAX rows to sorted INT8/BF16 NAX MoE with
/// `finishSortedInverseSharedExpand` / `finishSortedInverseShared`, and widens non-NAX SIMD fallback to
/// `group = 4` + `downFinishReduceSharedExpand`) paired with INT8 NAX row-32 `sharedExpert`, instead of
/// falling off the 16-row cliff into `moePrefillSharedFusedEarly`.
/// Gated on `rows_mode.i8_row32` (`.rows` only, never solo `.prefill`) so solo prefill keeps its wide path
/// and never triggers un-warmed `NSLOTS` PSOs on non-joined loads.
pub fn joinedDecodeMoeRow(rows: usize, top_k: usize, rows_mode: exl3.project_rows.Mode) bool {
    return rows > exl3.kernels.DECODE_ROWS_MAX and
        rows <= JOINED_NARROW_ROWS and
        rows_mode.i8_row32 and
        rows * top_k <= @as(usize, @intCast(exl3.policy.DECODE_GROUP_MAX_SLOTS));
}

/// Host-testable resolution of the EXL3 ragged MoE decode policy and arm selected by `stqRouted`
/// for a joined `17..32`-row pass (`joinedDecodeMoeRow == true`) given bank geometry, expand state,
/// active device profile, and policy overrides.
pub fn joinedDecodeMoeDispatch(
    rows: usize,
    top_k: usize,
    experts: usize,
    hidden: usize,
    inter: usize,
    tile_major: bool,
    has_expand: bool,
    rows_mode: exl3.project_rows.Mode,
    profile: exl3.device.Profile,
    overrides: exl3.policy.Overrides,
) ?struct { dp: exl3.policy.DecodePolicy, arm: exl3.policy.RaggedDecodeArm } {
    if (!joinedDecodeMoeRow(rows, top_k, rows_mode)) return null;
    const r: c_int = @intCast(rows);
    const k: c_int = @intCast(top_k);
    const nslots = r * k;
    const geo: exl3.policy.Geometry = .{
        .hidden = @intCast(hidden),
        .inter = @intCast(inter),
        .experts = @intCast(experts),
        .topk = k,
        .tile_major = tile_major,
    };
    const dp = exl3.policy.decodePolicy(.none, geo, r, nslots, profile, false, overrides);
    const arm = exl3.policy.raggedDecodeArm(dp, r, nslots, k, 7, true, false, has_expand, true, true, true);
    return .{ .dp = dp, .arm = arm };
}

fn stqRoutedEarlyWith(sc: *Scope, dec: exl3.format.Decode, limit: c_int, rb: *const exl3.Ragged, x: A, slots: A, wts: A, shared: SharedOp, early: ?*exl3.rate_groups.EarlyPlanes, keep: ?*exl3.rate_groups.Kept, allow_shared_lora: bool, allow_joined_decode: bool) !A {
    const L = dim(x, 0);
    const k: c_int = @intCast(dim(slots, 1));
    const flat = try sc.reshape(try sc.astype(slots, .uint32), &.{ci(L) * k});
    const scores = try sc.reshape(try sc.astype(wts, .float32), &.{ci(L) * k});
    try dec.requireTable();
    exl3.kernels.setDecodeParams(dec);
    // `shared.expandOf()`: the new stream rather than the sum, written directly by the finish reduce.
    const expand: ?Expand = shared.expandOf();
    const joined_decode = allow_joined_decode and early == null and !rb.prefill_only and joinedDecodeMoeRow(L, @intCast(k), sc.rows);
    // The decode reduce returns one row as `[dim]`.
    if (L <= exl3.kernels.DECODE_ROWS_MAX or joined_decode) {
        if (L <= exl3.kernels.DECODE_ROWS_MAX and shared == .layer) {
            const sl = shared.layer;
            const out_dt: mlx.mlx_dtype = if (tp.on()) sl.act else .float32;
            if (try routedWithShared(sc, sl, out_dt, limit, rb, x, flat, scores, k, expand, keep, allow_shared_lora)) |y| return sc.reshape(y, if (expand) |e| mlx.getShape(e.x) else &.{ ci(L), ci(dim(x, 1)) });
        }
        const sy = try shared.value(sc, x);
        // The shared chain left its own codec active.
        exl3.kernels.setDecodeParams(dec);
        if (expand) |e| {
            const epi: exl3.rate_groups.StreamExpand = .{ .x = e.x, .post = e.post, .comb = e.comb };
            const y = try sc.keep(try exl3.rate_groups.moeDecodeClampedWith(sc.s, x, rb, flat, scores, k, .float32, sy, null, limit, .{ .expand = epi }));
            return sc.reshape(y, mlx.getShape(e.x));
        }
        return sc.reshape(try sc.keep(try exl3.rate_groups.moeDecodeClamped(sc.s, x, rb, flat, scores, k, .float32, sy, null, limit)), &.{ ci(L), ci(dim(x, 1)) });
    }
    if (shared == .layer) {
        if (try prefillWithShared(sc, shared.layer.ly, limit, rb, x, flat, scores, k, early)) |y| return y;
    }
    const sy = try shared.value(sc, x);
    exl3.kernels.setDecodeParams(dec);
    const y = try sc.astype(try sc.keep(try exl3.rate_groups.moePrefillEarly(sc.s, x, rb, flat, scores, k, limit, early)), .float32);
    return sc.add(y, try sc.astype(sy, .float32));
}

/// `stqRoutedEarly` for a wide chunk on the engine of our own, reading the route's experts group by group as the chain
/// asks for them (`rate_groups.FillStages`), so each group's GEMMs run while the next is read.
pub fn stqRoutedStaged(sc: *Scope, dec: exl3.format.Decode, limit: c_int, x: A, slots: A, wts: A, shared: SharedOp, stages: exl3.rate_groups.FillStages) !A {
    const L = dim(x, 0);
    std.debug.assert(L > exl3.kernels.DECODE_ROWS_MAX);
    const k: c_int = @intCast(dim(slots, 1));
    const flat = try sc.reshape(try sc.astype(slots, .uint32), &.{ci(L) * k});
    const scores = try sc.reshape(try sc.astype(wts, .float32), &.{ci(L) * k});
    try dec.requireTable();
    exl3.kernels.setDecodeParams(dec);
    if (shared == .layer) {
        if (w_mod.sharedBank(shared.layer.ly)) |se| {
            if (try exl3.rate_groups.moePrefillSharedFusedStaged(sc.s, x, flat, scores, k, limit, se, stages)) |y| return try sc.keep(y);
        }
    }
    const sy = try shared.value(sc, x);
    exl3.kernels.setDecodeParams(dec);
    const y = try sc.astype(try sc.keep(try exl3.rate_groups.moePrefillStaged(sc.s, x, flat, scores, k, limit, stages)), .float32);
    return sc.add(y, try sc.astype(sy, .float32));
}

// ── async prefill pipeline ring ─────────────────────────────────────────

/// Whether a chunk of `rows` runs its layers pipelined: wide chunks whose layers are submitted asynchronously while the
/// host waits only for the oldest of `pipe_depth` in flight. Streamed experts write slabs from the host per layer, so
/// only a resident load pipelines.
/// Whether a pass of `rows` pipelines its layers: prefill widths only, and none of the diagnostics that time or read a
/// layer when it ends.
///
/// A streamed expert layer reads its picks on the host before it writes any slab, and that read waits for the router,
/// which needs the previous layer's routed output, so no queued layer still reads a slab being refilled. That holds
/// only inside one pass: `extendState` drains before it returns.
pub fn pipeOn(ctx: MoeCtx, rows: usize) bool {
    return ctx.pipe_depth > 0 and rows > exl3.kernels.DECODE_ROWS_MAX and !ctx.sync_layers and
        ctx.profile == null and ctx.trace == null and ctx.tap == null;
}

/// Whether routed experts stream through a reused host-written slab: a hook whose experts are not all resident does.
pub fn streamsExperts(experts: *const Experts) bool {
    return switch (experts.*) {
        .resident => false,
        .hook => |hk| if (hk.all_resident) |f| !f(hk.ctx) else true,
    };
}

/// Submits `ev` as one command buffer and keeps a handle to `x` in `pipe`; waits on the oldest when more than
/// `pipe_depth` are in flight.
pub fn pipeSubmit(pc: PipeCtx, ev: []const A, x: A) !void {
    try w_mod.submitAll(ev);
    if (pc.pipe.push(pc.pipe_depth, w_mod.handle(x))) |old| try w_mod.waitFree(old);
}

/// Waits for every pipelined layer and for the rest queued on the stream. A failed wait still empties the ring.
/// Returns at once with nothing in flight, so decode and verify passes pay no stream sync for it.
pub fn pipeDrain(pc: PipeCtx) !void {
    if (comptime builtin.is_test) if (pc.drain_fault.*) |e| return e;
    if (pc.pipe.n == 0) return;
    var first: ?anyerror = null;
    while (pc.pipe.pop()) |x| w_mod.waitFree(x) catch |e| {
        if (first == null) first = e;
    };
    _ = mlx.mlx_synchronize(pc.s);
    if (first) |e| return e;
}

/// Drains pipelined layers before moving or dropping state, clearing any newly latched MLX error.
pub fn drainQuietly(pc: PipeCtx, comptime msg: ?[]const u8) void {
    const had = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had);
    pipeDrain(pc) catch |e| if (msg) |fmt| log.warn(fmt, .{@errorName(e)});
}

// ── MoE dispatch, speculative routing & Engram ──────────────────────────

/// Whether layer `li`'s experts are all resident, so its picks map to slots on the GPU and the host never reads them.
pub fn residentLayer(ctx: MoeCtx, li: usize) bool {
    if (li >= ctx.cfg.layers) return false;
    const hk = switch (ctx.experts.*) {
        .hook => |hk| hk,
        .resident => return false,
    };
    const f = hk.slot_map orelse return false;
    return f(hk.ctx, li, false).ctx != null;
}

/// Whether the layer's routed chain, queued from the cache map or mapped on a resident layer, writes the new
/// hyper-connection stream itself: a trellis layer of the backbone at decode width, where `hcExpand` is the kernel and
/// nothing reads the sum.
pub fn foldsExpand(ctx: MoeCtx, sh: *const Shared, li: usize, x1: A) bool {
    const rows = dim(x1, 0);
    const resident_or_dspark = if (li < ctx.cfg.layers)
        (sh.spec_on or (residentLayer(ctx, li) and ctx.layers[li].shared[0].stq != null)) and ctx.experts.* == .hook
    else
        ctx.dspark != null and ctx.layers[li].shared[0].stq != null;
    const decode_rows = rows <= exl3.kernels.DECODE_ROWS_MAX or (!sh.spec_on and joinedDecodeMoeRow(rows, ctx.layers[li].top_k, ctx.rows));
    return !tp.on() and (!w_mod.sharedLora(&ctx.layers[li]) or !sh.spec_on) and ctx.fused and mlx.streamIsGpu(ctx.s) and resident_or_dspark and sh.img.ctx == null and ctx.cfg.expert_dec != null and
        decode_rows and ctx.trace == null and ctx.tap == null and ctx.prof(rows) == null and
        kernels.hcExpandServes(x1) and mlx.mlx_array_dtype(x1) == ctx.act;
}

/// `r`: the router's picks, made in the caller's scope so the hc split they may carry outlives this one.
/// `ride`: arrays independent of the router (the FFN's hc split) that go out with its picks.
/// `expand`: the stream the sum is expanded into, which the route-spec queue and a resident layer take (`foldsExpand`);
/// the result is then the new stream.
pub fn moe(sc: *Scope, ctx: MoeCtx, li: usize, h: A, sh: *Shared, r: kernels.Routes, ride: []const A, expand: ?Expand) !A {
    const c = ctx.cfg;
    const ly = &ctx.layers[li];
    const pf = ctx.prof(dim(h, 0));
    if (pf) |p| try p.mark(.router, &.{ r.idx, r.wts });
    if (expand) |e| if (!foldsExpand(ctx, sh, li, e.x)) return error.Dsv41ExpandNotFolded;
    if (c.expert_dec) |dec| {
        if (li >= c.layers) {
            return sc.astype(try stqRouted(sc, dec, @intFromFloat(c.swiglu_limit), &ctx.dspark.?.stq[li - c.layers], h, r.idx, r.wts, .{ .layer = ctx.sharedLayer(li, expand) }), ctx.act);
        }
        const hk = switch (ctx.experts.*) {
            .resident => return error.Dsv41StqExpertsStream,
            .hook => |hk| hk,
        };
        if (sh.spec_on) {
            const target = prefetchTarget(ctx, sh, li, dim(h, 0));
            // Submitted ahead of the chain, with the picks, so the host's read of it waits for nothing but the router.
            // Without a prediction the host reads the picks only after the next layer is submitted: they leave with this layer's.
            const pred = if (target) |j| try predictLogits(sc, ctx, h, j) else none;
            var rode: [w_mod.max_ride]A = undefined;
            @memcpy(rode[0..ride.len], ride);
            const rode_n = ride.len + @intFromBool(pred.ctx != null);
            if (pred.ctx != null) rode[ride.len] = pred;
            var q = try hk.spec.?.queue(hk.ctx, sc, li, h, r.idx, r.local, r.wts, .{ .layer = ctx.sharedLayer(li, expand) }, if (pred.ctx != null) rode[0..rode_n] else null);
            errdefer q.kept.deinit();
            const out = try sc.astype(q.out, ctx.act);
            sh.spec = .{ .li = li, .map = q.map, .h = sc.out(h), .idx = sc.out(q.idx), .wts = sc.out(r.wts), .kept = q.kept };
            if (pred.ctx != null) {
                sh.spec.?.pred = sc.out(pred);
                sh.spec.?.pred_layer = target.?;
                sh.spec.?.pred_visit = sh.visit + ctx.prefetch_lead_rows;
            }
            return out;
        }
        // At decode widths the GPU runs the shared expert while the host reads the picks and fills the misses, and the
        // layer is only submitted: the next layer's picks depend on it, so their read is the one wait per layer.
        // On Cooler resident layers the host never reads the picks, so skip the per-layer CB split.
        const rows = dim(h, 0);
        const early = !ctx.sync_layers and rows <= exl3.kernels.DECODE_ROWS_MAX;
        const resident = residentLayer(ctx, li);
        const resident_engine = mlx.engine.isStream(ctx.s) and resident;
        if (early and !resident_engine) try w_mod.submitWith(r.idx, ride);
        // A wide chunk's shared expert rides the routed launches when the trellis chain takes it there, and so does a
        // resident layer's at decode widths: no host read of its picks waits for a chain of its own to hide behind.
        // Joined 17..32-row resident passes keep the `moeDecodeClampedWith` entry (sorted INT8/BF16 NAX MoE on
        // matrix-unit GPUs, `group = 4` SIMD fallback off-NAX) paired with INT8 NAX row-32 `sharedExpert` and
        // folded `hcExpand` epilogue (`!wide`, `!rides`).
        const joined_decode = resident and joinedDecodeMoeRow(rows, ly.top_k, ctx.rows);
        const wide = !w_mod.sharedLora(ly) and ctx.tap == null and ctx.shared_fold and rows > exl3.kernels.DECODE_ROWS_MAX and !joined_decode and ly.shared[0].stq != null;
        const lora_rides = w_mod.sharedLora(ly) and rows <= exl3.kernels.DECODE_ROWS_MAX and ctx.act == .bfloat16 and mlx.mlx_array_dtype(h) == .bfloat16;
        const rides = (!w_mod.sharedLora(ly) or lora_rides) and !wide and rows <= exl3.kernels.DECODE_ROWS_MAX and ctx.tap == null and pf == null and ly.shared[0].stq != null and resident;
        const sy: SharedOp = if (wide)
            .{ .layer = ctx.sharedLayer(li, null) }
        else if (rides)
            .{ .layer = ctx.sharedLayer(li, expand) }
        else blk: {
            const sa = try w_mod.sharedExpert(sc, ctx.sharedLayer(li, null), h);
            break :blk if (expand) |e| .{ .array_expand = .{ .y = sa, .expand = e } } else .{ .array = sa };
        };
        if (sy.precomputed()) |sa| {
            if (early and !resident_engine) try w_mod.submit(sa);
            if (pf) |p| try p.mark(.shared, &.{sa});
        }
        const host0 = if (pf != null and hk.host_ns != null) hk.host_ns.?(hk.ctx) else 0;
        const out = try sc.astype(try hk.apply(hk.ctx, sc, li, h, r.idx, r.wts, r.logits, r.local, sy), ctx.act);
        if (pf) |p| {
            try p.mark(.routed, &.{out});
            if (hk.host_ns) |f| p.hostShare(f(hk.ctx) - host0);
        }
        if (!early and !(mlx.engine.isStream(ctx.s) and residentLayer(ctx, li) and !ctx.sync_layers and dim(h, 0) <= JOINED_NARROW_ROWS)) {
            try if (pipeOn(ctx, dim(h, 0))) w_mod.submit(out) else mlx.check(mlx.mlx_array_eval(out));
        }
        return out;
    }
    if (ctx.fusedOn(sc) and dim(h, 0) > 1 and c.dim % 8 == 0) return moeWide(sc, ctx, li, h, r, try w_mod.sharedExpert(sc, ctx.sharedLayer(li, null), h));
    const y = if (li >= c.layers) try w_mod.routedSum(sc, c, ctx.act, h, ctx.dspark.?.banks[li - c.layers], r.idx, r.wts) else if (ctx.tap) |t| try routedTapped(sc, ctx, t, li, h, r) else switch (ctx.experts.*) {
        .resident => |banks| try w_mod.routedSum(sc, c, ctx.act, h, banks[li], r.idx, r.wts),
        .hook => |hk| try hk.apply(hk.ctx, sc, li, h, r.idx, r.wts, r.logits, r.local, null),
    };
    const sy = try w_mod.sharedExpert(sc, ctx.sharedLayer(li, null), h);
    return sc.astype(try sc.add(y, try sc.astype(sy, .float32)), ctx.act);
}

pub fn specCapReached(rollbacks: usize, limit: usize, li: usize) bool {
    const cap = limit + li / 3;
    if (plan_api.session.mode == .dry) return false;
    return rollbacks >= cap;
}

/// The layer whose picks layer `li`'s router input is used to predict, or null where nothing is prefetched.
pub fn prefetchTarget(ctx: MoeCtx, sh: *const Shared, li: usize, rows: usize) ?usize {
    const hk = switch (ctx.experts.*) {
        .resident => return null,
        .hook => |hk| hk,
    };
    if (hk.prefetch == null or rows < 2 or rows > NARROW_ROWS) return null;
    const lead: usize = ctx.prefetch_lead_rows;
    const target: usize = if (ctx.loop_meta) |mt|
        (if (ctx.loop_depth > 1)
            loop_mod.prefetchLayer(mt, ctx.cfg.layers, ctx.loop_depth, sh.visit, lead) orelse return null
        else if (lead == 0 or li + lead >= ctx.cfg.layers)
            return null
        else
            li + lead)
    else if (lead == 0 or li + lead >= ctx.cfg.layers)
        return null
    else
        li + lead;
    if (hk.can_prefetch) |can| if (!can(hk.ctx, target)) return null;
    return target;
}

/// Layer `j`'s router logits over `h`, the input of an earlier layer's router: the stream drifts slowly enough that
/// its top picks are mostly the ones `j` will make.
fn predictLogits(sc: *Scope, ctx: MoeCtx, h: A, j: usize) !A {
    prefetch_predicted += 1;
    const w = ctx.layers[j].gate_w;
    if (ctx.fusedOn(sc) and ctx.cfg.dim % 8 == 0) return kernels.gateLogits(sc, h, w);
    return sc.matmul(try sc.astype(h, .float32), try sc.t2(try sc.astype(w, .float32)));
}

/// The `out.len` experts of `logits` with the highest router pick score (sqrt-softplus plus the pick bias and optional
/// cache-bias penalty), best first; `best` receives their scores.
fn rankPicks(logits: []const f32, bias: []const f32, penalty: ?[]const f32, out: []u16, best: []f32) void {
    prefetch_mod.rankPicks(.sqrt_softplus, logits, bias, penalty, out, best);
}

/// Hands the stream the experts the prefetch layer's router is expected to pick, ranked from `u.pred`.
fn issuePrefetch(ctx: MoeCtx, u: *const Unresolved) !void {
    if (plan_api.session.mode == .dry) return;
    const hk = ctx.experts.hook;
    const prefetch = hk.prefetch orelse return;
    const logits = try sc_mod.hostResultF32Async(u.pred);
    const bias = try sc_mod.hostResultF32Async(ctx.layers[u.pred_layer].gate_bias);
    const rows = dim(u.pred, 0);
    const E = bias.len;
    var pen_stack: [512]f32 = undefined;
    const pen_buf = if (E <= pen_stack.len) pen_stack[0..E] else try ctx.gpa.alloc(f32, E);
    defer if (E > pen_stack.len) ctx.gpa.free(pen_buf);
    const pen: ?[]const f32 = if (hk.prefetch_penalty) |pf_pen| (if (pf_pen(hk.ctx, u.pred_layer, pen_buf)) pen_buf else null) else null;
    const n: usize = @min(if (pen != null) @min(ctx.prefetch_n, ctx.cfg.top_k) else ctx.prefetch_n, prefetch_cand_max, E);
    var cand: [16 * prefetch_cand_max]u16 = undefined;
    var score: [16 * prefetch_cand_max]f32 = undefined;
    for (0..rows) |r| rankPicks(logits[r * E ..][0..E], bias, pen, cand[r * n ..][0..n], score[r * n ..][0..n]);
    if (ctx.loop_depth > 1) if (hk.prefetch_visit) |pf_visit| {
        pf_visit(hk.ctx, u.pred_visit, cand[0 .. rows * n], score[0 .. rows * n], rows, n, ctx.prefetch_m);
        return;
    };
    prefetch(hk.ctx, u.pred_layer, cand[0 .. rows * n], score[0 .. rows * n], rows, n, ctx.prefetch_m);
}

/// The host's check of an unresolved layer: null when its queued chain stands, else the layer's exact output stream.
pub fn settleRecord(ctx: MoeCtx, u: *const Unresolved) !?A {
    const hk = ctx.experts.hook;
    if (u.pred.ctx != null) issuePrefetch(ctx, u) catch {};
    var sc = ctx.scope();
    defer sc.deinit();
    const t0 = w_mod.readStart();
    const sum = try hk.spec.?.settle(hk.ctx, &sc, u.li, u.h, u.idx, u.wts, .{ .layer = ctx.sharedLayer(u.li, null) }, u.map, u.kept);
    w_mod.readDone(w_mod.settle_site, t0);
    if (plan_api.session.mode != .dry) {
        if (sum == null) spec_kept += 1 else spec_rebuilt += 1;
        if ((spec_kept + spec_rebuilt) % 4096 == 0) log.info("[dsv41] route-spec: {d} layers kept, {d} rebuilt after a pick left the map ({d} of those {d} picks recomputed)\n", .{ spec_kept, spec_rebuilt, spec_redo_picks, spec_rebuilt_picks });
    }
    if (sum == null) return null;
    var esc = sc.child();
    defer esc.deinit();
    return esc.out(try w_mod.hcExpand(&esc, ctx.fused, u.x1, try esc.astype(sum.?, ctx.act), u.post, u.comb));
}

// ── Engram layer write ──────────────────────────────────────────────────

/// The gated write of the n-gram rows into the stream `[L, hc, dim]`: `wkv` turns the rows into one key
/// per copy plus a shared value, and the gate is the sigmoid of the signed sqrt of a per-copy
/// normalized stream-key dot.
pub fn engramApply(sc: *Scope, ctx: MoeCtx, e: *const EngramLayer, x: A, rows: A) !A {
    const reshaped = try sc.reshape(rows, &.{ ci(dim(x, 0)), -1 });
    const wkv_in = if (mlx.mlx_array_dtype(reshaped) == ctx.act) reshaped else try sc.astype(reshaped, ctx.act);
    if (ctx.tap) |t| try t.input(t.ctx, e.layer, .engram_in, wkv_in);
    const kv = try e.wkv.apply(sc, wkv_in);
    // One threadgroup a (row, copy) at any width: the op chain's f32 intermediates are ~670 MB each at 8192 rows.
    if (ctx.ablation) |a| {
        var sub = sc.child();
        defer sub.deinit();
        return sc.keep(sub.out(try gate(&sub, ctx.cfg, e.qk, x, kv, a)));
    }
    if (ctx.fusedOn(sc)) return kernels.engramGate(sc, x, kv, e.qk, ctx.cfg.eps);
    return engramGateOps(sc, ctx.cfg, e.qk, x, kv);
}

/// `engramApply`, except on an image span's rows (`img`, none for text): the reference shuts their gate, so
/// they pass through. The image branch runs `engramApply` in a child scope so the unmasked `[L, hc, D]` copy
/// is freed before `attention` and `moe` run, keeping the layer's pool peak within `dsv41_wide_bytes`.
pub fn engramWrite(sc: *Scope, ctx: MoeCtx, e: *const EngramLayer, x: A, rows: A, img: A) !A {
    if (img.ctx == null) return engramApply(sc, ctx, e, x, rows);
    var sub = sc.child();
    defer sub.deinit();
    const y = try engramApply(&sub, ctx, e, x, rows);
    return sc.where(try sub.expand(try sub.expand(img, -1), -1), x, y);
}

/// `engramApply` after `wkv`, as the op chain.
pub fn engramGateOps(sc: *Scope, c: *const Config, qk: A, x: A, kv: A) !A {
    return gate(sc, c, qk, x, kv, null);
}

fn gate(sc: *Scope, c: *const Config, qk: A, x: A, kv: A, active: ?@import("../ablation.zig").Active) !A {
    const L = dim(x, 0);
    const hc = c.hc_mult;
    const d = c.dim;
    const key_ = try sc.reshape(try sc.astype(try sc.slice(kv, -1, 0, hc * d), .float32), &.{ ci(L), ci(hc), ci(d) });
    const raw_value = try sc.astype(try sc.slice(kv, -1, hc * d, (hc + 1) * d), .float32);
    const value = if (active) |a| try @import("dsv41_projection.zig").project(sc, raw_value, a) else raw_value;
    const hf = try sc.astype(x, .float32);
    const eps = try sc.f(c.eps);
    const rs_h = try sc.op1(mlx.mlx_rsqrt, try sc.add(try sc.mean(try sc.op1(mlx.mlx_square, hf), -1, false), eps));
    const rs_k = try sc.op1(mlx.mlx_rsqrt, try sc.add(try sc.mean(try sc.op1(mlx.mlx_square, key_), -1, false), eps));
    const dot = try sc.mul(try sc.mul(try sc.sum(try sc.mul(try sc.mul(hf, qk), key_), -1, false), try sc.mul(rs_h, rs_k)), try sc.f(1.0 / @sqrt(@as(f32, @floatFromInt(d)))));
    const mag = try sc.op1(mlx.mlx_sqrt, try sc.maximum(try sc.op1(mlx.mlx_abs, dot), try sc.f(1e-6)));
    const gate_value = try sc.sigmoid(try sc.where(try sc.lt(dot, try sc.f(0)), try sc.op1(mlx.mlx_negative, mag), mag));
    return sc.astype(try sc.add(hf, try sc.mul(try sc.expand(gate_value, -1), try sc.expand(value, 1))), mlx.mlx_array_dtype(x));
}
