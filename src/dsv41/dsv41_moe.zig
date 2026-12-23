//! DeepSeek-V4.1-Flash MoE routing, routed/STQ/shared experts, speculative routing & prefetch,
//! async layer-pipeline drain, and Engram layer write.
//!
//! Tier-1 leaf of the `src/dsv41/` model split: imports Tier-0 (`dsv41_weights.zig`) and existing leaves;
//! never imports peer `dsv41_mla.zig`, `dsv41_model.zig`, Tier-3 orchestrators, or upper modules.
const std = @import("std");
const shared_cell = @import("../shared_cell.zig");
const arch_msl = @import("msl.zig");
const build_options = @import("build_options");
const mlx = @import("../tensor.zig");
const log = @import("../log.zig");
const cfg_mod = @import("dsv41_config.zig");
const sc_mod = @import("dsv41_scope.zig");
const kernels = @import("dsv41_kernels.zig");
const qat_mod = @import("dsv41_qat.zig");
const exl3 = @import("sushi_trellis");
const plan_api = @import("../tensor/plan/plan_api.zig");
const tp = @import("../tp_types.zig");
const prefetch_mod = @import("../expert_stream_types.zig");
const prefetch_cand_max = prefetch_mod.Prefetcher.cand_max;
const loop_mod = @import("dsv41_loop.zig");
const loop_ops = @import("../tensor/loop_ops.zig");
const w_mod = @import("dsv41_weights.zig");
const rep_stage = @import("../rep_stage.zig");
const types = @import("dsv41_types.zig");
const projection = @import("dsv41_projection.zig");
const catalog = @import("../metallib_resolve_abi.zig");
const metal_def = @import("../metal_def.zig");
const io_util = @import("../io_util.zig");
const expectError = @import("../test_expect.zig").expectError;

fn catalogDtype(dt: mlx.mlx_dtype) ?catalog.Dtype {
    return switch (dt) {
        .bfloat16 => .bfloat16,
        .float32 => .float32,
        .float16 => .float16,
        else => null,
    };
}

fn catalogDtypeIdx(dt: catalog.Dtype) usize {
    return switch (dt) {
        .bfloat16 => 0,
        .float32 => 1,
        .float16 => 2,
        else => unreachable,
    };
}

var engram_abl_ready_cache: [3][3]std.atomic.Value(u8) = @splat(@splat(.init(0)));
var engram_pack_ready_cache: [3][3][2]std.atomic.Value(u8) = @splat(@splat(@splat(.init(0))));

fn engramAblMetallibReady(x_dt: mlx.mlx_dtype, kv_dt: mlx.mlx_dtype) bool {
    const odt = catalogDtype(x_dt) orelse return false;
    const kdt = catalogDtype(kv_dt) orelse return false;
    const slot = &engram_abl_ready_cache[catalogDtypeIdx(odt)][catalogDtypeIdx(kdt)];
    const cached = slot.load(.acquire);
    if (cached != 0) return cached == 2;
    var r: catalog.Resolved = undefined;
    const ok = catalog.resolve(
        "dsv41_engram_abl",
        &.{
            .{ .name = "x", .dtype = odt },
            .{ .name = "kv", .dtype = kdt },
            .{ .name = "qk", .dtype = .float32 },
            .{ .name = "cst", .dtype = .float32 },
            .{ .name = "dir", .dtype = .float32 },
        },
        &.{odt},
        &.{.{ .name = "OT", .value = .{ .dtype = odt } }},
        &r,
    );
    slot.store(if (ok) 2 else 1, .release);
    return ok;
}

fn engramPackMetallibReady(x_dt: mlx.mlx_dtype, kv_dt: mlx.mlx_dtype, ablated: bool) bool {
    const odt = catalogDtype(x_dt) orelse return false;
    const kdt = catalogDtype(kv_dt) orelse return false;
    const slot = &engram_pack_ready_cache[catalogDtypeIdx(odt)][catalogDtypeIdx(kdt)][@intFromBool(ablated)];
    const cached = slot.load(.acquire);
    if (cached != 0) return cached == 2;
    const ok = engramPackMetallibReadyUncached(odt, kdt, ablated);
    slot.store(if (ok) 2 else 1, .release);
    return ok;
}

fn engramPackMetallibReadyUncached(odt: catalog.Dtype, kdt: catalog.Dtype, ablated: bool) bool {
    var r1: catalog.Resolved = undefined;
    var r2: catalog.Resolved = undefined;
    const targs = [_]catalog.RuntimeTarg{
        .{ .name = "OT", .value = .{ .dtype = odt } },
        .{ .name = "KT", .value = .{ .dtype = kdt } },
    };
    if (ablated) {
        const pack_ok = catalog.resolve(
            "dsv41_engram_pack_abl",
            &.{
                .{ .name = "x", .dtype = odt },
                .{ .name = "kv", .dtype = kdt },
                .{ .name = "qk", .dtype = .float32 },
                .{ .name = "cst", .dtype = .float32 },
                .{ .name = "dir", .dtype = .float32 },
            },
            &.{kdt},
            &targs,
            &r1,
        );
        if (!pack_ok) return false;
        return catalog.resolve(
            "dsv41_engram_apply_packed_abl",
            &.{
                .{ .name = "x", .dtype = odt },
                .{ .name = "packed", .dtype = kdt },
                .{ .name = "dir", .dtype = .float32 },
            },
            &.{odt},
            &targs,
            &r2,
        );
    }
    const pack_ok = catalog.resolve(
        "dsv41_engram_pack",
        &.{
            .{ .name = "x", .dtype = odt },
            .{ .name = "kv", .dtype = kdt },
            .{ .name = "qk", .dtype = .float32 },
            .{ .name = "cst", .dtype = .float32 },
        },
        &.{kdt},
        &targs,
        &r1,
    );
    if (!pack_ok) return false;
    return catalog.resolve(
        "dsv41_engram_apply_packed",
        &.{
            .{ .name = "x", .dtype = odt },
            .{ .name = "packed", .dtype = kdt },
        },
        &.{odt},
        &targs,
        &r2,
    );
}

const A = sc_mod.A;
const Scope = sc_mod.Scope;
const none = sc_mod.none;
const dim = sc_mod.dim;
const ci = sc_mod.ci;
const Config = cfg_mod.Config;

const Bank = w_mod.Bank;
const Layer = w_mod.Layer;
const EngramLayer = w_mod.EngramLayer;
const Experts = w_mod.Experts;
const Expand = w_mod.Expand;
const SharedLayer = w_mod.SharedLayer;
const SharedOp = w_mod.SharedOp;
const Shared = w_mod.Shared;
const HcMix = w_mod.HcMix;
const Unresolved = w_mod.Unresolved;
const TapSink = w_mod.TapSink;
const NARROW_ROWS = w_mod.NARROW_ROWS;
const JOINED_NARROW_ROWS = w_mod.JOINED_NARROW_ROWS;

pub const SharedState = struct {
    expands_folded: u64 = 0,
    shared_rides: u64 = 0,
    spec_kept: u64 = 0,
    spec_rebuilt: u64 = 0,
    spec_redone: u64 = 0,
    spec_redo_picks: u64 = 0,
    spec_rebuilt_picks: u64 = 0,
    prefetch_predicted: u64 = 0,
    engram_diag_last: std.Io.Timestamp = .{ .nanoseconds = 0 },
    swift_cfg: ?SwiftPruneConfig = null,
};
pub const state_cell = shared_cell.SharedOwned(.dsv41_forward, SharedState, "dsv41_moe_state", .{});
pub inline fn shared() *SharedState {
    return state_cell.get();
}

pub const EngramShard = types.EngramShard;
pub const MoeCtx = types.MoeCtx;
pub const PipeCtx = types.PipeCtx;

pub const BosKind = w_mod.BosKind;
pub const BosBias = w_mod.BosBias;

pub fn needsRowBias(ly: *const Layer, kind: BosKind) bool {
    return kind == .mixed and ly.gate_bias_non_bos.ctx != null;
}

fn pickBias(ly: *const Layer, kind: BosKind, vision: bool) A {
    if (kind != .all and ly.gate_bias_non_bos.ctx != null) {
        if (vision) return if (ly.gate_bias_vl_non_bos.ctx != null) ly.gate_bias_vl_non_bos else ly.gate_bias_vl;
        return ly.gate_bias_non_bos;
    }
    return if (vision) ly.gate_bias_vl else ly.gate_bias;
}

/// The router's picks `idx` (`[L, k]` ids) and their weights `wts` (`[L, k]` f32): sqrt-softplus scores, the f32
/// bias picks only, normalized, times the routed scale.
/// `queued`: the layer's routed chain is queued from the cache map (`Hook.Spec.queue`), whose slots the router then gives.
pub fn router(sc: *Scope, ctx: MoeCtx, li: usize, h: A, img: A, bos: BosBias, mix: ?*HcMix, queued: bool) !kernels.Routes {
    const c = ctx.cfg;
    const ly = &ctx.layers[li];
    const K = ly.top_k;
    const norm = c.norm_topk and K > 1;
    const rows = dim(h, 0);
    // `img` rows pick by the image bias; the kernel reads a `[L, E]` bias row by row.
    // Scoped to the router so the `[L, E]` bias does not stay pinned in the layer scope through `moe`.
    var bsc = sc.child();
    defer bsc.deinit();
    var bias = pickBias(ly, bos.kind, false);
    if (img.ctx != null) {
        const vl = pickBias(ly, bos.kind, true);
        if (vl.ctx != null) bias = try bsc.where(try bsc.expand(img, -1), vl, bias);
    }
    if (needsRowBias(ly, bos.kind)) bias = try bsc.where(try bsc.expand(bos.mask, -1), ly.gate_bias, bias);
    const sample_bias = bias;
    // An expert the layer's cache lacks scores lower in a decode-width text pick; the weights stay unbiased.
    if (img.ctx == null and li < c.layers and rows <= exl3.kernels.DECODE_ROWS_MAX) switch (ctx.experts.*) {
        .hook => |hk| {
            if (hk.penalty_host) |pen_host| {
                const want = if (plan_api.current().mode == .dry) (if (hk.has_penalty) |f| f(hk.ctx, li) else false) else true;
                if (want) {
                    const pen_buf = try sc.a.alloc(f32, c.experts);
                    defer sc.a.free(pen_buf);
                    const applied = if (plan_api.current().mode == .dry) blk: {
                        @memset(pen_buf, 0);
                        break :blk true;
                    } else try pen_host(hk.ctx, li, pen_buf);
                    if (applied) bias = try bsc.add(bias, try bsc.floats(pen_buf, &.{ci(c.experts)}));
                }
            } else if (hk.penalty) |pen_fn| {
                if (plan_api.current().mode != .dry) if (try pen_fn(hk.ctx, li)) |pen| {
                    bias = try bsc.add(bias, pen);
                };
            }
        },
        .resident => {},
    };
    if (ctx.fusedOn(sc) and c.experts <= 1024) {
        const gate_rows = if (sc.rows.i8_row32) JOINED_NARROW_ROWS else NARROW_ROWS;
        const use_gate_nax = rows > gate_rows and kernels.gateNaxOn() and kernels.gateLogitsNaxFits(h, ly.gate_w) and @import("../router_pf_nax.zig").metallibReady(.bfloat16);
        const logits = if (rows <= gate_rows and c.dim % 8 == 0)
            try kernels.gateLogits(sc, h, ly.gate_w)
        else if (use_gate_nax)
            try kernels.gateLogitsNax(sc, h, ly.gate_w)
        else
            try gateLogitsWide(sc, h, ly.gate_w);
        // `--expert-cache-bias auto`: real decode-width picks feed the per-layer gap calibrator in score space.
        if (rows <= 16 and img.ctx == null and li < c.layers and plan_api.current().mode != .dry) switch (ctx.experts.*) {
            .hook => |hk| sampleRouterGaps(sc.a, hk, li, logits, sample_bias, c.experts, false),
            else => {},
        };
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
    // `--expert-cache-bias auto`: real decode-width picks feed the per-layer gap calibrator in score space.
    if (rows <= 16 and img.ctx == null and li < c.layers and plan_api.current().mode != .dry) switch (ctx.experts.*) {
        .hook => |hk| sampleRouterGaps(sc.a, hk, li, scores, sample_bias, c.experts, true),
        else => {},
    };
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
        var o = mlx.mlx_array_new();
        tile.* = try sc.res(mlx.engine.matmulRowsAs(&o, rows, wt, T), &o);
    }
    return if (n_tiles == 1) tiles[0] else sc.concat(tiles, 0);
}

/// Router score transform matching `dsv41_seg_ffn_in` (`sqrt(softplus(x))`), safe for any finite f32.
fn sqrtSoftplus(x: f32) f32 {
    if (std.math.isNan(x) or x == std.math.inf(f32)) return x;
    return @sqrt(@max(x, 0) + std.math.log1p(@exp(-@abs(x))));
}

/// Feeds decode-width router scores (`sqrt(softplus(z)) + bias`, the native space where `cache_bias` is added) to
/// `Hook.gap_sample`. Converts raw logits and adds `bias_arr` on the host when available so `router` and `segFfnIn`
/// produce identical score-space gaps across Cooler and MLX.
fn sampleRouterGaps(allocator: std.mem.Allocator, hk: w_mod.Experts.Hook, li: usize, arr: A, bias_arr: A, experts: usize, is_scores: bool) void {
    if (plan_api.current().mode == .dry) return;
    const active = hk.gap_sample_active orelse return;
    const gs = hk.gap_sample orelse return;
    if (!active(hk.ctx, li)) return;
    const had = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had);
    const vals = sc_mod.hostResultF32Async(arr) catch return;
    if (experts < 2) return;
    const bsize = if (bias_arr.ctx != null and mlx.mlx_array_dtype(bias_arr) == .float32) mlx.mlx_array_size(bias_arr) else 0;
    const bvals: ?[]const f32 = if (bsize == experts or bsize == vals.len)
        sc_mod.hostResultF32Async(bias_arr) catch null
    else
        null;
    if (is_scores and bvals == null) {
        gs(hk.ctx, li, vals, experts);
        return;
    }
    const rows = vals.len / experts;
    var stack_buf: [1024]f32 = undefined;
    const row_buf: []f32 = if (experts <= stack_buf.len)
        stack_buf[0..experts]
    else
        allocator.alloc(f32, experts) catch return;
    defer if (experts > stack_buf.len) allocator.free(row_buf);
    for (0..rows) |r| {
        const src = vals[r * experts ..][0..experts];
        if (bvals) |all_b| {
            const bv = if (all_b.len == vals.len) all_b[r * experts ..][0..experts] else all_b;
            for (src, bv, row_buf) |x, b, *dst| dst.* = (if (is_scores) x else sqrtSoftplus(x)) + b;
        } else {
            for (src, row_buf) |x, *dst| dst.* = sqrtSoftplus(x);
        }
        gs(hk.ctx, li, row_buf, experts);
    }
}

/// The router's logits and picks, for tests that compare two forwards: a pick may differ only where scores tie.
fn traceRoutes(ctx: MoeCtx, li: usize, logits: A, r: kernels.Routes) !void {
    if (ctx.trace) |t| {
        try t.put("route_logits_{d}", .{li}, logits);
        try t.put("route_idx_{d}", .{li}, r.idx);
    }
}

fn tapRoutes(sc: *Scope, ctx: MoeCtx, li: usize, r: kernels.Routes) !void {
    if (ctx.tap) |t| try t.callRoutes(li, try sc.astype(r.idx, .int32), try sc.astype(r.wts, .float32));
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
pub fn segFfnIn(sc: *Scope, ctx: MoeCtx, li: usize, x_attn: A, a: A, expanded: bool, sa: qat_mod.Split, bos: BosBias, spec_on: bool) !SegFfnIn {
    const c = ctx.cfg;
    const ly = &ctx.layers[li];
    const rows = dim(x_attn, 0);
    const K = ly.top_k;
    var bias = pickBias(ly, bos.kind, false);
    if (li < c.layers and rows <= exl3.kernels.DECODE_ROWS_MAX) switch (ctx.experts.*) {
        .hook => |hk| if (hk.penalty_host) |pen_host| {
            const want = if (plan_api.current().mode == .dry) (if (hk.has_penalty) |f| f(hk.ctx, li) else false) else true;
            if (want) {
                const pen_buf = try sc.a.alloc(f32, c.experts);
                defer sc.a.free(pen_buf);
                const applied = if (plan_api.current().mode == .dry) pen: {
                    @memset(pen_buf, 0);
                    break :pen true;
                } else try pen_host(hk.ctx, li, pen_buf);
                if (applied) bias = try sc.add(bias, try sc.floats(pen_buf, &.{ci(c.experts)}));
            }
        } else if (hk.penalty) |pen_fn| {
            if (plan_api.current().mode != .dry) if (try pen_fn(hk.ctx, li)) |pen| {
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
    // --expert-cache-bias auto: the fused kernel already wrote router scores (`sqrt(softplus(z))`); sample
    // them (throttled per layer by the engine) so plain decode calibrates without unfusing anything.
    // Skip `.mixed` batches here because `segFfnIn` uses a single 1D bias vector across all rows.
    if (li < c.layers and plan_api.current().mode != .dry and sfi.scores.ctx != null and !needsRowBias(ly, bos.kind)) switch (ctx.experts.*) {
        .hook => |hk| sampleRouterGaps(sc.a, hk, li, sfi.scores, pickBias(ly, bos.kind, false), c.experts, true),
        else => {},
    };
    return .{
        .x1 = sfi.x1,
        .h2 = sfi.h2,
        .r = sfi.routes,
        .sf = .{ .pre = sfi.split.pre, .post = sfi.split.post, .comb = sfi.split.comb },
    };
}

/// One token's FFN as two kernels (routed and shared gate-up, then routed and shared down summed and expanded
/// into `x1` by `sf`): the new stream, or null where they do not apply.
pub fn ffnDecode(sc: *Scope, ctx: MoeCtx, li: usize, h: A, x1: A, bos: BosBias, mix: *HcMix) !?A {
    const c = ctx.cfg;
    if (tp.on() or c.expert_dec != null or ctx.tap != null or !ctx.fusedOn(sc) or dim(h, 0) != 1 or !kernels.moeDecodeFits(c.dim, c.moe_inter) or w_mod.sharedLora(&ctx.layers[li])) return null;
    const sh = sharedQuant(&ctx.layers[li]) orelse return null;
    const r = try router(sc, ctx, li, h, none, bos, mix, false);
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
        try t.callExpertAct(li, try sc.reshape(act, &.{ ci(n), ci(c.moe_inter) }), try sc.reshape(try sc.astype(global, .int32), &.{ ci(n), 1 }));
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

fn sharedNaxOff(rows: exl3.project_rows.Mode) bool {
    return rows.exact and !rows.wide and !exl3.kernels.gemmNaxOn();
}

fn loraDownCb(s: mlx.mlx_stream, x: A, a_t: A) exl3.rate_groups.CallbackResult(A) {
    return .from(loop_ops.loraDown(s, x, a_t));
}

fn routedWithShared(sc: *Scope, sl: SharedLayer, out_dt: mlx.mlx_dtype, limit: c_int, rb: *const exl3.Ragged, x: A, flat: A, scores: A, k: c_int, expand: ?Expand, keep: ?*exl3.rate_groups.Kept, allow_shared_lora: bool) !?A {
    const ly = sl.ly;
    const has_lora = w_mod.sharedLora(ly);
    if (has_lora and (!allow_shared_lora or keep != null or sl.act != .bfloat16 or mlx.mlx_array_dtype(x) != .bfloat16 or sl.tap != null)) return null;
    const se = (if (has_lora) sharedBankRaw(ly) else w_mod.sharedBank(ly)) orelse return null;
    const epi: ?exl3.rate_groups.StreamExpand = if (expand) |e| .{ .x = e.x, .post = e.post, .comb = e.comb, .fp32 = kernels.hcExpandIsFp32() } else null;
    var shared_lora: ?exl3.rate_groups.SharedLora = null;
    var msc = sc.child();
    defer msc.deinit();
    if (has_lora) {
        const l = ly.lora.?;
        var cfg: exl3.rate_groups.SharedLora = .{ .down_fn = loraDownCb };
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
    // `shared_smat` engages at `9..16` rows under `.wide` matching trunk `ROWS_SMAT`, while non-`.wide`
    // `.exact` stays on exact SIMD `SHARED_ROWS_COOP_SOURCE`.
    // Only `5..16`-row routed NAX changes routed sum order relative to 1-row decode and stays gated on `lm_head_nax`.
    const allow_routed_nax = sc.rows.lm_head_nax and dim(x, 0) >= @as(usize, @intCast(exl3.policy.ROUTED_NAX_I8_MIN_ROWS));
    const y = try exl3.rate_groups.moeDecodeClampedSharedFusedWith(sc.s, x, rb, flat, scores, k, out_dt, se, limit, .{
        .expand = epi,
        .keep = keep,
        .shared_nax_off = sharedNaxOff(sc.rows),
        .routed_nax_off = sc.rows.exact and !allow_routed_nax,
        .shared_lora = shared_lora,
    }) orelse return null;
    shared().shared_rides += 1;
    return try sc.keep(y);
}

fn prefillWithShared(sc: *Scope, sl: SharedLayer, limit: c_int, rb: *const exl3.Ragged, x: A, flat: A, scores: A, k: c_int, early: ?*exl3.rate_groups.EarlyPlanes) !?A {
    const se = w_mod.sharedBank(sl.ly) orelse return null;
    const out_dt: mlx.mlx_dtype = if (sl.act == .bfloat16) .bfloat16 else .float32;
    const rep = rep_stage.enter(.routed);
    defer rep.end();
    const y = try exl3.rate_groups.moePrefillSharedFusedEarlyTo(sc.s, x, rb, flat, scores, k, limit, se, early, out_dt) orelse return null;
    return try sc.keep(y);
}

/// `x` `[L, dim]` through the trellis banks `rb` at the picks `slots` (`[L, k]` ids of `rb`) weighted `wts`: the clamped
/// SwiGLU of each, summed, plus the shared expert's output (`[L, dim]`, f32). Decode-width chunks ride the
/// one-dispatch-per-stage decode chain, whose reduce adds the shared expert, wider ones the grouped GEMM.
pub fn stqRouted(sc: *Scope, dec: exl3.format.Decode, limit: c_int, rb: *const exl3.Ragged, x: A, slots: A, wts: A, sh_op: SharedOp) !A {
    return stqRoutedEarlyWith(sc, dec, limit, rb, x, slots, wts, sh_op, null, null, true, true);
}

/// `stqRouted` at decode width, keeping the down planes of the fused chain in `keep` where that chain runs.
pub fn stqRoutedKept(sc: *Scope, dec: exl3.format.Decode, limit: c_int, rb: *const exl3.Ragged, x: A, slots: A, wts: A, sh_op: SharedOp, keep: *exl3.rate_groups.Kept) !A {
    return stqRoutedEarlyWith(sc, dec, limit, rb, x, slots, wts, sh_op, null, keep, true, false);
}

/// `stqRouted` over the slots `host_slots` (flat, as `slots`), reusing the planes `kept` holds for every pick not in `bad`
/// (flat positions): the same bytes, with only the picks that changed recomputed. Null where the chain keeps no planes.
pub fn stqRoutedRedo(sc: *Scope, dec: exl3.format.Decode, limit: c_int, rb: *const exl3.Ragged, x: A, slots: A, host_slots: []const u16, wts: A, sh_op: SharedOp, kept: exl3.rate_groups.Kept, bad: []const u32) !?A {
    if (sh_op != .layer or dim(x, 0) > exl3.kernels.DECODE_ROWS_MAX) return null;
    const sl = sh_op.layer;
    const L = dim(x, 0);
    const k: c_int = @intCast(dim(slots, 1));
    const flat = try sc.reshape(try sc.astype(slots, .uint32), &.{ci(L) * k});
    const scores = try sc.reshape(try sc.astype(wts, .float32), &.{ci(L) * k});
    try dec.requireTable();
    exl3.kernels.setDecodeParams(dec);
    const out_dt: mlx.mlx_dtype = if (tp.on()) sl.act else .float32;
    if (kept.pre_shared) {
        if (tp.on()) return null;
        const y = try exl3.rate_groups.moeDecodeClampedPreSharedRedo(sc.s, x, rb, flat, host_slots, scores, k, .float32, limit, kept, bad) orelse return null;
        return try sc.reshape(try sc.keep(y), &.{ ci(L), ci(dim(x, 1)) });
    }
    const se = w_mod.sharedBank(sl.ly) orelse return null;
    const y = try exl3.rate_groups.moeDecodeClampedSharedRedo(sc.s, x, rb, flat, host_slots, scores, k, out_dt, se, limit, kept, bad) orelse return null;
    return try sc.reshape(try sc.keep(y), &.{ ci(L), ci(dim(x, 1)) });
}

/// `stqRouted` with shared-folded LoRA disabled (used by speculative settle on streamed layers so
/// `route_spec=true` matches `route_spec=false` bit-for-bit on adapted non-resident layers).
pub fn stqRoutedNoLora(sc: *Scope, dec: exl3.format.Decode, limit: c_int, rb: *const exl3.Ragged, x: A, slots: A, wts: A, sh_op: SharedOp) !A {
    return stqRoutedEarlyWith(sc, dec, limit, rb, x, slots, wts, sh_op, null, null, false, false);
}

/// `stqRouted`, a wide chunk keeping each pool's gate and up planes in `early` (`rate_groups.EarlyPlanes`).
pub fn stqRoutedEarly(sc: *Scope, dec: exl3.format.Decode, limit: c_int, rb: *const exl3.Ragged, x: A, slots: A, wts: A, sh_op: SharedOp, early: ?*exl3.rate_groups.EarlyPlanes, keep: ?*exl3.rate_groups.Kept) !A {
    return stqRoutedEarlyWith(sc, dec, limit, rb, x, slots, wts, sh_op, early, keep, true, false);
}

/// Adaptive banks need every served width plus a separate wide prefill probe.
/// The last two probes can both be 64 rows but require different pipelines.
pub fn adaptiveWarmProbe(index: usize, cap: usize) struct { rows: usize, joined: bool } {
    std.debug.assert(index <= cap);
    if (index == cap) return .{ .rows = 64, .joined = false };
    return .{ .rows = index + 1, .joined = index >= exl3.kernels.DECODE_ROWS_MAX };
}

/// Whether a `17..JOINED_NARROW_ROWS` joined `.rows` pass stays on the decode MoE entry
/// (`moeDecodeClampedWith`, which redirects `17..JOINED_NARROW_ROWS` NAX rows to sorted INT8/BF16 NAX MoE with
/// `finishSortedInverseSharedExpand` / `finishSortedInverseShared`, and widens non-NAX SIMD fallback to
/// `group = 4` + `downFinishReduceSharedExpand`) paired with INT8 NAX row-32 `sharedExpert`, instead of
/// falling off the 16-row cliff into `moePrefillSharedFusedEarly`.
/// Gated on `rows_mode.i8_row32` (`.rows` only, never solo `.prefill`) so solo prefill keeps its wide path
/// and never triggers un-warmed `NSLOTS` PSOs on non-joined loads.
pub fn joinedDecodeMoeRow(rows: usize, top_k: usize, rows_mode: exl3.project_rows.Mode) bool {
    return rows > exl3.kernels.DECODE_ROWS_MAX and
        rows <= JOINED_NARROW_ROWS and
        rows_mode.i8_row32 and
        (exl3.kernels.gemmNaxOn() or rows * top_k <= @as(usize, @intCast(exl3.policy.DECODE_GROUP_MAX_SLOTS)));
}

/// Host-testable resolution of the EXL3 ragged MoE decode policy and arm selected by `stqRouted`
/// for a joined `17..JOINED_NARROW_ROWS`-row pass (`joinedDecodeMoeRow == true`) given bank geometry, expand state,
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

fn stqRoutedEarlyWith(sc: *Scope, dec: exl3.format.Decode, limit: c_int, rb: *const exl3.Ragged, x: A, slots: A, wts: A, sh_op: SharedOp, early: ?*exl3.rate_groups.EarlyPlanes, keep: ?*exl3.rate_groups.Kept, allow_shared_lora: bool, allow_joined_decode: bool) !A {
    const L = dim(x, 0);
    const k: c_int = @intCast(dim(slots, 1));
    const flat = try sc.reshape(try sc.astype(slots, .uint32), &.{ci(L) * k});
    const scores = try sc.reshape(try sc.astype(wts, .float32), &.{ci(L) * k});
    try dec.requireTable();
    exl3.kernels.setDecodeParams(dec);
    // `sh_op.expandOf()`: the new stream rather than the sum, written directly by the finish reduce.
    const expand: ?Expand = sh_op.expandOf();
    const joined_decode = allow_joined_decode and early == null and !rb.prefill_only and joinedDecodeMoeRow(L, @intCast(k), sc.rows);
    // The decode reduce returns one row as `[dim]`.
    if (L <= exl3.kernels.DECODE_ROWS_MAX or joined_decode) {
        if (L <= exl3.kernels.DECODE_ROWS_MAX and sh_op == .layer) {
            const sl = sh_op.layer;
            const out_dt: mlx.mlx_dtype = if (tp.on()) sl.act else .float32;
            if (try routedWithShared(sc, sl, out_dt, limit, rb, x, flat, scores, k, expand, keep, allow_shared_lora)) |y| return sc.reshape(y, if (expand) |e| mlx.getShape(e.x) else &.{ ci(L), ci(dim(x, 1)) });
        }
        const sy = try w_mod.sharedOpValue(sh_op, sc, x);
        const keep_sh_f32: ?A = if (keep != null and !tp.on() and L <= exl3.kernels.DECODE_ROWS_MAX and mlx.mlx_array_dtype(x) == .bfloat16)
            try sc.astype(sy, .float32)
        else
            null;
        // The shared chain left its own codec active.
        exl3.kernels.setDecodeParams(dec);
        if (expand) |e| {
            const epi: exl3.rate_groups.StreamExpand = .{ .x = e.x, .post = e.post, .comb = e.comb, .fp32 = kernels.hcExpandIsFp32() };
            const y = try sc.keep(try exl3.rate_groups.moeDecodeClampedWith(sc.s, x, rb, flat, scores, k, .float32, sy, null, limit, .{ .expand = epi, .keep = keep, .keep_shared_f32 = keep_sh_f32 }));
            return sc.reshape(y, mlx.getShape(e.x));
        }
        return sc.reshape(try sc.keep(try exl3.rate_groups.moeDecodeClampedWith(sc.s, x, rb, flat, scores, k, .float32, sy, null, limit, .{ .keep = keep, .keep_shared_f32 = keep_sh_f32 })), &.{ ci(L), ci(dim(x, 1)) });
    }
    if (sh_op == .layer) {
        if (try prefillWithShared(sc, sh_op.layer, limit, rb, x, flat, scores, k, early)) |y| return y;
    }
    const sy = try w_mod.sharedOpValue(sh_op, sc, x);
    exl3.kernels.setDecodeParams(dec);
    const y = try sc.astype(try sc.keep(try exl3.rate_groups.moePrefillEarly(sc.s, x, rb, flat, scores, k, limit, early)), .float32);
    return sc.add(y, try sc.astype(sy, .float32));
}

/// `stqRoutedEarly` for a wide chunk on the engine of our own, reading the route's experts group by group as the chain
/// asks for them (`rate_groups.FillStages`), so each group's GEMMs run while the next is read.
pub fn stqRoutedStaged(sc: *Scope, dec: exl3.format.Decode, limit: c_int, x: A, slots: A, wts: A, sh_op: SharedOp, stages: exl3.rate_groups.FillStages) !A {
    const L = dim(x, 0);
    std.debug.assert(L > exl3.kernels.DECODE_ROWS_MAX);
    const k: c_int = @intCast(dim(slots, 1));
    const flat = try sc.reshape(try sc.astype(slots, .uint32), &.{ci(L) * k});
    const scores = try sc.reshape(try sc.astype(wts, .float32), &.{ci(L) * k});
    try dec.requireTable();
    exl3.kernels.setDecodeParams(dec);
    if (sh_op == .layer) {
        if (w_mod.sharedBank(sh_op.layer.ly)) |se| {
            const out_dt: mlx.mlx_dtype = if (sh_op.layer.act == .bfloat16) .bfloat16 else .float32;
            if (try exl3.rate_groups.moePrefillSharedFusedStagedTo(sc.s, x, flat, scores, k, limit, se, stages, out_dt)) |y| return try sc.keep(y);
        }
    }
    const sy = try w_mod.sharedOpValue(sh_op, sc, x);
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
    if (comptime build_options.test_seams) if (pc.drain_fault.*) |e| return e;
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
    if (hk.layer_resident) |lr| return lr(hk.ctx, li);
    if (hk.slot_map) |f| return f(hk.ctx, li, false).ctx != null;
    return if (hk.all_resident) |ar| ar(hk.ctx) else false;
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
    return !tp.on() and (!w_mod.sharedLora(&ctx.layers[li]) or sh.spec_on or !kernels.hcExpandIsFp32()) and ctx.fused and mlx.streamIsGpu(ctx.s) and resident_or_dspark and sh.img.ctx == null and ctx.cfg.expert_dec != null and
        decode_rows and ctx.trace == null and ctx.tap == null and ctx.prof(rows) == null and
        kernels.hcExpandServes(x1) and mlx.mlx_array_dtype(x1) == ctx.act;
}

/// Sentinel written to pruned MoE slot/expert indices (`idx_out`, `local_out`) so trellis decode/verify
/// kernels return immediately without loading the pruned expert's weights or scales from DRAM.
pub const SWIFT_PRUNED_SLOT: u32 = 0xffffffff;

/// Verify-consensus singleton-tail MoE expert pruning ("Swift Routing") configuration.
/// Default is completely off (`enabled = false`, 100% untouched).
/// Opt-in env vars:
/// - `SUSHI_DSV41_SWIFT_PRUNE`: `1`/`true`/`on` (or a float in `(0, 1)` to enable with that ratio); `0`/`false`/`off` disables.
/// - `SUSHI_DSV41_SWIFT_RATIO`: optional cumulative kept-weight floor in `[0.0, 1.0]` (default `0.0` = prune all singletons at `k >= min_rank`).
/// - `SUSHI_DSV41_SWIFT_MIN_RANK`: top ranks `0..min_rank-1` always kept (default `3`, range `1..32`).
/// - `SUSHI_DSV41_SWIFT_MIN_ROWS`: minimum batch rows to engage (default `2`, so M=1 is untouched unless explicitly set to `1`).
/// - `SUSHI_DSV41_SWIFT_MAX_ROWS`: maximum batch rows to engage (default `16`, so prefill is untouched).
/// - `SUSHI_DSV41_SWIFT_MIN_LAYER`: minimum backbone layer index to prune (default `0`).
pub const SwiftPruneConfig = struct {
    enabled: bool = false,
    min_rank: u32 = 3,
    ratio: f32 = 0.0,
    min_rows: u32 = 2,
    max_rows: u32 = @intCast(exl3.kernels.DECODE_ROWS_MAX),
    min_layer: u32 = 0,

    fn isExplicitOff(sl: []const u8) bool {
        return std.mem.eql(u8, sl, "0") or std.mem.eql(u8, sl, "false") or std.mem.eql(u8, sl, "off");
    }

    fn isExplicitOn(sl: []const u8) bool {
        return std.mem.eql(u8, sl, "1") or std.mem.eql(u8, sl, "true") or std.mem.eql(u8, sl, "on");
    }

    fn parseRatio(raw: ?[]const u8) ?f32 {
        const sl = raw orelse return null;
        const v = std.fmt.parseFloat(f32, sl) catch return null;
        if (!std.math.isFinite(v)) return null;
        return std.math.clamp(v, 0.0, 1.0);
    }

    fn parseU32Clamped(raw: ?[]const u8, lo: u32, hi: u32, default_val: u32) u32 {
        const sl = raw orelse return default_val;
        const v = std.fmt.parseInt(u32, sl, 10) catch return default_val;
        return std.math.clamp(v, lo, hi);
    }

    pub fn parseFromRaw(
        prune_raw: ?[]const u8,
        ratio_raw: ?[]const u8,
        min_rank_raw: ?[]const u8,
        min_rows_raw: ?[]const u8,
        max_rows_raw: ?[]const u8,
        min_layer_raw: ?[]const u8,
    ) SwiftPruneConfig {
        var cfg: SwiftPruneConfig = .{};
        if (prune_raw) |pr| {
            if (isExplicitOff(pr)) return cfg;
            if (isExplicitOn(pr)) {
                cfg.enabled = true;
            } else if (parseRatio(pr)) |r| {
                if (r > 0.0) {
                    cfg.enabled = true;
                    cfg.ratio = r;
                } else {
                    return cfg;
                }
            } else {
                return cfg;
            }
        }
        if (parseRatio(ratio_raw)) |r| {
            cfg.ratio = r;
            if (prune_raw == null and r > 0.0 and r < 1.0) cfg.enabled = true;
        }
        if (!cfg.enabled) return .{};
        cfg.min_rank = parseU32Clamped(min_rank_raw, 1, @intCast(kernels.ROUTE_MAX_K), 3);
        cfg.min_rows = parseU32Clamped(min_rows_raw, 1, 64, 2);
        cfg.max_rows = parseU32Clamped(max_rows_raw, cfg.min_rows, 64, @max(cfg.min_rows, @as(u32, @intCast(exl3.kernels.DECODE_ROWS_MAX))));
        cfg.min_layer = parseU32Clamped(min_layer_raw, 0, @intCast(cfg_mod.max_layers), 0);
        return cfg;
    }

    pub fn fromEnv() SwiftPruneConfig {
        const get = struct {
            fn f(name: [*:0]const u8) ?[]const u8 {
                const p_env = std.c.getenv(name) orelse return null;
                return std.mem.span(p_env);
            }
        }.f;
        return parseFromRaw(
            get("SUSHI_DSV41_SWIFT_PRUNE"),
            get("SUSHI_DSV41_SWIFT_RATIO"),
            get("SUSHI_DSV41_SWIFT_MIN_RANK"),
            get("SUSHI_DSV41_SWIFT_MIN_ROWS"),
            get("SUSHI_DSV41_SWIFT_MAX_ROWS"),
            get("SUSHI_DSV41_SWIFT_MIN_LAYER"),
        );
    }

    pub fn shouldApply(self: SwiftPruneConfig, layer: usize, rows: usize, top_k: usize, n_experts: usize) bool {
        if (!self.enabled) return false;
        if (layer < self.min_layer) return false;
        if (rows < self.min_rows or rows > self.max_rows) return false;
        if (top_k <= self.min_rank or top_k > kernels.ROUTE_MAX_K) return false;
        if (n_experts == 0 or n_experts > 1024) return false;
        return true;
    }
};

pub fn swiftPruneConfig() SwiftPruneConfig {
    const st = shared();
    if (st.swift_cfg) |cfg| return cfg;
    const cfg = SwiftPruneConfig.fromEnv();
    st.swift_cfg = cfg;
    if (cfg.enabled and plan_api.current().mode != .dry) {
        log.info("[dsv41] swift-prune active: min_rank={d} ratio={d:.3} rows={d}..{d} min_layer={d}\n", .{
            cfg.min_rank,
            cfg.ratio,
            cfg.min_rows,
            cfg.max_rows,
            cfg.min_layer,
        });
    }
    return cfg;
}

/// Pure-CPU reference implementation of Verify-Consensus Singleton-Tail MoE Expert Pruning ("Swift Routing"),
/// matching `dsv41_swift_prune` (`msl.zig:SWIFT_PRUNE_SOURCE`) step-for-step.
/// `map_opt`: optional `[n_experts]` local slot map (e.g. rate-group slots or TP2 rank-local map where remote
/// experts are `-1`); when null, `local_out` receives the global expert ID (or `SWIFT_PRUNED_SLOT` when pruned).
pub fn swiftPruneCpu(
    cfg: SwiftPruneConfig,
    layer: usize,
    rows: usize,
    top_k: usize,
    n_experts: usize,
    idx_in: []const u32,
    wts_in: []const f32,
    map_opt: ?[]const i32,
    idx_out: []u32,
    wts_out: []f32,
    local_out: []u32,
) void {
    const n = rows * top_k;
    std.debug.assert(idx_in.len == n and wts_in.len == n);
    std.debug.assert(idx_out.len == n and wts_out.len == n and local_out.len == n);
    if (!cfg.shouldApply(layer, rows, top_k, n_experts)) {
        @memcpy(idx_out, idx_in);
        @memcpy(wts_out, wts_in);
        for (idx_in, local_out) |e, *lo| {
            lo.* = if (map_opt) |mp| @bitCast(mp[e]) else e;
        }
        return;
    }
    var u_cnt: [1024]u32 = @splat(0);
    const e_cap = @min(n_experts, u_cnt.len);
    for (idx_in) |e| {
        if (e < e_cap) u_cnt[e] += 1;
    }
    for (0..rows) |r| {
        const base = r * top_k;
        var keep: [kernels.ROUTE_MAX_K]bool = @splat(false);
        var w_orig: f32 = 0.0;
        var w_kept: f32 = 0.0;
        for (0..top_k) |k| {
            const e = idx_in[base + k];
            const w = wts_in[base + k];
            w_orig += w;
            const cnt = if (e < e_cap) u_cnt[e] else 0;
            const uncond = (k < cfg.min_rank) or (cnt >= 2);
            keep[k] = uncond;
            if (uncond) w_kept += w;
        }
        var any_pruned = false;
        const target = cfg.ratio * w_orig;
        for (cfg.min_rank..top_k) |k| {
            if (!keep[k]) {
                if (cfg.ratio > 0.0 and w_kept < target) {
                    keep[k] = true;
                    w_kept += wts_in[base + k];
                } else {
                    any_pruned = true;
                }
            }
        }
        const renorm: f32 = if (any_pruned and w_kept > 0.0) (w_orig / w_kept) else 1.0;
        for (0..top_k) |k| {
            const pos = base + k;
            if (keep[k]) {
                const e = idx_in[pos];
                idx_out[pos] = e;
                wts_out[pos] = if (any_pruned) (wts_in[pos] * renorm) else wts_in[pos];
                local_out[pos] = if (map_opt) |mp| @bitCast(mp[e]) else e;
            } else {
                idx_out[pos] = SWIFT_PRUNED_SLOT;
                wts_out[pos] = 0.0;
                local_out[pos] = SWIFT_PRUNED_SLOT;
            }
        }
    }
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
            const early_ok = if (dim(h, 0) == 1) prefetchRow1Early() else true;
            const early_submit = pred.ctx != null and !sh.spec_ride_cb and early_ok;
            var q = try hk.spec.?.queue(hk.ctx, sc, li, h, r.idx, r.local, r.wts, .{ .layer = ctx.sharedLayer(li, expand) }, if (early_submit) rode[0..rode_n] else null);
            errdefer q.kept.deinit();
            const out = try sc.astype(q.out, ctx.act);
            sh.spec = .{ .li = li, .map = q.map, .h = sc.out(h), .idx = sc.out(q.idx), .wts = sc.out(r.wts), .early_submitted = early_submit, .kept = q.kept };
            if (pred.ctx != null) {
                const tight = if (hk.tight_residency) |tr| tr(hk.ctx) else false;
                sh.spec.?.pred = sc.out(pred);
                sh.spec.?.pred_layer = target.?;
                sh.spec.?.pred_bos = sh.bos.kind;
                sh.spec.?.pred_visit = sh.visit + (prefetchLeadOverrideFor(dim(h, 0), true, tight) orelse ctx.prefetch_lead_rows);
            }
            return out;
        }
        // At decode widths the GPU runs the shared expert while the host reads the picks and fills the misses, and the
        // layer is only submitted: the next layer's picks depend on it, so their read is the one wait per layer.
        // On Cooler resident layers the host never reads the picks, so skip the per-layer CB split.
        const rows = dim(h, 0);
        const early = !ctx.sync_layers and rows <= exl3.kernels.DECODE_ROWS_MAX;
        const resident = residentLayer(ctx, li);
        if (early and !resident) try w_mod.submitWith(r.idx, ride);
        // A wide chunk's shared expert rides the routed launches when the trellis chain takes it there, and so does a
        // resident layer's at decode widths: no host read of its picks waits for a chain of its own to hide behind.
        // Joined 17..64-row resident passes keep the `moeDecodeClampedWith` entry (sorted INT8/BF16 NAX MoE on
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
            if (early and !resident) try w_mod.submit(sa);
            if (pf) |p| try p.mark(.shared, &.{sa});
        }
        const swift = swiftPruneConfig();
        const r_eff: kernels.Routes = if (resident and ctx.fusedOn(sc) and swift.shouldApply(li, rows, ly.top_k, c.experts)) blk: {
            const slot_map = if (r.local.ctx == null) (if (hk.slot_map) |f| f(hk.ctx, li, false) else none) else none;
            const map_mode: kernels.SwiftMapMode = if (r.local.ctx != null)
                .local
            else if (slot_map.ctx != null)
                .slot_map
            else
                .identity;
            const map_in = if (map_mode == .local) r.local else slot_map;
            var pruned = try kernels.swiftPrune(sc, r.idx, r.wts, map_in, map_mode, c.experts, swift.min_rank, swift.ratio);
            pruned.logits = r.logits;
            break :blk pruned;
        } else r;
        const host0 = if (pf != null and hk.host_ns != null) hk.host_ns.?(hk.ctx) else 0;
        const out = try sc.astype(try hk.apply(hk.ctx, sc, li, h, r_eff.idx, r_eff.wts, r_eff.logits, r_eff.local, sy), ctx.act);
        if (pf) |p| {
            try p.mark(.routed, &.{out});
            if (hk.host_ns) |f| p.hostShare(f(hk.ctx) - host0);
        }
        // Under TP the collective that follows commits this pass with its RDMA signal: a submit here only adds an empty one.
        const collective_commits = tp.on() and pipeOn(ctx, dim(h, 0));
        if (!early and !collective_commits and !(residentLayer(ctx, li) and !ctx.sync_layers and dim(h, 0) <= JOINED_NARROW_ROWS)) {
            try if (pipeOn(ctx, dim(h, 0))) w_mod.submit(out) else mlx.check(mlx.mlx_array_eval(out));
        }
        return out;
    }
    if (ctx.fusedOn(sc) and dim(h, 0) > 1 and c.dim % 8 == 0 and ctx.act != .float32 and !w_mod.shared().exact_matmul) return moeWide(sc, ctx, li, h, r, try w_mod.sharedExpert(sc, ctx.sharedLayer(li, null), h));
    const y = if (li >= c.layers) try w_mod.routedSum(sc, c, ctx.act, h, ctx.dspark.?.banks[li - c.layers], r.idx, r.wts) else if (ctx.tap) |t| try routedTapped(sc, ctx, t, li, h, r) else switch (ctx.experts.*) {
        .resident => |banks| try w_mod.routedSum(sc, c, ctx.act, h, banks[li], r.idx, r.wts),
        .hook => |hk| try hk.apply(hk.ctx, sc, li, h, r.idx, r.wts, r.logits, r.local, null),
    };
    const sy = try w_mod.sharedExpert(sc, ctx.sharedLayer(li, null), h);
    return sc.astype(try sc.add(y, try sc.astype(sy, .float32)), ctx.act);
}

/// Per-forward speculative routing controller for streamed MoE layers.
///
/// Tracks actual settled outcomes over both a short rolling window (`window_len = 10`, for cooldown throttling
/// and burst protection) and a fixed-point miss-rate EMA (`ema_window = 16`, `Q14` scale `16384`), seeded across
/// forwards via `SpecHistory`:
/// - Early prelude misses (up to `limit + 1 = 4` misses for default `limit = 3`) never trip speculation off.
/// - Sustained high miss rates (`>= 50%` in the rolling window, e.g. cold cache) enter an exponential streamed-layer
///   cooldown (`8 -> 16 -> 32`) with single-layer recovery probes, avoiding both permanent latching and every-other-layer
///   cold-cache rollback oscillation.
/// - Crossing a resident band (`>= 4` consecutive resident layers, e.g. Loop-3 core `24..35`) grants one fresh probe
///   when streaming resumes (e.g. coda `36..47`).
/// - 3-tier miss-rate-aware depth curve:
///   - Cold / high-miss (`> 20%` EMA, `< 4` samples, cooldown/probe, `>= 2` consecutive misses, or `>= 3` misses
///     in the last 10 layers): `D = 1, K = 1` (1-layer GPU runway, 1-layer max rollback).
///   - Typical warm streamed (`4%..20%` EMA, e.g. 2–5 misses/forward): `D = 3, K = 1` (2-layer submitted GPU runway
///     behind the settled layer with zero queue drains and at most 2 lookahead layers rolled back on miss, instead
///     of discarding 3 layers at `D = 4` or draining the GPU under `D < 2 * K`).
///   - Ultra-hot (`< 4%` EMA and `hit_streak >= 8`, e.g. 0–1 miss/forward): `D = 4, K = 2` (2-layer CB coalescing
///     with a full subsequent 2-layer CB flying on the GPU before settling the prior CB).
///   - Isolated single miss soft-decays `D = 4 -> D = 3` instead of collapsing subsequent layers to `D = 1`.
/// - Independent of layer index `li`, so Loop-3 core pass wraparound (`35 -> 24`) never shrinks the budget.
pub const SpecGate = types.SpecGate;
pub const SpecHistory = types.SpecHistory;
pub const shouldRideSpecCB = types.shouldRideSpecCB;
pub const SpecRing = types.SpecRing;

/// Resident layers a streamed forward coalesces into one command buffer before handing it over: `12` layers per CB is
/// one uninterrupted burst through a Loop-3 core pass instead of three, and the GPU DVFS governor ramps on a queue that
/// never drains. Streamed loads only (a full-resident pass keeps the 4-layer stride it was tuned to), and only when the
/// experts stream, since a resident expert layer submits no per-layer command buffer to wait on.
pub const resident_cb_run: usize = 12;

/// Whether a streamed forward's resident layer `li` rides the open command buffer instead of submitting one. A layer
/// hands over when it ends a `resident_cb_run` run (`(li + 1) % resident_cb_run == 0`), when it finishes a loop core
/// pass (`core_end > 0 and li + 1 == core_end`), or when it is the last layer the forward has (`li + 1 >= layers`).
pub fn residentRidesCB(layers: usize, core_end: usize, li: usize) bool {
    if (li + 1 >= layers) return false;
    if (core_end > 0 and li + 1 == core_end) return false;
    return (li + 1) % resident_cb_run != 0;
}

fn envBoolDefault(name: [*:0]const u8, default_val: bool) bool {
    const v = std.c.getenv(name) orelse return default_val;
    const sl = std.mem.span(v);
    if (std.mem.eql(u8, sl, "0") or std.mem.eql(u8, sl, "false") or std.mem.eql(u8, sl, "off")) return false;
    if (std.mem.eql(u8, sl, "1") or std.mem.eql(u8, sl, "true") or std.mem.eql(u8, sl, "on")) return true;
    return default_val;
}

/// Whether expert cache residency is tight enough (<50% of experts resident per layer, e.g. 64 GB)
/// for NAX 1-row SSD prefetch to hide misses rather than add router/host overhead.
pub fn isTightResidency(slots_per_layer: u32, experts: u32) bool {
    return slots_per_layer * 2 < experts;
}

/// Whether 1-row SSD expert prefetch is active for a target layer.
/// Defaults on for non-NAX GPUs (all bias modes) and for NAX GPUs only when `--expert-cache-bias > 0`
/// and cache residency is tight (<50% resident, e.g. 64 GB); at high residency (e.g. 96 GB, ~61%
/// resident) cache hit rate is ~99% so 1-row P1 prefetch adds net overhead.
pub fn prefetchRow1OnFor(cache_bias_on: bool, tight_residency: bool) bool {
    return envBoolDefault("SUSHI_DSV41_PREFETCH_ROW1", !exl3.kernels.gemmNaxOn() or (cache_bias_on and tight_residency));
}

pub fn prefetchRow1Early() bool {
    return envBoolDefault("SUSHI_DSV41_PREFETCH_EARLY", true);
}

pub fn prefetchLeadOverrideFor(rows: usize, cache_bias_on: bool, tight_residency: bool) ?usize {
    if (std.c.getenv("SUSHI_DSV41_PREFETCH_LEAD")) |v| {
        const n = std.fmt.parseInt(usize, std.mem.span(v), 10) catch return null;
        return if (n >= 1 and n <= 12) n else null;
    }
    return if (rows == 1 and prefetchRow1OnFor(cache_bias_on, tight_residency)) (if (exl3.kernels.gemmNaxOn()) 6 else 7) else null;
}

pub fn effectivePrefetchLead(base_lead: u8, rows: usize, cache_bias_on: bool, tight_residency: bool) u8 {
    if (base_lead == 0) return 0;
    return @intCast(prefetchLeadOverrideFor(rows, cache_bias_on, tight_residency) orelse base_lead);
}

/// The layer whose picks layer `li`'s router input is used to predict, or null where nothing is prefetched.
pub fn prefetchTarget(ctx: MoeCtx, sh: *const Shared, li: usize, rows: usize) ?usize {
    const hk = switch (ctx.experts.*) {
        .resident => return null,
        .hook => |hk| hk,
    };
    const tight = if (hk.tight_residency) |tr| tr(hk.ctx) else false;
    const may_row1 = prefetchRow1OnFor(true, tight);
    const min_rows: usize = if (may_row1) 1 else 2;
    if (hk.prefetch == null or ctx.prefetch_lead_rows == 0 or rows < min_rows or rows > NARROW_ROWS) return null;
    const lead: usize = prefetchLeadOverrideFor(rows, true, tight) orelse ctx.prefetch_lead_rows;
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
    if (rows == 1) {
        const target_bias_on = if (hk.has_penalty) |hp| hp(hk.ctx, target) else false;
        if (!prefetchRow1OnFor(target_bias_on, tight)) return null;
    }
    // The host predictor consumes one bias vector for the entire batch.
    if (needsRowBias(&ctx.layers[target], sh.bos.kind)) return null;
    if (hk.can_prefetch) |can| if (!can(hk.ctx, target)) return null;
    return target;
}

/// Layer `j`'s router logits over `h`, the input of an earlier layer's router: the stream drifts slowly enough that
/// its top picks are mostly the ones `j` will make.
fn predictLogits(sc: *Scope, ctx: MoeCtx, h: A, j: usize) !A {
    shared().prefetch_predicted += 1;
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
    if (plan_api.current().mode == .dry) return;
    const hk = ctx.experts.hook;
    const prefetch = hk.prefetch orelse return;
    const logits = try sc_mod.hostResultF32Async(u.pred);
    const bias = try sc_mod.hostResultF32Async(pickBias(&ctx.layers[u.pred_layer], u.pred_bos, false));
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
    return settleRecordAt(ctx, u, u.li);
}

/// `settleRecord` aware of the highest visit index already built in the speculative pipeline (`latest_visit`):
/// skips `issuePrefetch` when `u.pred_visit <= latest_visit` so a deep ring never prefetches into an in-flight slab.
pub fn settleRecordAt(ctx: MoeCtx, u: *const Unresolved, latest_visit: usize) !?A {
    const hk = ctx.experts.hook;
    if (u.pred.ctx != null and u.pred_visit > latest_visit) issuePrefetch(ctx, u) catch {};
    var sc = ctx.scope();
    defer sc.deinit();
    const t0 = w_mod.readStart();
    const sum = try hk.spec.?.settle(hk.ctx, &sc, u.li, u.h, u.idx, u.wts, .{ .layer = ctx.sharedLayer(u.li, null) }, u.map, u.kept);
    w_mod.readDone(w_mod.shared().settle_site, t0);
    if (plan_api.current().mode != .dry) {
        const st = shared();
        if (sum == null) st.spec_kept += 1 else st.spec_rebuilt += 1;
        if ((st.spec_kept + st.spec_rebuilt) % 4096 == 0) log.info("[dsv41] route-spec: {d} layers kept, {d} rebuilt after a pick left the map ({d} of those {d} picks recomputed)\n", .{ st.spec_kept, st.spec_rebuilt, st.spec_redo_picks, st.spec_rebuilt_picks });
    }
    if (sum == null) return null;
    var esc = sc.child();
    defer esc.deinit();
    return esc.out(try w_mod.hcExpand(&esc, ctx.fused, u.x1, try esc.astype(sum.?, ctx.act), u.post, u.comb));
}

// ── Engram layer write ──────────────────────────────────────────────────

/// Packed Engram shard kernel (plain): computes per-(row, copy) f32 gates in bit-exact
/// `ENGRAM_SOURCE` reduction order and packs `[value[D], gate[HC] as f32 bits]` into one contiguous
/// `[L_local, P_COLS]` `KT` tensor (`4x` smaller RDMA gather than `[L_local, HC, D]`).
pub const ENGRAM_PACK_SOURCE = arch_msl.moe.ENGRAM_PACK_SOURCE;

/// Packed Engram shard kernel (ablated): bit-exact with `ENGRAM_ABL_SOURCE`, packing
/// `[raw_value[D], gate[HC], dot(raw_value, dir) * strength]` so projection stays in f32 without rounding.
pub const ENGRAM_PACK_ABL_SOURCE = arch_msl.moe.ENGRAM_PACK_ABL_SOURCE;

/// Local fused apply of gathered `[L, P_COLS]` packed Engram rows onto `x [L, HC, D]` (plain):
/// reads each value element once across all `HC` copies, bit-exact with `ENGRAM_SOURCE`.
pub const ENGRAM_APPLY_PACKED_SOURCE = arch_msl.moe.ENGRAM_APPLY_PACKED_SOURCE;

/// Local fused apply of gathered `[L, P_COLS]` packed Engram rows onto `x [L, HC, D]` (ablated):
/// reconstructs `v_proj = float(v) - ds * dir` in f32 once per row-chunk across all `HC` copies, bit-exact with `ENGRAM_ABL_SOURCE`.
pub const ENGRAM_APPLY_PACKED_ABL_SOURCE = arch_msl.moe.ENGRAM_APPLY_PACKED_ABL_SOURCE;

var engram_pack_def = metal_def.Def{ .name = "dsv41_engram_pack", .ins = &.{ "x", "kv", "qk", "cst" }, .outs = &.{"out"}, .source = ENGRAM_PACK_SOURCE, .header = kernels.VEC_LOAD_HEADER };
var engram_pack_abl_def = metal_def.Def{ .name = "dsv41_engram_pack_abl", .ins = &.{ "x", "kv", "qk", "cst", "dir" }, .outs = &.{"out"}, .source = ENGRAM_PACK_ABL_SOURCE, .header = kernels.VEC_LOAD_HEADER };
var engram_apply_packed_def = metal_def.Def{ .name = "dsv41_engram_apply_packed", .ins = &.{ "x", "packed" }, .outs = &.{"out"}, .source = ENGRAM_APPLY_PACKED_SOURCE, .header = kernels.VEC_LOAD_HEADER };
var engram_apply_packed_abl_def = metal_def.Def{ .name = "dsv41_engram_apply_packed_abl", .ins = &.{ "x", "packed", "dir" }, .outs = &.{"out"}, .source = ENGRAM_APPLY_PACKED_ABL_SOURCE, .header = kernels.VEC_LOAD_HEADER };

fn engramRowReduceThreads(n: usize) usize {
    if (n <= 64) return 1;
    if (n <= 512) return 32;
    if (n <= 1024) return 128;
    return @min(1024, ((n + 3) / 4 + 31) / 32 * 32);
}

fn launchEngramKernel(sc: *Scope, def: *metal_def.Def, inputs: []const A, outs: []const metal_def.OutSpec, grid: metal_def.Grid, tg: metal_def.Grid, dts: []const metal_def.TDtype, result: []A) !void {
    try metal_def.launch(sc.s, def, inputs, outs, grid, tg, &.{}, dts, result);
    for (result, 0..) |a, i| {
        _ = sc.keep(a) catch |e| {
            for (result[i + 1 ..]) |r| _ = mlx.mlx_array_free(r);
            return e;
        };
    }
}

/// Column width of a packed Engram row (`[value[D], gates[HC](, ds), align pad]`).
pub fn engramPackedCols(d: usize, hc: usize, kv_dt: mlx.mlx_dtype, ablated: bool) usize {
    const w: usize = if (kv_dt == .bfloat16) 2 else 1;
    const raw = d + w * (hc + @as(usize, @intFromBool(ablated)));
    return if (d % 4 == 0) (raw + 3) & ~@as(usize, 3) else raw;
}

fn engramPackKernelOk(sc: *Scope, ctx: MoeCtx, x_dt: mlx.mlx_dtype, kv_dt: mlx.mlx_dtype) bool {
    if (!ctx.fusedOn(sc)) return false;
    if ((x_dt != .bfloat16 and x_dt != .float32) or (kv_dt != .bfloat16 and kv_dt != .float32)) return false;
    const ablated = ctx.ablation != null;
    if (ctx.ablation) |a| if (a.direction.len != ctx.cfg.dim) return false;
    return engramPackMetallibReady(x_dt, kv_dt, ablated);
}

fn engramPackKv(sc: *Scope, ctx: MoeCtx, e: *const EngramLayer, x: A, kv: A) !A {
    const L = dim(x, 0);
    const hc = dim(x, 1);
    const d = dim(x, 2);
    const x_dt = mlx.mlx_array_dtype(x);
    const kv_dt = mlx.mlx_array_dtype(kv);
    const ablated = ctx.ablation != null;
    const p_cols = engramPackedCols(d, hc, kv_dt, ablated);
    if (engramPackKernelOk(sc, ctx, x_dt, kv_dt)) {
        const tg = if (ablated) kernels.engramAblReduceThreads(d) else engramRowReduceThreads(d);
        var o: [1]A = undefined;
        const dts = [_]metal_def.TDtype{ .{ .name = "OT", .dt = x_dt }, .{ .name = "KT", .dt = kv_dt } };
        if (ctx.ablation) |a| {
            const cst = try sc.floats(&.{ @floatCast(1.0 / @as(f64, @floatFromInt(d))), ctx.cfg.eps, 1.0 / @sqrt(@as(f32, @floatFromInt(d))), a.strength }, &.{4});
            const dir = try projection.directionArray(sc, a);
            try launchEngramKernel(sc, &engram_pack_abl_def, &.{ x, kv, e.qk, cst, dir }, &.{.{ .shape = &.{ ci(L), ci(p_cols) }, .dt = kv_dt }}, .{ tg, hc, L }, .{ tg, 1, 1 }, &dts, &o);
        } else {
            const cst = try sc.floats(&.{ @floatCast(1.0 / @as(f64, @floatFromInt(d))), ctx.cfg.eps, 1.0 / @sqrt(@as(f32, @floatFromInt(d))) }, &.{3});
            try launchEngramKernel(sc, &engram_pack_def, &.{ x, kv, e.qk, cst }, &.{.{ .shape = &.{ ci(L), ci(p_cols) }, .dt = kv_dt }}, .{ tg, hc, L }, .{ tg, 1, 1 }, &dts, &o);
        }
        return o[0];
    }
    var sub = sc.child();
    defer sub.deinit();
    const key_ = try sub.reshape(try sub.astype(try sub.slice(kv, -1, 0, hc * d), .float32), &.{ ci(L), ci(hc), ci(d) });
    const raw_value = try sub.slice(kv, -1, hc * d, (hc + 1) * d);
    const hf = try sub.astype(x, .float32);
    const eps = try sub.f(ctx.cfg.eps);
    const rs_h = try sub.op1(mlx.mlx_rsqrt, try sub.add(try sub.mean(try sub.op1(mlx.mlx_square, hf), -1, false), eps));
    const rs_k = try sub.op1(mlx.mlx_rsqrt, try sub.add(try sub.mean(try sub.op1(mlx.mlx_square, key_), -1, false), eps));
    const dot = try sub.mul(try sub.mul(try sub.sum(try sub.mul(try sub.mul(hf, e.qk), key_), -1, false), try sub.mul(rs_h, rs_k)), try sub.f(1.0 / @sqrt(@as(f32, @floatFromInt(d)))));
    const mag = try sub.op1(mlx.mlx_sqrt, try sub.maximum(try sub.op1(mlx.mlx_abs, dot), try sub.f(1e-6)));
    const gate_value = try sub.sigmoid(try sub.where(try sub.lt(dot, try sub.f(0)), try sub.op1(mlx.mlx_negative, mag), mag));
    const scalars_f32 = if (ctx.ablation) |a| blk: {
        const dir = try projection.directionArray(&sub, a);
        const ds = try sub.mul(try sub.matmul(try sub.astype(raw_value, .float32), try sub.expand(dir, 1)), try sub.f(a.strength));
        break :blk try sub.concat(&.{ gate_value, ds }, -1);
    } else gate_value;
    const scalars_k = if (kv_dt == .bfloat16) try sub.view(try sub.contiguous(scalars_f32), .bfloat16) else scalars_f32;
    const raw_cols = d + dim(scalars_k, 1);
    const packed_out = if (p_cols > raw_cols)
        try sub.concat(&.{ raw_value, scalars_k, try sub.zeros(&.{ ci(L), ci(p_cols - raw_cols) }, kv_dt) }, -1)
    else
        try sub.concat(&.{ raw_value, scalars_k }, -1);
    return sc.keep(sub.out(packed_out));
}

/// Applies gathered packed Engram rows `[L, P_COLS]` onto `x [L, hc, dim]`, bit-exact with `engramGateApply`.
pub fn engramApplyPacked(sc: *Scope, ctx: MoeCtx, x: A, packed_rows: A) !A {
    const L = dim(x, 0);
    const hc = dim(x, 1);
    const d = dim(x, 2);
    const x_dt = mlx.mlx_array_dtype(x);
    const kv_dt = mlx.mlx_array_dtype(packed_rows);
    if (engramPackKernelOk(sc, ctx, x_dt, kv_dt)) {
        const quads = (d + 3) / 4;
        const tg: usize = @min(256, ((quads + 31) / 32) * 32);
        const grid_x = ((quads + tg - 1) / tg) * tg;
        var o: [1]A = undefined;
        const dts = [_]metal_def.TDtype{ .{ .name = "OT", .dt = x_dt }, .{ .name = "KT", .dt = kv_dt } };
        if (ctx.ablation) |a| {
            const dir = try projection.directionArray(sc, a);
            try launchEngramKernel(sc, &engram_apply_packed_abl_def, &.{ x, packed_rows, dir }, &.{.{ .shape = mlx.getShape(x), .dt = x_dt }}, .{ grid_x, L, 1 }, .{ tg, 1, 1 }, &dts, &o);
        } else {
            try launchEngramKernel(sc, &engram_apply_packed_def, &.{ x, packed_rows }, &.{.{ .shape = mlx.getShape(x), .dt = x_dt }}, .{ grid_x, L, 1 }, .{ tg, 1, 1 }, &dts, &o);
        }
        return o[0];
    }
    var sub = sc.child();
    defer sub.deinit();
    const w: usize = if (kv_dt == .bfloat16) 2 else 1;
    const n_scalars = hc + @as(usize, @intFromBool(ctx.ablation != null));
    const raw_value_f32 = try sub.astype(try sub.slice(packed_rows, -1, 0, d), .float32);
    const scalars_raw = try sub.contiguous(try sub.slice(packed_rows, -1, d, d + w * n_scalars));
    const scalars_f32 = if (kv_dt == .bfloat16) try sub.view(scalars_raw, .float32) else scalars_raw;
    const gate_value = if (ctx.ablation != null) try sub.slice(scalars_f32, -1, 0, hc) else scalars_f32;
    const value = if (ctx.ablation) |a| blk: {
        const ds = try sub.slice(scalars_f32, -1, hc, hc + 1);
        const dir = try projection.directionArray(&sub, a);
        break :blk try sub.sub(raw_value_f32, try sub.mul(ds, dir));
    } else raw_value_f32;
    const hf = try sub.astype(x, .float32);
    return sc.keep(sub.out(try sub.astype(try sub.add(hf, try sub.mul(try sub.expand(gate_value, -1), try sub.expand(value, 1))), x_dt)));
}

/// `SUSHI_DSV41_ENGRAM_DIAG=1`: evaluates each Engram stage's output before the next is built and logs the host wall
/// time it took, so a wide chunk's Engram time splits into inputs, `wkv`, gate or pack, gather and apply.
const EngramDiag = struct {
    var env: ?bool = null;

    fn on() bool {
        return io_util.diagEnvOnCached(&env, "SUSHI_DSV41_ENGRAM_DIAG") and plan_api.current().mode != .dry;
    }

    fn begin() void {
        if (on()) shared().engram_diag_last = std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .boot);
    }

    fn fence(label: []const u8, rows: usize, a: A) void {
        if (!on()) return;
        mlx.check(mlx.mlx_array_eval(a)) catch return;
        const io = std.Io.Threaded.global_single_threaded.io();
        const now = std.Io.Timestamp.now(io, .boot);
        const st = shared();
        const ms = @as(f64, @floatFromInt(st.engram_diag_last.durationTo(now).nanoseconds)) / 1e6;
        st.engram_diag_last = now;
        log.info("[dsv41-engram-diag] {s} rows={d} ms={d:.2}\n", .{ label, rows, ms });
    }
};

pub fn engramShardFits(ctx: MoeCtx, L: usize) ?EngramShard {
    if (ctx.tap != null) return null;
    const sp = ctx.engram_shard orelse return null;
    if (sp.size <= 1 or sp.size > 8 or L <= NARROW_ROWS or L % sp.size != 0) return null;
    return sp;
}

fn engramGateApply(sc: *Scope, ctx: MoeCtx, e: *const EngramLayer, x: A, kv: A) !A {
    // One threadgroup a (row, copy) at any width: the op chain's f32 intermediates are ~670 MB each at 8192 rows.
    if (ctx.ablation) |a| {
        const x_dt = mlx.mlx_array_dtype(x);
        const kv_dt = mlx.mlx_array_dtype(kv);
        const abl_kernel_ok = ctx.fusedOn(sc) and a.direction.len == ctx.cfg.dim and (x_dt == .bfloat16 or x_dt == .float32) and (kv_dt == .bfloat16 or kv_dt == .float32) and engramAblMetallibReady(x_dt, kv_dt);
        if (abl_kernel_ok) {
            const dir = try projection.directionArray(sc, a);
            return kernels.engramGateAbl(sc, x, kv, e.qk, ctx.cfg.eps, dir, a.strength);
        }
        var sub = sc.child();
        defer sub.deinit();
        return sc.keep(sub.out(try gate(&sub, ctx.cfg, e.qk, x, kv, a)));
    }
    if (ctx.fusedOn(sc)) return kernels.engramGate(sc, x, kv, e.qk, ctx.cfg.eps);
    return engramGateOps(sc, ctx.cfg, e.qk, x, kv);
}

/// Computes this rank's packed row shard `[L_local, P_COLS]` (`value + gates[, ds]`, `4x` smaller
/// than `[L_local, hc, dim]`), or all shards stacked when `sp.sim`, so callers can overlap `tp.allGatherBegin`.
pub fn engramPackLocal(sc: *Scope, ctx: MoeCtx, e: *const EngramLayer, x: A, rows: A, sp: EngramShard) !A {
    const L = dim(x, 0);
    const L_local = L / sp.size;
    if (sp.rows_local and sp.sim) return error.EngramShard;
    const reshaped = try sc.reshape(rows, &.{ ci(if (sp.rows_local) L_local else L), -1 });
    const wkv_in = if (mlx.mlx_array_dtype(reshaped) == ctx.act) reshaped else try sc.astype(reshaped, ctx.act);
    if (sp.sim) {
        var parts: [8]A = undefined;
        for (0..sp.size) |j| {
            const r0 = j * L_local;
            const r1 = r0 + L_local;
            const xj = try sc.slice(x, 0, r0, r1);
            const kvj = try e.wkv.apply(sc, try sc.slice(wkv_in, 0, r0, r1));
            parts[j] = try engramPackKv(sc, ctx, e, xj, kvj);
        }
        return sc.concat(parts[0..sp.size], 0);
    }
    const r0 = sp.rank * L_local;
    const r1 = r0 + L_local;
    EngramDiag.begin();
    EngramDiag.fence("shard inputs x", L, x);
    EngramDiag.fence("shard inputs rows", L, wkv_in);
    const x_local = try sc.slice(x, 0, r0, r1);
    const kv_local = try e.wkv.apply(sc, if (sp.rows_local) wkv_in else try sc.slice(wkv_in, 0, r0, r1));
    EngramDiag.fence("shard wkv", L_local, kv_local);
    const packed_local = try engramPackKv(sc, ctx, e, x_local, kv_local);
    EngramDiag.fence("shard pack", L_local, packed_local);
    return packed_local;
}

/// The gated write of the n-gram rows into the stream `[L, hc, dim]`: `wkv` turns the rows into one key
/// per copy plus a shared value, and the gate is the sigmoid of the signed sqrt of a per-copy
/// normalized stream-key dot.
pub fn engramApply(sc: *Scope, ctx: MoeCtx, e: *const EngramLayer, x: A, rows: A) !A {
    const L = dim(x, 0);
    if (engramShardFits(ctx, L)) |sp| {
        const packed_local = try engramPackLocal(sc, ctx, e, x, rows, sp);
        if (sp.sim) return engramApplyPacked(sc, ctx, x, packed_local);
        var h = try tp.allGatherBegin(sc, packed_local);
        errdefer h.deinit();
        const packed_all = try tp.allGatherAwait(sc, &h);
        EngramDiag.fence("shard gather", L, packed_all);
        const applied = try engramApplyPacked(sc, ctx, x, packed_all);
        EngramDiag.fence("shard apply", L, applied);
        return applied;
    }
    if (ctx.engram_shard) |sp| if (sp.rows_local) return error.EngramShard;
    const reshaped = try sc.reshape(rows, &.{ ci(L), -1 });
    const wkv_in = if (mlx.mlx_array_dtype(reshaped) == ctx.act) reshaped else try sc.astype(reshaped, ctx.act);
    if (ctx.tap) |t| try t.callInput(e.layer, .engram_in, wkv_in);
    EngramDiag.begin();
    EngramDiag.fence("inputs x", L, x);
    EngramDiag.fence("inputs rows", L, wkv_in);
    const kv = try e.wkv.apply(sc, wkv_in);
    EngramDiag.fence("wkv", L, kv);
    const gated = try engramGateApply(sc, ctx, e, x, kv);
    EngramDiag.fence("gate", L, gated);
    return gated;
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

/// Ablated `engramApply` after `wkv`, as the op chain reference.
pub fn engramGateAblOps(sc: *Scope, c: *const Config, qk: A, x: A, kv: A, active: @import("../ablation.zig").Active) !A {
    return gate(sc, c, qk, x, kv, active);
}

fn gate(sc: *Scope, c: *const Config, qk: A, x: A, kv: A, active: ?@import("../ablation.zig").Active) !A {
    const L = dim(x, 0);
    const hc = c.hc_mult;
    const d = c.dim;
    const key_ = try sc.reshape(try sc.astype(try sc.slice(kv, -1, 0, hc * d), .float32), &.{ ci(L), ci(hc), ci(d) });
    const raw_value = try sc.astype(try sc.slice(kv, -1, hc * d, (hc + 1) * d), .float32);
    const value = if (active) |a| try projection.project(sc, raw_value, a) else raw_value;
    const hf = try sc.astype(x, .float32);
    const eps = try sc.f(c.eps);
    const rs_h = try sc.op1(mlx.mlx_rsqrt, try sc.add(try sc.mean(try sc.op1(mlx.mlx_square, hf), -1, false), eps));
    const rs_k = try sc.op1(mlx.mlx_rsqrt, try sc.add(try sc.mean(try sc.op1(mlx.mlx_square, key_), -1, false), eps));
    const dot = try sc.mul(try sc.mul(try sc.sum(try sc.mul(try sc.mul(hf, qk), key_), -1, false), try sc.mul(rs_h, rs_k)), try sc.f(1.0 / @sqrt(@as(f32, @floatFromInt(d)))));
    const mag = try sc.op1(mlx.mlx_sqrt, try sc.maximum(try sc.op1(mlx.mlx_abs, dot), try sc.f(1e-6)));
    const gate_value = try sc.sigmoid(try sc.where(try sc.lt(dot, try sc.f(0)), try sc.op1(mlx.mlx_negative, mag), mag));
    return sc.astype(try sc.add(hf, try sc.mul(try sc.expand(gate_value, -1), try sc.expand(value, 1))), mlx.mlx_array_dtype(x));
}

test "dsv41 SpecGate: prelude misses never latch off, cold cache caps rollbacks, and resident bands recover coda" {
    const t = std.testing;
    const limit: usize = 3;

    // 1. Four prelude misses in layers 0..5 never trip speculation off at all.
    {
        var g: SpecGate = .{};
        for (0..4) |_| {
            try t.expect(g.canSpec(limit));
            g.noteMiss(limit);
        }
        try t.expect(g.canSpec(limit));
        for (4..48) |_| {
            try t.expect(g.canSpec(limit));
            g.noteHit();
        }
        try t.expectEqual(@as(u32, 4), g.rollbacks);
    }

    // 2. Five prelude misses trip cooldown, then a warm mid-prelude probe recovers cleanly for the rest of the forward.
    {
        var g: SpecGate = .{};
        for (0..5) |_| {
            try t.expect(g.canSpec(limit));
            g.noteMiss(limit);
        }
        try t.expect(!g.canSpec(limit));
        for (0..SpecGate.cooldown_init) |_| {
            try t.expect(!g.canSpec(limit));
            g.noteSkipped();
        }
        // Probe layer opens and hits -> full recovery.
        try t.expect(g.canSpec(limit));
        g.noteHit();
        for (0..20) |_| {
            try t.expect(g.canSpec(limit));
            g.noteHit();
        }
    }

    // 3. 100% cold 48-layer forward (all streamed) backs off exponentially instead of oscillating every 2 layers.
    {
        var g: SpecGate = .{};
        for (0..48) |_| {
            if (g.canSpec(limit)) {
                g.noteMiss(limit);
            } else {
                g.noteSkipped();
            }
        }
        try t.expect(g.rollbacks <= 8);
    }

    // 4. Cold prelude + resident Loop-3 core (24..35) + warm coda (36..47): coda probes on layer 36 and stays on.
    {
        var g: SpecGate = .{};
        for (0..24) |_| {
            if (g.canSpec(limit)) g.noteMiss(limit) else g.noteSkipped();
        }
        try t.expect(!g.canSpec(limit));
        for (24..36) |_| g.noteResident();
        try t.expect(g.canSpec(limit));
        for (36..48) |_| {
            try t.expect(g.canSpec(limit));
            g.noteHit();
        }
    }

    // 5. Sustained 33% and 40% miss rates keep speculation on; sustained 50% miss rate trips cooldown.
    {
        var g33: SpecGate = .{};
        for (0..48) |i| {
            try t.expect(g33.canSpec(limit));
            if (i % 3 == 0) g33.noteMiss(limit) else g33.noteHit();
        }
        var g40: SpecGate = .{};
        for (0..40) |i| {
            try t.expect(g40.canSpec(limit));
            if (i % 5 == 0 or i % 5 == 2) g40.noteMiss(limit) else g40.noteHit();
        }
        var g50: SpecGate = .{};
        var tripped = false;
        for (0..20) |i| {
            if (!g50.canSpec(limit)) {
                tripped = true;
                break;
            }
            if (i % 2 == 0) g50.noteMiss(limit) else g50.noteHit();
        }
        try t.expect(tripped);
    }

    // 6. Limit edge cases: limit == 0 disables spec; limit == maxInt(u32) never trips.
    {
        var g0: SpecGate = .{};
        try t.expect(!g0.canSpec(0));
        var gmax: SpecGate = .{};
        for (0..32) |_| {
            try t.expect(gmax.canSpec(std.math.maxInt(u32)));
            gmax.noteMiss(std.math.maxInt(u32));
        }
        try t.expect(gmax.canSpec(std.math.maxInt(u32)));
    }
}

test "dsv41 residentRidesCB: streamed Loop-3 core rides one CB and hands over at core_end, run end, and last layer" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 12), resident_cb_run);
    // 48-layer Loop-3 with core 24..36: prelude 0..23 submits at 11 and 23, core 24..35 rides as one CB and submits at 35, coda 36..47 submits at 47.
    try t.expect(residentRidesCB(48, 36, 0));
    try t.expect(!residentRidesCB(48, 36, 11));
    try t.expect(residentRidesCB(48, 36, 12));
    try t.expect(!residentRidesCB(48, 36, 23));
    for (24..35) |li| try t.expect(residentRidesCB(48, 36, li));
    try t.expect(!residentRidesCB(48, 36, 35));
    for (36..47) |li| try t.expect(residentRidesCB(48, 36, li));
    try t.expect(!residentRidesCB(48, 36, 47));
    // Non-multiple-of-12 core boundary (e.g. core 24..32): submits at layer 31 so consecutive core passes never merge into a 24+ layer CB.
    for (24..31) |li| try t.expect(residentRidesCB(40, 32, li));
    try t.expect(!residentRidesCB(40, 32, 31));
    // Non-loop (core_end == 0): last layer always submits regardless of index.
    for (36..39) |li| try t.expect(residentRidesCB(40, 0, li));
    try t.expect(!residentRidesCB(40, 0, 39));
    try t.expect(!residentRidesCB(13, 0, 12));
}

test "dsv41 SpecGate: 3-tier miss-rate depth curve, soft decay, burst drop, and .dry peak billing" {
    const t = std.testing;
    const limit: usize = 3;
    var g: SpecGate = .{};

    // 1. Cold start: D = 1, K = 1 until 4 settled hits (warm_min_samples).
    try t.expectEqual(@as(u8, 0), g.hit_streak);
    try t.expectEqual(@as(usize, 1), g.targetDepth());
    try t.expectEqual(@as(usize, 1), g.cbStride(SpecGate.max_spec_depth));

    for (1..SpecGate.warm_min_samples) |s| {
        g.noteHit();
        try t.expectEqual(@as(u8, @intCast(s)), g.hit_streak);
        try t.expectEqual(@as(usize, 1), g.targetDepth());
        try t.expectEqual(@as(usize, 1), g.cbStride(SpecGate.max_spec_depth));
    }

    // 2. 4th..7th hits unlock warm tier (D = 3, K = 1), capped by max_depth == 1 (PassFixed / MLX).
    for (SpecGate.warm_min_samples..SpecGate.deep_streak_min) |s| {
        g.noteHit();
        try t.expectEqual(@as(u8, @intCast(s)), g.hit_streak);
        try t.expectEqual(SpecGate.warm_spec_depth, g.targetDepth());
        try t.expectEqual(@as(usize, 1), g.cbStride(SpecGate.max_spec_depth));
        try t.expectEqual(@as(usize, 1), g.cbStride(1));
    }

    // 3. 8th consecutive hit with <4% miss EMA unlocks ultra-hot tier (D = 4, K = 2).
    g.noteHit();
    try t.expectEqual(SpecGate.deep_streak_min, g.hit_streak);
    try t.expectEqual(SpecGate.max_spec_depth, g.targetDepth());
    try t.expectEqual(SpecGate.deep_cb_stride, g.cbStride(SpecGate.max_spec_depth));
    try t.expectEqual(@as(usize, 1), g.cbStride(1));

    // Warm up to full EMA window (16 hits total) so miss_ema == 0.
    for (0..8) |_| g.noteHit();
    try t.expectEqual(@as(u16, 0), g.miss_ema);
    try t.expectEqual(SpecGate.max_spec_depth, g.targetDepth());

    // 4. Single isolated miss soft-decays D = 4 -> D = 3, K = 1 (NOT down to D = 1!).
    g.noteMiss(limit);
    try t.expectEqual(@as(u8, 0), g.hit_streak);
    try t.expectEqual(@as(u8, 1), g.miss_streak);
    try t.expectEqual(SpecGate.warm_spec_depth, g.targetDepth());
    try t.expectEqual(@as(usize, 1), g.cbStride(SpecGate.max_spec_depth));

    // 8 consecutive hits recover ultra-hot D = 4, K = 2 smoothly.
    for (0..SpecGate.deep_streak_min - 1) |_| {
        g.noteHit();
        try t.expectEqual(SpecGate.warm_spec_depth, g.targetDepth());
        try t.expectEqual(@as(usize, 1), g.cbStride(SpecGate.max_spec_depth));
    }
    g.noteHit();
    try t.expectEqual(SpecGate.max_spec_depth, g.targetDepth());
    try t.expectEqual(SpecGate.deep_cb_stride, g.cbStride(SpecGate.max_spec_depth));

    // 5. Burst misses: 2 back-to-back misses immediately drop D = 4 -> D = 3 -> D = 1, K = 1.
    g.noteMiss(limit);
    try t.expectEqual(SpecGate.warm_spec_depth, g.targetDepth());
    g.noteMiss(limit);
    try t.expectEqual(@as(usize, 1), g.targetDepth());
    try t.expectEqual(@as(usize, 1), g.cbStride(SpecGate.max_spec_depth));

    // 6. Cooldown and probe stay at D = 1, K = 1 until miss_ema decays back <= 20%.
    while (g.canSpec(limit)) g.noteMiss(limit);
    try t.expect(!g.canSpec(limit));
    try t.expectEqual(@as(usize, 1), g.targetDepth());
    try t.expect(g.miss_ema > SpecGate.warm_miss_max_q14);
    for (0..SpecGate.cooldown_init) |_| g.noteSkipped();
    try t.expect(g.probing);
    try t.expectEqual(@as(usize, 1), g.targetDepth());
    g.noteHit(); // probe succeeds -> still D = 1 while miss_ema > 20%
    try t.expect(!g.probing);
    try t.expectEqual(@as(u8, 1), g.hit_streak);
    try t.expectEqual(@as(usize, 1), g.targetDepth());
    for (0..20) |_| g.noteHit();
    try t.expect(g.targetDepth() >= SpecGate.warm_spec_depth);

    // 7. Sustained 10% miss rate (1 miss every 10 layers) locks solidly in D = 3, K = 1 (no D = 4 overshoot, no D = 1 drop).
    {
        var g10: SpecGate = .{};
        for (0..60) |i| {
            if (i % 10 == 9) g10.noteMiss(limit) else g10.noteHit();
            if (i >= 15) {
                try t.expectEqual(SpecGate.warm_spec_depth, g10.targetDepth());
                try t.expectEqual(@as(usize, 1), g10.cbStride(SpecGate.max_spec_depth));
            }
        }
    }

    // 8. Sustained 25% miss rate (1 miss every 4 layers) stays at D = 1, K = 1.
    {
        var g25: SpecGate = .{};
        for (0..40) |i| {
            if (i % 4 == 0) g25.noteMiss(limit) else g25.noteHit();
            if (i >= 8) {
                try t.expectEqual(@as(usize, 1), g25.targetDepth());
                try t.expectEqual(@as(usize, 1), g25.cbStride(SpecGate.max_spec_depth));
            }
        }
    }

    // 9. `.dry` mode always reports max_spec_depth (4) even when cold, high-miss, or cooled down so D97 bills peak arena usage.
    var cold: SpecGate = .{ .cooldown = 8, .miss_ema = SpecGate.ema_scale, .samples = 1 };
    const prev_session = plan_api.current().*;
    defer plan_api.current().* = prev_session;
    plan_api.current().mode = .dry;
    try t.expectEqual(SpecGate.max_spec_depth, cold.targetDepth());
    try t.expectEqual(SpecGate.deep_cb_stride, cold.cbStride(SpecGate.max_spec_depth));
    try t.expectEqual(@as(usize, 1), cold.cbStride(1));
}

test "dsv41 SpecHistory: cross-forward seeding, coda preservation after L21 miss, prefill/.dry no-op, and reset" {
    const t = std.testing;
    const limit: usize = 3;
    var hist: SpecHistory = .{};

    // 1. Cold history starts at D = 1, K = 1 on Layer 0.
    {
        const g0 = hist.seed();
        try t.expectEqual(@as(usize, 1), g0.targetDepth());
        try t.expectEqual(@as(usize, 1), g0.cbStride(SpecGate.max_spec_depth));
    }

    // 2. Ultra-hot 28-layer streamed forward -> next forward starts immediately at D = 4, K = 2 on Layer 0.
    {
        var g = hist.seed();
        for (0..28) |_| g.noteHit();
        hist.record(&g);

        const next = hist.seed();
        try t.expectEqual(@as(u32, 0), next.rollbacks);
        try t.expectEqual(@as(u8, 0), next.cooldown);
        try t.expectEqual(@as(u16, 0), next.window);
        try t.expectEqual(SpecGate.max_spec_depth, next.targetDepth());
        try t.expectEqual(SpecGate.deep_cb_stride, next.cbStride(SpecGate.max_spec_depth));
    }

    // 3. Warm ~10% miss forward (28 streamed layers with misses at L7, L16, L21 + resident core 24..35 + coda 36..39):
    //    coda stays at D = 3, K = 1 after the L21 miss, and the next forward starts immediately at D = 3, K = 1 on Layer 0.
    {
        hist.reset();
        var g = hist.seed();
        for (0..24) |li| {
            if (li == 7 or li == 16 or li == 21) g.noteMiss(limit) else g.noteHit();
        }
        for (24..36) |_| g.noteResident();
        for (36..40) |_| {
            try t.expectEqual(SpecGate.warm_spec_depth, g.targetDepth());
            try t.expectEqual(@as(usize, 1), g.cbStride(SpecGate.max_spec_depth));
            g.noteHit();
        }
        hist.record(&g);

        const next = hist.seed();
        try t.expectEqual(@as(u32, 0), next.rollbacks);
        try t.expectEqual(SpecGate.warm_spec_depth, next.targetDepth());
        try t.expectEqual(@as(usize, 1), next.cbStride(SpecGate.max_spec_depth));
    }

    // 4. Non-spec forward (e.g. prefill: settled_hits == 0 and rollbacks == 0) never clobbers warm history.
    {
        const before = hist;
        const unused_gate: SpecGate = .{};
        hist.record(&unused_gate);
        try t.expectEqual(before, hist);
    }

    // 5. `.dry` mode never mutates persisted history.
    {
        const before = hist;
        const prev_session = plan_api.current().*;
        defer plan_api.current().* = prev_session;
        plan_api.current().mode = .dry;
        var dry_g = hist.seed();
        for (0..10) |_| dry_g.noteMiss(limit);
        hist.record(&dry_g);
        try t.expectEqual(before, hist);
    }

    // 6. Explicit reset returns to cold D = 1, K = 1.
    hist.reset();
    const after_reset = hist.seed();
    try t.expectEqual(@as(usize, 1), after_reset.targetDepth());
    try t.expectEqual(@as(usize, 1), after_reset.cbStride(SpecGate.max_spec_depth));
}

test "dsv41 SpecGate + SpecRing: zero GPU queue drains across D=1/3/4, transitions, and extendLazy L0 commit" {
    const t = std.testing;
    const Entry = struct {
        li: usize,
        cb_seq: usize,
        uses_fixed_undo: bool = false,
        idx_submitted: bool = false,

        pub fn dropUndo(_: *@This()) void {}
        pub fn deinit(_: *@This()) void {}
    };
    const Ring = SpecRing(Entry);

    const Sim = struct {
        fn run(seed_gate: SpecGate, n_layers: usize, lazy_l0: bool, miss_layer: ?usize) !usize {
            var sg = seed_gate;
            var ring: Ring = .{};
            defer ring.deinit();
            var cur_cb: usize = 1;
            var settles: usize = 0;

            for (0..n_layers) |li| {
                const max_depth = SpecGate.max_spec_depth;
                var depth = @min(sg.targetDepth(), max_depth);
                while (ring.len >= Ring.cap or (depth > 1 and ring.len >= depth)) {
                    const oldest = ring.popFront().?;
                    // Front entry must already be committed (never forces an uncommitted mid-batch flush).
                    try t.expect(oldest.idx_submitted);
                    // At least one newer submitted CB must already be flying on the GPU behind `oldest.cb_seq`
                    // so `waitForKeepWarm` never sees `has_work_behind == false` (zero GPU idle bubbles).
                    var has_submitted_behind = false;
                    for (0..ring.len) |i| {
                        const e = ring.atConst(i);
                        if (e.idx_submitted and e.cb_seq > oldest.cb_seq) {
                            has_submitted_behind = true;
                            break;
                        }
                    }
                    try t.expect(has_submitted_behind);
                    settles += 1;
                    if (miss_layer != null and oldest.li == miss_layer.?) {
                        var last_li: ?usize = null;
                        while (ring.popBack()) |rb| {
                            if (last_li == null) last_li = rb.li;
                        }
                        sg.noteMiss(3);
                        cur_cb += 1; // exact submit
                        if (last_li) |rli| {
                            ring.push(.{ .li = rli, .cb_seq = cur_cb, .idx_submitted = true });
                            ring.markAllSubmitted();
                            cur_cb += 1;
                        }
                    } else {
                        sg.noteHit();
                        ring.dropFrontUndo();
                    }
                    depth = @min(sg.targetDepth(), max_depth);
                }

                const cb_stride = sg.cbStride(max_depth);
                const ride_cb = shouldRideSpecCB(cb_stride, ring.cb_batch_pos, li + 1 < n_layers);
                const committed = !ride_cb;
                ring.push(.{ .li = li, .cb_seq = cur_cb, .idx_submitted = committed });
                if (committed) {
                    ring.markAllSubmitted();
                    cur_cb += 1;
                } else {
                    ring.cb_batch_pos += 1;
                }

                // Mirrors `extendLazy` calling `ensureFrontSubmitted` right after `passLayer(0)`.
                if (lazy_l0 and li == 0) {
                    if (ring.frontConst()) |f| if (!f.idx_submitted) {
                        ring.markAllSubmitted();
                        cur_cb += 1;
                    };
                }

                while (ring.len > depth) {
                    const oldest = ring.popFront().?;
                    try t.expect(oldest.idx_submitted);
                    var has_submitted_behind = false;
                    for (0..ring.len) |i| {
                        const e = ring.atConst(i);
                        if (e.idx_submitted and e.cb_seq > oldest.cb_seq) {
                            has_submitted_behind = true;
                            break;
                        }
                    }
                    try t.expect(has_submitted_behind);
                    settles += 1;
                    sg.noteHit();
                    ring.dropFrontUndo();
                }
            }
            return settles;
        }
    };

    // 1. Cold start transitions D=1 -> D=3 -> D=4 with zero GPU queue drains.
    try t.expect((try Sim.run(.{}, 24, false, null)) >= 20);
    // 2. Warm D=3, K=1 steady state with zero GPU queue drains.
    const warm_seed: SpecGate = .{ .samples = 16, .miss_ema = 1638, .hit_streak = 4 };
    try t.expectEqual(SpecGate.warm_spec_depth, warm_seed.targetDepth());
    try t.expect((try Sim.run(warm_seed, 24, false, null)) >= 20);
    // 3. Ultra-hot D=4, K=2 steady state (normal and extendLazy L0 commit), plus isolated miss D=4 -> D=3 -> D=4.
    const hot_seed: SpecGate = .{ .samples = 16, .miss_ema = 0, .hit_streak = 16 };
    try t.expectEqual(SpecGate.max_spec_depth, hot_seed.targetDepth());
    try t.expect((try Sim.run(hot_seed, 24, false, null)) >= 20);
    try t.expect((try Sim.run(hot_seed, 24, true, null)) >= 20);
    try t.expect((try Sim.run(hot_seed, 24, false, 6)) >= 15);
}

test "dsv41 SpecRing: FIFO settle, LIFO rollback order, fixed undo arbitration, and shouldRideSpecCB" {
    const t = std.testing;
    const MockEntry = struct {
        li: usize,
        uses_fixed_undo: bool = false,
        idx_submitted: bool = false,
        undo_alive: bool = false,
        deinit_log: *std.ArrayList(usize),
        gpa: std.mem.Allocator,

        pub fn dropUndo(self: *@This()) void {
            self.undo_alive = false;
        }

        pub fn deinit(self: *@This()) void {
            self.undo_alive = false;
            self.deinit_log.append(self.gpa, self.li) catch unreachable;
        }
    };
    const Ring = SpecRing(MockEntry);

    var log_list: std.ArrayList(usize) = .empty;
    defer log_list.deinit(t.allocator);

    var ring: Ring = .{};
    defer ring.deinit();

    // Fill 4 entries: slot 0 has no undo; slot 1 claims fixed undo; slots 2 & 3 use arena slots.
    ring.push(.{ .li = 10, .uses_fixed_undo = false, .idx_submitted = false, .undo_alive = false, .deinit_log = &log_list, .gpa = t.allocator });
    try t.expect(!ring.fixed_undo_busy);

    const f1 = ring.acquireFixedUndo();
    try t.expect(f1);
    try t.expect(ring.fixed_undo_busy);
    ring.push(.{ .li = 11, .uses_fixed_undo = f1, .idx_submitted = false, .undo_alive = true, .deinit_log = &log_list, .gpa = t.allocator });
    ring.markAllSubmitted();
    try t.expect(ring.atConst(0).idx_submitted and ring.atConst(1).idx_submitted);

    const f2 = ring.acquireFixedUndo();
    try t.expect(!f2); // fixed slot 0 still held by layer 11
    ring.push(.{ .li = 12, .uses_fixed_undo = f2, .idx_submitted = false, .undo_alive = true, .deinit_log = &log_list, .gpa = t.allocator });

    const f3 = ring.acquireFixedUndo();
    try t.expect(!f3);
    ring.push(.{ .li = 13, .uses_fixed_undo = f3, .idx_submitted = false, .undo_alive = true, .deinit_log = &log_list, .gpa = t.allocator });
    ring.markAllSubmitted();
    try t.expectEqual(@as(usize, 4), ring.len);

    // FIFO hit settle on layer 10 promotes layer 11 to front and releases fixed slot 0.
    var popped = ring.popFront().?;
    try t.expectEqual(@as(usize, 10), popped.li);
    popped.deinit();
    ring.dropFrontUndo();
    try t.expect(!ring.fixed_undo_busy);
    try t.expect(!ring.frontConst().?.undo_alive);
    try t.expectEqual(@as(usize, 3), ring.len);

    // Layer 14 wraps around circularly and re-acquires fixed slot 0 cleanly.
    const f4 = ring.acquireFixedUndo();
    try t.expect(f4);
    ring.push(.{ .li = 14, .uses_fixed_undo = f4, .idx_submitted = false, .undo_alive = true, .deinit_log = &log_list, .gpa = t.allocator });
    try t.expectEqual(@as(usize, 4), ring.len);

    // Mid-ring miss on layer 11: popFront(11), then rollback remaining [12, 13, 14] in strict LIFO order (14, 13, 12).
    var missed = ring.popFront().?;
    try t.expectEqual(@as(usize, 11), missed.li);
    missed.deinit();
    log_list.clearRetainingCapacity();

    var rollback_order: [4]usize = undefined;
    var n_rb: usize = 0;
    while (ring.popBack()) |entry| {
        var e = entry;
        rollback_order[n_rb] = e.li;
        n_rb += 1;
        e.deinit();
    }
    try t.expectEqualSlices(usize, &.{ 14, 13, 12 }, rollback_order[0..n_rb]);
    try t.expectEqualSlices(usize, &.{ 14, 13, 12 }, log_list.items);
    try t.expect(ring.isEmpty());
    try t.expect(!ring.fixed_undo_busy);
    try t.expectEqual(@as(usize, 0), ring.cb_batch_pos);

    // `shouldRideSpecCB`: rides when stride > 1, before batch end, and when next layer can spec.
    try t.expect(shouldRideSpecCB(2, 0, true));
    try t.expect(!shouldRideSpecCB(2, 1, true));
    try t.expect(!shouldRideSpecCB(2, 0, false));
    try t.expect(!shouldRideSpecCB(1, 0, true));
}

test "dsv41 joined NAX dispatch and adaptive warm widths preserve the separate prefill probe" {
    const t = std.testing;
    const m5 = exl3.device.Profile.from("applegpu_g17d", .{ .major = 26, .minor = 4 }, false);
    const mode: exl3.project_rows.Mode = .{ .exact = true, .wide = true, .i8_row32 = true };
    for (12..17) |r| {
        try t.expect(!joinedDecodeMoeRow(r, 6, mode));
        const n: c_int = @intCast(r);
        const dp = exl3.policy.decodePolicy(.ungated_fused, .{ .hidden = 5120, .inter = 2304, .experts = 384, .topk = 6, .tile_major = true }, n, n * 6, m5, false, .{});
        try t.expect(!dp.routed_nax_prefill);
        try t.expectEqual(2, dp.group);
    }
    for (17..65) |r| {
        const probe = adaptiveWarmProbe(r - 1, 64);
        try t.expectEqual(r, probe.rows);
        try t.expect(probe.joined);
        for ([_]bool{ false, true }) |expand| {
            const d = joinedDecodeMoeDispatch(r, 6, 384, 5120, 2304, true, expand, mode, m5, .{}).?;
            try t.expectEqual(if (expand) exl3.policy.RaggedDecodeArm.sorted_nax_shared_expand else .sorted_nax_shared, d.arm);
        }
    }
    for ([_]usize{ 16, 24, 32, 64 }) |cap| {
        const prefill = adaptiveWarmProbe(cap, cap);
        try t.expectEqual(64, prefill.rows);
        try t.expect(!prefill.joined);
    }
}

test "dsv41 shared INT8 gate and up tiles cover each joined row once" {
    const t = std.testing;
    for (33..65) |rows| {
        const tiles = w_mod.sharedPairTiles(rows);
        var next: usize = 0;
        for (tiles) |tile| {
            try t.expect(tile.hi <= rows);
            try t.expect(tile.hi - tile.lo >= 17 and tile.hi - tile.lo <= 32);
            try t.expectEqual(next, tile.lo + tile.skip);
            next = tile.hi;
        }
        try t.expectEqual(rows, next);
    }
}

test "dsv41 engram abl: threadgroup width caps at 512 on M1/M2 and keeps 1024 on M3+" {
    const t = std.testing;
    const os: exl3.device.Os = .{ .major = 26, .minor = 4 };
    for ([_][]const u8{
        "applegpu_g13g", "applegpu_g13s", "applegpu_g13c", "applegpu_g13d",
        "applegpu_g14g", "applegpu_g14s", "applegpu_g14c", "applegpu_g14d",
    }) |arch| {
        const sc = exl3.device.withProfile(exl3.device.Profile.from(arch, os, false));
        defer sc.end();
        try t.expectEqual(@as(usize, 512), kernels.engramAblReduceThreads(5120));
        try t.expectEqual(@as(usize, 512), kernels.engramAblReduceThreads(4096));
        try t.expectEqual(@as(usize, 320), kernels.engramAblReduceThreads(1280));
        try t.expectEqual(@as(usize, 128), kernels.engramAblReduceThreads(1000));
        try t.expectEqual(@as(usize, 32), kernels.engramAblReduceThreads(128));
        try t.expectEqual(@as(usize, 1), kernels.engramAblReduceThreads(40));
    }
    for ([_][]const u8{
        "applegpu_g15g", "applegpu_g15c", "applegpu_g15d",
        "applegpu_g16s", "applegpu_g17s", "applegpu_g17d",
        "",
    }) |arch| {
        const sc = exl3.device.withProfile(exl3.device.Profile.from(arch, os, false));
        defer sc.end();
        try t.expectEqual(@as(usize, 1024), kernels.engramAblReduceThreads(5120));
        try t.expectEqual(@as(usize, 1024), kernels.engramAblReduceThreads(4096));
        try t.expectEqual(@as(usize, 320), kernels.engramAblReduceThreads(1280));
    }
}

test "dsv41 non-BOS classification, bias selection and override" {
    const t = std.testing;
    try t.expectEqual(.all, BosKind.classify(&.{}, 7));
    try t.expectEqual(.none, BosKind.classify(&.{ 0, 8 }, 7));
    try t.expectEqual(.all, BosKind.classify(&.{ 7, 7 }, 7));
    try t.expectEqual(.mixed, BosKind.classify(&.{ 0, 7, 8 }, 7));
    var ly: Layer = undefined;
    ly.gate_bias = .{ .ctx = @ptrFromInt(16) };
    ly.gate_bias_vl = .{ .ctx = @ptrFromInt(32) };
    ly.gate_bias_non_bos = .{ .ctx = @ptrFromInt(48) };
    ly.gate_bias_vl_non_bos = .{ .ctx = @ptrFromInt(64) };
    try t.expectEqual(ly.gate_bias.ctx, pickBias(&ly, .all, false).ctx);
    try t.expectEqual(ly.gate_bias_vl.ctx, pickBias(&ly, .all, true).ctx);
    try t.expectEqual(ly.gate_bias_non_bos.ctx, pickBias(&ly, .none, false).ctx);
    try t.expectEqual(ly.gate_bias_vl_non_bos.ctx, pickBias(&ly, .mixed, true).ctx);
    ly.gate_bias_vl_non_bos = none;
    try t.expectEqual(ly.gate_bias_vl.ctx, pickBias(&ly, .none, true).ctx);
    try t.expect(needsRowBias(&ly, .mixed));
    try t.expect(!needsRowBias(&ly, .none));
    ly.gate_bias_non_bos = none;
    try t.expect(!needsRowBias(&ly, .mixed));
    try t.expectEqual(ly.gate_bias.ctx, pickBias(&ly, .none, false).ctx);
    var vals = [_]f32{ 1, 2, -std.math.inf(f32), 4 };
    w_mod.applyNonBos(&vals, &.{ 1, 2 });
    try t.expectEqualSlices(f32, &.{ 1, -10000, -std.math.inf(f32), 4 }, &vals);
    try t.expect(cfg_mod.guardEnabledWith(null));
    try t.expect(cfg_mod.guardEnabledWith("1"));
    for ([_][]const u8{ "0", "false", "OFF" }) |s| try t.expect(!cfg_mod.guardEnabledWith(s));
}

test "dsv41 sharedNaxOff preserves shared_smat under exact wide and keeps non-wide exact on SIMD" {
    const t = std.testing;
    const os: exl3.device.Os = .{ .major = 26, .minor = 4 };
    const m4 = exl3.device.Profile.from("applegpu_g16s", os, false);
    const m5 = exl3.device.Profile.from("applegpu_g17d", os, false);
    const geo: exl3.policy.Geometry = .{ .hidden = 5120, .inter = 2304, .experts = 384, .topk = 6, .tile_major = true };
    const wide_rows: exl3.project_rows.Mode = .{ .exact = true, .wide = true };
    const strict_exact: exl3.project_rows.Mode = .{ .exact = true, .wide = false };

    {
        const sc = exl3.device.forceMatrix(false);
        defer sc.end();
        try t.expect(!sharedNaxOff(wide_rows));
        try t.expect(sharedNaxOff(strict_exact));
        for ([_]c_int{ 9, 12, 16 }) |r| {
            const dp_wide = exl3.policy.decodePolicy(.ungated_fused, geo, r, r * 6, m4, true, .{ .shared_nax_off = sharedNaxOff(wide_rows) });
            try t.expect(dp_wide.shared_smat);
            try t.expect(!dp_wide.shared_nax);
            const dp_exact = exl3.policy.decodePolicy(.ungated_fused, geo, r, r * 6, m4, true, .{ .shared_nax_off = sharedNaxOff(strict_exact) });
            try t.expect(!dp_exact.shared_smat);
            try t.expect(!dp_exact.shared_nax);
        }
        const dp_8 = exl3.policy.decodePolicy(.ungated_fused, geo, 8, 8 * 6, m4, true, .{ .shared_nax_off = sharedNaxOff(wide_rows) });
        try t.expect(!dp_8.shared_smat);
        try t.expectEqual(@as(c_int, 4), dp_8.shared_rows_span);
    }
    {
        const sc = exl3.device.forceMatrix(true);
        defer sc.end();
        try t.expect(!sharedNaxOff(wide_rows));
        try t.expect(!sharedNaxOff(strict_exact));
        const dp_nax = exl3.policy.decodePolicy(.ungated_fused, geo, 12, 12 * 6, m5, true, .{ .shared_nax_off = sharedNaxOff(strict_exact) });
        try t.expect(dp_nax.shared_nax);
        try t.expect(!dp_nax.shared_smat);
    }
}

test "dsv41 non-BOS mask precedence, deduplication and bounds" {
    const testing = std.testing;
    const release_config = cfg_mod.release_config;
    const base = try cfg_mod.parseText(release_config);
    try testing.expect(!base.non_bos_mask.has_any);
    try testing.expectEqual(0, base.non_bos_mask.layerSlice(cfg_mod.max_layers).len);
    const limit = try cfg_mod.parseText("{\"non_bos_expert_mask\":{\"0\":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,15]}," ++ release_config[1..]);
    try testing.expectEqual(cfg_mod.max_non_bos_per_layer, limit.non_bos_mask.layerSlice(0).len);
    const nested = try std.mem.replaceOwned(u8, testing.allocator, release_config, "\"text_config\": {", "\"text_config\": {\"non_bos_expert_mask\":{\"15\":[355,355],\"29\":[18,243]},");
    defer testing.allocator.free(nested);
    const c = try cfg_mod.parseText(nested);
    try testing.expect(c.non_bos_mask.has_any);
    try testing.expectEqualSlices(u16, &.{355}, c.non_bos_mask.layerSlice(15));
    try testing.expectEqualSlices(u16, &.{ 18, 243 }, c.non_bos_mask.layerSlice(29));
    try testing.expectEqual(0, c.non_bos_mask.layerSlice(40).len);
    const top = try std.mem.replaceOwned(u8, testing.allocator, nested, "\"bos_token_id\": 0", "\"bos_token_id\": 42,\"non_bos_expert_mask\":{\"39\":[0,383]}");
    defer testing.allocator.free(top);
    const invalid_bos = try std.mem.replaceOwned(u8, testing.allocator, nested, "\"bos_token_id\": 0", "\"bos_token_id\": null");
    defer testing.allocator.free(invalid_bos);
    try expectError(error.UnsupportedDsv41Config, cfg_mod.parseText(invalid_bos));
    const over = try cfg_mod.parseText(top);
    try testing.expectEqual(42, over.bos_token_id);
    try testing.expectEqual(0, over.non_bos_mask.layerSlice(15).len);
    try testing.expectEqualSlices(u16, &.{ 0, 383 }, over.non_bos_mask.layerSlice(39));
    for ([_][]const u8{ "null", "[]", "{\"40\":[1]}", "{\"-1\":[]}", "{\"1_2\":[]}", "{\"1\":1}", "{\"1\":[-1]}", "{\"1\":[384]}", "{\"1\":[1.5]}", "{\"1\":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]}" }) |bad| {
        const json = try std.fmt.allocPrint(testing.allocator, "{{\"non_bos_expert_mask\":{s},{s}", .{ bad, release_config[1..] });
        defer testing.allocator.free(json);
        try expectError(error.UnsupportedDsv41Config, cfg_mod.parseText(json));
    }
}

test "dsv41 sqrtSoftplus matches sqrt(log1p(exp(x))) across finite, extreme, and non-finite inputs" {
    const testing = std.testing;
    try testing.expectApproxEqAbs(@sqrt(@log(@as(f32, 2.0))), sqrtSoftplus(0.0), 1e-6);
    try testing.expectApproxEqAbs(@sqrt(@as(f32, 25.0)), sqrtSoftplus(25.0), 1e-5);
    try testing.expectApproxEqAbs(@sqrt(std.math.log1p(@exp(@as(f32, -3.0)))), sqrtSoftplus(-3.0), 1e-6);
    try testing.expectEqual(@as(f32, 0.0), sqrtSoftplus(-1000.0));
    try testing.expectEqual(@as(f32, 0.0), sqrtSoftplus(-std.math.inf(f32)));
    try testing.expect(std.math.isPositiveInf(sqrtSoftplus(std.math.inf(f32))));
    try testing.expect(std.math.isNan(sqrtSoftplus(std.math.nan(f32))));
}

test "dsv41 swift-prune: flag off is 100% untouched and env parsing respects bounds" {
    const t = std.testing;
    // Default / off variants.
    const off_default = SwiftPruneConfig.parseFromRaw(null, null, null, null, null, null);
    try t.expect(!off_default.enabled);
    try t.expect(!off_default.shouldApply(0, 6, 6, 384));

    for ([_][]const u8{ "0", "false", "off", "0.0", "invalid" }) |v| {
        const c = SwiftPruneConfig.parseFromRaw(v, "0.90", "3", "2", "16", "0");
        try t.expect(!c.enabled);
        try t.expect(!c.shouldApply(10, 6, 6, 384));
    }

    // Opt-in via SUSHI_DSV41_SWIFT_PRUNE=1 with default min_rank=3, rows=2..16, ratio=0.0.
    const on1 = SwiftPruneConfig.parseFromRaw("1", null, null, null, null, null);
    try t.expect(on1.enabled);
    try t.expectEqual(@as(u32, 3), on1.min_rank);
    try t.expectEqual(@as(f32, 0.0), on1.ratio);
    try t.expectEqual(@as(u32, 2), on1.min_rows);
    try t.expectEqual(@as(u32, 16), on1.max_rows);
    try t.expectEqual(@as(u32, 0), on1.min_layer);
    try t.expect(!on1.shouldApply(0, 1, 6, 384)); // M=1 excluded by default
    try t.expect(on1.shouldApply(0, 2, 6, 384));
    try t.expect(on1.shouldApply(39, 16, 6, 384));
    try t.expect(!on1.shouldApply(0, 17, 6, 384)); // Prefill excluded by default
    try t.expect(!on1.shouldApply(0, 6, 3, 384)); // K <= min_rank: nothing to prune

    // Opt-in via float directly in SUSHI_DSV41_SWIFT_PRUNE or SUSHI_DSV41_SWIFT_RATIO.
    const on_float = SwiftPruneConfig.parseFromRaw("0.90", null, "4", "1", "8", "5");
    try t.expect(on_float.enabled);
    try t.expectApproxEqAbs(@as(f32, 0.90), on_float.ratio, 1e-6);
    try t.expectEqual(@as(u32, 4), on_float.min_rank);
    try t.expectEqual(@as(u32, 1), on_float.min_rows);
    try t.expectEqual(@as(u32, 8), on_float.max_rows);
    try t.expectEqual(@as(u32, 5), on_float.min_layer);
    try t.expect(!on_float.shouldApply(4, 4, 6, 384));
    try t.expect(on_float.shouldApply(5, 1, 6, 384)); // M=1 explicit opt-in
    try t.expect(!on_float.shouldApply(5, 9, 6, 384));

    const on_ratio_only = SwiftPruneConfig.parseFromRaw(null, "0.85", null, null, null, null);
    try t.expect(on_ratio_only.enabled);
    try t.expectApproxEqAbs(@as(f32, 0.85), on_ratio_only.ratio, 1e-6);

    // Flag off leaves outputs bit-for-bit identical.
    const idx_in = [_]u32{ 10, 20, 30, 40, 50, 60, 10, 70, 80, 90, 100, 110 };
    const wts_in = [_]f32{ 0.70, 0.55, 0.45, 0.35, 0.25, 0.20, 0.80, 0.50, 0.40, 0.35, 0.25, 0.20 };
    var idx_out: [12]u32 = undefined;
    var wts_out: [12]f32 = undefined;
    var loc_out: [12]u32 = undefined;
    swiftPruneCpu(off_default, 0, 2, 6, 384, &idx_in, &wts_in, null, &idx_out, &wts_out, &loc_out);
    try t.expectEqualSlices(u32, &idx_in, &idx_out);
    try t.expectEqualSlices(f32, &wts_in, &wts_out);
    try t.expectEqualSlices(u32, &idx_in, &loc_out);
}

test "dsv41 swift-prune: shared experts never pruned even at rank K-1; singletons pruned & weights renormalized" {
    const t = std.testing;
    const cfg = SwiftPruneConfig.parseFromRaw("1", null, "3", "2", "16", "0");
    // 3 verify rows, K=6, E=384, original row sum = 2.5 (route_scale).
    // Expert 99 appears at rank 5 (K-1) of row 0 and rank 4 of row 1 -> u_cnt[99] = 2 (MUST BE KEPT in both!).
    // Expert 42 appears at rank 0 of row 0, rank 3 of row 1, rank 5 of row 2 -> u_cnt[42] = 3 (MUST BE KEPT in all!).
    // Row 0: [42(shared), 10(sing), 11(sing), 12(sing->PRUNE), 13(sing->PRUNE), 99(shared->KEEP)]
    // Row 1: [20(sing), 21(sing), 22(sing), 42(shared->KEEP), 99(shared->KEEP), 23(sing->PRUNE)]
    // Row 2: [30(sing), 31(sing), 32(sing), 33(sing->PRUNE), 34(sing->PRUNE), 42(shared->KEEP)]
    const idx_in = [_]u32{
        42, 10, 11, 12, 13, 99,
        20, 21, 22, 42, 99, 23,
        30, 31, 32, 33, 34, 42,
    };
    const wts_in = [_]f32{
        0.70, 0.55, 0.45, 0.35, 0.25, 0.20,
        0.65, 0.55, 0.45, 0.35, 0.30, 0.20,
        0.75, 0.55, 0.45, 0.30, 0.25, 0.20,
    };
    var idx_out: [18]u32 = undefined;
    var wts_out: [18]f32 = undefined;
    var loc_out: [18]u32 = undefined;
    swiftPruneCpu(cfg, 12, 3, 6, 384, &idx_in, &wts_in, null, &idx_out, &wts_out, &loc_out);

    const expected_idx = [_]u32{
        42, 10, 11, SWIFT_PRUNED_SLOT, SWIFT_PRUNED_SLOT, 99,
        20, 21, 22, 42,                99,                SWIFT_PRUNED_SLOT,
        30, 31, 32, SWIFT_PRUNED_SLOT, SWIFT_PRUNED_SLOT, 42,
    };
    try t.expectEqualSlices(u32, &expected_idx, &idx_out);
    try t.expectEqualSlices(u32, &expected_idx, &loc_out);

    // Every pruned slot has exact 0.0 weight; every row's renormalized kept weights sum to 2.50.
    for (0..3) |r| {
        var orig_sum: f32 = 0.0;
        var new_sum: f32 = 0.0;
        var kept_orig: f32 = 0.0;
        for (0..6) |k| {
            const p = r * 6 + k;
            orig_sum += wts_in[p];
            new_sum += wts_out[p];
            if (idx_out[p] == SWIFT_PRUNED_SLOT) {
                try t.expectEqual(@as(f32, 0.0), wts_out[p]);
            } else {
                kept_orig += wts_in[p];
            }
        }
        try t.expectApproxEqAbs(orig_sum, new_sum, 1e-5);
        const expected_scale = orig_sum / kept_orig;
        for (0..6) |k| {
            const p = r * 6 + k;
            if (idx_out[p] != SWIFT_PRUNED_SLOT) {
                try t.expectApproxEqAbs(wts_in[p] * expected_scale, wts_out[p], 1e-5);
            }
        }
    }
}

test "dsv41 swift-prune: cumulative weight ratio guards low-confidence rows and preserves bit-exact unpruned rows" {
    const t = std.testing;
    const cfg = SwiftPruneConfig.parseFromRaw("1", "0.85", "3", "2", "16", "0");
    // Row 0 (confident): top-3 weights = 0.50 + 0.25 + 0.15 = 0.90 >= 0.85 * 1.00 -> singletons at k=3,4,5 all pruned.
    // Row 1 (flat/uncertain): top-3 weights = 0.22 + 0.20 + 0.18 = 0.60 < 0.85 -> keeps k=3 (0.16 -> 0.76 < 0.85)
    //   and k=4 (0.14 -> 0.90 >= 0.85), then prunes k=5 (0.10)!
    // Row 2 (all tail experts shared with row 2/3 -> nothing pruned -> bit-for-bit identical weights!).
    const idx_in = [_]u32{
        1,  2,  3,  4,  5,  6,
        11, 12, 13, 14, 15, 16,
        21, 22, 23, 24, 25, 26,
        31, 32, 33, 24, 25, 26,
    };
    const wts_in = [_]f32{
        0.50, 0.25, 0.15, 0.05, 0.03, 0.02,
        0.22, 0.20, 0.18, 0.16, 0.14, 0.10,
        0.30, 0.20, 0.15, 0.15, 0.10, 0.10,
        0.30, 0.20, 0.15, 0.15, 0.10, 0.10,
    };
    var idx_out: [24]u32 = undefined;
    var wts_out: [24]f32 = undefined;
    var loc_out: [24]u32 = undefined;
    swiftPruneCpu(cfg, 0, 4, 6, 384, &idx_in, &wts_in, null, &idx_out, &wts_out, &loc_out);

    // Row 0: k=3,4,5 pruned.
    try t.expectEqualSlices(u32, &.{ 1, 2, 3, SWIFT_PRUNED_SLOT, SWIFT_PRUNED_SLOT, SWIFT_PRUNED_SLOT }, idx_out[0..6]);
    // Row 1: k=3,4 kept by 0.85 weight floor; only k=5 pruned.
    try t.expectEqualSlices(u32, &.{ 11, 12, 13, 14, 15, SWIFT_PRUNED_SLOT }, idx_out[6..12]);
    try t.expectApproxEqAbs(@as(f32, 1.0), wts_out[6] + wts_out[7] + wts_out[8] + wts_out[9] + wts_out[10], 1e-6);
    try t.expectEqual(@as(f32, 0.0), wts_out[11]);
    // Row 2 & 3: all tail slots shared -> zero pruned -> exact bit-for-bit original weights.
    try t.expectEqualSlices(u32, idx_in[12..24], idx_out[12..24]);
    try t.expectEqualSlices(f32, wts_in[12..24], wts_out[12..24]);
}

test "dsv41 swift-prune: TP2 rank 0 and rank 1 agree identically on global pruning and weights" {
    const t = std.testing;
    const cfg = SwiftPruneConfig.parseFromRaw("1", "0.80", "3", "2", "16", "0");
    // Simulate both TP2 layouts:
    // (1) Expert-sharded map: rank 0 owns [0..192), rank 1 owns [192..384) (-1 for remote experts).
    // (2) Inter-sharded resident map: both ranks own all 384 experts with different rate-group slot orders.
    var ep_map_r0: [384]i32 = undefined;
    var ep_map_r1: [384]i32 = undefined;
    var tp_map_r0: [384]i32 = undefined;
    var tp_map_r1: [384]i32 = undefined;
    for (0..384) |e| {
        ep_map_r0[e] = if (e < 192) @intCast(e) else -1;
        ep_map_r1[e] = if (e >= 192) @intCast(e - 192) else -1;
        tp_map_r0[e] = @intCast(e);
        tp_map_r1[e] = @intCast(383 - e);
    }

    // 4 verify rows spanning both [0..192) and [192..384), with cross-half shared experts (50, 250).
    const idx_in = [_]u32{
        10,  200, 50,  15,  250, 300,
        210, 20,  250, 310, 50,  320,
        30,  220, 40,  120, 260, 270,
        230, 45,  240, 130, 140, 250,
    };
    const wts_in = [_]f32{
        0.80, 0.60, 0.50, 0.25, 0.20, 0.15,
        0.75, 0.65, 0.45, 0.25, 0.25, 0.15,
        0.55, 0.50, 0.45, 0.40, 0.35, 0.25,
        0.85, 0.60, 0.45, 0.25, 0.20, 0.15,
    };

    var ep_idx0: [24]u32 = undefined;
    var ep_wts0: [24]f32 = undefined;
    var ep_loc0: [24]u32 = undefined;
    var ep_idx1: [24]u32 = undefined;
    var ep_wts1: [24]f32 = undefined;
    var ep_loc1: [24]u32 = undefined;
    swiftPruneCpu(cfg, 10, 4, 6, 384, &idx_in, &wts_in, &ep_map_r0, &ep_idx0, &ep_wts0, &ep_loc0);
    swiftPruneCpu(cfg, 10, 4, 6, 384, &idx_in, &wts_in, &ep_map_r1, &ep_idx1, &ep_wts1, &ep_loc1);

    // Global pruned IDs and renormalized weights MUST be bit-for-bit identical across TP2 ranks!
    try t.expectEqualSlices(u32, &ep_idx0, &ep_idx1);
    try t.expectEqualSlices(f32, &ep_wts0, &ep_wts1);
    // Pruned slots map to SWIFT_PRUNED_SLOT on BOTH ranks; kept slots map to exactly one rank in EP mode.
    for (0..24) |i| {
        if (ep_idx0[i] == SWIFT_PRUNED_SLOT) {
            try t.expectEqual(SWIFT_PRUNED_SLOT, ep_loc0[i]);
            try t.expectEqual(SWIFT_PRUNED_SLOT, ep_loc1[i]);
        } else {
            const on_r0 = ep_loc0[i] != SWIFT_PRUNED_SLOT;
            const on_r1 = ep_loc1[i] != SWIFT_PRUNED_SLOT;
            try t.expect(on_r0 != on_r1);
        }
    }

    var tp_idx0: [24]u32 = undefined;
    var tp_wts0: [24]f32 = undefined;
    var tp_loc0: [24]u32 = undefined;
    var tp_idx1: [24]u32 = undefined;
    var tp_wts1: [24]f32 = undefined;
    var tp_loc1: [24]u32 = undefined;
    swiftPruneCpu(cfg, 10, 4, 6, 384, &idx_in, &wts_in, &tp_map_r0, &tp_idx0, &tp_wts0, &tp_loc0);
    swiftPruneCpu(cfg, 10, 4, 6, 384, &idx_in, &wts_in, &tp_map_r1, &tp_idx1, &tp_wts1, &tp_loc1);
    try t.expectEqualSlices(u32, &tp_idx0, &tp_idx1);
    try t.expectEqualSlices(f32, &tp_wts0, &tp_wts1);
    for (0..24) |i| {
        if (tp_idx0[i] == SWIFT_PRUNED_SLOT) {
            try t.expectEqual(SWIFT_PRUNED_SLOT, tp_loc0[i]);
            try t.expectEqual(SWIFT_PRUNED_SLOT, tp_loc1[i]);
        } else {
            try t.expectEqual(tp_idx0[i], tp_loc0[i]);
            try t.expectEqual(383 - tp_idx0[i], tp_loc1[i]);
        }
    }
}
