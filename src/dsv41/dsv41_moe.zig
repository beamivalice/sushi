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
const projection = @import("dsv41_projection.zig");
const catalog = @import("../metallib_catalog.zig");
const metal_def = @import("../metal_def.zig");
const io_util = @import("../io_util.zig");
const expectError = @import("../test_expect.zig").expectError;
const expert_io = @import("../expert_io.zig");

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

var gate_nax_ready_cache: std.atomic.Value(u8) = .init(0);
var engram_abl_ready_cache: [3][3]std.atomic.Value(u8) = @splat(@splat(.init(0)));
var engram_pack_ready_cache: [3][3][2]std.atomic.Value(u8) = @splat(@splat(@splat(.init(0))));

fn gateNaxMetallibReady() bool {
    const cached = gate_nax_ready_cache.load(.acquire);
    if (cached != 0) return cached == 2;
    var r: catalog.Resolved = undefined;
    const ok = catalog.resolve(
        "dsv41_gate_logits_nax",
        &.{ .{ .name = "x", .dtype = .bfloat16 }, .{ .name = "w", .dtype = .bfloat16 } },
        &.{.float32},
        &.{},
        &r,
    );
    gate_nax_ready_cache.store(if (ok) 2 else 1, .release);
    return ok;
}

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

pub const EngramShard = struct {
    rank: usize,
    size: usize,
    sim: bool = false,
    /// The Engram rows handed in are this rank's own shard (`L / size` rows of the shard's span, in span order), not
    /// the whole span's. A caller that cannot shard then has no rows to apply and gets `error.EngramShard`.
    rows_local: bool = false,
};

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
    engram_shard: ?EngramShard = null,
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
        const use_gate_nax = rows > gate_rows and kernels.gateNaxOn() and kernels.gateLogitsNaxFits(h, ly.gate_w) and (!mlx.engine.isStream(sc.s) or gateNaxMetallibReady());
        const logits = if (rows <= gate_rows and c.dim % 8 == 0)
            try kernels.gateLogits(sc, h, ly.gate_w)
        else if (use_gate_nax)
            try kernels.gateLogitsNax(sc, h, ly.gate_w)
        else
            try gateLogitsWide(sc, h, ly.gate_w);
        // `--expert-cache-bias auto`: real decode-width picks feed the per-layer gap calibrator in score space.
        if (rows <= 16 and img.ctx == null and li < c.layers and plan_api.session.mode != .dry) switch (ctx.experts.*) {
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
    if (rows <= 16 and img.ctx == null and li < c.layers and plan_api.session.mode != .dry) switch (ctx.experts.*) {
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

/// Router score transform matching `dsv41_seg_ffn_in` (`sqrt(softplus(x))`), safe for any finite f32.
fn sqrtSoftplus(x: f32) f32 {
    if (std.math.isNan(x) or x == std.math.inf(f32)) return x;
    return @sqrt(@max(x, 0) + std.math.log1p(@exp(-@abs(x))));
}

/// Feeds decode-width router scores (`sqrt(softplus(z)) + bias`, the native space where `cache_bias` is added) to
/// `Hook.gap_sample`. Converts raw logits and adds `bias_arr` on the host when available so `router` and `segFfnIn`
/// produce identical score-space gaps across Cooler and MLX.
fn sampleRouterGaps(allocator: std.mem.Allocator, hk: w_mod.Experts.Hook, li: usize, arr: A, bias_arr: A, experts: usize, is_scores: bool) void {
    if (plan_api.session.mode == .dry) return;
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
pub fn segFfnIn(sc: *Scope, ctx: MoeCtx, li: usize, x_attn: A, a: A, expanded: bool, sa: qat_mod.Split, bos: BosBias, spec_on: bool) !SegFfnIn {
    const c = ctx.cfg;
    const ly = &ctx.layers[li];
    const rows = dim(x_attn, 0);
    const K = ly.top_k;
    var bias = pickBias(ly, bos.kind, false);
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
    // --expert-cache-bias auto: the fused kernel already wrote router scores (`sqrt(softplus(z))`); sample
    // them (throttled per layer by the engine) so plain decode calibrates without unfusing anything.
    // Skip `.mixed` batches here because `segFfnIn` uses a single 1D bias vector across all rows.
    if (li < c.layers and plan_api.session.mode != .dry and sfi.scores.ctx != null and !needsRowBias(ly, bos.kind)) switch (ctx.experts.*) {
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

fn sharedNaxOff(rows: exl3.project_rows.Mode) bool {
    return rows.exact and !rows.wide and !exl3.kernels.gemmNaxOn();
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
    shared_rides += 1;
    return try sc.keep(y);
}

fn prefillWithShared(sc: *Scope, sl: SharedLayer, limit: c_int, rb: *const exl3.Ragged, x: A, flat: A, scores: A, k: c_int, early: ?*exl3.rate_groups.EarlyPlanes) !?A {
    const se = w_mod.sharedBank(sl.ly) orelse return null;
    const out_dt: mlx.mlx_dtype = if (sl.act == .bfloat16) .bfloat16 else .float32;
    const y = try exl3.rate_groups.moePrefillSharedFusedEarlyTo(sc.s, x, rb, flat, scores, k, limit, se, early, out_dt) orelse return null;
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
            const epi: exl3.rate_groups.StreamExpand = .{ .x = e.x, .post = e.post, .comb = e.comb, .fp32 = kernels.hcExpandIsFp32() };
            const y = try sc.keep(try exl3.rate_groups.moeDecodeClampedWith(sc.s, x, rb, flat, scores, k, .float32, sy, null, limit, .{ .expand = epi }));
            return sc.reshape(y, mlx.getShape(e.x));
        }
        return sc.reshape(try sc.keep(try exl3.rate_groups.moeDecodeClamped(sc.s, x, rb, flat, scores, k, .float32, sy, null, limit)), &.{ ci(L), ci(dim(x, 1)) });
    }
    if (shared == .layer) {
        if (try prefillWithShared(sc, shared.layer, limit, rb, x, flat, scores, k, early)) |y| return y;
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
            const out_dt: mlx.mlx_dtype = if (shared.layer.act == .bfloat16) .bfloat16 else .float32;
            if (try exl3.rate_groups.moePrefillSharedFusedStagedTo(sc.s, x, flat, scores, k, limit, se, stages, out_dt)) |y| return try sc.keep(y);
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
    return !tp.on() and (!w_mod.sharedLora(&ctx.layers[li]) or (!sh.spec_on and !kernels.hcExpandIsFp32())) and ctx.fused and mlx.streamIsGpu(ctx.s) and resident_or_dspark and sh.img.ctx == null and ctx.cfg.expert_dec != null and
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
        const resident_engine = mlx.engine.isStream(ctx.s) and resident;
        if (early and !resident_engine) try w_mod.submitWith(r.idx, ride);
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
            if (early and !resident_engine) try w_mod.submit(sa);
            if (pf) |p| try p.mark(.shared, &.{sa});
        }
        const host0 = if (pf != null and hk.host_ns != null) hk.host_ns.?(hk.ctx) else 0;
        const out = try sc.astype(try hk.apply(hk.ctx, sc, li, h, r.idx, r.wts, r.logits, r.local, sy), ctx.act);
        if (pf) |p| {
            try p.mark(.routed, &.{out});
            if (hk.host_ns) |f| p.hostShare(f(hk.ctx) - host0);
        }
        // Under TP the collective that follows commits this pass with its RDMA signal: a submit here only adds an empty one.
        const collective_commits = tp.on() and pipeOn(ctx, dim(h, 0));
        if (!early and !collective_commits and !(mlx.engine.isStream(ctx.s) and residentLayer(ctx, li) and !ctx.sync_layers and dim(h, 0) <= JOINED_NARROW_ROWS)) {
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

/// Experiment switches, all off by default (unset, or a value out of range, keeps today's behaviour), read once on first
/// use; `announceKnobs` logs the ones set at load.
/// - `SUSHI_DSV41_SPECGATE_DEEP=0`: `SpecGate` never enters its deepest tier (`D = 4`, `K = 2`): the ultra-hot state runs the
///   warm tier (`D = 3`, `K = 1`) instead.
/// - `SUSHI_DSV41_DEMAND_SPLIT_MB=<n>` (`0` = off, `1..64`): a demand fill's lone plain read longer than `n` MiB is cut into
///   page-multiple pieces of at most `n` MiB (`expert_io.FillPlan.initDemand`), so the pool's workers share it.
/// - `SUSHI_DSV41_REDO_OFF=1`: a settle whose queued chain missed some picks runs the whole chain again instead of
///   recomputing only the picks that moved (`stqRoutedRedo`).
pub const demand_split_mb_max: u32 = 64;

pub const Knobs = struct {
    specgate_deep: bool = true,
    demand_split_mb: u32 = 0,
    redo_off: bool = false,
};

var knobs_cached: ?Knobs = null;

pub fn knobs() Knobs {
    if (knobs_cached) |k| return k;
    const k: Knobs = .{
        .specgate_deep = envZeroOne("SUSHI_DSV41_SPECGATE_DEEP", true),
        .demand_split_mb = envMbRange("SUSHI_DSV41_DEMAND_SPLIT_MB"),
        .redo_off = envZeroOne("SUSHI_DSV41_REDO_OFF", false),
    };
    expert_io.setDemandSplitBytes(@as(u64, k.demand_split_mb) << 20);
    knobs_cached = k;
    return k;
}

pub fn announceKnobs() void {
    const k = knobs();
    if (!k.specgate_deep or k.demand_split_mb != 0 or k.redo_off) {
        log.info("dsv41 knobs: specgate_deep={d} demand_split_mb={d} redo_off={d}\n", .{ @intFromBool(k.specgate_deep), k.demand_split_mb, @intFromBool(k.redo_off) });
    }
}

fn envZeroOne(name: [:0]const u8, default: bool) bool {
    const raw = std.c.getenv(name) orelse return default;
    const sl = std.mem.span(raw);
    if (std.mem.eql(u8, sl, "0")) return false;
    if (std.mem.eql(u8, sl, "1")) return true;
    return default;
}

fn envMbRange(name: [:0]const u8) u32 {
    const raw = std.c.getenv(name) orelse return 0;
    const sl = std.mem.span(raw);
    if (sl.len == 0) return 0;
    const n = std.fmt.parseInt(u32, sl, 10) catch return 0;
    if (n > demand_split_mb_max) {
        log.warn("{s}={s} is above {d}: ignored\n", .{ std.mem.span(name), sl, demand_split_mb_max });
        return 0;
    }
    return n;
}

pub const SpecGate = struct {
    pub const window_len: u8 = 10;
    pub const cooldown_init: u8 = 8;
    pub const cooldown_max: u8 = 32;
    pub const resident_reset_run: u8 = 4;
    pub const max_spec_depth: usize = 4;
    pub const warm_spec_depth: usize = 3;
    pub const warm_min_samples: u8 = 4;
    pub const deep_streak_min: u8 = 8;
    pub const deep_cb_stride: usize = 2;
    pub const ema_window: u8 = 16;
    pub const ema_scale: u16 = 16384;
    /// ~20.0% miss rate (`3277 / 16384 = 20.001%`): upper bound for `D = 3, K = 1`.
    pub const warm_miss_max_q14: u16 = 3277;
    /// ~4.0% miss rate (`655 / 16384 = 3.998%`): strict upper bound for `D = 4, K = 2`.
    pub const hot_miss_max_q14: u16 = 655;
    /// Short-term burst guards: `>= 3` misses in last `<= 10` layers or `>= 2` back-to-back misses drop to `D = 1`.
    pub const burst_window_misses: u8 = 3;
    pub const burst_miss_streak: u8 = 2;

    /// Bitmask of the last `window_n` settled speculative layers (bit 0 = newest; 1 = miss/rollback, 0 = hit).
    window: u16 = 0,
    window_n: u8 = 0,
    /// Total rollbacks observed in this forward.
    rollbacks: u32 = 0,
    /// Total speculative hits settled in this forward.
    settled_hits: u32 = 0,
    /// Streamed layers still to skip before probing speculation again (`0` = active).
    cooldown: u8 = 0,
    /// Next cooldown length if a probe misses (`cooldown_init`, doubling up to `cooldown_max`).
    next_cooldown: u8 = cooldown_init,
    /// True after a cooldown expires until the single probe layer settles.
    probing: bool = false,
    /// Consecutive resident layers observed while cooled down.
    resident_run: u8 = 0,
    /// Consecutive speculative hits since cold start or the last miss (carried across forwards via `SpecHistory`).
    hit_streak: u8 = 0,
    /// Consecutive speculative misses in this forward (triggers burst drop to `D = 1` at `burst_miss_streak`).
    miss_streak: u8 = 0,
    /// Expanding-mean (`samples < ema_window`) -> EMA (`alpha = 1 / ema_window`) layer-miss rate in `0..ema_scale`.
    miss_ema: u16 = 0,
    /// Settled layer sample count capped at `ema_window` (`0..ema_window`).
    samples: u8 = 0,

    fn updateEma(self: *SpecGate, is_miss: bool) void {
        if (self.samples < ema_window) self.samples += 1;
        const denom: u32 = self.samples;
        const cur: u32 = self.miss_ema;
        if (is_miss) {
            const diff: u32 = @as(u32, ema_scale) - cur;
            if (diff > 0) {
                const step: u32 = @max(@as(u32, 1), (diff + denom / 2) / denom);
                self.miss_ema = @intCast(@min(@as(u32, ema_scale), cur + step));
            }
        } else if (cur > 0) {
            const step: u32 = @max(@as(u32, 1), (cur + denom / 2) / denom);
            self.miss_ema = @intCast(cur -| step);
        }
    }

    /// Pure query (side-effect-free): whether the current streamed layer may queue speculatively.
    pub fn canSpec(self: *const SpecGate, limit: usize) bool {
        if (plan_api.session.mode == .dry) return true;
        if (limit == 0) return false;
        if (limit == std.math.maxInt(u32) or limit == std.math.maxInt(usize)) return true;
        return self.cooldown == 0;
    }

    /// Adaptive speculative pipeline depth (`1`, `3`, or `max_spec_depth = 4`):
    /// - `.dry` mode always returns `max_spec_depth` (`4`) so D97 static-bill planning measures the exact peak.
    /// - Cold start (`samples < 4`), cooldown/probe, burst misses, or high miss rate (`> 20%`): `1` (`K = 1`).
    /// - Warm streamed regime (`<= 20%` EMA, including soft decay after an isolated miss): `3` (`K = 1`).
    /// - Ultra-hot near-0-miss regime (`< 4%` EMA and `hit_streak >= 8`): `4` (`K = 2`).
    pub fn targetDepth(self: *const SpecGate) usize {
        if (plan_api.session.mode == .dry) return max_spec_depth;
        if (self.cooldown > 0 or self.probing) return 1;
        if (self.samples < warm_min_samples) return 1;
        if (self.miss_streak >= burst_miss_streak) return 1;
        if (@popCount(self.window) >= burst_window_misses) return 1;
        if (self.miss_ema > warm_miss_max_q14) return 1;
        if (self.miss_ema < hot_miss_max_q14 and self.hit_streak >= deep_streak_min and knobs().specgate_deep) return max_spec_depth;
        return warm_spec_depth;
    }

    /// Multi-layer CB coalescing stride `K` (`1` or `deep_cb_stride = 2`) for streamed speculative layers.
    /// Coalescing `K` layers per CB requires `eff >= 2 * K` ring slots so a complete subsequent `K`-layer CB is
    /// submitted and flying on the GPU before settling the oldest entry of the prior CB (avoiding GPU queue drains).
    pub fn cbStride(self: *const SpecGate, max_depth: usize) usize {
        const eff = @min(self.targetDepth(), max_depth);
        return if (eff >= 2 * deep_cb_stride) deep_cb_stride else 1;
    }

    /// Records a settled speculative layer that kept its queued output (no rollback).
    pub fn noteHit(self: *SpecGate) void {
        self.resident_run = 0;
        self.settled_hits +|= 1;
        self.hit_streak +|= 1;
        self.miss_streak = 0;
        self.updateEma(false);
        if (self.probing) {
            self.probing = false;
            self.next_cooldown = cooldown_init;
            self.window = 0;
            self.window_n = 1;
            return;
        }
        const mask: u16 = (@as(u16, 1) << window_len) - 1;
        self.window = (self.window << 1) & mask;
        if (self.window_n < window_len) self.window_n += 1;
    }

    /// Records a settled speculative layer that missed the cache map and required an exact settle/rebuild.
    pub fn noteMiss(self: *SpecGate, limit: usize) void {
        self.rollbacks +|= 1;
        self.resident_run = 0;
        self.hit_streak = 0;
        self.miss_streak +|= 1;
        self.updateEma(true);
        if (plan_api.session.mode == .dry or limit == std.math.maxInt(u32) or limit == std.math.maxInt(usize)) return;
        if (limit == 0) {
            self.cooldown = cooldown_max;
            return;
        }
        if (self.probing) {
            self.probing = false;
            self.cooldown = self.next_cooldown;
            self.next_cooldown = @min(cooldown_max, self.next_cooldown *| 2);
            return;
        }
        const mask: u16 = (@as(u16, 1) << window_len) - 1;
        self.window = ((self.window << 1) | 1) & mask;
        if (self.window_n < window_len) self.window_n += 1;
        const miss_cap: u8 = @intCast(@min(@as(usize, window_len), limit + 2));
        if (self.rollbacks >= limit and @popCount(self.window) >= miss_cap) {
            self.cooldown = self.next_cooldown;
            self.next_cooldown = @min(cooldown_max, self.next_cooldown *| 2);
            const win_rate: u16 = @intCast((@as(u32, @popCount(self.window)) * ema_scale) / @max(@as(u32, self.window_n), 1));
            if (win_rate > self.miss_ema) self.miss_ema = win_rate;
        }
    }

    /// Advances cooldown by one skipped streamed layer; arms a single-layer probe when cooldown reaches zero.
    pub fn noteSkipped(self: *SpecGate) void {
        if (self.cooldown > 0) {
            self.cooldown -= 1;
            if (self.cooldown == 0) self.probing = true;
        }
    }

    /// Records a resident layer (`residentLayer == true`): crossing a resident band (`>= resident_reset_run` layers)
    /// clears stale prelude cooldown so the next streamed band (e.g. coda) gets a fresh recovery probe.
    pub fn noteResident(self: *SpecGate) void {
        if (self.cooldown > 0) {
            self.resident_run +|= 1;
            if (self.resident_run >= resident_reset_run) {
                self.cooldown = 0;
                self.probing = true;
                self.next_cooldown = cooldown_init;
                self.resident_run = 0;
            }
        }
    }
};

/// Cross-forward speculative routing history persisted on `Model` (streamed loads only; zero GPU memory).
/// Seeds each forward's `SpecGate` with the smoothed layer-miss regime (`miss_ema`, `samples`, `hit_streak`) while
/// keeping per-forward `rollbacks = 0`, `cooldown = 0`, `probing = false`, `window = 0`, and `miss_streak = 0` so
/// steady-state forwards start immediately at `D = 3` or `D = 4` on Layer 0 and cold prompt shifts recover cleanly.
pub const SpecHistory = struct {
    miss_ema: u16 = 0,
    samples: u8 = 0,
    hit_streak: u8 = 0,

    pub fn seed(self: SpecHistory) SpecGate {
        return .{
            .miss_ema = self.miss_ema,
            .samples = self.samples,
            .hit_streak = self.hit_streak,
        };
    }

    pub fn record(self: *SpecHistory, sg: *const SpecGate) void {
        if (plan_api.session.mode == .dry) return;
        if (sg.settled_hits == 0 and sg.rollbacks == 0) return;
        self.miss_ema = sg.miss_ema;
        self.samples = sg.samples;
        self.hit_streak = sg.hit_streak;
    }

    pub fn reset(self: *SpecHistory) void {
        self.* = .{};
    }
};

/// Whether a speculative streamed layer rides the open multi-layer CB instead of committing its own CB.
/// Only active on Cooler (`on_engine`) when `cb_stride > 1`, not the last layer of the `K`-layer batch,
/// and the immediately following layer is also eligible to continue speculation without a drain boundary.
pub fn shouldRideSpecCB(on_engine: bool, cb_stride: usize, batch_pos: usize, next_can_spec: bool) bool {
    return on_engine and cb_stride > 1 and (batch_pos + 1) < cb_stride and next_can_spec;
}

/// Fixed-capacity FIFO ring (`SpecGate.max_spec_depth`) of in-flight speculative layers with LIFO rollback
/// (`popBack`), fixed `State.spec_undo` slot-0 arbitration, and multi-layer CB batch tracking.
pub fn SpecRing(comptime Entry: type) type {
    return struct {
        const Self = @This();
        pub const cap: usize = SpecGate.max_spec_depth;

        entries: [cap]Entry = undefined,
        head: usize = 0,
        len: usize = 0,
        /// True while some live entry in `entries` currently owns `State.spec_undo` (fixed slot 0).
        fixed_undo_busy: bool = false,
        /// Count of consecutive speculative layers currently riding the open CB (`0..cb_stride-1`).
        cb_batch_pos: usize = 0,

        pub fn isEmpty(self: *const Self) bool {
            return self.len == 0;
        }

        pub fn front(self: *Self) ?*Entry {
            if (self.len == 0) return null;
            return &self.entries[self.head];
        }

        pub fn frontConst(self: *const Self) ?*const Entry {
            if (self.len == 0) return null;
            return &self.entries[self.head];
        }

        pub fn back(self: *Self) ?*Entry {
            if (self.len == 0) return null;
            return &self.entries[(self.head + self.len - 1) % cap];
        }

        pub fn backConst(self: *const Self) ?*const Entry {
            if (self.len == 0) return null;
            return &self.entries[(self.head + self.len - 1) % cap];
        }

        pub fn atConst(self: *const Self, idx: usize) *const Entry {
            std.debug.assert(idx < self.len);
            return &self.entries[(self.head + idx) % cap];
        }

        /// Reserves fixed `State.spec_undo` slot 0 if free; returns true iff caller owns slot 0.
        pub fn acquireFixedUndo(self: *Self) bool {
            if (self.fixed_undo_busy) return false;
            self.fixed_undo_busy = true;
            return true;
        }

        /// Releases fixed `State.spec_undo` slot 0 when `used` is true.
        pub fn releaseFixedUndo(self: *Self, used: bool) void {
            if (used) self.fixed_undo_busy = false;
        }

        pub fn push(self: *Self, entry: Entry) void {
            std.debug.assert(self.len < cap);
            self.entries[(self.head + self.len) % cap] = entry;
            self.len += 1;
        }

        pub fn popFront(self: *Self) ?Entry {
            if (self.len == 0) return null;
            const e = self.entries[self.head];
            self.head = (self.head + 1) % cap;
            self.len -= 1;
            if (e.uses_fixed_undo) self.fixed_undo_busy = false;
            if (self.len == 0) self.cb_batch_pos = 0;
            return e;
        }

        pub fn popBack(self: *Self) ?Entry {
            if (self.len == 0) return null;
            self.len -= 1;
            const e = self.entries[(self.head + self.len) % cap];
            if (e.uses_fixed_undo) self.fixed_undo_busy = false;
            if (self.len == 0) self.cb_batch_pos = 0;
            return e;
        }

        /// Drops the `Undo` held by `front()` once it becomes the oldest live entry (nothing earlier can roll it back).
        pub fn dropFrontUndo(self: *Self) void {
            const e = self.front() orelse return;
            if (e.uses_fixed_undo) {
                self.fixed_undo_busy = false;
                e.uses_fixed_undo = false;
            }
            e.dropUndo();
        }

        /// Marks every live entry's `idx` as submitted once the open CB commits, resetting `cb_batch_pos`.
        pub fn markAllSubmitted(self: *Self) void {
            for (0..self.len) |i| {
                self.entries[(self.head + i) % cap].idx_submitted = true;
            }
            self.cb_batch_pos = 0;
        }

        pub fn deinit(self: *Self) void {
            while (self.popBack()) |entry| {
                var e = entry;
                e.deinit();
            }
            self.head = 0;
            self.len = 0;
            self.fixed_undo_busy = false;
            self.cb_batch_pos = 0;
        }
    };
}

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

/// Packed Engram shard kernel (plain): computes per-(row, copy) f32 gates in bit-exact
/// `ENGRAM_SOURCE` reduction order and packs `[value[D], gate[HC] as f32 bits]` into one contiguous
/// `[L_local, P_COLS]` `KT` tensor (`4x` smaller RDMA gather than `[L_local, HC, D]`).
pub const ENGRAM_PACK_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint t = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int TG = int(threads_per_threadgroup.x), j = int(threadgroup_position_in_grid.y), l = int(threadgroup_position_in_grid.z);
    \\const int HC = qk_shape[0], D = qk_shape[1];
    \\const int W = (sizeof(KT) == 2) ? 2 : 1;
    \\const int raw_cols = D + W * HC;
    \\const int P_COLS = ((D & 3) == 0) ? ((raw_cols + 3) & ~3) : raw_cols;
    \\const size_t xo = (size_t(l) * HC + j) * D;
    \\const size_t ko = size_t(l) * (HC + 1) * D + size_t(j) * D;
    \\const size_t vo = size_t(l) * (HC + 1) * D + size_t(HC) * D;
    \\const size_t po = size_t(l) * size_t(P_COLS);
    \\threadgroup float part[3][32];
    \\float sh = 0.0f, sk = 0.0f, sd = 0.0f;
    \\const int blocks = D / (TG * 4), extra = D - blocks * TG * 4;
    \\for (int b = 0; b <= blocks; ++b) {
    \\  const int c0 = b * TG * 4 + int(t) * 4;
    \\  const int n = b < blocks ? 4 : metal::clamp(extra - int(t) * 4, 0, 4);
    \\  if (n == 4 && (D & 3) == 0) {
    \\    const metal::vec<OT, 4> xv = dsv41_ld4(x + xo + c0);
    \\    const metal::vec<KT, 4> kv4 = dsv41_ld4(kv + ko + c0);
    \\    const float4 qv = dsv41_ld4(qk + size_t(j) * D + c0);
    \\    if (j == 0) {
    \\      *(device metal::vec<KT, 4>*)(out + po + c0) = dsv41_ld4(kv + vo + c0);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 4; ++i) {
    \\      const float hv = float(xv[i]), kk = float(kv4[i]);
    \\      const float h2 = hv * hv, k2 = kk * kk, hq = hv * qv[i];
    \\      const float p = hq * kk;
    \\      sh = h2 + sh;
    \\      sk = k2 + sk;
    \\      sd = p + sd;
    \\    }
    \\  } else {
    \\    for (int i = 0; i < n; ++i) {
    \\      const float hv = float(x[xo + c0 + i]), kk = float(kv[ko + c0 + i]);
    \\      if (j == 0) out[po + c0 + i] = kv[vo + c0 + i];
    \\      const float h2 = hv * hv, k2 = kk * kk, hq = hv * qk[size_t(j) * D + c0 + i];
    \\      const float p = hq * kk;
    \\      sh = h2 + sh;
    \\      sk = k2 + sk;
    \\      sd = p + sd;
    \\    }
    \\  }
    \\}
    \\if (TG > 1) {
    \\  sh = metal::simd_sum(sh);
    \\  sk = metal::simd_sum(sk);
    \\  sd = metal::simd_sum(sd);
    \\}
    \\if (TG > 32) {
    \\  if (lane == 0u) { part[0][sg] = sh; part[1][sg] = sk; part[2][sg] = sd; }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  const bool own = int(t) < TG / 32;
    \\  sh = metal::simd_sum(own ? part[0][t] : 0.0f);
    \\  sk = metal::simd_sum(own ? part[1][t] : 0.0f);
    \\  sd = metal::simd_sum(own ? part[2][t] : 0.0f);
    \\}
    \\if (t == 0u) {
    \\  const float mh = sh * cst[0], mk = sk * cst[0];
    \\  const float eh = mh + cst[1], ek = mk + cst[1];
    \\  const float rh = metal::precise::rsqrt(eh), rk = metal::precise::rsqrt(ek);
    \\  const float rr = rh * rk;
    \\  const float d1 = sd * rr;
    \\  const float dot = d1 * cst[2];
    \\  const float ad = metal::abs(dot);
    \\  const float mg = metal::precise::sqrt(metal::isnan(ad) || ad > 1e-6f ? ad : 1e-6f);
    \\  const float s = dot < 0.0f ? -mg : mg;
    \\  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(s)));
    \\  const float g = s < 0.0f ? y : 1.0f - y;
    \\  if constexpr (sizeof(KT) == 2) {
    \\    const uint bits = as_type<uint>(g);
    \\    device ushort* dst = (device ushort*)(out + po + D) + size_t(j) * 2u;
    \\    dst[0] = ushort(bits & 0xFFFFu);
    \\    dst[1] = ushort(bits >> 16u);
    \\  } else {
    \\    out[po + D + j] = KT(g);
    \\  }
    \\  if (j == 0) {
    \\    for (int p = raw_cols; p < P_COLS; ++p) out[po + p] = KT(0);
    \\  }
    \\}
;

/// Packed Engram shard kernel (ablated): bit-exact with `ENGRAM_ABL_SOURCE`, packing
/// `[raw_value[D], gate[HC], dot(raw_value, dir) * strength]` so projection stays in f32 without rounding.
pub const ENGRAM_PACK_ABL_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint t = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int TG = int(threads_per_threadgroup.x), j = int(threadgroup_position_in_grid.y), l = int(threadgroup_position_in_grid.z);
    \\const int HC = qk_shape[0], D = qk_shape[1];
    \\const int W = (sizeof(KT) == 2) ? 2 : 1;
    \\const int raw_cols = D + W * (HC + 1);
    \\const int P_COLS = ((D & 3) == 0) ? ((raw_cols + 3) & ~3) : raw_cols;
    \\const size_t xo = (size_t(l) * HC + j) * D;
    \\const size_t ko = size_t(l) * (HC + 1) * D + size_t(j) * D;
    \\const size_t vo = size_t(l) * (HC + 1) * D + size_t(HC) * D;
    \\const size_t po = size_t(l) * size_t(P_COLS);
    \\threadgroup float part[4][32];
    \\float sh = 0.0f, sk = 0.0f, sd = 0.0f, sv = 0.0f;
    \\const int blocks = D / (TG * 4), extra = D - blocks * TG * 4;
    \\for (int b = 0; b <= blocks; ++b) {
    \\  const int c0 = b * TG * 4 + int(t) * 4;
    \\  const int n = b < blocks ? 4 : metal::clamp(extra - int(t) * 4, 0, 4);
    \\  if (n == 4 && (D & 3) == 0) {
    \\    const metal::vec<OT, 4> xv = dsv41_ld4(x + xo + c0);
    \\    const metal::vec<KT, 4> kv4 = dsv41_ld4(kv + ko + c0);
    \\    const float4 qv = dsv41_ld4(qk + size_t(j) * D + c0);
    \\    if (j == 0) {
    \\      const metal::vec<KT, 4> vv4 = dsv41_ld4(kv + vo + c0);
    \\      const float4 dv4 = dsv41_ld4(dir + c0);
    \\      *(device metal::vec<KT, 4>*)(out + po + c0) = vv4;
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < 4; ++i) sv = float(vv4[i]) * dv4[i] + sv;
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 4; ++i) {
    \\      const float hv = float(xv[i]), kk = float(kv4[i]);
    \\      sh = hv * hv + sh;
    \\      sk = kk * kk + sk;
    \\      sd = (hv * qv[i]) * kk + sd;
    \\    }
    \\  } else {
    \\    for (int i = 0; i < n; ++i) {
    \\      const float hv = float(x[xo + c0 + i]), kk = float(kv[ko + c0 + i]);
    \\      if (j == 0) {
    \\        const KT vv_raw = kv[vo + c0 + i];
    \\        out[po + c0 + i] = vv_raw;
    \\        sv = float(vv_raw) * dir[c0 + i] + sv;
    \\      }
    \\      sh = hv * hv + sh;
    \\      sk = kk * kk + sk;
    \\      sd = (hv * qk[size_t(j) * D + c0 + i]) * kk + sd;
    \\    }
    \\  }
    \\}
    \\if (TG > 1) {
    \\  sh = metal::simd_sum(sh);
    \\  sk = metal::simd_sum(sk);
    \\  sd = metal::simd_sum(sd);
    \\  if (j == 0) sv = metal::simd_sum(sv);
    \\}
    \\if (TG > 32) {
    \\  if (lane == 0u) { part[0][sg] = sh; part[1][sg] = sk; part[2][sg] = sd; part[3][sg] = sv; }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  const bool own = int(t) < TG / 32;
    \\  sh = metal::simd_sum(own ? part[0][t] : 0.0f);
    \\  sk = metal::simd_sum(own ? part[1][t] : 0.0f);
    \\  sd = metal::simd_sum(own ? part[2][t] : 0.0f);
    \\  if (j == 0) sv = metal::simd_sum(own ? part[3][t] : 0.0f);
    \\}
    \\if (t == 0u) {
    \\  const float mh = sh * cst[0], mk = sk * cst[0];
    \\  const float eh = mh + cst[1], ek = mk + cst[1];
    \\  const float rh = metal::precise::rsqrt(eh), rk = metal::precise::rsqrt(ek);
    \\  const float rr = rh * rk;
    \\  const float d1 = sd * rr;
    \\  const float dot = d1 * cst[2];
    \\  const float ad = metal::abs(dot);
    \\  const float mg = metal::precise::sqrt(metal::isnan(ad) || ad > 1e-6f ? ad : 1e-6f);
    \\  const float s = dot < 0.0f ? -mg : mg;
    \\  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(s)));
    \\  const float g = s < 0.0f ? y : 1.0f - y;
    \\  if constexpr (sizeof(KT) == 2) {
    \\    const uint bits = as_type<uint>(g);
    \\    device ushort* dst = (device ushort*)(out + po + D) + size_t(j) * 2u;
    \\    dst[0] = ushort(bits & 0xFFFFu);
    \\    dst[1] = ushort(bits >> 16u);
    \\  } else {
    \\    out[po + D + j] = KT(g);
    \\  }
    \\  if (j == 0) {
    \\    const float ds = sv * cst[3];
    \\    if constexpr (sizeof(KT) == 2) {
    \\      const uint dbits = as_type<uint>(ds);
    \\      device ushort* ddst = (device ushort*)(out + po + D) + size_t(HC) * 2u;
    \\      ddst[0] = ushort(dbits & 0xFFFFu);
    \\      ddst[1] = ushort(dbits >> 16u);
    \\    } else {
    \\      out[po + D + HC] = KT(ds);
    \\    }
    \\    for (int p = raw_cols; p < P_COLS; ++p) out[po + p] = KT(0);
    \\  }
    \\}
;

/// Local fused apply of gathered `[L, P_COLS]` packed Engram rows onto `x [L, HC, D]` (plain):
/// reads each value element once across all `HC` copies, bit-exact with `ENGRAM_SOURCE`.
pub const ENGRAM_APPLY_PACKED_SOURCE =
    \\#pragma clang fp contract(off)
    \\const int l = int(thread_position_in_grid.y);
    \\const int c0 = int(thread_position_in_grid.x) * 4;
    \\const int HC = x_shape[1], D = x_shape[2];
    \\if (c0 >= D) return;
    \\const int P_COLS = packed_shape[1];
    \\const size_t po = size_t(l) * size_t(P_COLS);
    \\const int n = metal::min(4, D - c0);
    \\if (n == 4 && (D & 3) == 0) {
    \\  const metal::vec<KT, 4> vv = dsv41_ld4(packed + po + c0);
    \\  float vf[4];
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 4; ++i) vf[i] = float(vv[i]);
    \\  for (int j = 0; j < HC; ++j) {
    \\    float g;
    \\    if constexpr (sizeof(KT) == 2) {
    \\      const size_t go = size_t(j) * 2u;
    \\      g = as_type<float>(uint(dsv41_ld_u16_at(packed + po + D, go)) | (uint(dsv41_ld_u16_at(packed + po + D, go + 1u)) << 16u));
    \\    } else {
    \\      g = float(packed[po + D + j]);
    \\    }
    \\    const size_t xo = (size_t(l) * HC + j) * D + c0;
    \\    const metal::vec<OT, 4> xv = dsv41_ld4(x + xo);
    \\    metal::vec<OT, 4> ov;
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 4; ++i) ov[i] = OT(float(xv[i]) + g * vf[i]);
    \\    *(device metal::vec<OT, 4>*)(out + xo) = ov;
    \\  }
    \\} else {
    \\  for (int j = 0; j < HC; ++j) {
    \\    float g;
    \\    if constexpr (sizeof(KT) == 2) {
    \\      const size_t go = size_t(j) * 2u;
    \\      g = as_type<float>(uint(dsv41_ld_u16_at(packed + po + D, go)) | (uint(dsv41_ld_u16_at(packed + po + D, go + 1u)) << 16u));
    \\    } else {
    \\      g = float(packed[po + D + j]);
    \\    }
    \\    const size_t xo = (size_t(l) * HC + j) * D + c0;
    \\    for (int i = 0; i < n; ++i) {
    \\      const float gv = g * float(packed[po + c0 + i]);
    \\      out[xo + i] = OT(float(x[xo + i]) + gv);
    \\    }
    \\  }
    \\}
;

/// Local fused apply of gathered `[L, P_COLS]` packed Engram rows onto `x [L, HC, D]` (ablated):
/// reconstructs `v_proj = float(v) - ds * dir` in f32 once per row-chunk across all `HC` copies, bit-exact with `ENGRAM_ABL_SOURCE`.
pub const ENGRAM_APPLY_PACKED_ABL_SOURCE =
    \\#pragma clang fp contract(off)
    \\const int l = int(thread_position_in_grid.y);
    \\const int c0 = int(thread_position_in_grid.x) * 4;
    \\const int HC = x_shape[1], D = x_shape[2];
    \\if (c0 >= D) return;
    \\const int P_COLS = packed_shape[1];
    \\const size_t po = size_t(l) * size_t(P_COLS);
    \\float ds;
    \\if constexpr (sizeof(KT) == 2) {
    \\  const size_t doff = size_t(HC) * 2u;
    \\  ds = as_type<float>(uint(dsv41_ld_u16_at(packed + po + D, doff)) | (uint(dsv41_ld_u16_at(packed + po + D, doff + 1u)) << 16u));
    \\} else {
    \\  ds = float(packed[po + D + HC]);
    \\}
    \\const int n = metal::min(4, D - c0);
    \\if (n == 4 && (D & 3) == 0) {
    \\  const metal::vec<KT, 4> vv = dsv41_ld4(packed + po + c0);
    \\  const float4 dv = dsv41_ld4(dir + c0);
    \\  float vp[4];
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 4; ++i) vp[i] = float(vv[i]) - ds * dv[i];
    \\  for (int j = 0; j < HC; ++j) {
    \\    float g;
    \\    if constexpr (sizeof(KT) == 2) {
    \\      const size_t go = size_t(j) * 2u;
    \\      g = as_type<float>(uint(dsv41_ld_u16_at(packed + po + D, go)) | (uint(dsv41_ld_u16_at(packed + po + D, go + 1u)) << 16u));
    \\    } else {
    \\      g = float(packed[po + D + j]);
    \\    }
    \\    const size_t xo = (size_t(l) * HC + j) * D + c0;
    \\    const metal::vec<OT, 4> xv = dsv41_ld4(x + xo);
    \\    metal::vec<OT, 4> ov;
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 4; ++i) ov[i] = OT(float(xv[i]) + g * vp[i]);
    \\    *(device metal::vec<OT, 4>*)(out + xo) = ov;
    \\  }
    \\} else {
    \\  for (int j = 0; j < HC; ++j) {
    \\    float g;
    \\    if constexpr (sizeof(KT) == 2) {
    \\      const size_t go = size_t(j) * 2u;
    \\      g = as_type<float>(uint(dsv41_ld_u16_at(packed + po + D, go)) | (uint(dsv41_ld_u16_at(packed + po + D, go + 1u)) << 16u));
    \\    } else {
    \\      g = float(packed[po + D + j]);
    \\    }
    \\    const size_t xo = (size_t(l) * HC + j) * D + c0;
    \\    for (int i = 0; i < n; ++i) {
    \\      const float vp = float(packed[po + c0 + i]) - ds * dir[c0 + i];
    \\      out[xo + i] = OT(float(x[xo + i]) + g * vp);
    \\    }
    \\  }
    \\}
;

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
    return !mlx.engine.isStream(sc.s) or engramPackMetallibReady(x_dt, kv_dt, ablated);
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
    var last: std.Io.Timestamp = undefined;

    fn on() bool {
        return io_util.diagEnvOnCached(&env, "SUSHI_DSV41_ENGRAM_DIAG") and plan_api.session.mode != .dry;
    }

    fn begin() void {
        if (on()) last = std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .boot);
    }

    fn fence(label: []const u8, rows: usize, a: A) void {
        if (!on()) return;
        mlx.check(mlx.mlx_array_eval(a)) catch return;
        const io = std.Io.Threaded.global_single_threaded.io();
        const now = std.Io.Timestamp.now(io, .boot);
        const ms = @as(f64, @floatFromInt(last.durationTo(now).nanoseconds)) / 1e6;
        last = now;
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
        const abl_kernel_ok = ctx.fusedOn(sc) and a.direction.len == ctx.cfg.dim and (x_dt == .bfloat16 or x_dt == .float32) and (kv_dt == .bfloat16 or kv_dt == .float32) and (!mlx.engine.isStream(sc.s) or engramAblMetallibReady(x_dt, kv_dt));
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
    if (ctx.tap) |t| try t.input(t.ctx, e.layer, .engram_in, wkv_in);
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
    const prev_session = plan_api.session;
    defer plan_api.session = prev_session;
    plan_api.session.mode = .dry;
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
        const prev_session = plan_api.session;
        defer plan_api.session = prev_session;
        plan_api.session.mode = .dry;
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
                const ride_cb = shouldRideSpecCB(true, cb_stride, ring.cb_batch_pos, li + 1 < n_layers);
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

    // `shouldRideSpecCB`: rides only on Cooler, stride > 1, before batch end, and when next layer can spec.
    try t.expect(shouldRideSpecCB(true, 2, 0, true));
    try t.expect(!shouldRideSpecCB(true, 2, 1, true));
    try t.expect(!shouldRideSpecCB(true, 2, 0, false));
    try t.expect(!shouldRideSpecCB(true, 1, 0, true));
    try t.expect(!shouldRideSpecCB(false, 2, 0, true));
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
