//! DeepSeek-V4.1-Flash weight representations, linear/MoE primitives, hyper-connection ops,
//! shared pass state, async-eval helpers, read-site diagnostics, and weight/Engram/DSpark loaders.
//!
//! Tier-0 leaf of the `src/dsv41/` model split: imports only existing leaves (`dsv41_config`,
//! `dsv41_scope`, `dsv41_qat`, `dsv41_kernels`, `dsv41_engram`, `dsv41_source`, `dsv41_store`)
//! and shared core utilities; never imports `dsv41_mla`, `dsv41_moe`, `dsv41_model`,
//! `dsv41_forward`, `dsv41_snapshot`, `dsv41_warm`, or upper orchestration modules.
const std = @import("std");
const types = @import("dsv41_types.zig");
const mlx = @import("../tensor.zig");
const log = @import("../log.zig");
const cfg_mod = @import("dsv41_config.zig");
const sc_mod = @import("dsv41_scope.zig");
const qat_mod = @import("dsv41_qat.zig");
const kernels = @import("dsv41_kernels.zig");
const engram = @import("dsv41_engram.zig");
const engram_core = @import("../engram_types.zig");
const engram_store = @import("../engram_store_types.zig");
const status = @import("../status.zig");
const owned_mod = @import("../owned_weights.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const exl3 = @import("sushi_trellis");
const expert_usage = @import("../expert_usage.zig");
const expert_bias_math = @import("../expert_bias/math.zig");
const store_mod = @import("dsv41_store.zig");
const loop_ops = @import("../tensor/loop_ops.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");

const A = sc_mod.A;
const S = sc_mod.S;
const Scope = sc_mod.Scope;
const none = sc_mod.none;
const dim = sc_mod.dim;
const ci = sc_mod.ci;
const Config = cfg_mod.Config;
const Rows = store_mod.Rows;
const LState = store_mod.LState;
const State = store_mod.State;

/// Rows one attention span handles: the compressed rows each query gathers are its largest
/// transient (`[span, index_topk, head_dim]` in f32).
pub const SPAN = types.SPAN;

/// Rows up to which the per-row kernels (router GEMV, hyper-connection stage, Engram gate) serve; a wider chunk
/// is throughput-bound and keeps the matmul chains.
pub const NARROW_ROWS = types.NARROW_ROWS;

/// Maximum total rows in a joined decode/verify pass (`NAX_WIDE_JOINED_MAX`, 192 on M5 NAX).
pub const JOINED_NARROW_ROWS = types.JOINED_NARROW_ROWS;

/// Tests: MLX's quantized matmul rounds its f32 inputs (about 5e-4 relative), so the tight f32 bar
/// dequantizes the weights and runs a plain matmul instead.
pub const SharedState = types.WeightsSharedState;
pub const state_cell = types.weights_state_cell;
pub const shared = types.weightsShared;

pub const dequant = types.dequant;

/// One linear: a dense `[out, in]` weight, or the release's fp8 as MLX `mxfp8`: e4m3 codes four to a
/// u32 and one e8m0 scale per 32 columns of every row (the release's 32x32 block scale repeated down
/// its rows).
pub const Lin = types.Lin;

/// A trunk weight as a trellis bank: `p.trellis` `[G, in/16, out/16, n]`, G > 1 only for the grouped `wo_a`.
pub const Stq = types.Stq;

/// The embedding as MLX's affine triple, resident on the GPU, gathered by row and dequantized. `ids_a` may be lazy: the
/// gather runs on the GPU behind whatever computes it.
pub const Embed = types.Embed;

/// Routed experts of one projection stacked `[E, out, in]`, as MLX `mxfp4` (e2m1 codes eight to a u32,
/// one e8m0 per 32 columns).
pub const Bank = types.Bank;
pub const BankSet = types.BankSet;

pub fn gatherQmm(sc: *Scope, x: A, b: Bank, idx: A) !A {
    var o = mlx.mlx_array_new();
    // A dense bank (tests: the decoded twin of a trellis pack).
    if (b.s.ctx == null) return sc.res(mlx.mlx_gather_mm(&o, x, try sc.transpose(b.w, &.{ 0, 2, 1 }), none, idx, false, sc.s), &o);
    if (shared().exact_matmul or mlx.mlx_array_dtype(x) == .float32) {
        const w = try sc.transpose(try dequant(sc, b.w, b.s, 4, "mxfp4", mlx.mlx_array_dtype(x)), &.{ 0, 2, 1 });
        return sc.res(mlx.mlx_gather_mm(&o, x, w, none, idx, false, sc.s), &o);
    }
    return sc.res(mlx.mlx_gather_qmm(&o, x, b.w, b.s, none, none, idx, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(4), "mxfp4", false, sc.s), &o);
}

/// Internal tap kind tag carried downward from `dsv41_model.TapKind` without upward imports.
pub const TapId = types.TapId;

/// Type-erased tap sink bridging `dsv41_model.Tap` down into leaf modules cleanly.
pub const TapSink = types.TapSink;

/// The layer `li` and the global expert ids of the picks, for a tap to attribute each row's down-projection input.
pub const ActTap = types.ActTap;

/// `x` through the routed experts `idx` (`[L, k]`, ids of `banks`' leading axis) weighted by `wts`
/// (`[L, k]` f32): the clamped SwiGLU of each, summed over the k in f32.
pub fn routedSum(sc: *Scope, cfg: *const Config, act: mlx.mlx_dtype, x: A, banks: BankSet, idx: A, wts: A) !A {
    return routedSumTapped(sc, cfg, act, x, banks, idx, wts, null);
}

pub fn routedSumTapped(sc: *Scope, cfg: *const Config, act: mlx.mlx_dtype, x: A, banks: BankSet, idx: A, wts: A, probe: ?ActTap) !A {
    const L = dim(x, 0);
    const k = dim(idx, 1);
    const d = dim(x, 1);
    const uidx = try sc.astype(idx, .uint32);
    const xe = try sc.reshape(x, &.{ ci(L), 1, 1, ci(d) });
    const gate = try gatherQmm(sc, xe, banks.gate, uidx); // [L, k, 1, inter]
    const up = try gatherQmm(sc, xe, banks.up, uidx);
    const a = try sc.astype(try sc.mul(try clampedSwiglu(sc, gate, up, cfg.swiglu_limit), try sc.reshape(wts, &.{ ci(L), ci(k), 1, 1 })), act);
    if (probe) |p| try p.tap.callExpertAct(p.li, try sc.reshape(a, &.{ ci(L * k), ci(cfg.moe_inter) }), try sc.reshape(try sc.astype(p.ids, .int32), &.{ ci(L * k), 1 }));
    const dn = try gatherQmm(sc, a, banks.down, uidx); // [L, k, 1, d]
    return sc.sum(try sc.astype(try sc.reshape(dn, &.{ ci(L), ci(k), ci(d) }), .float32), 1, false);
}

pub fn clampedSwiglu(sc: *Scope, gate: A, up: A, limit: f32) !A {
    var g = try sc.astype(gate, .float32);
    var u = try sc.astype(up, .float32);
    if (limit > 0) {
        g = try sc.min(g, try sc.f(limit));
        u = try sc.clip(u, -limit, limit);
    }
    return sc.mul(try sc.mul(g, try sc.sigmoid(g)), u);
}

/// The stream `x` `[L, hc, dim]` that a routed sum is expanded into: `hcExpand(x, sum, post, comb)`.
pub const Expand = types.Expand;

/// Everything `SharedOp` and `stqRouted*` need to execute a layer's shared expert and optional stream expand.
pub const SharedLayer = types.SharedLayer;

/// Precomputed shared expert output paired with the stream expand to fold into the routed finish reduce.
pub const SharedExpanded = types.SharedExpanded;

/// The shared expert's `[L, dim]` output, or the layer to run it from: at decode width the routed chain takes the
/// expert into its own launches, so it is built only where that chain does not apply.
pub const SharedOp = types.SharedOp;

pub fn sharedBank(ly: *const Layer) ?exl3.rate_groups.SharedExpert {
    if (sharedLora(ly)) return null;
    const q = [3]Stq{ ly.shared[0].stq orelse return null, ly.shared[1].stq orelse return null, ly.shared[2].stq orelse return null };
    return .{ .bank = .{ .gate = q[0].p, .up = q[1].p, .down = q[2].p }, .dec = q[0].dec, .lane = if (ly.shared_lane) |*l| l else null };
}

/// A trellis shared expert at decode width is one expert of the fused chain (pair GEMV, mid and down, reduce):
/// the clamped SwiGLU stays in f32 registers. Null where the chain does not apply.
pub fn sharedFused(sc: *Scope, sl: SharedLayer, h: A) !?A {
    const rows = dim(h, 0);
    if (sl.tap != null or rows > exl3.kernels.DECODE_ROWS_MAX) return null;
    const ly = sl.ly;
    if (sharedLora(ly)) return null;
    const q = [3]Stq{ ly.shared[0].stq orelse return null, ly.shared[1].stq orelse return null, ly.shared[2].stq orelse return null };
    if (q[0].p.columns != null) return null;
    const r: c_int = @intCast(rows);
    const zero_ids: [exl3.kernels.DECODE_ROWS_MAX]i32 = @splat(0);
    const unit: [exl3.kernels.DECODE_ROWS_MAX]f32 = @splat(1);
    const zeros = try sc.ints(zero_ids[0..rows], &.{ 1, r, 1 });
    const ones = try sc.floats(unit[0..rows], &.{ 1, r, 1 });
    const x3 = try sc.reshape(h, &.{ 1, r, ci(dim(h, 1)) });
    const bank: exl3.Bank = .{ .gate = q[0].p, .up = q[1].p, .down = q[2].p };
    const y = try sc.keep(try exl3.moeClamped(sc.s, x3, bank, zeros, ones, q[0].dec, @intFromFloat(sl.swiglu_limit)));
    return try sc.reshape(y, &.{ r, ci(dim(h, 1)) });
}

fn pairNeedsF32Base(p: ?LoraPair) bool {
    const lp = p orelse return false;
    return !lp.zero and lp.scale != 0.0 and lp.round == .trainer;
}

const PairTile = struct { lo: usize, hi: usize, skip: usize = 0 };

/// Each pair prepare requires 17..32 rows. At 33 rows borrow one row
/// from the first tile and discard its duplicate before SwiGLU.
pub fn sharedPairTiles(rows: usize) [2]PairTile {
    std.debug.assert(rows > exl3.project_rows.ROW32_I8_MAX and rows <= @as(usize, @intCast(exl3.project_rows.NAX_ROWS_MAX)));
    const mid = (rows + 1) / 2;
    const min_rows: usize = exl3.project_rows.ROWS_NAX_BF16_MAX + 1;
    const start = @min(mid, rows - min_rows);
    return .{ .{ .lo = 0, .hi = mid }, .{ .lo = start, .hi = rows, .skip = mid - start } };
}

fn sharedPairTile(sc: *Scope, h: A, a: Stq, b: Stq, mode: exl3.project_rows.Mode) !?[2]A {
    const raw = try exl3.linear.linearPairSharedI8(sc.s, h, a.p, b.p, a.dec, b.dec, .{ .rows = mode }) orelse return null;
    const gate = sc.keep(raw[0]) catch |err| {
        _ = mlx.mlx_array_free(raw[1]);
        return err;
    };
    return .{ gate, try sc.keep(raw[1]) };
}

fn sharedPairI8(sc: *Scope, h: A, a: Stq, b: Stq, mode: exl3.project_rows.Mode) !?[2]A {
    const rows = dim(h, 0);
    if (rows <= exl3.project_rows.ROW32_I8_MAX) return sharedPairTile(sc, h, a, b, mode);
    if (!mode.i8_row32 or rows > @as(usize, @intCast(exl3.project_rows.NAX_ROWS_MAX)) or exl3.project_rows.isDynRows()) return null;
    var tmp = sc.child();
    defer tmp.deinit();
    var parts: [2][2]A = undefined;
    for (sharedPairTiles(rows), &parts) |tile, *part| {
        const x = try tmp.slice(h, 0, tile.lo, tile.hi);
        part.* = try sharedPairTile(&tmp, x, a, b, mode) orelse return null;
        if (tile.skip != 0) {
            for (part) |*y| y.* = try tmp.slice(y.*, 0, tile.skip, tile.hi - tile.lo);
        }
    }
    return .{
        try sc.concat(&.{ parts[0][0], parts[1][0] }, 0),
        try sc.concat(&.{ parts[0][1], parts[1][1] }, 0),
    };
}

/// Projects `h` through `ly.shared[0]` (gate) and `ly.shared[1]` (up), returning each in `.float32` when its
/// LoRA uses `.trainer` rounding and in `dtype(h)` otherwise. Uses the non-destructive stacked `ly.shared_gu`
/// bank in one STQ launch at decode widths (`rows <= rowsMax(sc.rows)`).
fn sharedGateUpBase(sc: *Scope, ly: *const Layer, h: A, p0: ?LoraPair, p1: ?LoraPair) ![2]A {
    const f0 = pairNeedsF32Base(p0);
    const f1 = pairNeedsF32Base(p1);
    const dt = mlx.mlx_array_dtype(h);
    if (ly.shared_gu) |sh| if (dim(h, 0) <= @as(usize, @intCast(exl3.project_rows.rowsMax(sc.rows)))) {
        var outs: [2]A = .{ none, none };
        if (f0 or f1) {
            try sharedApplyF32Out(sc, sh, ly.shared[0].stq.?.dec, h, &outs);
            if (!f0) outs[0] = try sc.astype(outs[0], dt);
            if (!f1) outs[1] = try sc.astype(outs[1], dt);
        } else {
            try sharedApply(sc, sh, ly.shared[0].stq.?.dec, h, &outs);
        }
        return outs;
    };
    if (ly.shared[0].stq) |q0| if (ly.shared[1].stq) |q1| {
        var rmode = sc.rows;
        if (f0 or f1) rmode.out_f32 = true;
        if (try sharedPairI8(sc, h, q0, q1, rmode)) |pair| {
            var outs = pair;
            if ((f0 or f1) and !f0) outs[0] = try sc.astype(outs[0], dt);
            if ((f0 or f1) and !f1) outs[1] = try sc.astype(outs[1], dt);
            return outs;
        }
    };
    const need_hf = (f0 and ly.shared[0].stq == null) or (f1 and ly.shared[1].stq == null);
    const hf = if (need_hf) try sc.astype(h, .float32) else none;
    const base0 = if (f0)
        (if (ly.shared[0].stq) |q| try q.applyF32Out(sc, h) else try ly.shared[0].apply(sc, hf))
    else
        try ly.shared[0].apply(sc, h);
    const base1 = if (f1)
        (if (ly.shared[1].stq) |q| try q.applyF32Out(sc, h) else try ly.shared[1].apply(sc, hf))
    else
        try ly.shared[1].apply(sc, h);
    return .{ base0, base1 };
}

fn applyLoraToBase(sc: *Scope, base: A, x: A, pair: ?LoraPair, dt: mlx.mlx_dtype) !A {
    const p = pair orelse return sc.share(base);
    if (p.zero or p.scale == 0.0) return sc.share(base);
    var lp = p;
    lp.out_dtype = dt;
    return sc.keep(try loop_ops.loraAddInto(sc.s, base, x, lp));
}

pub fn sharedOpValue(op: types.SharedOp, sc: *Scope, x: A) !A {
    return switch (op) {
        .array => |a| a,
        .array_expand => |ae| ae.y,
        .layer => |sl| sharedExpert(sc, sl, x),
    };
}

pub fn sharedExpert(sc: *Scope, sl: SharedLayer, h: A) !A {
    const ly = sl.ly;
    const ll: ?*const LayerLora = if (sharedLora(ly)) ly.lora.? else null;
    if (ll == null) {
        if (try sharedFused(sc, sl, h)) |y| return y;
        var pair: [2]A = .{ none, none };
        var is_shared = try Lin.applyShared(sc, h, &.{ &ly.shared[0], &ly.shared[1] }, &pair);
        if (!is_shared) if (ly.shared[0].stq) |q0| if (ly.shared[1].stq) |q1| {
            if (try sharedPairI8(sc, h, q0, q1, sc.rows)) |raw| {
                pair = raw;
                is_shared = true;
            }
        };
        const g = if (is_shared) pair[0] else try ly.shared[0].apply(sc, h);
        const u = if (is_shared) pair[1] else try ly.shared[1].apply(sc, h);
        const act = if (sl.fused and mlx.streamIsGpu(sc.s) and sc.rows.i8_row32 and (sl.act == .bfloat16 or sl.act == .float32)) act_blk: {
            const rows = dim(h, 0);
            if (rows > NARROW_ROWS and rows <= JOINED_NARROW_ROWS and mlx.mlx_array_dtype(g) == sl.act and mlx.mlx_array_dtype(u) == sl.act) {
                const N = dim(g, 1);
                const ones_buf: [JOINED_NARROW_ROWS]f32 = @splat(1.0);
                const ones = try sc.floats(ones_buf[0..rows], &.{ci(rows)});
                const act3 = try kernels.moeAct(sc, try sc.reshape(g, &.{ ci(rows), 1, ci(N) }), try sc.reshape(u, &.{ ci(rows), 1, ci(N) }), ones, sl.swiglu_limit);
                break :act_blk try sc.reshape(act3, &.{ ci(rows), ci(N) });
            }
            break :act_blk try sc.astype(try clampedSwiglu(sc, g, u, sl.swiglu_limit), sl.act);
        } else try sc.astype(try clampedSwiglu(sc, g, u, sl.swiglu_limit), sl.act);
        if (sl.tap) |t| try t.callInput(sl.li, .shared_act, act);
        return ly.shared[2].apply(sc, act);
    }
    const l = ll.?;
    const dt = mlx.mlx_array_dtype(h);
    const act: A = blk: {
        if (dt == sl.act) {
            if (l.ffn_in_stack) |stk| {
                const p0 = l.sh[0].?;
                const p1 = l.sh[1].?;
                var msc = sc.child();
                defer msc.deinit();
                const mid = try msc.keep(try loop_ops.loraDown(sc.s, h, stk.a_t));
                const bases = try sharedGateUpBase(&msc, ly, h, p0, p1);
                break :blk try sc.keep(try loop_ops.loraUpPairSwigluStacked(
                    sc.s,
                    bases[0],
                    bases[1],
                    mid,
                    stk.r0,
                    p0.b,
                    p1.b,
                    p0.scale,
                    p1.scale,
                    p0.round,
                    p1.round,
                    sl.swiglu_limit,
                    sl.act,
                ));
            }
            if (l.sh[0]) |p0| if (l.sh[1]) |p1| if (!p0.zero and p0.scale != 0.0 and !p1.zero and p1.scale != 0.0) {
                var msc = sc.child();
                defer msc.deinit();
                const mid0 = try msc.keep(try loop_ops.loraDown(sc.s, h, p0.a_t));
                const mid1 = try msc.keep(try loop_ops.loraDown(sc.s, h, p1.a_t));
                const bases = try sharedGateUpBase(&msc, ly, h, p0, p1);
                break :blk try sc.keep(try loop_ops.loraUpPairSwiglu(
                    sc.s,
                    bases[0],
                    bases[1],
                    mid0,
                    mid1,
                    p0.b,
                    p1.b,
                    p0.scale,
                    p1.scale,
                    p0.round,
                    p1.round,
                    sl.swiglu_limit,
                    sl.act,
                ));
            };
        }
        var g: A = none;
        var u: A = none;
        if (l.ffn_in_stack) |stk| {
            const p0 = l.sh[0].?;
            const p1 = l.sh[1].?;
            var msc = sc.child();
            defer msc.deinit();
            const mid = try msc.keep(try loop_ops.loraDown(sc.s, h, stk.a_t));
            const mid0 = try msc.slice(mid, -1, 0, stk.r0);
            const mid1 = try msc.slice(mid, -1, stk.r0, stk.r0 + stk.r1);
            const bases = try sharedGateUpBase(&msc, ly, h, p0, p1);
            g = try sc.keep(try loop_ops.loraUpAddInto(sc.s, bases[0], mid0, p0.b, p0.scale, p0.round, dt));
            u = try sc.keep(try loop_ops.loraUpAddInto(sc.s, bases[1], mid1, p1.b, p1.scale, p1.round, dt));
        } else if (ly.shared_gu != null and dim(h, 0) <= @as(usize, @intCast(exl3.project_rows.rowsMax(sc.rows)))) {
            var msc = sc.child();
            defer msc.deinit();
            const bases = try sharedGateUpBase(&msc, ly, h, l.sh[0], l.sh[1]);
            g = try applyLoraToBase(sc, bases[0], h, l.sh[0], dt);
            u = try applyLoraToBase(sc, bases[1], h, l.sh[1], dt);
        } else {
            g = try linLora(sc, &ly.shared[0], h, l.sh[0]);
            u = try linLora(sc, &ly.shared[1], h, l.sh[1]);
        }
        break :blk try sc.astype(try clampedSwiglu(sc, g, u, sl.swiglu_limit), sl.act);
    };
    if (sl.tap) |t| try t.callInput(sl.li, .shared_act, act);
    return linLora(sc, &ly.shared[2], act, l.sh[2]);
}

/// Where a layer's routed experts come from: stacked banks in memory, or the expert stream.
pub const Experts = types.Experts;

pub const Hc = types.Hc;

/// `shared`: wkv and wgate stacked into one bank (a pooling compressor's two f32 projections of the same rows).
pub const CompW = types.CompW;
pub const IdxW = types.IdxW;

pub const Layer = types.Layer;

/// Snapshot of a layer's 8 adapted trunk linears plus its stock `in_shared` and `shared_lane` chains.
/// Swapped into `Layer` on adapted passes (`q >= 1` core / `coda`) when `folded_trunk.safetensors` is active.
pub const TrunkSlice = types.TrunkSlice;

/// Paired stock + folded `TrunkSlice` for one adapted layer, allowing zero-allocation pass swaps.
pub const FoldedSlot = types.FoldedSlot;

pub const LoraPair = types.LoraPair;

/// Pre-stacked shared-input LoRA down-projection `[r0 + r1, dim]` (`wq_a`+`wkv` or `shexp_w1`+`shexp_w3`).
pub const StackedDown = types.StackedDown;

/// One layer's Cooler-native LoRA adapters in one role of the loop (core passes >= 1, or coda).
/// Null where a site is not adapted or its B is all zero, keeping the stock path bit-identical.
pub const LayerLora = types.LayerLora;

/// Pre-prepared Cooler workspace entry buffers for one pass slot (`gs` pre-baked as `tanh(gs)` in f32).
pub const EntryW = types.EntryW;

pub const toOpsRound = types.toOpsRound;

/// Whether layer `ly` runs an adapted shared expert this pass: fused chains that fold the shared expert into
/// routed launches have no insertion point for its deltas, so it runs unfused.
pub const sharedLora = types.sharedLora;

/// `lin` over `x` with its fused Cooler LoRA delta (`loraAddInto`, 0-B in-place when sole-owned & same dtype).
pub fn linLora(sc: *Scope, lin: *const Lin, x: A, pair: ?LoraPair) !A {
    const p = pair orelse return lin.apply(sc, x);
    if (p.zero or p.scale == 0.0) return lin.apply(sc, x);
    const dt = mlx.mlx_array_dtype(x);
    var bsc = sc.child();
    defer bsc.deinit();
    const base = if (p.round == .trainer) try lin.applyF32Out(&bsc, x) else try lin.apply(&bsc, x);
    var lp = p;
    lp.out_dtype = dt;
    return sc.keep(try loop_ops.loraAddInto(sc.s, base, x, lp));
}

/// The site of `lin` over `x` with `pair` (null: `stock`, the projection the stock path made): a `trainer` pair
/// takes its exact f32 base so `(base_f32 + scale * delta)` rounds once to `dtype(x)`.
pub fn loraSite(sc: *Scope, lin: *const Lin, x: A, stock: A, pair: ?LoraPair) !A {
    const p = pair orelse return stock;
    if (p.zero or p.scale == 0.0) return stock;
    const dt = mlx.mlx_array_dtype(x);
    var lp = p;
    lp.out_dtype = dt;
    if (p.round == .trainer) {
        var bsc = sc.child();
        defer bsc.deinit();
        const base = try lin.applyF32Out(&bsc, x);
        return sc.keep(try loop_ops.loraAddInto(sc.s, base, x, lp));
    }
    return sc.keep(try loop_ops.loraAdd(sc.s, stock, x, lp));
}

pub const EngramLayer = types.EngramLayer;

/// The DSpark drafter around its stages (`Model.layers[cfg.layers..]`): the projection of the target layers' main
/// stream, the last stage's norm, the Markov head and the confidence head.
pub const DsparkW = types.DsparkW;

/// Rotary tables as inverse frequencies `[rope_dim / 2]` f32.
pub const Rope = types.Rope;

pub const Opts = types.Opts;

pub const Want = types.Want;

/// Named intermediates, kept as handles of their own.
pub const Trace = types.Trace;

/// Diagnostic: each layer's input stream, the block's intermediates and the logits, kept without turning any arm off
/// (`trace` turns the fused paths off). The width-exactness harness compares a row across verify widths with it.
/// Host wall time of a wide chunk per stage, each stage evaluated before the next is built (so graph building counts
/// with the GPU work it queues). `routed` includes the expert fill the `[expert-stream]` line splits out.
pub const Profile = types.Profile;

pub const profFor = types.profFor;

/// The most layers `pipe_depth` keeps in flight.
pub const pipe_max = types.pipe_max;

/// The output streams of the layers in flight, oldest first. It owns the handles it holds.
pub const Inflight = types.Inflight;

pub const BuiltBytes = types.BuiltBytes;

pub const InitBatch = types.InitBatch;

// ── async eval & shared pass helpers ────────────────────────────────────

/// `asyncEval` calls since the process began; a test reads it to see that the decode schedule submits without waiting.
pub fn asyncEval(v: mlx.mlx_vector_array) !void {
    shared().async_evals += 1;
    try mlx.check(mlx.mlx_async_eval(v));
}

pub fn submitAll(xs: []const A) !void {
    const v = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
    defer _ = mlx.mlx_vector_array_free(v);
    try asyncEval(v);
}

/// Flushes any pending slice updates on Cooler engine arrays into the open pass without committing a CB.
/// Only needed when `!plan_api.planned()` (under planned execution `Rows.put` and `Ring.write` land eagerly).
pub fn settleEngineArrays(xs: []const A) !void {
    if (plan_api.planned()) return;
    for (xs) |a| {
        if (a.ctx != null and mlx.engine.isOurs(a)) try mlx.engine.settleNow(a);
    }
}

pub fn waitFree(x: A) !void {
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_array_eval(x));
}

/// Queues `x`'s graph on the GPU without waiting for it to finish.
pub fn submit(x: A) !void {
    return submitWith(x, &.{});
}

/// The hc split's three arrays and the prefetch prediction.
pub const max_ride = types.max_ride;

/// `submit` with `ride` in the same command buffer: work independent of `x` runs beside it instead of in a buffer of its own.
pub fn submitWith(x: A, ride: []const A) !void {
    var all: [max_ride + 1]A = undefined;
    if (ride.len > max_ride) return error.Dsv41RideTooWide;
    all[0] = x;
    @memcpy(all[1 .. 1 + ride.len], ride);
    const v = mlx.mlx_vector_array_new_data(&all, 1 + ride.len);
    defer _ = mlx.mlx_vector_array_free(v);
    try asyncEval(v);
}

pub fn appendStateArrays(gpa: std.mem.Allocator, ev: *std.ArrayList(A), ls: *const LState) !void {
    try ev.append(gpa, ls.win.buf.array);
    for ([_]?Rows{ ls.comp, ls.idx_k }) |rows_| if (rows_) |r| {
        if (r.buf.array.ctx != null) try ev.append(gpa, r.buf.array);
        if (r.sbuf.array.ctx != null) try ev.append(gpa, r.sbuf.array);
    };
    if (ls.pend_kv.ctx != null) try ev.append(gpa, ls.pend_kv);
    if (ls.pend_gate.ctx != null) try ev.append(gpa, ls.pend_gate);
}

pub fn appendVerifyArrays(gpa: std.mem.Allocator, ev: *std.ArrayList(A), st: *const State, li: usize) !void {
    const v = st.verify orelse return;
    if (v.pend_kv[li].ctx != null) try ev.append(gpa, v.pend_kv[li]);
    if (v.pend_gate[li].ctx != null) try ev.append(gpa, v.pend_gate[li]);
}

pub const handle = types.handle;

pub const freeHandle = types.freeHandle;

/// The `k` largest of each row of `x` as int32 indices: ascending with ties to the lower index on the kernel, else
/// unordered.
pub fn topkRows(sc: *Scope, fused: bool, x: A, k: usize) !A {
    if (fused and mlx.streamIsGpu(sc.s) and mlx.mlx_array_ndim(x) == 2) return kernels.topkIndices(sc, try sc.astype(x, .float32), k);
    return sc.astype(try sc.topkIdx(x, k), .int32);
}

// ── read-site diagnostics ───────────────────────────────────────────────

pub const ReadSite = types.ReadSite;
const read_sites = std.meta.tags(ReadSite).len;

pub const setReadDiag = types.setReadDiag;

/// Blocking reads booked to `site` since the process began; a test counts a round's.
pub const readsAt = types.readsAt;

/// A timestamp for `readDone`, 0 while the diagnostic is off.
pub const readStart = types.readStart;

pub const readDone = types.readDone;

pub const reportReads = types.reportReads;

// ── shared pass state & index arrays ────────────────────────────────────

/// What `indexArray` builds: `[n]` int32 positions `first + i * step`, or with `lens` the `[n, 1]` group counts
/// `(first + i + 1) / step` a query at position `first + i` sees at ratio `step`.
pub const IndexKey = types.IndexKey;

pub const indexArray = types.indexArray;

pub const posArray = types.posArray;

/// A decode-width layer whose routed chain was queued from the stream's cache map before the host read its picks. The
/// host checks it once the next layer is submitted (`Experts.Spec.settle`); a miss rebuilds the layer from its exact sum
/// and the successor from there. The arrays are what that rebuild reads.
pub const Unresolved = types.Unresolved;

/// What a successor of an unresolved layer changes that its rebuild does not overwrite: the open pooling group (replaced,
/// not written in place), the row counts and, for a chunk of several rows, the window ring (a row's write can land on a
/// slot an earlier row of the chunk still reads). A one-row pass writes only the slot of a position that left the window,
/// and the rows it appends are written again at the same places.
pub const Undo = types.Undo;

fn replaceWithFixed(dst: *A, buf: *?A, cap: c_int, s: S) !void {
    // Store before freeing `dst.*`: callers pass the live handle in `dst` as the source to copy.
    const out = try store_mod.storeFixed(buf, dst.*, cap, s);
    freeHandle(dst);
    dst.* = out;
}

pub fn adoptFixedStream(pf: *store_mod.PassFixed, x_turn: *u1, cpre_turn: *u1, x: *A, cpre: *A, new_x: A, new_cpre: A, s: S) !void {
    defer _ = mlx.mlx_array_free(new_x);
    defer _ = mlx.mlx_array_free(new_cpre);
    const nx_slot = x_turn.* ^ 1;
    const nc_slot = cpre_turn.* ^ 1;
    const fx = if (store_mod.isViewOf(new_x, pf.x[nx_slot])) blk: {
        var v = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(v);
        try mlx.check(mlx.mlx_array_set(&v, new_x));
        break :blk v;
    } else try store_mod.storeFixed(&pf.x[nx_slot], new_x, pf.x_cap, s);
    errdefer _ = mlx.mlx_array_free(fx);
    const fc = if (store_mod.isViewOf(new_cpre, pf.cpre[nc_slot])) blk: {
        var v = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(v);
        try mlx.check(mlx.mlx_array_set(&v, new_cpre));
        break :blk v;
    } else try store_mod.storeFixed(&pf.cpre[nc_slot], new_cpre, pf.cpre_cap, s);
    freeHandle(x);
    freeHandle(cpre);
    x.* = fx;
    cpre.* = fc;
    x_turn.* = nx_slot;
    cpre_turn.* = nc_slot;
}

/// Applies workspace entry `e` transitioning `x.*` for core pass `q > 0`:
/// - `e.zero`: re-aliases `anchor_x` with 0 GPU copies.
/// - `pf_opt != null`: writes `entryApplyInto` directly into the next sole `pf.x[x_turn ^ 1]` fixed slot
///   with 0 intermediate output allocation and 0 `storeFixed` copy (falling back cleanly if ineligible).
/// - `pf_opt == null`: writes `entryApplyInto` in-place over sole `x.*` when eligible, else fresh `entryApply`.
pub fn applyEntryStream(pf_opt: ?*store_mod.PassFixed, x_turn: *u1, x: *A, anchor_x: A, e: EntryW, s: S, s_state: S) !void {
    if (e.zero) {
        freeHandle(x);
        x.* = handle(anchor_x);
        return;
    }
    if (pf_opt) |pf| {
        const nxt = x_turn.* ^ 1;
        if (pf.x[nxt]) |dst| {
            if (try loop_ops.entryApplyInto(s, dst, anchor_x, x.*, e.bufs)) {
                const fx = try store_mod.viewFixed(dst, mlx.getShape(anchor_x), s_state);
                freeHandle(x);
                x.* = fx;
                x_turn.* = nxt;
                return;
            }
        }
        const next_x = try loop_ops.entryApply(s, anchor_x, x.*, e.bufs);
        defer _ = mlx.mlx_array_free(next_x);
        const fx = try store_mod.storeFixed(&pf.x[nxt], next_x, pf.x_cap, s_state);
        freeHandle(x);
        x.* = fx;
        x_turn.* = nxt;
        return;
    }
    if (try loop_ops.entryApplyInto(s, x.*, anchor_x, x.*, e.bufs)) return;
    const next_x = try loop_ops.entryApply(s, anchor_x, x.*, e.bufs);
    freeHandle(x);
    x.* = next_x;
}

/// Applies LoopCD-Hidden to `x.*` against `cd_ref`:
/// - `pf_opt != null`: writes `loopCdHiddenInto` directly into the next sole `pf.x[x_turn ^ 1]` fixed slot
///   with 0 intermediate output allocation and 0 `storeFixed` copy (falling back cleanly if ineligible).
/// - `pf_opt == null`: writes `loopCdHiddenInto` in-place over sole `x.*` when eligible, else fresh `loopCdHidden`.
pub fn applyLoopCdStream(pf_opt: ?*store_mod.PassFixed, x_turn: *u1, x: *A, cd_ref: A, omega: f32, thinking_mask: u32, s: S, s_state: S) !void {
    if (pf_opt) |pf| {
        const nxt = x_turn.* ^ 1;
        if (pf.x[nxt]) |dst| {
            if (try loop_ops.loopCdHiddenInto(s, dst, x.*, cd_ref, omega, thinking_mask)) {
                const fx = try store_mod.viewFixed(dst, mlx.getShape(x.*), s_state);
                freeHandle(x);
                x.* = fx;
                x_turn.* = nxt;
                return;
            }
        }
        const next_x = try loop_ops.loopCdHidden(s, x.*, cd_ref, omega, thinking_mask);
        defer _ = mlx.mlx_array_free(next_x);
        const fx = try store_mod.storeFixed(&pf.x[nxt], next_x, pf.x_cap, s_state);
        freeHandle(x);
        x.* = fx;
        x_turn.* = nxt;
        return;
    }
    if (try loop_ops.loopCdHiddenInto(s, x.*, x.*, cd_ref, omega, thinking_mask)) return;
    const next_x = try loop_ops.loopCdHidden(s, x.*, cd_ref, omega, thinking_mask);
    freeHandle(x);
    x.* = next_x;
}

pub fn adoptFixedUnresolved(pass_fixed: ?*store_mod.PassFixed, turn: *u1, u: *Unresolved, s: S) !void {
    const pf = pass_fixed orelse return;
    const slot = &pf.unres[turn.*];
    turn.* +%= 1;
    if (u.h.ctx != null and slot.h != null) try replaceWithFixed(&u.h, &slot.h, pf.unres_h_cap, s);
    if (u.idx.ctx != null and slot.idx != null) try replaceWithFixed(&u.idx, &slot.idx, pf.unres_idx_cap, s);
    if (u.wts.ctx != null and slot.wts != null) try replaceWithFixed(&u.wts, &slot.wts, pf.unres_wts_cap, s);
    if (u.x1.ctx != null and slot.x1 != null) try replaceWithFixed(&u.x1, &slot.x1, pf.unres_x1_cap, s);
    if (u.post.ctx != null and slot.post != null) try replaceWithFixed(&u.post, &slot.post, pf.unres_post_cap, s);
    if (u.comb.ctx != null and slot.comb != null) try replaceWithFixed(&u.comb, &slot.comb, pf.unres_comb_cap, s);
    if (u.pre.ctx != null and slot.pre != null) try replaceWithFixed(&u.pre, &slot.pre, pf.unres_pre_cap, s);
    if (u.pred.ctx != null and slot.pred != null) try replaceWithFixed(&u.pred, &slot.pred, pf.unres_pred_cap, s);
    if (u.kept.down.ctx != null and slot.kept_down != null) try replaceWithFixed(&u.kept.down, &slot.kept_down, pf.unres_kept_down_cap, s);
    if (u.kept.shared.ctx != null) {
        if (mlx.mlx_array_dtype(u.kept.shared) == .float32 and slot.kept_shared_f32 != null) {
            try replaceWithFixed(&u.kept.shared, &slot.kept_shared_f32, pf.unres_kept_shared_f32_cap, s);
        } else if (slot.kept_shared != null) {
            try replaceWithFixed(&u.kept.shared, &slot.kept_shared, pf.unres_kept_shared_cap, s);
        }
    }
}

pub const BosKind = types.BosKind;

pub const BosBias = types.BosBias;

/// What a chunk's layers hand down, per span: the selected compressed groups and the candidate blocks.
pub const Shared = types.Shared;

// ── hyper-connections ───────────────────────────────────────────────────

/// Collapse the hc copies `[L, hc, D]` with `pre` `[L, hc]`, in f32.
pub fn hcCollapse(sc: *Scope, x: A, pre: A) !A {
    const y = try sc.matmul(try sc.expand(pre, 1), try sc.astype(x, .float32)); // [L, 1, D]
    return sc.astype(try sc.reshape(y, &.{ ci(dim(x, 0)), ci(dim(x, 2)) }), mlx.mlx_array_dtype(x));
}

/// `hcExpandOps` as one kernel where this GPU's f32 matmul is the one the kernel reproduces, else the chain.
pub fn hcExpand(sc: *Scope, fused: bool, x: A, y: A, post: A, comb: A) !A {
    if (fused and mlx.streamIsGpu(sc.s) and kernels.hcExpandServes(x)) return kernels.hcExpandFused(sc, x, y, post, comb);
    return hcExpandOps(sc, x, y, post, comb);
}

/// Zero-copy `hcExpand` directly into pre-allocated sole fixed ring owner `dst` (`PassFixed.x[nx_slot]`).
/// Returns a reshaped view over `dst` (owned by caller, not `sc`) on success, or `null` to fall back to `hcExpand`.
pub fn hcExpandIntoFixed(sc: *Scope, fused: bool, dst: ?A, x: A, y: A, post: A, comb: A) !?A {
    const d = dst orelse return null;
    if (!fused or !mlx.streamIsGpu(sc.s) or !kernels.hcExpandServes(x)) return null;
    if (!try kernels.hcExpandFusedInto(sc, d, x, y, post, comb)) return null;
    return try store_mod.viewFixed(d, mlx.getShape(x), sc.s);
}

/// `out[k] = post[k] * y + sum_j comb[j, k] * x[j]` — the new stream.
pub const hcExpandOps = kernels.hcExpandOps;

/// The pre / post / comb coefficients of the stream `x`, from one projection of its flattened,
/// rms-normalized copies.
pub fn hcMixes(sc: *Scope, c: *const Config, x: A, hc: *const Hc) !qat_mod.Split {
    const L = dim(x, 0);
    const flat = try sc.reshape(try sc.astype(x, .float32), &.{ ci(L), ci(dim(x, 1) * dim(x, 2)) });
    const rs = try sc.op1(mlx.mlx_rsqrt, try sc.add(try sc.mean(try sc.op1(mlx.mlx_square, flat), -1, true), try sc.f(c.eps)));
    const mixes = try sc.mul(try sc.matmul(flat, try sc.t2(hc.fn_w)), rs);
    return qat_mod.hcSplit(sc, mixes, hc.scale, hc.base, c.hc_iters, c.hc_eps);
}

pub const HcMix = types.HcMix;

pub fn hcMixSplitZ(sc: *Scope, z: A, c: *const Config) !qat_mod.Split {
    const s = try kernels.hcSplitZ(sc, z, c.hc_mult, c.hc_iters, try kernels.hcEps(sc, c.eps, c.hc_eps));
    return .{ .pre = s.pre, .post = s.post, .comb = s.comb };
}

pub const HcPre = types.HcPre;
pub const HcPrev = types.HcPrev;

/// The coefficients of the stream `x` (of `hcExpand(x, ex.y, previous post, previous comb)` with `ex`, returned as
/// `x1`) and its collapse by the previous pre (`cpre` without `ex`), rms-normed by `norm_w`: one stage kernel at a few
/// rows, the mix and norm kernels on a wide block, else the op chains.
pub fn hcPre(sc: *Scope, c: *const Config, fused: bool, hc_mix_nax: bool, x: A, ex: ?HcPrev, cpre: A, hc: *const Hc, norm_w: A) !HcPre {
    if (fused and mlx.streamIsGpu(sc.s) and dim(hc.fn_w, 0) == (2 + c.hc_mult) * c.hc_mult and dim(x, 2) % 32 == 0) {
        const eps = try kernels.hcEps(sc, c.eps, c.hc_eps);
        const hw = kernels.HcWeights{ .fn_w = hc.fn_w, .scale = hc.scale, .base = hc.base };
        const rows = dim(x, 0);
        const joined_fast = sc.rows.i8_row32 and rows > NARROW_ROWS and rows <= JOINED_NARROW_ROWS;
        if (kernels.hcStageFastFits(x, hw) and
            ((rows <= NARROW_ROWS and (ex == null or kernels.hcExpandProbed())) or joined_fast))
        {
            if (ex) |e| {
                const s = try e.prev.split(sc, c);
                const st = try kernels.hcStageFastEx(sc, x, e.y, s.post, s.comb, s.pre, norm_w, hw, eps);
                return .{ .mix = .{ .z = st.z }, .h = st.h, .x1 = st.x1 };
            } else {
                const st = try kernels.hcStageFast(sc, x, cpre, norm_w, hw, eps);
                return .{ .mix = .{ .z = st.z }, .h = st.h, .x1 = st.x1 };
            }
        }
        if (rows <= NARROW_ROWS) {
            const kex: ?kernels.HcExpand = if (ex) |e| blk: {
                const s_opt = e.prev.sp orelse if (dim(e.prev.z, 1) != (2 + c.hc_mult) * c.hc_mult) try e.prev.split(sc, c) else null;
                break :blk .{ .y = e.y, .prev = if (s_opt) |s| .{ .split = .{ .pre = s.pre, .post = s.post, .comb = s.comb } } else .{ .z = .{ .z = e.prev.z, .iters = c.hc_iters } } };
            } else null;
            const st = try kernels.hcStage(sc, x, kex, cpre, norm_w, hw, eps);
            return .{ .mix = .{ .z = st.z }, .h = st.h, .x1 = st.x1 };
        }
        const sp = if (ex) |e| try e.prev.split(sc, c) else null;
        if (hc_mix_nax and kernels.hcFastOn() and kernels.hcPreNaxFits(x, norm_w, hw) and kernels.hcPreNaxReady(ex != null, c.hc_iters)) {
            const out = if (ex) |e|
                try kernels.hcPreExNax(sc, x, e.y, sp.?.post, sp.?.comb, sp.?.pre, norm_w, hw, c.hc_iters, eps)
            else
                try kernels.hcPreNax(sc, x, cpre, norm_w, hw, c.hc_iters, eps);
            return .{ .mix = .{ .sp = .{ .pre = out.sp.pre, .post = out.sp.post, .comb = out.sp.comb } }, .h = out.h, .x1 = out.x1 };
        }
        const x1 = if (ex) |e| try hcExpand(sc, fused, x, e.y, sp.?.post, sp.?.comb) else x;
        const nax = hc_mix_nax and mlx.mlx_array_dtype(x1) == .bfloat16 and kernels.hcMixNaxFits(c.hc_mult, dim(x1, 2), dim(hc.fn_w, 0));
        const z = if (nax) try kernels.hcMixNax(sc, x1, hw, eps) else try kernels.hcMix(sc, x1, hw, eps);
        const n = try kernels.hcNorm(sc, z, x1, if (sp) |s| s.pre else cpre, norm_w, c.hc_iters, eps);
        return .{ .mix = .{ .sp = .{ .pre = n.sp.pre, .post = n.sp.post, .comb = n.sp.comb } }, .h = n.h, .x1 = x1 };
    }
    const sp = if (ex) |e| try e.prev.split(sc, c) else null;
    const x1 = if (ex) |e| try hcExpand(sc, fused, x, e.y, sp.?.post, sp.?.comb) else x;
    return .{ .mix = .{ .sp = try hcMixes(sc, c, x1, hc) }, .h = try sc.rms(try hcCollapse(sc, x1, if (sp) |s| s.pre else cpre), norm_w, c.eps), .x1 = x1 };
}

// ── weight loading & ownership ──────────────────────────────────────────

/// Mutable load-time context pointing into `Model`'s weight fields so loaders stay strictly below `dsv41_model.zig`.
pub const LoadCtx = types.LoadCtx;

pub const NameBuf = types.NameBuf;

pub const key = types.key;

/// `<pfx>.<id>.<tail>`: a backbone layer (`layers`) or a DSpark stage (`mtp`).
pub const lkey = types.lkey;

pub fn getW(w: *const model_weights.Weights, name: []const u8) !A {
    return w.get(name) orelse {
        log.err("deepseek_v41: missing weight {s}\n", .{name});
        return error.MissingWeight;
    };
}

pub fn expectRank(a: A, want: usize) !void {
    if (mlx.mlx_array_ndim(a) != want) return error.Dsv41WeightLayout;
}

/// `<base>.weight` as a `Lin`: the release's fp8 + 32x32 block scale becomes mxfp8, a dense one is
/// cast to `dense` (null keeps its dtype).
pub fn loadLin(lc: *LoadCtx, w: *model_weights.Weights, base: []const u8, dense: ?mlx.mlx_dtype) !Lin {
    if (try loadStq(lc, w, base)) |q| return .{ .w = none, .stq = q };
    var b1: NameBuf = undefined;
    var b2: NameBuf = undefined;
    const wname = try key(&b1, "{s}.weight", .{base});
    const sname = try key(&b2, "{s}.scale", .{base});
    const wt = try getW(w, wname);
    defer {
        sc_mod.dropWeight(w, wname);
        sc_mod.dropWeight(w, sname);
    }
    if (w.get(sname)) |scales| {
        if (mlx.mlx_array_dtype(wt) != .uint8 or mlx.mlx_array_dtype(scales) != .uint8) {
            log.err("deepseek_v41: {s} is not an fp8 weight with an e8m0 scale\n", .{base});
            return error.Dsv41WeightLayout;
        }
        try expectRank(wt, 2);
        try expectRank(scales, 2);
        const out = dim(wt, 0);
        const inp = dim(wt, 1);
        if (inp % 32 != 0 or dim(scales, 0) != (out + 31) / 32 or dim(scales, 1) != inp / 32) {
            log.err("deepseek_v41: {s} scale grid {d}x{d} does not tile a {d}x{d} weight by 32\n", .{ base, dim(scales, 0), dim(scales, 1), out, inp });
            return error.Dsv41WeightLayout;
        }
        var made = mlx.mlx_array_new();
        const codes = try lc.res(mlx.mlx_view(&made, wt, .uint32, lc.s), &made);
        // A scale is a weight: built on the host, never an op's result in the pool a forward is capped by.
        if (try owned_mod.repeatRows(scales, out)) |host_rows| {
            const rows = try lc.own(host_rows);
            try lc.stageEval(codes);
            return .{ .w = codes, .s = rows };
        }
        var rep = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rep);
        try mlx.check(mlx.mlx_repeat_axis(&rep, scales, 32, 0, lc.s));
        var sliced = mlx.mlx_array_new();
        const rows = try lc.res(mlx.mlx_slice(&sliced, rep, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ ci(out), ci(inp / 32) }, 2, &[_]c_int{ 1, 1 }, 2, lc.s), &sliced);
        try lc.stageEval(codes);
        try lc.stageEval(rows);
        return .{ .w = codes, .s = rows };
    }
    try expectRank(wt, 2);
    return .{ .w = if (dense) |dt| try lc.ownCast(wt, dt) else try lc.ownCast(wt, mlx.mlx_array_dtype(wt)) };
}

/// `name` kept in its stored dtype.
pub fn loadStored(lc: *LoadCtx, w: *model_weights.Weights, name: []const u8) !A {
    return loadDense(lc, w, name, mlx.mlx_array_dtype(try getW(w, name)));
}

/// `embed.weight` dense, or MLX's affine triple with `embed.scales` and `embed.biases` (bits and group from the shapes).
pub fn loadEmbed(lc: *LoadCtx, w: *model_weights.Weights) !Embed {
    const scales = w.get("embed.scales") orelse {
        try expectRank(try getW(w, "embed.weight"), 2);
        return .{ .w = try loadDense(lc, w, "embed.weight", lc.act) };
    };
    defer for ([_][]const u8{ "embed.weight", "embed.scales", "embed.biases" }) |n| sc_mod.dropWeight(w, n);
    const wt = try getW(w, "embed.weight");
    const biases = try getW(w, "embed.biases");
    const d: usize = lc.cfg.dim;
    if (mlx.mlx_array_ndim(scales) != 2 or mlx.mlx_array_ndim(wt) != 2 or mlx.mlx_array_ndim(biases) != 2) {
        log.err("deepseek_v41: embed.weight/scales/biases must be rank-2 tensors\n", .{});
        return error.Dsv41WeightLayout;
    }
    const groups = dim(scales, 1);
    const words = dim(wt, 1);
    const word_bits = std.math.mul(usize, words, 32) catch 0;
    const ok = mlx.mlx_array_dtype(wt) == .uint32 and groups > 0 and d > 0 and d % groups == 0 and word_bits > 0 and word_bits % d == 0 and
        dim(wt, 0) == dim(scales, 0) and dim(biases, 0) == dim(scales, 0) and dim(biases, 1) == groups;
    if (!ok) {
        log.err("deepseek_v41: embed.weight/scales/biases are not an affine triple over dim {d}\n", .{d});
        return error.Dsv41WeightLayout;
    }
    return .{
        .w = try lc.ownCast(wt, .uint32),
        .scales = try lc.ownCast(scales, lc.act),
        .biases = try lc.ownCast(biases, lc.act),
        .bits = @intCast(word_bits / d),
        .group = @intCast(d / groups),
    };
}

/// `<base>.{trellis,suh,svh}` as a trellis bank under the pack's `trunk_quant`, or null when the pack stores `<base>`
/// another way. A one-bank weight is stored `[in/16, out/16, n]` with `[in]` and `[out]` scales.
pub fn loadStq(lc: *LoadCtx, w: *model_weights.Weights, base: []const u8) !?Stq {
    var bt: NameBuf = undefined;
    var bu: NameBuf = undefined;
    var bv: NameBuf = undefined;
    const tname = try key(&bt, "{s}.trellis", .{base});
    const uname = try key(&bu, "{s}.suh", .{base});
    const vname = try key(&bv, "{s}.svh", .{base});
    const tr = w.get(tname) orelse return null;
    defer for ([_][]const u8{ tname, uname, vname }) |n| sc_mod.dropWeight(w, n);
    const dec = lc.cfg.trunk_dec orelse {
        log.err("deepseek_v41: {s} is a trellis bank and config.json has no trunk_quant\n", .{base});
        return error.Dsv41WeightLayout;
    };
    const su = try getW(w, uname);
    const sv = try getW(w, vname);
    const ndim = mlx.mlx_array_ndim(tr);
    if (ndim != 3 and ndim != 4) {
        log.err("deepseek_v41: {s} is not a trellis bank with f16 scales\n", .{base});
        return error.Dsv41WeightLayout;
    }
    const one = ndim == 3;
    const tsh = mlx.getShape(tr);
    const g: c_int = if (one) 1 else tsh[0];
    const t4 = if (one) [4]c_int{ 1, tsh[0], tsh[1], tsh[2] } else [4]c_int{ tsh[0], tsh[1], tsh[2], tsh[3] };
    if (g <= 0 or t4[1] <= 0 or t4[2] <= 0 or t4[3] <= 0) {
        log.err("deepseek_v41: {s} is not a trellis bank with f16 scales\n", .{base});
        return error.Dsv41WeightLayout;
    }
    const in = std.math.mul(c_int, t4[1], 16) catch return error.Dsv41WeightLayout;
    const out = std.math.mul(c_int, t4[2], 16) catch return error.Dsv41WeightLayout;
    const su_want = std.math.mul(usize, @intCast(g), @intCast(in)) catch return error.Dsv41WeightLayout;
    const sv_want = std.math.mul(usize, @intCast(g), @intCast(out)) catch return error.Dsv41WeightLayout;
    if (mlx.mlx_array_dtype(tr) != .uint16 or mlx.mlx_array_dtype(su) != .float16 or
        mlx.mlx_array_dtype(sv) != .float16 or mlx.mlx_array_size(su) != su_want or mlx.mlx_array_size(sv) != sv_want or
        exl3.format.kFromPackedDim(@intCast(t4[3])) == null)
    {
        log.err("deepseek_v41: {s} is not a trellis bank with f16 scales\n", .{base});
        return error.Dsv41WeightLayout;
    }
    const trellis = try lc.ownReshape(tr, &t4);
    return .{ .dec = dec, .geo = if (one) try exl3.linear.Geo.get(trellis, null, .{}) else null, .p = .{
        .trellis = trellis,
        .suh = try lc.ownReshape(su, &.{ g, in }),
        .svh = try lc.ownReshape(sv, &.{ g, out }),
    } };
}

pub fn loadDense(lc: *LoadCtx, w: *model_weights.Weights, name: []const u8, dt: mlx.mlx_dtype) !A {
    const x = try lc.ownCast(try getW(w, name), dt);
    sc_mod.dropWeight(w, name);
    return x;
}

pub fn loadHc(lc: *LoadCtx, w: *model_weights.Weights, pfx: []const u8, id: usize, comptime which: []const u8) !Hc {
    var b: NameBuf = undefined;
    const fn_w = try loadDense(lc, w, try lkey(&b, pfx, id, "hc_" ++ which ++ "_fn"), .float32);
    const scale = try loadDense(lc, w, try lkey(&b, pfx, id, "hc_" ++ which ++ "_scale"), .float32);
    const base = try loadDense(lc, w, try lkey(&b, pfx, id, "hc_" ++ which ++ "_base"), .float32);
    try expectRank(fn_w, 2);
    try expectRank(scale, 1);
    try expectRank(base, 1);
    return .{ .fn_w = fn_w, .scale = scale, .base = base };
}

/// The stacked mxfp4 bank of one projection (`w1` gate, `w3` up, `w2` down) over every expert.
pub fn loadBank(lc: *LoadCtx, w: *model_weights.Weights, pfx: []const u8, id: usize, comptime proj: []const u8, experts: usize, rows: usize, cols: usize) !Bank {
    var codes = try lc.gpa.alloc(A, experts);
    defer lc.gpa.free(codes);
    var scales = try lc.gpa.alloc(A, experts);
    defer lc.gpa.free(scales);
    var made: usize = 0;
    defer for (0..made) |e| {
        _ = mlx.mlx_array_free(codes[e]);
        _ = mlx.mlx_array_free(scales[e]);
    };
    for (0..experts) |e| {
        var b1: NameBuf = undefined;
        var b2: NameBuf = undefined;
        const wname = try key(&b1, "{s}.{d}.ffn.experts.{d}." ++ proj ++ ".weight", .{ pfx, id, e });
        const sname = try key(&b2, "{s}.{d}.ffn.experts.{d}." ++ proj ++ ".scale", .{ pfx, id, e });
        const wt = try getW(w, wname);
        const sc_ = try getW(w, sname);
        try expectRank(wt, 2);
        try expectRank(sc_, 2);
        if (mlx.mlx_array_dtype(wt) != .int8 or dim(wt, 0) != rows or dim(wt, 1) * 2 != cols or dim(sc_, 0) != rows or dim(sc_, 1) * 32 != cols) {
            log.err("deepseek_v41: {s} is not a {d}x{d} fp4 expert with an e8m0 scale per 32\n", .{ wname, rows, cols });
            return error.Dsv41WeightLayout;
        }
        codes[e] = mlx.mlx_array_new();
        scales[e] = mlx.mlx_array_new();
        made = e + 1;
        try mlx.check(mlx.mlx_view(&codes[e], wt, .uint32, lc.s));
        try mlx.check(mlx.mlx_array_set(&scales[e], sc_));
    }
    var out: Bank = .{ .w = undefined, .s = undefined };
    inline for (.{ .{ "w", codes }, .{ "s", scales } }) |f| {
        // A bank is a weight: on the engine an op would make it in the pool a forward is capped by.
        if (try owned_mod.stack(f[1], .experts)) |stacked| {
            lc.built.stacks += mlx.mlx_array_size(stacked) * mlx.mlx_array_itemsize(stacked);
            @field(out, f[0]) = try lc.own(stacked);
        } else {
            const vec = mlx.mlx_vector_array_new_data(f[1].ptr, f[1].len);
            defer _ = mlx.mlx_vector_array_free(vec);
            var stacked_o = mlx.mlx_array_new();
            const o = try lc.res(mlx.mlx_stack_axis(&stacked_o, vec, 0, lc.s), &stacked_o);
            @field(out, f[0]) = o;
            try lc.stageEval(o);
        }
    }
    for (0..experts) |e| {
        var b1: NameBuf = undefined;
        var b2: NameBuf = undefined;
        sc_mod.dropWeight(w, try key(&b1, "{s}.{d}.ffn.experts.{d}." ++ proj ++ ".weight", .{ pfx, id, e }));
        sc_mod.dropWeight(w, try key(&b2, "{s}.{d}.ffn.experts.{d}." ++ proj ++ ".scale", .{ pfx, id, e }));
    }
    return out;
}

/// `bias` `[1, E]` with -inf on the experts `drop` leaves out of layer `layer`: the router picks on score plus bias and
/// weights the picks by the unbiased score, so the kept picks and their weights are the normal path's.
pub fn maskDropped(lc: *LoadCtx, bias: A, drop: *const expert_usage.Drop, layer: usize, experts: usize) !A {
    var mask: [expert_usage.max_experts]f32 = undefined;
    for (mask[0..experts], 0..) |*v, e| v.* = if (drop.isDropped(layer, e)) -std.math.inf(f32) else 0;
    const arr = try mlx.newData(&mask, &[_]c_int{ 1, ci(experts) }, .float32);
    defer _ = mlx.mlx_array_free(arr);
    var made = mlx.mlx_array_new();
    const o = try lc.res(mlx.mlx_add(&made, bias, arr, lc.s), &made);
    try lc.stageEval(o);
    return o;
}

pub fn cacheHostBias(gpa: std.mem.Allocator, bias: A, out_host: *[]f32, out_b0: *f32) !void {
    const duped = try gpa.dupe(f32, try sc_mod.hostF32(bias));
    errdefer gpa.free(duped);
    var scratch_stack: [1024]f32 = undefined;
    const scratch = if (duped.len <= scratch_stack.len)
        scratch_stack[0..duped.len]
    else
        try gpa.alloc(f32, duped.len);
    defer if (duped.len > scratch_stack.len) gpa.free(scratch);
    const b0 = expert_bias_math.biasAnchorQ05(duped, scratch);
    if (out_host.*.len != 0) gpa.free(out_host.*);
    out_host.* = duped;
    out_b0.* = b0;
}

pub fn applyNonBos(values: []f32, ids: []const u16) void {
    // A permanently dropped expert must stay unreachable.
    for (ids) |id| if (values[id] != -std.math.inf(f32)) {
        values[id] = -10000;
    };
}

pub fn applyNonBosLayer(lc: *LoadCtx, ly: *Layer, ids: []const u16) !void {
    if (ids.len == 0) return;
    ly.gate_bias_non_bos = try maskNonBos(lc, ly.gate_bias, ids);
    try cacheHostBias(lc.gpa, ly.gate_bias_non_bos, &ly.gate_bias_non_bos_host, &ly.gate_bias_non_bos_b0);
    if (ly.gate_bias_vl.ctx != null) ly.gate_bias_vl_non_bos = try maskNonBos(lc, ly.gate_bias_vl, ids);
}

fn maskNonBos(lc: *LoadCtx, bias: A, ids: []const u16) !A {
    const values = try lc.gpa.dupe(f32, try sc_mod.hostF32(bias));
    defer lc.gpa.free(values);
    if (values.len != lc.cfg.experts) return error.Dsv41WeightLayout;
    applyNonBos(values, ids);
    const host = mlx.engine.enter(lc.s);
    defer host.end();
    const out = try lc.own(try mlx.newData(values.ptr, &.{ 1, ci(values.len) }, .float32));
    try lc.stageEval(out);
    return out;
}

/// Layer `li` of `m.layers` from `<pfx>.<id>.*`: backbone layer `id == li` under `layers`, or DSpark stage `id`.
pub fn loadLayer(lc: *LoadCtx, w: *model_weights.Weights, pfx: []const u8, id: usize, li: usize) !Layer {
    const c = lc.cfg;
    const act = lc.act;
    var b: NameBuf = undefined;
    var base: NameBuf = undefined;
    const og: c_int = ci(c.o_groups);
    const ol: c_int = ci(c.o_lora);
    const stage = li >= c.layers;
    const r: u8 = if (stage) 0 else c.ratios[li];
    const experts: usize = if (stage) c.dspark.experts else c.experts;

    var wo_a = try loadLin(lc, w, try lkey(&base, pfx, id, "attn.wo_a"), act);
    if (wo_a.stq) |q| {
        try expectRank(q.p.trellis, 4);
        if (dim(q.p.trellis, 0) != og or q.outDim() != ol) return error.Dsv41WeightLayout;
    } else {
        try expectRank(wo_a.w, 2);
        if (dim(wo_a.w, 0) != @as(usize, @intCast(og)) * @as(usize, @intCast(ol))) return error.Dsv41WeightLayout;
        wo_a.w = try lc.ownReshape(wo_a.w, &.{ og, ol, ci(dim(wo_a.w, 1)) });
        if (wo_a.s.ctx != null) {
            try expectRank(wo_a.s, 2);
            if (dim(wo_a.s, 0) != @as(usize, @intCast(og)) * @as(usize, @intCast(ol))) return error.Dsv41WeightLayout;
            wo_a.s = try lc.ownReshape(wo_a.s, &.{ og, ol, ci(dim(wo_a.s, 1)) });
        }
    }

    const gate_key = try lkey(&b, pfx, id, "ffn.gate.weight");
    try expectRank(try getW(w, gate_key), 2);
    const sink = try loadDense(lc, w, try lkey(&b, pfx, id, "attn.attn_sink"), .float32);
    var ly: Layer = .{
        .attn_norm = try loadDense(lc, w, try lkey(&b, pfx, id, "attn_norm.weight"), act),
        .ffn_norm = try loadDense(lc, w, try lkey(&b, pfx, id, "ffn_norm.weight"), act),
        .q_norm = try loadDense(lc, w, try lkey(&b, pfx, id, "attn.q_norm.weight"), act),
        .kv_norm = try loadDense(lc, w, try lkey(&b, pfx, id, "attn.kv_norm.weight"), act),
        .hc_attn = try loadHc(lc, w, pfx, id, "attn"),
        .hc_ffn = try loadHc(lc, w, pfx, id, "ffn"),
        .wq_a = try loadLin(lc, w, try lkey(&base, pfx, id, "attn.wq_a"), act),
        .wq_b = try loadLin(lc, w, try lkey(&base, pfx, id, "attn.wq_b"), act),
        .wkv = try loadLin(lc, w, try lkey(&base, pfx, id, "attn.wkv"), act),
        .wo_a = wo_a,
        .wo_b = try loadLin(lc, w, try lkey(&base, pfx, id, "attn.wo_b"), act),
        .sink = try lc.ownReshape(sink, &.{ 1, ci(c.heads), 1 }),
        .ratio = r,
        .comp = null,
        .idx = null,
        .gate_w = try loadStored(lc, w, try lkey(&b, pfx, id, "ffn.gate.weight")),
        .gate_bias = undefined,
        .shared = .{
            try loadLin(lc, w, try lkey(&base, pfx, id, "ffn.shared_experts.w1"), act),
            try loadLin(lc, w, try lkey(&base, pfx, id, "ffn.shared_experts.w3"), act),
            try loadLin(lc, w, try lkey(&base, pfx, id, "ffn.shared_experts.w2"), act),
        },
        .top_k = if (stage) c.dspark.top_k else c.top_k,
    };
    ly.gate_bias = try lc.ownReshape(try loadDense(lc, w, try lkey(&b, pfx, id, "ffn.gate.bias"), .float32), &.{ 1, ci(experts) });
    var vl_name: NameBuf = undefined;
    const vl_key = try lkey(&vl_name, pfx, id, "ffn.gate.bias_vl");
    if (!stage and w.get(vl_key) != null)
        ly.gate_bias_vl = try lc.ownReshape(try loadDense(lc, w, vl_key, .float32), &.{ 1, ci(experts) });
    errdefer {
        if (ly.gate_bias_host.len != 0) lc.gpa.free(ly.gate_bias_host);
        if (ly.gate_bias_non_bos_host.len != 0) lc.gpa.free(ly.gate_bias_non_bos_host);
    }
    if (lc.drop) |d| {
        if (!stage) {
            ly.gate_bias = try maskDropped(lc, ly.gate_bias, d, li, experts);
            if (ly.gate_bias_vl.ctx != null) ly.gate_bias_vl = try maskDropped(lc, ly.gate_bias_vl, d, li, experts);
        }
    }
    if (!stage) {
        try cacheHostBias(lc.gpa, ly.gate_bias, &ly.gate_bias_host, &ly.gate_bias_b0);
    }
    if (!stage and c.non_bos_mask.has_any) {
        const ids = c.non_bos_mask.layerSlice(li);
        if (ids.len != 0) {
            ly.gate_bias_non_bos = try maskNonBos(lc, ly.gate_bias, ids);
            try cacheHostBias(lc.gpa, ly.gate_bias_non_bos, &ly.gate_bias_non_bos_host, &ly.gate_bias_non_bos_b0);
            if (ly.gate_bias_vl.ctx != null) ly.gate_bias_vl_non_bos = try maskNonBos(lc, ly.gate_bias_vl, ids);
        }
    }
    if (c.isKvSource(li)) {
        // Pooling runs in f32, weights included (the reference promotes them); a ratio-1 latent is a plain projection.
        const pooled = r > 1;
        ly.comp = .{
            .wkv = try loadLin(lc, w, try lkey(&base, pfx, id, "attn.compressor.wkv"), if (pooled) .float32 else act),
            .wgate = if (pooled) try loadLin(lc, w, try lkey(&base, pfx, id, "attn.compressor.wgate"), .float32) else null,
            .norm = try loadDense(lc, w, try lkey(&b, pfx, id, "attn.compressor.norm.weight"), act),
        };
    }
    if (c.isIndexSource(li)) {
        const owner = c.isKvSource(li);
        ly.idx = .{
            .wq_b = try loadLin(lc, w, try lkey(&base, pfx, id, "attn.indexer.wq_b"), act),
            .weights_proj = try loadLin(lc, w, try lkey(&base, pfx, id, "attn.indexer.weights_proj"), act),
            .wk = if (owner) try loadLin(lc, w, try lkey(&base, pfx, id, "attn.indexer.wk"), act) else null,
            .k_norm = if (owner) try loadDense(lc, w, try lkey(&b, pfx, id, "attn.indexer.k_norm.weight"), act) else none,
        };
    }
    var in_lins: [3]*Lin = .{ &ly.wq_a, &ly.wkv, undefined };
    var n_in: usize = 2;
    if (ly.comp) |*cw| if (cw.wgate == null) {
        in_lins[2] = &cw.wkv;
        n_in = 3;
    };
    ly.in_shared = try fuseShared(lc, in_lins[0..n_in]);
    if (ly.comp) |*cw| if (cw.wgate) |*g| {
        cw.shared = try fuseShared(lc, &.{ &cw.wkv, g });
    };
    if (sharedBank(&ly)) |se| ly.shared_lane = exl3.rate_groups.SharedLane.of(se.bank);
    return ly;
}

/// Stacks STQ linears that read the same rows into one bank and points each at its view of it, so one launch serves
/// them all at decode widths (`exl3.linear.linearShared`) while a wider chunk still runs each alone. Null, with nothing
/// changed, unless every one is a one-bank STQ linear of the same input width, rate and codebook, its width a multiple
/// of 128.
pub fn fuseShared(lc: *LoadCtx, lins: []const *Lin) !?exl3.linear.Shared {
    const L = exl3.linear;
    if (lins.len < 2 or lins.len > L.SHARED_MAX) return null;
    const q0 = lins[0].stq orelse return null;
    // A copy: the shape lives in the array, which is freed below.
    const t0: [4]c_int = mlx.getShape(q0.p.trellis)[0..4].*;
    var cols: [L.SHARED_MAX + 1]c_int = @splat(0);
    for (lins, 0..) |l, i| {
        const q = l.stq orelse return null;
        const t = mlx.getShape(q.p.trellis);
        if (t.len != 4 or t[0] != 1 or t[1] != t0[1] or t[3] != t0[3] or !std.meta.eql(q.dec, q0.dec) or @rem(t[2] * 16, 128) != 0) return null;
        cols[i + 1] = cols[i] + t[2] * 16;
    }
    var parts: [3][L.SHARED_MAX]A = undefined;
    for (lins, 0..) |l, i| {
        parts[0][i] = l.stq.?.p.trellis;
        parts[1][i] = l.stq.?.p.suh;
        parts[2][i] = l.stq.?.p.svh;
    }
    var cat: [3]A = undefined;
    for (0..3) |k| {
        if (try owned_mod.stack(parts[k][0..lins.len], @fromBackingInt(@intCast(k)))) |stacked| {
            lc.built.stacks += mlx.mlx_array_size(stacked) * mlx.mlx_array_itemsize(stacked);
            cat[k] = try lc.own(stacked);
            continue;
        }
        const v = mlx.mlx_vector_array_new_data(&parts[k], lins.len);
        defer _ = mlx.mlx_vector_array_free(v);
        var made = mlx.mlx_array_new();
        cat[k] = try lc.res(mlx.mlx_concatenate_axis(&made, v, @as(c_int, if (k == 0) 2 else if (k == 1) 0 else 1), lc.s), &made);
        try lc.stageEval(cat[k]);
    }
    const in = t0[1] * 16;
    for (lins, 0..) |l, i| {
        const c0 = cols[i];
        const c1 = cols[i + 1];
        const q = &l.stq.?;
        const old = [3]A{ q.p.trellis, q.p.suh, q.p.svh };
        q.p.trellis = try lc.ownSlice(cat[0], &.{ 0, 0, @divExact(c0, 16), 0 }, &.{ 1, t0[1], @divExact(c1, 16), t0[3] });
        q.p.suh = try lc.ownSlice(cat[1], &.{ @intCast(i), 0 }, &.{ @intCast(i + 1), in });
        q.p.svh = try lc.ownSlice(cat[2], &.{ 0, c0 }, &.{ 1, c1 });
        for (old) |a| lc.disown(a);
    }
    return .{ .p = .{ .trellis = cat[0], .suh = cat[1], .svh = cat[2] }, .cols = cols, .count = lins.len };
}

/// Non-destructive `fuseShared`: stacks STQ linears into a new one-bank `exl3.linear.Shared` owned by `owned`
/// WITHOUT disowning or slicing the original `lins` (so Pass 0 stock `sharedBank` keeps its row-contiguous banks).
/// Accounts for every newly allocated GPU weight byte in `resident_bytes` (and `built.stacks` when `owned_mod.stack`
/// succeeds). Null, with nothing changed, unless every linear is a one-bank STQ linear of matching input width,
/// rate, and codebook with output width a multiple of 128.
pub fn fuseSharedNonDestructive(
    gpa: std.mem.Allocator,
    owned: *std.ArrayList(A),
    built: *BuiltBytes,
    s: S,
    lins: []const *const Lin,
    resident_bytes: *u64,
) !?exl3.linear.Shared {
    const L = exl3.linear;
    if (lins.len < 2 or lins.len > L.SHARED_MAX) return null;
    const q0 = lins[0].stq orelse return null;
    const t0_sh = mlx.getShape(q0.p.trellis);
    if (t0_sh.len != 4) return null;
    const t0: [4]c_int = t0_sh[0..4].*;
    var cols: [L.SHARED_MAX + 1]c_int = @splat(0);
    for (lins, 0..) |l, i| {
        const q = l.stq orelse return null;
        const t = mlx.getShape(q.p.trellis);
        if (t.len != 4 or t[0] != 1 or t[1] != t0[1] or t[3] != t0[3] or !std.meta.eql(q.dec, q0.dec) or @rem(t[2] * 16, 128) != 0) return null;
        cols[i + 1] = cols[i] + t[2] * 16;
    }
    var parts: [3][L.SHARED_MAX]A = undefined;
    for (lins, 0..) |l, i| {
        parts[0][i] = l.stq.?.p.trellis;
        parts[1][i] = l.stq.?.p.suh;
        parts[2][i] = l.stq.?.p.svh;
    }
    var cat: [3]A = .{ none, none, none };
    var added_bytes: u64 = 0;
    var stack_bytes: u64 = 0;
    const start_owned = owned.items.len;
    errdefer {
        while (owned.items.len > start_owned) {
            _ = mlx.mlx_array_free(owned.pop().?);
        }
    }
    for (0..3) |k| {
        if (try owned_mod.stack(parts[k][0..lins.len], @fromBackingInt(@intCast(k)))) |stacked| {
            errdefer _ = mlx.mlx_array_free(stacked);
            const nbytes: u64 = @intCast(mlx.mlx_array_size(stacked) * mlx.mlx_array_itemsize(stacked));
            try owned.append(gpa, stacked);
            cat[k] = stacked;
            added_bytes += nbytes;
            stack_bytes += nbytes;
            continue;
        }
        const v = mlx.mlx_vector_array_new_data(&parts[k], lins.len);
        defer _ = mlx.mlx_vector_array_free(v);
        var made = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(made);
        try mlx.check(mlx.mlx_concatenate_axis(&made, v, @as(c_int, if (k == 0) 2 else if (k == 1) 0 else 1), s));
        try mlx.check(mlx.mlx_array_eval(made));
        const nbytes: u64 = @intCast(mlx.mlx_array_size(made) * mlx.mlx_array_itemsize(made));
        try owned.append(gpa, made);
        cat[k] = made;
        added_bytes += nbytes;
    }
    const total = cols[lins.len];
    var bounds: [3]c_int = @splat(total);
    for (1..lins.len) |i| bounds[i - 1] = cols[i];
    const geo = try L.Geo.get(cat[0], bounds, .{});
    built.stacks += stack_bytes;
    resident_bytes.* += added_bytes;
    return .{ .p = .{ .trellis = cat[0], .suh = cat[1], .svh = cat[2] }, .cols = cols, .count = lins.len, .geo = geo };
}

/// `x` through the stacked bank `sh`: `outs[s]` is linear s's `[rows, width]` in x's dtype, owned by `sc`.
pub fn sharedApply(sc: *Scope, sh: exl3.linear.Shared, dec: exl3.format.Decode, x: A, outs: []A) !void {
    const used_geo = if (sh.geo != null and mlx.mlx_array_dtype(x) == .bfloat16)
        try exl3.linear.linearSharedGeo(sc.s, x, @intCast(dim(x, 0)), sh, dec, outs, .{ .rows = sc.rows })
    else
        false;
    if (!used_geo) {
        try exl3.linear.linearSharedWith(sc.s, x, sh, dec, outs, .{ .rows = sc.rows });
    }
    for (outs, 0..) |o, i| _ = sc.keep(o) catch |e| {
        for (outs[i + 1 ..]) |rest| _ = mlx.mlx_array_free(rest);
        return e;
    };
}

/// `x` through the stacked bank `sh` returning exact unrounded `.float32` without casting `bf16` inputs.
pub fn sharedApplyF32Out(sc: *Scope, sh: exl3.linear.Shared, dec: exl3.format.Decode, x: A, outs: []A) !void {
    var rmode = sc.rows;
    rmode.out_f32 = true;
    const used_geo = if (sh.geo != null and mlx.mlx_array_dtype(x) == .bfloat16)
        try exl3.linear.linearSharedGeo(sc.s, x, @intCast(dim(x, 0)), sh, dec, outs, .{ .rows = rmode })
    else
        false;
    if (!used_geo) {
        try exl3.linear.linearSharedWith(sc.s, x, sh, dec, outs, .{ .rows = rmode });
    }
    for (outs, 0..) |o, i| _ = sc.keep(o) catch |e| {
        for (outs[i + 1 ..]) |rest| _ = mlx.mlx_array_free(rest);
        return e;
    };
}

/// Loads and casts `name` to `dt` as a caller-owned temporary handle (not added to `m.owned`), dropping `name` from `w`.
/// Never widens into a sushi-owned region (the temporary is only used to compute a derived tensor and then freed).
pub fn tempCast(lc: *LoadCtx, w: *model_weights.Weights, name: []const u8, dt: mlx.mlx_dtype) !A {
    const x = try getW(w, name);
    defer sc_mod.dropWeight(w, name);
    if (mlx.mlx_array_dtype(x) == dt and mlx.engine.isOurs(x)) {
        var made = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(made);
        try mlx.check(mlx.mlx_array_set(&made, x));
        return made;
    }
    var made = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(made);
    try mlx.check(mlx.mlx_astype(&made, x, dt, lc.s));
    return made;
}

/// Background preloader for Engram RAM-resident e8m0 scale tables (`loadResidentScales`).
/// Tables are opened on the calling thread so thread-local `CheckpointCatalog.currentFor` resolves
/// shard offsets with zero JSON re-parsing; a single background thread then executes sequential
/// histogram and packing passes overlapped with `dsv41_model.initWith`'s layer,
/// expert-bank, and DSpark construction.
pub const EngramPreload = struct {
    gpa: std.mem.Allocator,
    plan: engram_core.HostPlan,
    strict_scales: bool,
    tables: []?engram.Table,
    fallback: []bool,
    open_err: ?anyerror = null,
    scale_err: ?anyerror = null,
    thread: ?std.Thread = null,
    stop: std.atomic.Value(bool) = .init(false),

    pub fn start(gpa: std.mem.Allocator, e: engram_core.Geometry, dir_path: []const u8, policy: engram_store.HostPolicy) !*EngramPreload {
        const plan = policy.forLoad(e, status.getAvailableMemBytes());
        return startWithPlan(gpa, e, dir_path, plan, policy.options.pins.resident_scales == true);
    }

    pub fn startWithPlan(gpa: std.mem.Allocator, e: engram_core.Geometry, dir_path: []const u8, plan: engram_core.HostPlan, strict_scales: bool) !*EngramPreload {
        const p = try gpa.create(EngramPreload);
        errdefer gpa.destroy(p);
        const tables = try gpa.alloc(?engram.Table, e.n);
        errdefer gpa.free(tables);
        @memset(tables, null);
        const fallback = try gpa.alloc(bool, e.n);
        errdefer gpa.free(fallback);
        @memset(fallback, false);

        p.* = .{
            .gpa = gpa,
            .plan = plan,
            .strict_scales = strict_scales,
            .tables = tables,
            .fallback = fallback,
        };

        for (0..e.n) |i| {
            p.tables[i] = engram.openTable(gpa, dir_path, e.layers[i], e.rows[i], e.head_dim) catch |err| {
                // Defer open errors until `initEngramWithPreload` so earlier layer/weight errors keep precedence.
                p.open_err = err;
                for (p.tables[0..i]) |*slot| {
                    if (slot.*) |*t| {
                        t.close();
                        slot.* = null;
                    }
                }
                return p;
            };
        }

        if (plan.resident_scales and e.n > 0) {
            p.thread = std.Thread.spawn(.{ .stack_size = 256 * 1024 }, workerMain, .{p}) catch null;
        }
        return p;
    }

    fn workerMain(p: *EngramPreload) void {
        for (p.tables, 0..) |*slot, i| {
            if (p.stop.load(.acquire)) return;
            if (slot.*) |*table| {
                table.loadResidentScales(p.gpa) catch |err| switch (err) {
                    error.OutOfMemory => {
                        if (p.strict_scales) {
                            p.scale_err = err;
                            return;
                        }
                    },
                    else => {
                        p.scale_err = err;
                        return;
                    },
                };
                p.fallback[i] = !table.hasResidentScales();
            }
        }
    }

    /// Joins the background worker without cancelling so all preloaded scales finish cleanly.
    pub fn join(p: *EngramPreload) void {
        if (p.thread) |th| {
            th.join();
            p.thread = null;
        }
    }

    /// Cancels any remaining scale reads, joins the worker, closes any unconsumed tables, and frees `p`.
    pub fn deinit(p: *EngramPreload) void {
        p.stop.store(true, .release);
        p.join();
        for (p.tables) |*slot| {
            if (slot.*) |*table| {
                if (table.cache) |rc| {
                    rc.destroy();
                    table.cache = null;
                }
                table.close();
                slot.* = null;
            }
        }
        p.gpa.free(p.fallback);
        p.gpa.free(p.tables);
        p.gpa.destroy(p);
    }
};

pub fn initEngram(lc: *LoadCtx, w: *model_weights.Weights, dir_path: []const u8) !void {
    return initEngramWithPreload(lc, w, dir_path, null);
}

pub fn initEngramWithPreload(lc: *LoadCtx, w: *model_weights.Weights, dir_path: []const u8, preload_opt: ?*EngramPreload) !void {
    const c = lc.cfg;
    const e = c.engram;
    if (preload_opt) |ep| ep.join();
    const token_map = try engram.loadTokenMap(lc.gpa, dir_path, c.vocab, e.compressed_vocab);
    errdefer lc.gpa.free(token_map);
    if (e.pad_id >= token_map.len) return error.EngramTokenMap;
    const hash = try engram.Hash.init(e, token_map[e.pad_id]);
    const engram_pool = engram.ReadPool.create(lc.gpa) catch null;
    errdefer if (engram_pool) |pool| pool.destroy();
    const engrams = try lc.gpa.alloc(EngramLayer, e.n);
    errdefer lc.gpa.free(engrams);
    var opened: usize = 0;
    errdefer for (engrams[0..opened]) |*t| closeEngram(t);
    var temps: std.ArrayList(A) = .empty;
    defer {
        for (temps.items) |t| _ = mlx.mlx_array_free(t);
        temps.deinit(lc.gpa);
    }
    const policy = lc.engramPolicy();
    const plan = if (preload_opt) |ep| ep.plan else policy.forLoad(e, status.getAvailableMemBytes());
    if (preload_opt) |ep| {
        if (ep.open_err) |err| return err;
        if (ep.scale_err) |err| return err;
    }
    var scales_resident_bytes: u64 = 0;
    var row_cache_bytes: u64 = 0;
    var tables_with_resident_scales: usize = 0;
    var b: NameBuf = undefined;
    var base: NameBuf = undefined;
    for (0..e.n) |i| {
        const l = e.layers[i];
        const wkv = try loadLin(lc, w, try key(&base, "layers.{d}.engram.wkv", .{l}), lc.act);
        // Only the product is kept; keep temporary f32 casts alive until the batch evaluates `prod` so MLX never
        // donates a sushi-owned source buffer into `prod`, without touching `m.owned`.
        try temps.ensureUnusedCapacity(lc.gpa, 2);
        const qw = try tempCast(lc, w, try key(&b, "layers.{d}.engram.q_weight", .{l}), .float32);
        temps.appendAssumeCapacity(qw);
        const kw = try tempCast(lc, w, try key(&b, "layers.{d}.engram.k_weight", .{l}), .float32);
        temps.appendAssumeCapacity(kw);
        var made = mlx.mlx_array_new();
        const prod = try lc.res(mlx.mlx_multiply(&made, qw, kw, lc.s), &made);
        try lc.stageEval(prod);
        var table: engram.Table = if (preload_opt) |ep| blk: {
            const t = ep.tables[i].?;
            ep.tables[i] = null;
            break :blk t;
        } else try engram.openTable(lc.gpa, dir_path, l, e.rows[i], e.head_dim);
        errdefer {
            if (table.cache) |rc| {
                rc.destroy();
                table.cache = null;
            }
            table.close();
        }
        const fallback = if (preload_opt) |ep| ep.fallback[i] else false;
        if (!fallback and plan.resident_scales and !table.hasResidentScales()) {
            table.loadResidentScales(lc.gpa) catch |err| switch (err) {
                error.OutOfMemory => if (policy.options.pins.resident_scales == true) return err,
                else => return err,
            };
        }
        if (table.hasResidentScales()) {
            scales_resident_bytes +|= table.residentScaleBytes();
            tables_with_resident_scales += 1;
        }
        // Omit RowCache.s allocation when e8m0 scales are RAM-resident to avoid duplicating scales.
        const cache_sdim: u32 = if (table.hasResidentScales()) 0 else e.head_dim / 32;
        var rows = @min(plan.cache_rows_per_table, e.rows[i]);
        if (plan.resident_scales and !table.hasResidentScales()) {
            log.warn("[engram] layer {d}: resident scale budget unavailable, keeping disk-backed scales\n", .{l});
            // Inline scales on a small table can cost more than the entire released sidecar.
            const budget = engram.RowCache.bytesFor(rows, e.head_dim, 0) +| engram_store.ScaleBuf.maxBilledBytes(e.rows[i], cache_sdim);
            if (engram.RowCache.bytesFor(rows, e.head_dim, cache_sdim) > budget) rows = 0;
        }
        const rc_bytes = engram.RowCache.bytesFor(rows, e.head_dim, cache_sdim);
        table.row_cache_gpa = lc.gpa;
        table.row_cache_cap_rows = rows;
        table.cache_sdim = cache_sdim;
        table.had_cache = rc_bytes > 0;
        table.pool = engram_pool;
        engrams[i] = .{ .layer = l, .wkv = wkv, .qk = prod, .table = table };
        opened = i + 1;
    }
    // Flush staged evals while `temps` still hold `qw`/`kw` alive so MLX allocates `e.qk` fresh rather than donating,
    // and so `status.getAvailableMemBytes()` reflects post-load resident memory before the page-cache headroom gate.
    if (lc.init_batch) |batch| try batch.flush();
    // Headroom-gated OS page-cache + zero-syscall read-only mmap arm (mirroring Qwen4 #849/#855):
    // activate ONLY when post-load headroom fits the sum of ALL Engram tables plus WARM_HEADROOM_BYTES
    // (32 GiB), keeping 256 GB full-resident DS4.1 safely on F_NOCACHE=1 + RowCache.
    var total_engram_bytes: u64 = 0;
    for (engrams[0..opened]) |*eg| total_engram_bytes +|= eg.table.tableBytes();
    const avail_for_engram = @min(status.getAvailableMemBytes(), if (lc.engram_policy != null) policy.headroom else status.getTotalMemBytes());
    const use_page_cache = total_engram_bytes > 0 and engram_store.pageCacheEligible(avail_for_engram, total_engram_bytes);
    var mapped_tables: usize = 0;
    for (engrams[0..opened]) |*eg| {
        if (use_page_cache and eg.table.fd >= 0) {
            engram_store.setFdNoCache(eg.table.fd, false);
            eg.table.page_cache = true;
            eg.table.enableMappedArm(lc.gpa);
            if (eg.table.isMapped()) {
                mapped_tables += 1;
                eg.table.startWarm();
                continue;
            }
            eg.table.disablePageCache();
        }
        if (eg.table.had_cache and eg.table.cache == null) {
            const rc_bytes = engram.RowCache.bytesFor(eg.table.row_cache_cap_rows, e.head_dim, eg.table.cache_sdim);
            if (rc_bytes > 0) {
                eg.table.cache = try engram.RowCache.create(lc.gpa, eg.table.row_cache_cap_rows, e.head_dim, eg.table.cache_sdim);
                row_cache_bytes +|= rc_bytes;
            }
        }
    }
    const rows = if (mapped_tables == e.n) 0 else plan.cache_rows_per_table;
    var label: [96]u8 = undefined;
    const opts = policy.options;
    var source_buf: [48]u8 = undefined;
    const config_source = if (opts.rows_source == opts.scales_source) @tagName(opts.rows_source) else std.fmt.bufPrint(&source_buf, "rows:{s},scales:{s}", .{ @tagName(opts.rows_source), @tagName(opts.scales_source) }) catch unreachable;
    log.info("[engram] {d} table(s): total={d:.2} GB RAM (row_cache={s}, scan-resist=2hit; e8m0 scales={s}, {d:.2} GB; io={s}, threads={d}; config={s}, tune via --engram-cache-rows / --engram-resident-scales or WebUI Advanced)\n", .{
        e.n,
        @as(f64, @floatFromInt(row_cache_bytes +| scales_resident_bytes)) / 1e9,
        engram_store.cacheLabel(&label, rows, row_cache_bytes),
        if (tables_with_resident_scales == e.n and e.n > 0) "packed RAM" else if (tables_with_resident_scales > 0) "partial-RAM" else "disk",
        @as(f64, @floatFromInt(scales_resident_bytes)) / 1e9,
        if (mapped_tables == e.n and e.n > 0) "mmap+page_cache" else if (mapped_tables > 0) "partial-mmap" else "F_NOCACHE=1",
        engram_core.maxParThreads(),
        config_source,
    });
    lc.token_map.* = token_map;
    lc.hash.* = hash;
    lc.engram_pool.* = engram_pool;
    lc.engrams.* = engrams;
    if (lc.engram_host_bytes) |out| out.* = row_cache_bytes +| scales_resident_bytes;
}

pub fn closeEngram(e: *EngramLayer) void {
    if (e.table.cache) |c| {
        c.destroy();
        e.table.cache = null;
    }
    e.table.close();
}

/// DSpark stage `si`'s routed experts as trellis banks, `mtp.<si>.mlp.switch_mlp.<P>[.g<N>].{trellis,suh,svh}`, held as one
/// ragged bank (router order is group order).
pub fn loadStqExperts(lc: *LoadCtx, w: *model_weights.Weights, si: usize) !exl3.Ragged {
    const c = lc.cfg;
    var banks: [exl3.group_layout.max_groups]exl3.Bank = undefined;
    var names: [exl3.group_layout.max_groups * 9]NameBuf = undefined;
    var lens: [exl3.group_layout.max_groups * 9]usize = undefined;
    var named: usize = 0;
    defer for (names[0..named], lens[0..named]) |*b, n| sc_mod.dropWeight(w, b[0..n]);
    var probe: NameBuf = undefined;
    const major = w.get(try key(&probe, "mtp.{d}.mlp.switch_mlp.gate_proj.g0.trellis_pm", .{si})) != null or
        w.get(try key(&probe, "mtp.{d}.mlp.switch_mlp.gate_proj.trellis_pm", .{si})) != null;
    const order: exl3.format.TileOrder = if (major) .pair_major else .pack;
    const leaves = [3][]const u8{ if (major) "trellis_pm" else "trellis", "suh", "svh" };
    const grouped = w.get(try key(&probe, "mtp.{d}.mlp.switch_mlp.gate_proj.g0.{s}", .{ si, leaves[0] })) != null;
    var count: usize = 0;
    while (count < banks.len) : (count += 1) {
        if (grouped and w.get(try key(&probe, "mtp.{d}.mlp.switch_mlp.gate_proj.g{d}.{s}", .{ si, count, leaves[0] })) == null) break;
        if (!grouped and count == 1) break;
        var g: [16]u8 = undefined;
        const tag = if (grouped) try std.fmt.bufPrint(&g, ".g{d}", .{count}) else "";
        inline for (.{ "gate", "up", "down" }) |pn| {
            var parts: [3]A = undefined;
            for (leaves, 0..) |part, pi| {
                const name = try key(&names[named], "mtp.{d}.mlp.switch_mlp." ++ pn ++ "_proj{s}.{s}", .{ si, tag, part });
                lens[named] = name.len;
                named += 1;
                parts[pi] = try getW(w, name);
            }
            @field(banks[count], pn) = .{ .trellis = parts[0], .suh = parts[1], .svh = parts[2] };
        }
    }
    // A group's source is dropped once copied, so a stage's load peak is its storage plus one group.
    const drop_group = struct {
        const Ctx = struct { w: *model_weights.Weights, names: []const NameBuf, lens: []const usize };
        fn run(raw: ?*anyopaque, g: usize) void {
            const ctx: *const Ctx = @ptrCast(@alignCast(raw.?));
            for (ctx.names[g * 9 ..][0..9], ctx.lens[g * 9 ..][0..9]) |*b, n| sc_mod.dropWeight(ctx.w, b[0..n]);
        }
    };
    var drop_ctx: drop_group.Ctx = .{ .w = w, .names = names[0 .. count * 9], .lens = lens[0 .. count * 9] };
    var rb = try owned_mod.raggedOwned(lc.s, banks[0..count], order, .{ .ctx = &drop_ctx, .run = drop_group.run });
    errdefer rb.deinit();
    if (rb.experts != c.dspark.experts or rb.hidden != c.dim or rb.inter != c.moe_inter) {
        log.err("deepseek_v41: DSpark stage {d}'s trellis experts are {d} of {d}x{d}, config says {d} of {d}x{d}\n", .{ si, rb.experts, rb.hidden, rb.inter, c.dspark.experts, c.dim, c.moe_inter });
        return error.Dsv41WeightLayout;
    }
    for (rb.storage()[0..9]) |a| lc.built.ragged += mlx.mlx_array_size(a) * mlx.mlx_array_itemsize(a);
    return rb;
}

pub fn initDspark(lc: *LoadCtx, w: *model_weights.Weights) !void {
    const c = lc.cfg;
    if (c.dspark.block == 0) return error.Dsv41NoDspark;
    const stages = c.n_mtp;
    lc.layers.* = try lc.gpa.realloc(lc.layers.*, c.layers + stages);
    @memset(lc.layers.*[c.layers..], std.mem.zeroes(Layer));
    const banks = try lc.gpa.alloc(BankSet, if (c.expert_dec != null) 0 else stages);
    errdefer lc.gpa.free(banks);
    const stq = try lc.gpa.alloc(exl3.Ragged, if (c.expert_dec != null) stages else 0);
    var stq_made: usize = 0;
    errdefer {
        for (stq[0..stq_made]) |*rb| rb.deinit();
        lc.gpa.free(stq);
    }
    for (0..stages) |si| {
        lc.layers.*[c.layers + si] = try loadLayer(lc, w, "mtp", si, c.layers + si);
        if (c.expert_dec != null) {
            stq[si] = try loadStqExperts(lc, w, si);
            stq_made += 1;
            for (stq[si].storage()) |a| try lc.stageEval(a);
            continue;
        }
        const ex = c.dspark.experts;
        banks[si].gate = try loadBank(lc, w, "mtp", si, "w1", ex, c.moe_inter, c.dim);
        banks[si].up = try loadBank(lc, w, "mtp", si, "w3", ex, c.moe_inter, c.dim);
        banks[si].down = try loadBank(lc, w, "mtp", si, "w2", ex, c.dim, c.moe_inter);
    }
    var b: NameBuf = undefined;
    var base: NameBuf = undefined;
    const last = stages - 1;
    const rank = c.dspark.rank;
    const conf = try loadDense(lc, w, try lkey(&b, "mtp", last, "confidence_head.proj.weight"), .float32);
    const ds: DsparkW = .{
        .main_proj = try loadLin(lc, w, try lkey(&base, "mtp", 0, "main_proj"), lc.act),
        .main_norm = try loadDense(lc, w, try lkey(&b, "mtp", 0, "main_norm.weight"), lc.act),
        .norm = try loadDense(lc, w, try lkey(&b, "mtp", last, "norm.weight"), lc.act),
        .markov_embed = try loadDense(lc, w, try lkey(&b, "mtp", last, "markov_head.embed.weight"), lc.act),
        .markov_head = try loadDense(lc, w, try lkey(&b, "mtp", last, "markov_head.head.weight"), lc.act),
        .conf = conf,
        .banks = banks,
        .stq = stq,
    };
    try expectRank(ds.markov_embed, 2);
    try expectRank(ds.markov_head, 2);
    try expectRank(conf, 2);
    if (ds.main_proj.stq == null) try expectRank(ds.main_proj.w, 2);
    if (dim(ds.markov_embed, 1) != rank or dim(ds.markov_head, 1) != rank or ds.main_proj.outDim() != c.dim or dim(conf, 1) != c.dim + rank) {
        log.err("deepseek_v41: the DSpark heads do not match rank {d} over dim {d}\n", .{ rank, c.dim });
        return error.Dsv41WeightLayout;
    }
    lc.dspark.* = ds;
}

/// Where the load's weight arrays live: sushi's owned regions or MLX's allocator. Evaluates them.
pub fn memoryAudit(gpa: std.mem.Allocator, owned: []const A, dspark: ?*const DsparkW) !owned_mod.Audit {
    var arrays: std.ArrayList(A) = .empty;
    defer arrays.deinit(gpa);
    try weightArrays(gpa, owned, dspark, &arrays);
    return owned_mod.audit(gpa, arrays.items);
}

/// Every array the load made or took: the weights, none of a request's state.
pub fn weightArrays(gpa: std.mem.Allocator, owned: []const A, dspark: ?*const DsparkW, out: *std.ArrayList(A)) !void {
    try out.appendSlice(gpa, owned);
    if (dspark) |ds| for (ds.stq) |rb| try out.appendSlice(gpa, rb.storage()[0..9]);
}

pub fn logMemory(gpa: std.mem.Allocator, owned: []const A, dspark: ?*const DsparkW, built: BuiltBytes) void {
    const gb = struct {
        fn of(b: u64) f64 {
            return @as(f64, @floatFromInt(b)) / 1e9;
        }
    }.of;
    const a = memoryAudit(gpa, owned, dspark) catch |e| return log.warn("[dsv41-mem] audit failed: {s}\n", .{@errorName(e)});
    log.info("[dsv41-mem] owned {d:.2} GB in {d} regions (built here: DSpark storage {d:.2}, f32 widenings {d:.2}, shared stacks {d:.2}), MLX-owned weights {d:.2} GB in {d} arrays ({d} of 1 MiB or more), in the engine's pool {d:.4} GB in {d} arrays, refused {d}\n", .{
        gb(model_mod.shared().owned_bytes.load(.monotonic)), model_weights.ownedRegionCount(), gb(built.ragged), gb(built.widened), gb(built.stacks),
        gb(a.mlx_bytes),                                     a.mlx_arrays,                     a.mlx_large,      gb(a.pool_bytes),  a.pool_arrays,
        model_mod.shared().refused_imports.load(.monotonic),
    });
}

test "L4 differential parity: EngramPreload async loadResidentScales matches synchronous openTable+loadResidentScales byte-for-byte" {
    const testing = std.testing;
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const rows: usize = 64;
    const head_dim: u32 = 64; // sdim = 2
    const w_bytes = rows * head_dim;
    const s_bytes = rows * (head_dim / 32);
    const data = try a.alloc(u8, (w_bytes + s_bytes) * 2);
    defer a.free(data);
    var rng = std.Random.DefaultPrng.init(0xe46a_0004);
    rng.random().bytes(data);

    const hdr = std.fmt.comptimePrint(
        "{{\"layers.1.engram.embed.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[64,64],\"data_offsets\":[0,{d}]}},\"layers.1.engram.embed.scale\":{{\"dtype\":\"F8_E8M0\",\"shape\":[64,2],\"data_offsets\":[{d},{d}]}},\"layers.14.engram.embed.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[64,64],\"data_offsets\":[{d},{d}]}},\"layers.14.engram.embed.scale\":{{\"dtype\":\"F8_E8M0\",\"shape\":[64,2],\"data_offsets\":[{d},{d}]}}}}",
        .{ w_bytes, w_bytes, w_bytes + s_bytes, w_bytes + s_bytes, 2 * w_bytes + s_bytes, 2 * w_bytes + s_bytes, 2 * (w_bytes + s_bytes) },
    );
    const raw = try a.alloc(u8, 8 + hdr.len + data.len);
    defer a.free(raw);
    std.mem.writeInt(u64, raw[0..8], hdr.len, .little);
    @memcpy(raw[8..][0..hdr.len], hdr);
    @memcpy(raw[8 + hdr.len ..], data);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = raw });

    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];

    var geom: engram_core.Geometry = .{
        .n = 2,
        .head_dim = head_dim,
        .compressed_vocab = 64,
        .pad_id = 0,
    };
    geom.layers[0] = 1;
    geom.layers[1] = 14;
    geom.rows[0] = rows;
    geom.rows[1] = rows;

    const forced_plan: engram_core.HostPlan = .{
        .cache_rows_per_table = rows,
        .resident_scales = true,
        .row_cache_bytes = 0,
        .scale_bytes = s_bytes * 2,
    };
    const preload = try EngramPreload.startWithPlan(a, geom, dir, forced_plan, true);
    defer preload.deinit();
    preload.join();
    try testing.expect(preload.open_err == null);
    try testing.expect(preload.scale_err == null);

    for (0..2) |i| {
        var sync_tab = try engram.openTable(a, dir, geom.layers[i], rows, head_dim);
        defer sync_tab.close();
        try sync_tab.loadResidentScales(a);
        const async_tab = preload.tables[i].?;
        try testing.expect(sync_tab.hasResidentScales());
        try testing.expectEqual(sync_tab.hasResidentScales(), async_tab.hasResidentScales());
        try testing.expectEqual(sync_tab.residentScaleBytes(), async_tab.residentScaleBytes());
        try testing.expectEqualSlices(u8, sync_tab.scales_buf.?.data, async_tab.scales_buf.?.data);
    }

    var bad_geom = geom;
    bad_geom.layers[1] = 99;
    const bad = try EngramPreload.startWithPlan(a, bad_geom, dir, forced_plan, true);
    defer bad.deinit();
    try testing.expect(bad.open_err != null);
}
