//! DeepSeek-V4.1-Flash MLA attention, KV compression, sparse indexer, joined-row decode attention,
//! DSpark stage attention, and TP vocabulary shard stitching.
//!
//! Tier-1 leaf of the `src/dsv41/` model split: imports Tier-0 (`dsv41_weights.zig`) and existing leaves;
//! never imports peer `dsv41_moe.zig`, `dsv41_model.zig`, Tier-3 orchestrators, or upper modules.
const std = @import("std");
const shared_cell = @import("../shared_cell.zig");
const mlx = @import("../tensor.zig");
const cfg_mod = @import("dsv41_config.zig");
const sc_mod = @import("dsv41_scope.zig");
const qat_mod = @import("dsv41_qat.zig");
const kernels = @import("dsv41_kernels.zig");
const device = @import("sushi_device");
const mla_joined = @import("dsv41_mla_joined.zig");
const exl3 = @import("sushi_trellis");
const store_mod = @import("dsv41_store.zig");
const loop_mod = @import("dsv41_loop.zig");
const loop_ops = @import("../tensor/loop_ops.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const core = @import("../tensor/core.zig");
const tp = @import("../tp_types.zig");
const w_mod = @import("dsv41_weights.zig");
const types = @import("dsv41_types.zig");
const dsv41_offload = @import("dsv41_offload.zig");
const rep_stage = @import("../rep_stage.zig");

const A = sc_mod.A;
const S = sc_mod.S;
const Scope = sc_mod.Scope;
const none = sc_mod.none;
const dim = sc_mod.dim;
const ci = sc_mod.ci;
const Config = cfg_mod.Config;
const Rows = store_mod.Rows;
const State = store_mod.State;

const Lin = w_mod.Lin;
const Layer = w_mod.Layer;
const Rope = w_mod.Rope;
const Trace = w_mod.Trace;
const Shared = w_mod.Shared;
const TapId = w_mod.TapId;
const NARROW_ROWS = w_mod.NARROW_ROWS;
const JOINED_NARROW_ROWS = w_mod.JOINED_NARROW_ROWS;

/// Keep common attention metadata local while accepting larger spans and batches.
fn scratch(comptime T: type, allocator: std.mem.Allocator, local: []T, n: usize) ![]T {
    return if (n <= local.len) local[0..n] else allocator.alloc(T, n);
}

/// Index keys scored per matmul: `[rows, index_heads, tile]` in f32.
const INDEX_TILE: usize = 4096;
/// Keys one pass of a wide span's streamed top-k scores (`indexStream`).
pub const INDEX_STREAM_TILE: usize = types.INDEX_STREAM_TILE;
pub const SharedState = struct {
    index_streams: std.atomic.Value(usize) = .init(0),
    attn_full_span_override: ?bool = null,
};
pub const state_cell = shared_cell.SharedOwned(.dsv41_forward, SharedState, "dsv41_mla_state", .{});
pub inline fn shared() *SharedState {
    return state_cell.get();
}

/// Index top-ks streamed over key tiles since the process began.
pub fn indexStreams() usize {
    return shared().index_streams.load(.monotonic);
}

/// The smallest tile `indexStream` takes on keys of `act` with config `cfg`: whole key tiles of the kernel and whole candidate blocks.
pub fn indexStreamTileMin(cfg: *const Config, act: mlx.mlx_dtype) usize {
    const step = kernels.indexKeyTile(act);
    const bs: usize = if (cfg.cand_source >= 0) cfg.cand_block_size else 0;
    var tile = step;
    while (bs > 0 and tile % bs != 0) tile += step;
    return tile;
}

/// Read-only view of `Model` carried into attention and indexer operations so `dsv41_mla.zig` stays strictly below `dsv41_model.zig`.
pub const AttnCtx = types.AttnCtx;

fn tapInput(ctx: AttnCtx, layer: usize, kind: TapId, x: A) !void {
    if (ctx.tap) |t| try t.callInput(layer, kind, x);
}

fn qatIf(sc: *Scope, ctx: AttnCtx, x: A, mode: qat_mod.Qat, group: usize) !A {
    return if (ctx.qat_on) qat_mod.qat(sc, x, mode, group) else x;
}

/// The tail of `x` rotated at `pos` (`inverse` turns it back) and, with the QAT round trips on, `qat`'s round trip,
/// in `x`'s dtype or `out_dt`: one kernel, or the op chain.
pub fn ropeQ(sc: *Scope, ctx: AttnCtx, x: A, freqs: A, pos: A, inverse: bool, qat: kernels.RopeQat, out_dt: ?mlx.mlx_dtype) !A {
    const rd = ctx.cfg.rope_dim;
    if (ctx.fusedOn(sc)) return kernels.ropeTail(sc, x, freqs, pos, rd, inverse, if (ctx.qat_on) qat else .none, out_dt);
    const r = try qat_mod.rotate(sc, x, freqs, pos, rd, inverse);
    const q = switch (qat) {
        .none => r,
        .fp8_ue8m0 => try qatIf(sc, ctx, r, .fp8_ue8m0, 32),
        .fp4_ue8m0 => try qatIf(sc, ctx, r, .fp4_ue8m0, 32),
        .fp4_e4m3 => try qatIf(sc, ctx, r, .fp4_e4m3, 16),
    };
    return if (out_dt) |dt| sc.astype(q, dt) else q;
}

/// Whether the f32 kernel sums `l` over the rows `x`: a dense weight at decode or joined-decode width (`<= 32`).
fn denseNarrow(fused: bool, l: *const Lin, x: A) bool {
    return fused and l.stq == null and l.s.ctx == null and dim(x, 0) <= JOINED_NARROW_ROWS and kernels.denseF32xFits(dim(l.w, 0), dim(l.w, 1));
}

/// `x` (f32) through `l`: a dense weight at decode width is summed in f32 by the kernel, as the reference does after
/// widening it; MLX's f32 matmul carries noise of its own.
fn denseLin(sc: *Scope, ctx: AttnCtx, l: *const Lin, x: A) !A {
    if (denseNarrow(ctx.fusedOn(sc), l, x)) return kernels.denseF32x(sc, x, l.w);
    return l.apply(sc, x);
}

/// The indexer's head weights of the rows `x`, in x's dtype. At decode width the kernel sums them: MLX's matmul runs
/// one row on another kernel than several, so a row would not keep its bytes across widths.
pub fn indexWeights(sc: *Scope, fused: bool, l: *const Lin, x: A) !A {
    if (denseNarrow(fused, l, x)) return kernels.denseF32x(sc, x, l.w);
    return l.apply(sc, x);
}

/// Appends compressed rows `rot` to layer `li`'s store: into the SSD offload runtime when `st` is
/// offload-backed (packed FP4 rows at logical `rows.used`, which still advances so verify rollback
/// counts line up), else the local packed store as stock. Non-packed offload rows fall through to
/// the local append (offload only carries the packed FP4 store).
fn appendCompRow(sc: *Scope, ctx: AttnCtx, st: *State, li: usize, ls: *store_mod.LState, rot: A) !void {
    if (st.offload_rt) |rt| {
        if (ls.comp) |*rows| {
            if (rows.pack) |pk| {
                if (pk.mode == .sym_i8) return error.Dsv41OffloadInvalidLayer;
                const n = dim(rot, 0);
                if (n == 0) return;
                const p = try qat_mod.packFp4(sc, try sc.astype(rot, rows.dtype), pk.mode, pk.group);
                const ord = dsv41_offload.kvSourceOrdinal(ctx.cfg, li) orelse return error.Dsv41OffloadInvalidLayer;
                const slot: u8 = if (plan_api.current().mode == .dry or core.dryOn()) 0 else (try st.ensureOffloadSlot()) orelse return error.Dsv41OffloadNoSlot;
                try rt.appendComp(sc, slot, ord, p.codes, p.scales, rows.used);
                rows.used += n;
                return;
            }
        }
    }
    try ls.comp.?.append(sc, rot);
}

/// A KV source's compressor: pools each completed group of `ratio` tokens into one latent (a softmax
/// gate in f32 above ratio 1), publishes index keys from the latent before rope when this layer owns
/// them, then ropes the latent at its group's first position and stores it fp4-simulated.
/// `kv_in`: a ratio-1 compressor's projection of `x` when the stacked attention bank made it, else none.
/// `pre_proj`: a ratio>1 compressor's `{ kv, gate }` projections already computed across joined rows, else null.
pub fn compress(sc: *Scope, ctx: AttnCtx, st: *State, li: usize, x: A, p0: usize, kv_in: A, sh: *Shared, pre_proj: ?[2]A) !void {
    const c = ctx.cfg;
    const ly = &ctx.layers[li];
    const cw = &ly.comp.?;
    const ls = &st.layers[li];
    const r: usize = ly.ratio;
    var latent: A = undefined;
    var g0: usize = p0;
    const rows = dim(x, 0);
    var groups: usize = rows;
    if (r == 1) {
        latent = try sc.rms(if (kv_in.ctx != null) kv_in else try cw.wkv.apply(sc, x), cw.norm, c.eps);
    } else {
        const hd = c.head_dim;
        var proj: [2]A = undefined;
        if (pre_proj) |pp| {
            proj = pp;
        } else {
            const xf = try sc.astype(x, .float32);
            if (cw.shared != null and dim(xf, 0) <= @as(usize, @intCast(exl3.project_rows.rowsMax(sc.rows))))
                try w_mod.sharedApply(sc, cw.shared.?, cw.wkv.stq.?.dec, xf, &proj)
            else
                proj = .{ try denseLin(sc, ctx, &cw.wkv, xf), try denseLin(sc, ctx, &cw.wgate.?, xf) };
        }
        var kv = proj[0];
        var gate = proj[1];
        var pend_rows: usize = 0;
        if (ls.pend_kv.ctx != null) {
            pend_rows = dim(ls.pend_kv, 0);
            kv = try sc.concat(&.{ ls.pend_kv, kv }, 0);
            gate = try sc.concat(&.{ ls.pend_gate, gate }, 0);
        }
        const total = dim(kv, 0);
        groups = total / r;
        const full = groups * r;
        // Both slices before either leaves the scope: a failed second one leaves the first to the scope.
        const tail: [2]mlx.mlx_array = if (full < total) .{ try sc.slice(kv, 0, full, total), try sc.slice(gate, 0, full, total) } else .{ none, none };
        // Save verify snapshots into `st.verify_pend_*` BEFORE mutating `ls.pend_*` so a mid-layer error never
        // wipes `ls.pend_*` while `v.pend_kv[li]` is still unset.
        if (st.verify) |*v| {
            if (v.pend_kv[li].ctx != null) _ = mlx.mlx_array_free(v.pend_kv[li]);
            if (v.pend_gate[li].ctx != null) _ = mlx.mlx_array_free(v.pend_gate[li]);
            v.pend_kv[li] = none;
            v.pend_gate[li] = none;
            const vslack = cfg_mod.verifySlack();
            try store_mod.writeFixed(&st.verify_pend_kv[li], kv, &.{ ci(r - 1 + vslack), ci(hd) }, sc.s);
            try store_mod.writeFixed(&st.verify_pend_gate[li], gate, &.{ ci(r - 1 + vslack), ci(hd) }, sc.s);
            v.pend_kv[li] = try store_mod.headRows(st.verify_pend_kv[li].?, total, sc.s);
            v.pend_gate[li] = store_mod.headRows(st.verify_pend_gate[li].?, total, sc.s) catch |e| {
                _ = mlx.mlx_array_free(v.pend_kv[li]);
                v.pend_kv[li] = none;
                return e;
            };
        }
        // Free open views first so fixed owners stay sole (`refs == 1`) before in-place write.
        if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
        if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
        ls.pend_kv = none;
        ls.pend_gate = none;
        if (full < total) {
            try store_mod.writeFixed(&ls.pend_kv_buf, tail[0], &.{ ci(r - 1), ci(hd) }, sc.s);
            try store_mod.writeFixed(&ls.pend_gate_buf, tail[1], &.{ ci(r - 1), ci(hd) }, sc.s);
            ls.pend_kv = try store_mod.headRows(ls.pend_kv_buf.?, total - full, sc.s);
            ls.pend_gate = store_mod.headRows(ls.pend_gate_buf.?, total - full, sc.s) catch |e| {
                _ = mlx.mlx_array_free(ls.pend_kv);
                ls.pend_kv = none;
                return e;
            };
        }
        if (groups == 0) return;
        g0 = (p0 - pend_rows) / r;
        if (ctx.fusedOn(sc) and kernels.compressPoolRmsFits(hd, groups, r, ctx.act)) {
            latent = try kernels.compressPoolRms(sc, try sc.slice(kv, 0, 0, full), try sc.slice(gate, 0, 0, full), cw.norm, groups, r, c.eps, ctx.act);
        } else {
            const kg = try sc.reshape(try sc.slice(kv, 0, 0, full), &.{ ci(groups), ci(r), ci(hd) });
            const gg = try sc.reshape(try sc.slice(gate, 0, 0, full), &.{ ci(groups), ci(r), ci(hd) });
            const pooled = try sc.sum(try sc.mul(kg, try sc.softmax(gg, 1)), 1, false);
            latent = try sc.rms(try sc.astype(pooled, ctx.act), cw.norm, c.eps);
        }
    }
    const pos = try sh.pos(sc, g0 * r, groups, r);
    const rope = ctx.rope_yarn.freqs;
    if (ly.idx) |*iw| if (iw.wk) |*wk| {
        try tapInput(ctx, li, .index_latent, latent);
        var k = try sc.rms(try wk.apply(sc, latent), iw.k_norm, c.eps);
        k = try ropeQ(sc, ctx, k, rope, pos, false, .fp4_ue8m0, null);
        try ls.idx_k.?.append(sc, k);
    };
    const comp_qat: kernels.RopeQat = if (ctx.cfg.comp_i8 and !ctx.cfg.comp_i8_keep_fp4_qat) .none else .fp4_e4m3;
    const rot = try ropeQ(sc, ctx, latent, rope, pos, false, comp_qat, null);
    try appendCompRow(sc, ctx, st, li, ls, rot);
    sh.clearUnpackedAll();
}

/// Level one of the two-level top-k: the `kb` highest-scoring blocks of `bs` index groups per query
/// (`scores` `[L, nb]`, unreachable groups -inf; `lens` `[L, 1]` int32 the groups each query sees),
/// the block holding the query's newest group pinned. A bool mask over `nb`, or none when every
/// block is kept.
pub fn candidateBlocks(sc: *Scope, fused: bool, trace: ?*Trace, li: usize, scores: A, lens: A, bs: usize, kb: usize) !A {
    if ((dim(scores, 1) + bs - 1) / bs <= kb) return none;
    const pinned = fused and mlx.streamIsGpu(sc.s) and trace == null;
    const blocks = if (pinned) try kernels.blockMaxPin(sc, scores, lens, bs) else try blockMax(sc, scores, bs);
    return candidateMask(sc, fused, trace, li, blocks, lens, bs, kb, pinned);
}

/// The highest score of each block of `bs` keys of `scores` `[L, nb]`: `[L, ceil(nb / bs)]`.
fn blockMax(sc: *Scope, scores: A, bs: usize) !A {
    const L = dim(scores, 0);
    const nb = dim(scores, 1);
    const n_blocks = (nb + bs - 1) / bs;
    var padded = scores;
    if (n_blocks * bs > nb) padded = try sc.concat(&.{ scores, try sc.broadcast(try sc.f(-std.math.inf(f32)), &.{ ci(L), ci(n_blocks * bs - nb) }) }, -1);
    return sc.max(try sc.reshape(padded, &.{ ci(L), ci(n_blocks), ci(bs) }), -1, false);
}

/// `candidateBlocks` as the picked block ids `[L, kb]` int32 (ascending, -1 = a block no query reaches), or none when
/// every block is kept.
pub fn candidateBlockIds(sc: *Scope, fused: bool, trace: ?*Trace, li: usize, scores: A, lens: A, bs: usize, kb: usize) !A {
    if ((dim(scores, 1) + bs - 1) / bs <= kb) return none;
    const pinned = fused and mlx.streamIsGpu(sc.s) and trace == null;
    const blocks = if (pinned) try kernels.blockMaxPin(sc, scores, lens, bs) else try blockMax(sc, scores, bs);
    const p = try candidatePicks(sc, fused, trace, li, blocks, lens, bs, kb, pinned);
    return sc.where(p.reach, p.chosen, try sc.i(-1));
}

fn candidateBlockIdsKnownReach(sc: *Scope, fused: bool, scores: A, lens: A, bs: usize, kb: usize) !A {
    if ((dim(scores, 1) + bs - 1) / bs <= kb) return none;
    const blocks = try kernels.blockMaxPin(sc, scores, lens, bs);
    return w_mod.topkRows(sc, fused, blocks, kb);
}

/// `candidateBlocks` from the block maxima `blocks_in` `[L, n_blocks]`, more than `kb` of them.
fn candidateMask(sc: *Scope, fused: bool, trace: ?*Trace, li: usize, blocks_in: A, lens: A, bs: usize, kb: usize, pinned: bool) !A {
    const p = try candidatePicks(sc, fused, trace, li, blocks_in, lens, bs, kb, pinned);
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_put_along_axis(&o, try sc.zeros(&.{ ci(dim(blocks_in, 0)), ci(dim(blocks_in, 1)) }, .bool_), p.chosen, p.reach, -1, sc.s), &o);
}

const CandPicks = struct { chosen: A, reach: A };

/// The `kb` blocks of the maxima `blocks_in` `[L, n_blocks]` a query keeps (the one holding its newest group pinned), and
/// which of them it reaches.
fn candidatePicks(sc: *Scope, fused: bool, trace: ?*Trace, li: usize, blocks_in: A, lens: A, bs: usize, kb: usize, pinned: bool) !CandPicks {
    const n_blocks = dim(blocks_in, 1);
    const ninf = try sc.f(-std.math.inf(f32));
    var blocks = blocks_in;
    if (!pinned) {
        const last = try sc.op1(mlx.mlx_floor, try sc.div(try sc.astype(try sc.sub(lens, try sc.i(1)), .float32), try sc.f(@floatFromInt(bs))));
        const bidx = try sc.astype(try sc.reshape(try sc.arange(0, n_blocks), &.{ 1, ci(n_blocks) }), .float32);
        blocks = try sc.where(try sc.op2(mlx.mlx_equal, bidx, last), try sc.f(std.math.inf(f32)), blocks);
    }
    const chosen = try w_mod.topkRows(sc, fused, blocks, kb);
    if (trace) |t| {
        try t.put("cand_scores_{d}", .{li}, blocks);
        try t.put("cand_idx_{d}", .{li}, chosen);
    }
    return .{ .chosen = chosen, .reach = try sc.op2(mlx.mlx_greater, try sc.takeAlong(blocks, chosen, -1), ninf) };
}

/// The indexer's scores `[Ls, nb]` of `q` (f32 `[Ls, ih, ihd]`) against `keys`: sum over heads of the weight (the
/// projection `w` times `wscale`) times relu(q . k), -inf past the groups a query sees. A kernel for a few rows, the
/// matrix kernel for a wide block, else the op chain over key tiles.
pub fn indexScores(sc: *Scope, fused: bool, q: A, keys: A, w: A, wscale: f32, p0: usize, r: usize) !A {
    const Ls = dim(q, 0);
    const nb = dim(keys, 0);
    const ih = dim(q, 1);
    const ihd = dim(q, 2);
    if (fused and mlx.streamIsGpu(sc.s) and nb > 0) {
        if (Ls <= NARROW_ROWS and ih * ihd <= 8192) return kernels.indexScores(sc, q, keys, w, wscale, p0, r);
        if (kernels.indexTileFits(ih, ihd, nb)) return kernels.indexScoresTile(sc, q, keys, w, wscale, p0, r, 0);
    }
    const weights = try sc.mul(try sc.astype(w, .float32), try sc.f(wscale));
    const keysf = try sc.astype(keys, .float32);
    const q2 = try sc.reshape(q, &.{ ci(Ls * ih), ci(ihd) });
    const zero = try sc.f(0);
    var tiles: std.ArrayList(A) = .empty;
    defer tiles.deinit(sc.a);
    var t0: usize = 0;
    while (t0 < nb) : (t0 += INDEX_TILE) {
        const t1 = @min(nb, t0 + INDEX_TILE);
        const dots = try sc.reshape(try sc.matmul(q2, try sc.t2(try sc.slice(keysf, 0, t0, t1))), &.{ ci(Ls), ci(ih), ci(t1 - t0) });
        const rel = try sc.maximum(dots, zero);
        try tiles.append(sc.a, try sc.sum(try sc.mul(rel, try sc.expand(weights, 2)), 1, false));
    }
    const scores = try sc.concat(tiles.items, -1);
    const lens_h = try sc.a.alloc(i32, Ls);
    defer sc.a.free(lens_h);
    for (lens_h, 0..) |*v, i| v.* = @intCast((p0 + i + 1) / r);
    const lens = try sc.ints(lens_h, &.{ ci(Ls), 1 });
    return sc.where(try sc.lt(try sc.reshape(try sc.arange(0, nb), &.{ 1, ci(nb) }), lens), scores, try sc.f(-std.math.inf(f32)));
}

/// What `indexStream` returns: the top-k key ids per query (ascending) and the candidate-block mask, or none.
pub const Streamed = struct { idx: A, cand: A };

/// A running top-k of `[L, k]` ids and values, folded over tiles of scores whose columns arrive in id order.
const Running = struct {
    ids: A = none,
    vals: A = none,

    fn free(self: *Running) void {
        if (self.ids.ctx != null) _ = mlx.mlx_array_free(self.ids);
        if (self.vals.ctx != null) _ = mlx.mlx_array_free(self.vals);
        self.* = .{};
    }

    /// The running set with the top-`k` of `scores` (columns are ids `base` on) folded in, as handles outliving `ts`.
    /// The running ids all precede the tile's and both lists ascend, so a tie on the merged row goes to the lower id
    /// as on the whole row.
    fn folded(self: *const Running, ts: *Scope, scores: A, base: usize, k: usize) !Running {
        const local = try kernels.topkIndices(ts, scores, @min(k, dim(scores, 1)));
        var ids = try ts.add(local, try ts.i(ci(base)));
        var vals = try ts.takeAlong(scores, local, -1);
        if (self.ids.ctx != null) {
            ids = try ts.concat(&.{ self.ids, ids }, -1);
            vals = try ts.concat(&.{ self.vals, vals }, -1);
            const keep = try kernels.topkIndices(ts, vals, @min(k, dim(vals, 1)));
            ids = try ts.takeAlong(ids, keep, -1);
            vals = try ts.takeAlong(vals, keep, -1);
        }
        return .{ .ids = ts.out(ids), .vals = ts.out(vals) };
    }
};

/// The `k` best keys per query of `nb` index keys, scored `tile` keys at a time by the matrix kernel and folded into a
/// running top-k, so no `[Ls, nb]` scores exist: the picks are the whole row's, bit for bit. `mask` (a candidate-block
/// mask or none) keeps only its blocks of `bs` keys. With `kb` > 0 it also returns this layer's candidate mask, the
/// same fold over the block maxima (`lens` pins each query's newest block as `candidateMask` does).
pub fn indexStream(sc: *Scope, rows: *const Rows, nb: usize, q: A, w: A, wscale: f32, p0: usize, r: usize, k: usize, tile: usize, mask: A, bs: usize, kb: usize, lens: A) !Streamed {
    return indexStreamMode(sc, rows, nb, q, w, wscale, p0, r, k, tile, mask, bs, kb, lens, false, false);
}

fn indexStreamMode(sc: *Scope, rows: *const Rows, nb: usize, q: A, w: A, wscale: f32, p0: usize, r: usize, k: usize, tile: usize, mask: A, bs: usize, kb: usize, lens: A, ids_only: bool, wide_nax: bool) !Streamed {
    std.debug.assert(tile % kernels.indexKeyTile(rows.dtype) == 0 and (bs == 0 or tile % bs == 0));
    const n_blocks = if (bs > 0) (nb + bs - 1) / bs else 0;
    const q_cast = try sc.astype(q, if (wide_nax) .bfloat16 else rows.dtype);
    var picks = Running{};
    defer picks.free();
    var blocks = Running{};
    defer blocks.free();
    var t0: usize = 0;
    while (t0 < nb) : (t0 += tile) {
        const t1 = @min(nb, t0 + tile);
        var ts = sc.child();
        defer ts.deinit();
        var scores = if (wide_nax)
            try kernels.indexScoresWideNax(&ts, q_cast, try ts.slice(rows.buf.array, 0, t0, t1), try ts.slice(rows.sbuf.array, 0, t0, t1), w, wscale, p0, r, t0)
        else
            try kernels.indexScoresTile(&ts, q_cast, try rows.rowsIn(&ts, t0, t1), w, wscale, p0, r, t0);
        var next_blocks = Running{};
        errdefer next_blocks.free();
        if (kb > 0) {
            var piece = try blockMax(&ts, scores, bs);
            const last = try ts.op1(mlx.mlx_floor, try ts.div(try ts.astype(try ts.sub(lens, try ts.i(1)), .float32), try ts.f(@floatFromInt(bs))));
            const bidx = try ts.astype(try ts.reshape(try ts.arange(t0 / bs, t0 / bs + dim(piece, 1)), &.{ 1, ci(dim(piece, 1)) }), .float32);
            piece = try ts.where(try ts.op2(mlx.mlx_equal, bidx, last), try ts.f(std.math.inf(f32)), piece);
            next_blocks = try blocks.folded(&ts, piece, t0 / bs, kb);
        }
        if (mask.ctx != null) {
            var o = mlx.mlx_array_new();
            const rep = try ts.res(mlx.mlx_repeat_axis(&o, try ts.slice(mask, -1, t0 / bs, (t1 + bs - 1) / bs), ci(bs), -1, ts.s), &o);
            scores = try ts.where(try ts.slice(rep, -1, 0, t1 - t0), scores, try ts.f(-std.math.inf(f32)));
        }
        var next = try picks.folded(&ts, scores, t0, k);
        errdefer next.free();
        const done = [_]A{ next.ids, next.vals, next_blocks.ids, next_blocks.vals };
        const ev = if (kb > 0) &done else done[0..2];
        // On Cooler, submitting the pass frees the tile's pool buffers for the next tile without draining the GPU.
        try w_mod.submitAll(ev);
        picks.free();
        picks = next;
        if (kb > 0) {
            blocks.free();
            blocks = next_blocks;
        }
    }
    const idx = try sc.keep(picks.ids);
    picks.ids = none;
    if (kb == 0) return .{ .idx = idx, .cand = none };
    const reach = try sc.op2(mlx.mlx_greater, blocks.vals, try sc.f(-std.math.inf(f32)));
    if (ids_only) return .{ .idx = idx, .cand = try sc.where(reach, blocks.ids, try sc.i(-1)) };
    var o = mlx.mlx_array_new();
    const cand = try sc.res(mlx.mlx_put_along_axis(&o, try sc.zeros(&.{ ci(dim(lens, 0)), ci(n_blocks) }, .bool_), blocks.ids, reach, -1, sc.s), &o);
    return .{ .idx = idx, .cand = cand };
}

/// Precomputed indexer queries and head weights sliced from a joined layer's shared projections.
const PreIdx = struct { q: A, wts: A };

/// Effective sliding-window length for the active pass (`q = 0` keeps `c.window`, `q >= 1` caps at `sh.loop_window`).
fn effWindow(c: *const Config, sh: *const Shared) usize {
    return loop_mod.extraRingWindow(c.window, sh.loop_window);
}

/// Streamed top-k over the contiguous tail slice `[key_lo, key_lo + tail_nb)` for `SUSHI_LOOP_RING_WINDOW > 0`
/// on wide prefill chunks (`tail_nb > index_stream_tile`), returning local indices in `[0, tail_nb)`.
fn indexStreamWindowed(
    sc: *Scope,
    rows: *const Rows,
    key_lo: usize,
    tail_nb: usize,
    q: A,
    w: A,
    wscale: f32,
    p0_eff: usize,
    r: usize,
    k: usize,
    tile: usize,
    row_lo_local: A,
    wide_nax: bool,
) !A {
    std.debug.assert(tile % kernels.indexKeyTile(rows.dtype) == 0);
    const q_cast = try sc.astype(q, if (wide_nax) .bfloat16 else rows.dtype);
    var picks = Running{};
    defer picks.free();
    var t0: usize = 0;
    while (t0 < tail_nb) : (t0 += tile) {
        const t1 = @min(tail_nb, t0 + tile);
        var ts = sc.child();
        defer ts.deinit();
        var scores = if (wide_nax)
            try kernels.indexScoresWideNax(&ts, q_cast, try ts.slice(rows.buf.array, 0, key_lo + t0, key_lo + t1), try ts.slice(rows.sbuf.array, 0, key_lo + t0, key_lo + t1), w, wscale, p0_eff, r, t0)
        else
            try kernels.indexScoresTile(&ts, q_cast, try rows.rowsIn(&ts, key_lo + t0, key_lo + t1), w, wscale, p0_eff, r, t0);
        if (row_lo_local.ctx != null) {
            const cols = try ts.reshape(try ts.arange(t0, t1), &.{ 1, ci(t1 - t0) });
            scores = try ts.where(try ts.ge(cols, row_lo_local), scores, try ts.f(-std.math.inf(f32)));
        }
        var next = try picks.folded(&ts, scores, t0, k);
        errdefer next.free();
        const done = [_]A{ next.ids, next.vals };
        try w_mod.submitAll(&done);
        picks.free();
        picks = next;
    }
    const idx = try sc.keep(picks.ids);
    picks.ids = none;
    return idx;
}

/// The top-`index_topk` compressed groups each of a span's queries keeps (`[Ls, k]` int32, -1 = none),
/// scored against the latest index-key owner's keys. The candidate source also publishes its pinned
/// blocks in `cand`; later index sources score only inside them.
/// `keys_end`: the position the scanned keys end at, `p0 + Ls` but for a row shard, which scores its span's keys.
fn indexer(sc: *Scope, ctx: AttnCtx, st: *State, li: usize, x: A, qr: A, p0: usize, keys_end: usize, cand: *A, sh: *Shared, pre: ?PreIdx) !A {
    const c = ctx.cfg;
    const Ls = dim(if (pre) |p| p.q else x, 0);
    const r: usize = ctx.ratio(li);
    const nb = keys_end / r;
    const ih = c.index_heads;
    const ihd = c.index_head_dim;
    const iw = &ctx.layers[li].idx.?;
    const owner = c.latest(li, Config.isOwner);
    const rows = &st.layers[owner].idx_k.?;
    const q = if (pre) |p| p.q else blk: {
        const pos = try sh.pos(sc, p0, Ls, 1);
        break :blk try ropeQ(sc, ctx, try sc.reshape(try iw.wq_b.apply(sc, qr), &.{ ci(Ls), ci(ih), ci(ihd) }), ctx.rope_yarn.freqs, pos, false, .fp4_ue8m0, .float32);
    };
    const wscale = 1.0 / @sqrt(@as(f32, @floatFromInt(ihd))) / @sqrt(@as(f32, @floatFromInt(ih)));
    const wts = if (pre) |p| p.wts else try indexWeights(sc, ctx.fusedOn(sc), &iw.weights_proj, x);

    // Opt-in sliding/capped KV window for extra loop passes (q >= 1): scan only the contiguous tail
    // `[key_lo, nb)` covering each query's last `sh.loop_window` tokens, slashing indexer scan bandwidth
    // at 32k-128k without touching `q = 0` or mutating `cand`.
    if (sh.loop_window > 0 and p0 + Ls > @as(usize, sh.loop_window)) {
        const win_tok: usize = @intCast(sh.loop_window);
        const key_lo: usize = ((p0 + 1) -| win_tok) / r;
        const tail_nb: usize = nb - key_lo;
        const p0_eff: usize = p0 - key_lo * r;
        const tail_kk: usize = @min(c.index_topk, tail_nb);
        const lens_eff = try sh.lens(sc, p0_eff, Ls, r);
        const row_lo_local: A = if (Ls > 1) blk: {
            var lo_h_local: [mla_joined.max_joined_rows]i32 = undefined;
            const lo_h = try scratch(i32, sc.a, &lo_h_local, Ls);
            defer if (lo_h.len > lo_h_local.len) sc.a.free(lo_h);
            for (lo_h, 0..) |*v, i| v.* = @intCast(((p0 + i + 1) -| win_tok) / r - key_lo);
            break :blk try sc.ints(lo_h, &.{ ci(Ls), 1 });
        } else none;
        var local_picked: A = undefined;
        const wide_nax = indexWideNaxOn(sc, ctx, rows, Ls, q);
        if (streamsIndex(sc, ctx, Ls, tail_nb)) {
            _ = shared().index_streams.fetchAdd(1, .monotonic);
            const raw_idx = try indexStreamWindowed(sc, rows, key_lo, tail_nb, q, wts, wscale, p0_eff, r, tail_kk, ctx.index_stream_tile, row_lo_local, wide_nax);
            local_picked = try sc.where(try sc.lt(raw_idx, lens_eff), raw_idx, try sc.i(-1));
        } else {
            const packed_scan = rows.pack != null and narrowIndex(sc, ctx, Ls, tail_nb);
            var scores = if (packed_scan) blk: {
                const pk = rows.pack.?;
                const keys = try sc.slice(rows.buf.array, 0, key_lo, nb);
                const key_scales = try sc.slice(rows.sbuf.array, 0, key_lo, nb);
                break :blk if (indexNaxOn(ctx, pk, q, tail_nb, false))
                    try kernels.indexScoresPackedNax(sc, q, keys, key_scales, wts, wscale, p0_eff, r, pk.mode, pk.group)
                else
                    try kernels.indexScoresPacked(sc, q, keys, key_scales, wts, wscale, p0_eff, r, pk.mode, pk.group);
            } else if (wide_nax)
                try kernels.indexScoresWideNax(sc, q, try sc.slice(rows.buf.array, 0, key_lo, nb), try sc.slice(rows.sbuf.array, 0, key_lo, nb), wts, wscale, p0_eff, r, 0)
            else
                try indexScores(sc, ctx.fused, q, try rows.rowsIn(sc, key_lo, nb), wts, wscale, p0_eff, r);
            if (row_lo_local.ctx != null) {
                const cols = try sc.reshape(try sc.arange(0, tail_nb), &.{ 1, ci(tail_nb) });
                scores = try sc.where(try sc.ge(cols, row_lo_local), scores, try sc.f(-std.math.inf(f32)));
            }
            const ssh = mlx.getShape(scores);
            if (ctx.fusedOn(sc) and ssh.len == 2 and kernels.topkSplits(@intCast(ssh[0]), @intCast(ssh[1]), tail_kk) == 1) {
                local_picked = try kernels.topkIndicesBelow(sc, try sc.astype(scores, .float32), @intCast(ssh[0]), tail_kk, lens_eff);
            } else {
                const raw_idx = try w_mod.topkRows(sc, ctx.fused, scores, tail_kk);
                local_picked = try sc.where(try sc.lt(raw_idx, lens_eff), raw_idx, try sc.i(-1));
            }
        }
        if (row_lo_local.ctx != null) {
            local_picked = try sc.where(try sc.ge(local_picked, row_lo_local), local_picked, try sc.i(-1));
        }
        const picked = if (key_lo > 0)
            try sc.where(try sc.ge(local_picked, try sc.i(0)), try sc.add(local_picked, try sc.i(ci(key_lo))), local_picked)
        else
            local_picked;
        if (ctx.trace) |t| try t.put("index_idx_{d}", .{li}, picked);
        return picked;
    }

    const lens = try sh.lens(sc, p0, Ls, r);
    const kk = @min(c.index_topk, nb);

    const cs = c.cand_source;
    const is_source = cs >= 0 and li == @as(usize, @intCast(cs));
    const masked = cs >= 0 and li > @as(usize, @intCast(cs)) and cand.ctx != null;
    const bs = if (cs >= 0) c.cand_block_size else 0;
    var idx: A = undefined;
    // The scan's top-k launch gives the picks already masked to each query's groups.
    var below = none;
    const wide_nax = indexWideNaxOn(sc, ctx, rows, Ls, q);
    if (masked and mlx.mlx_array_dtype(cand.*) == .int32 and rows.pack != null) {
        const pk = rows.pack.?;
        const keys = try sc.slice(rows.buf.array, 0, 0, nb);
        const key_scales = try sc.slice(rows.sbuf.array, 0, 0, nb);
        const gather_nc = dim(cand.*, 1) * bs;
        const scores = blk: {
            const rep = rep_stage.enter(.indexer);
            defer rep.end();
            break :blk if (wide_nax)
                try kernels.indexScoresWideGatherNax(sc, q, keys, key_scales, wts, wscale, p0, r, cand.*, bs)
            else if (indexNaxOn(ctx, pk, q, @min(nb, gather_nc), true))
                try kernels.indexScoresGatherNax(sc, q, keys, key_scales, wts, wscale, p0, r, pk.mode, pk.group, cand.*, bs)
            else
                try kernels.indexScoresGather(sc, q, keys, key_scales, wts, wscale, p0, r, pk.mode, pk.group, cand.*, bs);
        };
        idx = try kernels.candidateKeys(sc, try w_mod.topkRows(sc, ctx.fused, scores, kk), cand.*, bs);
    } else if (streamsIndex(sc, ctx, Ls, nb)) {
        _ = shared().index_streams.fetchAdd(1, .monotonic);
        const kb = if (is_source and (nb + bs - 1) / bs > c.cand_blocks) c.cand_blocks else 0;
        const ids_only = kb > 0 and rows.pack != null and ctx.trace == null and (c.cand_blocks -| 1) * bs >= c.index_topk and
            ((wide_nax and nb > kb * bs) or (nb > 2 * kb * bs and indexNaxOn(ctx, rows.pack.?, q, nb, true)));
        const got = try indexStreamMode(sc, rows, nb, q, wts, wscale, p0, r, kk, ctx.index_stream_tile, if (masked) cand.* else none, bs, kb, lens, ids_only, wide_nax);
        if (is_source) {
            if (cand.ctx != null) _ = mlx.mlx_array_free(cand.*);
            cand.* = if (kb > 0) sc.out(got.cand) else none;
        }
        idx = got.idx;
    } else {
        const packed_scan = rows.pack != null and narrowIndex(sc, ctx, Ls, nb);
        var scores = if (packed_scan) blk: { // [Ls, nb]
            const pk = rows.pack.?;
            const keys = try sc.slice(rows.buf.array, 0, 0, nb);
            const key_scales = try sc.slice(rows.sbuf.array, 0, 0, nb);
            const rep = rep_stage.enter(.indexer);
            defer rep.end();
            break :blk if (indexNaxOn(ctx, pk, q, nb, false))
                try kernels.indexScoresPackedNax(sc, q, keys, key_scales, wts, wscale, p0, r, pk.mode, pk.group)
            else
                try kernels.indexScoresPacked(sc, q, keys, key_scales, wts, wscale, p0, r, pk.mode, pk.group);
        } else if (wide_nax) blk: {
            const rep = rep_stage.enter(.indexer);
            defer rep.end();
            break :blk try kernels.indexScoresWideNax(sc, q, try sc.slice(rows.buf.array, 0, 0, nb), try sc.slice(rows.sbuf.array, 0, 0, nb), wts, wscale, p0, r, 0);
        } else blk: {
            const rep = rep_stage.enter(.indexer);
            defer rep.end();
            break :blk try indexScores(sc, ctx.fused, q, try rows.rows(sc, nb), wts, wscale, p0, r);
        };
        if (is_source) {
            // A decode block's later layers score only the picked blocks' keys, so they get the ids; the picks are the
            // masked whole scan's while the blocks hold more reachable keys than a query keeps. Wide prefill also emits
            // ids when `nb` exceeds the candidate window so later layers score only candidate blocks via wide gather.
            const cand_span: u64 = @as(u64, c.cand_blocks) * @as(u64, bs);
            const emit_ids = (packed_scan or (wide_nax and @as(u64, nb) > cand_span)) and
                ctx.trace == null and
                @as(u64, c.cand_blocks -| 1) * @as(u64, bs) >= @as(u64, c.index_topk);
            const picks = if (emit_ids)
                (if (ctx.fused and mlx.streamIsGpu(sc.s) and @as(u64, (p0 + 1) / r) >= cand_span)
                    try candidateBlockIdsKnownReach(sc, ctx.fused, scores, lens, bs, c.cand_blocks)
                else
                    try candidateBlockIds(sc, ctx.fused, ctx.trace, li, scores, lens, bs, c.cand_blocks))
            else
                try candidateBlocks(sc, ctx.fused, ctx.trace, li, scores, lens, bs, c.cand_blocks);
            if (cand.ctx != null) {
                _ = mlx.mlx_array_free(cand.*);
                cand.* = none;
            }
            if (picks.ctx != null) {
                cand.* = if (ctx.activePassFixed()) |pf| if (Ls <= store_mod.slot_row_cap and sh.cand.len == 1 and sh.slot < store_mod.max_joined_slots) blk: {
                    const dt = mlx.mlx_array_dtype(picks);
                    const cap = if (dt == .int32) pf.cand_i32_cap else pf.cand_bool_cap;
                    const buf = if (dt == .int32) &pf.cand_i32[sh.slot] else &pf.cand_bool[sh.slot];
                    if (buf.* == null) break :blk sc.out(picks);
                    break :blk try store_mod.storeFixed(buf, picks, cap, sc.s);
                } else sc.out(picks) else sc.out(picks);
            }
        } else if (masked) {
            var o = mlx.mlx_array_new();
            const rep = try sc.res(mlx.mlx_repeat_axis(&o, cand.*, ci(bs), -1, sc.s), &o);
            scores = try sc.where(try sc.slice(rep, -1, 0, nb), scores, try sc.f(-std.math.inf(f32)));
        }
        const ssh = mlx.getShape(scores);
        if (ctx.fusedOn(sc) and ssh.len == 2 and kernels.topkSplits(@intCast(ssh[0]), @intCast(ssh[1]), kk) == 1)
            below = try kernels.topkIndicesBelow(sc, try sc.astype(scores, .float32), @intCast(ssh[0]), kk, lens)
        else
            idx = try w_mod.topkRows(sc, ctx.fused, scores, kk);
        if (ctx.trace) |t| try t.put("index_scores_{d}", .{li}, scores);
    }
    // proof/dsv41-route/SparseSelectSoundness.lean (skip_mask): omit the upper-bound mask when
    // visible groups already cover kk (preserving extra candidate-block checks when masked).
    const need_lt = if (below.ctx != null) false else !((p0 + 1) / r >= kk and (!masked or (bs > 0 and c.cand_blocks > 0 and (p0 + 1) / r >= c.cand_blocks * bs and (c.cand_blocks -| 1) * bs + 1 >= kk)));
    const picked = if (!need_lt) (if (below.ctx != null) below else idx) else try sc.where(try sc.lt(idx, lens), idx, try sc.i(-1));
    if (ctx.trace) |t| try t.put("index_idx_{d}", .{li}, picked);
    return picked;
}

/// Whether a span's index top-k streams over key tiles: the matrix kernel scores it (so a tile scores the bits of
/// the whole list's columns), the keys outnumber one tile, and no trace wants the whole scores.
fn streamsIndex(sc: *const Scope, ctx: AttnCtx, Ls: usize, nb: usize) bool {
    const c = ctx.cfg;
    return ctx.fusedOn(sc) and ctx.trace == null and !narrowIndex(sc, ctx, Ls, nb) and nb > ctx.index_stream_tile and kernels.indexTileFits(c.index_heads, c.index_head_dim, nb);
}

/// Whether a packed scan of `q` (f32 `[Ls, ih, ihd]`, FP4-rounded where QAT is on) runs on the matrix units.
fn indexNaxOn(ctx: AttnCtx, pk: Rows.Pack, q: A, nb: usize, gather: bool) bool {
    const rows = dim(q, 0);
    // Engage matrix gather scoring at L=1..2 as well whenever candidate keys >= index_nax_keys (e.g. 16,384 keys on layers 24,28,32,36).
    const big = if (gather) (rows >= 3 or nb >= ctx.index_nax_keys) else (rows >= 5 or nb >= ctx.index_nax_keys);
    return big and ctx.index_nax and ctx.qat_on and kernels.indexNaxFits(pk.mode, pk.group, dim(q, 1), dim(q, 2));
}

/// Whether a wide prefill scan (`Ls > NARROW_ROWS`) uses the direct-FP4 NAX indexer (`indexScoresWideNax` / `indexScoresWideGatherNax`).
fn indexWideNaxOn(sc: *const Scope, ctx: AttnCtx, rows: *const Rows, Ls: usize, q: A) bool {
    if (Ls <= NARROW_ROWS) return false;
    const pk = rows.pack orelse return false;
    return kernels.indexWideOn() and ctx.fusedOn(sc) and ctx.index_nax and ctx.qat_on and
        kernels.indexNaxFits(pk.mode, pk.group, dim(q, 1), dim(q, 2));
}

/// Whether `indexScores` runs the scalar kernel (a few rows), which reads packed keys as they are.
fn narrowIndex(sc: *const Scope, ctx: AttnCtx, Ls: usize, nb: usize) bool {
    return ctx.fusedOn(sc) and nb > 0 and Ls <= NARROW_ROWS and ctx.cfg.index_heads * ctx.cfg.index_head_dim <= 8192;
}

/// One span's attention in f32: the window band over `keys_w`, then the selected compressed rows
/// (`topk` < 0 = none); the per-head sink joins the softmax denominator only. `[Ls, H, hd]` in `act`.
pub fn attnCore(sc: *Scope, sink: A, q: A, keys_w: A, band: A, comp_rows: A, topk: A, scale: f32, act: mlx.mlx_dtype) !A {
    const qf = try sc.astype(q, .float32);
    const kw = try sc.astype(keys_w, .float32);
    var logits = try sc.matmul(qf, try sc.t2(kw)); // [Ls, H, Wk]
    var mask = try sc.expand(band, 1);
    var g = none;
    if (comp_rows.ctx != null) {
        const safe = try sc.maximum(topk, try sc.i(0));
        g = try sc.astype(try sc.take(comp_rows, safe, 0), .float32); // [Ls, K, hd]
        const lc = try sc.matmul(qf, try sc.transpose(g, &.{ 0, 2, 1 })); // [Ls, H, K]
        logits = try sc.concat(&.{ logits, lc }, -1);
        mask = try sc.concat(&.{ mask, try sc.expand(try sc.ge(topk, try sc.i(0)), 1) }, -1);
    }
    logits = try sc.where(mask, try sc.mul(logits, try sc.f(scale)), try sc.f(-std.math.inf(f32)));
    const mx = try sc.maximum(try sc.max(logits, -1, true), sink);
    const p = try sc.op1(mlx.mlx_exp, try sc.sub(logits, mx));
    const denom = try sc.add(try sc.sum(p, -1, true), try sc.op1(mlx.mlx_exp, try sc.sub(sink, mx)));
    const wk = dim(keys_w, 0);
    var o = try sc.matmul(try sc.slice(p, -1, 0, wk), kw);
    if (g.ctx != null) o = try sc.add(o, try sc.matmul(try sc.slice(p, -1, wk, dim(p, -1)), g));
    return sc.astype(try sc.div(o, denom), act);
}

/// `comp_rows`: the picked rows as values, `topk` indexing them. `store`, with `raw`: the compressed store itself, with
/// `topk` the ids into it. `ratio`: the compression ratio the picks were made at.
pub const Picks = struct {
    comp_rows: A = none,
    topk: A = none,
    store: ?*const Rows = null,
    /// Live row cap when `store` is set (`null` uses `store.used`).
    comp_n: ?usize = null,
    ratio: usize = 0,

    pub fn any(self: Picks) bool {
        return self.comp_rows.ctx != null or self.store != null;
    }
};

/// Whether `compressedPicks` caches unpacked compressed-KV rows for span `si` (`rows` rows on `slot`).
/// Without `PassFixed`, every narrow span `1..slot_row_cap` caches in `Shared`. With `PassFixed` on narrow
/// span `si == 0`, caching requires the slot's fixed `urows` / `uids` buffers to cover `rows * index_topk * head_dim`.
pub fn canCacheUnpacked(pf_opt: ?*const store_mod.PassFixed, c: *const Config, slot: usize, si: usize, rows: usize) bool {
    if (rows == 0 or rows > store_mod.slot_row_cap) return false;
    const pf = pf_opt orelse return true;
    if (si != 0) return true;
    return pf.canCacheUnpacked(c, slot, rows);
}

/// Ensures span `si` (chunk rows [a, b)) has its index picks in `sh.topk[si]`: runs this layer's indexer
/// when it owns one (unless `sp_picked`), else applies the loop-window filter to picks handed down from
/// above. The top-k half of `compressedPicks`, factored out so the offload wide-prefill sub-tiling can
/// make a span's picks once and then unpack them in sub-span slices.
fn ensureSpanTopk(sc: *Scope, ctx: AttnCtx, st: *State, li: usize, h: A, qr: A, p0: usize, a: usize, b: usize, sh: *Shared, si: usize, pre_idx: ?PreIdx, sp_picked: bool) !void {
    const ly = &ctx.layers[li];
    const r = ly.ratio;
    const clen = (p0 + b) / r;
    if (ly.idx != null and clen > 0 and !sp_picked) {
        const x_span = if (pre_idx != null) none else if (a == 0 and b == dim(h, 0)) h else try sc.slice(h, 0, a, b);
        const qr_span = if (pre_idx != null) none else if (a == 0 and b == dim(qr, 0)) qr else try sc.slice(qr, 0, a, b);
        const sp = try indexer(sc, ctx, st, li, x_span, qr_span, p0 + a, p0 + b, &sh.cand[si], sh, pre_idx);
        try setTopk(sc, ctx, sh, si, sp, ly.ratio, b - a);
    } else if (sh.loop_window > 0 and !(si < sh.topk_windowed.len and sh.topk_windowed[si]) and clen > 0 and sh.topk[si].ctx != null) {
        // Non-indexer core layer inheriting `topk` from a pre-core layer on `q >= 1`: drop picks older than
        // `sh.loop_window` once per span so subsequent core layers reuse both the filtered `topk` and unpacked rows.
        const win_tok: usize = @intCast(sh.loop_window);
        if (p0 + b > win_tok) {
            const Ls = b - a;
            const eff_r: usize = if (sh.topk_ratio[si] > 0) sh.topk_ratio[si] else r;
            var lo_h_local: [mla_joined.max_joined_rows]i32 = undefined;
            const lo_h = try scratch(i32, sc.a, &lo_h_local, Ls);
            defer if (lo_h.len > lo_h_local.len) sc.a.free(lo_h);
            for (lo_h, 0..) |*v, i| v.* = @intCast(((p0 + a + i + 1) -| win_tok) / eff_r);
            const lo_arr = try sc.ints(lo_h, &.{ ci(Ls), 1 });
            const filtered = try sc.where(try sc.ge(sh.topk[si], lo_arr), sh.topk[si], try sc.i(-1));
            _ = mlx.mlx_array_free(sh.topk[si]);
            sh.topk[si] = none;
            sh.topk[si] = if (ctx.activePassFixed()) |pf| if (si == 0 and Ls <= store_mod.slot_row_cap and sh.slot < store_mod.max_joined_slots and pf.topk[sh.slot] != null)
                try store_mod.storeFixed(&pf.topk[sh.slot], filtered, pf.topk_cap, sc.s)
            else
                sc.out(filtered) else sc.out(filtered);
            sh.clearUnpacked(si);
        }
        if (si < sh.topk_windowed.len) sh.topk_windowed[si] = true;
    }
}

/// The compressed rows span `si` (chunk rows [a, b)) attends to and the groups it picked: the indexer's top-k
/// when this layer owns one, else the one a layer above handed down (`sh`). `raw`: a packed store is handed over
/// as it is, for the kernel that decodes the picks itself. `sp_picked`: `spIndexSpans` already made this layer's picks.
pub fn compressedPicks(sc: *Scope, ctx: AttnCtx, st: *State, li: usize, h: A, qr: A, p0: usize, a: usize, b: usize, sh: *Shared, si: usize, raw: bool, pre_idx: ?PreIdx, sp_picked: bool) !Picks {
    const c = ctx.cfg;
    const ly = &ctx.layers[li];
    const r = ly.ratio;
    if (r == 0) return .{};
    // Opt-in sliding/capped KV window for extra loop passes (q >= 1): when `loop_window <= c.window`,
    // all retained tokens already live in the SWA ring, so skip both the indexer and compressed KV.
    if (sh.loop_window > 0 and sh.loop_window <= c.window) return .{};
    const clen = (p0 + b) / r;
    try ensureSpanTopk(sc, ctx, st, li, h, qr, p0, a, b, sh, si, pre_idx, sp_picked);
    if (clen == 0 or sh.topk[si].ctx == null) return .{};
    const src = c.latest(li, Config.isKvSource);
    const comp = &st.layers[src].comp.?;
    const cache_unpacked = canCacheUnpacked(ctx.activePassFixed(), c, sh.slot, si, b - a);
    // SSD KV offload: the packed rows live in the runtime (`comp.buf` is `.none`), so `raw` can
    // never hand the store over and the unpack goes through the runtime instead of the local
    // store. Unpacked rows cache into `sh.urows`/`sh.uids` exactly as the stock path below.
    const off_rt: ?*dsv41_offload.Runtime = if (comp.pack != null) st.offload_rt else null;
    var picks: Picks = if (comp.pack == null)
        .{ .topk = sh.topk[si], .comp_rows = try comp.rows(sc, clen) }
    else if (off_rt == null and raw)
        .{ .topk = sh.topk[si], .store = comp, .comp_n = clen }
    else if (cache_unpacked and sh.usrc[si] == src and sh.uclen[si] == clen and sh.urows[si].ctx != null)
        .{ .topk = sh.uids[si], .comp_rows = sh.urows[si] }
    else blk: {
        const pk = comp.pack.?;
        const p: Picks = if (off_rt) |rt| blk_rt: {
            const ord = dsv41_offload.kvSourceOrdinal(c, src) orelse return error.Dsv41OffloadInvalidLayer;
            const slot: u8 = if (plan_api.current().mode == .dry or core.dryOn()) 0 else (try st.ensureOffloadSlot()) orelse return error.Dsv41OffloadNoSlot;
            const u = try rt.unpackPicks(sc, slot, ord, try sc.astype(sh.topk[si], .int32), clen, pk.mode, pk.group, comp.dtype, (b - a) > NARROW_ROWS);
            break :blk_rt .{ .topk = u.ids, .comp_rows = u.rows };
        } else try packedPicksWithNc(sc, comp, sh.topk[si], clen, false);
        if (cache_unpacked) {
            sh.clearUnpacked(si);
            if (ctx.activePassFixed()) |pf| if (si == 0 and sh.slot < store_mod.max_joined_slots and pf.urows[sh.slot] != null and pf.uids[sh.slot] != null) {
                const ur = try store_mod.storeFixed(&pf.urows[sh.slot], p.comp_rows, pf.urows_cap[sh.slot], sc.s);
                errdefer _ = mlx.mlx_array_free(ur);
                const ui = try store_mod.storeFixed(&pf.uids[sh.slot], p.topk, pf.topk_cap, sc.s);
                sh.setUnpacked(si, src, clen, ur, ui);
                break :blk .{ .topk = ui, .comp_rows = ur };
            } else {
                sh.setUnpacked(si, src, clen, sc.out(p.comp_rows), sc.out(p.topk));
            } else {
                sh.setUnpacked(si, src, clen, sc.out(p.comp_rows), sc.out(p.topk));
            }
        }
        break :blk p;
    };
    picks.ratio = sh.topk_ratio[si];
    return picks;
}

/// Hands span `si` the picks `sp` (`Ls` rows) its indexer made at compression `ratio`.
fn setTopk(sc: *Scope, ctx: AttnCtx, sh: *Shared, si: usize, sp: A, ratio: usize, Ls: usize) !void {
    if (sh.topk[si].ctx != null) {
        _ = mlx.mlx_array_free(sh.topk[si]);
        sh.topk[si] = none;
    }
    sh.topk[si] = if (ctx.activePassFixed()) |pf| if (si == 0 and Ls <= store_mod.slot_row_cap and sh.slot < store_mod.max_joined_slots and pf.topk[sh.slot] != null)
        try store_mod.storeFixed(&pf.topk[sh.slot], sp, pf.topk_cap, sc.s)
    else
        sc.out(sp) else sc.out(sp);
    sh.topk_ratio[si] = @intCast(ratio);
    if (si < sh.topk_windowed.len) sh.topk_windowed[si] = sh.loop_window > 0;
    sh.clearUnpacked(si);
}

pub const max_sp_shards = 8;

/// Row shards across TP ranks: shard `s` of `size` owns rows `[s * n / size, (s + 1) * n / size)` of each span.
/// A live rank computes its own shard; `sim` computes every shard in one process, stacked in shard order.
pub const SpRows = types.SpRows;

/// The chunk start from which a TP encoder row-shards its index picks when `SUSHI_DSV41_TP_SP_INDEXER` is unset:
/// past it one wide scan costs more than the gather that joins the shards.
pub const sp_index_auto_p0: usize = types.sp_index_auto_p0;

var sp_index_auto_cache: std.atomic.Value(u8) = .init(0);

/// Whether `SUSHI_DSV41_TP_SP_INDEXER` is unset, leaving row-sharded index picks to `sp_index_auto_p0`.
pub fn spIndexAutoMode() bool {
    const cached = sp_index_auto_cache.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = blk: {
        const raw = std.c.getenv("SUSHI_DSV41_TP_SP_INDEXER") orelse break :blk true;
        break :blk std.mem.trim(u8, std.mem.span(raw), " \t\r\n").len == 0;
    };
    sp_index_auto_cache.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// The row shards auto mode gives a chunk at `p0`, or null.
fn spIndexAuto(p0: usize) ?SpRows {
    if (!tp.on() or !spIndexAutoMode()) return null;
    const size = tp.effSize();
    if (size < 2 or p0 < sp_index_auto_p0) return null;
    return .{ .rank = tp.shared().rank, .size = size };
}

/// Whether this layer's index picks run on row shards (`SUSHI_DSV41_TP_SP_INDEXER`, or auto mode past
/// `sp_index_auto_p0`): every span full and split evenly into shards wide enough for the wide scan, and every span
/// past the first compressed group.
fn spIndexFits(ctx: AttnCtx, ly: *const Layer, L: usize, p0: usize, span: usize, sh: *const Shared) ?SpRows {
    const sp = ctx.sp_index orelse spIndexAuto(p0) orelse return null;
    if (ly.idx == null or ly.ratio == 0 or sh.loop_window > 0 or sh.floor != null) return null;
    if (span < 256 or L % span != 0 or span % sp.shards() != 0 or span / sp.shards() <= NARROW_ROWS) return null;
    if (sp.size > max_sp_shards or (p0 + span) / ly.ratio == 0) return null;
    return sp;
}

/// Every span's index picks, made on this process's row shards of each span and joined in one gather. A shard scores
/// its span's keys `[0, (p0 + b) / r)`, so a row gets the picks the whole span's scan gives it; a shard's candidate
/// blocks stay with its rows (`sh.cand[si]` holds this process's shards of span `si`, stacked).
fn spIndexSpans(sc: *Scope, ctx: AttnCtx, st: *State, li: usize, h: A, qr: A, p0: usize, span: usize, sh: *Shared, sp: SpRows) !void {
    const c = ctx.cfg;
    const r = ctx.ratio(li);
    const L = dim(h, 0);
    const n_spans = L / span;
    const n = span / sp.shards();
    const k = c.index_topk;
    const cs = c.cand_source;
    const is_source = cs >= 0 and li == @as(usize, @intCast(cs));
    var ssc = sc.child();
    defer ssc.deinit();
    const parts = try sc.a.alloc(A, n_spans * sp.count());
    defer sc.a.free(parts);
    for (0..n_spans) |si| {
        const a = si * span;
        const b = a + span;
        var cands: [max_sp_shards]A = @splat(none);
        errdefer for (&cands) |*x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x.*);
            x.* = none;
        };
        for (0..sp.count()) |j| {
            const r0 = a + (sp.first() + j) * n;
            const held = sh.cand[si];
            var cand = if (is_source or held.ctx == null) none else if (sp.count() == 1) held else try ssc.slice(held, 0, j * n, (j + 1) * n);
            errdefer if (is_source and cand.ctx != null) {
                _ = mlx.mlx_array_free(cand);
                cand = none;
            };
            const pick = try indexer(&ssc, ctx, st, li, try ssc.slice(h, 0, r0, r0 + n), try ssc.slice(qr, 0, r0, r0 + n), p0 + r0, p0 + b, &cand, sh, null);
            if (is_source) {
                cands[j] = cand;
                cand = none;
            }
            const kk = dim(pick, 1);
            parts[j * n_spans + si] = if (kk == k) pick else try ssc.concat(&.{ pick, try ssc.broadcast(try ssc.i(-1), &.{ ci(n), ci(k - kk) }) }, 1);
        }
        if (is_source) try setSpCand(&ssc, sh, si, cands[0..sp.count()]);
    }
    // Stacked shard-major as `[shard, span, n, k]`; the gather joins every rank's shard in rank order.
    const mine = try ssc.astype(try ssc.concat(parts, 0), .int32);
    const all = try sp.gather(&ssc, mine);
    const by_span = try ssc.reshape(try ssc.transpose(try ssc.reshape(all, &.{ ci(sp.shards()), ci(n_spans), ci(n), ci(k) }), &.{ 1, 0, 2, 3 }), &.{ ci(L), ci(k) });
    for (0..n_spans) |si| {
        const kk = @min(k, (p0 + (si + 1) * span) / r);
        try setTopk(sc, ctx, sh, si, try ssc.slice(try ssc.slice(by_span, 0, si * span, (si + 1) * span), 1, 0, kk), r, span);
    }
}

/// The source layer's candidate blocks of span `si`, one owned handle per computed shard, stacked into `sh.cand[si]`.
fn setSpCand(sc: *Scope, sh: *Shared, si: usize, cands: []A) !void {
    defer for (cands) |*x| if (x.ctx != null) {
        _ = mlx.mlx_array_free(x.*);
        x.* = none;
    };
    if (sh.cand[si].ctx != null) {
        _ = mlx.mlx_array_free(sh.cand[si]);
        sh.cand[si] = none;
    }
    if (cands.len == 0 or cands[0].ctx == null) return;
    if (cands.len == 1) {
        sh.cand[si] = cands[0];
        cands[0] = none;
        return;
    }
    sh.cand[si] = sc.out(try sc.concat(cands, 0));
}

/// The picks `topk` of the packed store `comp`: handed over as they are when `raw`, else unpacked, and then the ids
/// index the unpacked rows in order.
pub fn packedPicks(sc: *Scope, comp: *const Rows, topk: A, raw: bool) !Picks {
    return packedPicksWithNc(sc, comp, topk, comp.used, raw);
}

fn packedPicksWithNc(sc: *Scope, comp: *const Rows, topk: A, nc: usize, raw: bool) !Picks {
    if (raw) return .{ .topk = topk, .store = comp, .comp_n = nc };
    const pk = comp.pack.?;
    const topk_i32 = try sc.astype(topk, .int32);
    if (pk.mode == .sym_i8) {
        const u = try qat_mod.unpackPicksSymI8(sc, comp.buf.array, comp.sbuf.array, topk_i32, pk.group, comp.dtype);
        return .{ .topk = u.ids, .comp_rows = u.rows };
    }
    {
        const L = dim(topk_i32, 0);
        const K = dim(topk_i32, 1);
        const w = dim(comp.buf.array, 1) * 2;
        if (mla_joined.unpackPicksDedupFits(L, K, nc, w, pk.group, comp.dtype)) {
            const u = try mla_joined.unpackPicksDedup(sc, comp.buf.array, comp.sbuf.array, topk_i32, nc, pk.mode, pk.group, comp.dtype);
            return .{ .topk = u.ids, .comp_rows = u.rows };
        }
    }
    const u = try qat_mod.unpackPicks(sc, comp.buf.array, comp.sbuf.array, topk_i32, pk.mode, pk.group, comp.dtype);
    return .{ .topk = u.ids, .comp_rows = u.rows };
}

/// `packedPicks`' unpacked arm as ops: clamp the ids, gather codes and scales, unpack, number the rows. The oracle of
/// its kernel and the bench's other arm.
pub fn packedPicksOps(sc: *Scope, comp: *const Rows, topk: A) !Picks {
    const K = dim(topk, 1);
    const n = dim(topk, 0) * K;
    const picked = try comp.gather(sc, try sc.reshape(try sc.maximum(topk, try sc.i(0)), &.{ci(n)}));
    const order = try sc.astype(try sc.reshape(try sc.arange(0, n), mlx.getShape(topk)), mlx.mlx_array_dtype(topk));
    return .{ .topk = try sc.where(try sc.ge(topk, try sc.i(0)), order, topk), .comp_rows = picked };
}

/// The window rows of layer `ly` for `proj` (`wkv` of the normed input, `[L, head_dim]`) at `pos`: rms-normed, the tail
/// rotated, and with the QAT round trips on the fp8 round trip.
pub fn windowRow(sc: *Scope, ctx: AttnCtx, ly: *const Layer, proj: A, rope: A, pos: A) !A {
    const c = ctx.cfg;
    if (ctx.fusedOn(sc) and kernels.kvRowFits(c.head_dim)) return kernels.kvRow(sc, proj, ly.kv_norm, rope, pos, c.rope_dim, c.eps, ctx.qat_on);
    return ropeQ(sc, ctx, try sc.rms(proj, ly.kv_norm, c.eps), rope, pos, false, .fp8_ue8m0, null);
}

/// What a block lends its attention to fold the hyper-connection work around it: the stage's mixes `z`, which a launch
/// splits beside its own work (`out` is set where one did), and the stream `x`, which the output projection's finish
/// then expands when `allow_expand` is true (`expanded` is set, and the attention returns `[L, hc, dim]` in place of `[L, dim]`).
pub const RideSplit = types.RideSplit;

/// The expand an output projection's finish is asked for; `done` where one served it.
const ExpandReq = struct { e: exl3.project_rows.Expand, done: bool = false };

/// The attention sublayer over a chunk: `h` the normed input `[L, dim]` at positions [p0, p0 + L).
pub fn attention(sc: *Scope, ctx: AttnCtx, st: *State, li: usize, h: A, p0: usize, sh: *Shared, span: usize, ride: ?RideSplit) !A {
    const c = ctx.cfg;
    const ly = &ctx.layers[li];
    const ls = &st.layers[li];
    const L = dim(h, 0);
    const hd = c.head_dim;
    const H = c.heads;
    const rd = c.rope_dim;
    const rope = ctx.ropeFor(li).freqs;
    const pos = try sh.pos(sc, p0, L, 1);

    const fus = ctx.fusedOn(sc);
    const pf = ctx.prof(L);
    const window = effWindow(c, sh);
    if (decodeAttnFits(sc, ctx, st, li, L, window) and pf == null and ctx.tap == null) {
        if (try attentionDecodeFused(sc, ctx, st, li, h, p0, sh, pos, rope, ride)) |y| return y;
    }
    const in = try attnQuery(sc, ctx, ly, h, @intCast(exl3.project_rows.rowsMax(sc.rows)));
    if (pf) |p| try p.mark(.attn_in, &in);
    const qr = in[0];
    try tapInput(ctx, li, .q_lora, qr);
    const q_roped_flat: ?A = if (fus and pf == null and rd > 0 and rd % 2 == 0 and hd % 2 == 0)
        try qProjRopeLora(sc, ly, qr, rope, pos, hd, rd)
    else
        null;
    if (decodeAttnFits(sc, ctx, st, li, L, window)) {
        if (q_roped_flat) |qf| {
            const q3 = try sc.reshape(qf, &.{ ci(L), ci(H), ci(hd) });
            const dh = try decodeHeads(sc, ctx, st, li, h, L, in, none, p0, sh, if (ride) |rs| rs.z else null, .{ .q_roped = q3 });
            return decodeOut(sc, ctx, li, dh, ride);
        }
        const q_flat = try qProj(sc, ly, qr);
        const dh = try decodeHeads(sc, ctx, st, li, h, L, in, q_flat, p0, sh, if (ride) |rs| rs.z else null, .{});
        return decodeOut(sc, ctx, li, dh, ride);
    }
    const q_flat = q_roped_flat orelse try qProj(sc, ly, qr);
    const joint = fus and pf == null and kernels.kvRowFits(hd) and mlx.mlx_array_dtype(q_flat) == mlx.mlx_array_dtype(in[1]);
    const ip_q = q_roped_flat != null or (joint and rd > 0 and try kernels.ropeTailInPlace(sc, q_flat, rope, pos, L, H, hd, rd));
    const q_proj = try sc.reshape(q_flat, &.{ ci(L), ci(H), ci(hd) });
    const rk: ?kernels.QKv = if (joint and !ip_q) try kernels.ropeKv(sc, q_proj, in[1], ly.kv_norm, rope, pos, rd, c.eps, ctx.qat_on) else null;
    const q = if (ip_q) q_proj else if (rk) |r| r.q else try ropeQ(sc, ctx, q_proj, rope, pos, false, .none, null);
    if (pf) |p| try p.mark(.q, &.{ qr, q });
    const kv = if (ip_q and joint) try kernels.kvRow(sc, in[1], ly.kv_norm, rope, pos, rd, c.eps, ctx.qat_on) else if (rk) |r| r.kv else try windowRow(sc, ctx, ly, in[1], rope, pos);
    if (pf) |p| try p.mark(.kv_row, &.{kv});

    if (ly.comp != null and sh.floor == null) try compress(sc, ctx, st, li, h, p0, in[2], sh, null);
    const sp_index = if (pf == null and ctx.trace == null) spIndexFits(ctx, ly, L, p0, span, sh) else null;
    if (sp_index) |sp| try spIndexSpans(sc, ctx, st, li, h, qr, p0, span, sh, sp);
    const sp_picked = sp_index != null;
    if (pf) |p| {
        var ev: std.ArrayList(A) = .empty;
        defer ev.deinit(sc.a);
        try w_mod.appendStateArrays(sc.a, &ev, ls);
        try p.mark(.compress, ev.items);
    }

    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const one_pass = fus and L > NARROW_ROWS and mlx.mlx_array_dtype(q) == .bfloat16 and kernels.attnFusedFits(H, hd);
    // The kernel's store does attnOut's rotation, round trip and layout; the heads are no longer a tensor to trace.
    const fold = one_pass and rd > 0 and ctx.attn_epilogue and ctx.trace == null and ctx.tap == null and kernels.attnEpilogueFits(H, hd, c.o_groups);
    const n_spans = (L + span - 1) / span;
    const full_span = one_pass and n_spans > 1 and ctx.trace == null and attnFullSpanOn() and picksDirect(ctx, st, li);
    // Every span's epilogue writes its rows into the first span's buffer, so the grouped projection reads one input
    // and no join copies the spans.
    const write_grouped = fold and !full_span and (n_spans > 1 or st.offload_rt != null);
    var heads_local: [16]A = undefined;
    const heads = try scratch(A, sc.a, &heads_local, if (write_grouped or full_span) 1 else n_spans);
    defer if (heads.len > heads_local.len) sc.a.free(heads);
    // Hoist FP4 compressed KV dequant once per layer across all spans so `dsv41_dequant_comp_fp4` unpacks only the
    // live `(p0 + L) / ratio` rows once and releases the table before `attnOut` runs. `fullSpanHeads` performs the
    // hoist inside its own `fsc` AFTER `pre_sc.deinit()` so `hoisted_comp` never overlaps hoisted `PreIdx` + `scores`.
    if (full_span) {
        const epilogue: ?kernels.Epilogue = if (fold) .{ .freqs = rope, .rd = rd, .pos0 = p0, .qat = ctx.qat_on, .og = c.o_groups } else null;
        heads[0] = try fullSpanHeads(sc, ctx, st, li, h, qr, q, kv, p0, span, sh, sp_picked, scale, epilogue);
    } else {
        var hoist_sc = sc.child();
        defer hoist_sc.deinit();
        const hoisted_comp: A = try tryHoistFp4Comp(&hoist_sc, ctx, st, li, ly, sh, p0, L, n_spans, one_pass);
        for (0..n_spans) |si| {
            // A span's intermediates (the gathered rows above all) are released once its heads are made, not held
            // to the layer's end.
            var ssc = sc.child();
            defer ssc.deinit();
            const a = si * span;
            const b = @min(L, a + span);
            const Ls = b - a;
            const lo = windowLo(p0 + a, window, sh.floor);
            const wk = p0 + b - lo;
            const keys_w = try windowKeys(&ssc, ls, kv, lo, p0, b);
            // With SSD KV offload a wide span is unpacked in runtime-sized sub-tiles (the offload
            // window can't hold a whole wide span's picks); at or under the sub-span the span goes
            // through `compressedPicks` with `raw_wide = false` so it unpacks via the runtime.
            const skip_comp = sh.loop_window > 0 and sh.loop_window <= c.window;
            const span_src = if (ly.ratio > 0 and !skip_comp) c.latest(li, Config.isKvSource) else null;
            const span_comp: ?*const Rows = if (span_src) |src| if (st.layers[src].comp) |*comp| comp else null else null;
            const off_rt = if (span_comp != null and span_comp.?.pack != null) st.offload_rt else null;
            const clen: usize = if (ly.ratio > 0) (p0 + b) / ly.ratio else 0;
            const sub_span: usize = if (off_rt) |rt| rt.maxPrefillSubSpan(c.index_topk, clen) else 0;
            if (off_rt != null and Ls > sub_span) {
                const rt = off_rt.?;
                const src = span_src.?;
                const comp = span_comp.?;
                const pk = comp.pack.?;
                // The span's picks are made once over [a, b), then sliced per sub-tile below.
                try ensureSpanTopk(&ssc, ctx, st, li, h, qr, p0, a, b, sh, si, null, sp_picked);
                const ord = dsv41_offload.kvSourceOrdinal(c, src) orelse return error.Dsv41OffloadInvalidLayer;
                const slot: u8 = if (plan_api.current().mode == .dry or core.dryOn()) 0 else (try st.ensureOffloadSlot()) orelse return error.Dsv41OffloadNoSlot;
                const ratio = sh.topk_ratio[si];
                var local_heads: [16]A = undefined;
                const sub_heads = try scratch(A, sc.a, &local_heads, if (write_grouped) 0 else (Ls + sub_span - 1) / sub_span);
                defer if (sub_heads.len > local_heads.len) sc.a.free(sub_heads);
                var sa = a;
                while (sa < b) {
                    const sb = @min(b, sa + sub_span);
                    const sLs = sb - sa;
                    var sub_sc = ssc.child();
                    defer sub_sc.deinit();
                    var sub_picks: Picks = .{ .ratio = ratio };
                    if (clen > 0 and sh.topk[si].ctx != null) {
                        const topk_sub = try sub_sc.astype(try sub_sc.slice(sh.topk[si], 0, sa - a, sb - a), .int32);
                        const u = try rt.unpackPicks(&sub_sc, slot, ord, topk_sub, clen, pk.mode, pk.group, comp.dtype, true);
                        sub_picks = .{ .topk = u.ids, .comp_rows = u.rows, .ratio = ratio };
                    }
                    if (pf) |p| try p.mark(.indexer, &.{ keys_w, sub_picks.comp_rows, sub_picks.topk });
                    const sK = if (sub_picks.any()) dim(sub_picks.topk, 1) else 0;
                    const sub_epi: ?kernels.Epilogue = if (fold) .{
                        .freqs = rope,
                        .rd = rd,
                        .pos0 = p0 + sa,
                        .qat = ctx.qat_on,
                        .og = c.o_groups,
                        .span = if (write_grouped) .{ .into = if (si == 0 and sa == a) none else heads[0], .first = sa, .rows = L } else null,
                    } else null;
                    const sub_head = if (one_pass)
                        try fusedHeads(&sub_sc, ly.sink, try sub_sc.slice(q, 0, sa, sb), keys_w, p0 + sa - lo, window, sub_picks, scale, ctx.act, sub_epi, ctx.attn_nax and kernels.attnNaxFits(H, hd))
                    else if (ctx.attn_f16 and fus and (ctx.act == .bfloat16 or ctx.act == .float16) and wk + sK <= kernels.attn_softmax_max_cols) blk: {
                        const rep = rep_stage.enter(.attn_sparse);
                        defer rep.end();
                        break :blk try kernels.attnWide(&sub_sc, ly.sink, try sub_sc.slice(q, 0, sa, sb), keys_w, p0 + sa - lo, window, sub_picks.comp_rows, sub_picks.topk, scale, ctx.act);
                    } else blk: {
                        // Only this fallback reads the band: the fused and wide arms build it in the kernel.
                        const band = try windowBand(&sub_sc, wk, sLs, p0 + sa - lo, window);
                        break :blk try attnCore(&sub_sc, ly.sink, try sub_sc.slice(q, 0, sa, sb), keys_w, band, sub_picks.comp_rows, sub_picks.topk, scale, ctx.act);
                    };
                    if (write_grouped) {
                        if (si == 0 and sa == a) heads[0] = try sc.share(sub_head);
                    } else {
                        sub_heads[(sa - a) / sub_span] = try ssc.share(sub_head);
                    }
                    if (L > NARROW_ROWS) try w_mod.submit(sub_head);
                    if (pf) |p| try p.mark(.core, &.{sub_head});
                    if (ctx.trace) |t| if (si == 0 and sa == a) {
                        try t.put("sa_q_{d}", .{li}, try sub_sc.slice(q, 0, sa, sb));
                        try t.put("sa_kv_{d}", .{li}, keys_w);
                        try t.put("sa_o_{d}", .{li}, sub_head);
                    };
                    sa = sb;
                }
                if (!write_grouped) heads[si] = try sc.concat(sub_heads, if (fold) 1 else 0);
                continue;
            }
            const raw_wide = off_rt == null and one_pass and span_comp != null and span_comp.?.dtype == .bfloat16;
            var picks = try compressedPicks(&ssc, ctx, st, li, h, qr, p0, a, b, sh, si, raw_wide, null, sp_picked);
            if (hoisted_comp.ctx != null and picks.store != null) {
                picks.comp_rows = hoisted_comp;
                picks.store = null;
            }
            if (pf) |p| try p.mark(.indexer, &.{ keys_w, picks.comp_rows, picks.topk });
            const K = if (picks.any()) dim(picks.topk, 1) else 0;
            const epilogue: ?kernels.Epilogue = if (fold) .{
                .freqs = rope,
                .rd = rd,
                .pos0 = p0 + a,
                .qat = ctx.qat_on,
                .og = c.o_groups,
                .span = if (write_grouped) .{ .into = if (si == 0) none else heads[0], .first = a, .rows = L } else null,
            } else null;
            const head = if (one_pass)
                try fusedHeads(&ssc, ly.sink, try ssc.slice(q, 0, a, b), keys_w, p0 + a - lo, window, picks, scale, ctx.act, epilogue, ctx.attn_nax and kernels.attnNaxFits(H, hd))
            else if (ctx.attn_f16 and fus and (ctx.act == .bfloat16 or ctx.act == .float16) and wk + K <= kernels.attn_softmax_max_cols) blk: {
                const rep = rep_stage.enter(.attn_sparse);
                defer rep.end();
                break :blk try kernels.attnWide(&ssc, ly.sink, try ssc.slice(q, 0, a, b), keys_w, p0 + a - lo, window, picks.comp_rows, picks.topk, scale, ctx.act);
            } else blk: {
                // Only this fallback reads the band: the fused and wide arms build it in the kernel.
                const band = try windowBand(&ssc, wk, Ls, p0 + a - lo, window);
                break :blk try attnCore(&ssc, ly.sink, try ssc.slice(q, 0, a, b), keys_w, band, picks.comp_rows, picks.topk, scale, ctx.act);
            };
            if (!write_grouped or si == 0) heads[si] = try sc.share(head);
            if (L > NARROW_ROWS) try w_mod.submit(head);
            if (pf) |p| try p.mark(.core, &.{head});
            if (ctx.trace) |t| if (si == 0) {
                try t.put("sa_q_{d}", .{li}, try ssc.slice(q, 0, a, b));
                try t.put("sa_kv_{d}", .{li}, keys_w);
                try t.put("sa_o_{d}", .{li}, head);
            };
        }
    }
    try ls.win.write(kv, p0, sc.s);

    const out = if (fold)
        try attnOutGrouped(sc, ctx, li, ly, try sc.concat(heads, 1), null)
    else
        try attnOut(sc, ctx, li, ly, try ropeQ(sc, ctx, try sc.concat(heads, 0), rope, pos, true, .none, null), false, null);
    if (pf) |p| try p.mark(.attn_out, &.{ out, ls.win.buf.array });
    return out;
}

/// Kill switch for one `attnFused` launch over a whole chunk (`SUSHI_DSV41_ATTN_FULL_SPAN=0` launches per span).
var attn_full_span_cache: std.atomic.Value(u8) = .init(0);

pub fn attnFullSpanOn() bool {
    if (shared().attn_full_span_override) |v| return v;
    const cached = attn_full_span_cache.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = blk: {
        const raw = std.c.getenv("SUSHI_DSV41_ATTN_FULL_SPAN") orelse break :blk true;
        const s = std.mem.span(raw);
        break :blk !(std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "false"));
    };
    attn_full_span_cache.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Whether every span's picks index one table the kernel reads whole (no store, the raw packed store, or unpacked
/// rows), so the spans' picks join into one `[L, K]` list.
fn picksDirect(ctx: AttnCtx, st: *const State, li: usize) bool {
    // Offload-backed picks resolve through the runtime per span/sub-span, never one joined table.
    if (st.offload_rt != null) return false;
    if (ctx.layers[li].ratio == 0) return true;
    const comp = st.layers[ctx.cfg.latest(li, Config.isKvSource)].comp orelse return false;
    return comp.pack == null or comp.dtype == .bfloat16;
}

/// A sub-tile shares the whole span's keys, including future columns that must be masked.
fn windowBand(sc: *Scope, wk: usize, rows: usize, offset: usize, window: usize) !A {
    const kpos = try sc.reshape(try sc.arange(0, wk), &.{ 1, ci(wk) });
    const qpos = try sc.add(try sc.reshape(try sc.arange(0, rows), &.{ ci(rows), 1 }), try sc.i(ci(offset)));
    return sc.op2(mlx.mlx_logical_and, try sc.op2(mlx.mlx_less_equal, kpos, qpos), try sc.op2(mlx.mlx_greater, kpos, try sc.sub(qpos, try sc.i(ci(window)))));
}

/// The first window row a query at `pos` reads: `window - 1` rows back, never below `floor`.
pub fn windowLo(pos: usize, window: usize, floor: ?usize) usize {
    return @max(floor orelse 0, if (pos >= window - 1) pos - (window - 1) else 0);
}

/// The window rows `[lo, p0 + b)`: the ring's rows below `p0`, then this chunk's `kv` rows.
fn windowKeys(sc: *Scope, ls: *const store_mod.LState, kv: A, lo: usize, p0: usize, b: usize) !A {
    if (lo == p0 and b == dim(kv, 0)) return kv;
    var parts: [2]A = undefined;
    var np: usize = 0;
    if (lo < p0) {
        parts[np] = try ls.win.read(sc, lo, p0);
        np += 1;
    }
    parts[np] = try sc.slice(kv, 0, if (lo > p0) lo - p0 else 0, b);
    np += 1;
    return sc.concat(parts[0..np], 0);
}

/// The spans' picks `topks` (`[rows, K_i]`, none where a span picked nothing) as one `[sum rows, max K_i]` list,
/// short rows filled with -1 (no pick); none when no span picked.
pub fn joinSpanPicks(sc: *Scope, topks: []const A, rows: []const usize) !A {
    var K: usize = 0;
    var dt: mlx.mlx_dtype = .int32;
    for (topks) |t| if (t.ctx != null) {
        K = @max(K, dim(t, 1));
        dt = mlx.mlx_array_dtype(t);
    };
    if (K == 0) return none;
    if (for (topks) |t| {
        if (t.ctx == null or dim(t, 1) != K) break false;
    } else true) return sc.concat(topks, 0);
    const no_pick = try sc.astype(try sc.i(-1), dt);
    var parts_local: [64]A = undefined;
    const parts = try scratch(A, sc.a, &parts_local, topks.len);
    defer if (parts.len > parts_local.len) sc.a.free(parts);
    for (topks, rows, parts) |t, n, *p| {
        const kk = if (t.ctx != null) dim(t, 1) else 0;
        const fill = if (kk < K) try sc.broadcast(no_pick, &.{ ci(n), ci(K - kk) }) else none;
        p.* = if (kk == 0) fill else if (kk == K) t else try sc.concat(&.{ t, fill }, 1);
    }
    return sc.concat(parts, 0);
}

/// `attention`'s heads over all `L` rows in one `attnFused` launch. Each span still makes its own index picks, so
/// the indexer's scratch stays a span's; the picks join into one list (`joinSpanPicks`) and the window rows are read
/// once from the first row's `windowLo`, which reads the same rows each span's own `lo` does.
fn fullSpanHeads(sc: *Scope, ctx: AttnCtx, st: *State, li: usize, h: A, qr: A, q: A, kv: A, p0: usize, span: usize, sh: *Shared, sp_picked: bool, scale: f32, epilogue: ?kernels.Epilogue) !A {
    const c = ctx.cfg;
    const ly = &ctx.layers[li];
    const L = dim(q, 0);
    const n_spans = (L + span - 1) / span;
    const pf = ctx.prof(L);
    var topks_local: [64]A = undefined;
    const topks = try scratch(A, sc.a, &topks_local, n_spans);
    defer if (topks.len > topks_local.len) sc.a.free(topks);
    var rows_local: [64]usize = undefined;
    const rows = try scratch(usize, sc.a, &rows_local, n_spans);
    defer if (rows.len > rows_local.len) sc.a.free(rows);
    {
        var pre_sc = sc.child();
        defer pre_sc.deinit();
        const skip_comp = sh.loop_window > 0 and sh.loop_window <= c.window;
        const hoist_pre: ?PreIdx = if (ly.idx != null and !skip_comp and !sp_picked and n_spans > 1 and ly.ratio > 0 and (p0 + L) / ly.ratio > 0 and ctx.trace == null) blk: {
            const iw = &ly.idx.?;
            const owner = c.latest(li, Config.isOwner);
            const idx_rows = &st.layers[owner].idx_k.?;
            const tail_rows = L % span;
            const use_bf16 = if (span > NARROW_ROWS and (tail_rows == 0 or tail_rows > NARROW_ROWS)) blk_bf: {
                if (idx_rows.pack) |pk|
                    break :blk_bf kernels.indexWideOn() and ctx.fusedOn(&pre_sc) and ctx.index_nax and ctx.qat_on and
                        kernels.indexNaxFits(pk.mode, pk.group, c.index_heads, c.index_head_dim);
                break :blk_bf false;
            } else false;
            const pos_all = try sh.pos(&pre_sc, p0, L, 1);
            // Scope `iw.wq_b` output inside `q_sc` so `raw_q` frees immediately after `ropeQ` before the span loop.
            const q_all = blk_q: {
                var q_sc = pre_sc.child();
                defer q_sc.deinit();
                const raw_q = try q_sc.reshape(try iw.wq_b.apply(&q_sc, qr), &.{ ci(L), ci(c.index_heads), ci(c.index_head_dim) });
                const q_roped = try ropeQ(&q_sc, ctx, raw_q, ctx.rope_yarn.freqs, pos_all, false, .fp4_ue8m0, if (use_bf16) .bfloat16 else .float32);
                break :blk_q try pre_sc.share(q_roped);
            };
            const wts_all = try indexWeights(&pre_sc, ctx.fusedOn(&pre_sc), &iw.weights_proj, h);
            break :blk .{ .q = q_all, .wts = wts_all };
        } else null;
        for (0..n_spans) |si| {
            var ssc = pre_sc.child();
            defer ssc.deinit();
            const a = si * span;
            const b = @min(L, a + span);
            rows[si] = b - a;
            const pre_span: ?PreIdx = if (hoist_pre) |hp| .{ .q = try ssc.slice(hp.q, 0, a, b), .wts = try ssc.slice(hp.wts, 0, a, b) } else null;
            const picks = try compressedPicks(&ssc, ctx, st, li, h, qr, p0, a, b, sh, si, true, pre_span, sp_picked);
            // Raw picks are `sh.topk[si]` itself, which outlives the span's scope.
            topks[si] = if (picks.any()) picks.topk else none;
        }
    }
    var fsc = sc.child();
    defer fsc.deinit();
    const hoisted_comp: A = try tryHoistFp4Comp(&fsc, ctx, st, li, ly, sh, p0, L, n_spans, true);
    const window = effWindow(c, sh);
    const lo = windowLo(p0, window, sh.floor);
    const keys_w = try windowKeys(&fsc, &st.layers[li], kv, lo, p0, L);
    var picks: Picks = .{ .topk = try joinSpanPicks(&fsc, topks, rows) };
    if (picks.topk.ctx != null) {
        const comp = &st.layers[c.latest(li, Config.isKvSource)].comp.?;
        const comp_n = (p0 + L) / ly.ratio;
        if (hoisted_comp.ctx != null) {
            picks.comp_rows = hoisted_comp;
        } else if (comp.pack == null) {
            picks.comp_rows = try comp.rows(&fsc, comp_n);
        } else {
            picks.store = comp;
            picks.comp_n = comp_n;
        }
    }
    if (pf) |p| try p.mark(.indexer, &.{ keys_w, picks.comp_rows, picks.topk });
    const H = c.heads;
    const head = try fusedHeads(&fsc, ly.sink, q, keys_w, p0 - lo, window, picks, scale, ctx.act, epilogue, ctx.attn_nax and kernels.attnNaxFits(H, c.head_dim));
    if (L > NARROW_ROWS) try w_mod.submit(head);
    if (pf) |p| try p.mark(.core, &.{head});
    return sc.share(head);
}

/// Whether the decode kernel serves `L` rows of `st` at layer `li`: a decode block's heads read the ring after this step's
/// write, which the kernel's launch makes.
fn decodeAttnFits(sc: *const Scope, ctx: AttnCtx, st: *const State, li: usize, L: usize, window: usize) bool {
    const c = ctx.cfg;
    return ctx.fusedOn(sc) and L <= NARROW_ROWS and c.rope_dim > 0 and kernels.attnDecodeFits(c.head_dim) and st.layers[li].win.cap >= window + L - 1;
}

/// What a decode-width attention leaves before its output projection: the heads (`[og, L, in]` when `grouped`, else
/// `[L, H * hd]`), and the hc split its kernel rode.
const DecodeHeads = struct { o: A, grouped: bool, split: ?kernels.HcSplit };

/// Decode-width single-request `attention` with `ropeKvRing` eliminated: `in_shared`'s finish norms `q_lora` AND
/// updates the KV ring in parallel, and `wq_b` tail-rotates `q` in-register before writing.
fn attentionDecodeFused(sc: *Scope, ctx: AttnCtx, st: *State, li: usize, h: A, p0: usize, sh: *Shared, pos: A, rope: A, ride: ?RideSplit) !?A {
    const c = ctx.cfg;
    const ly = &ctx.layers[li];
    if (ly.lora) |ll| if (ll.attnIn() or ll.qb != null) return null;
    const ls = &st.layers[li];
    const sh_in = ly.in_shared orelse return null;
    const qa = ly.wq_a.stq orelse return null;
    const qb = ly.wq_b.stq orelse return null;
    const L = dim(h, 0);
    const hd = c.head_dim;
    const rd = c.rope_dim;
    if (L > exl3.project_rows.rowsMax(sc.rows)) return null;
    if (ls.win.dt != mlx.mlx_array_dtype(h) or ls.win.width != hd or hd % 8 != 0) return null;
    const eps = try kernels.hcEps(sc, c.eps, c.hc_eps);
    const norm: exl3.project_rows.Norm = .{ .w = ly.q_norm, .eps = eps, .cols = sh_in.cols[1] };
    const use_ip = mlx.engine.isOurs(ls.win.buf.array);
    if (use_ip) {
        try ls.win.buf.landed(sc.s);
        if (!try mlx.engine.sole(ls.win.buf.array)) {
            var copy = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(copy);
            try mlx.check(mlx.engine.copyOwned(&copy, ls.win.buf.array));
            ls.win.replace(copy);
        }
    }
    const qout_ip: A = if (use_ip) blk: {
        const qt = try core.freshOut(mlx.mlx_array_dtype(h), &.{ ci(L), sh_in.cols[1] });
        break :blk try sc.keep(core.handle(qt));
    } else none;
    const kr: exl3.project_rows.KvRing = .{
        .kw = ly.kv_norm,
        .freqs = rope,
        .pos = pos,
        .ring = ls.win.buf.array,
        .cap = ci(ls.win.cap),
        .kv_dim = ci(hd),
        .rd = ci(rd),
        .qat = ctx.qat_on,
        .qout_in_place = qout_ip,
    };
    const qr_ring = try exl3.linear.linearSharedNormedRing(sc.s, h, sh_in, qa.dec, .{ .rows = sc.rows }, norm, kr) orelse return null;
    const qr = if (qr_ring.in_place) qout_ip else sc.keep(qr_ring.q) catch |e| {
        _ = mlx.mlx_array_free(qr_ring.ring);
        return e;
    };
    const next_ring = if (qr_ring.in_place) none else try sc.keep(qr_ring.ring);
    const q = if (try exl3.linear.linearRope(sc.s, qr, qb.p, qb.dec, .{ .rows = sc.rows }, .{ .freqs = rope, .pos = pos, .hd = ci(hd), .rd = ci(rd) })) |q_flat|
        try sc.reshape(try sc.keep(q_flat), &.{ ci(L), ci(c.heads), ci(hd) })
    else blk: {
        const qp = try sc.reshape(try ly.wq_b.apply(sc, qr), &.{ ci(L), ci(c.heads), ci(hd) });
        break :blk try kernels.ropeTail(sc, qp, rope, pos, rd, false, .none, null);
    };
    if (ly.comp != null and sh.floor == null) try compress(sc, ctx, st, li, h, p0, none, sh, null);
    if (!qr_ring.in_place) ls.win.replace(sc.out(next_ring));
    const comp_src = if (ly.ratio > 0) c.latest(li, Config.isKvSource) else li;
    const comp_i8_raw = ly.ratio > 0 and ctx.attn_nax and st.offload_rt == null and
        if (st.layers[comp_src].comp) |*cm| (if (cm.pack) |pk| pk.mode == .sym_i8 and cm.dtype == .bfloat16 else false) else false;
    const picks = try compressedPicks(sc, ctx, st, li, h, qr, p0, 0, L, sh, 0, comp_i8_raw, null, false);
    if (w_mod.shared().width_probe) |t| {
        try t.put("a_q_{d}", .{li}, q);
        if (picks.topk.ctx != null) try t.put("a_topk_{d}", .{li}, picks.topk);
    }
    var grouped = false;
    var rode_split: ?kernels.HcSplit = null;
    const o = try kernels.attnDecode(sc, .{
        .q = q,
        .ring = ls.win.buf.array,
        .comp = if (picks.store) |st_c| st_c.buf.array else picks.comp_rows,
        .comp_scales = if (picks.store) |st_c| st_c.sbuf.array else none,
        .comp_n = if (picks.store != null) (p0 + L) / ly.ratio else 0,
        .pack_mode = if (picks.store) |st_c| st_c.pack.?.mode else .fp4_e4m3,
        .pack_group = if (picks.store) |st_c| st_c.pack.?.group else 0,
        .topk = picks.topk,
        .sink = ly.sink,
        .p0 = p0,
        .window = effWindow(c, sh),
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
        .freqs = rope,
        .rd = rd,
        .qat_fp8 = ctx.qat_on,
        .out_dt = ctx.act,
        .ratio = picks.ratio,
        .mixes = if (ride) |rs| .{ .z = rs.z, .hc = c.hc_mult, .iters = c.hc_iters, .eps = eps } else null,
        .split = &rode_split,
        .apart = ctx.attn_apart,
        .nax = ctx.attn_nax,
        .groups = if (ctx.tap == null and ctx.trace == null and w_mod.shared().width_probe == null and c.heads % c.o_groups == 0) c.o_groups else 0,
        .grouped = &grouped,
    });
    if (w_mod.shared().width_probe) |t| try t.put("a_o_{d}", .{li}, o);
    return try decodeOut(sc, ctx, li, .{ .o = o, .grouped = grouped, .split = rode_split }, ride);
}

/// Precomputed per-segment slices hoisted across a joined layer in `attentionRowsJoined`.
const PreJoined = struct {
    q_roped: A = none,
    comp_proj: ?[2]A = null,
    comp_done: bool = false,
    ring_done: bool = false,
    span_dst: ?mla_joined.SpanDst = null,
    idx: ?PreIdx = null,
};

/// The decode branch of `attention` up to its heads, for one request's rows `h` over its state: `in` (`attnQuery`) and
/// `q_flat` (`wq_b`, `[L, H*hd]`, or none when `pre.q_roped` is supplied) are its rows of projections that read no
/// state, so a joined layer makes them once for every request (`attentionRows`); `z` the mixes the kernel rides.
fn decodeHeads(sc: *Scope, ctx: AttnCtx, st: *State, li: usize, h: A, L: usize, in: [3]A, q_flat: A, p0: usize, sh: *Shared, z: ?A, pre: PreJoined) !DecodeHeads {
    var decode_args = try prepareHeads(sc, ctx, st, li, h, L, in, q_flat, p0, sh, z, pre);
    var grouped = false;
    var rode_split: ?kernels.HcSplit = null;
    decode_args.grouped = &grouped;
    decode_args.split = &rode_split;
    const o = if (pre.span_dst) |sd|
        try mla_joined.attnDecodeSpan(sc, decode_args, sd)
    else
        try kernels.attnDecode(sc, decode_args);
    if (ctx.prof(L)) |p| try p.mark(.core, &.{o});
    if (w_mod.shared().width_probe) |t| try t.put("a_o_{d}", .{li}, o);
    return .{ .o = o, .grouped = grouped, .split = rode_split };
}

fn prepareHeads(sc: *Scope, ctx: AttnCtx, st: *State, li: usize, h: A, L: usize, in: [3]A, q_flat: A, p0: usize, sh: *Shared, z: ?A, pre: PreJoined) !kernels.DecodeArgs {
    const c = ctx.cfg;
    const ly = &ctx.layers[li];
    const ls = &st.layers[li];
    const hd = c.head_dim;
    const H = c.heads;
    const rd = c.rope_dim;
    const rope = ctx.ropeFor(li).freqs;
    const pf = ctx.prof(L);
    const qr = in[0];

    var q: A = none;
    var kv: A = none;
    var next_ring = none;
    var ring_in_place = false;
    if (pre.q_roped.ctx != null and pre.ring_done) {
        q = pre.q_roped;
        ring_in_place = true;
    } else {
        const pos = try sh.pos(sc, p0, L, 1);
        const joint = ctx.fusedOn(sc) and pf == null and kernels.kvRowFits(hd) and (pre.q_roped.ctx != null or mlx.mlx_array_dtype(q_flat) == mlx.mlx_array_dtype(in[1]));
        const ring_joint = joint and ls.win.dt == mlx.mlx_array_dtype(in[1]) and ls.win.width == hd and hd % 8 == 0;
        if (pre.q_roped.ctx != null) {
            q = pre.q_roped;
            if (ring_joint and try kernels.kvRowRingInPlace(sc, in[1], ly.kv_norm, rope, pos, rd, c.eps, ctx.qat_on, ls.win.buf.array, ls.win.cap)) {
                ring_in_place = true;
            } else {
                kv = try windowRow(sc, ctx, ly, in[1], rope, pos);
            }
        } else if (ring_joint and try kernels.ropeKvRingInPlace(sc, q_flat, in[1], ly.kv_norm, rope, pos, H, rd, c.eps, ctx.qat_on, ls.win.buf.array, ls.win.cap)) {
            q = try sc.reshape(q_flat, &.{ ci(L), ci(H), ci(hd) });
            ring_in_place = true;
        } else {
            const q_proj = try sc.reshape(q_flat, &.{ ci(L), ci(H), ci(hd) });
            const rk: ?kernels.QKv = if (ring_joint) blk: {
                const r = try kernels.ropeKvRing(sc, q_proj, in[1], ly.kv_norm, rope, pos, rd, c.eps, ctx.qat_on, ls.win.buf.array, ls.win.cap, ls.win.width);
                next_ring = r.ring;
                break :blk .{ .q = r.q, .kv = none };
            } else if (joint) try kernels.ropeKv(sc, q_proj, in[1], ly.kv_norm, rope, pos, rd, c.eps, ctx.qat_on) else null;
            q = if (rk) |r| r.q else try ropeQ(sc, ctx, q_proj, rope, pos, false, .none, null);
            if (pf) |p| try p.mark(.q, &.{ qr, q });
            kv = if (rk) |r| r.kv else try windowRow(sc, ctx, ly, in[1], rope, pos);
            if (pf) |p| try p.mark(.kv_row, &.{kv});
        }
    }

    if (ly.comp != null and sh.floor == null and !pre.comp_done) try compress(sc, ctx, st, li, h, p0, in[2], sh, pre.comp_proj);
    if (pf) |p| {
        var ev: std.ArrayList(A) = .empty;
        defer ev.deinit(sc.a);
        try w_mod.appendStateArrays(sc.a, &ev, ls);
        try p.mark(.compress, ev.items);
    }

    // The ring holds this chunk's rows before the kernel reads them; the heads leave inverse-rotated.
    if (ring_in_place) {
        // `ls.win.buf.array` was updated directly (with automatic CoW if shared).
    } else if (next_ring.ctx != null) {
        ls.win.replace(sc.out(next_ring));
    } else {
        try ls.win.write(kv, p0, sc.s);
    }
    // Unpack FP4 picks once at KV/index-owner layers; `sym_i8` runs zero-spill `unpack_f16` directly off the store.
    const comp_src = if (ly.ratio > 0) c.latest(li, Config.isKvSource) else li;
    const comp_i8_raw = ly.ratio > 0 and ctx.attn_nax and st.offload_rt == null and
        if (st.layers[comp_src].comp) |*cm| (if (cm.pack) |pk| pk.mode == .sym_i8 and cm.dtype == .bfloat16 else false) else false;
    const picks = try compressedPicks(sc, ctx, st, li, h, qr, p0, 0, L, sh, 0, comp_i8_raw, pre.idx, false);
    if (pf) |p| try p.mark(.indexer, &.{ ls.win.buf.array, if (picks.store) |st_c| st_c.buf.array else picks.comp_rows, picks.topk });
    if (w_mod.shared().width_probe) |t| {
        try t.put("a_q_{d}", .{li}, q);
        if (picks.topk.ctx != null) try t.put("a_topk_{d}", .{li}, picks.topk);
    }
    return .{
        .q = q,
        .ring = ls.win.buf.array,
        .comp = if (picks.store) |st_c| st_c.buf.array else picks.comp_rows,
        .comp_scales = if (picks.store) |st_c| st_c.sbuf.array else none,
        .comp_n = if (picks.store != null) (p0 + L) / ly.ratio else 0,
        .pack_mode = if (picks.store) |st_c| st_c.pack.?.mode else .fp4_e4m3,
        .pack_group = if (picks.store) |st_c| st_c.pack.?.group else 0,
        .topk = picks.topk,
        .sink = ly.sink,
        .p0 = p0,
        .window = effWindow(c, sh),
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
        .freqs = rope,
        .rd = rd,
        .qat_fp8 = ctx.qat_on,
        .out_dt = ctx.act,
        .ratio = picks.ratio,
        // Grouped, the heads are the output projection's banks as they leave: no transposed copy from two rows on.
        .mixes = if (z) |zz| .{ .z = zz, .hc = c.hc_mult, .iters = c.hc_iters, .eps = try kernels.hcEps(sc, c.eps, c.hc_eps) } else null,
        .apart = ctx.attn_apart,
        .nax = ctx.attn_nax,
        .groups = if (ctx.tap == null and ctx.trace == null and w_mod.shared().width_probe == null and c.heads % c.o_groups == 0) c.o_groups else 0,
    };
}

/// The output projection of decode heads `dh` (every request's rows of a joined layer, or one request's), expanding into
/// the streams where `ride` asks and the projection's finish can.
fn decodeOut(sc: *Scope, ctx: AttnCtx, li: usize, dh: DecodeHeads, ride: ?RideSplit) !A {
    const ly = &ctx.layers[li];
    if (ride) |rs| if (dh.split) |sp| {
        rs.out.* = .{ .pre = sp.pre, .post = sp.post, .comb = sp.comb };
    };
    if (ride) |rs| if (rs.out.*) |sp| if (rs.allow_expand and !tp.on() and ly.wo_b.stq != null and ctx.trace == null and w_mod.shared().width_probe == null) {
        var req: ExpandReq = .{ .e = .{ .x = rs.x, .post = sp.post, .comb = sp.comb } };
        const y = if (dh.grouped) try attnOutGrouped(sc, ctx, li, ly, dh.o, &req) else try attnOut(sc, ctx, li, ly, dh.o, ctx.qat_on, &req);
        rs.expanded.* = req.done;
        return y;
    };
    return if (dh.grouped) attnOutGrouped(sc, ctx, li, ly, dh.o, null) else attnOut(sc, ctx, li, ly, dh.o, ctx.qat_on, null);
}

/// One request's rows in a joined layer (`extendRows`): its state, positions and pass, and where its rows sit.
pub const AttnSeg = struct { st: *State, p0: usize, sh: *Shared, span: usize, row: usize, rows: usize };

/// `attentionRows` at decode widths with every projection that reads no state joined: `attnQuery`, `wq_b`, in-place Q
/// RoPE, `hcSplitZ`, compressor linear projections and indexer query/weight projections run once across all rows, then
/// each request attends over its own state (`decodeHeads`), followed by one grouped output projection. Null where a
/// request's rows are not decode rows, or a probe or the profile reads the layer per request.
fn attentionRowsJoined(sc: *Scope, ctx: AttnCtx, li: usize, h: A, segs: []const AttnSeg, ride: ?RideSplit) !?A {
    const L = dim(h, 0);
    if (ctx.prof(L) != null or ctx.tap != null or ctx.trace != null or w_mod.shared().width_probe != null) return null;
    const c = ctx.cfg;
    for (segs) |sg| if (!decodeAttnFits(sc, ctx, sg.st, li, sg.rows, effWindow(c, sg.sh))) return null;
    const ly = &ctx.layers[li];
    const n = segs.len;
    const fus = ctx.fusedOn(sc);
    const rope = ctx.ropeFor(li).freqs;
    const in = try attnQuery(sc, ctx, ly, h, ctx.maxJoinedRows());

    // One flat position vector across every segment's rows feeds fused wq_b tail RoPE, ratio-1 compression, and indexer Q RoPE.
    var pos_host_local: [mla_joined.max_joined_rows]i32 = undefined;
    const pos_host = try scratch(i32, sc.a, &pos_host_local, L);
    defer if (pos_host.len > pos_host_local.len) sc.a.free(pos_host);
    var all_no_floor = true;
    var any_clen = false;
    for (segs) |sg| {
        if (sg.sh.floor != null) all_no_floor = false;
        const skip_comp = sg.sh.loop_window > 0 and sg.sh.loop_window <= c.window;
        if (!skip_comp and ly.ratio > 0 and (sg.p0 + sg.rows) / ly.ratio > 0) any_clen = true;
        for (0..sg.rows) |t| pos_host[sg.row + t] = @intCast(sg.p0 + t);
    }
    const pos_all = try sc.ints(pos_host, &.{ci(L)});

    // Fuse Q tail RoPE directly into wq_b in registers across all joined rows; fall back to in-place tail RoPE when unavailable.
    const q_all = blk: {
        const has_qb_lora = if (ly.lora) |ll| (if (ll.qb) |p| (!p.zero and p.scale != 0.0) else false) else false;
        if (!has_qb_lora) if (ly.wq_b.stq) |qb| if (try exl3.linear.linearRope(sc.s, in[0], qb.p, qb.dec, .{ .rows = sc.rows }, .{ .freqs = rope, .pos = pos_all, .hd = ci(c.head_dim), .rd = ci(c.rope_dim) })) |q_flat| {
            break :blk try sc.reshape(try sc.keep(q_flat), &.{ ci(L), ci(c.heads), ci(c.head_dim) });
        };
        if (fus and c.rope_dim > 0 and c.rope_dim % 2 == 0 and c.head_dim % 2 == 0) {
            if (try qProjRopeLora(sc, ly, in[0], rope, pos_all, c.head_dim, c.rope_dim)) |q_flat| {
                break :blk try sc.reshape(q_flat, &.{ ci(L), ci(c.heads), ci(c.head_dim) });
            }
        }
        const q_flat = try qProj(sc, ly, in[0]);
        if (fus and try kernels.ropeTailInPlace(sc, q_flat, rope, pos_all, L, c.heads, c.head_dim, c.rope_dim)) {
            break :blk try sc.reshape(q_flat, &.{ ci(L), ci(c.heads), ci(c.head_dim) });
        }
        const q3 = try sc.reshape(q_flat, &.{ ci(L), ci(c.heads), ci(c.head_dim) });
        break :blk try ropeQ(sc, ctx, q3, rope, pos_all, false, .none, null);
    };

    // Hoist compressor projections across all joined rows.
    var comp_done_all = false;
    var comp_proj_all: ?[2]A = null;
    if (ly.comp) |*cw| if (all_no_floor) {
        if (ly.ratio == 1) {
            const wkv_ok = in[2].ctx != null or cw.wkv.stq != null;
            const wk_ok = ly.idx == null or ly.idx.?.wk == null or ly.idx.?.wk.?.stq != null;
            if (wkv_ok and wk_ok) {
                const latent_all = try sc.rms(if (in[2].ctx != null) in[2] else try cw.wkv.apply(sc, h), cw.norm, c.eps);
                var k_all = none;
                if (ly.idx) |*iw| if (iw.wk) |*wk| {
                    k_all = try ropeQ(sc, ctx, try sc.rms(try wk.apply(sc, latent_all), iw.k_norm, c.eps), ctx.rope_yarn.freqs, pos_all, false, .fp4_ue8m0, null);
                };
                const comp_qat: kernels.RopeQat = if (ctx.cfg.comp_i8 and !ctx.cfg.comp_i8_keep_fp4_qat) .none else .fp4_e4m3;
                const rot_all = try ropeQ(sc, ctx, latent_all, ctx.rope_yarn.freqs, pos_all, false, comp_qat, null);
                for (segs) |sg| {
                    const r0 = sg.row;
                    const r1 = sg.row + sg.rows;
                    const ls = &sg.st.layers[li];
                    if (k_all.ctx != null) try ls.idx_k.?.append(sc, try sc.slice(k_all, 0, r0, r1));
                    try appendCompRow(sc, ctx, sg.st, li, ls, try sc.slice(rot_all, 0, r0, r1));
                }
                comp_done_all = true;
            }
        } else if (L <= @as(usize, @intCast(exl3.project_rows.rowsMax(sc.rows)))) {
            if (cw.shared) |sh| {
                const xf = try sc.astype(h, .float32);
                var proj: [2]A = undefined;
                try w_mod.sharedApply(sc, sh, cw.wkv.stq.?.dec, xf, &proj);
                comp_proj_all = proj;
            } else if (denseNarrow(fus, &cw.wkv, h) and denseNarrow(fus, &cw.wgate.?, h)) {
                const xf = try sc.astype(h, .float32);
                comp_proj_all = .{ try denseLin(sc, ctx, &cw.wkv, xf), try denseLin(sc, ctx, &cw.wgate.?, xf) };
            }
        }
    };

    // Split hyper-connection mixes once for all rows (replaces N per-request riding splits and 3 N-way concats).
    const split_all: ?kernels.HcSplit = if (ride) |rs|
        try kernels.hcSplitZ(sc, rs.z, c.hc_mult, c.hc_iters, try kernels.hcEps(sc, c.eps, c.hc_eps))
    else
        null;

    // Collapse all joined segments' in-place KV window ring writes into a single batched launch (up to 8 rings/dispatch).
    var ring_done_all = false;
    if (n > 1 and fus) {
        var targets_local: [store_mod.max_joined_slots]mla_joined.RingTarget = undefined;
        const targets = try scratch(mla_joined.RingTarget, sc.a, &targets_local, n);
        defer if (targets.len > targets_local.len) sc.a.free(targets);
        for (segs, 0..) |sg, i| {
            const ls = &sg.st.layers[li];
            targets[i] = .{ .ring = ls.win.buf.array, .cap = ls.win.cap, .row = sg.row, .rows = sg.rows };
        }
        ring_done_all = try mla_joined.kvRowRingBatchInPlace(sc, in[1], ly.kv_norm, rope, pos_all, c.rope_dim, c.eps, ctx.qat_on, targets);
    }

    // Zero-copy strided attention output: on Cooler with `n > 1`, allocate one `[og, L, H/og * D]` (or `[L, H, D]`)
    // buffer on the first segment and let every segment write its disjoint rows directly (`bindOutDisjoint`),
    // eliminating the per-layer `concat` copy and inter-segment output barriers.
    const use_span = n > 1;
    var joined_out: A = none;
    const os: []A = if (use_span) &.{} else try sc.a.alloc(A, n);
    defer if (!use_span) sc.a.free(os);
    const seg_grouped: []bool = if (use_span) &.{} else try sc.a.alloc(bool, n);
    defer if (!use_span) sc.a.free(seg_grouped);
    var any_grouped = false;

    var attn_sc = ctx.scope();
    defer attn_sc.deinit();

    // Hoist indexer query & head-weight projections across all joined rows when any segment scores compressed keys.
    var idx_all: ?PreIdx = null;
    if (ly.idx) |*iw| if (L <= JOINED_NARROW_ROWS and iw.wq_b.stq != null and (iw.weights_proj.stq != null or denseNarrow(fus, &iw.weights_proj, h) or (L > NARROW_ROWS and iw.weights_proj.s.ctx == null))) {
        if (any_clen) {
            const iq = try ropeQ(&attn_sc, ctx, try attn_sc.reshape(try iw.wq_b.apply(&attn_sc, in[0]), &.{ ci(L), ci(c.index_heads), ci(c.index_head_dim) }), ctx.rope_yarn.freqs, pos_all, false, .fp4_ue8m0, .float32);
            const iwts = try indexWeights(&attn_sc, fus, &iw.weights_proj, h);
            idx_all = .{ .q = iq, .wts = iwts };
        }
    };

    var slots: [mla_joined.max_joined_rows]mla_joined.SpanSlot = undefined;
    const batch = use_span and n <= slots.len and L <= mla_joined.max_joined_rows and ctx.attn_nax and
        kernels.attnDecodeNaxFits(c.heads, c.head_dim, mlx.mlx_array_dtype(q_all), ctx.act, false, 0);
    for (segs, 0..) |sg, i| {
        var sg_sc = ctx.scope();
        defer sg_sc.deinit();
        const r0 = sg.row;
        const r1 = sg.row + sg.rows;
        var mine: [3]A = .{ none, none, none };
        if (ly.idx != null and idx_all == null and in[0].ctx != null) mine[0] = try sg_sc.slice(in[0], 0, r0, r1);
        if (!ring_done_all and in[1].ctx != null) mine[1] = try sg_sc.slice(in[1], 0, r0, r1);
        if (!comp_done_all and in[2].ctx != null) mine[2] = try sg_sc.slice(in[2], 0, r0, r1);
        const pre: PreJoined = .{
            .q_roped = try sg_sc.slice(q_all, 0, r0, r1),
            .comp_proj = if (comp_proj_all) |cp| .{ try sg_sc.slice(cp[0], 0, r0, r1), try sg_sc.slice(cp[1], 0, r0, r1) } else null,
            .comp_done = comp_done_all,
            .ring_done = ring_done_all,
            .span_dst = if (use_span) .{ .into = joined_out, .first = r0, .rows = L } else null,
            .idx = if (idx_all) |ia| .{ .q = try sg_sc.slice(ia.q, 0, r0, r1), .wts = try sg_sc.slice(ia.wts, 0, r0, r1) } else null,
        };
        if (batch) {
            // Retain slot-local projections and picks until all segments are ready.
            var args = try prepareHeads(&sg_sc, ctx, sg.st, li, try sg_sc.slice(h, 0, r0, r1), sg.rows, mine, none, sg.p0, sg.sh, null, pre);
            args.q = try attn_sc.share(args.q);
            if (args.comp.ctx != null) args.comp = try attn_sc.share(args.comp);
            if (args.topk.ctx != null) args.topk = try attn_sc.share(args.topk);
            slots[i] = .{ .args = args, .first = r0 };
            continue;
        }
        const dh = try decodeHeads(&sg_sc, ctx, sg.st, li, try sg_sc.slice(h, 0, r0, r1), r1 - r0, mine, none, sg.p0, sg.sh, null, pre);
        if (use_span) {
            if (joined_out.ctx == null) joined_out = try attn_sc.keep(sg_sc.out(dh.o));
        } else {
            seg_grouped[i] = dh.grouped;
            any_grouped = any_grouped or dh.grouped;
            os[i] = try attn_sc.keep(sg_sc.out(dh.o));
        }
    }
    if (batch) joined_out = try mla_joined.decodeBatch(&attn_sc, q_all, slots[0..n]);
    const res = blk: {
        var post_sc = ctx.scope();
        defer post_sc.deinit();
        const joined: DecodeHeads = if (use_span) .{
            .o = joined_out,
            .grouped = c.heads % c.o_groups == 0,
            .split = split_all,
        } else blk_cat: {
            // If a multi-row verify segment crossed an attention split count and returned ungrouped `[Ls, H, hd]` while
            // peer segments returned grouped `[og, Ls, H/og*hd]`, transpose the ungrouped slice to match the grouped banks.
            if (any_grouped) {
                const og = c.o_groups;
                const gin = c.heads * c.head_dim / og;
                for (segs, 0..) |sg, i| if (!seg_grouped[i]) {
                    os[i] = try post_sc.transpose(try post_sc.reshape(os[i], &.{ ci(sg.rows), ci(og), ci(gin) }), &.{ 1, 0, 2 });
                };
            }
            break :blk_cat .{
                .o = try post_sc.concat(os, if (any_grouped) 1 else 0),
                .grouped = any_grouped,
                .split = split_all,
            };
        };
        const out = try decodeOut(&post_sc, ctx, li, joined, ride);
        break :blk try sc.keep(post_sc.out(out));
    };
    return res;
}

/// The attention of a joined layer: each request's rows over its own state and positions, as its own forward runs
/// them (its ride on its slice too), the outputs and the rides' splits joined in row order.
pub fn attentionRows(sc: *Scope, ctx: AttnCtx, li: usize, h: A, segs: []const AttnSeg, ride: ?RideSplit) !A {
    if (try attentionRowsJoined(sc, ctx, li, h, segs, ride)) |y| {
        if (ride) |rs| if (rs.out.* == null) {
            rs.expanded.* = false;
        };
        return y;
    }
    const n = segs.len;
    const outs = try sc.a.alloc(A, n);
    defer sc.a.free(outs);
    const parts = try sc.a.alloc(A, 3 * n);
    defer sc.a.free(parts);
    var rode: ?bool = null;
    var expanded: ?bool = null;
    for (segs, 0..) |sg, i| {
        const r0 = sg.row;
        const r1 = sg.row + sg.rows;
        var split: ?qat_mod.Split = null;
        var exp = false;
        const own: ?RideSplit = if (ride) |rs| .{ .z = try sc.slice(rs.z, 0, r0, r1), .out = &split, .x = try sc.slice(rs.x, 0, r0, r1), .expanded = &exp, .allow_expand = rs.allow_expand } else null;
        outs[i] = try attention(sc, ctx, sg.st, li, try sc.slice(h, 0, r0, r1), sg.p0, sg.sh, sg.span, own);
        // Every request takes the same road: one stream of the joined layer cannot be part expanded.
        if (expanded) |e| if (e != exp) return error.Dsv41RowsRoadsDiffer;
        expanded = exp;
        if (rode) |r| if (r != (split != null)) return error.Dsv41RowsRoadsDiffer;
        rode = split != null;
        if (split) |sp| {
            parts[i] = sp.pre;
            parts[n + i] = sp.post;
            parts[2 * n + i] = sp.comb;
        }
    }
    if (ride) |rs| {
        rs.expanded.* = expanded.?;
        if (rode.?) rs.out.* = .{ .pre = try sc.concat(parts[0..n], 0), .post = try sc.concat(parts[n .. 2 * n], 0), .comb = try sc.concat(parts[2 * n ..], 0) };
    }
    return sc.concat(outs, 0);
}

/// `kernels.attnFused` over a span's `picks`: a packed store is decoded inside the kernel when `q` is the store's dtype.
pub fn fusedHeads(sc: *Scope, sink: A, q: A, keys_w: A, wp: usize, window: usize, picks: Picks, scale: f32, out_dt: mlx.mlx_dtype, epi: ?kernels.Epilogue, nax: bool) !A {
    const rep = rep_stage.enter(.attn_sparse);
    defer rep.end();
    const rows = picks.store orelse return kernels.attnFused(sc, sink, q, keys_w, wp, window, picks.comp_rows, picks.topk, scale, out_dt, epi, nax);
    if (rows.buf.array.ctx == null or rows.sbuf.array.ctx == null)
        return kernels.attnFused(sc, sink, q, keys_w, wp, window, none, none, scale, out_dt, epi, nax);
    const pk = rows.pack.?;
    const codes_cap = dim(rows.buf.array, 0);
    const scales_cap = dim(rows.sbuf.array, 0);
    const live = @min(picks.comp_n orelse rows.used, @min(codes_cap, scales_cap));
    if (live == 0) return kernels.attnFused(sc, sink, q, keys_w, wp, window, none, none, scale, out_dt, epi, nax);
    const codes = if (live < codes_cap) try sc.slice(rows.buf.array, 0, 0, live) else rows.buf.array;
    const scales = if (live < scales_cap) try sc.slice(rows.sbuf.array, 0, 0, live) else rows.sbuf.array;
    return kernels.attnFusedPacked(sc, sink, q, keys_w, wp, window, codes, scales, pk.mode, pk.group, picks.topk, scale, out_dt, epi, nax);
}

/// Per-request DSpark stage windows joined into one `draftBatch` stage pass.
pub const DsBatch = struct {
    keys: []const A,
    rows: []const usize,
    p0s: []const usize = &.{},
    pos: A,
};

/// What a DSpark stage's block attends over: `keys`, its window of committed main rows, then the block's own rows.
/// `band` (`[rows, keys + rows]` bool) and `pos` (the rows' positions) default to one block at [p0, p0 + B) that sees
/// everything. With `batch` set, runs the stage projections once across multiple requests' draft blocks.
pub const DsKeys = struct { keys: A = none, band: A = none, pos: A = none, batch: ?DsBatch = null };

fn suhFirstTwoRowsEqual(_: S, suh: A, in_dim: c_int) !bool {
    const sh = mlx.getShape(suh);
    if (sh.len != 2 or sh[0] < 2 or sh[1] != in_dim or mlx.mlx_array_dtype(suh) != .float16) return false;
    const bytes = mlx.mlx_array_data_uint8(suh) orelse return false;
    const row_bytes: usize = @as(usize, @intCast(in_dim)) * 2;
    return std.mem.eql(u8, bytes[0..row_bytes], bytes[row_bytes .. 2 * row_bytes]);
}

/// Wide-prefill stacked `wq_a || wkv` through `ly.in_shared`: when `wq_a` and `wkv` share identical `suh`,
/// runs one `prepareIndexedI8` and one `denseNaxI8FastFused` over `sh.p.trellis` (columns `0..q_out+kv_out`),
/// bit-exact with separate `wq_a.apply` + `wkv.apply`.
fn attnInWideShared(sc: *Scope, ly: *const Layer, h: A) !?[2]A {
    const sh = ly.in_shared orelse return null;
    if (sh.count < 2 or sh.p.columns != null) return null;
    if (exl3.linear.isForceArmSet() or sc.rows.thru_bf16 or sc.rows.out_f32) return null;
    const qa = ly.wq_a.stq orelse return null;
    const kv = ly.wkv.stq orelse return null;
    if (!std.meta.eql(qa.dec, kv.dec)) return null;
    const hsh = mlx.getShape(h);
    if (hsh.len != 2) return null;
    const rows: usize = @intCast(hsh[0]);
    const in_dim = hsh[1];
    if (rows <= @as(usize, @intCast(exl3.project_rows.rowsMax(sc.rows))) or @rem(in_dim, 128) != 0) return null;
    if (mlx.mlx_array_dtype(sh.p.trellis) != .uint16 or mlx.mlx_array_dtype(sh.p.suh) != .float16 or mlx.mlx_array_dtype(sh.p.svh) != .float16) return null;
    const tsh = mlx.getShape(sh.p.trellis);
    if (tsh.len != 4 or tsh[0] != 1 or tsh[1] * 16 != in_dim) return null;
    const q_out = sh.cols[1];
    const total_out = sh.cols[2];
    if (q_out <= 0 or total_out <= q_out or @rem(total_out, 128) != 0) return null;
    if (if (sh.count > 2) tsh[2] * 16 < total_out else tsh[2] * 16 != total_out) return null;
    if (!exl3.kernels.denseI8FastServesDims(sc.s, rows, in_dim, total_out, 1, exl3.kernels.DENSE_I8_FAST_MIN_ROWS, 2 * cfg_mod.trunk_decoded_max_weights)) return null;
    const rate = exl3.kernels.packedRate(tsh[3]) catch return null;
    if (!exl3.kernels.int8NaxServes(qa.dec, rate, total_out)) return null;
    if (!(try suhFirstTwoRowsEqual(sc.s, sh.p.suh, in_dim))) return null;

    try qa.dec.requireTable();
    exl3.kernels.setDecodeParams(qa.dec);
    const inputs = try exl3.linear.gemmInputs(1, rows, exl3.kernels.gemmWindowRows());
    var prepared = try exl3.kernels.prepareIndexedI8(sc.s, h, qa.p.suh, inputs.slots);
    defer prepared.deinit();
    const cols_view: ?exl3.kernels.TileView = if (sh.count > 2) .{ .it = tsh[1], .it_lo = 0, .ot = @divExact(total_out, 16), .ot_lo = 0 } else null;
    const svh = if (sh.count > 2) try sc.slice(sh.p.svh, 1, 0, @intCast(total_out)) else sh.p.svh;
    const y = try sc.keep(try exl3.kernels.denseNaxI8FastFused(sc.s, prepared, sh.p.trellis, svh, cols_view, mlx.mlx_array_dtype(h), false));
    return .{ try sc.slice(y, -1, 0, @intCast(q_out)), try sc.slice(y, -1, @intCast(q_out), @intCast(total_out)) };
}

/// The attention input's projections: wq_a, wkv and (none past the stacked bank) a ratio-1 compressor's wkv, from one
/// launch at decode widths.
fn attnIn(sc: *Scope, ly: *const Layer, h: A, max_rows: usize) ![3]A {
    const shared_max = @min(max_rows, @as(usize, @intCast(exl3.project_rows.rowsMax(sc.rows))));
    if (ly.in_shared) |sh| if (dim(h, 0) <= shared_max) {
        var outs: [3]A = .{ none, none, none };
        try w_mod.sharedApply(sc, sh, ly.wq_a.stq.?.dec, h, outs[0..sh.count]);
        return outs;
    };
    if (try attnInWideShared(sc, ly, h)) |pair| return .{ pair[0], pair[1], none };
    var shared_outs: [2]A = .{ none, none };
    if (try Lin.applyShared(sc, h, &.{ &ly.wq_a, &ly.wkv }, &shared_outs)) {
        return .{ shared_outs[0], shared_outs[1], none };
    }
    return .{ try ly.wq_a.apply(sc, h), try ly.wkv.apply(sc, h), none };
}

/// The attention input's projections in exact `.float32` (for `.trainer` LoRA): stacked `in_shared` in one
/// BF16-in -> FP32-out launch at decode widths, or individual `applyF32Out` launches past `max_rows` / non-STQ.
fn attnInF32(sc: *Scope, ly: *const Layer, h: A, max_rows: usize) ![3]A {
    const shared_max = @min(max_rows, @as(usize, @intCast(exl3.project_rows.rowsMax(sc.rows))));
    if (ly.in_shared) |sh| if (dim(h, 0) <= shared_max) {
        var outs: [3]A = .{ none, none, none };
        try w_mod.sharedApplyF32Out(sc, sh, ly.wq_a.stq.?.dec, h, outs[0..sh.count]);
        return outs;
    };
    return .{ try ly.wq_a.applyF32Out(sc, h), try ly.wkv.applyF32Out(sc, h), none };
}

/// The q-normed `qr` through wq_b, with the layer's delta.
fn qProj(sc: *Scope, ly: *const Layer, qr: A) !A {
    return w_mod.linLora(sc, &ly.wq_b, qr, if (ly.lora) |ll| ll.qb else null);
}

/// Projects `qr` through `ly.wq_b` + `ll.qb` LoRA + adjacent-pair tail-RoPE in 1 fused up-add+RoPE dispatch
/// (`loop_ops.loraUpAddRopeInto`), eliminating the separate `ropeTailInPlace` read-modify-write pass.
/// Returns null when `wq_b` has no active LoRA.
pub fn qProjRopeLora(sc: *Scope, ly: *const Layer, qr: A, freqs: A, pos: A, head_dim: usize, rope_dim: usize) !?A {
    const ll = ly.lora orelse return null;
    const p = ll.qb orelse return null;
    if (p.zero or p.scale == 0.0) return null;
    const dt = mlx.mlx_array_dtype(qr);
    var bsc = sc.child();
    defer bsc.deinit();
    const base = if (p.round == .trainer)
        (if (ly.wq_b.stq) |q| try q.applyF32Out(&bsc, qr) else blk: {
            const qf = try bsc.astype(qr, .float32);
            break :blk try ly.wq_b.apply(&bsc, qf);
        })
    else
        try ly.wq_b.apply(&bsc, qr);
    const mid = try bsc.keep(try loop_ops.loraDown(sc.s, qr, p.a_t));
    return try sc.keep(try loop_ops.loraUpAddRopeInto(sc.s, base, mid, p.b, p.scale, p.round, freqs, pos, head_dim, rope_dim, dt));
}

/// Fused non-stacked `wq_a` LoRA + `q_norm` (`loraDown` + `loraUpAddRmsNorm`), matching the stacked path bit-for-bit.
fn qLoraRms(sc: *Scope, base: A, h: A, p: w_mod.LoraPair, q_norm: A, eps: f32, dt: mlx.mlx_dtype) !A {
    var msc = sc.child();
    defer msc.deinit();
    const mid = try msc.keep(try loop_ops.loraDown(sc.s, h, p.a_t));
    return sc.keep(try loop_ops.loraUpAddRmsNorm(sc.s, base, mid, p.b, p.scale, p.round, q_norm, eps, dt));
}

/// `attnIn` with its first output through `q_norm`: the query's low-rank row, normed. At decode widths the stacked
/// launch's finish norms it, one dispatch for the two.
pub fn attnQuery(sc: *Scope, ctx: AttnCtx, ly: *const Layer, h: A, max_rows: usize) ![3]A {
    const shared_max = @min(max_rows, @as(usize, @intCast(exl3.project_rows.rowsMax(sc.rows))));
    // An adapted wq_a's delta lands before q_norm, so the stacked launch's fused norm is skipped;
    // instead `loraUpAddRmsNorm` fuses wq_a's LoRA up-add and q_norm into 1 Metal dispatch.
    if (ly.lora) |ll| if (ll.attnIn()) {
        const dt = mlx.mlx_array_dtype(h);
        if (ll.attn_in_stack) |stk| {
            const pq = ll.q.?;
            const pkv = ll.kv.?;
            var msc = sc.child();
            defer msc.deinit();
            const mid = try msc.keep(try loop_ops.loraDown(sc.s, h, stk.a_t));
            const mid_q = try msc.slice(mid, -1, 0, stk.r0);
            const mid_kv = try msc.slice(mid, -1, stk.r0, stk.r0 + stk.r1);
            var in: [3]A = .{ none, none, none };
            if (pq.round != .trainer and pkv.round != .trainer) {
                var bsc = sc.child();
                defer bsc.deinit();
                const base_in = try attnIn(&bsc, ly, h, max_rows);
                in[0] = try sc.keep(try loop_ops.loraUpAddRmsNorm(sc.s, base_in[0], mid_q, pq.b, pq.scale, pq.round, ly.q_norm, ctx.cfg.eps, dt));
                in[1] = try sc.keep(try loop_ops.loraUpAddInto(sc.s, base_in[1], mid_kv, pkv.b, pkv.scale, pkv.round, dt));
                if (base_in[2].ctx != null) in[2] = try sc.share(base_in[2]);
            } else if (ly.in_shared != null and dim(h, 0) <= shared_max) {
                var bsc = sc.child();
                defer bsc.deinit();
                const base_in = try attnInF32(&bsc, ly, h, max_rows);
                const b0 = if (pq.round == .trainer) base_in[0] else try bsc.astype(base_in[0], dt);
                const b1 = if (pkv.round == .trainer) base_in[1] else try bsc.astype(base_in[1], dt);
                in[0] = try sc.keep(try loop_ops.loraUpAddRmsNorm(sc.s, b0, mid_q, pq.b, pq.scale, pq.round, ly.q_norm, ctx.cfg.eps, dt));
                in[1] = try sc.keep(try loop_ops.loraUpAddInto(sc.s, b1, mid_kv, pkv.b, pkv.scale, pkv.round, dt));
                if (base_in[2].ctx != null) in[2] = try sc.astype(base_in[2], dt);
            } else {
                const need_hf = (pq.round == .trainer and ly.wq_a.stq == null) or (pkv.round == .trainer and ly.wkv.stq == null);
                const hf = if (need_hf) try msc.astype(h, .float32) else none;
                {
                    var bsc = sc.child();
                    defer bsc.deinit();
                    const b0 = if (pq.round == .trainer)
                        (if (ly.wq_a.stq) |q| try q.applyF32Out(&bsc, h) else try ly.wq_a.apply(&bsc, hf))
                    else
                        try ly.wq_a.apply(&bsc, h);
                    in[0] = try sc.keep(try loop_ops.loraUpAddRmsNorm(sc.s, b0, mid_q, pq.b, pq.scale, pq.round, ly.q_norm, ctx.cfg.eps, dt));
                }
                {
                    var bsc = sc.child();
                    defer bsc.deinit();
                    const b1 = if (pkv.round == .trainer)
                        (if (ly.wkv.stq) |q| try q.applyF32Out(&bsc, h) else try ly.wkv.apply(&bsc, hf))
                    else
                        try ly.wkv.apply(&bsc, h);
                    in[1] = try sc.keep(try loop_ops.loraUpAddInto(sc.s, b1, mid_kv, pkv.b, pkv.scale, pkv.round, dt));
                }
            }
            return in;
        }
        const active_q: ?w_mod.LoraPair = if (ll.q) |p| (if (!p.zero and p.scale != 0.0) p else null) else null;
        const q_tr = if (active_q) |p| p.round == .trainer else false;
        const kv_tr = if (ll.kv) |p| (!p.zero and p.scale != 0.0 and p.round == .trainer) else false;
        if ((q_tr or kv_tr) and ly.in_shared != null and dim(h, 0) <= shared_max) {
            var bsc = sc.child();
            defer bsc.deinit();
            const base_in = try attnInF32(&bsc, ly, h, max_rows);
            var in: [3]A = .{ none, none, none };
            if (active_q) |pq| {
                const b0 = if (pq.round == .trainer) base_in[0] else try bsc.astype(base_in[0], dt);
                in[0] = try qLoraRms(sc, b0, h, pq, ly.q_norm, ctx.cfg.eps, dt);
            } else {
                in[0] = try sc.rms(try bsc.astype(base_in[0], dt), ly.q_norm, ctx.cfg.eps);
            }
            if (kv_tr) {
                var lp = ll.kv.?;
                lp.out_dtype = dt;
                in[1] = try sc.keep(try loop_ops.loraAddInto(sc.s, base_in[1], h, lp));
            } else {
                in[1] = try w_mod.loraSite(sc, &ly.wkv, h, try sc.astype(base_in[1], dt), ll.kv);
            }
            if (base_in[2].ctx != null) in[2] = try sc.astype(base_in[2], dt);
            return in;
        }
        if (q_tr or kv_tr) {
            const q_out = if (active_q) |pq| blk: {
                var bsc = sc.child();
                defer bsc.deinit();
                const b0 = if (pq.round == .trainer) try ly.wq_a.applyF32Out(&bsc, h) else try ly.wq_a.apply(&bsc, h);
                break :blk try qLoraRms(sc, b0, h, pq, ly.q_norm, ctx.cfg.eps, dt);
            } else try sc.rms(try ly.wq_a.apply(sc, h), ly.q_norm, ctx.cfg.eps);
            return .{ q_out, try w_mod.linLora(sc, &ly.wkv, h, ll.kv), none };
        }
        var in = try attnIn(sc, ly, h, max_rows);
        in[0] = if (active_q) |pq|
            try qLoraRms(sc, in[0], h, pq, ly.q_norm, ctx.cfg.eps, dt)
        else
            try sc.rms(in[0], ly.q_norm, ctx.cfg.eps);
        in[1] = try w_mod.loraSite(sc, &ly.wkv, h, in[1], ll.kv);
        return in;
    };
    if (ly.in_shared) |sh| if (dim(h, 0) <= shared_max) {
        var outs: [3]A = .{ none, none, none };
        const norm: exl3.project_rows.Norm = .{ .w = ly.q_norm, .eps = try kernels.hcEps(sc, ctx.cfg.eps, ctx.cfg.hc_eps), .cols = sh.cols[1] };
        if (try exl3.linear.linearSharedNormed(sc.s, h, sh, ly.wq_a.stq.?.dec, outs[0..sh.count], .{ .rows = sc.rows }, norm)) {
            for (outs[0..sh.count], 0..) |o, i| _ = sc.keep(o) catch |e| {
                for (outs[i + 1 .. sh.count]) |rest| _ = mlx.mlx_array_free(rest);
                return e;
            };
            return outs;
        }
    };
    var in = try attnIn(sc, ly, h, max_rows);
    in[0] = try sc.rms(in[0], ly.q_norm, ctx.cfg.eps);
    return in;
}

/// Whether `dsparkAttention` takes the NAX kernel (`attnDsparkNax`, where `B` and `nw` are runtime `meta` args)
/// rather than falling back to `attnCore`. Shared by `dsparkAttention`, `GroupTicks.covering`, and `warmOwnFills`.
pub fn dsparkNaxFits(c: *const Config, act: mlx.mlx_dtype, attn_nax: bool, fused: bool) bool {
    return attn_nax and fused and c.rope_dim > 0 and act == .bfloat16 and
        kernels.attnDecodeNaxFits(c.heads, c.head_dim, act, act, false, 0) and
        kernels.attnEpilogueFits(c.heads, c.head_dim, c.o_groups) and
        kernels.kvRowFits(c.head_dim);
}

/// Per-segment ring write descriptor and batched in-place KV window ring writer forwarded from `dsv41_mla_joined`.
pub const RingTarget = mla_joined.RingTarget;
pub const kvRowRingBatchInPlace = mla_joined.kvRowRingBatchInPlace;

/// Contiguous zero-copy slice bounds inside a ring buffer for `[lo, hi)`, or null when the window wraps.
pub const StageWindowSlice = struct { start: usize, end: usize };

pub fn stageWindowSliceBounds(cap: usize, lo: usize, hi: usize) !?StageWindowSlice {
    if (lo > hi or hi - lo > cap) return error.Dsv41RingBounds;
    const len = hi - lo;
    if (len == 0) return .{ .start = 0, .end = 0 };
    const start = lo % cap;
    if (start + len <= cap) return .{ .start = start, .end = start + len };
    return null;
}

/// Fills `[rows, hc]` initial hyper-connection pre-weights (`1.0` in column 0, `0.0` elsewhere).
pub fn fillDraftPreHost(out: []f32, rows: usize, hc: usize) void {
    std.debug.assert(out.len == rows * hc);
    @memset(out, 0.0);
    if (hc == 0) return;
    for (0..rows) |r| out[r * hc] = 1.0;
}

/// Compact lane selection plan mapping surviving `next_slots` back to their positions in `prev_slots`.
pub const LaneSpan = union(enum) {
    slice: struct { lo: usize, hi: usize },
    take: usize,
};

pub fn planSurvivingLanes(prev_slots: []const usize, next_slots: []const usize, out_lanes: []i32) LaneSpan {
    std.debug.assert(next_slots.len > 0 and next_slots.len <= prev_slots.len and out_lanes.len >= next_slots.len);
    var p: usize = 0;
    var contiguous = true;
    var first_lane: usize = 0;
    for (next_slots, 0..) |slot, a| {
        while (p < prev_slots.len and prev_slots[p] != slot) : (p += 1) {}
        std.debug.assert(p < prev_slots.len);
        out_lanes[a] = @intCast(p);
        if (a == 0) {
            first_lane = p;
        } else if (p != first_lane + a) {
            contiguous = false;
        }
        p += 1;
    }
    if (contiguous) return .{ .slice = .{ .lo = first_lane, .hi = first_lane + next_slots.len } };
    return .{ .take = next_slots.len };
}

/// Whether batched NAX `dsparkAttention` may fold `hcExpand` into `wo_b`'s finish (`linearExpanded`).
pub fn dsparkBatchCanExpand(allow_expand: bool, tp_on: bool, has_wo_b_stq: bool, has_width_probe: bool) bool {
    return allow_expand and !tp_on and has_wo_b_stq and !has_width_probe;
}

/// A DSpark stage's attention for the draft block `h` `[B, dim]`: every row sees the stage's window of committed main
/// rows and every row of the block, its own too (there is no causal mask). With `ds.batch`, hoists `attnQuery`,
/// `wq_b`, RoPE, `windowRow`, `hcSplitZ`, and `attnOut` once across all requests' draft blocks.
pub fn dsparkAttention(sc: *Scope, ctx: AttnCtx, li: usize, h: A, ds: DsKeys, p0: usize, ride: ?RideSplit) !A {
    const c = ctx.cfg;
    const ly = &ctx.layers[li];
    const B = dim(h, 0);
    const hd = c.head_dim;
    const rope = ctx.rope_plain.freqs;
    if (ds.batch) |batch| {
        const in = try attnQuery(sc, ctx, ly, h, ctx.maxJoinedRows());
        const qr = in[0];
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const n = batch.rows.len;
        var all_bf16 = batch.p0s.len == n and batch.keys.len == n;
        if (all_bf16) for (batch.keys) |wk| {
            if (mlx.mlx_array_dtype(wk) != .bfloat16) {
                all_bf16 = false;
                break;
            }
        };
        const can_nax_b = ctx.tap == null and ctx.trace == null and
            all_bf16 and
            dsparkNaxFits(c, ctx.act, ctx.attn_nax, ctx.fusedOn(sc));
        if (can_nax_b) {
            const q_flat = if (ly.wq_b.stq) |qb|
                (if (try exl3.linear.linearRope(sc.s, qr, qb.p, qb.dec, .{ .rows = sc.rows }, .{ .freqs = rope, .pos = batch.pos, .hd = ci(hd), .rd = ci(c.rope_dim) })) |y| try sc.keep(y) else null)
            else
                null;
            const q_all = if (q_flat) |qf|
                try sc.reshape(qf, &.{ ci(B), ci(c.heads), ci(hd) })
            else
                try ropeQ(sc, ctx, try sc.reshape(try ly.wq_b.apply(sc, qr), &.{ ci(B), ci(c.heads), ci(hd) }), rope, batch.pos, false, .none, null);
            const kv_all = try kernels.kvRow(sc, in[1], ly.kv_norm, rope, batch.pos, c.rope_dim, c.eps, ctx.qat_on);
            // Split hyper-connection mixes once for all rows ahead of attention/RDMA (matching `attentionRowsJoined`),
            // hiding `hc_split_part` ahead of `tp.sum`, unlocking fused `segFfnIn` for `B <= 8`, and enabling
            // `linearExpanded` on TP1.
            var split_all: ?kernels.HcSplit = null;
            if (ride) |rs| {
                const s = try kernels.hcSplitZ(sc, rs.z, c.hc_mult, c.hc_iters, try kernels.hcEps(sc, c.eps, c.hc_eps));
                split_all = s;
                rs.out.* = .{ .pre = s.pre, .post = s.post, .comb = s.comb };
            }
            var heads_local: [store_mod.max_joined_slots]A = undefined;
            const heads_g = try scratch(A, sc.a, &heads_local, n);
            defer if (heads_g.len > heads_local.len) sc.a.free(heads_g);
            var r0: usize = 0;
            for (batch.rows, batch.keys, batch.p0s, 0..) |br, win_k, p0_i, i| {
                const r1 = r0 + br;
                heads_g[i] = try kernels.attnDsparkNax(sc, try sc.slice(q_all, 0, r0, r1), win_k, try sc.slice(kv_all, 0, r0, r1), ly.sink, p0_i, scale, rope, c.rope_dim, ctx.qat_on, c.o_groups, null, null);
                r0 = r1;
            }
            const joined_g = if (n == 1) heads_g[0] else try sc.concat(heads_g, 1);
            if (ride) |rs| if (split_all) |s| if (dsparkBatchCanExpand(rs.allow_expand, tp.on(), ly.wo_b.stq != null, w_mod.shared().width_probe != null)) {
                var exp: ExpandReq = .{ .e = .{ .x = rs.x, .post = s.post, .comb = s.comb } };
                const y = try attnOutGrouped(sc, ctx, li, ly, joined_g, &exp);
                rs.expanded.* = exp.done;
                return y;
            };
            return attnOutGrouped(sc, ctx, li, ly, joined_g, null);
        }
        const q_all = try ropeQ(sc, ctx, try sc.reshape(try ly.wq_b.apply(sc, qr), &.{ ci(B), ci(c.heads), ci(hd) }), rope, batch.pos, false, .none, null);
        const kv_all = try windowRow(sc, ctx, ly, in[1], rope, batch.pos);
        var heads_local: [store_mod.max_joined_slots]A = undefined;
        const heads = try scratch(A, sc.a, &heads_local, n);
        defer if (heads.len > heads_local.len) sc.a.free(heads);
        var r0: usize = 0;
        for (batch.rows, batch.keys, 0..) |br, win_k, i| {
            const r1 = r0 + br;
            const keys_i = try sc.concat(&.{ win_k, try sc.slice(kv_all, 0, r0, r1) }, 0);
            const band_i = try sc.ge(try sc.zeros(&.{ ci(br), ci(dim(keys_i, 0)) }, .float32), try sc.f(0));
            heads[i] = try attnCore(sc, ly.sink, try sc.slice(q_all, 0, r0, r1), keys_i, band_i, none, none, scale, ctx.act);
            r0 = r1;
        }
        return attnOut(sc, ctx, li, ly, try ropeQ(sc, ctx, try sc.concat(heads, 0), rope, batch.pos, true, .none, null), false, null);
    }
    const pos = if (ds.pos.ctx != null) ds.pos else try w_mod.posArray(sc, p0, B, 1);
    const in = try attnQuery(sc, ctx, ly, h, exl3.project_rows.PROJECT_ROWS_MAX);
    const qr = in[0];
    try tapInput(ctx, li, .q_lora, qr);
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const can_nax = ds.pos.ctx == null and ds.band.ctx == null and ctx.tap == null and ctx.trace == null and
        mlx.mlx_array_dtype(ds.keys) == .bfloat16 and
        dsparkNaxFits(c, ctx.act, ctx.attn_nax, ctx.fusedOn(sc));
    if (can_nax) {
        const q_flat = if (ly.wq_b.stq) |qb|
            (if (try exl3.linear.linearRope(sc.s, qr, qb.p, qb.dec, .{ .rows = sc.rows }, .{ .freqs = rope, .pos = pos, .hd = ci(hd), .rd = ci(c.rope_dim) })) |y| try sc.keep(y) else null)
        else
            null;
        const q = if (q_flat) |qf|
            try sc.reshape(qf, &.{ ci(B), ci(c.heads), ci(hd) })
        else
            try ropeQ(sc, ctx, try sc.reshape(try ly.wq_b.apply(sc, qr), &.{ ci(B), ci(c.heads), ci(hd) }), rope, pos, false, .none, null);
        const kv_blk = try kernels.kvRow(sc, in[1], ly.kv_norm, rope, pos, c.rope_dim, c.eps, ctx.qat_on);
        const mixes: ?kernels.StageMixes = if (ride) |rs| .{ .z = rs.z, .hc = c.hc_mult, .iters = c.hc_iters, .eps = try kernels.hcEps(sc, c.eps, c.hc_eps) } else null;
        var sp: ?kernels.HcSplit = null;
        const heads_g = try kernels.attnDsparkNax(sc, q, ds.keys, kv_blk, ly.sink, p0, scale, rope, c.rope_dim, ctx.qat_on, c.o_groups, mixes, &sp);
        if (ride) |rs| if (sp) |s| {
            rs.out.* = .{ .pre = s.pre, .post = s.post, .comb = s.comb };
            if (rs.allow_expand and !tp.on()) {
                var exp: ExpandReq = .{ .e = .{ .x = rs.x, .post = s.post, .comb = s.comb } };
                const y = try attnOutGrouped(sc, ctx, li, ly, heads_g, &exp);
                rs.expanded.* = exp.done;
                return y;
            }
        };
        return attnOutGrouped(sc, ctx, li, ly, heads_g, null);
    }
    const q = try ropeQ(sc, ctx, try sc.reshape(try ly.wq_b.apply(sc, qr), &.{ ci(B), ci(c.heads), ci(hd) }), rope, pos, false, .none, null);
    const keys = try sc.concat(&.{ ds.keys, try windowRow(sc, ctx, ly, in[1], rope, pos) }, 0);
    const band = if (ds.band.ctx != null) ds.band else try sc.ge(try sc.zeros(&.{ ci(B), ci(dim(keys, 0)) }, .float32), try sc.f(0));
    const heads = try attnCore(sc, ly.sink, q, keys, band, none, none, scale, ctx.act);
    return attnOut(sc, ctx, li, ly, try ropeQ(sc, ctx, heads, rope, pos, true, .none, null), false, null);
}

/// The heads `o` `[L, H, hd]` (already inverse-rotated) through the output projections; `rounded`: they already left
/// the fp8 round trip (the decode kernels fold it in).
fn attnOut(sc: *Scope, ctx: AttnCtx, li: usize, ly: *const Layer, o: A, rounded: bool, expand: ?*ExpandReq) !A {
    const c = ctx.cfg;
    const L = dim(o, 0);
    const og = c.o_groups;
    const gin = c.heads * c.head_dim / og;
    const grouped = try sc.reshape(o, &.{ ci(L), ci(og), ci(gin) });
    const ob = if (rounded) grouped else try qatIf(sc, ctx, grouped, .fp8_ue8m0, 32);
    try tapInput(ctx, li, .wo_a_in, ob);
    return attnOutGrouped(sc, ctx, li, ly, try sc.transpose(ob, &.{ 1, 0, 2 }), expand);
}

fn woaApply(sc: *Scope, ly: *const Layer, obg: A) !A {
    if (ly.wo_a.stq) |q| return q.applyGrouped(sc, obg);
    if (ly.wo_a.s.ctx == null) return sc.matmul(obg, try sc.transpose(ly.wo_a.w, &.{ 0, 2, 1 }));
    if (w_mod.shared().exact_matmul) return sc.matmul(obg, try sc.transpose(try w_mod.dequant(sc, ly.wo_a.w, ly.wo_a.s, 8, "mxfp8", mlx.mlx_array_dtype(obg)), &.{ 0, 2, 1 }));
    if (sc.prefill_int8 and !w_mod.shared().exact_matmul and !@import("../fp8_block.zig").shared().reference_route and dim(obg, 2) >= 1024) {
        if (try @import("../fp8_int8_nax.zig").matmulMxfp8(sc.s, obg, ly.wo_a.w, ly.wo_a.s)) |out| {
            return sc.keep(out);
        }
    }
    var ro = mlx.mlx_array_new();
    return sc.res(mlx.mlx_quantized_matmul(&ro, obg, ly.wo_a.w, ly.wo_a.s, none, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", sc.s), &ro);
}

fn woaApplyF32Out(sc: *Scope, ly: *const Layer, obg: A) !A {
    if (ly.wo_a.stq) |q| return q.applyGroupedF32Out(sc, obg);
    return woaApply(sc, ly, try sc.astype(obg, .float32));
}

/// `attnOut` from the heads as `[og, L, in]`, rotated and rounded. With `expand`, the last projection's finish may
/// expand its rows into the request's streams (`done`), which then come back in place of the output.
fn attnOutGrouped(sc: *Scope, ctx: AttnCtx, li: usize, ly: *const Layer, obg: A, expand: ?*ExpandReq) !A {
    const L = dim(obg, 1);
    if (ly.lora) |ll| if (ll.out()) {
        const active_oa: ?w_mod.LoraPair = if (ll.oa) |p| (if (!p.zero and p.scale != 0.0) p else null) else null;
        const mid = if (active_oa) |p| blk: {
            const dt = mlx.mlx_array_dtype(obg);
            var bsc = sc.child();
            defer bsc.deinit();
            const base = if (p.round == .trainer) try woaApplyF32Out(&bsc, ly, obg) else try woaApply(&bsc, ly, obg);
            var lp = p;
            lp.out_dtype = dt;
            break :blk try sc.keep(try loop_ops.loraAddRowMajor(sc.s, base, obg, lp));
        } else blk: {
            const side: ?A = if (L > 1 and ctx.tap == null) if (ly.wo_a.stq) |q| try exl3.linear.linearGroupedRows(sc.s, obg, q.p, q.dec, .{ .rows = sc.rows, .decoded_billed = true, .decoded_max_weights = cfg_mod.trunk_decoded_max_weights }) else null else null;
            if (side) |sd| break :blk try sc.keep(sd);
            const oa = try woaApply(sc, ly, obg);
            break :blk try sc.reshape(try sc.transpose(oa, &.{ 1, 0, 2 }), &.{ ci(L), -1 });
        };
        try tapInput(ctx, li, .wo_b_in, mid);
        if (expand) |q| if (ctx.tap == null) {
            const active_o: ?w_mod.LoraPair = if (ll.o) |po| (if (!po.zero and po.scale != 0.0) po else null) else null;
            if (active_o) |po| {
                const x_sh = mlx.getShape(q.e.x);
                if (x_sh.len == 3 and x_sh[1] >= 1 and x_sh[1] <= ci(loop_ops.expand_max_hc) and mlx.mlx_array_dtype(q.e.x) == mlx.mlx_array_dtype(mid)) {
                    var bsc = sc.child();
                    defer bsc.deinit();
                    const base = if (po.round == .trainer) try ly.wo_b.applyF32Out(&bsc, mid) else try ly.wo_b.apply(&bsc, mid);
                    var lp = po;
                    lp.out_dtype = mlx.mlx_array_dtype(q.e.x);
                    const x1 = try sc.keep(try loop_ops.loraAddExpand(sc.s, base, mid, lp, .{
                        .x = q.e.x,
                        .post = q.e.post,
                        .comb = q.e.comb,
                    }));
                    q.done = true;
                    return x1;
                }
            } else if (ly.wo_b.stq) |qb| if (try exl3.linear.linearExpanded(sc.s, mid, qb.p, qb.dec, .{ .rows = sc.rows }, q.e)) |x1| {
                q.done = true;
                return sc.keep(x1);
            };
        };
        return w_mod.linLora(sc, &ly.wo_b, mid, ll.o);
    };
    // Two trellis projections in a row: at one row (or 2..6 rows on TP4 where `o_groups <= 2`, or TP2 `o_groups <= 4`
    // default-ON on `matrix_g17` `Class.d` when `wo_a` resolves to low-split NAX, unless opted out via
    // `SUSHI_DSV41_M5U_WO_PAIR=0` or `SUSHI_M5U_KERNEL_OPT=0`), the second sums the first's partials where it reads
    // its input, eliminating the intermediate finish dispatch.
    if (ctx.tap == null) if (ly.wo_a.stq) |qa| if (ly.wo_b.stq) |qb| {
        const opt_on = woPairOptOn();
        const gpu_profile = device.current();
        const gpu_class = gpu_profile.class;
        const woa_low_nsplit: bool = if (L >= 2 and L <= 6 and ctx.cfg.o_groups > 2 and ctx.cfg.o_groups <= 4 and opt_on and gpu_class == .d and gpu_profile.has(.matrix_g17)) blk: {
            const ta = mlx.getShape(qa.p.trellis);
            if (ta.len != 4 or ta[0] <= 0 or ta[1] <= 0 or ta[2] <= 0 or ta[3] <= 0 or @rem(ta[1], 8) != 0 or @rem(ta[2], 8) != 0) break :blk false;
            const ga = exl3.project_rows.rowsGeometry(ta[1] * 16, ta[2] * 16, ci(L), ta[0], ta[3], sc.rows);
            break :blk ga.nax and ga.nsplit <= 4;
        } else false;
        if (woPairRowsOkFor(L, ctx.cfg.o_groups, gpu_class, opt_on, woa_low_nsplit)) {
            if (expand) |q| if (try exl3.linear.linearPair(sc.s, obg, qa.p, qb.p, qa.dec, qb.dec, .{ .rows = sc.rows }, q.e)) |x1| {
                q.done = true;
                return sc.keep(x1);
            };
            if (try exl3.linear.linearPair(sc.s, obg, qa.p, qb.p, qa.dec, qb.dec, .{ .rows = sc.rows }, null)) |y| return sc.keep(y);
        }
    };
    // From two rows the first projection's finish lays its banks side by side in each row, as the second reads them.
    const side: ?A = if (L > 1 and ctx.tap == null) if (ly.wo_a.stq) |q| try exl3.linear.linearGroupedRows(sc.s, obg, q.p, q.dec, .{ .rows = sc.rows, .decoded_billed = true, .decoded_max_weights = cfg_mod.trunk_decoded_max_weights }) else null else null;
    const oa = if (side != null) none else try woaApply(sc, ly, obg);
    const mid = if (side) |sd| try sc.keep(sd) else try sc.reshape(try sc.transpose(oa, &.{ 1, 0, 2 }), &.{ ci(L), -1 });
    try tapInput(ctx, li, .wo_b_in, mid);
    if (expand) |q| if (ctx.tap == null) if (ly.wo_b.stq) |qb| if (try exl3.linear.linearExpanded(sc.s, mid, qb.p, qb.dec, .{ .rows = sc.rows }, q.e)) |x1| {
        q.done = true;
        return sc.keep(x1);
    };
    return ly.wo_b.apply(sc, mid);
}

/// Default-ON on `matrix_g17` `Class.d` (`attnOutGrouped` gates on `gpu_class == .d and gpu_profile.has(.matrix_g17)`
/// and `ga.nax and ga.nsplit <= 4`). Honors explicit `SUSHI_DSV41_M5U_WO_PAIR`, falling back to `SUSHI_M5U_KERNEL_OPT`.
pub fn woPairOptOn() bool {
    if (exl3.policy.m5uOptEnvBool(std.c.getenv("SUSHI_DSV41_M5U_WO_PAIR"))) |v| return v;
    return exl3.policy.m5uOptEnvBool(std.c.getenv("SUSHI_M5U_KERNEL_OPT")) orelse true;
}

pub fn woPairRowsOkFor(L: usize, o_groups: usize, class: device.Class, opt_on: bool, woa_low_nsplit: bool) bool {
    if (L == 0) return false;
    if (L == 1) return true;
    if (L > 6) return false;
    if (o_groups <= 2) return true;
    return opt_on and class == .d and o_groups <= 4 and woa_low_nsplit;
}

// ── TP vocabulary shard stitching ───────────────────────────────────────

var all_gather_logits_dtype_cache: std.atomic.Value(u8) = .init(0);

fn allGatherLogitsDtype() mlx.mlx_dtype {
    return switch (all_gather_logits_dtype_cache.load(.monotonic)) {
        1 => .float32,
        2 => .bfloat16,
        3 => .float16,
        else => blk: {
            const code: u8, const dt: mlx.mlx_dtype = inner: {
                const raw = std.c.getenv("SUSHI_DS41_TP_LOGITS_DTYPE") orelse break :inner .{ 1, .float32 };
                const s = std.mem.span(raw);
                if (std.mem.eql(u8, s, "bf16") or std.mem.eql(u8, s, "bfloat16")) break :inner .{ 2, .bfloat16 };
                if (std.mem.eql(u8, s, "f16") or std.mem.eql(u8, s, "float16")) break :inner .{ 3, .float16 };
                break :inner .{ 1, .float32 };
            };
            all_gather_logits_dtype_cache.store(code, .monotonic);
            break :blk dt;
        },
    };
}

/// Stitches `[size * L, pad_vocab]` `all_gather` output back into `[L, vocab]`, trimming right-padding on uneven ranks.
pub fn stitchVocabShards(sc: *Scope, gathered: A, L: usize, plan: tp.SlicePlan) !A {
    const sz = plan.size;
    if (plan.head_grains % sz == 0) {
        if (L == 1) return sc.reshape(gathered, &.{ 1, ci(plan.head_grains * 128) });
        const max_gr = (try tp.grainRange(plan.head_grains, 0, sz)).hi;
        const g3 = try sc.reshape(gathered, &.{ ci(sz), ci(L), ci(max_gr * 128) });
        return sc.reshape(try sc.transpose(g3, &.{ 1, 0, 2 }), &.{ ci(L), ci(plan.head_grains * 128) });
    }
    const dt = mlx.mlx_array_dtype(gathered);
    if (mlx.streamIsGpu(sc.s) and (dt == .float32 or dt == .bfloat16 or dt == .float16)) {
        return kernels.stitchVocab(sc, gathered, L, plan.head_grains, sz);
    }
    const max_gr = (try tp.grainRange(plan.head_grains, 0, sz)).hi;
    const pad_vocab = max_gr * 128;
    const g3 = try sc.reshape(gathered, &.{ ci(sz), ci(L), ci(pad_vocab) });
    var parts: [16]A = undefined;
    for (0..sz) |rk| {
        const gr = try tp.grainRange(plan.head_grains, @intCast(rk), sz);
        const w = (gr.hi - gr.lo) * 128;
        const row = try sc.reshape(try sc.slice(g3, 0, rk, rk + 1), &.{ ci(L), ci(pad_vocab) });
        parts[rk] = if (w == pad_vocab) row else try sc.slice(row, 1, 0, w);
    }
    return sc.concat(parts[0..sz], 1);
}

fn allGatherVocabImpl(sc: *Scope, local_rows: A, plan: tp.SlicePlan, comm_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype) !A {
    const L = dim(local_rows, 0);
    const loc_v = dim(local_rows, 1);
    const wire_local = if (comm_dt != mlx.mlx_array_dtype(local_rows)) try sc.astype(local_rows, comm_dt) else local_rows;
    const pad_vocab = (try tp.grainRange(plan.head_grains, 0, plan.size)).hi * 128;
    const padded = if (loc_v < pad_vocab)
        try sc.concat(&.{ wire_local, try sc.zeros(&.{ ci(L), ci(pad_vocab - loc_v) }, comm_dt) }, 1)
    else
        wire_local;
    const gathered = try tp.allGather(sc, padded);
    const stitched = try stitchVocabShards(sc, gathered, L, plan);
    return if (mlx.mlx_array_dtype(stitched) != out_dt) sc.astype(stitched, out_dt) else stitched;
}

pub fn allGatherVocab(sc: *Scope, local_logits: A, plan: tp.SlicePlan) !A {
    return allGatherVocabImpl(sc, local_logits, plan, allGatherLogitsDtype(), .float32);
}

/// Gathers vocabulary-sharded rows `[L, local_vocab]` preserving the input dtype on wire and output.
pub fn allGatherVocabNative(sc: *Scope, local_rows: A, plan: tp.SlicePlan) !A {
    const dt = mlx.mlx_array_dtype(local_rows);
    return allGatherVocabImpl(sc, local_rows, plan, dt, dt);
}

// ── synthetic attention / indexer data builders (shared by ubench & tests) ──

pub const AttnCase = struct { L: usize, wp: usize, K: usize, nc: usize, holes: bool = true, H: usize = 64, hd: usize = 512, window: usize = 128 };

pub const AttnData = struct { q: A, keys: A, comp: A, topk: A, band: A, sink: A };

/// bf16 rows at the release's attention shape: a span of `c.L` queries over the window rows from `c.wp` and `c.K`
/// picks into `c.nc` compressed rows, some picks -1 and some whole rows of them.
pub fn attnCaseData(sc: *Scope, c: AttnCase, seed: u64) !AttnData {
    const H: c_int = @intCast(c.H);
    const hd: c_int = @intCast(c.hd);
    const window = c.window;
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const wk = c.wp + c.L;
    const rows = struct {
        fn make(s: *Scope, r: std.Random, shape: []const c_int, spread: f32) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const v = try s.a.alloc(f32, n);
            defer s.a.free(v);
            for (v) |*x| x.* = (r.float(f32) * 2 - 1) * spread;
            const a = try s.astype(try s.floats(v, shape), .bfloat16);
            try mlx.check(mlx.mlx_array_eval(a));
            return a;
        }
    };
    const picks = try sc.a.alloc(i32, c.L * @max(c.K, 1));
    defer sc.a.free(picks);
    for (0..c.L) |l| for (0..c.K) |i| {
        const hole = c.holes and (l % 7 == 3 or rnd.uintLessThan(u32, 9) == 0);
        picks[l * c.K + i] = if (hole) -1 else @intCast(rnd.uintLessThan(u32, @intCast(c.nc)));
    };
    const kpos = try sc.reshape(try sc.arange(0, wk), &.{ 1, ci(wk) });
    const qpos = try sc.add(try sc.reshape(try sc.arange(0, c.L), &.{ ci(c.L), 1 }), try sc.i(ci(c.wp)));
    const band = try sc.op2(mlx.mlx_logical_and, try sc.op2(mlx.mlx_less_equal, kpos, qpos), try sc.op2(mlx.mlx_greater, kpos, try sc.sub(qpos, try sc.i(ci(window)))));
    return .{
        .q = try rows.make(sc, rnd, &.{ ci(c.L), H, hd }, 3),
        .keys = try rows.make(sc, rnd, &.{ ci(wk), hd }, 3),
        .comp = if (c.K > 0) try rows.make(sc, rnd, &.{ ci(c.nc), hd }, 3) else none,
        .topk = if (c.K > 0) try sc.ints(picks[0 .. c.L * c.K], &.{ ci(c.L), ci(c.K) }) else none,
        .band = band,
        .sink = try rows.make(sc, rnd, &.{ H, 1 }, 2),
    };
}

/// A packed compressed store holding `comp` (QAT'd to the store's format) in two appends, so rows past `used` exist.
pub fn packedStore(sc: *Scope, comp: A) !Rows {
    var rows = Rows{ .width = @intCast(dim(comp, 1)), .dtype = .bfloat16, .pack = .{ .mode = .fp4_e4m3, .group = 16 } };
    errdefer rows.deinit();
    const n = dim(comp, 0);
    const x = try qat_mod.qat(sc, comp, .fp4_e4m3, 16);
    try rows.append(sc, try sc.slice(x, 0, 0, n / 2));
    try rows.append(sc, try sc.slice(x, 0, n / 2, n));
    return rows;
}

/// Index keys at the release's width with only `distinct` different rows, so scores tie across tiles.
pub fn streamKeys(sc: *Scope, nb: usize, distinct: usize, seed: u64) !Rows {
    var rows = Rows{ .width = 128, .dtype = .bfloat16, .pack = .{ .mode = .fp4_ue8m0, .group = 32 } };
    errdefer rows.deinit();
    const base = try sc.astype(try sc_mod_randn(sc, &.{ ci(distinct), 128 }, seed), .bfloat16);
    var done: usize = 0;
    while (done < nb) {
        const n = @min(nb - done, distinct);
        try rows.append(sc, try sc.slice(base, 0, 0, n));
        done += n;
    }
    return rows;
}

pub fn sc_mod_randn(sc: *Scope, shape: []const c_int, seed: u64) !A {
    var rk = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_key(&rk, seed));
    _ = try sc.keep(rk);
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_random_normal(&o, shape.ptr, shape.len, .float32, 0, 1.5, rk, sc.s), &o);
}

test "dsv41 attention: one full-span attnFused launch gives each span's own launch bytes (window lo, floor, short picks, epilogue)" {
    const testing = std.testing;
    try mlx.requireGpu();
    if (!kernels.attnNaxFits(16, 512)) return error.SkipZigTest;
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    const D: usize = 512;
    const H: usize = 16;
    const og: usize = 2;
    const rd: usize = 64;
    const window: usize = 128;
    const span: usize = 64;
    const L: usize = 4 * span;
    const nc: usize = 200;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    var freqs_h: [32]f32 = undefined;
    qat_mod.invFreqs(&freqs_h, rd, 65536, 160000, 16, 32, 1);
    const freqs = try sc.floats(&freqs_h, &.{32});
    var prng = std.Random.DefaultPrng.init(0xa105);
    const rand = prng.random();
    const randBf16 = struct {
        fn make(tsc: *Scope, r: std.Random, shape: []const c_int) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const vals = try tsc.a.alloc(f32, n);
            defer tsc.a.free(vals);
            for (vals) |*v| v.* = r.floatNorm(f32) * 1.5;
            return tsc.astype(try tsc.floats(vals, shape), .bfloat16);
        }
    }.make;
    const keys_abs = try randBf16(&sc, rand, &.{ ci(300 + L), ci(D) });
    const q = try randBf16(&sc, rand, &.{ ci(L), ci(H), ci(D) });
    const sink = try randBf16(&sc, rand, &.{ 1, ci(H), 1 });
    const table_q = try qat_mod.qat(&sc, try randBf16(&sc, rand, &.{ ci(nc), ci(D) }), .fp4_ue8m0, 32);
    const pk = try qat_mod.packFp4(&sc, table_q, .fp4_ue8m0, 32);
    const table = try kernels.dequantCompFp4(&sc, pk.codes, pk.scales, D, 32, .fp4_ue8m0, .bfloat16);

    // Span 0 picked nothing; the others picked lists of growing width, a few slots empty.
    const widths = [_]usize{ 0, 16, 48, 64 };
    var topks: [widths.len]A = undefined;
    for (widths, &topks) |K, *t| {
        if (K == 0) {
            t.* = none;
            continue;
        }
        const ids = try testing.allocator.alloc(i32, span * K);
        defer testing.allocator.free(ids);
        for (ids, 0..) |*v, i| v.* = if (i % 13 == 0) -1 else @intCast(rand.uintLessThan(usize, nc));
        t.* = try sc.ints(ids, &.{ ci(span), ci(K) });
    }
    const rows: [widths.len]usize = @splat(span);
    const joined = try joinSpanPicks(&sc, &topks, &rows);
    try testing.expectEqual(@as(usize, L), dim(joined, 0));
    try testing.expectEqual(@as(usize, 64), dim(joined, 1));

    const Case = struct { p0: usize, floor: ?usize };
    const cases = [_]Case{ .{ .p0 = 0, .floor = null }, .{ .p0 = 40, .floor = null }, .{ .p0 = 300, .floor = null }, .{ .p0 = 300, .floor = 250 } };
    for (cases) |cs| for ([_]bool{ false, true }) |packed_store| for ([_]bool{ false, true }) |epi_on| {
        var tsc = sc.child();
        defer tsc.deinit();
        const p0 = cs.p0;
        const epi = struct {
            fn at(on: bool, f: A, r: usize, o: usize, pos0: usize) ?kernels.Epilogue {
                return if (on) .{ .freqs = f, .rd = r, .pos0 = pos0, .qat = true, .og = o } else null;
            }
        }.at;
        const out_dt: mlx.mlx_dtype = if (epi_on) .bfloat16 else .float32;
        const launch = struct {
            fn run(lsc: *Scope, sk: A, qq: A, kw: A, wp: usize, w: usize, tbl: A, p: qat_mod.Packed, tk: A, sca: f32, dt: mlx.mlx_dtype, e: ?kernels.Epilogue, pkd: bool) !A {
                if (tk.ctx == null) return kernels.attnFused(lsc, sk, qq, kw, wp, w, none, none, sca, dt, e, true);
                if (pkd) return kernels.attnFusedPacked(lsc, sk, qq, kw, wp, w, p.codes, p.scales, .fp4_ue8m0, 32, tk, sca, dt, e, true);
                return kernels.attnFused(lsc, sk, qq, kw, wp, w, tbl, tk, sca, dt, e, true);
            }
        }.run;
        const lo_all = windowLo(p0, window, cs.floor);
        const full = try sc_mod.hostF32(try tsc.astype(try launch(&tsc, sink, q, try tsc.slice(keys_abs, 0, lo_all, p0 + L), p0 - lo_all, window, table, pk, joined, scale, out_dt, epi(epi_on, freqs, rd, og, p0), packed_store), .float32));
        for (0..widths.len) |si| {
            const a = si * span;
            const lo = windowLo(p0 + a, window, cs.floor);
            const own = try sc_mod.hostF32(try tsc.astype(try launch(&tsc, sink, try tsc.slice(q, 0, a, a + span), try tsc.slice(keys_abs, 0, lo, p0 + a + span), p0 + a - lo, window, table, pk, topks[si], scale, out_dt, epi(epi_on, freqs, rd, og, p0 + a), packed_store), .float32));
            const per_row = H * D / (if (epi_on) og else 1);
            const groups: usize = if (epi_on) og else 1;
            for (0..groups) |g| for (0..span) |r| {
                const want = own[(g * span + r) * per_row ..][0..per_row];
                const got = full[(g * L + a + r) * per_row ..][0..per_row];
                try testing.expectEqualSlices(f32, want, got);
            };
        }
    };
}

test "dsv41 attnIn: stacked STQ in_shared matches unsharded bit-exact for shared and distinct suh" {
    const testing = std.testing;
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const gpa = testing.allocator;
    const L: usize = 128; // > NARROW_ROWS (16), exercises wide dense INT8 path
    const d: usize = 128;
    const q_lora: usize = 128;
    const head_dim: usize = 128;

    var sc = Scope{ .a = gpa, .s = s, .rows = .{} };
    defer sc.deinit();
    var rnd = std.Random.DefaultPrng.init(0x57a9_0041);
    var q_bank = try exl3.synth.makeBank(rnd.random(), d, q_lora, .{ 80, 80, 80 }, 1, 0.02, 1);
    defer exl3.synth.freeBank(&q_bank);
    var kv_bank = try exl3.synth.makeBank(rnd.random(), d, head_dim, .{ 80, 80, 80 }, 1, 0.02, 1);
    defer exl3.synth.freeBank(&kv_bank);
    const dec = exl3.format.Decode.tabled(.spec1, .w15);

    const h = try sc.astype(try kernels.randn(&sc, &.{ ci(L), ci(d) }, .float32, 9101, 0.25), .bfloat16);
    const q_norm = try sc.astype(try kernels.randn(&sc, &.{ci(q_lora)}, .float32, 9102, 0.1), .bfloat16);
    var cfg: Config = .{ .dim = d, .q_lora = q_lora, .head_dim = head_dim, .eps = 1e-6 };
    const rope_plain: Rope = .{ .freqs = none };
    const rope_yarn: Rope = .{ .freqs = none };

    for ([_]bool{ true, false }) |same_suh| {
        const kv_suh = if (same_suh) q_bank.gate.suh else kv_bank.gate.suh;
        var ly: Layer = undefined;
        ly.lora = null;
        ly.wq_a = .{ .w = none, .stq = .{ .p = q_bank.gate, .dec = dec } };
        ly.wkv = .{ .w = none, .stq = .{ .p = .{ .trellis = kv_bank.gate.trellis, .suh = kv_suh, .svh = kv_bank.gate.svh }, .dec = dec } };
        ly.q_norm = q_norm;
        ly.in_shared = null;

        const ctx: AttnCtx = .{
            .gpa = gpa,
            .s = s,
            .cfg = &cfg,
            .layers = (&ly)[0..1],
            .rope_plain = &rope_plain,
            .rope_yarn = &rope_yarn,
            .act = .bfloat16,
            .qat_on = false,
            .fused = true,
            .attn_f16 = false,
            .attn_nax = false,
            .index_nax = false,
            .index_nax_keys = 0,
            .index_stream_tile = 0,
            .attn_epilogue = false,
            .attn_apart = false,
            .rows = .{},
            .prefill_int8 = false,
            .max_joined_rows = 64,
            .pass_fixed = null,
            .trace = null,
            .tap = null,
            .profile = null,
        };

        const ref = try attnQuery(&sc, ctx, &ly, h, NARROW_ROWS);
        const ref_q = try gpa.dupe(f32, try sc_mod.hostF32(try sc.astype(ref[0], .float32)));
        defer gpa.free(ref_q);
        const ref_kv = try gpa.dupe(f32, try sc_mod.hostF32(try sc.astype(ref[1], .float32)));
        defer gpa.free(ref_kv);

        ly.in_shared = .{
            .count = 2,
            .cols = .{ 0, ci(q_lora), ci(q_lora + head_dim), ci(q_lora + head_dim), ci(q_lora + head_dim) },
            .p = .{
                .trellis = try sc.contiguous(try sc.concat(&.{ q_bank.gate.trellis, kv_bank.gate.trellis }, 2)),
                .suh = try sc.contiguous(try sc.concat(&.{ q_bank.gate.suh, kv_suh }, 0)),
                .svh = try sc.contiguous(try sc.concat(&.{ q_bank.gate.svh, kv_bank.gate.svh }, 1)),
            },
        };

        const wide = try attnQuery(&sc, ctx, &ly, h, NARROW_ROWS);
        try testing.expectEqualSlices(f32, ref_q, try sc_mod.hostF32(try sc.astype(wide[0], .float32)));
        try testing.expectEqualSlices(f32, ref_kv, try sc_mod.hostF32(try sc.astype(wide[1], .float32)));
    }
}

test "dsv41 attnInWideShared: respects DENSE_I8_FAST_MIN_ROWS (rows=24)" {
    const testing = std.testing;
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn() or !exl3.kernels.int8PrefillActive()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const gpa = testing.allocator;
    const dec = exl3.format.Decode.tabled(.spec1, .w15);
    const rope_plain: Rope = .{ .freqs = none };
    const rope_yarn: Rope = .{ .freqs = none };

    // Case 1: rows = 24 (16 < 24 < DENSE_I8_FAST_MIN_ROWS=32) MUST NOT invoke decodeDenseI8 (unbilled scratch).
    {
        var sc = Scope{ .a = gpa, .s = s, .rows = .{} };
        defer sc.deinit();
        const L: usize = 24;
        const d: usize = 128;
        const q_lora: usize = 128;
        const head_dim: usize = 128;
        var rnd = std.Random.DefaultPrng.init(0x57a9_0042);
        var q_bank = try exl3.synth.makeBank(rnd.random(), d, q_lora, .{ 80, 80, 80 }, 1, 0.02, 1);
        defer exl3.synth.freeBank(&q_bank);
        var kv_bank = try exl3.synth.makeBank(rnd.random(), d, head_dim, .{ 80, 80, 80 }, 1, 0.02, 1);
        defer exl3.synth.freeBank(&kv_bank);
        const h = try sc.astype(try kernels.randn(&sc, &.{ ci(L), ci(d) }, .float32, 9201, 0.25), .bfloat16);
        const q_norm = try sc.astype(try kernels.randn(&sc, &.{ci(q_lora)}, .float32, 9202, 0.1), .bfloat16);
        var cfg: Config = .{ .dim = d, .q_lora = q_lora, .head_dim = head_dim, .eps = 1e-6 };
        var ly: Layer = undefined;
        ly.lora = null;
        ly.wq_a = .{ .w = none, .stq = .{ .p = q_bank.gate, .dec = dec } };
        ly.wkv = .{ .w = none, .stq = .{ .p = .{ .trellis = kv_bank.gate.trellis, .suh = q_bank.gate.suh, .svh = kv_bank.gate.svh }, .dec = dec } };
        ly.q_norm = q_norm;
        ly.in_shared = .{
            .count = 2,
            .cols = .{ 0, ci(q_lora), ci(q_lora + head_dim), ci(q_lora + head_dim), ci(q_lora + head_dim) },
            .p = .{
                .trellis = try sc.contiguous(try sc.concat(&.{ q_bank.gate.trellis, kv_bank.gate.trellis }, 2)),
                .suh = try sc.contiguous(try sc.concat(&.{ q_bank.gate.suh, q_bank.gate.suh }, 0)),
                .svh = try sc.contiguous(try sc.concat(&.{ q_bank.gate.svh, kv_bank.gate.svh }, 1)),
            },
        };
        const ctx: AttnCtx = .{
            .gpa = gpa,
            .s = s,
            .cfg = &cfg,
            .layers = (&ly)[0..1],
            .rope_plain = &rope_plain,
            .rope_yarn = &rope_yarn,
            .act = .bfloat16,
            .qat_on = false,
            .fused = true,
            .attn_f16 = false,
            .attn_nax = false,
            .index_nax = false,
            .index_nax_keys = 0,
            .index_stream_tile = 0,
            .attn_epilogue = false,
            .attn_apart = false,
            .rows = .{},
            .prefill_int8 = false,
            .max_joined_rows = 64,
            .pass_fixed = null,
            .trace = null,
            .tap = null,
            .profile = null,
        };
        const c0 = exl3.kernels.denseI8DecodeCallsPtr().*;
        _ = try attnQuery(&sc, ctx, &ly, h, NARROW_ROWS);
        try testing.expectEqual(c0, exl3.kernels.denseI8DecodeCallsPtr().*);
    }
}

test "dsv41 attnInWideShared: supports 3-proj in_shared (sh.count == 3)" {
    const testing = std.testing;
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn() or !exl3.kernels.int8PrefillActive()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const gpa = testing.allocator;
    const dec = exl3.format.Decode.tabled(.spec1, .w15);
    const rope_plain: Rope = .{ .freqs = none };
    const rope_yarn: Rope = .{ .freqs = none };

    // Case 2: 3-projection stacked `in_shared` (wq_a || wkv || comp.wkv) with sh.count == 3.
    {
        var sc = Scope{ .a = gpa, .s = s, .rows = .{} };
        defer sc.deinit();
        const L: usize = 64;
        const d: usize = 128;
        const q_lora: usize = 128;
        const head_dim: usize = 128;
        var rnd = std.Random.DefaultPrng.init(0x57a9_0044);
        var q_bank = try exl3.synth.makeBank(rnd.random(), d, q_lora, .{ 80, 80, 80 }, 1, 0.02, 1);
        defer exl3.synth.freeBank(&q_bank);
        var kv_bank = try exl3.synth.makeBank(rnd.random(), d, head_dim, .{ 80, 80, 80 }, 1, 0.02, 1);
        defer exl3.synth.freeBank(&kv_bank);
        var c_bank = try exl3.synth.makeBank(rnd.random(), d, head_dim, .{ 80, 80, 80 }, 1, 0.02, 1);
        defer exl3.synth.freeBank(&c_bank);
        const h = try sc.astype(try kernels.randn(&sc, &.{ ci(L), ci(d) }, .float32, 9205, 0.25), .bfloat16);
        const q_norm = try sc.astype(try kernels.randn(&sc, &.{ci(q_lora)}, .float32, 9206, 0.1), .bfloat16);
        var cfg: Config = .{ .dim = d, .q_lora = q_lora, .head_dim = head_dim, .eps = 1e-6 };
        var ly: Layer = undefined;
        ly.lora = null;
        ly.wq_a = .{ .w = none, .stq = .{ .p = q_bank.gate, .dec = dec } };
        ly.wkv = .{ .w = none, .stq = .{ .p = .{ .trellis = kv_bank.gate.trellis, .suh = q_bank.gate.suh, .svh = kv_bank.gate.svh }, .dec = dec } };
        ly.q_norm = q_norm;
        ly.in_shared = null;
        const ctx: AttnCtx = .{
            .gpa = gpa,
            .s = s,
            .cfg = &cfg,
            .layers = (&ly)[0..1],
            .rope_plain = &rope_plain,
            .rope_yarn = &rope_yarn,
            .act = .bfloat16,
            .qat_on = false,
            .fused = true,
            .attn_f16 = false,
            .attn_nax = false,
            .index_nax = false,
            .index_nax_keys = 0,
            .index_stream_tile = 0,
            .attn_epilogue = false,
            .attn_apart = false,
            .rows = .{},
            .prefill_int8 = false,
            .max_joined_rows = 64,
            .pass_fixed = null,
            .trace = null,
            .tap = null,
            .profile = null,
        };
        const ref = try attnQuery(&sc, ctx, &ly, h, NARROW_ROWS);
        const ref_q = try gpa.dupe(f32, try sc_mod.hostF32(try sc.astype(ref[0], .float32)));
        defer gpa.free(ref_q);
        const ref_kv = try gpa.dupe(f32, try sc_mod.hostF32(try sc.astype(ref[1], .float32)));
        defer gpa.free(ref_kv);

        ly.in_shared = .{
            .count = 3,
            .cols = .{ 0, ci(q_lora), ci(q_lora + head_dim), ci(q_lora + 2 * head_dim), ci(q_lora + 2 * head_dim) },
            .p = .{
                .trellis = try sc.contiguous(try sc.concat(&.{ q_bank.gate.trellis, kv_bank.gate.trellis, c_bank.gate.trellis }, 2)),
                .suh = try sc.contiguous(try sc.concat(&.{ q_bank.gate.suh, q_bank.gate.suh, c_bank.gate.suh }, 0)),
                .svh = try sc.contiguous(try sc.concat(&.{ q_bank.gate.svh, kv_bank.gate.svh, c_bank.gate.svh }, 1)),
            },
        };
        const wide = try attnQuery(&sc, ctx, &ly, h, NARROW_ROWS);
        try testing.expectEqualSlices(f32, ref_q, try sc_mod.hostF32(try sc.astype(wide[0], .float32)));
        try testing.expectEqualSlices(f32, ref_kv, try sc_mod.hostF32(try sc.astype(wide[1], .float32)));
    }
}

test "dsv41 spIndexSpans: fault during shard j>0 does not leak cands[0] owned handle" {
    const testing = std.testing;
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    const gpa = testing.allocator;

    const D: usize = 32;
    const q_lora: usize = 32;
    const ih: usize = 4;
    const ihd: usize = 16;
    const span: usize = 64;
    const L: usize = span;
    const nb: usize = 64; // > cand_blocks * bs (2 * 8 = 16) so candidateBlocks returns non-null owned cand
    var cfg: Config = .{
        .layers = 1,
        .dim = D,
        .q_lora = q_lora,
        .head_dim = 32,
        .heads = 4,
        .rope_dim = 4,
        .index_heads = ih,
        .index_head_dim = ihd,
        .index_topk = 8,
        .cand_source = 0,
        .cand_blocks = 2,
        .cand_block_size = 8,
        .eps = 1e-6,
    };
    cfg.ratios[0] = 1;
    cfg.kv_sources = 1;
    cfg.index_sources = 1;

    var setup = Scope.plain(gpa, s);
    defer setup.deinit();
    var prng = std.Random.DefaultPrng.init(0x51a0);
    const rand = prng.random();
    const mkBf16 = struct {
        fn run(tsc: *Scope, r: std.Random, shape: []const c_int, scale: f32) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const vals = try tsc.a.alloc(f32, n);
            defer tsc.a.free(vals);
            for (vals) |*v| v.* = r.floatNorm(f32) * scale;
            return tsc.astype(try tsc.floats(vals, shape), .bfloat16);
        }
    }.run;
    const h = try mkBf16(&setup, rand, &.{ ci(L), ci(D) }, 0.5);
    const qr = try mkBf16(&setup, rand, &.{ ci(L), ci(q_lora) }, 0.5);
    const wq_b = try mkBf16(&setup, rand, &.{ ci(ih * ihd), ci(q_lora) }, 0.1);
    const w_proj = try mkBf16(&setup, rand, &.{ ci(ih), ci(D) }, 0.1);
    var ly: Layer = std.mem.zeroes(Layer);
    ly.ratio = 1;
    ly.idx = .{
        .wq_b = .{ .w = wq_b },
        .weights_proj = .{ .w = w_proj },
        .wk = null,
        .k_norm = none,
    };
    var ls = [_]store_mod.LState{.{
        .win = .{ .buf = .{ .array = none }, .cap = 0, .width = 0, .dt = .bfloat16 },
        .idx_k = Rows{ .width = ihd, .dtype = .bfloat16 },
    }};
    defer ls[0].idx_k.?.deinit();
    var st: State = .{ .gpa = gpa, .layers = &ls };
    const krows = try mkBf16(&setup, rand, &.{ ci(nb), ci(ihd) }, 0.5);
    try st.layers[0].idx_k.?.append(&setup, krows);
    try mlx.check(mlx.mlx_array_eval(h));
    try mlx.check(mlx.mlx_array_eval(qr));
    try mlx.check(mlx.mlx_array_eval(wq_b));
    try mlx.check(mlx.mlx_array_eval(w_proj));
    const freqs = try setup.floats(&.{ 1.0, 0.5 }, &.{2});
    try mlx.check(mlx.mlx_array_eval(freqs));
    const rope_plain: Rope = .{ .freqs = freqs };
    const rope_yarn: Rope = .{ .freqs = freqs };
    const ctx: AttnCtx = .{
        .gpa = gpa,
        .s = s,
        .cfg = &cfg,
        .layers = (&ly)[0..1],
        .rope_plain = &rope_plain,
        .rope_yarn = &rope_yarn,
        .act = .bfloat16,
        .qat_on = false,
        .fused = false,
        .attn_f16 = false,
        .attn_nax = false,
        .index_nax = false,
        .index_nax_keys = 0,
        .index_stream_tile = 4096,
        .attn_epilogue = false,
        .attn_apart = false,
        .rows = .{},
        .prefill_int8 = false,
        .max_joined_rows = 64,
        .pass_fixed = null,
        .trace = null,
        .tap = null,
        .profile = null,
    };
    const sp: SpRows = .{ .rank = 0, .size = 2, .sim = true };

    // Warm once so any one-time caches settle before measuring leaks.
    {
        var sh = try Shared.init(gpa, 1);
        defer sh.deinit(gpa);
        var sc = Scope.plain(gpa, s);
        defer sc.deinit();
        try spIndexSpans(&sc, ctx, &st, 0, h, qr, 0, span, &sh, sp);
        try testing.expect(sh.cand[0].ctx != null);
    }
    mlx.engine.close();
    const base_used = mlx.engine.stats().pool_bytes - mlx.engine.stats().pool_free;

    // Arm MLX fault injection across every allocation step: after failure, `pool_bytes - pool_free` MUST return to `base_used`.
    var saw_err: usize = 0;
    for (1..120) |step| {
        var sh = try Shared.init(gpa, 1);
        defer sh.deinit(gpa);
        var sc = Scope.plain(gpa, s);
        mlx.fault.arm(step);
        const res = spIndexSpans(&sc, ctx, &st, 0, h, qr, 0, span, &sh, sp);
        mlx.fault.disarm();
        sc.deinit();
        sh.deinit(gpa);
        sh = try Shared.init(gpa, 0);
        if (res) |_| {
            break;
        } else |_| {
            saw_err += 1;
            mlx.engine.close();
            const now_used = mlx.engine.stats().pool_bytes - mlx.engine.stats().pool_free;
            try testing.expectEqual(base_used, now_used);
        }
    }
    try testing.expect(saw_err > 10);
}

fn tryHoistFp4Comp(
    hoist_sc: *Scope,
    ctx: AttnCtx,
    st: *const State,
    li: usize,
    ly: *const Layer,
    sh: *const Shared,
    p0: usize,
    L: usize,
    n_spans: usize,
    one_pass: bool,
) !A {
    const c = ctx.cfg;
    const H = c.heads;
    const hd = c.head_dim;
    // Offload-backed rows have no local packed store to hoist (`comp.buf` is `.none`).
    if (st.offload_rt != null) return none;
    if (!one_pass or !ctx.attn_nax or !kernels.attnQtileOn() or ly.ratio == 0 or !kernels.attnNaxFits(H, hd) or n_spans <= 1) return none;
    if (sh.loop_window > 0 and sh.loop_window <= c.window) return none;
    const comp_ref = &(st.layers[c.latest(li, Config.isKvSource)].comp orelse return none);
    const pk = comp_ref.pack orelse return none;
    // On NAX GPUs, `fp4_e4m3` NVFP4 and `sym_i8` use zero-hoist inline `unpack_f16` kernels.
    if (pk.mode == .fp4_e4m3 or pk.mode == .sym_i8) return none;
    if (comp_ref.dtype != .bfloat16 or !kernels.dequantCompFp4GroupFits(hd, pk.group)) return none;
    const nc_total = (p0 + L) / ly.ratio;
    if (nc_total == 0 or comp_ref.buf.array.ctx == null or comp_ref.sbuf.array.ctx == null) return none;
    const nc_cap = @min(dim(comp_ref.buf.array, 0), dim(comp_ref.sbuf.array, 0));
    if (nc_total > nc_cap or nc_total > kernels.hoistFp4MaxNc() or L * c.index_topk < 4 * nc_total) return none;
    const codes_live = try hoist_sc.slice(comp_ref.buf.array, 0, 0, nc_total);
    const scales_live = try hoist_sc.slice(comp_ref.sbuf.array, 0, 0, nc_total);
    return try kernels.dequantCompFp4(hoist_sc, codes_live, scales_live, hd, pk.group, pk.mode, .bfloat16);
}

test "dsv41_mla: tryHoistFp4Comp returns none cleanly when nc_total == 0 and comp_ref.buf is unallocated" {
    const testing = std.testing;
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    const gpa = testing.allocator;

    var cfg: Config = .{
        .layers = 1,
        .dim = 512,
        .q_lora = 128,
        .head_dim = 512,
        .heads = 16,
        .rope_dim = 64,
        .index_heads = 4,
        .index_head_dim = 64,
        .index_topk = 8,
        .window = 64,
        .eps = 1e-6,
    };
    cfg.ratios[0] = 32;
    cfg.kv_sources = 1;
    cfg.index_sources = 1;

    var ly: Layer = std.mem.zeroes(Layer);
    ly.ratio = 32;
    var ls = [_]store_mod.LState{.{
        .win = .{ .buf = .{ .array = none }, .cap = 0, .width = 0, .dt = .bfloat16 },
        .comp = .{
            .width = 512,
            .dtype = .bfloat16,
            .pack = .{ .group = 32, .mode = .fp4_ue8m0 },
        },
    }};
    const st: State = .{ .gpa = gpa, .layers = &ls };
    const rope: Rope = .{ .freqs = none };
    const ctx: AttnCtx = .{
        .gpa = gpa,
        .s = s,
        .cfg = &cfg,
        .layers = (&ly)[0..1],
        .rope_plain = &rope,
        .rope_yarn = &rope,
        .act = .bfloat16,
        .qat_on = false,
        .fused = true,
        .attn_f16 = false,
        .attn_nax = true,
        .index_nax = false,
        .index_nax_keys = 0,
        .index_stream_tile = 4096,
        .attn_epilogue = false,
        .attn_apart = false,
        .rows = .{},
        .prefill_int8 = false,
        .max_joined_rows = 64,
        .pass_fixed = null,
        .trace = null,
        .tap = null,
        .profile = null,
    };
    var sh = try Shared.init(gpa, 0);
    defer sh.deinit(gpa);
    var sc = Scope.plain(gpa, s);
    defer sc.deinit();

    // p0=0, L=17, ratio=32 => nc_total == 0 while comp_ref.buf.array is null (unreserved State).
    const got = try tryHoistFp4Comp(&sc, ctx, &st, 0, &ly, &sh, 0, 17, 2, true);
    try testing.expect(got.ctx == null);
}

test "dsv41_mla: joined position scratch fits eight slots of eight rows and spills beyond capacity" {
    const t = std.testing;
    var local: [mla_joined.max_joined_rows]i32 = undefined;
    const pos = try scratch(i32, t.failing_allocator, &local, 8 * 8);
    try t.expectEqual(64, pos.len);
    try t.expect(pos.ptr == local[0..].ptr);
    const extra = try scratch(i32, t.allocator, &local, local.len + 1);
    defer if (extra.len > local.len) t.allocator.free(extra);
    try t.expectEqual(local.len + 1, extra.len);
}

test "dsv41 MLA offload sub-tiles mask the full shared key width" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    var sc = Scope.plain(std.testing.allocator, s);
    defer sc.deinit();

    const first = try windowBand(&sc, 6, 2, 2, 3);
    const last = try windowBand(&sc, 6, 2, 4, 3);
    const joined = try sc.concat(&.{ first, last }, 0);
    const mask = try sc_mod.hostI32(try sc.astype(joined, .int32));
    try std.testing.expectEqualSlices(i32, &.{
        1, 1, 1, 0, 0, 0,
        0, 1, 1, 1, 0, 0,
        0, 0, 1, 1, 1, 0,
        0, 0, 0, 1, 1, 1,
    }, mask);
}

test "sparse_select full_scan, padding_example, and skip_mask (SparseSelectSoundness.lean)" {
    try mlx.requireGpu();
    // Proof-anchored test for proof/dsv41-route/SparseSelectSoundness.lean:
    // full_scan (n <= k emits 0..n-1 regardless of scores/NaNs/-inf),
    // padding_example (keys_end=4, r=2, q=0 -> nb=2, lens=[0] -> [-1, -1]),
    // and skip_mask (lens >= k matches raw top-k without sentinel slots).
    const s = mlx.gpuStream();
    try kernels.probeTopk(s);
    var sc = Scope.plain(std.testing.allocator, s);
    defer sc.deinit();

    const ninf = -std.math.inf(f32);
    const nan = std.math.nan(f32);
    const x_full = try sc.floats(&.{ ninf, 0.0, -0.0, nan, -5.0, 5.0 }, &.{ 1, 6 });
    const full_ids = try sc_mod.hostI32(try kernels.topkIndices(&sc, x_full, 6));
    try std.testing.expectEqualSlices(i32, &.{ 0, 1, 2, 3, 4, 5 }, full_ids);

    const x_pad = try sc.floats(&.{ ninf, ninf }, &.{ 1, 2 });
    const lens_zero = try sc.ints(&.{0}, &.{ 1, 1 });
    const pad_ids = try sc_mod.hostI32(try kernels.topkIndicesBelow(&sc, x_pad, 1, 2, lens_zero));
    try std.testing.expectEqualSlices(i32, &.{ -1, -1 }, pad_ids);

    const x_skip = try sc.floats(&.{ 1.0, 4.0, 2.0, 3.0, ninf, ninf }, &.{ 1, 6 });
    const lens_cov = try sc.ints(&.{4}, &.{ 1, 1 });
    const raw_k = try sc_mod.hostI32(try kernels.topkIndices(&sc, x_skip, 3));
    const below_k = try sc_mod.hostI32(try kernels.topkIndicesBelow(&sc, x_skip, 1, 3, lens_cov));
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, 3 }, raw_k);
    try std.testing.expectEqualSlices(i32, raw_k, below_k);
}

test "dsv41_mla: hoisted PreIdx matches per-span indexer across tail_rows, span<=16, non-NAX, and loop_window, and rejects bf16 in f32 index kernels" {
    const testing = std.testing;
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    const gpa = testing.allocator;

    const D: usize = 64;
    const q_lora: usize = 32;
    const ih: usize = 32;
    const ihd: usize = 128;
    const rd: usize = 64;
    const nb: usize = 64;
    const topk: usize = 8;

    var cfg: Config = .{
        .layers = 1,
        .dim = D,
        .q_lora = q_lora,
        .head_dim = 512,
        .heads = 16,
        .rope_dim = rd,
        .index_heads = ih,
        .index_head_dim = ihd,
        .index_topk = topk,
        .window = 32,
        .eps = 1e-6,
    };
    cfg.ratios[0] = 1;
    cfg.kv_sources = 1;
    cfg.index_sources = 1;

    var setup = Scope.plain(gpa, s);
    defer setup.deinit();
    var prng = std.Random.DefaultPrng.init(0x1423a);
    const rand = prng.random();
    const mkBf16 = struct {
        fn run(tsc: *Scope, r: std.Random, shape: []const c_int, scale: f32) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const vals = try tsc.a.alloc(f32, n);
            defer tsc.a.free(vals);
            for (vals) |*v| v.* = r.floatNorm(f32) * scale;
            return tsc.astype(try tsc.floats(vals, shape), .bfloat16);
        }
    }.run;

    const max_L: usize = 64;
    const h_all = try mkBf16(&setup, rand, &.{ ci(max_L), ci(D) }, 0.5);
    const qr_all = try mkBf16(&setup, rand, &.{ ci(max_L), ci(q_lora) }, 0.5);
    const wq_b = try mkBf16(&setup, rand, &.{ ci(ih * ihd), ci(q_lora) }, 0.15);
    const w_proj = try mkBf16(&setup, rand, &.{ ci(ih), ci(D) }, 0.15);
    var ly: Layer = std.mem.zeroes(Layer);
    ly.ratio = 1;
    ly.idx = .{ .wq_b = .{ .w = wq_b }, .weights_proj = .{ .w = w_proj }, .wk = null, .k_norm = none };

    var ls = [_]store_mod.LState{.{
        .win = .{ .buf = .{ .array = none }, .cap = 0, .width = 0, .dt = .bfloat16 },
        .comp = Rows{ .width = cfg.head_dim, .dtype = .bfloat16, .pack = .{ .mode = .fp4_ue8m0, .group = 32 } },
        .idx_k = Rows{ .width = ihd, .dtype = .bfloat16, .pack = .{ .mode = .fp4_ue8m0, .group = 32 } },
    }};
    defer ls[0].comp.?.deinit();
    defer ls[0].idx_k.?.deinit();
    var st: State = .{ .gpa = gpa, .layers = &ls };
    const krows = try qat_mod.qat(&setup, try mkBf16(&setup, rand, &.{ ci(nb), ci(ihd) }, 0.5), .fp4_ue8m0, 32);
    try st.layers[0].idx_k.?.append(&setup, krows);

    var freqs_h: [32]f32 = undefined;
    qat_mod.invFreqs(&freqs_h, rd, 65536, 160000, 16, 32, 1);
    const freqs = try setup.floats(&freqs_h, &.{32});
    const rope_plain: Rope = .{ .freqs = freqs };
    const rope_yarn: Rope = .{ .freqs = freqs };

    // 1. Explicit `.float32` dtype guards on narrow packed/gather/NAX index kernels reject `.bfloat16` `q`.
    {
        var gsc = setup.child();
        defer gsc.deinit();
        const q_bf16 = try mkBf16(&gsc, rand, &.{ 4, ci(ih), ci(ihd) }, 0.5);
        const w_bf16 = try mkBf16(&gsc, rand, &.{ 4, ci(ih) }, 0.5);
        const codes = try gsc.slice(ls[0].idx_k.?.buf.array, 0, 0, nb);
        const scales = try gsc.slice(ls[0].idx_k.?.sbuf.array, 0, 0, nb);
        const blk_ids = try gsc.ints(&.{ 0, 1, 0, 1, 0, 1, 0, 1 }, &.{ 4, 2 });
        const expectError = @import("../test_expect.zig").expectError;
        try expectError(error.TensorShape, kernels.indexScoresPacked(&gsc, q_bf16, codes, scales, w_bf16, 1.0, 0, 1, .fp4_ue8m0, 32));
        try expectError(error.TensorShape, kernels.indexScoresGather(&gsc, q_bf16, codes, scales, w_bf16, 1.0, 0, 1, .fp4_ue8m0, 32, blk_ids, 4));
        if (kernels.indexNaxFits(.fp4_ue8m0, 32, ih, ihd)) {
            try expectError(error.TensorShape, kernels.indexScoresPackedNax(&gsc, q_bf16, codes, scales, w_bf16, 1.0, 0, 1, .fp4_ue8m0, 32));
            try expectError(error.TensorShape, kernels.indexScoresGatherNax(&gsc, q_bf16, codes, scales, w_bf16, 1.0, 0, 1, .fp4_ue8m0, 32, blk_ids, 4));
        }
    }

    // 2. Hoisted `PreIdx` matches unhoisted per-span `compressedPicks` across tail_rows, span<=16, non-NAX, and loop_window > window.
    const Case = struct { L: usize, span: usize, index_nax: bool, loop_win: u32 };
    const cases = [_]Case{
        .{ .L = 64, .span = 32, .index_nax = true, .loop_win = 0 }, // tail_rows == 0
        .{ .L = 40, .span = 32, .index_nax = true, .loop_win = 0 }, // 0 < tail_rows <= 16 (tail=8 -> f32)
        .{ .L = 52, .span = 32, .index_nax = true, .loop_win = 0 }, // tail_rows > 16 (tail=20 -> bf16)
        .{ .L = 32, .span = 16, .index_nax = true, .loop_win = 0 }, // span <= 16 -> must force f32 (#30 Blocker #2)
        .{ .L = 64, .span = 32, .index_nax = false, .loop_win = 0 }, // non-NAX
        .{ .L = 64, .span = 32, .index_nax = true, .loop_win = 48 }, // loop_window > c.window
    };
    for (cases) |cs| {
        const ctx: AttnCtx = .{
            .gpa = gpa,
            .s = s,
            .cfg = &cfg,
            .layers = (&ly)[0..1],
            .rope_plain = &rope_plain,
            .rope_yarn = &rope_yarn,
            .act = .bfloat16,
            .qat_on = true,
            .fused = true,
            .attn_f16 = false,
            .attn_nax = false,
            .index_nax = cs.index_nax,
            .index_nax_keys = 0,
            .index_stream_tile = 4096,
            .attn_epilogue = false,
            .attn_apart = false,
            .rows = .{},
            .prefill_int8 = false,
            .max_joined_rows = 64,
            .pass_fixed = null,
            .trace = null,
            .tap = null,
            .profile = null,
        };
        const n_spans = (cs.L + cs.span - 1) / cs.span;
        var sh_ref = try Shared.init(gpa, n_spans);
        defer sh_ref.deinit(gpa);
        sh_ref.loop_window = cs.loop_win;
        var sh_got = try Shared.init(gpa, n_spans);
        defer sh_got.deinit(gpa);
        sh_got.loop_window = cs.loop_win;

        var tsc = setup.child();
        defer tsc.deinit();
        const h = try tsc.slice(h_all, 0, 0, cs.L);
        const qr = try tsc.slice(qr_all, 0, 0, cs.L);

        // Reference: per-span `compressedPicks` with `pre = null`.
        var ref_picks: [8]A = @splat(none);
        for (0..n_spans) |si| {
            var ssc = tsc.child();
            defer ssc.deinit();
            const a = si * cs.span;
            const b = @min(cs.L, a + cs.span);
            const p = try compressedPicks(&ssc, ctx, &st, 0, h, qr, 0, a, b, &sh_ref, si, true, null, false);
            ref_picks[si] = try tsc.share(p.topk);
        }

        // Hoisted: exact `PreIdx` logic from `fullSpanHeads` (`q_sc` scoping `raw_q` + `span > NARROW_ROWS` guard).
        var pre_sc = tsc.child();
        defer pre_sc.deinit();
        const iw = &ly.idx.?;
        const idx_rows = &st.layers[0].idx_k.?;
        const tail_rows = cs.L % cs.span;
        const use_bf16 = if (cs.span > NARROW_ROWS and (tail_rows == 0 or tail_rows > NARROW_ROWS)) blk_bf: {
            if (idx_rows.pack) |pk|
                break :blk_bf kernels.indexWideOn() and ctx.fusedOn(&pre_sc) and ctx.index_nax and ctx.qat_on and
                    kernels.indexNaxFits(pk.mode, pk.group, cfg.index_heads, cfg.index_head_dim);
            break :blk_bf false;
        } else false;
        if (cs.span <= NARROW_ROWS or (tail_rows > 0 and tail_rows <= NARROW_ROWS) or !cs.index_nax) {
            try testing.expect(!use_bf16);
        }
        const pos_all = try sh_got.pos(&pre_sc, 0, cs.L, 1);
        const q_all = blk_q: {
            var q_sc = pre_sc.child();
            defer q_sc.deinit();
            const raw_q = try q_sc.reshape(try iw.wq_b.apply(&q_sc, qr), &.{ ci(cs.L), ci(cfg.index_heads), ci(cfg.index_head_dim) });
            const q_roped = try ropeQ(&q_sc, ctx, raw_q, ctx.rope_yarn.freqs, pos_all, false, .fp4_ue8m0, if (use_bf16) .bfloat16 else .float32);
            break :blk_q try pre_sc.share(q_roped);
        };
        const wts_all = try indexWeights(&pre_sc, ctx.fusedOn(&pre_sc), &iw.weights_proj, h);
        for (0..n_spans) |si| {
            var ssc = pre_sc.child();
            defer ssc.deinit();
            const a = si * cs.span;
            const b = @min(cs.L, a + cs.span);
            const pre_span: PreIdx = .{ .q = try ssc.slice(q_all, 0, a, b), .wts = try ssc.slice(wts_all, 0, a, b) };
            const p = try compressedPicks(&ssc, ctx, &st, 0, h, qr, 0, a, b, &sh_got, si, true, pre_span, false);
            const want_ids = try sc_mod.hostI32(ref_picks[si]);
            const got_ids = try sc_mod.hostI32(p.topk);
            try testing.expectEqualSlices(i32, want_ids, got_ids);
        }
    }
}

test "dsv41_mla: emit_ids boundary at nb = cand_span, cand_span+1, and (3*cand_span)/2" {
    const testing = std.testing;
    try mlx.requireGpu();
    if (!kernels.indexWideOn() or !kernels.indexNaxFits(.fp4_ue8m0, 32, 32, 128)) return error.SkipZigTest;
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    const gpa = testing.allocator;

    const D: usize = 64;
    const q_lora: usize = 32;
    const ih: usize = 32;
    const ihd: usize = 128;
    const rd: usize = 64;
    const bs: usize = 4;
    const cand_blocks: usize = 8;
    const cand_span: usize = cand_blocks * bs; // 32
    const L: usize = 20; // > NARROW_ROWS (16) so wide_nax engages

    var cfg: Config = .{
        .layers = 1,
        .dim = D,
        .q_lora = q_lora,
        .head_dim = 512,
        .heads = 16,
        .rope_dim = rd,
        .index_heads = ih,
        .index_head_dim = ihd,
        .index_topk = 8,
        .cand_source = 0,
        .cand_blocks = cand_blocks,
        .cand_block_size = bs,
        .window = 32,
        .eps = 1e-6,
    };
    cfg.ratios[0] = 1;
    cfg.kv_sources = 1;
    cfg.index_sources = 1;

    var setup = Scope.plain(gpa, s);
    defer setup.deinit();
    var prng = std.Random.DefaultPrng.init(0x1423b);
    const rand = prng.random();
    const mkBf16 = struct {
        fn run(tsc: *Scope, r: std.Random, shape: []const c_int, scale: f32) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const vals = try tsc.a.alloc(f32, n);
            defer tsc.a.free(vals);
            for (vals) |*v| v.* = r.floatNorm(f32) * scale;
            return tsc.astype(try tsc.floats(vals, shape), .bfloat16);
        }
    }.run;

    const h = try mkBf16(&setup, rand, &.{ ci(L), ci(D) }, 0.5);
    const qr = try mkBf16(&setup, rand, &.{ ci(L), ci(q_lora) }, 0.5);
    const wq_b = try mkBf16(&setup, rand, &.{ ci(ih * ihd), ci(q_lora) }, 0.15);
    const w_proj = try mkBf16(&setup, rand, &.{ ci(ih), ci(D) }, 0.15);
    var ly: Layer = std.mem.zeroes(Layer);
    ly.ratio = 1;
    ly.idx = .{ .wq_b = .{ .w = wq_b }, .weights_proj = .{ .w = w_proj }, .wk = null, .k_norm = none };

    var freqs_h: [32]f32 = undefined;
    qat_mod.invFreqs(&freqs_h, rd, 65536, 160000, 16, 32, 1);
    const freqs = try setup.floats(&freqs_h, &.{32});
    const rope_plain: Rope = .{ .freqs = freqs };
    const rope_yarn: Rope = .{ .freqs = freqs };

    const ctx: AttnCtx = .{
        .gpa = gpa,
        .s = s,
        .cfg = &cfg,
        .layers = (&ly)[0..1],
        .rope_plain = &rope_plain,
        .rope_yarn = &rope_yarn,
        .act = .bfloat16,
        .qat_on = true,
        .fused = true,
        .attn_f16 = false,
        .attn_nax = false,
        .index_nax = true,
        .index_nax_keys = 0,
        .index_stream_tile = 4096,
        .attn_epilogue = false,
        .attn_apart = false,
        .rows = .{},
        .prefill_int8 = false,
        .max_joined_rows = 64,
        .pass_fixed = null,
        .trace = null,
        .tap = null,
        .profile = null,
    };

    const Case = struct { nb: usize, p0: usize, L: usize, expect_ids: bool };
    const cases = [_]Case{
        .{ .nb = cand_span, .p0 = cand_span - L, .L = L, .expect_ids = false }, // nb == cand_span -> no ids
        .{ .nb = cand_span + 1, .p0 = cand_span + 1 - L, .L = L, .expect_ids = true }, // nb == cand_span+1, (p0+1)/r < cand_span
        .{ .nb = (3 * cand_span) / 2, .p0 = (3 * cand_span) / 2 - L, .L = L, .expect_ids = true }, // nb == 1.5*cand_span, (p0+1)/r < cand_span
        .{ .nb = (3 * cand_span) / 2, .p0 = cand_span - 1, .L = 17, .expect_ids = true }, // nb == 1.5*cand_span, (p0+1)/r == cand_span (KnownReach)
        .{ .nb = (3 * cand_span) / 2 + 4, .p0 = cand_span, .L = L, .expect_ids = true }, // nb > 1.5*cand_span, (p0+1)/r > cand_span (KnownReach)
    };
    for (cases) |cs| {
        try testing.expectEqual(cs.nb, cs.p0 + cs.L);
        var ls = [_]store_mod.LState{.{
            .win = .{ .buf = .{ .array = none }, .cap = 0, .width = 0, .dt = .bfloat16 },
            .idx_k = Rows{ .width = ihd, .dtype = .bfloat16, .pack = .{ .mode = .fp4_ue8m0, .group = 32 } },
        }};
        defer ls[0].idx_k.?.deinit();
        var st: State = .{ .gpa = gpa, .layers = &ls };
        const krows = try qat_mod.qat(&setup, try mkBf16(&setup, rand, &.{ ci(cs.nb), ci(ihd) }, 0.5), .fp4_ue8m0, 32);
        try st.layers[0].idx_k.?.append(&setup, krows);

        var sh = try Shared.init(gpa, 1);
        defer sh.deinit(gpa);
        var tsc = setup.child();
        defer tsc.deinit();
        const h_cs = try tsc.slice(h, 0, 0, cs.L);
        const qr_cs = try tsc.slice(qr, 0, 0, cs.L);
        var cand: A = none;
        defer if (cand.ctx != null) {
            _ = mlx.mlx_array_free(cand);
        };
        _ = try indexer(&tsc, ctx, &st, 0, h_cs, qr_cs, cs.p0, cs.nb, &cand, &sh, null);
        if (cs.expect_ids) {
            try testing.expect(cand.ctx != null);
            try testing.expectEqual(mlx.mlx_dtype.int32, mlx.mlx_array_dtype(cand));
            try testing.expectEqual(cs.L, dim(cand, 0));
            try testing.expectEqual(cand_blocks, dim(cand, 1));
        } else {
            try testing.expect(cand.ctx == null or mlx.mlx_array_dtype(cand) != .int32);
        }
    }
}

test "dsv41_mla: woPairOptOn defaults ON with =0 opt-out and Class.d / non-Class.d guards" {
    const testing = std.testing;
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const wo_env: [*:0]const u8 = "SUSHI_DSV41_M5U_WO_PAIR";
    const opt_env: [*:0]const u8 = "SUSHI_M5U_KERNEL_OPT";
    const saved_wo = if (std.c.getenv(wo_env)) |v| try testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_wo) |v| {
        _ = env.setenv(wo_env, v, 1);
        testing.allocator.free(v);
    } else {
        _ = env.unsetenv(wo_env);
    };
    const saved_opt = if (std.c.getenv(opt_env)) |v| try testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_opt) |v| {
        _ = env.setenv(opt_env, v, 1);
        testing.allocator.free(v);
    } else {
        _ = env.unsetenv(opt_env);
    };

    _ = env.unsetenv(wo_env);
    _ = env.unsetenv(opt_env);
    // Default ON: TP2 L=2..6 engages on Class.d with low-split NAX, stays off on non-Class.d.
    try testing.expect(woPairOptOn());
    for ([_]usize{ 2, 3, 4, 5, 6 }) |rows| {
        try testing.expect(woPairRowsOkFor(rows, 4, .d, woPairOptOn(), true));
        try testing.expect(!woPairRowsOkFor(rows, 4, .s, woPairOptOn(), true));
        try testing.expect(!woPairRowsOkFor(rows, 4, .c, woPairOptOn(), true));
        try testing.expect(!woPairRowsOkFor(rows, 4, .d, woPairOptOn(), false));
        try testing.expect(!woPairRowsOkFor(rows, 8, .d, woPairOptOn(), true));
        try testing.expect(woPairRowsOkFor(rows, 2, .s, woPairOptOn(), false));
    }

    // Explicit SUSHI_DSV41_M5U_WO_PAIR=0/false/off disables TP2 L=2..6 even if umbrella=1.
    _ = env.setenv(opt_env, "1", 1);
    for ([_][*:0]const u8{ "0", "false", "off" }) |off_val| {
        _ = env.setenv(wo_env, off_val, 1);
        try testing.expect(!woPairOptOn());
        try testing.expect(!woPairRowsOkFor(4, 4, .d, woPairOptOn(), true));
        try testing.expect(woPairRowsOkFor(1, 4, .d, woPairOptOn(), false));
        try testing.expect(woPairRowsOkFor(4, 2, .d, woPairOptOn(), false));
    }

    // Umbrella SUSHI_M5U_KERNEL_OPT=0 disables woPairOptOn, and explicit WO_PAIR=1 overrides it.
    _ = env.unsetenv(wo_env);
    _ = env.setenv(opt_env, "0", 1);
    try testing.expect(!woPairOptOn());
    try testing.expect(!woPairRowsOkFor(4, 4, .d, woPairOptOn(), true));
    _ = env.setenv(wo_env, "1", 1);
    try testing.expect(woPairOptOn());
    try testing.expect(woPairRowsOkFor(4, 4, .d, woPairOptOn(), true));
}

test "dsv41_mla: dsparkBatchCanExpand guards TP, ablation, STQ, and width_probe" {
    const testing = std.testing;
    try testing.expect(dsparkBatchCanExpand(true, false, true, false));
    try testing.expect(!dsparkBatchCanExpand(false, false, true, false));
    try testing.expect(!dsparkBatchCanExpand(true, true, true, false));
    try testing.expect(!dsparkBatchCanExpand(true, false, false, false));
    try testing.expect(!dsparkBatchCanExpand(true, false, true, true));
}

test "dsv41_mla: stageWindowSliceBounds detects contiguous unwrapped and wrap-aligned slices" {
    const testing = std.testing;
    const expectError = @import("../test_expect.zig").expectError;
    try testing.expectEqual(@as(?StageWindowSlice, .{ .start = 0, .end = 0 }), try stageWindowSliceBounds(128, 0, 0));
    try testing.expectEqual(@as(?StageWindowSlice, .{ .start = 0, .end = 0 }), try stageWindowSliceBounds(128, 70, 70));
    try testing.expectEqual(@as(?StageWindowSlice, .{ .start = 0, .end = 70 }), try stageWindowSliceBounds(128, 0, 70));
    try testing.expectEqual(@as(?StageWindowSlice, .{ .start = 0, .end = 128 }), try stageWindowSliceBounds(128, 0, 128));
    try testing.expectEqual(@as(?StageWindowSlice, .{ .start = 0, .end = 128 }), try stageWindowSliceBounds(128, 256, 384));
    try testing.expectEqual(@as(?StageWindowSlice, .{ .start = 32, .end = 96 }), try stageWindowSliceBounds(128, 160, 224));
    try testing.expectEqual(@as(?StageWindowSlice, null), try stageWindowSliceBounds(128, 1, 129));
    try testing.expectEqual(@as(?StageWindowSlice, null), try stageWindowSliceBounds(128, 100, 140));
    try expectError(error.Dsv41RingBounds, stageWindowSliceBounds(128, 10, 9));
    try expectError(error.Dsv41RingBounds, stageWindowSliceBounds(128, 0, 129));
}

test "dsv41_mla: fillDraftPreHost and planSurvivingLanes cover one-hot init and ragged survivor lanes" {
    const testing = std.testing;
    var buf: [20 * 4]f32 = undefined;
    fillDraftPreHost(&buf, 20, 4);
    for (0..20) |r| {
        try testing.expectEqual(@as(f32, 1.0), buf[r * 4]);
        for (1..4) |k| try testing.expectEqual(@as(f32, 0.0), buf[r * 4 + k]);
    }

    var lanes: [8]i32 = undefined;
    const prev_front = [_]usize{ 0, 1, 2, 3 };
    const next_front = [_]usize{ 0, 1 };
    try testing.expectEqual(LaneSpan{ .slice = .{ .lo = 0, .hi = 2 } }, planSurvivingLanes(&prev_front, &next_front, &lanes));
    try testing.expectEqualSlices(i32, &.{ 0, 1 }, lanes[0..2]);

    const next_suffix = [_]usize{ 2, 3 };
    try testing.expectEqual(LaneSpan{ .slice = .{ .lo = 2, .hi = 4 } }, planSurvivingLanes(&prev_front, &next_suffix, &lanes));
    try testing.expectEqualSlices(i32, &.{ 2, 3 }, lanes[0..2]);

    const next_gap = [_]usize{ 0, 2, 3 };
    try testing.expectEqual(LaneSpan{ .take = 3 }, planSurvivingLanes(&prev_front, &next_gap, &lanes));
    try testing.expectEqualSlices(i32, &.{ 0, 2, 3 }, lanes[0..3]);

    // Multi-step ragged survivor progression matching widths [2, 4, 2, 3].
    const step1 = [_]usize{ 1, 3 };
    try testing.expectEqual(LaneSpan{ .take = 2 }, planSurvivingLanes(&prev_front, &step1, &lanes));
    try testing.expectEqualSlices(i32, &.{ 1, 3 }, lanes[0..2]);
    const step2 = [_]usize{1};
    try testing.expectEqual(LaneSpan{ .slice = .{ .lo = 0, .hi = 1 } }, planSurvivingLanes(&step1, &step2, &lanes));
    try testing.expectEqualSlices(i32, &.{0}, lanes[0..1]);
}
