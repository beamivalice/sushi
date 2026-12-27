//! Layer-major grouped prefill for single-GPU streamed STQ Hy4.1-Flash loads: `K` chunks of the
//! load's wide prefill width pass each layer together, so each streamed MoE layer's 512 routed
//! experts are read from SSD once per group (overlapped behind `K` chunks of attention) instead
//! of once per chunk.
//!
//! Lives in `HY4FLASH_UPPER_FILES` (`hy4flash.o`): delegates lower MoE split helpers strictly
//! through `hy4_forward_call.zig` (`forward_exports.zig`) — never direct `@import("hy4_moe.zig")`.
const std = @import("std");
const api = @import("../tensor/api.zig");
const core = @import("../tensor/core.zig");
const fixed_ring = @import("../tensor/plan/plan_host.zig").fixed_ring;
const plan = @import("../tensor/plan/plan_api.zig");
const tensor_pages = @import("../tensor_pages.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const macro_prefill = @import("../macro_prefill.zig");
const macro_math = @import("../macro_prefill_math.zig");
const kv_disk_client = @import("../kv_disk_client.zig");
const engram_mod = @import("../engram_types.zig");
const expert_stream = @import("../expert_stream_types.zig");
const trunk_mod = @import("../trunk.zig");
const tp = @import("../tp_types.zig");
const log = @import("../log.zig");
const trellis = @import("sushi_trellis");
const GemmScope = trellis.linear.GemmScope;

const hy4_config = @import("hy4_config.zig");
const hy4_model = @import("hy4_model.zig");
const hy4_kv = @import("hy4_kv.zig");
const hy4_state = @import("hy4_state.zig");
const hy4_plan = @import("hy4_plan.zig");
const hy4_prefix = @import("hy4_prefix.zig");
const hy4_moe = @import("hy4_forward_call.zig").moe;
const fwd = @import("hy4_forward_call.zig").fwd;

const Trunk = trunk_mod.Trunk;
const ForwardCtx = trunk_mod.ForwardCtx;
const Model = hy4_model.Model;
const Arr = api.Arr;
const RingBuf = macro_prefill.RingBuf;
const ChunkSpan = macro_math.ChunkSpan;
const max_layers = hy4_config.max_layers;
const none: Arr = api.none;

/// Maximum sub-chunks held in one layer-major macro prefill group.
pub const MAX_CHUNKS: usize = 4;

/// Minimum free headroom cushion kept above Hy4.1-Flash macro prefill external ring buffers.
pub const HEADROOM_MARGIN: u64 = 256 << 20;

var macro_logged: bool = false;

/// Minimum allowed trailing partial sub-chunk width so no tiny tail falls below `hy4_moe.use_split`.
pub fn minTail() usize {
    return @intCast(fwd.joinedRowsMax());
}

pub const Footprint = struct {
    fixed: u64,
    per_chunk: u64,
};

/// Exact Cooler pool-class byte footprint of Hy4.1-Flash's external macro prefill rings:
/// - `fixed`: one spare `[W, hc_mult, dim] f32` ping-pong stream ring (`64 KiB/tok` for H=4096, `48 KiB/tok` for H=3072)
/// - `per_chunk`: stream `[W, hc_mult, dim] f32` + FFN input `x [W, dim] f32` + `post [W, hc_mult] f32` +
///   router `picks [W, top_k] u32` + `weights [W, top_k] f32` + optional disk Engram prefetch UMA staging
pub fn bufferFootprintWithEngram(base_step: usize, dim: u64, hc_mult: u64, top_k: u64, engram_mods: u64, engram_cols: u64, engram_head_dim: u64) Footprint {
    const step: u64 = @intCast(base_step);
    const stream = macro_prefill.poolBytes(step *| hc_mult *| dim *| 4);
    const x_buf = macro_prefill.poolBytes(step *| dim *| 4);
    const post_buf = macro_prefill.poolBytes(step *| hc_mult *| 4);
    const picks_buf = macro_prefill.poolBytes(step *| top_k *| 4);
    const weights_buf = macro_prefill.poolBytes(step *| top_k *| 4);
    // Disk Engram prefetch holds int8 row payloads + f16 scales + u32 hash ids per module/col on UMA.
    const engram_staging = step *| engram_mods *| engram_cols *| (engram_head_dim +| 8);
    return .{
        .fixed = stream,
        .per_chunk = stream +| x_buf +| post_buf +| picks_buf +| weights_buf +| engram_staging,
    };
}

pub fn bufferFootprint(base_step: usize, dim: u64, hc_mult: u64, top_k: u64) Footprint {
    return bufferFootprintWithEngram(base_step, dim, hc_mult, top_k, 0, 0, 0);
}

/// Widest chunk count in `1..max_chunks` whose pool-rounded rings leave `HEADROOM_MARGIN` free in `avail`.
pub fn chunksWithin(avail: u64, ceiling: u64, fixed_bytes: u64, per_chunk_bytes: u64, max_chunks: usize) usize {
    return macro_math.chunksWithinCeiling(avail, ceiling, fixed_bytes, per_chunk_bytes, HEADROOM_MARGIN, max_chunks);
}

fn layerIsStreamedMoe(m: *const Model, eng: *const expert_stream.Engine, li: usize) bool {
    if (li < m.config.dense_layers or m.layers[li].ffn != .moe) return false;
    if (m.stq_experts[li] != null) return false;
    if (eng.residentRoute(@intCast(li)) != null) return false;
    return true;
}

/// True when single-GPU streamed STQ Hy4.1-Flash can execute layer-major grouped prefill safely.
pub fn eligible(xfm: *const Trunk, ctx: *const ForwardCtx) bool {
    if (!macro_math.envEnabled("SUSHI_HY4_MACRO_PREFILL", true)) return false;
    if (tp.on() or plan.current().mode != .off or api.engine.dryOn()) return false;
    const eng = xfm.expert_stream orelse return false;
    if (eng.plan.resident or eng.geometry.drop != null or eng.geometry.union_within_cache or eng.warm_cache_only) return false;
    if (eng.grouped_union.len != expert_stream.quant.component_count) return false;
    const m = hy4_state.ofConst(xfm).model orelse return false;
    if (m.tp_shard != null or m.tap != null or m.pinned != null or m.quant.expert == null) return false;
    const p = m.plans orelse return false;
    if (p.region_rows == 0 or m.ids_fixed == null) return false;
    if (xfm.imatrix != null or trunk_mod.shared().linear_tap != null) return false;
    if (ctx.vision_embeddings != null or ctx.batch_slots != null or ctx.prefilled != null) return false;
    if (ctx.capture_hidden != null or ctx.capture_hidden_all != null or ctx.capture_layers != null or ctx.capture_ssm_seq) return false;
    if (hy4_state.ctxOfConst(ctx).unbound_mrope != null) return false;
    const req_ptr = hy4_state.requestOf(ctx) orelse &m.own;
    if (req_ptr.verify != null or req_ptr.mrope_ctx != null) return false;
    const active_kv = if (ctx.cache.step == 0) ctx.cache.config else req_ptr.kv;
    if (!std.meta.eql(active_kv, p.kv)) return false;
    const c = &m.config;
    if (c.layers == 0 or c.layers <= c.dense_layers or c.dim == 0 or c.hc_mult == 0 or c.top_k == 0 or c.experts == 0) return false;
    var streamed_moe_layers: usize = 0;
    for (c.dense_layers..c.layers) |li| {
        if (!layerIsStreamedMoe(m, eng, li)) continue;
        if (li >= eng.layers.len) return false;
        const ls = &eng.layers[li];
        if (!ls.active or ls.borrowed or ls.aliased or ls.grouped == null) return false;
        streamed_moe_layers += 1;
    }
    return streamed_moe_layers > 0;
}

/// Returns the widened macro prefill chunk ceiling for `xfm`, or `base_step` when ineligible.
pub fn chunkMaxFor(xfm: *const Trunk, ctx: *const ForwardCtx, base_step: usize) usize {
    if (base_step < 512 or base_step <= minTail() or !eligible(xfm, ctx)) return base_step;
    const m = hy4_state.ofConst(xfm).model.?;
    const p = m.plans.?;
    if (p.region_rows != base_step or @as(usize, @intCast(Model.ids_rows)) < base_step) return base_step;
    const max_rows = macro_math.envMaxRows("SUSHI_HY4_MACRO_MAX_ROWS", base_step * MAX_CHUNKS, base_step, base_step * MAX_CHUNKS);
    const cap_k = @min(MAX_CHUNKS, max_rows / base_step);
    if (cap_k < 2) return base_step;
    const c = &m.config;
    var has_disk_engram = false;
    for (m.engram_store) |*es| if (es.disk != null) {
        has_disk_engram = true;
        break;
    };
    const e_mods: u64 = if (has_disk_engram) if (m.hash) |h| h.n_layers else 0 else 0;
    const e_cols: u64 = if (has_disk_engram) if (m.hash) |h| h.cols() else 0 else 0;
    const fp = bufferFootprintWithEngram(base_step, c.dim, c.hc_mult, c.top_k, e_mods, e_cols, c.engram.head_dim);
    const hr = macro_prefill.availHeadroom(&xfm.config, .{
        .live_host_bytes = m.liveEngramHostBytes(),
        .stamped_host_bytes = xfm.config.engram_host_bytes,
    });
    const k = chunksWithin(hr.avail, hr.ceiling, fp.fixed, fp.per_chunk, cap_k);
    return if (k < 2) base_step else k * base_step;
}

const Chunk = struct {
    off: usize = 0,
    rows: c_int = 0,
    h: RingBuf = .{},
    post: RingBuf = .{},
    x: RingBuf = .{},
    picks: RingBuf = .{},
    weights: RingBuf = .{},
    engram_rows: ?Model.EngramRows = null,
    point_slot: ?usize = null,

    fn deinit(self: *Chunk, gpa: std.mem.Allocator) void {
        inline for (.{ &self.h, &self.post, &self.x, &self.picks, &self.weights }) |slot| slot.deinit();
        if (self.engram_rows) |r| {
            r.deinit(gpa);
            self.engram_rows = null;
        }
    }
};

const InteriorPoint = struct {
    pos: usize = 0,
    chunk_idx: usize = 0,
    arrays: [max_layers][hy4_kv.point_arrays]?Arr = @splat(@splat(null)),
    hidden: ?Arr = null,

    fn deinit(self: *InteriorPoint, layers_n: usize) void {
        hy4_kv.freeArrays(self.arrays[0..layers_n]);
        if (self.hidden) |h| {
            api.free(h);
            self.hidden = null;
        }
    }
};

fn evalLayerState(kept: []const Arr, st: *const hy4_kv.LayerState, picks: ?hy4_kv.Picks) !void {
    var buf: [8 + hy4_kv.max_state_arrays + 2]Arr = undefined;
    var n: usize = 0;
    for (kept) |a| {
        if (a.ctx != null) {
            buf[n] = a;
            n += 1;
        }
    }
    var st_arrs: [hy4_kv.max_state_arrays]Arr = undefined;
    for (hy4_kv.stateArrays(st, &st_arrs)) |a| {
        if (!api.isAvailable(a)) {
            buf[n] = a;
            n += 1;
        }
    }
    if (picks) |pk| {
        if (!api.isAvailable(pk.rows)) {
            buf[n] = pk.rows;
            n += 1;
        }
        if (!api.isAvailable(pk.keep)) {
            buf[n] = pk.keep;
            n += 1;
        }
    }
    if (n > 0) try api.evalAll(buf[0..n]);
}

fn sliceChunkEngramRows(
    gpa: std.mem.Allocator,
    all: Model.EngramRows,
    total_tokens: usize,
    mods: usize,
    cols: usize,
    off: usize,
    len: usize,
) !Model.EngramRows {
    const ids_buf = try gpa.alloc(u32, mods * len * cols);
    errdefer gpa.free(ids_buf);
    for (0..mods) |mi| {
        const src_base = (mi * total_tokens + off) * cols;
        const dst_base = mi * len * cols;
        @memcpy(ids_buf[dst_base..][0 .. len * cols], all.ids[src_base..][0 .. len * cols]);
    }
    const live_buf = try gpa.alloc(f32, len);
    @memcpy(live_buf, all.live[off..][0..len]);
    return .{ .ids = ids_buf, .live = live_buf };
}

const Hy4Hooks = struct {
    pub const config: macro_prefill.DriverConfig = .{
        .max_chunks = MAX_CHUNKS,
        .headroom_margin = HEADROOM_MARGIN,
        .pool_trim = .trim_all,
    };
    pub const Model = *Trunk;

    pub const LayerPrep = struct {
        prepared: ?expert_stream.Prepared = null,

        pub fn deinit(self: *LayerPrep) void {
            if (self.prepared) |*p| {
                p.deinit();
                self.prepared = null;
            }
        }
    };

    pub const GroupState = struct {
        xfm: *Trunk,
        m: *hy4_model.Model,
        p: *hy4_plan.Plans,
        engine: *expert_stream.Engine,
        ctx: *ForwardCtx,
        width: usize,
        base_pos: usize,
        hc: c_int,
        dim: c_int,
        top_k: usize,
        n: usize,
        ids_u32: []u32 = &.{},
        saved_ahead: []const i32 = &.{},
        chunks: [MAX_CHUNKS]Chunk = @splat(.{}),
        spare: RingBuf = .{},
        occurrences: []u16 = &.{},
        slots: []u32 = &.{},
        engram_pf: ?*engram_mod.Prefetch = null,
        engram_mods: usize = 0,
        engram_consumed: usize = 0,
        next_ahead_started: bool = false,
        interior: [MAX_CHUNKS]InteriorPoint = @splat(.{}),
        n_interior: usize = 0,
        split_active: bool = false,
        began_forward: bool = false,
        committed: bool = false,
        prev_pass_phase: api.engine.PassPhase = .{},
    };

    pub fn beginGroup(xfm: *Trunk, ctx: *ForwardCtx, ids: []const i32, spans: []const ChunkSpan, width: usize) !GroupState {
        const m = hy4_state.ofConst(xfm).model orelse return error.Hy4ModelMissing;
        const p = m.plans orelse return error.Hy4ModelMissing;
        const engine = xfm.expert_stream orelse return error.Hy4ModelMissing;
        const gpa = m.gpa;
        const s = m.s;
        const c = &m.config;
        const req_ = m.req();

        const hc: c_int = @intCast(c.hc_mult);
        const dim: c_int = @intCast(c.dim);
        const top_k: usize = @intCast(c.top_k);
        const base_pos = req_.pos;

        // Clear any leftover cross-layer MoE accumulator before macro execution.
        hy4_moe.dropLastMoeAcc(&m.last_moe_acc);

        const prev_phase = hy4_model.Model.beginPass(.prefill, 1, ids.len);
        var st: GroupState = .{
            .xfm = xfm,
            .m = m,
            .p = p,
            .engine = engine,
            .ctx = ctx,
            .width = width,
            .base_pos = base_pos,
            .hc = hc,
            .dim = dim,
            .top_k = top_k,
            .n = spans.len,
            .saved_ahead = ctx.ahead_ids,
            .engram_mods = if (m.hash) |h| h.n_layers else 0,
            .prev_pass_phase = prev_phase,
        };
        errdefer endGroup(&st);

        // Convert & validate token IDs once for the whole macro group.
        st.ids_u32 = try gpa.alloc(u32, ids.len);
        for (ids, st.ids_u32) |raw, *dst| {
            if (raw < 0 or (c.vocab > 0 and @as(usize, @intCast(raw)) >= c.vocab)) return error.InvalidHy4Input;
            dst.* = @intCast(raw);
        }

        // Hash all N tokens once for Engram and adopt/launch multi-span layer-major prefetch across all K chunks.
        var pf_ids: ?[]u32 = null;
        defer if (pf_ids) |b| gpa.free(b);
        if (try m.engramRowsAfterWithPf(gpa, req_.history.items, st.ids_u32, &pf_ids)) |all_engram| {
            defer all_engram.deinit(gpa);
            const cols = m.hash.?.cols();
            const mods = m.hash.?.n_layers;
            for (spans, 0..) |sp, k| {
                st.chunks[k].engram_rows = try sliceChunkEngramRows(gpa, all_engram, ids.len, mods, cols, sp.off, sp.len);
            }
            if (pf_ids) |pf| {
                st.engram_pf = m.adoptOrStartEngramPrefetchMacro(base_pos, pf, ids.len, width);
            }
        } else {
            m.dropAhead();
        }
        if (st.saved_ahead.len > 0 and st.engram_mods > 0 and (st.engram_pf == null or st.engram_pf.?.finished())) {
            var tail_buf: [engram_mod.max_ngram]u32 = undefined;
            const post_hist = hy4_model.Model.postChunkHistoryTail(m.kvEnv(), req_.history.items, st.ids_u32, &tail_buf);
            m.startAheadEngramAt(base_pos + ids.len, post_hist, st.saved_ahead, width, true);
            st.next_ahead_started = true;
        }

        // Prepare interior checkpoint slots for spans ending on `point_grid`.
        if (ctx.macro_capture != null) {
            for (spans, 0..) |sp, k| {
                if (sp.is_point) {
                    st.chunks[k].point_slot = st.n_interior;
                    st.interior[st.n_interior] = .{ .pos = sp.absEnd(), .chunk_idx = k };
                    st.n_interior += 1;
                }
            }
        }

        // Allocate external ping-pong rings under `core.widePhase()` (reclaimed by Driver's LIFO `defer core.trim()`).
        {
            const phase = core.widePhase();
            defer phase.end();
            const stream_elems: usize = width * @as(usize, @intCast(hc * dim));
            st.spare = try RingBuf.alloc(stream_elems, .float32, s);
            for (spans, 0..) |sp, k| {
                const rows = sp.len;
                st.chunks[k].off = sp.off;
                st.chunks[k].rows = @intCast(rows);
                st.chunks[k].h = try RingBuf.alloc(stream_elems, .float32, s);
                st.chunks[k].post = try RingBuf.alloc(rows * @as(usize, @intCast(hc)), .float32, s);
                st.chunks[k].x = try RingBuf.alloc(rows * @as(usize, @intCast(dim)), .float32, s);
                st.chunks[k].picks = try RingBuf.alloc(rows * top_k, .uint32, s);
                st.chunks[k].weights = try RingBuf.alloc(rows * top_k, .float32, s);
            }
        }

        st.occurrences = try gpa.alloc(u16, ids.len * top_k);
        st.slots = try gpa.alloc(u32, width * top_k);

        req_.dropPicks();
        if (!m.keep_hidden) m.dropHidden();

        engine.beginForward();
        st.began_forward = true;
        if (!macro_logged) {
            macro_logged = true;
            log.info("[hy4-macro] engaged: {d} rows in {d} chunks of {d}\n", .{ ids.len, spans.len, width });
        }

        // Embed every sub-chunk into its external f32 stream ring inside Cooler's wide band.
        for (st.chunks[0..st.n]) |*ch| {
            var wide_guard = try p.host.beginWideBand(plan.region.wide_band_limit);
            defer wide_guard.deinit();
            {
                const gscope = try GemmScope.begin();
                defer gscope.end();
                const hs = try m.embedStreams(st.ids_u32[ch.off..][0..@intCast(ch.rows)]);
                defer api.free(hs);
                const kept = try ch.h.store(hs, s);
                defer api.free(kept);
                try api.eval(kept);
            }
            try wide_guard.finish();
        }

        return st;
    }

    pub fn endGroup(st: *GroupState) void {
        const gpa = st.m.gpa;
        if (st.split_active) {
            st.engine.cancelPrefillSplit();
            st.split_active = false;
        }
        if (st.engram_pf) |pf| {
            pf.finish();
            st.engram_pf = null;
        }
        hy4_moe.dropLastMoeAcc(&st.m.last_moe_acc);
        for (st.interior[0..st.n_interior]) |*ip| ip.deinit(st.m.config.layers);
        st.n_interior = 0;
        if (st.slots.len > 0) {
            gpa.free(st.slots);
            st.slots = &.{};
        }
        if (st.occurrences.len > 0) {
            gpa.free(st.occurrences);
            st.occurrences = &.{};
        }
        for (st.chunks[0..st.n]) |*ch| ch.deinit(gpa);
        st.spare.deinit();
        const n_ids = st.ids_u32.len;
        if (st.began_forward) {
            st.engine.finishForward(if (st.committed) n_ids else 0);
            st.began_forward = false;
        }
        if (st.ids_u32.len > 0) {
            gpa.free(st.ids_u32);
            st.ids_u32 = &.{};
        }
        if (!st.committed) {
            st.m.dropAhead();
            st.m.reset();
            st.p.host.releaseAliasLease() catch {};
        }
        _ = api.engine.setPassPhase(st.prev_pass_phase);
    }

    pub fn layerCount(st: *const GroupState) usize {
        return st.m.config.layers;
    }

    pub fn beginLayer(st: *GroupState, li: usize) !void {
        if (!layerIsStreamedMoe(st.m, st.engine, li)) return;
        if (st.engine.pendingReaders() > 0) try api.synchronize(st.m.s);
        st.engine.drainPendingReaders();
        try st.engine.startPrefillSplit(@intCast(li));
        st.split_active = true;
    }

    pub fn cancelLayer(st: *GroupState, _: usize) void {
        if (st.split_active) {
            st.engine.cancelPrefillSplit();
            st.split_active = false;
        }
    }

    pub fn preExperts(st: *GroupState, li: usize, k: usize, span: ChunkSpan) !void {
        const m = st.m;
        const s = m.s;
        const req_ = m.req();
        const ch = &st.chunks[k];
        const p0: c_int = @intCast(st.base_pos + span.off);
        const streamed = layerIsStreamedMoe(m, st.engine, li);

        var wide_guard = try st.p.host.beginWideBand(plan.region.wide_band_limit);
        defer wide_guard.deinit();
        {
            const gscope = try GemmScope.begin();
            defer gscope.end();
            const h = try ch.h.view(&.{ ch.rows, st.hc, st.dim }, s);
            defer api.free(h);
            const front = try m.layerFrontWithChunk(
                li,
                h,
                null,
                ch.engram_rows,
                ch.rows,
                p0 + ch.rows,
                p0,
                null,
                st.engram_pf,
                st.base_pos,
                k,
                span.is_last,
            );
            defer front.deinit();

            if (!streamed) {
                // Dense layer (layer 0) or resident MoE layer: run full FFN + write-back inline.
                const fy = try m.ffnOne(li, front.x);
                defer api.free(fy);
                const next_h = try m.layerBack(front, fy);
                defer api.free(next_h);
                const kept = try st.spare.store(next_h, s);
                defer api.free(kept);
                try evalLayerState(&.{kept}, &req_.state[li], if (span.is_last) req_.last_picks[li] else null);
            } else {
                // Streamed STQ MoE layer: run Phase-A routing while SSD split fill runs on FillPool.
                var split = try hy4_moe.moeFrontSplit(m.moeCtx(), li, front.x);
                defer split.deinit();
                var kept: [5]Arr = @splat(none);
                defer macro_prefill.freeArrays(&kept);
                kept[0] = try st.spare.store(front.mid, s);
                kept[1] = try ch.post.store(front.post, s);
                kept[2] = try ch.x.store(front.x, s);
                kept[3] = try ch.picks.store(split.picks, s);
                kept[4] = try ch.weights.store(split.weights, s);
                try evalLayerState(&kept, &req_.state[li], if (span.is_last) req_.last_picks[li] else null);

                const count = span.len * st.top_k;
                const host_picks = try api.data(u32, kept[3]);
                if (host_picks.len < count) return error.Hy4ExpertLayout;
                for (st.occurrences[span.off * st.top_k ..][0..count], host_picks[0..count]) |*dst, e| {
                    if (e >= m.config.experts) return error.Hy4ExpertLayout;
                    dst.* = @intCast(e);
                }
            }
        }
        try wide_guard.finish();
        ch.h.swap(&st.spare);

        if (ch.point_slot) |ps| {
            const owned = core.widePhase();
            defer owned.end();
            try hy4_kv.captureLayerSmall(m.kvEnv(), &req_.state[li], &st.interior[ps].arrays[li]);
        }
    }

    pub fn prepareLayerExperts(st: *GroupState, li: usize) !LayerPrep {
        if (!layerIsStreamedMoe(st.m, st.engine, li)) return .{};
        st.split_active = false;
        const prepared = try st.engine.finishPrefillSplit(st.occurrences);
        return .{ .prepared = prepared };
    }

    pub fn postExperts(st: *GroupState, li: usize, k: usize, span: ChunkSpan, prep: *LayerPrep) !void {
        const prepared = &(prep.prepared orelse return);
        const rb = prepared.ragged orelse return error.Hy4ExpertLayout;
        const m = st.m;
        const s = m.s;
        const ch = &st.chunks[k];
        const count = span.len * st.top_k;
        for (st.slots[0..count], prepared.remapped[span.off * st.top_k ..][0..count]) |*dst, slot| dst.* = slot;

        var wide_guard = try st.p.host.beginWideBand(plan.region.wide_band_limit);
        defer wide_guard.deinit();
        {
            const gscope = try GemmScope.begin();
            defer gscope.end();
            const mid = try ch.h.view(&.{ ch.rows, st.hc, st.dim }, s);
            defer api.free(mid);
            const post = try ch.post.view(&.{ ch.rows, st.hc }, s);
            defer api.free(post);
            const x = try ch.x.view(&.{ ch.rows, st.dim }, s);
            defer api.free(x);
            const weights = try ch.weights.view(&.{ ch.rows, @intCast(st.top_k) }, s);
            defer api.free(weights);
            const slots_arr = try api.newData(st.slots.ptr, &.{ ch.rows, @intCast(st.top_k) }, .uint32);
            defer api.free(slots_arr);

            const fy = try hy4_moe.moeBackSplit(m.moeCtx(), li, x, slots_arr, weights, rb);
            defer api.free(fy);
            const next_h = try m.layerBack(.{ .mid = mid, .post = post, .x = x }, fy);
            defer api.free(next_h);
            const kept = try st.spare.store(next_h, s);
            defer api.free(kept);
            try api.eval(kept);
        }
        try wide_guard.finish();
        ch.h.swap(&st.spare);
    }

    pub fn finishLayer(st: *GroupState, li: usize) void {
        const m = st.m;
        if (m.layers[li].engram != null) st.engram_consumed += 1;
        if (!st.next_ahead_started and st.saved_ahead.len > 0 and st.engram_mods > 0 and
            ((st.engram_pf != null and st.engram_pf.?.finished()) or st.engram_consumed == st.engram_mods))
        {
            var tail_buf: [engram_mod.max_ngram]u32 = undefined;
            const post_hist = hy4_model.Model.postChunkHistoryTail(m.kvEnv(), m.reqConst().history.items, st.ids_u32, &tail_buf);
            m.startAheadEngramAt(st.base_pos + st.ids_u32.len, post_hist, st.saved_ahead, st.width, true);
            st.next_ahead_started = true;
        }
    }

    pub fn finishGroup(st: *GroupState, capture: ?*trunk_mod.MacroCapture) !void {
        const m = st.m;
        const s = m.s;
        const req_ = m.req();
        const c = &m.config;

        // DFly2.1 handover: compute `last_hidden` from the final sub-chunk's last row.
        if (m.keep_hidden) {
            const last_ch = &st.chunks[st.n - 1];
            var wide_guard = try st.p.host.beginWideBand(plan.region.wide_band_limit);
            defer wide_guard.deinit();
            {
                const gscope = try GemmScope.begin();
                defer gscope.end();
                const hs = try last_ch.h.view(&.{ last_ch.rows, st.hc, st.dim }, s);
                defer api.free(hs);
                try hy4_kv.keepHidden(m.kvEnv(), req_.kvMut(), hs);
                if (req_.last_hidden) |lh| try api.eval(lh);
            }
            try wide_guard.finish();
        }

        // Compute 1-row `head_in` (`point_hidden`) for any interior checkpoints while `ch.h` rings are still live.
        // Pre-allocate each `ip.hidden` ring buffer OUTSIDE `beginWideBand` under `core.widePhase()` so
        // `fixed_ring.writeFixed` writes into an external pool buffer (never an arena-backed `copyOwned` that
        // would trip `PlanEscape` at `wide_guard.finish()`).
        if (m.keep_hidden and st.n_interior > 0) {
            {
                const owned = core.widePhase();
                defer owned.end();
                for (st.interior[0..st.n_interior]) |*ip| {
                    ip.hidden = (try tensor_pages.ringBuffer(&.{ 1, st.dim }, .float32, s)).array;
                }
            }
            for (st.interior[0..st.n_interior]) |*ip| {
                const ch = &st.chunks[ip.chunk_idx];
                var wide_guard = try st.p.host.beginWideBand(plan.region.wide_band_limit);
                defer wide_guard.deinit();
                {
                    const gscope = try GemmScope.begin();
                    defer gscope.end();
                    const hs = try ch.h.view(&.{ ch.rows, st.hc, st.dim }, s);
                    defer api.free(hs);
                    var o: Ops = .{ .s = s };
                    defer o.deinit();
                    const row = try o.slice(hs, 0, ch.rows - 1, ch.rows);
                    const head_row = try o.contiguous(try fwd.head(&o, row, m.head_mix, st.hc, c.hc_eps, c.eps));
                    try fixed_ring.writeFixed(&ip.hidden, head_row, &.{ 1, st.dim }, s);
                    try api.eval(ip.hidden.?);
                }
                try wide_guard.finish();
            }
        }

        // Commit history and position before attaching sparse row views / live points.
        try hy4_kv.appendHistory(m.kvEnv(), req_.kvMut(), st.ids_u32);
        req_.pos += st.ids_u32.len;
        st.ctx.cache.step = req_.pos;
        st.committed = true;

        // Finalize interior checkpoints: install live RAM points (including `point_hidden`) and pack `SSMCheckpoint`s.
        // Mirror `prefix_controller.captureCheckpoint`: only keep zero-copy `row_store` views on `cap.points` when
        // `cap.to_ssd` and `ip.pos >= MIN_PERSIST_TOKENS` (so `prefill_job`'s `write_through_hook` consumes & releases
        // them before the next chunk); otherwise emit a released checkpoint so `row_store` stays sole under D97.
        if (st.n_interior > 0) {
            const owned = core.widePhase();
            defer owned.end();
            for (st.interior[0..st.n_interior]) |*ip| {
                if (m.keepsRecord()) {
                    hy4_kv.keepLivePointFrom(m.kvEnv(), req_.kvMut(), ip.pos, ip.arrays[0..c.layers], ip.hidden) catch |err| {
                        log.warn("[hy4-macro] interior live point at {d} not kept: {s}\n", .{ ip.pos, @errorName(err) });
                    };
                }
                if (capture) |cap| {
                    const keep_for_ssd = cap.to_ssd and ip.pos >= kv_disk_client.MIN_PERSIST_TOKENS;
                    if (keep_for_ssd) try hy4_kv.captureRows(m.kvEnv(), req_.kvConst(), ip.arrays[0..c.layers], ip.pos);
                    var cp = try hy4_prefix.pack(cap.allocator, m, ip.arrays[0..c.layers], ip.pos);
                    errdefer cp.deinit(cap.allocator);
                    if (!keep_for_ssd) cp.release();
                    try cap.points.ensureUnusedCapacity(cap.allocator, 1);
                    cap.points.appendAssumeCapacity(cp);
                }
            }
        }

        // Final layer's `postExperts` already evaluated `kept`; drain any completed prepared-bank readers now.
        if (st.engine.pendingReaders() > 0) st.engine.drainPendingReaders();

        // Balance `engine.beginForward()` with exact token count before `endGroup`.
        if (st.began_forward) {
            st.engine.finishForward(st.ids_u32.len);
            st.began_forward = false;
        }
    }
};

const Driver = macro_prefill.MacroPrefill(Hy4Hooks);

/// Executes `ids` (multiple wide sub-chunks) through Hy4.1-Flash's layer-major grouped prefill.
/// Caller (`arch.forwardMacroPrefillIds`) must have entered `m.enterForward`, checked step/reset,
/// and reserved `m.reserveFor(reserve_goal)`.
pub fn forward(xfm: *Trunk, ctx: *ForwardCtx, ids: []const i32) !void {
    const m = hy4_state.ofConst(xfm).model orelse return error.Hy4ModelMissing;
    const p = m.plans orelse return error.Hy4ModelMissing;
    const width: usize = p.region_rows;
    if (width == 0 or width <= minTail() or ids.len <= width) return error.TensorShape;
    // Guard against any trailing sub-chunk `<= minTail()` falling below `hy4_moe.use_split`.
    const rem = ids.len % width;
    if (rem > 0 and rem <= minTail()) {
        const main_len = ids.len - rem;
        const saved_ahead = ctx.ahead_ids;
        const saved_offset = ctx.moe_seq_offset.*;
        const saved_step = ctx.cache.step;
        var completed = false;
        errdefer if (!completed) {
            ctx.moe_seq_offset.* = saved_offset;
            ctx.cache.step = saved_step;
            m.dropAhead();
            m.reset();
        };
        ctx.ahead_ids = ids[main_len..];
        {
            defer ctx.ahead_ids = saved_ahead;
            if (main_len >= 2 * width) {
                try Driver.run(xfm, ctx, ids[0..main_len], width);
            } else {
                try runTailSolo(xfm, ctx, ids[0..width], ids[width..]);
            }
        }
        // Snapshot the boundary's small state BEFORE `runTailSolo` appends to the sliding rings / open groups,
        // without borrowing `row_store` views across `runTailSolo` (which would fail `sole()` -> `FixedBlocksHeld`).
        var boundary_pos: ?usize = null;
        var boundary_arrays: [max_layers][hy4_kv.point_arrays]?Arr = @splat(@splat(null));
        defer hy4_kv.freeArrays(boundary_arrays[0..m.config.layers]);
        if (ctx.macro_capture) |cap| {
            const boundary = cap.base + main_len;
            if (cap.point_grid > 0 and boundary % cap.point_grid == 0 and m.reqConst().pos == boundary) {
                if (m.keepsRecord()) {
                    m.keepLivePoint() catch |err| {
                        log.warn("[hy4-macro] tail boundary live point at {d} not kept: {s}\n", .{ boundary, @errorName(err) });
                    };
                }
                const owned = core.widePhase();
                defer owned.end();
                try m.captureFixed(boundary_arrays[0..m.config.layers]);
                boundary_pos = boundary;
            }
        }
        try runTailSolo(xfm, ctx, ids[main_len..], saved_ahead);
        if (boundary_pos) |boundary| if (ctx.macro_capture) |cap| {
            const owned = core.widePhase();
            defer owned.end();
            const keep_for_ssd = cap.to_ssd and boundary >= kv_disk_client.MIN_PERSIST_TOKENS;
            if (keep_for_ssd) try m.captureRows(boundary_arrays[0..m.config.layers], boundary);
            var cp = try hy4_prefix.pack(cap.allocator, m, boundary_arrays[0..m.config.layers], boundary);
            errdefer cp.deinit(cap.allocator);
            if (!keep_for_ssd) cp.release();
            try cap.points.ensureUnusedCapacity(cap.allocator, 1);
            cap.points.appendAssumeCapacity(cp);
        };
        completed = true;
        return;
    }
    return Driver.run(xfm, ctx, ids, width);
}

fn runTailSolo(xfm: *Trunk, ctx: *ForwardCtx, ids: []const i32, ahead_ids: []const i32) !void {
    const m = hy4_state.ofConst(xfm).model orelse return error.Hy4ModelMissing;
    const gpa = m.gpa;
    const vocab = m.config.vocab;
    const u32_ids = try gpa.alloc(u32, ids.len);
    defer gpa.free(u32_ids);
    for (ids, u32_ids) |raw, *dst| {
        if (raw < 0 or (vocab > 0 and @as(usize, @intCast(raw)) >= vocab)) return error.InvalidHy4Input;
        dst.* = @intCast(raw);
    }
    const saved_pending = m.pending_ahead_ids;
    m.pending_ahead_ids = ahead_ids;
    defer m.pending_ahead_ids = saved_pending;
    if (xfm.expert_stream) |eng| eng.beginForward();
    defer if (xfm.expert_stream) |eng| eng.finishForward(u32_ids.len);
    const out = try hy4_plan.run(m, u32_ids, null, .none);
    if (out.ctx != null) api.free(out);
    ctx.cache.step = m.reqConst().pos;
    ctx.moe_seq_offset.* += u32_ids.len;
}

// ── Tests ──────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

test "hy4 macro: bufferFootprint prices 4*H*f32 streams via poolBytes and chunksWithin narrows under headroom" {
    const mib: u64 = 1 << 20;
    // H=4096, hc=4, f32 -> 64 KiB/tok raw stream; at W=4096 that's 256 MiB raw.
    const fp4k = bufferFootprint(4096, 4096, 4, 16);
    try testing.expect(fp4k.fixed >= 4096 * 4 * 4096 * 4);
    try testing.expect(fp4k.per_chunk >= fp4k.fixed + 4096 * (4096 * 4 + 4 * 4 + 16 * 8));

    // H=3072 (Hy4.1-Flash release), hc=4, f32 -> 48 KiB/tok raw stream; at W=4096 that's 192 MiB raw.
    const fp_rel = bufferFootprint(4096, 3072, 4, 16);
    try testing.expect(fp_rel.fixed >= 4096 * 4 * 3072 * 4);
    try testing.expect(fp_rel.per_chunk > fp_rel.fixed);

    // Disk Engram staging adds step * mods * cols * (head_dim + 8) per chunk.
    const fp_eng = bufferFootprintWithEngram(4096, 3072, 4, 16, 4, 16, 96);
    try testing.expectEqual(fp_rel.fixed, fp_eng.fixed);
    try testing.expectEqual(fp_rel.per_chunk + 4096 * 4 * 16 * (96 + 8), fp_eng.per_chunk);

    // chunksWithin narrows cleanly as headroom tightens and preserves MAX_CHUNKS when ceiling == 0.
    const ceil = 64 * 1024 * mib;
    const need4 = fp_rel.fixed + 4 * fp_rel.per_chunk;
    const need3 = fp_rel.fixed + 3 * fp_rel.per_chunk;
    try testing.expectEqual(@as(usize, 4), chunksWithin(HEADROOM_MARGIN + need4, ceil, fp_rel.fixed, fp_rel.per_chunk, MAX_CHUNKS));
    try testing.expectEqual(@as(usize, 3), chunksWithin(HEADROOM_MARGIN + need4 - 1, ceil, fp_rel.fixed, fp_rel.per_chunk, MAX_CHUNKS));
    try testing.expectEqual(@as(usize, 2), chunksWithin(HEADROOM_MARGIN + need3 - 1, ceil, fp_rel.fixed, fp_rel.per_chunk, MAX_CHUNKS));
    try testing.expectEqual(@as(usize, 1), chunksWithin(HEADROOM_MARGIN, ceil, fp_rel.fixed, fp_rel.per_chunk, MAX_CHUNKS));
    try testing.expectEqual(@as(usize, MAX_CHUNKS), chunksWithin(0, 0, fp_rel.fixed, fp_rel.per_chunk, MAX_CHUNKS));
}

test "hy4 macro: eligible and chunkMaxFor enforce streamed STQ, KV, vision, capture, env, and base_step guards" {
    const kv_quant = @import("../kv_quant.zig");
    const hy4_types = @import("hy4_forward_types.zig");
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const key: [*:0]const u8 = "SUSHI_HY4_MACRO_PREFILL";
    const saved = if (std.c.getenv(key)) |v| try testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved) |v| testing.allocator.free(v);
    defer _ = if (saved) |v| env.setenv(key, v, 1) else env.unsetenv(key);
    _ = env.unsetenv(key);

    const c = try hy4_config.parseText(hy4_config.release_config);
    var m: Model = .{
        .gpa = testing.allocator,
        .config = c,
        .s = .{ .ctx = null },
        .embed = none,
        .lm_head = none,
        .final_norm = none,
        .head_mix = .{ .fn_ = none, .base = none, .scale = none },
        .quant = .{ .expert = .{ .codebook = .pair1, .window = .w16 } },
    };
    const empty_lin: hy4_types.Lin = .{ .w = none, .stq = null };
    const empty_mix: hy4_types.Mix = .{ .fn_ = none, .base = none, .scale = none };
    for (m.layers[0..c.layers], 0..) |*L, li| {
        L.* = .{
            .attn = .{
                .q_a = empty_lin,
                .q_a_norm = none,
                .q_b = empty_lin,
                .kv_a = empty_lin,
                .kv_a_norm = none,
                .kv_b = none,
                .gate = empty_lin,
                .o = empty_lin,
                .post_norm = none,
                .sinks = none,
            },
            .geometry = std.mem.zeroes(hy4_types.AttnGeometry),
            .indexer = null,
            .mix_attn = empty_mix,
            .mix_ffn = empty_mix,
            .input_norm = none,
            .post_norm = none,
            .ffn = if (li < c.dense_layers)
                .{ .dense = .{ .sw = .{ .gate = empty_lin, .up = empty_lin, .down = empty_lin }, .post_norm = none } }
            else
                .{ .moe = .{
                    .router = .{ .weight = none, .bias = none },
                    .gate_up = none,
                    .down = none,
                    .lat_down = empty_lin,
                    .lat_up = empty_lin,
                    .shared = .{ .gate = empty_lin, .up = empty_lin, .down = empty_lin },
                    .combine = none,
                } },
            .engram = null,
        };
    }

    var dummy_gl: @typeInfo(@typeInfo(@TypeOf(@as(expert_stream.LayerState, undefined).grouped)).optional.child).pointer.child = undefined;
    var eng_layers: [max_layers]expert_stream.LayerState = undefined;
    for (eng_layers[0..c.layers]) |*el| {
        el.* = undefined;
        el.active = true;
        el.borrowed = false;
        el.aliased = false;
        el.grouped = &dummy_gl;
        el.resident_map = none;
    }
    var dummy_union: [expert_stream.quant.component_count]@typeInfo(@TypeOf(@as(expert_stream.Engine, undefined).grouped_union)).pointer.child = undefined;
    var eng: expert_stream.Engine = undefined;
    eng.plan = std.mem.zeroes(@TypeOf(eng.plan));
    eng.plan.resident = false;
    eng.geometry = std.mem.zeroes(@TypeOf(eng.geometry));
    eng.warm_cache_only = false;
    eng.grouped_union = &dummy_union;
    eng.layers = eng_layers[0..c.layers];

    const kv = kv_quant.KVQuantConfig.symI8();
    var plans: hy4_plan.Plans = .{ .gpa = testing.allocator, .reach = 16384, .kv = kv, .region_rows = 2048 };
    var sentinel_byte: u8 = 0;
    const sentinel_arr: Arr = .{ .ctx = @ptrCast(&sentinel_byte) };
    m.plans = &plans;
    m.ids_fixed = sentinel_arr;
    m.own.kv = kv;

    var xfm: Trunk = undefined;
    xfm.config = .{ .model_type = "hy_v4_flash" };
    xfm.arch_state = .{};
    xfm.imatrix = null;
    xfm.expert_stream = &eng;
    hy4_state.of(&xfm).model = &m;

    var cache: trunk_mod.KVCache = undefined;
    cache.config = kv;
    cache.step = 0;
    var offset: usize = 0;
    var ctx: ForwardCtx = .{
        .cache = &cache,
        .moe_seq_offset = &offset,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
    };

    // Baseline streamed STQ config is eligible and respects base_step/env guards.
    try testing.expect(eligible(&xfm, &ctx));
    try testing.expectEqual(@as(usize, 256), chunkMaxFor(&xfm, &ctx, 256)); // < 512 declines
    try testing.expectEqual(@as(usize, 1024), chunkMaxFor(&xfm, &ctx, 1024)); // != region_rows declines

    // Env opt-out disables eligibility immediately.
    _ = env.setenv(key, "0", 1);
    try testing.expect(!eligible(&xfm, &ctx));
    _ = env.unsetenv(key);
    try testing.expect(eligible(&xfm, &ctx));

    // Resident, warm_cache_only, vision, capture_hidden, verify, KV mismatch, ids_fixed==null all decline.
    eng.plan.resident = true;
    try testing.expect(!eligible(&xfm, &ctx));
    eng.plan.resident = false;

    eng.warm_cache_only = true;
    try testing.expect(!eligible(&xfm, &ctx));
    eng.warm_cache_only = false;

    eng.geometry.union_within_cache = true;
    try testing.expect(!eligible(&xfm, &ctx));
    eng.geometry.union_within_cache = false;

    ctx.vision_embeddings = sentinel_arr;
    try testing.expect(!eligible(&xfm, &ctx));
    ctx.vision_embeddings = null;

    var cap_h = none;
    ctx.capture_hidden = &cap_h;
    try testing.expect(!eligible(&xfm, &ctx));
    ctx.capture_hidden = null;

    cache.config = kv_quant.KVQuantConfig.dense;
    try testing.expect(!eligible(&xfm, &ctx));
    cache.config = kv;

    m.ids_fixed = null;
    try testing.expect(!eligible(&xfm, &ctx));
    m.ids_fixed = sentinel_arr;

    try testing.expect(eligible(&xfm, &ctx));
}

fn loadTinyStreamedForMacroTest(
    io: std.Io,
    gpa: std.mem.Allocator,
    fixture_dir: []const u8,
    w_out: *?trunk_mod.Weights,
) !?Trunk {
    const hy4_arch = @import("arch.zig");
    const hy4_load = @import("hy4_load.zig");
    const cfg_path = try std.fmt.allocPrint(gpa, "{s}/config.json", .{fixture_dir});
    defer gpa.free(cfg_path);
    const cfg_text = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(2 << 20)) catch return null;
    defer gpa.free(cfg_text);
    var parsed = std.json.parseFromSlice(std.json.Value, gpa, cfg_text, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const root_obj = parsed.value.object;
    const text_obj = if (root_obj.get("text_config")) |tc| (if (tc == .object) tc.object else root_obj) else root_obj;

    var cfg: @import("../model.zig").ModelConfig = .{
        .model_type = "hy_v4_flash",
        .expert_streaming = true,
        .expert_resident = false,
        .expert_layout = .trellis_k4,
        .expert_tile_order = .pair_major,
        .expert_source_dir = try gpa.dupe(u8, fixture_dir),
        .stream_mtp_head = false,
        .expert_ssd_budget_bytes = 1 << 20, // force non-resident streamed union
    };
    var cfg_owned = true;
    defer if (cfg_owned) cfg.deinit(gpa);
    hy4_arch.parseConfig(&cfg, root_obj, text_obj) catch return null;
    w_out.* = (try hy4_load.weights(io, gpa, fixture_dir, &cfg, false)) orelse return null;
    errdefer if (w_out.*) |*w| {
        w.deinit();
        w_out.* = null;
    };
    const xfm = hy4_arch.init(io, gpa, cfg, &(w_out.*.?), api.stream()) catch {
        if (w_out.*) |*w| {
            w.deinit();
            w_out.* = null;
        }
        return null;
    };
    cfg_owned = false;
    return xfm;
}

test "hy4 macro: live-GPU solo vs macro bit-exact parity, PlanMiss==0, late_pipelines==0, interior cp, DFly2.1 handover & unwind" {
    if (std.c.getenv("SUSHI_TEST_SLOTS")) |raw| {
        if (std.mem.eql(u8, std.mem.span(raw), "0")) return error.SkipZigTest;
    }

    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const hy4_arch = @import("arch.zig");
    const kv_quant = @import("../kv_quant.zig");
    const kv_cache = @import("../kv_cache.zig");

    const env_names = [_][*:0]const u8{ "HY4_STQ_TINY", "HY4_STQ_TINY_MIXED" };
    const sub_names = [_][]const u8{ "hy4-stq-tiny", "hy4-stq-tiny-mixed" };
    var has_fixture = false;
    for (env_names, sub_names) |ename, sname| {
        var owned_dir: ?[]u8 = null;
        defer if (owned_dir) |d| gpa.free(d);
        const fixture_dir: []const u8 = if (std.c.getenv(ename)) |p|
            std.mem.span(p)
        else if (std.c.getenv("SUSHI_MODELS_DIR")) |r| blk: {
            owned_dir = try std.fmt.allocPrint(gpa, "{s}/tiny-models/{s}", .{ std.mem.span(r), sname });
            break :blk owned_dir.?;
        } else continue;
        if (std.Io.Dir.cwd().access(io, fixture_dir, .{})) |_| {
            has_fixture = true;
            break;
        } else |_| {}
    }
    if (!has_fixture) return error.SkipZigTest;

    const s = api.stream();
    if (!api.isStream(s) or !api.streamIsGpu(s)) return error.SkipZigTest;

    var tested: usize = 0;

    for (env_names, sub_names) |ename, sname| {
        var owned_dir: ?[]u8 = null;
        defer if (owned_dir) |d| gpa.free(d);
        const fixture_dir: []const u8 = if (std.c.getenv(ename)) |p|
            std.mem.span(p)
        else if (std.c.getenv("SUSHI_MODELS_DIR")) |r| blk: {
            owned_dir = try std.fmt.allocPrint(gpa, "{s}/tiny-models/{s}", .{ std.mem.span(r), sname });
            break :blk owned_dir.?;
        } else continue;

        std.Io.Dir.cwd().access(io, fixture_dir, .{}) catch continue;
        var w_val: ?trunk_mod.Weights = null;
        defer if (w_val) |*w| w.deinit();
        var xfm_val = (try loadTinyStreamedForMacroTest(io, gpa, fixture_dir, &w_val)) orelse continue;
        defer xfm_val.config.deinit(gpa);
        defer hy4_arch.deinit(&xfm_val);
        const xfm = &xfm_val;
        const m = hy4_state.ofConst(xfm).model orelse continue;
        const eng = xfm.expert_stream orelse continue;
        if (eng.plan.resident or eng.grouped_union.len != expert_stream.quant.component_count) continue;

        const sub_w: usize = 64;
        const total: usize = sub_w * 3;
        const reach: usize = total + 16;
        const kv = kv_quant.KVQuantConfig.symI8();

        const p = try hy4_plan.record(m, gpa, reach, null, kv, null, 0);
        errdefer p.deinit(gpa);
        try hy4_plan.makeArena(m, p, sub_w);
        m.plans = p;
        defer {
            m.plans = null;
            p.deinit(gpa);
        }
        _ = try hy4_plan.makeWarmPipelines(m, gpa, sub_w, sub_w);

        var ids_i32: [total + 1]i32 = undefined;
        var ids_u32: [total + 1]u32 = undefined;
        for (0..total + 1) |i| {
            const tok: u32 = @intCast((i * 17 + 5) % m.config.vocab);
            ids_i32[i] = @intCast(tok);
            ids_u32[i] = tok;
        }

        const keep_was = m.keep_hidden;
        defer m.keep_hidden = keep_was;
        m.keep_hidden = true;

        // 1. Solo reference: 3 serial chunks + DFly2.1 handover (`last_hidden` + sparse `last_picks`) + readout.
        m.reset();
        m.req().kv = kv;
        try m.reserveFor(reach);
        for (0..3) |ci| {
            eng.beginForward();
            defer eng.finishForward(sub_w);
            const out = try hy4_plan.run(m, ids_u32[ci * sub_w ..][0..sub_w], null, .none);
            if (out.ctx != null) api.free(out);
        }
        try testing.expect(m.hasHandover(m.reqConst()));
        const solo_hidden = try api.copyOwned(m.reqConst().last_hidden.?);
        defer api.free(solo_hidden);
        const solo_logits = blk: {
            eng.beginForward();
            defer eng.finishForward(1);
            break :blk try hy4_plan.run(m, ids_u32[total .. total + 1], null, .last);
        };
        defer api.free(solo_logits);
        try api.evalAll(&.{ solo_hidden, solo_logits });
        const solo_hidden_f32 = try gpa.dupe(f32, try api.data(f32, solo_hidden));
        defer gpa.free(solo_hidden_f32);
        const solo_logits_f32 = try gpa.dupe(f32, try api.data(f32, solo_logits));
        defer gpa.free(solo_logits_f32);

        // 2. Macro prefill: 3x`sub_w` with interior checkpoint capture + PlanMiss == 0 / late_pipelines == 0.
        m.reset();
        m.req().kv = kv;
        try m.reserveFor(reach);
        var dummy_kv = try kv_cache.KVCache.init(gpa, 0);
        defer dummy_kv.deinit();
        dummy_kv.config = kv;
        var offset: usize = 0;
        var cap: trunk_mod.MacroCapture = .{
            .allocator = gpa,
            .want_hidden = false,
            .point_grid = sub_w,
            .base = 0,
        };
        defer cap.deinit();
        var ctx: ForwardCtx = .{
            .cache = &dummy_kv,
            .moe_seq_offset = &offset,
            .ssm_entries = null,
            .capture_hidden = null,
            .vision_embeddings = null,
            .macro_capture = &cap,
        };

        const pipes_before = api.engine.pipelinesMade().count;
        const macro_ret = try hy4_arch.forwardMacroPrefillIds(xfm, &ctx, ids_i32[0..total]);
        if (macro_ret.ctx != null) api.free(macro_ret);
        const pipes_after = api.engine.pipelinesMade().count;
        try testing.expectEqual(pipes_before, pipes_after);
        try testing.expectEqual(@as(usize, 2), cap.points.items.len);
        try testing.expectEqual(sub_w, cap.points.items[0].pos);
        try testing.expectEqual(sub_w * 2, cap.points.items[1].pos);
        // With `cap.to_ssd == false`, interior points are released immediately so `row_store` remains sole
        // for subsequent D97 arena forwards, while `req.live_points` holds the live RAM restore points.
        try testing.expect(cap.points.items[0].isReleased());
        try testing.expect(cap.points.items[1].isReleased());
        try testing.expectEqual(@as(usize, 2), m.reqConst().live_points.items.len);
        try testing.expectEqual(sub_w, m.reqConst().live_points.items[0].pos);
        try testing.expect(m.reqConst().live_points.items[0].hidden);
        try testing.expect(m.hasHandover(m.reqConst()));

        const lp0 = m.reqConst().live_points.items[0];
        const macro_hidden = try api.copyOwned(m.reqConst().last_hidden.?);
        defer api.free(macro_hidden);
        const macro_logits = blk: {
            eng.beginForward();
            defer eng.finishForward(1);
            break :blk try hy4_plan.run(m, ids_u32[total .. total + 1], null, .last);
        };
        defer api.free(macro_logits);
        try api.evalAll(&.{ macro_hidden, macro_logits });
        try testing.expectEqualSlices(f32, solo_hidden_f32, try api.data(f32, macro_hidden));
        try testing.expectEqualSlices(f32, solo_logits_f32, try api.data(f32, macro_logits));

        // 3. Interior checkpoint restore parity: rollback to interior live point 0 (`pos = sub_w`) and continue remaining chunks.
        try m.rollbackPoint(&lp0, total);
        try testing.expectEqual(sub_w, m.reqConst().pos);
        try testing.expect(m.reqConst().last_hidden != null);
        for (1..3) |ci| {
            eng.beginForward();
            defer eng.finishForward(sub_w);
            const out = try hy4_plan.run(m, ids_u32[ci * sub_w ..][0..sub_w], null, .none);
            if (out.ctx != null) api.free(out);
        }
        const restored_logits = blk: {
            eng.beginForward();
            defer eng.finishForward(1);
            break :blk try hy4_plan.run(m, ids_u32[total .. total + 1], null, .last);
        };
        defer api.free(restored_logits);
        try api.eval(restored_logits);
        try testing.expectEqualSlices(f32, solo_logits_f32, try api.data(f32, restored_logits));

        // 4. Error unwind: negative token ID fails cleanly and leaves zero dangling state/accumulators/ahead prefetch.
        m.reset();
        dummy_kv.step = 0;
        offset = 0;
        var bad_ids = ids_i32[0..total].*;
        bad_ids[sub_w + 3] = -1;
        try @import("../test_expect.zig").expectError(error.InvalidHy4Input, hy4_arch.forwardMacroPrefillIds(xfm, &ctx, &bad_ids));
        try testing.expectEqual(@as(usize, 0), m.reqConst().pos);
        try testing.expectEqual(@as(usize, 0), offset);
        try testing.expect(m.last_moe_acc == null);
        try testing.expect(m.engram_ahead == null);

        tested += 1;
    }
    if (tested == 0) return error.SkipZigTest;
}
