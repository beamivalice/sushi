//! Layer-major / wave-major grouped prefill for single-GPU streamed STQ Hy4.1-Flash loads:
//! `K` chunks of the load's wide prefill width pass each layer together, so each streamed MoE
//! layer's routed experts are streamed from SSD once per group (in-cache hits-first waves for
//! `union_within_cache`, or overlapped split-union fill when `grouped_union` is allocated) instead
//! of once per chunk.
//!
//! Lives in `HY4FLASH_UPPER_FILES` (`hy4flash.o`): delegates lower MoE helpers strictly through
//! `hy4_forward_call.zig` (`forward_exports.zig`) — never direct `@import("hy4_moe.zig")`.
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

/// Maximum routed experts supported by Hy4.1-Flash (`hy4_config.zig`).
pub const max_experts: usize = 1024;

var macro_logged: bool = false;

/// Minimum allowed trailing partial sub-chunk width so every macro sub-chunk takes the wide NAX MoE path.
pub fn minTail() usize {
    return @max(@as(usize, @intCast(fwd.joinedRowsMax())), trellis.kernels.DECODE_ROWS_MAX);
}

pub const Footprint = struct {
    fixed: u64,
    per_chunk: u64,
};

/// Exact Cooler pool-class byte footprint of Hy4.1-Flash's external split-union macro prefill rings:
/// - `fixed`: one spare `[W, hc_mult, dim] f32` ping-pong stream ring (`64 KiB/tok` for H=4096, `48 KiB/tok` for H=3072)
/// - `per_chunk`: stream `[W, hc_mult, dim] f32` + FFN input `x [W, dim] f32` + `post [W, hc_mult] f32` +
///   router `picks [W, top_k] u32` + `weights [W, top_k] f32` + optional disk Engram prefetch UMA staging
pub fn bufferFootprintWithEngram(base_step: usize, dim: u64, hc_mult: u64, top_k: u64, engram_mods: u64, engram_cols: u64, engram_row_bytes: u64) Footprint {
    const step: u64 = @intCast(base_step);
    const stream = macro_prefill.poolBytes(step *| hc_mult *| dim *| 4);
    const x_buf = macro_prefill.poolBytes(step *| dim *| 4);
    const post_buf = macro_prefill.poolBytes(step *| hc_mult *| 4);
    const picks_buf = macro_prefill.poolBytes(step *| top_k *| 4);
    const weights_buf = macro_prefill.poolBytes(step *| top_k *| 4);
    // Disk Engram prefetch holds row payload bytes (including inline scale) + u32 hash ids per module/col on UMA.
    const engram_staging = step *| engram_mods *| engram_cols *| (engram_row_bytes +| 8);
    return .{
        .fixed = stream,
        .per_chunk = stream +| x_buf +| post_buf +| picks_buf +| weights_buf +| engram_staging,
    };
}

/// Exact Cooler pool-class byte footprint of wave-major (`union_within_cache`) macro prefill rings:
/// adds one shared FP32 `[W, moe_inter]` accumulator spare (`fixed`) plus per-chunk FP32 `[W, moe_inter]`
/// routed accumulator and `[W, moe_inter]` latent projection ring (`per_chunk`).
pub fn bufferFootprintWave(
    base_step: usize,
    dim: u64,
    hc_mult: u64,
    moe_inter: u64,
    lat_elem_bytes: u64,
    top_k: u64,
    engram_mods: u64,
    engram_cols: u64,
    engram_row_bytes: u64,
) Footprint {
    const base = bufferFootprintWithEngram(base_step, dim, hc_mult, top_k, engram_mods, engram_cols, engram_row_bytes);
    const step: u64 = @intCast(base_step);
    const acc_buf = macro_prefill.poolBytes(step *| moe_inter *| 4);
    const lat_buf = macro_prefill.poolBytes(step *| moe_inter *| lat_elem_bytes);
    return .{
        .fixed = base.fixed +| acc_buf,
        .per_chunk = base.per_chunk +| acc_buf +| lat_buf,
    };
}

pub fn bufferFootprint(base_step: usize, dim: u64, hc_mult: u64, top_k: u64) Footprint {
    return bufferFootprintWithEngram(base_step, dim, hc_mult, top_k, 0, 0, 0);
}

/// Widest chunk count in `1..max_chunks` whose pool-rounded rings leave `HEADROOM_MARGIN` free in `avail`.
pub fn chunksWithin(avail: u64, ceiling: u64, fixed_bytes: u64, per_chunk_bytes: u64, max_chunks: usize) usize {
    return macro_math.chunksWithinCeiling(avail, ceiling, fixed_bytes, per_chunk_bytes, HEADROOM_MARGIN, max_chunks);
}

/// Scratch-backed hits-first multi-wave schedule for one rate-grouped MoE layer across `K` chunks.
pub const WavePlan = struct {
    n_waves: usize = 0,
    wave_of: [max_experts]u16 = @splat(std.math.maxInt(u16)),
    wave_experts: [max_experts]u16 = undefined,
    wave_offsets: [max_experts + 1]u16 = @splat(0),

    pub fn waveSlice(self: *const WavePlan, wi: usize) []const u16 {
        const lo: usize = self.wave_offsets[wi];
        const hi: usize = self.wave_offsets[wi + 1];
        return self.wave_experts[lo..hi];
    }
};

/// Partitions the union of routed experts across `K` chunks into the theoretical minimum number of
/// in-cache waves respecting every rate group's `pools.slotsOf(g)` capacity, placing cached hits
/// in Wave 0 (0 SSD reads / 0 evictions whenever pure-hit Wave 0 adds no extra wave).
pub fn planGroupedWaves(
    experts: usize,
    pools: expert_stream.Engine.LayerPools,
    cached_mask: []const bool,
    occurrences: []const u16,
    out: *WavePlan,
) !void {
    if (experts == 0 or experts > max_experts or cached_mask.len < experts) return error.Hy4ExpertLayout;
    var picked: [max_experts]bool = @splat(false);
    @memset(out.wave_of[0..experts], std.math.maxInt(u16));
    for (occurrences) |e| {
        if (e >= experts) return error.Hy4ExpertLayout;
        picked[e] = true;
    }

    var hits_buf: [max_experts]u16 = undefined;
    var misses_buf: [max_experts]u16 = undefined;
    var max_waves: usize = 0;

    const g_count = pools.groupCount();
    for (0..g_count) |g| {
        const base: usize = pools.groups.base[g];
        const g_len: usize = pools.groups.experts[g];
        const g_end: usize = @min(base + g_len, experts);
        var h_n: usize = 0;
        var m_n: usize = 0;
        for (base..g_end) |e| {
            if (!picked[e]) continue;
            if (cached_mask[e]) {
                hits_buf[h_n] = @intCast(e);
                h_n += 1;
            } else {
                misses_buf[m_n] = @intCast(e);
                m_n += 1;
            }
        }
        const total = h_n + m_n;
        if (total == 0) continue;
        const cap: usize = pools.slotsOf(g);
        if (cap == 0) return error.Hy4ExpertLayout;
        const min_waves = (total + cap - 1) / cap;
        const hit_waves = if (h_n > 0) (h_n + cap - 1) / cap else 0;
        const miss_waves = if (m_n > 0) (m_n + cap - 1) / cap else 0;
        if (h_n > 0 and hit_waves + miss_waves == min_waves) {
            for (0..h_n) |i| out.wave_of[hits_buf[i]] = @intCast(i / cap);
            for (0..m_n) |j| out.wave_of[misses_buf[j]] = @intCast(hit_waves + (j / cap));
        } else {
            for (0..h_n) |i| out.wave_of[hits_buf[i]] = @intCast(i / cap);
            for (0..m_n) |j| out.wave_of[misses_buf[j]] = @intCast((h_n + j) / cap);
        }
        max_waves = @max(max_waves, min_waves);
    }

    out.n_waves = max_waves;
    if (max_waves == 0) {
        out.wave_offsets[0] = 0;
        return;
    }

    var counts: [max_experts]u16 = @splat(0);
    for (0..experts) |e| {
        if (!picked[e]) continue;
        const wi = out.wave_of[e];
        if (wi >= max_waves) return error.Hy4ExpertLayout;
        counts[wi] += 1;
    }
    var sum: u16 = 0;
    for (0..max_waves) |wi| {
        out.wave_offsets[wi] = sum;
        sum += counts[wi];
    }
    out.wave_offsets[max_waves] = sum;

    var cursor: [max_experts]u16 = undefined;
    @memcpy(cursor[0..max_waves], out.wave_offsets[0..max_waves]);
    for (0..experts) |e| {
        if (!picked[e]) continue;
        const wi = out.wave_of[e];
        out.wave_experts[cursor[wi]] = @intCast(e);
        cursor[wi] += 1;
    }
}

fn fillCachedMask(gl: *const expert_stream.GroupedLayer, experts: usize, out: []bool) void {
    @memset(out[0..experts], false);
    const count = @min(@as(usize, gl.groups.count), gl.caches_made);
    for (0..count) |g| {
        const base: usize = gl.groups.base[g];
        const g_experts: usize = gl.groups.experts[g];
        const cache = &gl.caches[g];
        const limit = @min(g_experts, cache.expert_to_slot.len);
        for (0..limit) |local| {
            const global = base + local;
            if (global >= experts) break;
            const slot = cache.expert_to_slot[local];
            if (slot >= 0 and @as(usize, @intCast(slot)) < cache.ready.len and cache.ready[@intCast(slot)]) {
                out[global] = true;
            }
        }
    }
}

fn layerIsStreamedMoe(m: *const Model, eng: *const expert_stream.Engine, li: usize) bool {
    if (li < m.config.dense_layers or m.layers[li].ffn != .moe) return false;
    if (m.stq_experts[li] != null) return false;
    if (eng.residentRoute(@intCast(li)) != null) return false;
    return true;
}

fn uniformLatentDtype(m: *const Model, eng: *const expert_stream.Engine) ?api.Dtype {
    var dt: ?api.Dtype = null;
    for (m.config.dense_layers..m.config.layers) |li| {
        if (!layerIsStreamedMoe(m, eng, li)) continue;
        const d: api.Dtype = if (m.layers[li].ffn.moe.lat_down.stq != null) .bfloat16 else .float32;
        if (dt) |prev| {
            if (prev != d) return null;
        } else {
            dt = d;
        }
    }
    return dt;
}

/// True when single-GPU streamed STQ Hy4.1-Flash can execute layer/wave-major grouped prefill safely.
pub fn eligible(xfm: *const Trunk, ctx: *const ForwardCtx) bool {
    if (!macro_math.envEnabled("SUSHI_HY4_MACRO_PREFILL", true)) return false;
    if (tp.on() or plan.current().mode != .off or api.engine.dryOn()) return false;
    const eng = xfm.expert_stream orelse return false;
    if (eng.plan.resident or eng.geometry.drop != null or eng.warm_cache_only) return false;
    const use_wave = eng.geometry.union_within_cache;
    const use_split_union = !use_wave and eng.grouped_union.len == expert_stream.quant.component_count;
    if (!use_wave and !use_split_union) return false;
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
    if (c.layers == 0 or c.layers <= c.dense_layers or c.dim == 0 or c.hc_mult == 0 or c.top_k == 0 or c.experts == 0 or c.experts > max_experts or c.moe_inter == 0) return false;
    var streamed_moe_layers: usize = 0;
    for (c.dense_layers..c.layers) |li| {
        if (!layerIsStreamedMoe(m, eng, li)) continue;
        if (li >= eng.layers.len) return false;
        const ls = &eng.layers[li];
        if (!ls.active or ls.borrowed or ls.aliased or ls.grouped == null) return false;
        if (use_wave) {
            const gl = ls.grouped.?;
            if (gl.groups.count == 0) return false;
            for (0..gl.groups.count) |g| {
                if (gl.groups.keptOf(g) > 0 and gl.slots[g] == 0) return false;
            }
        }
        streamed_moe_layers += 1;
    }
    if (streamed_moe_layers == 0) return false;
    if (use_wave and uniformLatentDtype(m, eng) == null) return false;
    return true;
}

/// Returns the widened macro prefill chunk ceiling for `xfm`, or `base_step` when ineligible.
pub fn chunkMaxFor(xfm: *const Trunk, ctx: *const ForwardCtx, base_step: usize) usize {
    if (base_step < 512 or base_step <= minTail() or !eligible(xfm, ctx)) return base_step;
    const m = hy4_state.ofConst(xfm).model.?;
    const eng = xfm.expert_stream.?;
    const p = m.plans.?;
    if (p.region_rows != base_step or @as(usize, @intCast(Model.ids_rows)) < base_step) return base_step;
    const max_rows = macro_math.envMaxRows("SUSHI_HY4_MACRO_MAX_ROWS", base_step * MAX_CHUNKS, base_step, base_step * MAX_CHUNKS);
    const cap_k = @min(MAX_CHUNKS, max_rows / base_step);
    if (cap_k < 2) return base_step;
    const c = &m.config;
    var has_disk_engram = false;
    var e_row_bytes: u64 = 0;
    for (m.engram_store) |*es| if (es.disk) |d| {
        has_disk_engram = true;
        e_row_bytes = @max(e_row_bytes, @as(u64, d.w_row) +| @as(u64, d.sdim));
    };
    if (e_row_bytes == 0) e_row_bytes = c.engram.rowBytes();
    const e_mods: u64 = if (has_disk_engram) if (m.hash) |h| h.n_layers else 0 else 0;
    const e_cols: u64 = if (has_disk_engram) if (m.hash) |h| h.cols() else 0 else 0;
    const fp = if (eng.geometry.union_within_cache) blk: {
        const lat_dt = uniformLatentDtype(m, eng) orelse return base_step;
        const lat_eb: u64 = if (lat_dt == .bfloat16) 2 else 4;
        break :blk bufferFootprintWave(base_step, c.dim, c.hc_mult, c.moe_inter, lat_eb, c.top_k, e_mods, e_cols, e_row_bytes);
    } else bufferFootprintWithEngram(base_step, c.dim, c.hc_mult, c.top_k, e_mods, e_cols, e_row_bytes);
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
    lat: RingBuf = .{},
    acc: RingBuf = .{},
    acc_has: bool = false,
    engram_rows: ?Model.EngramRows = null,
    point_slot: ?usize = null,

    fn deinit(self: *Chunk, gpa: std.mem.Allocator) void {
        inline for (.{ &self.h, &self.post, &self.x, &self.picks, &self.weights, &self.lat, &self.acc }) |slot| slot.deinit();
        self.acc_has = false;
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

    pub const PrepMode = enum { none, split_union, wave_single, wave_accumulated };

    pub const LayerPrep = struct {
        mode: PrepMode = .none,
        prepared: ?expert_stream.Prepared = null,
        engine: ?*expert_stream.Engine = null,
        s: api.Stream = .{ .ctx = null },
        sync_on_deinit: bool = false,

        pub fn deinit(self: *LayerPrep) void {
            if (self.prepared) |*p| {
                if (self.sync_on_deinit and self.s.ctx != null) api.synchronize(self.s) catch {};
                p.deinit();
                self.prepared = null;
                if (self.engine) |eng| if (eng.pendingReaders() > 0) eng.drainPendingReaders();
            }
            self.mode = .none;
            self.sync_on_deinit = false;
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
        moe_inter: c_int,
        top_k: usize,
        n: usize,
        use_split_union: bool,
        lat_dt: api.Dtype = .bfloat16,
        ids_u32: []u32 = &.{},
        saved_ahead: []const i32 = &.{},
        chunks: [MAX_CHUNKS]Chunk = @splat(.{}),
        spare: RingBuf = .{},
        acc_spare: RingBuf = .{},
        occurrences: []u16 = &.{},
        slots: []u32 = &.{},
        mask_buf: []f32 = &.{},
        wave_plan: WavePlan = .{},
        expert_to_slot: [max_experts]u32 = @splat(0),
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
        const moe_inter: c_int = @intCast(c.moe_inter);
        const top_k: usize = @intCast(c.top_k);
        const base_pos = req_.pos;
        const use_split_union = !engine.geometry.union_within_cache and engine.grouped_union.len == expert_stream.quant.component_count;
        const lat_dt: api.Dtype = if (use_split_union) .bfloat16 else (uniformLatentDtype(m, engine) orelse return error.Hy4ExpertLayout);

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
            .moe_inter = moe_inter,
            .top_k = top_k,
            .n = spans.len,
            .use_split_union = use_split_union,
            .lat_dt = lat_dt,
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
            const lat_elems: usize = width * @as(usize, @intCast(moe_inter));
            st.spare = try RingBuf.alloc(stream_elems, .float32, s);
            if (!use_split_union) {
                st.acc_spare = try RingBuf.alloc(lat_elems, .float32, s);
            }
            for (spans, 0..) |sp, k| {
                const rows = sp.len;
                st.chunks[k].off = sp.off;
                st.chunks[k].rows = @intCast(rows);
                st.chunks[k].h = try RingBuf.alloc(stream_elems, .float32, s);
                st.chunks[k].post = try RingBuf.alloc(rows * @as(usize, @intCast(hc)), .float32, s);
                st.chunks[k].x = try RingBuf.alloc(rows * @as(usize, @intCast(dim)), .float32, s);
                st.chunks[k].picks = try RingBuf.alloc(rows * top_k, .uint32, s);
                st.chunks[k].weights = try RingBuf.alloc(rows * top_k, .float32, s);
                if (!use_split_union) {
                    st.chunks[k].lat = try RingBuf.alloc(rows * @as(usize, @intCast(moe_inter)), lat_dt, s);
                    st.chunks[k].acc = try RingBuf.alloc(lat_elems, .float32, s);
                }
            }
        }

        st.occurrences = try gpa.alloc(u16, ids.len * top_k);
        st.slots = try gpa.alloc(u32, width * top_k);
        if (!use_split_union) {
            st.mask_buf = try gpa.alloc(f32, width * top_k);
        }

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
        if (st.mask_buf.len > 0) {
            gpa.free(st.mask_buf);
            st.mask_buf = &.{};
        }
        if (st.slots.len > 0) {
            gpa.free(st.slots);
            st.slots = &.{};
        }
        if (st.occurrences.len > 0) {
            gpa.free(st.occurrences);
            st.occurrences = &.{};
        }
        for (st.chunks[0..st.n]) |*ch| ch.deinit(gpa);
        st.acc_spare.deinit();
        st.spare.deinit();
        const n_ids = st.ids_u32.len;
        if (st.began_forward) {
            if (!st.committed and st.engine.pendingReaders() > 0) {
                api.synchronize(st.m.s) catch {};
                st.engine.drainPendingReaders();
            }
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
            st.ctx.cache.step = 0;
            st.p.host.releaseAliasLease() catch {};
        }
        _ = api.engine.setPassPhase(st.prev_pass_phase);
    }

    pub fn layerCount(st: *const GroupState) usize {
        return st.m.config.layers;
    }

    pub fn beginLayer(st: *GroupState, li: usize) !void {
        if (!st.use_split_union or !layerIsStreamedMoe(st.m, st.engine, li)) return;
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
                // Streamed STQ MoE layer: Phase-A routing (+ `expertLatent` for wave-major mode).
                const want_lat = !st.use_split_union;
                var split = try hy4_moe.moeFrontSplit(m.moeCtx(), li, front.x, want_lat);
                defer split.deinit();
                var kept: [6]Arr = @splat(none);
                defer macro_prefill.freeArrays(&kept);
                kept[0] = try st.spare.store(front.mid, s);
                kept[1] = try ch.post.store(front.post, s);
                kept[2] = try ch.x.store(front.x, s);
                kept[3] = try ch.picks.store(split.picks, s);
                kept[4] = try ch.weights.store(split.weights, s);
                if (want_lat) kept[5] = try ch.lat.store(split.lat, s);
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
        if (st.use_split_union) {
            st.split_active = false;
            const prepared = try st.engine.finishPrefillSplit(st.occurrences);
            return .{
                .mode = .split_union,
                .prepared = prepared,
                .engine = st.engine,
                .s = st.m.s,
                .sync_on_deinit = true,
            };
        }

        const m = st.m;
        const s = m.s;
        const gl = st.engine.layers[li].grouped orelse return error.Hy4ExpertLayout;
        const pools = st.engine.layerPools(@intCast(li));
        // Quiesce any background prefetcher job mutating layer `li`'s caches before snapshotting residency.
        st.engine.prefetchDetachForEncode(@intCast(li));
        var cached_mask: [max_experts]bool = undefined;
        fillCachedMask(gl, m.config.experts, &cached_mask);
        try planGroupedWaves(m.config.experts, pools, cached_mask[0..m.config.experts], st.occurrences, &st.wave_plan);
        if (st.wave_plan.n_waves == 0) return error.Hy4ExpertLayout;

        if (st.engine.pendingReaders() > 0) {
            try api.synchronize(s);
            st.engine.drainPendingReaders();
        }

        // Single-wave fast path: all unique experts across all K chunks fit in cache simultaneously.
        if (st.wave_plan.n_waves == 1) {
            const wave0 = st.wave_plan.waveSlice(0);
            var prepared = try st.engine.prepareHost(@intCast(li), wave0);
            errdefer {
                prepared.deinit();
                if (st.engine.pendingReaders() > 0) st.engine.drainPendingReaders();
            }
            if (prepared.remapped.len < wave0.len) return error.Hy4ExpertLayout;
            for (wave0, prepared.remapped[0..wave0.len]) |e, slot| st.expert_to_slot[e] = slot;
            return .{
                .mode = .wave_single,
                .prepared = prepared,
                .engine = st.engine,
                .s = s,
                .sync_on_deinit = true,
            };
        }

        // Multi-wave in-cache path: stream each wave's experts into `layer.slabs` ONCE and execute all
        // K chunks for that wave, retiring every chunk's GPU readers via `api.eval` before the next
        // wave can evict any resident slot.
        for (st.chunks[0..st.n]) |*ch| ch.acc_has = false;
        const mctx = m.moeCtx();
        for (0..st.wave_plan.n_waves) |wi| {
            const wave_ex = st.wave_plan.waveSlice(wi);
            if (wave_ex.len == 0) continue;
            if (st.engine.pendingReaders() > 0) st.engine.drainPendingReaders();
            var prepared = try st.engine.prepareHost(@intCast(li), wave_ex);
            var wave_done = false;
            defer {
                if (!wave_done) api.synchronize(s) catch {};
                prepared.deinit();
                if (st.engine.pendingReaders() > 0) st.engine.drainPendingReaders();
            }
            const rb = prepared.ragged orelse return error.Hy4ExpertLayout;
            if (prepared.remapped.len < wave_ex.len) return error.Hy4ExpertLayout;
            for (wave_ex, prepared.remapped[0..wave_ex.len]) |e, slot| st.expert_to_slot[e] = slot;
            const fallback_slot = prepared.remapped[0];

            for (st.chunks[0..st.n]) |*ch| {
                const count = @as(usize, @intCast(ch.rows)) * st.top_k;
                const skip_slot: u32 = if (@as(usize, @intCast(ch.rows)) > trellis.kernels.DECODE_ROWS_MAX)
                    @intCast(rb.experts)
                else
                    fallback_slot;
                const chunk_occ = st.occurrences[ch.off * st.top_k ..][0..count];
                var active: usize = 0;
                for (chunk_occ, st.slots[0..count], st.mask_buf[0..count]) |e, *sl, *mv| {
                    if (st.wave_plan.wave_of[e] == wi) {
                        sl.* = st.expert_to_slot[e];
                        mv.* = 1.0;
                        active += 1;
                    } else {
                        sl.* = skip_slot;
                        mv.* = 0.0;
                    }
                }
                if (active == 0) continue;

                var swapped = false;
                var wide_guard = try st.p.host.beginWideBand(plan.region.wide_band_limit);
                defer wide_guard.deinit();
                {
                    const gscope = try GemmScope.begin();
                    defer gscope.end();
                    const lat = try ch.lat.view(&.{ ch.rows, st.moe_inter }, s);
                    defer api.free(lat);
                    const weights = try ch.weights.view(&.{ ch.rows, @intCast(st.top_k) }, s);
                    defer api.free(weights);
                    const slots_arr = try api.newData(st.slots.ptr, &.{ ch.rows, @intCast(st.top_k) }, .uint32);
                    defer api.free(slots_arr);
                    const mask_arr = if (active == count) none else try api.newData(st.mask_buf.ptr, &.{ ch.rows, @intCast(st.top_k) }, .float32);
                    defer if (mask_arr.ctx != null) api.free(mask_arr);

                    const part = try hy4_moe.moeWavePart(mctx, li, lat, slots_arr, weights, mask_arr, rb);
                    defer api.free(part);
                    if (!ch.acc_has) {
                        const kept = try ch.acc.store(part, s);
                        defer api.free(kept);
                        try api.eval(kept);
                        ch.acc_has = true;
                    } else {
                        const prev = try ch.acc.view(&.{ ch.rows, st.moe_inter }, s);
                        defer api.free(prev);
                        var o: Ops = .{ .s = s };
                        defer o.deinit();
                        const val = try o.binary(.add, prev, part);
                        const kept = try st.acc_spare.store(val, s);
                        defer api.free(kept);
                        try api.eval(kept);
                        swapped = true;
                    }
                }
                try wide_guard.finish();
                if (swapped) ch.acc.swap(&st.acc_spare);
            }
            wave_done = true;
        }
        return .{ .mode = .wave_accumulated };
    }

    pub fn postExperts(st: *GroupState, li: usize, k: usize, span: ChunkSpan, prep: *LayerPrep) !void {
        if (prep.mode == .none) return;
        const m = st.m;
        const s = m.s;
        const ch = &st.chunks[k];
        const count = span.len * st.top_k;

        switch (prep.mode) {
            .none => return,
            .split_union => {
                const prepared = &(prep.prepared orelse return);
                const rb = prepared.ragged orelse return error.Hy4ExpertLayout;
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
                if (k + 1 == st.n) prep.sync_on_deinit = false;
            },
            .wave_single => {
                const prepared = &(prep.prepared orelse return);
                const rb = prepared.ragged orelse return error.Hy4ExpertLayout;
                for (st.slots[0..count], st.occurrences[span.off * st.top_k ..][0..count]) |*dst, e| dst.* = st.expert_to_slot[e];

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
                    const lat = try ch.lat.view(&.{ ch.rows, st.moe_inter }, s);
                    defer api.free(lat);
                    const weights = try ch.weights.view(&.{ ch.rows, @intCast(st.top_k) }, s);
                    defer api.free(weights);
                    const slots_arr = try api.newData(st.slots.ptr, &.{ ch.rows, @intCast(st.top_k) }, .uint32);
                    defer api.free(slots_arr);

                    const acc = try hy4_moe.moeWavePart(m.moeCtx(), li, lat, slots_arr, weights, none, rb);
                    defer api.free(acc);
                    const fy = try hy4_moe.moeWaveFinish(m.moeCtx(), li, x, acc);
                    defer api.free(fy);
                    const next_h = try m.layerBack(.{ .mid = mid, .post = post, .x = x }, fy);
                    defer api.free(next_h);
                    const kept = try st.spare.store(next_h, s);
                    defer api.free(kept);
                    try api.eval(kept);
                }
                try wide_guard.finish();
                ch.h.swap(&st.spare);
                if (k + 1 == st.n) prep.sync_on_deinit = false;
            },
            .wave_accumulated => {
                if (!ch.acc_has) return error.Hy4ExpertLayout;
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
                    const acc = try ch.acc.view(&.{ ch.rows, st.moe_inter }, s);
                    defer api.free(acc);

                    const fy = try hy4_moe.moeWaveFinish(m.moeCtx(), li, x, acc);
                    defer api.free(fy);
                    const next_h = try m.layerBack(.{ .mid = mid, .post = post, .x = x }, fy);
                    defer api.free(next_h);
                    const kept = try st.spare.store(next_h, s);
                    defer api.free(kept);
                    try api.eval(kept);
                }
                try wide_guard.finish();
                ch.h.swap(&st.spare);
            },
        }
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

        // Finalize interior checkpoints: install live RAM points (including `point_hidden`) and pack `SSMCheckpoint`s.
        // Mirror `prefix_controller.captureCheckpoint`: only keep zero-copy `row_store` views on `cap.points` when
        // `cap.to_ssd` and `ip.pos >= MIN_PERSIST_TOKENS` (so `prefill_job`'s `write_through_hook` consumes & releases
        // them before the next chunk); otherwise emit a released checkpoint so `row_store` stays sole under D97.
        if (st.n_interior > 0) {
            const saved_points = if (capture) |cap| cap.points.items.len else 0;
            errdefer if (capture) |cap| {
                for (cap.points.items[saved_points..]) |*cp| cp.deinit(cap.allocator);
                cap.points.shrinkRetainingCapacity(saved_points);
            };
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
        st.committed = true;
    }
};

const Driver = macro_prefill.MacroPrefill(Hy4Hooks);

/// Executes `ids` (multiple wide sub-chunks) through Hy4.1-Flash's layer/wave-major grouped prefill.
/// Caller (`arch.forwardMacroPrefillIds`) must have entered `m.enterForward`, checked step/reset,
/// and reserved `m.reserveFor(reserve_goal)`.
pub fn forward(xfm: *Trunk, ctx: *ForwardCtx, ids: []const i32) !void {
    const m = hy4_state.ofConst(xfm).model orelse return error.Hy4ModelMissing;
    const p = m.plans orelse return error.Hy4ModelMissing;
    const width: usize = p.region_rows;
    if (width == 0 or width <= minTail() or ids.len <= width) return error.TensorShape;
    const saved_points_len = if (ctx.macro_capture) |cap| cap.points.items.len else 0;
    errdefer {
        if (ctx.macro_capture) |cap| {
            for (cap.points.items[saved_points_len..]) |*cp| cp.deinit(cap.allocator);
            cap.points.shrinkRetainingCapacity(saved_points_len);
        }
        m.dropAhead();
        m.reset();
        ctx.cache.step = 0;
        ctx.moe_seq_offset.* = 0;
    }
    // Guard against any trailing sub-chunk `<= minTail()` falling below the wide NAX MoE path.
    const rem = ids.len % width;
    if (rem > 0 and rem <= minTail()) {
        const main_len = ids.len - rem;
        const saved_ahead = ctx.ahead_ids;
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

test "hy4 macro: bufferFootprint prices streams/wave rings via poolBytes and chunksWithin narrows under headroom" {
    const mib: u64 = 1 << 20;
    // H=4096, hc=4, f32 -> 64 KiB/tok raw stream; at W=4096 that's 256 MiB raw.
    const fp4k = bufferFootprint(4096, 4096, 4, 16);
    try testing.expect(fp4k.fixed >= 4096 * 4 * 4096 * 4);
    try testing.expect(fp4k.per_chunk >= fp4k.fixed + 4096 * (4096 * 4 + 4 * 4 + 16 * 8));

    // H=3072 (Hy4.1-Flash release), hc=4, f32 -> 48 KiB/tok raw stream; at W=4096 that's 192 MiB raw.
    const fp_rel = bufferFootprint(4096, 3072, 4, 16);
    try testing.expect(fp_rel.fixed >= 4096 * 4 * 3072 * 4);
    try testing.expect(fp_rel.per_chunk > fp_rel.fixed);

    // Wave-major footprint adds shared acc_spare (fixed) + per-chunk acc + lat rings.
    const fp_wave = bufferFootprintWave(4096, 3072, 4, 1536, 2, 16, 0, 0, 0);
    try testing.expectEqual(fp_rel.fixed + macro_prefill.poolBytes(4096 * 1536 * 4), fp_wave.fixed);
    try testing.expectEqual(fp_rel.per_chunk + macro_prefill.poolBytes(4096 * 1536 * 4) + macro_prefill.poolBytes(4096 * 1536 * 2), fp_wave.per_chunk);

    // Disk Engram staging adds step * mods * cols * (row_bytes + 8) per chunk.
    const fp_eng = bufferFootprintWithEngram(4096, 3072, 4, 16, 4, 16, 98);
    try testing.expectEqual(fp_rel.fixed, fp_eng.fixed);
    try testing.expectEqual(fp_rel.per_chunk + 4096 * 4 * 16 * (98 + 8), fp_eng.per_chunk);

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

test "hy4 macro: planGroupedWaves schedules hits-first pure Wave 0, respects per-group slots, and minimizes waves" {
    var pools: expert_stream.Engine.LayerPools = .{};
    pools.groups.count = 4;
    // 4 rate groups of 128 experts each (= 512 total), 104 slots/group (= 416 cached, --weight-budget-gb 64 regime).
    for (0..4) |g| {
        pools.groups.base[g] = @intCast(g * 128);
        pools.groups.experts[g] = 128;
        pools.slots[g] = 104;
    }

    var cached: [512]bool = @splat(false);
    // Mark first 100 experts in each group as cached hits, remaining 28 as misses.
    for (0..4) |g| {
        for (0..100) |off| cached[g * 128 + off] = true;
    }
    // Union of K chunks picks all 512 experts (with duplicates across chunks).
    var occ: [1024]u16 = undefined;
    for (0..1024) |i| occ[i] = @intCast(i % 512);

    var wp: WavePlan = .{};
    try planGroupedWaves(512, pools, &cached, &occ, &wp);
    try testing.expectEqual(@as(usize, 2), wp.n_waves);
    // Wave 0 = all 400 pure hits (ZERO misses -> 0 SSD reads, 0 evictions); Wave 1 = all 112 misses.
    try testing.expectEqual(@as(usize, 400), wp.waveSlice(0).len);
    try testing.expectEqual(@as(usize, 112), wp.waveSlice(1).len);
    for (wp.waveSlice(0)) |e| try testing.expect(cached[e]);
    for (wp.waveSlice(1)) |e| try testing.expect(!cached[e]);

    // Tight capacity where keeping Wave 0 pure-hits would add an extra wave (cap=60, H=40, M=80 -> min_waves=2).
    var tight: expert_stream.Engine.LayerPools = .{};
    tight.groups.count = 1;
    tight.groups.base[0] = 0;
    tight.groups.experts[0] = 120;
    tight.slots[0] = 60;
    var cached_tight: [120]bool = @splat(false);
    for (0..40) |i| cached_tight[i] = true;
    var occ_tight: [120]u16 = undefined;
    for (0..120) |i| occ_tight[i] = @intCast(i);
    try planGroupedWaves(120, tight, &cached_tight, &occ_tight, &wp);
    try testing.expectEqual(@as(usize, 2), wp.n_waves);
    try testing.expectEqual(@as(usize, 60), wp.waveSlice(0).len);
    try testing.expectEqual(@as(usize, 60), wp.waveSlice(1).len);
    // Every cached hit stays in Wave 0 (never evicted before Wave 0 runs!).
    for (0..40) |e| try testing.expectEqual(@as(u16, 0), wp.wave_of[e]);

    // Single-wave fit when total unique experts per group <= cap.
    try planGroupedWaves(120, tight, &cached_tight, occ_tight[0..55], &wp);
    try testing.expectEqual(@as(usize, 1), wp.n_waves);
    try testing.expectEqual(@as(usize, 55), wp.waveSlice(0).len);

    // Asymmetric mixed-rate groups (e.g. hy4-stq-tiny-mixed: 2 groups of 4, caps 2 and 1 -> min_waves=4).
    var mixed: expert_stream.Engine.LayerPools = .{};
    mixed.groups.count = 2;
    mixed.groups.base[0] = 0;
    mixed.groups.experts[0] = 4;
    mixed.slots[0] = 2;
    mixed.groups.base[1] = 4;
    mixed.groups.experts[1] = 4;
    mixed.slots[1] = 1;
    var cached_mixed: [8]bool = .{ true, false, true, false, false, true, false, false };
    const occ_mixed = [_]u16{ 0, 1, 2, 3, 4, 5, 6, 7, 5, 2, 0 };
    try planGroupedWaves(8, mixed, &cached_mixed, &occ_mixed, &wp);
    try testing.expectEqual(@as(usize, 4), wp.n_waves);
    // Every cached hit stays in Wave 0; every wave respects both group caps (<=2 in g0, <=1 in g1).
    try testing.expectEqual(@as(u16, 0), wp.wave_of[0]);
    try testing.expectEqual(@as(u16, 0), wp.wave_of[2]);
    try testing.expectEqual(@as(u16, 0), wp.wave_of[5]);
    var seen_total: usize = 0;
    for (0..wp.n_waves) |wi| {
        var g0: usize = 0;
        var g1: usize = 0;
        for (wp.waveSlice(wi)) |e| {
            if (e < 4) g0 += 1 else g1 += 1;
            seen_total += 1;
        }
        try testing.expect(g0 <= 2);
        try testing.expect(g1 <= 1);
    }
    try testing.expectEqual(@as(usize, 8), seen_total);
}

test "hy4 macro: eligible and chunkMaxFor support union_within_cache wave-major and enforce all guards" {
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

    var dummy_gl: expert_stream.GroupedLayer = undefined;
    dummy_gl.groups = .{};
    dummy_gl.groups.count = 4;
    for (0..4) |g| {
        dummy_gl.groups.base[g] = @intCast(g * 128);
        dummy_gl.groups.experts[g] = 128;
        dummy_gl.slots[g] = 104;
    }
    var eng_layers: [max_layers]expert_stream.LayerState = undefined;
    for (eng_layers[0..c.layers]) |*el| {
        el.* = undefined;
        el.active = true;
        el.borrowed = false;
        el.aliased = false;
        el.grouped = &dummy_gl;
        el.resident_map = none;
    }
    var eng: expert_stream.Engine = undefined;
    eng.plan = std.mem.zeroes(@TypeOf(eng.plan));
    eng.plan.resident = false;
    eng.geometry = std.mem.zeroes(@TypeOf(eng.geometry));
    eng.geometry.union_within_cache = true;
    eng.warm_cache_only = false;
    eng.grouped_union = &.{};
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

    // Real Hy4.1-Flash config (`union_within_cache = true`, `grouped_union.len == 0`) is eligible!
    try testing.expect(eligible(&xfm, &ctx));
    try testing.expectEqual(@as(usize, 256), chunkMaxFor(&xfm, &ctx, 256)); // < 512 declines
    try testing.expectEqual(@as(usize, 1024), chunkMaxFor(&xfm, &ctx, 1024)); // != region_rows declines

    // Disabling `union_within_cache` without `grouped_union` declines cleanly.
    eng.geometry.union_within_cache = false;
    try testing.expect(!eligible(&xfm, &ctx));
    eng.geometry.union_within_cache = true;

    // Zero slots in a non-empty rate group declines cleanly.
    dummy_gl.slots[2] = 0;
    try testing.expect(!eligible(&xfm, &ctx));
    dummy_gl.slots[2] = 104;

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

fn loadTinyStreamedWithBudget(
    io: std.Io,
    gpa: std.mem.Allocator,
    fixture_dir: []const u8,
    root_obj: std.json.ObjectMap,
    text_obj: std.json.ObjectMap,
    cache_bytes: u64,
    w_out: *?trunk_mod.Weights,
) !Trunk {
    const hy4_arch = @import("arch.zig");
    const hy4_load = @import("hy4_load.zig");
    var cfg: @import("../model.zig").ModelConfig = .{
        .model_type = "hy_v4_flash",
        .expert_streaming = true,
        .expert_resident = false,
        .expert_cache_bytes = cache_bytes,
        .expert_source_dir = try gpa.dupe(u8, fixture_dir),
        .stream_mtp_head = false,
    };
    var cfg_owned = true;
    defer if (cfg_owned) cfg.deinit(gpa);
    try hy4_arch.parseConfig(&cfg, root_obj, text_obj);
    const own = hy4_config.ofPtr(&cfg) orelse return error.Hy4ConfigMissing;
    cfg.num_hidden_layers = own.layers;
    cfg.hidden_size = own.dim;
    cfg.vocab_size = own.vocab;
    const spec = try trellis.parseExpertQuant(root_obj);
    cfg.expert_layout = .trellis_k4;
    cfg.expert_quant_rate = spec.rate;
    cfg.expert_quant_codebook = spec.codebook;
    cfg.expert_quant_window = spec.window;
    cfg.expert_quant_table = spec.table;
    cfg.expert_quant_rates = spec.rates;
    cfg.expert_tile_order = spec.tile_order;
    cfg.expert_rate_groups = try trellis.pack.widestRateGroupsOfDir(gpa, io, fixture_dir);

    w_out.* = (try hy4_load.weights(io, gpa, fixture_dir, &cfg, false)) orelse return error.Hy4ModelMissing;
    errdefer if (w_out.*) |*w| {
        w.deinit();
        w_out.* = null;
    };
    const xfm = try hy4_arch.init(io, gpa, cfg, &(w_out.*.?), api.stream());
    cfg_owned = false;
    return xfm;
}

fn normalizeLegacyTinyFixtureJson(arena: std.mem.Allocator, root_obj: *std.json.ObjectMap) !void {
    // Legacy tiny fixtures (`hy4-stq-tiny` / `hy4-stq-tiny-mixed`) ship BF16 Engram tables
    // (`engram_tables: "bf16"`) and full Hy4.1 backbone/STQ weights, but stamp pre-#1484/#1500
    // JSON flags (`engram_fp8_embedding: true`, scaled `mrope_section: [4,2,2]`, DFly1.0 `slot0`
    // metadata unused under `stream_mtp_head = false`). Mutate `root_obj` BEFORE looking up
    // `text_config` so `root_obj.put` reallocations cannot invalidate the interior `text_obj` pointer.
    if (root_obj.get("dfly_mtp_fusion")) |f| if (f == .string and std.mem.eql(u8, f.string, "slot0")) {
        try root_obj.put(arena, "dfly_block_size", .{ .integer = 6 });
        try root_obj.put(arena, "dfly_sample_from_anchor", .{ .bool = true });
        try root_obj.put(arena, "dfly_mtp_fusion", .{ .string = "fuse012" });
        try root_obj.put(arena, "dfly_use_mtp_fuse012", .{ .bool = true });
        try root_obj.put(arena, "dfly_attn_causal", .{ .bool = true });
        try root_obj.put(arena, "dfly_attn_post_proj_norm", .{ .bool = true });
        try root_obj.put(arena, "dfly_enable_confidence_head", .{ .bool = true });
        try root_obj.put(arena, "dfly_confidence_head_with_lc", .{ .bool = true });
        try root_obj.put(arena, "dfly_enable_logit_correction", .{ .bool = true });
        try root_obj.put(arena, "dfly_logit_correction_rank", .{ .integer = 16 });
        try root_obj.put(arena, "dfly_logit_correction_intermediate_size", .{ .integer = 32 });
        try root_obj.put(arena, "dfly_logit_correction_num_slots", .{ .integer = 5 });
        try root_obj.put(arena, "dfly_enable_lm_head_fp32", .{ .bool = false });
        try root_obj.put(arena, "dfly_has_own_lm_head", .{ .bool = false });
        try root_obj.put(arena, "dfly_enable_ihc", .{ .bool = false });
        try root_obj.put(arena, "dfly_enable_hidden_correction", .{ .bool = false });
        try root_obj.put(arena, "dfly_mlp_type", .{ .string = "dense" });
        try root_obj.put(arena, "dfly_intermediate_size", .{ .integer = 256 });
        try root_obj.put(arena, "dfly_rms_norm_eps", .{ .float = 1e-5 });
    };
    const text_obj: *std.json.ObjectMap = if (root_obj.getPtr("text_config")) |tc|
        (if (tc.* == .object) &tc.object else root_obj)
    else
        root_obj;
    if (text_obj.get("engram_fp8_embedding")) |v| if (v == .bool and v.bool) {
        if (root_obj.get("engram_tables")) |et| if (et == .string and std.mem.eql(u8, et.string, "bf16")) {
            try text_obj.put(arena, "engram_fp8_embedding", .{ .bool = false });
        };
    };
    if (text_obj.get("qk_rope_head_dim")) |rd| if (rd == .integer and rd.integer != 64) {
        if (text_obj.getPtr("rope_parameters")) |rp| if (rp.* == .object) {
            for ([_][]const u8{ "sliding_attention", "deepseek_sparse_attention" }) |kind| {
                if (rp.object.getPtr(kind)) |kobj| if (kobj.* == .object) {
                    _ = kobj.object.swapRemove("mrope_section");
                };
            }
        };
    };
}

fn extractSingleTensorSafetensors(
    io: std.Io,
    gpa: std.mem.Allocator,
    src_path: []const u8,
    tensor_key: []const u8,
    dst_dir: std.Io.Dir,
    dst_name: []const u8,
) !void {
    const f = try std.Io.Dir.openFileAbsolute(io, src_path, .{});
    defer f.close(io);
    var len_buf: [8]u8 = undefined;
    if ((try f.readPositionalAll(io, &len_buf, 0)) != 8) return error.InvalidModelConfig;
    const hdr_len = std.mem.readInt(u64, &len_buf, .little);
    if (hdr_len == 0 or hdr_len > (16 << 20)) return error.InvalidModelConfig;
    const hdr_raw = try gpa.alloc(u8, @intCast(hdr_len));
    defer gpa.free(hdr_raw);
    if ((try f.readPositionalAll(io, hdr_raw, 8)) != hdr_raw.len) return error.InvalidModelConfig;
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, hdr_raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidModelConfig;
    const entry_val = parsed.value.object.get(tensor_key) orelse return error.InvalidModelConfig;
    if (entry_val != .object) return error.InvalidModelConfig;
    const dt_val = entry_val.object.get("dtype") orelse return error.InvalidModelConfig;
    const sh_val = entry_val.object.get("shape") orelse return error.InvalidModelConfig;
    const off_val = entry_val.object.get("data_offsets") orelse return error.InvalidModelConfig;
    if (dt_val != .string or sh_val != .array or off_val != .array or off_val.array.items.len != 2) return error.InvalidModelConfig;
    const lo: u64 = @intCast(off_val.array.items[0].integer);
    const hi: u64 = @intCast(off_val.array.items[1].integer);
    if (hi < lo) return error.InvalidModelConfig;
    const payload = try gpa.alloc(u8, @intCast(hi - lo));
    defer gpa.free(payload);
    if ((try f.readPositionalAll(io, payload, 8 + hdr_len + lo)) != payload.len) return error.InvalidModelConfig;

    var out_hdr: std.Io.Writer.Allocating = .init(gpa);
    defer out_hdr.deinit();
    try out_hdr.writer.print("{{\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ tensor_key, dt_val.string });
    for (sh_val.array.items, 0..) |d, i| {
        if (i > 0) try out_hdr.writer.writeByte(',');
        try out_hdr.writer.print("{d}", .{d.integer});
    }
    try out_hdr.writer.print("],\"data_offsets\":[0,{d}]}}}}", .{payload.len});
    const out_raw = try gpa.alloc(u8, 8 + out_hdr.written().len + payload.len);
    defer gpa.free(out_raw);
    std.mem.writeInt(u64, out_raw[0..8], out_hdr.written().len, .little);
    @memcpy(out_raw[8..][0..out_hdr.written().len], out_hdr.written());
    @memcpy(out_raw[8 + out_hdr.written().len ..][0..payload.len], payload);
    try dst_dir.writeFile(io, .{ .sub_path = dst_name, .data = out_raw });
}

/// Stages a legacy Nov-22 tiny fixture (`dfly_mtp_fusion: "slot0"`, which ships removed DFly1.0
/// `hidden_correction.*` keys in `model-dfly.safetensors` and inside `engram-model.safetensors`'s
/// full-model header) into a temporary symlink directory with `model.dfly_layers.*` stripped from
/// `model.safetensors.index.json` and a clean 1-tensor `engram-model.safetensors`, so canonical
/// `hy4_load.weights` loads all backbone, Engram, and streamed STQ expert shards cleanly without
/// mutating the fixture on disk.
fn stageWithoutLegacyDfly(
    io: std.Io,
    gpa: std.mem.Allocator,
    fixture_dir: []const u8,
    tmp: *std.testing.TmpDir,
) ![:0]u8 {
    var src = try std.Io.Dir.openDirAbsolute(io, fixture_dir, .{ .iterate = true });
    defer src.close(io);
    var it = src.iterate();
    while (try it.next(io)) |entry| {
        if (std.mem.eql(u8, entry.name, "model.safetensors.index.json")) continue;
        if (std.mem.eql(u8, entry.name, "model-dfly.safetensors")) continue;
        if (std.mem.eql(u8, entry.name, "engram-model.safetensors")) continue;
        const target = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ fixture_dir, entry.name });
        defer gpa.free(target);
        try tmp.dir.symLink(io, target, entry.name, .{ .is_directory = entry.kind == .directory });
    }
    const idx_path = try std.fmt.allocPrint(gpa, "{s}/model.safetensors.index.json", .{fixture_dir});
    defer gpa.free(idx_path);
    const idx_text = try std.Io.Dir.cwd().readFileAlloc(io, idx_path, gpa, .limited(4 << 20));
    defer gpa.free(idx_text);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, idx_text, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidModelConfig;
    const wm_val = parsed.value.object.getPtr("weight_map") orelse return error.InvalidModelConfig;
    if (wm_val.* != .object) return error.InvalidModelConfig;
    var out_buf: std.Io.Writer.Allocating = .init(gpa);
    defer out_buf.deinit();
    try out_buf.writer.writeAll("{\"metadata\":{},\"weight_map\":{");
    var first = true;
    var engram_key: ?[]const u8 = null;
    var wit = wm_val.object.iterator();
    while (wit.next()) |kv| {
        if (std.mem.startsWith(u8, kv.key_ptr.*, "model.dfly_layers.")) continue;
        if (kv.value_ptr.* != .string) continue;
        if (std.mem.eql(u8, kv.value_ptr.string, "engram-model.safetensors")) engram_key = kv.key_ptr.*;
        if (!first) try out_buf.writer.writeByte(',');
        first = false;
        try out_buf.writer.print("\"{s}\":\"{s}\"", .{ kv.key_ptr.*, kv.value_ptr.string });
    }
    try out_buf.writer.writeAll("}}");
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = out_buf.written() });
    if (engram_key) |ek| {
        const eng_src = try std.fmt.allocPrint(gpa, "{s}/engram-model.safetensors", .{fixture_dir});
        defer gpa.free(eng_src);
        try extractSingleTensorSafetensors(io, gpa, eng_src, ek, tmp.dir, "engram-model.safetensors");
    }
    return tmp.dir.realPathFileAlloc(io, ".", gpa);
}

fn loadTinyStreamedForMacroTest(
    io: std.Io,
    gpa: std.mem.Allocator,
    fixture_dir: []const u8,
    tmp_out: *?std.testing.TmpDir,
    w_out: *?trunk_mod.Weights,
) !Trunk {
    const hy4_arch = @import("arch.zig");
    const cfg_path = try std.fmt.allocPrint(gpa, "{s}/config.json", .{fixture_dir});
    defer gpa.free(cfg_path);
    const cfg_text = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(2 << 20));
    defer gpa.free(cfg_text);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, cfg_text, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidModelConfig;
    const root_ptr = &parsed.value.object;
    const is_legacy_dfly = if (root_ptr.get("dfly_mtp_fusion")) |f| (f == .string and std.mem.eql(u8, f.string, "slot0")) else false;
    try normalizeLegacyTinyFixtureJson(parsed.arena.allocator(), root_ptr);
    const root_obj = root_ptr.*;
    const text_obj = if (root_obj.get("text_config")) |tc| (if (tc == .object) tc.object else root_obj) else root_obj;

    var staged_dir: ?[:0]u8 = null;
    defer if (staged_dir) |d| gpa.free(d);
    const load_dir: []const u8 = if (is_legacy_dfly) blk: {
        tmp_out.* = std.testing.tmpDir(.{});
        staged_dir = try stageWithoutLegacyDfly(io, gpa, fixture_dir, &(tmp_out.*.?));
        break :blk staged_dir.?;
    } else fixture_dir;

    // First load with a 64 MiB probe budget directly into caller-owned `w_out` (so `st.loader_weights`
    // never dangles onto a popped stack local); if the tiny fixture fits resident, shrink
    // `expert_cache_bytes` below `all_bytes` so `slots < experts` forces genuine multi-wave streaming.
    var probe = try loadTinyStreamedWithBudget(io, gpa, load_dir, root_obj, text_obj, 64 << 20, w_out);
    const probe_eng = probe.expert_stream orelse {
        hy4_arch.deinit(&probe);
        probe.config.deinit(gpa);
        if (w_out.*) |*w| {
            w.deinit();
            w_out.* = null;
        }
        return error.Hy4ModelMissing;
    };
    if (!probe_eng.plan.resident) return probe;
    const all_bytes = probe_eng.plan.cache_bytes;
    hy4_arch.deinit(&probe);
    probe.config.deinit(gpa);
    if (w_out.*) |*w| {
        w.deinit();
        w_out.* = null;
    }

    // Try progressively larger sub-resident fractions so every rate group gets >= 1 slot while `slots < experts`.
    const fracs = [_]struct { num: u64, den: u64 }{
        .{ .num = 1, .den = 2 },
        .{ .num = 5, .den = 8 },
        .{ .num = 3, .den = 4 },
        .{ .num = 7, .den = 8 },
    };
    for (fracs) |f| {
        const budget = @max(@as(u64, 1), all_bytes * f.num / f.den);
        var candidate = loadTinyStreamedWithBudget(io, gpa, load_dir, root_obj, text_obj, budget, w_out) catch |err| switch (err) {
            error.ExpertCacheTooSmall => continue,
            else => return err,
        };
        const c_eng = candidate.expert_stream orelse {
            hy4_arch.deinit(&candidate);
            candidate.config.deinit(gpa);
            if (w_out.*) |*w| {
                w.deinit();
                w_out.* = null;
            }
            return error.Hy4ModelMissing;
        };
        if (!c_eng.plan.resident) return candidate;
        hy4_arch.deinit(&candidate);
        candidate.config.deinit(gpa);
        if (w_out.*) |*w| {
            w.deinit();
            w_out.* = null;
        }
    }
    return error.ExpertCacheTooSmall;
}

fn argmaxF32(vals: []const f32) usize {
    var best_i: usize = 0;
    var best_v: f32 = -std.math.inf(f32);
    for (vals, 0..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return best_i;
}

fn findTinyFixtureDir(io: std.Io, gpa: std.mem.Allocator, ename: [*:0]const u8, sname: []const u8) !?[]u8 {
    if (std.c.getenv(ename)) |p| {
        const dir = std.mem.span(p);
        if (std.Io.Dir.cwd().access(io, dir, .{})) |_| return try gpa.dupe(u8, dir) else |_| {}
    }
    const subdirs = [_][]const u8{ "tiny-models", "test-fixtures" };
    if (std.c.getenv("SUSHI_MODELS_DIR")) |r| {
        const root = std.mem.span(r);
        for (subdirs) |sub| {
            const path = try std.fmt.allocPrint(gpa, "{s}/{s}/{s}", .{ root, sub, sname });
            if (std.Io.Dir.cwd().access(io, path, .{})) |_| return path else |_| gpa.free(path);
        }
    }
    if (std.c.getenv("HOME")) |h| {
        const home = std.mem.span(h);
        for (subdirs) |sub| {
            const path = try std.fmt.allocPrint(gpa, "{s}/.sushi/models/{s}/{s}", .{ home, sub, sname });
            if (std.Io.Dir.cwd().access(io, path, .{})) |_| return path else |_| gpa.free(path);
        }
    }
    return null;
}

test "hy4 macro: live-GPU solo vs wave-major macro parity, PlanMiss==0, late_pipelines==0, interior cp, DFly2.1 handover & unwind" {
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
        if (try findTinyFixtureDir(io, gpa, ename, sname)) |dir| {
            gpa.free(dir);
            has_fixture = true;
            break;
        }
    }
    if (!has_fixture) return error.SkipZigTest;

    const s = api.stream();
    if (!api.isStream(s) or !api.streamIsGpu(s)) return error.SkipZigTest;

    var tested: usize = 0;

    for (env_names, sub_names) |ename, sname| {
        const fixture_dir = (try findTinyFixtureDir(io, gpa, ename, sname)) orelse continue;
        defer gpa.free(fixture_dir);

        var staged_tmp: ?std.testing.TmpDir = null;
        defer if (staged_tmp) |*t| t.cleanup();
        var w_val: ?trunk_mod.Weights = null;
        defer if (w_val) |*w| w.deinit();
        var xfm_val = try loadTinyStreamedForMacroTest(io, gpa, fixture_dir, &staged_tmp, &w_val);
        defer xfm_val.config.deinit(gpa);
        defer hy4_arch.deinit(&xfm_val);
        const xfm = &xfm_val;
        const m = hy4_state.ofConst(xfm).model orelse return error.Hy4ModelMissing;
        const eng = xfm.expert_stream orelse return error.Hy4ModelMissing;
        try testing.expect(!eng.plan.resident);
        try testing.expect(eng.geometry.union_within_cache);
        try testing.expect(eng.layers[1].grouped != null);
        try testing.expect(eng.layers[1].grouped.?.cache_slots < m.config.experts);

        // Must strictly exceed `minTail()` (`64` on NAX hardware, `16` on non-NAX) so `warmMacroOps`
        // and `hy4_macro.forward` both exercise the wide wave-major path.
        const sub_w: usize = @max(@as(usize, 128), minTail() + 64);
        const total: usize = sub_w * 3;
        const reach: usize = total + 16;
        const kv = kv_quant.KVQuantConfig.symI8();

        const keep_was = m.keep_hidden;
        defer m.keep_hidden = keep_was;
        m.keep_hidden = true;
        const serves_was = m.serves_requests;
        defer m.serves_requests = serves_was;
        m.serves_requests = false;

        const p = try hy4_plan.record(m, gpa, reach, null, kv, null, 0);
        defer {
            if (m.plans == p) m.plans = null;
            p.deinit(gpa);
        }
        try hy4_plan.makeArena(m, p, sub_w);
        m.plans = p;
        _ = try hy4_plan.makeWarmPipelines(m, gpa, sub_w, sub_w);

        const ids_i32 = try gpa.alloc(i32, total + 1);
        defer gpa.free(ids_i32);
        const ids_u32 = try gpa.alloc(u32, total + 1);
        defer gpa.free(ids_u32);
        for (0..total + 1) |i| {
            const tok: u32 = @intCast((i * 17 + 5) % m.config.vocab);
            ids_i32[i] = @intCast(tok);
            ids_u32[i] = tok;
        }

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
        const solo_hidden_f32, const solo_logits_f32 = blk_solo: {
            const solo_hidden = try api.copyOwned(m.reqConst().last_hidden.?);
            defer api.free(solo_hidden);
            const solo_logits = blk: {
                eng.beginForward();
                defer eng.finishForward(1);
                break :blk try hy4_plan.run(m, ids_u32[total .. total + 1], null, .last);
            };
            defer api.free(solo_logits);
            try api.evalAll(&.{ solo_hidden, solo_logits });
            const h_dup = try gpa.dupe(f32, try api.data(f32, solo_hidden));
            errdefer gpa.free(h_dup);
            const l_dup = try gpa.dupe(f32, try api.data(f32, solo_logits));
            break :blk_solo .{ h_dup, l_dup };
        };
        defer gpa.free(solo_hidden_f32);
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
        try testing.expect(eligible(xfm, &ctx));

        const pipes_before = api.engine.pipelinesMade().count;
        const macro_ret = try hy4_arch.forwardMacroPrefillIds(xfm, &ctx, ids_i32[0..total]);
        if (macro_ret.ctx != null) api.free(macro_ret);
        const pipes_after = api.engine.pipelinesMade().count;
        try testing.expectEqual(pipes_before, pipes_after);
        try testing.expectEqual(@as(usize, 2), cap.points.items.len);
        try testing.expectEqual(sub_w, cap.points.items[0].pos);
        try testing.expectEqual(sub_w * 2, cap.points.items[1].pos);
        try testing.expect(cap.points.items[0].isReleased());
        try testing.expect(cap.points.items[1].isReleased());
        try testing.expectEqual(@as(usize, 2), m.reqConst().live_points.items.len);
        try testing.expectEqual(sub_w, m.reqConst().live_points.items[0].pos);
        try testing.expect(m.reqConst().live_points.items[0].hidden);
        try testing.expect(m.hasHandover(m.reqConst()));

        const lp0 = m.reqConst().live_points.items[0];
        {
            const macro_hidden = try api.copyOwned(m.reqConst().last_hidden.?);
            defer api.free(macro_hidden);
            const macro_logits = blk: {
                eng.beginForward();
                defer eng.finishForward(1);
                break :blk try hy4_plan.run(m, ids_u32[total .. total + 1], null, .last);
            };
            defer api.free(macro_logits);
            try api.evalAll(&.{ macro_hidden, macro_logits });
            const macro_hidden_f32 = try api.data(f32, macro_hidden);
            const macro_logits_f32 = try api.data(f32, macro_logits);
            try testing.expectEqual(solo_hidden_f32.len, macro_hidden_f32.len);
            for (solo_hidden_f32, macro_hidden_f32) |a, b| try testing.expectApproxEqAbs(a, b, 1e-3);
            try testing.expectEqual(solo_logits_f32.len, macro_logits_f32.len);
            for (solo_logits_f32, macro_logits_f32) |a, b| try testing.expectApproxEqAbs(a, b, 1e-3);
            try testing.expectEqual(argmaxF32(solo_logits_f32), argmaxF32(macro_logits_f32));
        }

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
        {
            const restored_logits = blk: {
                eng.beginForward();
                defer eng.finishForward(1);
                break :blk try hy4_plan.run(m, ids_u32[total .. total + 1], null, .last);
            };
            defer api.free(restored_logits);
            try api.eval(restored_logits);
            const restored_logits_f32 = try api.data(f32, restored_logits);
            for (solo_logits_f32, restored_logits_f32) |a, b| try testing.expectApproxEqAbs(a, b, 1e-3);
            try testing.expectEqual(argmaxF32(solo_logits_f32), argmaxF32(restored_logits_f32));
        }

        // 4. Error unwind: negative token ID fails cleanly and leaves zero dangling state/accumulators/ahead prefetch.
        m.reset();
        dummy_kv.step = 0;
        offset = 0;
        const bad_ids = try gpa.dupe(i32, ids_i32[0..total]);
        defer gpa.free(bad_ids);
        bad_ids[sub_w + 3] = -1;
        try @import("../test_expect.zig").expectError(error.InvalidHy4Input, hy4_arch.forwardMacroPrefillIds(xfm, &ctx, bad_ids));
        try testing.expectEqual(@as(usize, 0), m.reqConst().pos);
        try testing.expectEqual(@as(usize, 0), offset);
        try testing.expect(m.last_moe_acc == null);
        try testing.expect(m.engram_ahead == null);

        tested += 1;
    }
    try testing.expect(tested > 0);
}

test "hy4 macro: forward tail-split error unwind zeroes cache.step and moe_seq_offset to match reset req.pos" {
    const kv_quant = @import("../kv_quant.zig");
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
    const kv = kv_quant.KVQuantConfig.symI8();
    const width: usize = 128; // > minTail() (64)
    var plans: hy4_plan.Plans = .{ .gpa = testing.allocator, .reach = 16384, .kv = kv, .region_rows = @intCast(width) };
    m.plans = &plans;
    m.own.kv = kv;
    m.own.pos = 512;

    var xfm: Trunk = undefined;
    xfm.config = .{ .model_type = "hy_v4_flash" };
    xfm.arch_state = .{};
    xfm.imatrix = null;
    xfm.expert_stream = null;
    hy4_state.of(&xfm).model = &m;

    var cache: trunk_mod.KVCache = undefined;
    cache.config = kv;
    cache.step = 512;
    var offset: usize = 512;
    var ctx: ForwardCtx = .{
        .cache = &cache,
        .moe_seq_offset = &offset,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
    };

    var ids: [width + 1]i32 = @splat(1);
    ids[0] = -1; // Fails in `runTailSolo` before any GPU call.
    try @import("../test_expect.zig").expectError(error.InvalidHy4Input, forward(&xfm, &ctx, &ids));

    try testing.expectEqual(@as(usize, 0), m.reqConst().pos);
    try testing.expectEqual(m.reqConst().pos, cache.step);
    try testing.expectEqual(m.reqConst().pos, offset);
}

test "hy4 macro: finishGroup rolls back cap.points and keeps committed false on pack OOM" {
    const kv_quant = @import("../kv_quant.zig");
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
        .keep_hidden = false,
        .serves_requests = false,
    };
    defer m.own.history.deinit(testing.allocator);
    defer m.own.live_points.deinit(testing.allocator);
    m.placeholder = try api.newData(&[_]u8{0}, &.{1}, .uint8);
    defer {
        if (m.placeholder) |ph| api.free(ph);
        m.placeholder = null;
    }
    const kv = kv_quant.KVQuantConfig.symI8();
    var plans: hy4_plan.Plans = .{ .gpa = testing.allocator, .reach = 16384, .kv = kv, .region_rows = 128 };
    m.plans = &plans;
    m.own.kv = kv;
    m.own.pos = 0;

    var xfm: Trunk = undefined;
    xfm.config = .{ .model_type = "hy_v4_flash" };
    xfm.arch_state = .{};
    xfm.imatrix = null;
    xfm.expert_stream = null;
    hy4_state.of(&xfm).model = &m;

    var eng: expert_stream.Engine = undefined;
    eng.plan = std.mem.zeroes(@TypeOf(eng.plan));
    eng.geometry = std.mem.zeroes(@TypeOf(eng.geometry));
    eng.pending = @splat(null);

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

    var st: Hy4Hooks.GroupState = .{
        .xfm = &xfm,
        .m = &m,
        .p = &plans,
        .engine = &eng,
        .ctx = &ctx,
        .width = 128,
        .base_pos = 0,
        .hc = @intCast(c.hc_mult),
        .dim = @intCast(c.dim),
        .moe_inter = @intCast(c.moe_inter),
        .top_k = @intCast(c.top_k),
        .n = 1,
        .use_split_union = false,
        .ids_u32 = try testing.allocator.dupe(u32, &.{ 1, 2, 3, 4 }),
        .n_interior = 2,
        .began_forward = false,
        .committed = false,
    };
    st.interior[0].pos = 2;
    st.interior[1].pos = 4;

    // Alloc 0: cp0.layers; Alloc 1: cap.points growth; Alloc 2: cp1.layers -> OOM.
    var fail_alloc = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 2 });
    var cap: trunk_mod.MacroCapture = .{
        .allocator = fail_alloc.allocator(),
        .want_hidden = false,
        .point_grid = 2,
        .base = 0,
        .to_ssd = false,
    };
    defer cap.points.deinit(fail_alloc.allocator());

    try @import("../test_expect.zig").expectError(error.OutOfMemory, Hy4Hooks.finishGroup(&st, &cap));
    try testing.expectEqual(@as(usize, 0), cap.points.items.len);
    Hy4Hooks.endGroup(&st);

    try testing.expect(!st.committed);
    try testing.expectEqual(@as(usize, 0), m.reqConst().pos);
    try testing.expectEqual(@as(usize, 0), cache.step);
}
