//! Wave-major grouped prefill for single-GPU streamed Mistral 5 (Nano-95B & Flash-422B) loads.
//!
//! Passes `K` sub-chunks (`2..MAX_CHUNKS`) through each layer together so `StreamEngine.routedLatentGrouped`
//! executes the fixed-slab multi-wave expert loop ONCE per MoE layer across all `K` chunks (~K× fewer SSD reads
//! with zero extra slab RAM), while keeping off-ledger peak wired memory bounded via `ScopedWideCap` and
//! per-layer `trimFreeAbove`.
const std = @import("std");
const api = @import("../tensor/api.zig");
const mlx = @import("../tensor.zig");
const core = @import("../tensor/core.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const macro_prefill = @import("../macro_prefill.zig");
const macro_math = @import("../macro_prefill_math.zig");
const trunk = @import("../trunk.zig");
const tp = @import("../tp_types.zig");
const log = @import("../log.zig");
const cfg = @import("mistral5_config.zig");
const types = @import("mistral5_types.zig");
const state = @import("mistral5_state.zig");
const wide = @import("mistral5_wide_res.zig");
const moe_mod = @import("mistral5_moe.zig");
const stream_mod = @import("mistral5_stream.zig");
const model = @import("mistral5_model.zig");
const fwd = @import("mistral5_forward.zig");

const Arr = api.Arr;
const Trunk = trunk.Trunk;
const ForwardCtx = trunk.ForwardCtx;
const MacroCapture = trunk.MacroCapture;
const ChunkSpan = macro_math.ChunkSpan;

/// Maximum sub-chunks grouped per wave-major prefill step.
pub const MAX_CHUNKS: usize = 16;
/// A group holds at most this many of the chooser's widths.
pub const GROUP_WIDTHS: usize = 4;
/// Narrowest width a sub-chunk is halved to so headroom holds more rows in one group.
const NARROW_SUB: usize = 1024;

/// Minimum headroom left untouched beside held chunk streams and transient off-ledger scratch.
pub const HEADROOM_MARGIN: u64 = 256 << 20;

/// Smallest base chunk width that may widen into a macro group.
pub const MIN_BASE_STEP: usize = 512;

pub const Footprint = struct {
    fixed: u64,
    per_chunk: u64,
};

fn hasStreamedMoeLayer(m: *const model.Model) bool {
    for (m.weights.blocks) |b| {
        if (b.ffn == .moe and b.ffn.moe.bank == .streamed) return true;
    }
    return false;
}

/// Pure eligibility predicate for Mistral 5 wave-major grouped prefill:
/// single-GPU streamed MoE only, `--kv-offload on` excluded, no vision/TP/plan/tap/profile/imatrix.
pub fn eligible(xfm: *const Trunk, m: *const model.Model, r: *const state.Request, ctx: *const ForwardCtx) bool {
    if (tp.on() or m.shard.isActive()) return false;
    if (plan_api.current().mode != .off or core.dryOn()) return false;
    if (!macro_math.envEnabled("SUSHI_MISTRAL5_MACRO_PREFILL", true)) return false;
    if (m.stream == null) return false;
    if (xfm.config.expert_resident) return false;
    if (r.offload_rt != null or m.kv_offload != null) return false;
    if (r.verify != null) return false;
    if (ctx.vision_embeddings != null) return false;
    if (ctx.batch_slots != null or ctx.capture_layers != null or ctx.capture_ssm_seq) return false;
    if (ctx.capture_hidden != null or ctx.capture_hidden_all != null) return false;
    if (xfm.imatrix != null) return false;
    if (trunk.shared().linear_tap != null) return false;
    if (std.c.getenv("SUSHI_MOE_DUMP")) |v| if (v[0] != 0) return false;
    if (trunk.diagEnvOn("MISTRAL5_PROFILE_FWD")) return false;
    const c = &m.config;
    if (c.dim == 0 or c.moe.latent_dim == 0 or c.moe.top_k == 0 or c.n_blocks == 0) return false;
    if (m.weights.blocks.len != c.n_blocks) return false;
    return hasStreamedMoeLayer(m);
}

/// Exact Cooler-pool-rounded byte footprint for `K` sub-chunks of width `base_step`:
/// `[W, 3*dim] f32` streams + `[W, latent_dim] bf16` latent + `[W, latent_dim] f32` wave sum +
/// `[W, top_k]` route IDs (u32) & weights (f32). Streams mutate in place, so `fixed == 0`.
pub fn bufferFootprint(base_step: usize, dim: u64, latent_dim: u64, top_k: u64) Footprint {
    const step: u64 = @intCast(base_step);
    const streams = macro_prefill.poolBytes(step *| 3 *| dim *| 4);
    const latent = macro_prefill.poolBytes(step *| latent_dim *| 2);
    const sum = macro_prefill.poolBytes(step *| latent_dim *| 4);
    const route_ids = macro_prefill.poolBytes(step *| top_k *| 4);
    const route_weights = macro_prefill.poolBytes(step *| top_k *| 4);
    return .{
        .fixed = 0,
        .per_chunk = streams +| latent +| sum +| route_ids +| route_weights,
    };
}

/// Transient 1-chunk off-ledger scratch reserve deducted from live headroom before sizing `K`.
/// Passes `base_keep = 1` (never `0`, which `tp_kit.poolKeepForPrefill` treats as explicit `KEEP_MB=0`).
pub fn offledgerScratchReserve(c: *const cfg.Config, moe_h: fwd.MoeHidden, base_step: usize, cache_pos: usize) u64 {
    return fwd.layerPoolKeepBytes(1, base_step, cache_pos, c, moe_h, false, null);
}

/// Pure headroom-to-group-size calculation (exported for pure-CPU host tests).
pub fn chunksForBudget(
    avail: u64,
    ceiling: u64,
    base_step: usize,
    dim: u64,
    latent_dim: u64,
    top_k: u64,
    scratch_reserve: u64,
) usize {
    if (base_step < MIN_BASE_STEP) return 1;
    const fp = bufferFootprint(base_step, dim, latent_dim, top_k);
    const eff_avail = avail -| scratch_reserve;
    return macro_math.chunksWithinCeiling(eff_avail, ceiling, fp.fixed, fp.per_chunk, HEADROOM_MARGIN, MAX_CHUNKS);
}

pub const Group = struct { sub: usize, rows: usize };

/// Every forward reads each routed expert again, so take the widest group: halve the sub-chunk from `base_step` while
/// that holds more rows. `rows` stays a multiple of `base_step`; `base_step` itself means no group.
pub fn pickGroup(base_step: usize, max_rows: usize, at: anytype) Group {
    if (base_step == 0) return .{ .sub = 0, .rows = 0 };
    var best: Group = .{ .sub = base_step, .rows = base_step };
    var sub = base_step;
    while (true) {
        const rows = @min(@min(at.chunks(sub), MAX_CHUNKS) *| sub, max_rows) / base_step * base_step;
        if (rows > best.rows) best = .{ .sub = sub, .rows = rows };
        if (sub % 2 != 0 or sub / 2 < NARROW_SUB) return best;
        sub /= 2;
    }
}

const LiveChunks = struct {
    xfm: *Trunk,
    m: *model.Model,
    cache_pos: usize,

    pub fn chunks(self: LiveChunks, sub: usize) usize {
        const c = &self.m.config;
        const fp = bufferFootprint(sub, c.dim, c.moe.latent_dim, c.moe.top_k);
        const scratch_reserve = offledgerScratchReserve(c, fwd.maxMoeHidden(self.m.weights.blocks, c), sub, self.cache_pos);
        const hr = macro_prefill.availHeadroom(&self.xfm.config, .{ .offledger_scratch_reserve = scratch_reserve });
        return macro_math.chunksWithinCeiling(hr.avail, hr.ceiling, fp.fixed, fp.per_chunk, HEADROOM_MARGIN, MAX_CHUNKS);
    }
};

pub fn chunkMaxFor(xfm: *Trunk, ctx: *const ForwardCtx, base_step: usize) usize {
    if (base_step < MIN_BASE_STEP) return base_step;
    const m = model.of(xfm) catch return base_step;
    const r = m.request(ctx);
    if (!eligible(xfm, m, r, ctx)) {
        m.macro_base_step = 0;
        return base_step;
    }
    const widest = base_step *| GROUP_WIDTHS;
    const max_rows = macro_math.envMaxRows("SUSHI_MISTRAL5_MACRO_MAX_ROWS", widest, base_step, widest);
    const group = pickGroup(base_step, max_rows, LiveChunks{ .xfm = xfm, .m = m, .cache_pos = r.cache.pos });
    if (group.rows == base_step) {
        m.macro_base_step = 0;
        return base_step;
    }
    m.macro_base_step = group.sub;
    return group.rows;
}

fn checkpointLayerCount(r: *const state.Request) usize {
    return @as(usize, r.spec.gdp_count) + @as(usize, r.spec.dsa_count) + @as(usize, @intFromBool(r.mtp_enabled));
}

fn addLeanPoint(cap: *MacroCapture, r: *const state.Request, pos: usize) !void {
    try cap.points.ensureUnusedCapacity(cap.allocator, 1);
    const layers = try cap.allocator.alloc(trunk.SSMCacheEntrySnapshot, checkpointLayerCount(r));
    @memset(layers, .{ .conv_state = api.none, .ssm_state = api.none, .initialized = false });
    cap.points.appendAssumeCapacity(.{
        .pos = pos,
        .layers = layers,
        .lean = r.spec.dsa_count > 0 or r.mtp_enabled,
    });
}

fn findPoint(cap: *MacroCapture, pos: usize) ?*trunk.SSMCheckpoint {
    for (cap.points.items) |*cp| {
        if (cp.pos == pos) return cp;
    }
    return null;
}

fn captureGdpLayerPoint(cap: *MacroCapture, g: *const types.GdpCache, gdp_slot: usize, pos: usize) !void {
    const cp = findPoint(cap, pos) orelse return;
    if (g.cold) return error.Mistral5ColdLayer;
    var hist_copy = try api.copyOwned(g.hist);
    errdefer api.free(hist_copy);
    const state_copy = try api.copyOwned(g.state);
    api.free(cp.layers[gdp_slot].conv_state);
    api.free(cp.layers[gdp_slot].ssm_state);
    cp.layers[gdp_slot].conv_state = hist_copy;
    cp.layers[gdp_slot].ssm_state = state_copy;
    cp.layers[gdp_slot].initialized = true;
    hist_copy = api.none;
}

const RunTarget = struct {
    m: *model.Model,
    r: *state.Request,
    rest: usize,
};

const ChunkState = struct {
    streams: Arr = api.none,
    latent: Arr = api.none,
    route_weights: Arr = api.none,

    fn freeMoeTemps(self: *ChunkState) void {
        api.free(self.latent);
        api.free(self.route_weights);
        self.latent = api.none;
        self.route_weights = api.none;
    }

    fn deinit(self: *ChunkState) void {
        self.freeMoeTemps();
        api.free(self.streams);
        self.streams = api.none;
    }
};

const Mistral5Hooks = struct {
    pub const config: macro_prefill.DriverConfig = .{
        .max_chunks = MAX_CHUNKS,
        .headroom_margin = HEADROOM_MARGIN,
        .pool_trim = .trim_offledger,
    };
    pub const Model = RunTarget;

    pub const LayerPrep = struct {
        sums: [MAX_CHUNKS]Arr = @splat(api.none),
        n: usize = 0,

        pub fn deinit(self: *LayerPrep) void {
            for (self.sums[0..self.n]) |*a| {
                api.free(a.*);
                a.* = api.none;
            }
            self.n = 0;
        }
    };

    pub const GroupState = struct {
        m: *model.Model,
        r: *state.Request,
        ctx: *ForwardCtx,
        rest: usize,
        base_pos: usize,
        top_k: usize,
        n: usize,
        spans: [MAX_CHUNKS]ChunkSpan = undefined,
        chunks: [MAX_CHUNKS]ChunkState = @splat(.{}),
        ids_u32: []u32 = &.{},
        picks: []u32 = &.{},
        layer_slots: [cfg.max_blocks]u16 = @splat(0),
        trim_between_layers: bool = false,
        keep_cap: u64 = 0,
        stream_started: bool = false,
    };

    pub fn beginGroup(target: RunTarget, ctx: *ForwardCtx, ids: []const i32, spans: []const ChunkSpan, width: usize) !GroupState {
        const m = target.m;
        const r = target.r;
        const gpa = m.allocator;
        const c = &m.config;

        var st: GroupState = .{
            .m = m,
            .r = r,
            .ctx = ctx,
            .rest = target.rest,
            .base_pos = r.cache.pos,
            .top_k = c.moe.top_k,
            .n = spans.len,
        };
        errdefer endGroup(&st);

        @memcpy(st.spans[0..spans.len], spans);

        st.ids_u32 = try gpa.alloc(u32, ids.len);
        for (ids, st.ids_u32) |raw, *dst| {
            if (raw < 0) return error.InvalidMistral5Input;
            const u: u32 = @intCast(raw);
            if (u >= c.vocab_size) return error.InvalidMistral5Input;
            dst.* = u;
        }

        if (r.mtp_enabled != m.mtp_enabled) return error.Mistral5CacheLayoutMismatch;
        try r.reserve(st.base_pos + ids.len);

        var gdp_idx: u16 = 0;
        var dsa_idx: u16 = 0;
        for (c.layerSlice(), 0..) |spec, li| {
            if (spec.mixer == .gdp) {
                st.layer_slots[li] = gdp_idx;
                gdp_idx += 1;
            } else {
                st.layer_slots[li] = dsa_idx;
                dsa_idx += 1;
            }
        }

        st.trim_between_layers = width >= 64 and !core.planActive();
        st.keep_cap = if (st.trim_between_layers)
            fwd.layerPoolKeepBytes(
                api.engine.offledgerPoolKeepBytes(),
                width,
                st.base_pos,
                c,
                fwd.maxMoeHidden(m.weights.blocks, c),
                false,
                core.poolLimit(),
            )
        else
            0;

        if (m.stream) |eng| {
            eng.beginForward();
            st.stream_started = true;
        }

        if (!m.macro_logged) {
            m.macro_logged = true;
            log.info("[mistral5-macro] engaged: {d} rows in {d} chunks of {d}\n", .{ ids.len, spans.len, width });
        } else {
            log.debug("[mistral5-macro] engaged: {d} rows in {d} chunks of {d}\n", .{ ids.len, spans.len, width });
        }

        // Initialize per-chunk `[len_k, 3*dim] f32` streams and immediately release embeddings
        // so zero `emb_k` buffers remain alive across 40–52 layers.
        for (spans, 0..) |sp, k| {
            const emb = try m.embed(st.ids_u32[sp.off..][0..sp.len]);
            defer api.free(emb);
            const x = try api.astype(emb, .float32);
            defer api.free(x);
            st.chunks[k].streams = try api.concat(&.{ x, x, x }, 1);
            try api.eval(st.chunks[k].streams);
        }

        st.picks = try gpa.alloc(u32, ids.len * st.top_k);

        if (ctx.macro_capture) |cap| {
            for (spans) |sp| {
                if (sp.is_point) try addLeanPoint(cap, r, sp.absEnd());
            }
        }
        return st;
    }

    pub fn endGroup(st: *GroupState) void {
        const gpa = st.m.allocator;
        if (st.stream_started) {
            if (st.m.stream) |eng| eng.finishForward();
            st.stream_started = false;
        }
        for (st.chunks[0..st.n]) |*ch| ch.deinit();
        if (st.picks.len > 0) {
            gpa.free(st.picks);
            st.picks = &.{};
        }
        if (st.ids_u32.len > 0) {
            gpa.free(st.ids_u32);
            st.ids_u32 = &.{};
        }
    }

    pub fn layerCount(st: *const GroupState) usize {
        return st.m.weights.blocks.len;
    }

    pub fn preExperts(st: *GroupState, li: usize, k: usize, span: ChunkSpan) !void {
        const m = st.m;
        const r = st.r;
        const spec = m.config.layerSlice()[li];
        const slot: usize = st.layer_slots[li];
        const pos_k = st.base_pos + span.off;
        const ch = &st.chunks[k];

        if (spec.ffn == .moe) {
            var pa = try fwd.runMacroMoePhaseA(m, r, ch.streams, li, slot, pos_k);
            errdefer pa.deinit();
            if (spec.mixer == .gdp) {
                const g = &r.cache.gdpSlice()[slot];
                try api.evalAll(&.{ ch.streams, pa.latent, pa.route_ids, pa.route_weights, g.hist, g.state });
            } else {
                const d = &r.cache.dsaSlice()[slot];
                try api.evalAll(&.{ ch.streams, pa.latent, pa.route_ids, pa.route_weights, d.kv, d.index });
            }
            const host_ids = try api.data(u32, pa.route_ids);
            const count = span.len * st.top_k;
            if (host_ids.len != count) return error.TensorShape;
            @memcpy(st.picks[span.off * st.top_k ..][0..count], host_ids);
            api.free(pa.route_ids);
            pa.route_ids = api.none;
            ch.latent = pa.latent;
            ch.route_weights = pa.route_weights;
            pa.latent = api.none;
            pa.route_weights = api.none;
        } else {
            try fwd.runMacroNonMoeLayer(m, r, ch.streams, li, slot, pos_k);
            if (spec.mixer == .gdp) {
                const g = &r.cache.gdpSlice()[slot];
                try api.evalAll(&.{ ch.streams, g.hist, g.state });
            } else {
                const d = &r.cache.dsaSlice()[slot];
                try api.evalAll(&.{ ch.streams, d.kv, d.index });
            }
        }

        if (spec.mixer == .gdp) {
            if (st.ctx.macro_capture) |cap| {
                if (span.is_point) try captureGdpLayerPoint(cap, &r.cache.gdpSlice()[slot], slot, span.absEnd());
            }
        }
    }

    pub fn prepareLayerExperts(st: *GroupState, li: usize) !LayerPrep {
        const m = st.m;
        const spec = m.config.layerSlice()[li];
        if (spec.ffn != .moe) return .{};

        const w = m.weights.blocks[li].ffn.moe;
        var prep: LayerPrep = .{ .n = st.n };
        errdefer prep.deinit();

        switch (w.bank) {
            .streamed => |moe_idx| {
                const eng = m.stream orelse return error.MissingExpertStream;
                var grouped: [MAX_CHUNKS]stream_mod.StreamEngine.GroupedChunk = undefined;
                for (0..st.n) |k| {
                    const sp = st.spans[k];
                    grouped[k] = .{
                        .latent = st.chunks[k].latent,
                        .host_ids = st.picks[sp.off * st.top_k ..][0 .. sp.len * st.top_k],
                        .weights = st.chunks[k].route_weights,
                    };
                }
                try eng.routedLatentGrouped(moe_idx, grouped[0..st.n], m.config.clamp_scale, prep.sums[0..st.n]);
            },
            .dense, .ragged, .pair1 => {
                const n_exp: c_int = @intCast(m.config.moe.num_experts);
                const route_opts: moe_mod.RouteOpts = .{
                    .bias_on_score = m.config.moe.bias_on_score,
                    .routed_scale = m.config.moe.routed_scale,
                    .top_k = m.config.moe.top_k,
                    .clamp_scale = m.config.clamp_scale,
                };
                for (0..st.n) |k| {
                    const sp = st.spans[k];
                    const host_ids = st.picks[sp.off * st.top_k ..][0 .. sp.len * st.top_k];
                    const ids_arr = try api.newData(host_ids.ptr, &.{ @intCast(sp.len), @intCast(st.top_k) }, .uint32);
                    defer api.free(ids_arr);
                    prep.sums[k] = try moe_mod.routedLatentPartialFromRoutes(
                        st.chunks[k].latent,
                        .{ ids_arr, st.chunks[k].route_weights },
                        n_exp,
                        w.bank,
                        route_opts,
                    );
                }
            },
        }
        return prep;
    }

    pub fn postExperts(st: *GroupState, li: usize, k: usize, _: ChunkSpan, prep: *LayerPrep) !void {
        const spec = st.m.config.layerSlice()[li];
        if (spec.ffn != .moe) return;
        const ch = &st.chunks[k];
        defer {
            ch.freeMoeTemps();
            api.free(prep.sums[k]);
            prep.sums[k] = api.none;
        }
        try fwd.runMacroMoePhaseB(st.m, st.r, ch.streams, li, prep.sums[k], ch.route_weights);
        try api.eval(ch.streams);
    }

    pub fn finishLayer(st: *GroupState, _: usize) void {
        if (st.trim_between_layers) api.engine.trimFreeAbove(st.keep_cap);
    }

    pub fn finishGroup(st: *GroupState, capture: ?*MacroCapture) !void {
        const m = st.m;
        const r = st.r;
        const final: wide.Read = .{
            .logits = m.weights.read_logit,
            .weight = m.weights.norm,
            .eps = m.config.norm_eps,
        };

        if (r.mtp_enabled) {
            for (st.spans[0..st.n], 0..) |sp, k| {
                const ch = &st.chunks[k];
                const chunk_rest = if (sp.is_point) 0 else (st.ids_u32.len - (sp.off + sp.len)) +| st.rest;
                const skip = sp.len -| (model.prime_tail_max -| chunk_rest);
                const base = st.base_pos + sp.off;
                const first = @max(skip, @as(usize, @intFromBool(base == 0 or r.hidden.ctx == null)));
                const h_start = first -| 1;

                const streams_tail = try model.rows(ch.streams, h_start, sp.len);
                defer api.free(streams_tail);
                var no_pending: ?wide.PendingWrite = null;
                const h_tail = try fwd.readoutStreams(streams_tail, &no_pending, final, m.config.wide_res.max_forget);
                defer api.free(h_tail);

                const emb_tail = if (first < sp.len)
                    try m.embed(st.ids_u32[sp.off + first .. sp.off + sp.len])
                else
                    api.none;
                defer api.free(emb_tail);

                try m.primeAtMacroTail(r, base, sp.len, first, emb_tail, h_tail);
                if (capture) |cap| {
                    if (sp.is_point) {
                        if (findPoint(cap, sp.absEnd())) |cp| {
                            api.free(cp.layers[0].aux_state);
                            cp.layers[0].aux_state = try api.retain(r.hidden);
                        }
                    }
                }
            }
            // Materialize MTP handover hidden + MTP KV/index before `endGroup` frees chunk streams and trims the pool.
            const mtp_slot = &r.cache.dsaSlice()[r.spec.dsa_count];
            if (r.hidden.ctx != null) {
                try api.evalAll(&.{ r.hidden, mtp_slot.kv, mtp_slot.index });
            } else {
                try api.evalAll(&.{ mtp_slot.kv, mtp_slot.index });
            }
        }

        try r.cache.advance(st.ids_u32.len);
        if (st.stream_started) {
            if (m.stream) |eng| eng.finishForward();
            st.stream_started = false;
        }
    }
};

const Driver = macro_prefill.MacroPrefill(Mistral5Hooks);

/// Direct entry point for tests and `forwardTrunkIds` with explicit sub-chunk `width`.
pub fn forwardWithWidth(xfm: *Trunk, m: *model.Model, r: *state.Request, ctx: *ForwardCtx, ids: []const i32, width: usize) !void {
    if (tp.on() or m.shard.isActive()) return error.TensorUnsupported;
    if (ids.len == 0 or width == 0) return error.InvalidMistral5Input;
    const scope = api.enter(m.s);
    defer scope.end();

    const reset_needed = ctx.cache.step == 0;
    if (reset_needed) {
        if (r.cache.pos != 0 or r.verify != null or r.hidden.ctx != null) r.reset() else r.cache.reset();
    }
    if (r.cache.pos != ctx.cache.step or r.verify != null) return error.Mistral5CachePositionMismatch;
    if (r.offload_rt != null or m.kv_offload != null) return error.TensorUnsupported;

    const end_bound = ctx.cache.end_tokens;
    const reserve_need = r.reserveGoal(r.cache.pos +| ids.len, end_bound);
    const wide_cap = try model.ScopedWideCap.enterIf(xfm, true);
    defer wide_cap.end();
    if (reserve_need > 0) try r.reserve(reserve_need);
    r.end_tokens = end_bound;

    const prev_pp = mlx.engine.setPassPhase(.{
        .kind = .prefill,
        .active_slots = 1,
        .total_rows = @intCast(@min(width, std.math.maxInt(u16))),
    });
    defer _ = mlx.engine.setPassPhase(prev_pp);

    const saved_points: usize = if (ctx.macro_capture) |cap| cap.points.items.len else 0;
    errdefer {
        // Retire any in-flight GPU work referencing `r.cache` or `StreamEngine` slabs before reset.
        api.synchronize(m.s) catch {};
        if (r.verify == null) r.reset();
        ctx.cache.step = 0;
        ctx.moe_seq_offset.* = 0;
        if (ctx.macro_capture) |cap| {
            for (cap.points.items[saved_points..]) |*pt| pt.deinit(cap.allocator);
            cap.points.shrinkRetainingCapacity(saved_points);
        }
    }
    try Driver.run(.{ .m = m, .r = r, .rest = model.primeRest(ctx) }, ctx, ids, width);
    ctx.cache.step = r.cache.pos;
    core.close();
}

/// Resolves the sub-chunk width for `total` grouped rows given the last `pickGroup` width `stored_sub`,
/// keeping `ceil(total / width) <= MAX_CHUNKS`.
pub fn resolveMacroWidth(total: usize, stored_sub: usize) usize {
    if (total == 0) return 0;
    var width = if (stored_sub > 0 and stored_sub < total)
        stored_sub
    else
        @max(@as(usize, 1), (total + MAX_CHUNKS - 1) / MAX_CHUNKS);
    if ((total - 1) / width + 1 > MAX_CHUNKS) {
        width = (total + MAX_CHUNKS - 1) / MAX_CHUNKS;
    }
    return width;
}

/// Trunk prefill entry point wired into `RuntimeTraits.forward_macro_prefill_ids`.
pub fn forwardTrunkIds(xfm: *Trunk, ctx: *ForwardCtx, ids: []const i32) !void {
    if (tp.isLost()) return error.TpLost;
    if (ids.len == 0) return error.InvalidMistral5Input;
    const m = try model.of(xfm);
    const r = m.request(ctx);
    const width = resolveMacroWidth(ids.len, m.macro_base_step);
    try forwardWithWidth(xfm, m, r, ctx, ids, width);
}

// ── Live-GPU Parity Tests (`test-mistral5`) ────────────────────────────────────────────────────

const testing = std.testing;
const expectError = @import("../test_expect.zig").expectError;

const TestShardWriter = struct {
    const Entry = struct {
        name: []u8,
        dtype: []const u8,
        shape: [5]usize = @splat(0),
        ndim: usize = 0,
        data: []u8,
    };
    allocator: std.mem.Allocator,
    entries: std.ArrayList(Entry) = .empty,

    fn deinit(self: *@This()) void {
        for (self.entries.items) |e| {
            self.allocator.free(e.name);
            self.allocator.free(e.data);
        }
        self.entries.deinit(self.allocator);
    }

    fn add(self: *@This(), name: []const u8, dtype: []const u8, shape: []const usize, data: []const u8) !void {
        const owned_name = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(owned_name);
        const owned_data = try self.allocator.dupe(u8, data);
        errdefer self.allocator.free(owned_data);
        var e = Entry{
            .name = owned_name,
            .dtype = dtype,
            .ndim = shape.len,
            .data = owned_data,
        };
        for (shape, 0..) |d, i| e.shape[i] = d;
        try self.entries.append(self.allocator, e);
    }

    fn write(self: *@This(), io: std.Io, dir: std.Io.Dir, filename: []const u8) !void {
        var hdr: std.ArrayList(u8) = .empty;
        defer hdr.deinit(self.allocator);
        var idx: std.ArrayList(u8) = .empty;
        defer idx.deinit(self.allocator);
        try hdr.append(self.allocator, '{');
        try idx.appendSlice(self.allocator, "{\"weight_map\":{");
        var offset: usize = 0;
        for (self.entries.items, 0..) |e, i| {
            if (i > 0) {
                try hdr.append(self.allocator, ',');
                try idx.append(self.allocator, ',');
            }
            const end = offset + e.data.len;
            try hdr.print(self.allocator, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ e.name, e.dtype });
            for (0..e.ndim) |d| {
                if (d > 0) try hdr.append(self.allocator, ',');
                try hdr.print(self.allocator, "{d}", .{e.shape[d]});
            }
            try hdr.print(self.allocator, "],\"data_offsets\":[{d},{d}]}}", .{ offset, end });
            try idx.print(self.allocator, "\"{s}\":\"{s}\"", .{ e.name, filename });
            offset = end;
        }
        try hdr.append(self.allocator, '}');
        try idx.appendSlice(self.allocator, "}}");
        const total_len = 8 + hdr.items.len + offset;
        const buf = try self.allocator.alloc(u8, total_len);
        defer self.allocator.free(buf);
        std.mem.writeInt(u64, buf[0..8], hdr.items.len, .little);
        @memcpy(buf[8 .. 8 + hdr.items.len], hdr.items);
        var pos = 8 + hdr.items.len;
        for (self.entries.items) |e| {
            @memcpy(buf[pos .. pos + e.data.len], e.data);
            pos += e.data.len;
        }
        try dir.writeFile(io, .{ .sub_path = filename, .data = buf });
        try dir.writeFile(io, .{ .sub_path = types.index_name, .data = idx.items });
    }
};

fn bf16Ordered(bits: u16) i32 {
    return if ((bits & 0x8000) != 0) -@as(i32, bits & 0x7fff) else @as(i32, bits);
}

fn expectBf16Close(a_arr: Arr, b_arr: Arr) !void {
    try api.evalAll(&.{ a_arr, b_arr });
    const sa = try api.data(u16, a_arr);
    const sb = try api.data(u16, b_arr);
    try testing.expectEqual(sa.len, sb.len);
    for (sa, sb) |ba, bb| {
        const fa: f32 = @bitCast(@as(u32, ba) << 16);
        const fb: f32 = @bitCast(@as(u32, bb) << 16);
        try testing.expect(std.math.isFinite(fa) and std.math.isFinite(fb));
        if (@abs(fa - fb) <= 1e-3) continue;
        try testing.expect(@abs(bf16Ordered(ba) - bf16Ordered(bb)) <= 1);
    }
}

test "mistral5_macro: TestShardWriter emits safetensors shard and consolidated index" {
    const allocator = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var shard = TestShardWriter{ .allocator = allocator };
    defer shard.deinit();
    const payload = [_]u8{ 1, 2, 3, 4 };
    try shard.add("layers.0.experts.0.w1.weight", "U8", &.{ 2, 2 }, &payload);
    try shard.write(io, tmp.dir, "test-00001.safetensors");

    const idx_raw = try tmp.dir.readFileAlloc(io, types.index_name, allocator, .limited(64 * 1024));
    defer allocator.free(idx_raw);
    try testing.expectEqualStrings("{\"weight_map\":{\"layers.0.experts.0.w1.weight\":\"test-00001.safetensors\"}}", idx_raw);
}

fn randBf16Arr(allocator: std.mem.Allocator, rng: std.Random, shape: []const c_int, scale: f32) !Arr {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const buf = try allocator.alloc(f32, n);
    defer allocator.free(buf);
    for (buf) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * scale;
    const f32_a = try api.newData(buf.ptr, shape, .float32);
    defer api.free(f32_a);
    return api.astype(f32_a, .bfloat16);
}

fn randF32Arr(allocator: std.mem.Allocator, rng: std.Random, shape: []const c_int, scale: f32) !Arr {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const buf = try allocator.alloc(f32, n);
    defer allocator.free(buf);
    for (buf) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * scale;
    return api.newData(buf.ptr, shape, .float32);
}

fn denseLinBf16(allocator: std.mem.Allocator, rng: std.Random, out_d: c_int, in_d: c_int, scale: f32) !@import("mistral5_weights.zig").DenseLin {
    return .{ .weight = try randBf16Arr(allocator, rng, &.{ out_d, in_d }, scale), .mode = .bf16 };
}

fn freeDenseLin(d: @import("mistral5_weights.zig").DenseLin) void {
    api.free(d.weight);
    api.free(d.scales);
}

fn freeWideConn(c: @import("mistral5_weights.zig").WideConnW) void {
    api.free(c.read_logit);
    api.free(c.write_logit);
    api.free(c.retention_logit);
}

fn makeWideConn(allocator: std.mem.Allocator, rng: std.Random) !@import("mistral5_weights.zig").WideConnW {
    return .{
        .read_logit = try randF32Arr(allocator, rng, &.{3}, 0.5),
        .write_logit = try randF32Arr(allocator, rng, &.{3}, 0.5),
        .retention_logit = try randF32Arr(allocator, rng, &.{3}, 0.5),
    };
}

test "mistral5_macro: StreamEngine.routedLatentGrouped multi-wave parity vs solo across dense and ragged MXFP4" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const allocator = testing.allocator;
    const io = testing.io;
    const E: usize = 16;
    const L: usize = 64;
    const H: usize = 64;
    const top_k: usize = 4;
    const opts = moe_mod.RouteOpts{ .bias_on_score = true, .routed_scale = 2.0, .top_k = top_k, .clamp_scale = 16.0 };

    // 1. Dense MXFP4 multi-wave (slots = 4 < unique <= 16) across K = 3 chunks (lens 6, 6, 4).
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var prng = std.Random.DefaultPrng.init(0x5150_AAA1);
        const rng = prng.random();

        var shard = TestShardWriter{ .allocator = allocator };
        defer shard.deinit();
        const w1_sz = H * (L / 2);
        const ws1_sz = H * (L / 32);
        const w2_sz = L * (H / 2);
        const ws2_sz = L * (H / 32);
        const buf_w1 = try allocator.alloc(u8, w1_sz);
        defer allocator.free(buf_w1);
        const buf_ws1 = try allocator.alloc(u8, ws1_sz);
        defer allocator.free(buf_ws1);
        const buf_w2 = try allocator.alloc(u8, w2_sz);
        defer allocator.free(buf_w2);
        const buf_ws2 = try allocator.alloc(u8, ws2_sz);
        defer allocator.free(buf_ws2);

        var key_buf: [96]u8 = undefined;
        for (0..E) |e| {
            rng.bytes(buf_w1);
            rng.bytes(buf_w2);
            for (buf_ws1) |*s| s.* = 124 + (rng.int(u8) % 4);
            for (buf_ws2) |*s| s.* = 124 + (rng.int(u8) % 4);
            try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w1.weight", .{e}), "U8", &.{ H, L / 2 }, buf_w1);
            try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w1.weight_scale", .{e}), "U8", &.{ H, L / 32 }, buf_ws1);
            try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w2.weight", .{e}), "U8", &.{ L, H / 2 }, buf_w2);
            try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w2.weight_scale", .{e}), "U8", &.{ L, H / 32 }, buf_ws2);
        }
        try shard.write(io, tmp.dir, "dense-00001.safetensors");
        const model_dir = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer allocator.free(model_dir);

        var c: cfg.Config = .{
            .dim = 128,
            .n_sublayers = 2,
            .n_blocks = 1,
            .head_dim = 256,
            .hidden_dim = 128,
            .n_heads = 2,
            .n_kv_heads = 1,
            .norm_eps = 1e-5,
            .vocab_size = 64,
            .max_pos = 128,
            .clamp_scale = 16.0,
            .unemb_fp32 = true,
            .wide_res = .{},
            .gdp = .{},
            .dsa = .{},
            .num_moe_blocks = 1,
            .moe = .{ .num_experts = E, .top_k = top_k, .latent_dim = L, .expert_hidden_dim = H },
            .mtp = null,
        };
        c.layers_buf[0] = .{ .mixer = .gdp, .ffn = .moe };

        const eng_solo = try stream_mod.StreamEngine.init(allocator, io, model_dir, &c, 4, 0);
        defer eng_solo.deinit();
        const eng_grp = try stream_mod.StreamEngine.init(allocator, io, model_dir, &c, 4, 0);
        defer eng_grp.deinit();

        const lens = [_]usize{ 6, 6, 4 };
        var latents: [3]Arr = undefined;
        var logits: [3]Arr = undefined;
        var route_ids: [3]Arr = undefined;
        var route_wts: [3]Arr = undefined;
        var host_ids: [3][]u32 = undefined;
        const bias = try randF32Arr(allocator, rng, &.{@intCast(E)}, 0.1);
        defer api.free(bias);
        const norm = try randBf16Arr(allocator, rng, &.{@intCast(L)}, 1.0);
        defer api.free(norm);

        for (lens, 0..) |t_k, k| {
            latents[k] = try randBf16Arr(allocator, rng, &.{ @intCast(t_k), @intCast(L) }, 0.5);
            logits[k] = try randF32Arr(allocator, rng, &.{ @intCast(t_k), @intCast(E) }, 1.0);
            const rr = try moe_mod.router(logits[k], bias, opts);
            route_ids[k] = rr[0];
            route_wts[k] = rr[1];
            try api.evalAll(&.{ latents[k], logits[k], route_ids[k], route_wts[k] });
            host_ids[k] = try allocator.dupe(u32, try api.data(u32, route_ids[k]));
        }
        defer for (0..3) |k| {
            api.free(latents[k]);
            api.free(logits[k]);
            api.free(route_ids[k]);
            api.free(route_wts[k]);
            allocator.free(host_ids[k]);
        };

        // Solo reference: 3 separate calls to `routedLatent`.
        var solo_outs: [3]Arr = @splat(api.none);
        defer for (solo_outs) |a| api.free(a);
        const solo_waves_before = eng_solo.total_waves;
        for (0..3) |k| {
            eng_solo.beginForward();
            solo_outs[k] = try eng_solo.routedLatent(0, latents[k], logits[k], bias, norm, 1e-5, opts);
            try api.eval(solo_outs[k]);
            eng_solo.finishForward();
        }
        const solo_waves = eng_solo.total_waves - solo_waves_before;
        const solo_fill = eng_solo.stats().fill_bytes;

        // Grouped wave-major execution: 1 call across all 3 chunks.
        var gchunks: [3]stream_mod.StreamEngine.GroupedChunk = undefined;
        for (0..3) |k| gchunks[k] = .{ .latent = latents[k], .host_ids = host_ids[k], .weights = route_wts[k] };
        var grp_sums: [3]Arr = @splat(api.none);
        defer for (grp_sums) |a| api.free(a);
        const grp_waves_before = eng_grp.total_waves;
        eng_grp.beginForward();
        try eng_grp.routedLatentGrouped(0, &gchunks, opts.clamp_scale, &grp_sums);
        var grp_outs: [3]Arr = @splat(api.none);
        defer for (grp_outs) |a| api.free(a);
        for (0..3) |k| {
            grp_outs[k] = try moe_mod.mixNormRotated(grp_sums[k], route_wts[k], norm, 1e-5, @intCast(L), 0, false);
        }
        try api.evalAll(&grp_outs);
        eng_grp.finishForward();
        const grp_waves = eng_grp.total_waves - grp_waves_before;
        const grp_fill = eng_grp.stats().fill_bytes;

        // Grouped must use strictly fewer waves and strictly less SSD fill than 3 solo calls.
        try testing.expect(grp_waves < solo_waves);
        try testing.expect(grp_fill < solo_fill);

        // Numerical parity: BF16 `mixNorm` output within <= 1 BF16 ULP (or 1e-3 near zero).
        for (0..3) |k| try expectBf16Close(solo_outs[k], grp_outs[k]);
    }

    // 2. Ragged MXFP4 multi-wave (Mode 0, varying heights + dead expert 0, slots = 4 < E = 16) across K = 3 chunks.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var prng = std.Random.DefaultPrng.init(0x5150_BBB2);
        const rng = prng.random();

        const max_H: usize = 128;
        const heights = [E]u32{ 0, 32, 64, 96, 128, 32, 96, 64, 128, 32, 64, 96, 128, 32, 64, 96 };
        var shard = TestShardWriter{ .allocator = allocator };
        defer shard.deinit();
        var offsets: [E + 1]u64 = undefined;
        var byte_cursor: u64 = 0;
        var key_buf: [128]u8 = undefined;
        for (0..E) |e| {
            offsets[e] = byte_cursor;
            const h: usize = heights[e];
            // w1 + w1_mode + w1_scale (mode 0)
            const w1 = try allocator.alloc(u8, h * (L / 2));
            defer allocator.free(w1);
            rng.bytes(w1);
            const ws1 = try allocator.alloc(u8, h * (L / 32));
            defer allocator.free(ws1);
            for (ws1) |*s| s.* = 125 + (rng.int(u8) % 3);
            try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w1.weight", .{e}), "U8", &.{ h, L / 2 }, w1);
            try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w1.weight_scale.mode", .{e}), "U8", &.{1}, &.{0});
            try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w1.weight_scale", .{e}), "U8", &.{ h, L / 32 }, ws1);
            byte_cursor += w1.len + 1 + ws1.len;
            // w2 + w2_mode + w2_scale (mode 0)
            const w2 = try allocator.alloc(u8, L * (h / 2));
            defer allocator.free(w2);
            rng.bytes(w2);
            const ws2 = try allocator.alloc(u8, L * (h / 32));
            defer allocator.free(ws2);
            for (ws2) |*s| s.* = 125 + (rng.int(u8) % 3);
            try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w2.weight", .{e}), "U8", &.{ L, h / 2 }, w2);
            try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w2.weight_scale.mode", .{e}), "U8", &.{1}, &.{0});
            try shard.add(try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.w2.weight_scale", .{e}), "U8", &.{ L, h / 32 }, ws2);
            byte_cursor += w2.len + 1 + ws2.len;
        }
        offsets[E] = byte_cursor;
        try shard.add("layers.0.experts.expert_h", "U32", &.{E}, std.mem.sliceAsBytes(&heights));
        try shard.add("layers.0.experts.offsets", "U64", &.{E + 1}, std.mem.sliceAsBytes(&offsets));
        try shard.write(io, tmp.dir, "ragged-00001.safetensors");
        const model_dir = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer allocator.free(model_dir);

        var c: cfg.Config = .{
            .dim = 128,
            .n_sublayers = 2,
            .n_blocks = 1,
            .head_dim = 256,
            .hidden_dim = 128,
            .n_heads = 2,
            .n_kv_heads = 1,
            .norm_eps = 1e-5,
            .vocab_size = 64,
            .max_pos = 128,
            .clamp_scale = 16.0,
            .unemb_fp32 = true,
            .wide_res = .{},
            .gdp = .{},
            .dsa = .{},
            .num_moe_blocks = 1,
            .pack = .{ .expert_format = .mxfp4 },
            .moe = .{ .num_experts = E, .top_k = top_k, .latent_dim = L, .expert_hidden_dim = max_H },
            .mtp = null,
        };
        c.layers_buf[0] = .{ .mixer = .gdp, .ffn = .moe };

        const eng_solo = try stream_mod.StreamEngine.init(allocator, io, model_dir, &c, 4, 0);
        defer eng_solo.deinit();
        const eng_grp = try stream_mod.StreamEngine.init(allocator, io, model_dir, &c, 4, 0);
        defer eng_grp.deinit();

        const lens = [_]usize{ 6, 6, 4 };
        var latents: [3]Arr = undefined;
        var logits: [3]Arr = undefined;
        var route_ids: [3]Arr = undefined;
        var route_wts: [3]Arr = undefined;
        var host_ids: [3][]u32 = undefined;
        const bias = try randF32Arr(allocator, rng, &.{@intCast(E)}, 0.1);
        defer api.free(bias);
        const norm = try randBf16Arr(allocator, rng, &.{@intCast(L)}, 1.0);
        defer api.free(norm);

        for (lens, 0..) |t_k, k| {
            latents[k] = try randBf16Arr(allocator, rng, &.{ @intCast(t_k), @intCast(L) }, 0.5);
            logits[k] = try randF32Arr(allocator, rng, &.{ @intCast(t_k), @intCast(E) }, 1.0);
            const rr = try moe_mod.router(logits[k], bias, opts);
            route_ids[k] = rr[0];
            route_wts[k] = rr[1];
            try api.evalAll(&.{ latents[k], logits[k], route_ids[k], route_wts[k] });
            host_ids[k] = try allocator.dupe(u32, try api.data(u32, route_ids[k]));
        }
        defer for (0..3) |k| {
            api.free(latents[k]);
            api.free(logits[k]);
            api.free(route_ids[k]);
            api.free(route_wts[k]);
            allocator.free(host_ids[k]);
        };

        var solo_outs: [3]Arr = @splat(api.none);
        defer for (solo_outs) |a| api.free(a);
        const solo_waves_before = eng_solo.total_waves;
        for (0..3) |k| {
            eng_solo.beginForward();
            solo_outs[k] = try eng_solo.routedLatent(0, latents[k], logits[k], bias, norm, 1e-5, opts);
            try api.eval(solo_outs[k]);
            eng_solo.finishForward();
        }
        const solo_waves = eng_solo.total_waves - solo_waves_before;
        const solo_fill = eng_solo.stats().fill_bytes;

        var gchunks: [3]stream_mod.StreamEngine.GroupedChunk = undefined;
        for (0..3) |k| gchunks[k] = .{ .latent = latents[k], .host_ids = host_ids[k], .weights = route_wts[k] };
        var grp_sums: [3]Arr = @splat(api.none);
        defer for (grp_sums) |a| api.free(a);
        const grp_waves_before = eng_grp.total_waves;
        eng_grp.beginForward();
        try eng_grp.routedLatentGrouped(0, &gchunks, opts.clamp_scale, &grp_sums);
        var grp_outs: [3]Arr = @splat(api.none);
        defer for (grp_outs) |a| api.free(a);
        for (0..3) |k| {
            grp_outs[k] = try moe_mod.mixNormRotated(grp_sums[k], route_wts[k], norm, 1e-5, @intCast(L), 0, false);
        }
        try api.evalAll(&grp_outs);
        eng_grp.finishForward();

        try testing.expect(eng_grp.total_waves - grp_waves_before < solo_waves);
        try testing.expect(eng_grp.stats().fill_bytes < solo_fill);
        for (0..3) |k| try expectBf16Close(solo_outs[k], grp_outs[k]);
    }

    // 3. PAIR1 mixed-rate multi-wave (2 rate groups, slots = 4 < E = 10) across K = 3 chunks.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var prng = std.Random.DefaultPrng.init(0x5150_CCC3);
        const rng = prng.random();

        const p1_E: usize = 10;
        const p1_L: usize = 128;
        const p1_max_H: usize = 256;
        const p1_cols = @import("../pair1_slots.zig").columns;
        const meta_words = [_]u32{ 4, 128, 32, 32, 6, 256, 36, 28 };
        var shard = TestShardWriter{ .allocator = allocator };
        defer shard.deinit();
        try shard.add("layers.0.experts.pair1_meta", "U32", &.{ 2, 4 }, std.mem.sliceAsBytes(&meta_words));

        var key_buf: [128]u8 = undefined;
        const groups = [_]struct { count: usize, h: usize, n1: usize, n2: usize }{
            .{ .count = 4, .h = 128, .n1 = 32, .n2 = 32 },
            .{ .count = 6, .h = 256, .n1 = 36, .n2 = 28 },
        };
        for (groups, 0..) |g, gi| {
            const rates = [_]usize{ g.n1, g.n2 };
            for (rates, 0..) |rate, side| {
                const k_dim = if (side == 0) p1_L else g.h;
                const n_dim = if (side == 0) g.h else p1_L;
                const pm_n = g.count * (n_dim / 32) * (k_dim / 16) * 2 * rate;
                const pm = try allocator.alloc(u16, pm_n);
                defer allocator.free(pm);
                rng.bytes(std.mem.sliceAsBytes(pm));
                try shard.add(
                    try std.fmt.bufPrint(&key_buf, "layers.0.experts.g{d}.{s}", .{ gi, p1_cols[3 * side] }),
                    "U16",
                    &.{ g.count, n_dim / 32, k_dim / 16, 2, rate },
                    std.mem.sliceAsBytes(pm),
                );
                const suh = try allocator.alloc(u16, g.count * k_dim);
                defer allocator.free(suh);
                for (suh) |*v| v.* = if (rng.boolean()) 0x3800 else 0xB800; // +-0.5 f16
                try shard.add(
                    try std.fmt.bufPrint(&key_buf, "layers.0.experts.g{d}.{s}", .{ gi, p1_cols[3 * side + 1] }),
                    "F16",
                    &.{ g.count, k_dim },
                    std.mem.sliceAsBytes(suh),
                );
                const svh = try allocator.alloc(u16, g.count * n_dim);
                defer allocator.free(svh);
                for (svh) |*v| v.* = if (rng.boolean()) 0x3800 else 0xB800;
                try shard.add(
                    try std.fmt.bufPrint(&key_buf, "layers.0.experts.g{d}.{s}", .{ gi, p1_cols[3 * side + 2] }),
                    "F16",
                    &.{ g.count, n_dim },
                    std.mem.sliceAsBytes(svh),
                );
            }
        }
        try shard.write(io, tmp.dir, "pair1-00001.safetensors");
        const model_dir = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer allocator.free(model_dir);

        var c: cfg.Config = .{
            .dim = 128,
            .n_sublayers = 2,
            .n_blocks = 1,
            .head_dim = 256,
            .hidden_dim = 128,
            .n_heads = 2,
            .n_kv_heads = 1,
            .norm_eps = 1e-5,
            .vocab_size = 64,
            .max_pos = 128,
            .clamp_scale = 16.0,
            .unemb_fp32 = true,
            .wide_res = .{},
            .gdp = .{},
            .dsa = .{},
            .num_moe_blocks = 1,
            .pack = .{ .expert_format = .pair1 },
            .moe = .{ .num_experts = p1_E, .top_k = top_k, .latent_dim = p1_L, .expert_hidden_dim = p1_max_H },
            .mtp = null,
        };
        c.layers_buf[0] = .{ .mixer = .gdp, .ffn = .moe };

        const eng_solo = try stream_mod.StreamEngine.init(allocator, io, model_dir, &c, 4, 0);
        defer eng_solo.deinit();
        const eng_grp = try stream_mod.StreamEngine.init(allocator, io, model_dir, &c, 4, 0);
        defer eng_grp.deinit();

        const lens = [_]usize{ 6, 6, 4 };
        var latents: [3]Arr = undefined;
        var logits: [3]Arr = undefined;
        var route_ids: [3]Arr = undefined;
        var route_wts: [3]Arr = undefined;
        var host_ids: [3][]u32 = undefined;
        const bias = try randF32Arr(allocator, rng, &.{@intCast(p1_E)}, 0.1);
        defer api.free(bias);
        const norm = try randBf16Arr(allocator, rng, &.{@intCast(p1_L)}, 1.0);
        defer api.free(norm);

        for (lens, 0..) |t_k, k| {
            latents[k] = try randBf16Arr(allocator, rng, &.{ @intCast(t_k), @intCast(p1_L) }, 0.5);
            logits[k] = try randF32Arr(allocator, rng, &.{ @intCast(t_k), @intCast(p1_E) }, 1.0);
            const rr = try moe_mod.router(logits[k], bias, opts);
            route_ids[k] = rr[0];
            route_wts[k] = rr[1];
            try api.evalAll(&.{ latents[k], logits[k], route_ids[k], route_wts[k] });
            host_ids[k] = try allocator.dupe(u32, try api.data(u32, route_ids[k]));
        }
        defer for (0..3) |k| {
            api.free(latents[k]);
            api.free(logits[k]);
            api.free(route_ids[k]);
            api.free(route_wts[k]);
            allocator.free(host_ids[k]);
        };

        var solo_outs: [3]Arr = @splat(api.none);
        defer for (solo_outs) |a| api.free(a);
        const solo_waves_before = eng_solo.total_waves;
        for (0..3) |k| {
            eng_solo.beginForward();
            solo_outs[k] = try eng_solo.routedLatent(0, latents[k], logits[k], bias, norm, 1e-5, opts);
            try api.eval(solo_outs[k]);
            eng_solo.finishForward();
        }
        const solo_waves = eng_solo.total_waves - solo_waves_before;
        const solo_fill = eng_solo.stats().fill_bytes;

        var gchunks: [3]stream_mod.StreamEngine.GroupedChunk = undefined;
        for (0..3) |k| gchunks[k] = .{ .latent = latents[k], .host_ids = host_ids[k], .weights = route_wts[k] };
        var grp_sums: [3]Arr = @splat(api.none);
        defer for (grp_sums) |a| api.free(a);
        const grp_waves_before = eng_grp.total_waves;
        eng_grp.beginForward();
        try eng_grp.routedLatentGrouped(0, &gchunks, opts.clamp_scale, &grp_sums);
        var grp_outs: [3]Arr = @splat(api.none);
        defer for (grp_outs) |a| api.free(a);
        for (0..3) |k| {
            grp_outs[k] = try moe_mod.mixNormRotated(grp_sums[k], route_wts[k], norm, 1e-5, @intCast(p1_L), 0, false);
        }
        try api.evalAll(&grp_outs);
        eng_grp.finishForward();

        try testing.expect(eng_grp.total_waves - grp_waves_before < solo_waves);
        try testing.expect(eng_grp.stats().fill_bytes < solo_fill);
        for (0..3) |k| try expectBf16Close(solo_outs[k], grp_outs[k]);
    }
}

test "mistral5_macro: end-to-end streamed multi-layer macro prefill matches solo with interior checkpoints and ScopedWideCap unwind" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const allocator = testing.allocator;
    const io = testing.io;
    const W = @import("mistral5_weights.zig");
    const E: usize = 8;
    const L: usize = 64;
    const H: usize = 64;
    const D: usize = 128;
    const top_k: usize = 2;
    const vocab: usize = 32;
    const gdp_heads: u32 = 1;
    const gg = types.GdpGeometry.init(gdp_heads);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var prng = std.Random.DefaultPrng.init(0x5150_7777);
    const rng = prng.random();

    // Write 1 streamed MoE layer (layers.1, since layer 0 is dense) as dense MXFP4 on disk.
    {
        var shard = TestShardWriter{ .allocator = allocator };
        defer shard.deinit();
        const buf_w1 = try allocator.alloc(u8, H * (L / 2));
        defer allocator.free(buf_w1);
        const buf_ws1 = try allocator.alloc(u8, H * (L / 32));
        defer allocator.free(buf_ws1);
        const buf_w2 = try allocator.alloc(u8, L * (H / 2));
        defer allocator.free(buf_w2);
        const buf_ws2 = try allocator.alloc(u8, L * (H / 32));
        defer allocator.free(buf_ws2);
        var key_buf: [96]u8 = undefined;
        for (0..E) |e| {
            rng.bytes(buf_w1);
            rng.bytes(buf_w2);
            for (buf_ws1) |*s| s.* = 124 + (rng.int(u8) % 3);
            for (buf_ws2) |*s| s.* = 124 + (rng.int(u8) % 3);
            try shard.add(try std.fmt.bufPrint(&key_buf, "layers.1.experts.{d}.w1.weight", .{e}), "U8", &.{ H, L / 2 }, buf_w1);
            try shard.add(try std.fmt.bufPrint(&key_buf, "layers.1.experts.{d}.w1.weight_scale", .{e}), "U8", &.{ H, L / 32 }, buf_ws1);
            try shard.add(try std.fmt.bufPrint(&key_buf, "layers.1.experts.{d}.w2.weight", .{e}), "U8", &.{ L, H / 2 }, buf_w2);
            try shard.add(try std.fmt.bufPrint(&key_buf, "layers.1.experts.{d}.w2.weight_scale", .{e}), "U8", &.{ L, H / 32 }, buf_ws2);
        }
        try shard.write(io, tmp.dir, "dense-00001.safetensors");
    }
    const model_dir = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer allocator.free(model_dir);

    // 2-layer synthetic model: layer 0 = GDP + Dense, layer 1 = GDP + Streamed MoE (slots = 3 < E = 8), plus MTP head.
    var c: cfg.Config = .{
        .dim = D,
        .n_sublayers = 4,
        .n_blocks = 2,
        .head_dim = 256,
        .hidden_dim = D,
        .n_heads = 2,
        .n_kv_heads = 1,
        .norm_eps = 1e-5,
        .vocab_size = vocab,
        .max_pos = 128,
        .clamp_scale = 16.0,
        .unemb_fp32 = true,
        .wide_res = .{},
        .dsa = .{},
        .num_gdp_blocks = 2,
        .num_dsa_blocks = 0,
        .num_moe_blocks = 1,
        .gdp = .{ .n_qk_heads = gdp_heads, .n_v_heads = gdp_heads },
        .moe = .{ .num_experts = E, .top_k = top_k, .latent_dim = L, .expert_hidden_dim = H },
        .mtp = .{ .dsa = .{ .n_heads = 4, .head_dim = 128, .fp8_indexer = true, .fp8_kv_cache = true } },
    };
    c.layers_buf[0] = .{ .block_idx = 0, .mixer = .gdp, .ffn = .dense, .mixer_sublayer = 0, .ffn_sublayer = 1 };
    c.layers_buf[1] = .{ .block_idx = 1, .mixer = .gdp, .ffn = .moe, .mixer_sublayer = 1, .ffn_sublayer = 2 };

    const blocks = try allocator.alloc(W.BlockW, 2);
    defer {
        for (blocks) |b| {
            freeWideConn(b.attention_connection);
            api.free(b.attention_norm);
            const g = b.attention.gdp;
            if (g.in_proj) |ip| freeDenseLin(ip);
            freeDenseLin(g.wo);
            api.free(g.conv);
            api.free(g.A_log);
            api.free(g.dt_bias);
            api.free(g.o_norm);
            if (b.ffn_connection) |fc| freeWideConn(fc);
            if (b.ffn_norm) |fnm| api.free(fnm);
            switch (b.ffn) {
                .none => {},
                .dense => |dw| {
                    freeDenseLin(dw.w1);
                    freeDenseLin(dw.w2);
                },
                .moe => |mw| {
                    if (mw.shortcut_read_logit) |a| api.free(a);
                    if (mw.shortcut_moe_pre_norm) |a| api.free(a);
                    freeDenseLin(mw.gate);
                    api.free(mw.router_biases);
                    freeDenseLin(mw.routed_expert_down_proj);
                    freeDenseLin(mw.routed_expert_up_proj);
                    api.free(mw.routed_expert_norm);
                    freeDenseLin(mw.shared_experts.w1);
                    freeDenseLin(mw.shared_experts.w2);
                },
            }
        }
        allocator.free(blocks);
    }

    for (0..2) |li| {
        const g: W.GdpW = .{
            .in_proj = try denseLinBf16(allocator, rng, @intCast(gg.projected + gg.gate_dim), @intCast(D), 0.1),
            .wq = .{ .weight = api.none, .mode = .bf16 },
            .wk = .{ .weight = api.none, .mode = .bf16 },
            .wv = .{ .weight = api.none, .mode = .bf16 },
            .wo = try denseLinBf16(allocator, rng, @intCast(D), @intCast(gg.output_dim), 0.1),
            .wo_gate = .{ .weight = api.none, .mode = .bf16 },
            .w_beta = .{ .weight = api.none, .mode = .bf16 },
            .w_decay = .{ .weight = api.none, .mode = .bf16 },
            .conv = try randBf16Arr(allocator, rng, &.{ @intCast(gg.channels), 4 }, 0.2),
            .A_log = try randF32Arr(allocator, rng, &.{@intCast(gdp_heads)}, 0.1),
            .dt_bias = try randF32Arr(allocator, rng, &.{@intCast(gdp_heads)}, 0.1),
            .o_norm = try randBf16Arr(allocator, rng, &.{types.gdp_dv}, 1.0),
        };
        if (li == 0) {
            blocks[li] = .{
                .attention_connection = try makeWideConn(allocator, rng),
                .attention_norm = try randBf16Arr(allocator, rng, &.{@intCast(D)}, 1.0),
                .attention = .{ .gdp = g },
                .ffn_connection = try makeWideConn(allocator, rng),
                .ffn_norm = try randBf16Arr(allocator, rng, &.{@intCast(D)}, 1.0),
                .ffn = .{ .dense = .{
                    .w1 = try denseLinBf16(allocator, rng, @intCast(D), @intCast(D), 0.1),
                    .w2 = try denseLinBf16(allocator, rng, @intCast(D), @intCast(D), 0.1),
                } },
            };
        } else {
            blocks[li] = .{
                .attention_connection = try makeWideConn(allocator, rng),
                .attention_norm = try randBf16Arr(allocator, rng, &.{@intCast(D)}, 1.0),
                .attention = .{ .gdp = g },
                .ffn_connection = try makeWideConn(allocator, rng),
                .ffn_norm = try randBf16Arr(allocator, rng, &.{@intCast(D)}, 1.0),
                .ffn = .{ .moe = .{
                    .shortcut_read_logit = try randF32Arr(allocator, rng, &.{3}, 0.5),
                    .shortcut_moe_pre_norm = try randBf16Arr(allocator, rng, &.{@intCast(D)}, 1.0),
                    .gate = try denseLinBf16(allocator, rng, @intCast(E), @intCast(D), 0.2),
                    .router_biases = try randF32Arr(allocator, rng, &.{@intCast(E)}, 0.1),
                    .routed_expert_down_proj = try denseLinBf16(allocator, rng, @intCast(L), @intCast(D), 0.1),
                    .routed_expert_up_proj = try denseLinBf16(allocator, rng, @intCast(D), @intCast(L), 0.1),
                    .routed_expert_norm = try randBf16Arr(allocator, rng, &.{@intCast(L)}, 1.0),
                    .shared_experts = .{
                        .w1 = try denseLinBf16(allocator, rng, @intCast(D), @intCast(D), 0.1),
                        .w2 = try denseLinBf16(allocator, rng, @intCast(D), @intCast(D), 0.1),
                    },
                    .bank = .{ .streamed = 0 },
                } },
            };
        }
    }

    const tok_emb = try denseLinBf16(allocator, rng, @intCast(vocab), @intCast(D), 0.5);
    defer freeDenseLin(tok_emb);
    const out_w = try denseLinBf16(allocator, rng, @intCast(vocab), @intCast(D), 0.1);
    defer freeDenseLin(out_w);
    const final_norm = try randBf16Arr(allocator, rng, &.{@intCast(D)}, 1.0);
    defer api.free(final_norm);
    const read_logit = try randF32Arr(allocator, rng, &.{3}, 0.5);
    defer api.free(read_logit);

    // Synthetic MTP head weights for `prime_only` handover & interior checkpoint `aux_state` parity.
    const mtp_w = W.MtpW{
        .linear = try denseLinBf16(allocator, rng, @intCast(D), @intCast(2 * D), 0.1),
        .norm = try randBf16Arr(allocator, rng, &.{@intCast(D)}, 1.0),
        .norm_e = try randBf16Arr(allocator, rng, &.{@intCast(D)}, 1.0),
        .norm_h = try randBf16Arr(allocator, rng, &.{@intCast(D)}, 1.0),
        .attention_norm = try randBf16Arr(allocator, rng, &.{@intCast(D)}, 1.0),
        .attention = .{
            .wq = .{ .weight = api.none },
            .wk = try denseLinBf16(allocator, rng, 256, @intCast(D), 0.1),
            .wv = try denseLinBf16(allocator, rng, 256, @intCast(D), 0.1),
            .wo = .{ .weight = api.none },
            .indexer = .{
                .wq_b = .{ .weight = api.none },
                .wk = try denseLinBf16(allocator, rng, 128, @intCast(D), 0.1),
                .weights_proj = .{ .weight = api.none },
                .k_norm = try randBf16Arr(allocator, rng, &.{128}, 1.0),
                .k_norm_bias = try randBf16Arr(allocator, rng, &.{128}, 0.1),
                .q_input_norm = api.none,
                .q_input_norm_bias = api.none,
            },
        },
        .ffn_norm = api.none,
        .moe = .{
            .shortcut_moe_pre_norm = null,
            .shortcut_read_logit = null,
            .gate = .{ .weight = api.none },
            .router_biases = api.none,
            .routed_expert_down_proj = .{ .weight = api.none },
            .routed_expert_norm = api.none,
            .routed_expert_up_proj = .{ .weight = api.none },
            .shared_experts = .{ .w1 = .{ .weight = api.none }, .w2 = .{ .weight = api.none } },
            .bank = .{ .streamed = 0 },
        },
    };
    defer {
        freeDenseLin(mtp_w.linear);
        api.free(mtp_w.norm);
        api.free(mtp_w.norm_e);
        api.free(mtp_w.norm_h);
        api.free(mtp_w.attention_norm);
        freeDenseLin(mtp_w.attention.wk);
        freeDenseLin(mtp_w.attention.wv);
        freeDenseLin(mtp_w.attention.indexer.wk);
        api.free(mtp_w.attention.indexer.k_norm);
        api.free(mtp_w.attention.indexer.k_norm_bias);
    }

    const eng_solo = try stream_mod.StreamEngine.init(allocator, io, model_dir, &c, 3, 0);
    defer eng_solo.deinit();
    const eng_macro = try stream_mod.StreamEngine.init(allocator, io, model_dir, &c, 3, 0);
    defer eng_macro.deinit();

    var m_solo: model.Model = .{
        .allocator = allocator,
        .config = c,
        .storage = trunk.Weights.init(allocator),
        .weights = .{ .tok_embeddings = tok_emb, .blocks = blocks, .read_logit = read_logit, .norm = final_norm, .output = out_w, .mtp = mtp_w, .has_vision = false },
        .stream = eng_solo,
        .s = api.stream(),
        .mtp_enabled = true,
        .own = .{ .spec = state.Spec.fromConfig(&c), .dim = D, .limit = 128, .mtp_enabled = true, .is_own = true },
    };
    defer m_solo.own.deinit();

    var m_macro: model.Model = .{
        .allocator = allocator,
        .config = c,
        .storage = trunk.Weights.init(allocator),
        .weights = .{ .tok_embeddings = tok_emb, .blocks = blocks, .read_logit = read_logit, .norm = final_norm, .output = out_w, .mtp = mtp_w, .has_vision = false },
        .stream = eng_macro,
        .s = api.stream(),
        .mtp_enabled = true,
        .own = .{ .spec = state.Spec.fromConfig(&c), .dim = D, .limit = 128, .mtp_enabled = true, .is_own = true },
    };
    defer m_macro.own.deinit();

    const prompt_u32 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const prompt_i32 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const next_tok = [_]u32{13};

    // Solo: 3 chunks of 4 rows, capturing GDP state and MTP hidden (`aux_state`) after chunk 0 (pos=4).
    var solo_cp4: [2]Arr = @splat(api.none);
    var solo_h4: Arr = api.none;
    defer {
        for (solo_cp4) |a| api.free(a);
        api.free(solo_h4);
    }
    for (0..3) |chunk_i| {
        const sub = prompt_u32[chunk_i * 4 ..][0..4];
        const h = try m_solo.forward(&m_solo.own, sub, null, .hidden);
        api.free(h);
        if (chunk_i == 0) {
            solo_cp4[0] = try api.copyOwned(m_solo.own.cache.gdpSlice()[0].state);
            solo_cp4[1] = try api.copyOwned(m_solo.own.cache.gdpSlice()[1].state);
            solo_h4 = try api.copyOwned(m_solo.own.hidden);
        }
    }
    const solo_h12 = try api.copyOwned(m_solo.own.hidden);
    defer api.free(solo_h12);
    const solo_mtp_kv = try api.copyOwned(m_solo.own.cache.dsaSlice()[0].kv);
    defer api.free(solo_mtp_kv);
    const solo_mtp_idx = try api.copyOwned(m_solo.own.cache.dsaSlice()[0].index);
    defer api.free(solo_mtp_idx);
    const solo_logits = try m_solo.forward(&m_solo.own, &next_tok, null, .last);
    defer api.free(solo_logits);
    try api.eval(solo_logits);

    // Macro: 1 grouped pass of 12 rows at width=4 with interior checkpoint grid=4 -> captures pos=4 and pos=8.
    var xfm: Trunk = undefined;
    xfm.arch = .mistral5;
    xfm.config = .{ .model_type = "mistral5", .expert_streaming = true, .expert_resident = false };
    cfg.Config.set(&xfm.config, c);
    xfm.arch_state = .{};
    xfm.suppress_mask = null;
    xfm.imatrix = null;
    xfm.cooler_budget = .{};
    defer api.engine.forgetSlot(&xfm.cooler_budget);
    state.of(&xfm).model = @ptrCast(&m_macro);

    var cache = try trunk.KVCache.init(allocator, 0);
    defer cache.deinit();
    var moe_offset: usize = 0;
    var cap: MacroCapture = .{ .allocator = allocator, .want_hidden = false, .point_grid = 4, .base = 0 };
    defer cap.deinit();
    var ctx: ForwardCtx = .{
        .cache = &cache,
        .moe_seq_offset = &moe_offset,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
        .macro_capture = &cap,
    };

    try forwardWithWidth(&xfm, &m_macro, &m_macro.own, &ctx, &prompt_i32, 4);
    try testing.expect(!xfm.cooler_budget.wide);
    try testing.expect(xfm.cooler_budget.cap == null);
    try testing.expectEqual(@as(usize, 12), m_macro.own.cache.pos);
    try testing.expectEqual(@as(usize, 12), cache.step);
    try testing.expectEqual(@as(usize, 12), moe_offset);
    try testing.expectEqual(@as(usize, 2), cap.points.items.len);
    try testing.expectEqual(@as(usize, 4), cap.points.items[0].pos);
    try testing.expectEqual(@as(usize, 8), cap.points.items[1].pos);

    // Interior checkpoint at pos=4 matches solo GDP state on both layers AND MTP hidden `aux_state`.
    try testing.expect(cap.points.items[0].lean);
    for (0..2) |li| {
        try testing.expect(cap.points.items[0].layers[li].initialized);
        const s_data = try api.data(f32, solo_cp4[li]);
        const m_data = try api.data(f32, cap.points.items[0].layers[li].ssm_state);
        try testing.expectEqual(s_data.len, m_data.len);
        var max_diff: f32 = 0;
        for (s_data, m_data) |a, b| max_diff = @max(max_diff, @abs(a - b));
        try testing.expect(max_diff <= 1e-4);
    }
    try expectBf16Close(solo_h4, cap.points.items[0].layers[0].aux_state);

    // Final MTP handover: `r.hidden` and primed MTP KV rows match solo prefill.
    {
        try expectBf16Close(solo_h12, m_macro.own.hidden);

        // Primed MTP KV & index rows [0..11) (positions 0..10, since pos=0 has no prev hidden).
        const sk = try types.rows(solo_mtp_kv, 0, 11);
        defer api.free(sk);
        const mk = try types.rows(m_macro.own.cache.dsaSlice()[0].kv, 0, 11);
        defer api.free(mk);
        const si = try types.rows(solo_mtp_idx, 0, 11);
        defer api.free(si);
        const mi = try types.rows(m_macro.own.cache.dsaSlice()[0].index, 0, 11);
        defer api.free(mi);
        try api.evalAll(&.{ sk, mk, si, mi });
        try testing.expectEqual(api.size(sk), api.size(mk));
        try testing.expectEqual(api.size(si), api.size(mi));
        const Row = @import("mistral5_slab_layout.zig").Row;
        const sk_b = try api.data(u8, sk);
        const mk_b = try api.data(u8, mk);
        try testing.expectEqual(@as(usize, 11 * @sizeOf(Row)), sk_b.len);
        try testing.expectEqual(sk_b.len, mk_b.len);
        for (0..11) |ri| {
            var ra: Row = undefined;
            var rb: Row = undefined;
            @memcpy(std.mem.asBytes(&ra), sk_b[ri * @sizeOf(Row) ..][0..@sizeOf(Row)]);
            @memcpy(std.mem.asBytes(&rb), mk_b[ri * @sizeOf(Row) ..][0..@sizeOf(Row)]);
            for (0..256) |ci| {
                const ka = @as(f32, @floatFromInt(ra.k[ci])) * @as(f32, @floatCast(ra.k_scales[ci / 16]));
                const kb = @as(f32, @floatFromInt(rb.k[ci])) * @as(f32, @floatCast(rb.k_scales[ci / 16]));
                const va = @as(f32, @floatFromInt(ra.v[ci])) * @as(f32, @floatCast(ra.v_scales[ci / 16]));
                const vb = @as(f32, @floatFromInt(rb.v[ci])) * @as(f32, @floatCast(rb.v_scales[ci / 16]));
                try testing.expect(@abs(ka - kb) <= 2e-2);
                try testing.expect(@abs(va - vb) <= 2e-2);
            }
        }
    }

    // Next-token logits after macro prefill match solo prefill.
    const macro_logits = try m_macro.forward(&m_macro.own, &next_tok, null, .last);
    defer api.free(macro_logits);
    try api.eval(macro_logits);
    const sl = try api.data(f32, solo_logits);
    const ml = try api.data(f32, macro_logits);
    try testing.expectEqual(sl.len, ml.len);
    var logit_diff: f32 = 0;
    for (sl, ml) |a, b| logit_diff = @max(logit_diff, @abs(a - b));
    try testing.expect(logit_diff <= 5e-3);

    // A group of more than four narrow sub-chunks leaves the same hidden and logits.
    cache.step = 0;
    moe_offset = 0;
    ctx.macro_capture = null;
    try forwardWithWidth(&xfm, &m_macro, &m_macro.own, &ctx, &prompt_i32, 2);
    try expectBf16Close(solo_h12, m_macro.own.hidden);
    const narrow_logits = try m_macro.forward(&m_macro.own, &next_tok, null, .last);
    defer api.free(narrow_logits);
    try api.eval(narrow_logits);
    for (try api.data(f32, solo_logits), try api.data(f32, narrow_logits)) |a, b| try testing.expect(@abs(a - b) <= 5e-3);

    // Error unwind: invalid token ID fails cleanly and lifts ScopedWideCap without leaking.
    cache.step = 0;
    var bad_ids = [_]i32{ 1, 2, @intCast(vocab), 4, 5, 6, 7, 8 };
    ctx.macro_capture = null;
    try expectError(error.InvalidMistral5Input, forwardWithWidth(&xfm, &m_macro, &m_macro.own, &ctx, &bad_ids, 4));
    try testing.expect(!xfm.cooler_budget.wide);
    try testing.expect(xfm.cooler_budget.cap == null);
    try testing.expectEqual(@as(usize, 0), m_macro.own.cache.pos);
}

test "mistral5_macro: a group halves its sub-chunk until headroom holds the most rows" {
    // Headroom for `rows` rows of buffers beside one sub-chunk of scratch that is half a sub-chunk's rows.
    const Fake = struct {
        rows: usize,
        pub fn chunks(self: @This(), sub: usize) usize {
            return @max(1, @min(MAX_CHUNKS, (self.rows -| sub * 4) / sub));
        }
    };
    const t = std.testing;
    try t.expectEqual(Group{ .sub = 4096, .rows = 16384 }, pickGroup(4096, 16384, Fake{ .rows = 32768 }));
    try t.expectEqual(Group{ .sub = 2048, .rows = 16384 }, pickGroup(4096, 16384, Fake{ .rows = 24576 }));
    try t.expectEqual(Group{ .sub = 1024, .rows = 8192 }, pickGroup(4096, 16384, Fake{ .rows = 12288 }));
    try t.expectEqual(Group{ .sub = 4096, .rows = 4096 }, pickGroup(4096, 16384, Fake{ .rows = 8192 }));
    // Odd widths are never split.
    try t.expectEqual(Group{ .sub = 3001, .rows = 3001 }, pickGroup(3001, 12004, Fake{ .rows = 6002 }));
}

pub fn testShardAdd(a: std.mem.Allocator) !void {
    var writer: TestShardWriter = .{ .allocator = a };
    defer writer.deinit();
    try writer.add("weight", "U8", &.{4}, "data");
    try writer.add("bias", "F32", &.{2}, "01234567");
}
