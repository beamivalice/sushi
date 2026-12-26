//! DeepSeek-V4.1-Flash (`deepseek_v41`) model coordinator: `Model` state, weight load orchestration,
//! per-request / seat lifecycle, single-request forward pass (`extend`, `extendSpan`, `extendVision`,
//! `extendAhead`, `extendState`, `block`), CED replay, and DSpark main-stream commit / calibration.
//!
//! Tier-2 coordinator of the `src/dsv41/` model split: delegates weights/load/HC helpers to
//! `dsv41_weights.zig` (Tier 0), MLA attention/compression/indexer to `dsv41_mla.zig` (Tier 1), and
//! MoE/router/Engram/pipeline/settle to `dsv41_moe.zig` (Tier 1). Higher orchestrators live in
//! `dsv41_forward.zig`, `dsv41_snapshot.zig`, and `dsv41_warm.zig` (Tier 3) with zero facade re-exports.
const std = @import("std");
const types = @import("dsv41_types.zig");
const mlx = @import("../tensor.zig");
const arm_trial = @import("../arm_trial.zig");
const arch_seats = @import("../arch/prefix_controller.zig");
const log = @import("../log.zig");
const timeline = @import("../timeline_trace.zig");
const build_options = @import("build_options");
const cfg_mod = @import("dsv41_config.zig");
pub const cfg_mod_max_engram = cfg_mod.max_engram;
const sc_mod = @import("dsv41_scope.zig");
const qat_mod = @import("dsv41_qat.zig");
const kernels = @import("dsv41_kernels.zig");
const engram = @import("dsv41_engram.zig");
const owned_mod = @import("../owned_weights.zig");
const model_weights = @import("../model_weights.zig");
const exl3 = @import("sushi_trellis");
const transient_peak = @import("../transient_peak.zig");
const store_mod = @import("dsv41_store.zig");
pub const loop_mod = @import("dsv41_loop.zig");
pub const lora_mod = @import("dsv41_lora.zig");
const loop_ops = @import("../tensor/loop_ops.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const tp = @import("../tp_types.zig");
const w_mod = @import("dsv41_weights.zig");
const mla = @import("dsv41_mla.zig");
const moe_mod = @import("dsv41_moe.zig");

const A = sc_mod.A;
const S = sc_mod.S;
const Scope = sc_mod.Scope;
const none = sc_mod.none;
const dim = sc_mod.dim;
const ci = sc_mod.ci;
const evalAll = sc_mod.evalAll;
const Config = cfg_mod.Config;

const Ring = store_mod.Ring;
const LState = store_mod.LState;
const State = store_mod.State;

const SPAN = w_mod.SPAN;
const NARROW_ROWS = w_mod.NARROW_ROWS;
const Lin = w_mod.Lin;
const BankSet = w_mod.BankSet;
const Layer = w_mod.Layer;
const Opts = w_mod.Opts;
const Want = w_mod.Want;
const Profile = w_mod.Profile;
const InitBatch = w_mod.InitBatch;
const Shared = w_mod.Shared;
const Unresolved = w_mod.Unresolved;
const Expand = w_mod.Expand;
const HcPrev = w_mod.HcPrev;

const RideSplit = mla.RideSplit;
const AttnSeg = mla.AttnSeg;
const DsKeys = mla.DsKeys;

/// The inputs a calibration capture reads off a forward, by the linears that consume them.
pub const TapKind = types.TapKind;

/// Reads a forward without changing it. Handles are valid for the call only; a sink that keeps one copies it.
pub const Tap = types.Tap;

/// The profile when it times this chunk (wide chunks only: decode keeps its schedule).
fn prof(m: *const Model, rows: usize) ?*Profile {
    return w_mod.profFor(m.profile, rows);
}

/// Whether the fused Metal kernels run on `sc` for `m`.
pub fn fusedOn(sc: *const Scope, m: *const Model) bool {
    return m.fused and mlx.streamIsGpu(sc.s);
}

fn tapInput(m: *const Model, layer: usize, kind: TapKind, x: A) !void {
    if (m.tap) |t| try t.callInput(layer, kind, x);
}

pub const Loop = types.Loop;

pub const Model = types.Model;

pub fn deinitModel(self: *Model) void {
    moe_mod.drainQuietly(self.pipeCtx(), null);
    projection.dropSide(1);
    if (self.adaptive_modes) |modes| modes.release(self);
    if (self.route_stats) |stats| {
        if (stats.visits != 0) stats.report();
        self.gpa.free(stats.counts);
        self.gpa.destroy(stats);
    }
    if (self.profile) |pf| self.gpa.destroy(pf);
    if (self.dec_state) |*st| st.deinit();
    if (self.bound) |r| {
        if (r.state) |*st| st.deinit();
        r.state = null;
        r.model = null;
    }
    for (self.seats) |*seat| {
        if (seat.req.state) |*st| st.deinit();
        // A request that outlives the model frees the state it holds itself, and parks on nothing.
        if (seat.holder) |r| {
            // The runtime abandons its open slots on destruction. The holder must not free one later.
            if (r.state) |*st| {
                st.offload_slot = null;
                st.offload_rt = null;
            }
            r.seat = null;
            r.model = null;
        }
    }
    self.gpa.free(self.seats);
    self.seats = &.{};
    if (self.kv_offload) |rt| {
        rt.destroy();
        self.kv_offload = null;
    }
    self.dropAhead();
    if (self.engram_pool) |pool| pool.destroy();
    self.gpa.free(self.engram_prefetch_ids);
    self.engram_prefetch_ids = &.{};
    for (self.engrams) |*e| w_mod.closeEngram(e);
    self.gpa.free(self.engrams);
    self.gpa.free(self.token_map);
    switch (self.experts) {
        .resident => |r| self.gpa.free(r),
        .hook => {},
    }
    if (self.dspark) |ds| {
        self.gpa.free(ds.banks);
        for (ds.stq) |*rb| rb.deinit();
        self.gpa.free(ds.stq);
    }
    self.freeLogitsBlocks();
    if (self.suppress_slice) |a| _ = mlx.mlx_array_free(a);
    self.suppress_slice = null;
    self.suppress_src = null;
    self.freeFullMarkovHead();
    if (self.ids_fixed) |a| _ = mlx.mlx_array_free(a);
    if (self.placeholder) |a| _ = mlx.mlx_array_free(a);
    self.freePassFixed();
    if (self.recorded) |p| {
        p.deinit();
        self.gpa.destroy(p);
        self.recorded = null;
    }
    if (self.plans) |p| {
        p.deinit();
        self.gpa.destroy(p);
        self.plans = null;
    }
    self.freeLoop();
    for (self.owned.items) |x| _ = mlx.mlx_array_free(x);
    self.owned.deinit(self.gpa);
    self.gpa.free(self.layers);
    self.gpa.destroy(self);
}

/// Builds the model from `weights` (the resident tensors, `source.loadResident`); `dir_path` holds the
/// Engram tables. The weight map is emptied of every tensor the model takes.
pub fn init(gpa: std.mem.Allocator, cfg: Config, weights: *model_weights.Weights, dir_path: []const u8, s: S, opts: Opts) !*Model {
    if (opts.adaptive_tp and opts.tp_plan != null) return error.Dsv41AdaptiveRequiresResidentStq;
    const m = try gpa.create(Model);
    m.* = .{
        .gpa = gpa,
        .s = s,
        .cfg = cfg,
        .lookup_spec = opts.lookup_spec and !opts.dspark,
        .adaptive_tp = opts.adaptive_tp,
        .act = opts.act,
        .qat_on = opts.qat,
        .embed = .{ .w = none },
        .head = .{ .w = none },
        .norm = none,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
        .drop = opts.drop,
    };
    errdefer m.deinit();
    const guard_raw = if (std.c.getenv("SUSHI_DSV41_NON_BOS_GUARD")) |p| std.mem.sliceTo(p, 0) else null;
    const guard_on = cfg_mod.guardEnabledWith(guard_raw);
    if (cfg.non_bos_mask.has_any and !guard_on) {
        m.cfg.non_bos_mask = .{ .explicit = cfg.non_bos_mask.explicit };
    }
    if (optInSwitchOn("SUSHI_DSV41_ROUTE_STATS")) {
        const counts = try gpa.alloc(u32, cfg.experts);
        errdefer gpa.free(counts);
        m.route_stats = try gpa.create(RouteStats);
        m.route_stats.?.* = .{ .counts = counts };
    }
    var batch: InitBatch = .{};
    m.init_batch = &batch;
    defer {
        m.init_batch = null;
        batch.deinit(gpa);
    }
    const c = &m.cfg;
    if (opts.tp_plan) |pl| {
        if (pl.headShardActive()) {
            const hr = try pl.headRange();
            m.vocab_lo = hr.lo * 128;
            m.vocab_hi = hr.hi * 128;
            m.head_plan = pl;
        } else {
            m.vocab_lo = 0;
            m.vocab_hi = c.vocab;
        }
        m.route_spec = false;
    } else {
        m.vocab_lo = 0;
        m.vocab_hi = c.vocab;
    }
    var lc = m.loadCtx();
    lc.engram_policy = opts.engram_policy;
    m.embed = try w_mod.loadEmbed(&lc, weights);
    m.head = if (try w_mod.loadStq(&lc, weights, "head")) |q|
        .{ .w = none, .stq = q }
    else blk: {
        try w_mod.expectRank(try w_mod.getW(weights, "head.weight"), 2);
        break :blk .{ .w = try w_mod.loadDense(&lc, weights, "head.weight", .float32) };
    };
    m.norm = try w_mod.loadDense(&lc, weights, "norm.weight", m.act);
    const expected_head = if (m.vocabSharded()) m.localVocab() else c.vocab;
    if (m.embed.vocab() != c.vocab or m.head.outDim() != expected_head) {
        log.err("deepseek_v41: embed/head have {d} / {d} rows, expected {d} / {d}\n", .{ m.embed.vocab(), m.head.outDim(), c.vocab, expected_head });
        return error.Dsv41WeightLayout;
    }
    var freqs: [256]f32 = undefined;
    const half = c.rope_dim / 2;
    if (c.rope_dim % 2 != 0 or half == 0 or half > freqs.len) return error.UnsupportedDsv41Config;
    qat_mod.invFreqs(freqs[0..half], c.rope_dim, 0, c.rope_theta, 1, c.beta_fast, c.beta_slow);
    m.rope_plain.freqs = try lc.own(try mlx.newData(&freqs, &[_]c_int{ci(half)}, .float32));
    qat_mod.invFreqs(freqs[0..half], c.rope_dim, c.yarn_orig, c.compress_rope_theta, c.yarn_factor, c.beta_fast, c.beta_slow);
    m.rope_yarn.freqs = try lc.own(try mlx.newData(&freqs, &[_]c_int{ci(half)}, .float32));

    // Overlap Engram RAM-resident e8m0 scale `pread`s on a background thread while the main thread
    // builds all layers, expert banks, and DSpark; joined cleanly in `initEngramWithPreload` or
    // cancelled/cleaned up on any error teardown.
    const engram_preload: ?*w_mod.EngramPreload = if (c.engram.n > 0)
        try w_mod.EngramPreload.start(gpa, c.engram, dir_path, lc.engramPolicy())
    else
        null;
    defer if (engram_preload) |ep| ep.deinit();

    m.layers = try gpa.alloc(Layer, c.layers);
    @memset(m.layers, std.mem.zeroes(Layer));
    var auto_1214_fingerprint = false;
    var auto_1214_experts: usize = 0;
    var auto_1214_layers: usize = 0;
    for (0..c.layers) |li| {
        m.layers[li] = try w_mod.loadLayer(&lc, weights, "layers", li, li);
        // When `config.json` did not explicitly declare `non_bos_expert_mask`, probe layer 0's
        // already-loaded `hc_attn_fn` head SHA-256 (0 extra I/O) and match each of the 22 BOS-spine
        // `gate.weight` rows by their permutation-invariant BF16 row hash on layers 15..37.
        if (li == 0 and guard_on and !c.non_bos_mask.explicit and !c.non_bos_mask.has_any and
            c.layers == 40 and c.experts == 384 and (c.bos_token_id orelse c.vocab) < c.vocab)
        {
            const head_f32 = try sc_mod.hostF32(m.layers[0].hc_attn.fn_w);
            if (cfg_mod.NonBosMask.matches1214Head(std.mem.sliceAsBytes(head_f32))) {
                auto_1214_fingerprint = true;
            }
        }
        if (auto_1214_fingerprint and cfg_mod.NonBosMask.has1214Targets(li)) {
            const gw = m.layers[li].gate_w;
            if (mlx.mlx_array_dtype(gw) == .bfloat16 and mlx.mlx_array_ndim(gw) == 2 and
                dim(gw, 0) == c.experts and dim(gw, 1) * @sizeOf(u16) >= cfg_mod.NonBosMask.dsv41_1214_gate_row_head_bytes)
            {
                try mlx.check(mlx.mlx_array_eval(gw));
                if (mlx.mlx_array_data_bfloat16(gw)) |ptr| {
                    const row_bytes = dim(gw, 1) * @sizeOf(u16);
                    const raw_bytes = std.mem.sliceAsBytes(ptr[0 .. dim(gw, 0) * dim(gw, 1)]);
                    const matched = m.cfg.non_bos_mask.resolve1214Layer(li, raw_bytes, c.experts, row_bytes);
                    if (matched != 0) {
                        try w_mod.applyNonBosLayer(&lc, &m.layers[li], m.cfg.non_bos_mask.layerSlice(li));
                        auto_1214_experts += matched;
                        auto_1214_layers += 1;
                    }
                }
            }
        }
    }
    if (auto_1214_experts != 0) {
        log.info("deepseek_v41: enabled {d}-expert non-BOS guard across {d} layers (1214 fingerprint)\n", .{ auto_1214_experts, auto_1214_layers });
    }
    m.drop = null;
    lc.drop = null;
    if (opts.experts) {
        const banks = try gpa.alloc(BankSet, c.layers);
        m.experts = .{ .resident = banks };
        for (banks, 0..) |*bs, li| {
            bs.gate = try w_mod.loadBank(&lc, weights, "layers", li, "w1", c.experts, c.moe_inter, c.dim);
            bs.up = try w_mod.loadBank(&lc, weights, "layers", li, "w3", c.experts, c.moe_inter, c.dim);
            bs.down = try w_mod.loadBank(&lc, weights, "layers", li, "w2", c.experts, c.dim, c.moe_inter);
        }
    }
    if (opts.dspark) try w_mod.initDspark(&lc, weights);
    if (c.engram.n > 0) try w_mod.initEngramWithPreload(&lc, weights, dir_path, engram_preload);
    try batch.flush();
    if (mlx.streamIsGpu(s)) try kernels.probeHc(gpa, s, c.hc_mult, c.dim, c.hc_iters);
    if (mlx.streamIsGpu(s)) try kernels.probeTopk(s);
    setWideArms(m);
    m.ced_split = c.cedSplit();
    _ = try m.ensurePlaceholder();
    return m;
}

/// Where the load's weight arrays live: sushi's owned regions or the engine's pool. Evaluates them.
pub fn memoryAudit(m: *const Model) !owned_mod.Audit {
    return w_mod.memoryAudit(m.gpa, m.owned.items, if (m.dspark) |*ds| ds else null);
}

pub fn logMemory(m: *const Model) void {
    w_mod.logMemory(m.gpa, m.owned.items, if (m.dspark) |*ds| ds else null, m.built);
}

/// Where a request's state is made, copied and viewed: Cooler's engine stream.
pub const stateStream = types.stateStream;

/// The last id a made state took (inference thread).
pub const state_ids_cell = types.state_ids_cell;

pub fn newState(m: *const Model) !State {
    const c = &m.cfg;
    var st: State = .{ .gpa = m.gpa, .id = 0, .layers = &.{}, .ds = &.{}, .offload_rt = m.kv_offload };
    errdefer st.deinit();
    // With DSpark or head-less lookup speculation on, the rings hold the rows of a verify chunk beyond the window,
    // so a rejected row never overwrites a row a later query still reads.
    const slack: usize = if (m.hasVerifySlack()) cfg_mod.verifySlack() else 0;
    st.verify_slack = m.hasVerifySlack();
    // The rings are made where the forwards write them: a ring of MLX's would be copied or written in place by the
    // engine's first step, by whether MLX had finished making it.
    const s = stateStream(m);
    const owned = mlx.engine.widePhase();
    defer owned.end();
    st.layers = blk: {
        const layers = try m.gpa.alloc(LState, c.layers);
        var made: usize = 0;
        errdefer {
            for (layers[0..made]) |*l| l.deinit();
            m.gpa.free(layers);
        }
        for (layers, 0..) |*l, li| {
            l.* = .{ .win = try Ring.init(c.window + slack, c.head_dim, m.act, s) };
            made += 1;
            // With the round trips on, the rows are FP4 values and are kept in that format;
            // `--kv-quant 8` stores compressed KV as `sym_i8` (f16 scales per `comp_i8_group`).
            const packed_kv = m.qat_on and m.pack_kv;
            const comp_pack: ?store_mod.Rows.Pack = if (m.cfg.comp_i8)
                .{ .mode = .sym_i8, .group = m.cfg.comp_i8_group }
            else if (packed_kv)
                .{ .mode = .fp4_e4m3, .group = 16 }
            else
                null;
            if (m.isKvSource(li)) l.comp = .{ .width = c.head_dim, .dtype = m.act, .pack = comp_pack };
            if (c.isOwner(li)) l.idx_k = .{ .width = c.index_head_dim, .dtype = m.act, .pack = if (packed_kv) .{ .mode = .fp4_ue8m0, .group = 32 } else null };
        }
        break :blk layers;
    };
    st.ds = blk: {
        if (m.dspark == null) break :blk &.{};
        const ds = try m.gpa.alloc(Ring, c.n_mtp);
        var rings: usize = 0;
        errdefer {
            for (ds[0..rings]) |*r| r.deinit();
            m.gpa.free(ds);
        }
        for (ds) |*r| {
            r.* = try Ring.init(c.window, c.head_dim, m.act, s);
            rings += 1;
        }
        break :blk ds;
    };
    state_ids_cell.get().* += 1;
    st.id = state_ids_cell.get().*;
    if (m.loop) |lp| {
        const extra = lp.extraLayers();
        if (extra > 0) try st.initExtraRings(extra, m.extraRingWindow() + slack, c.head_dim, m.act, s);
    }
    return st;
}

// ── transformer block ────────────────────────────────────────────────────

pub const Pair = types.Pair;

pub const PendEx = types.PendEx;

pub const BlockOut = types.BlockOut;

/// `segs`, when any, are the requests whose rows the layer joins: the attention runs per request, the rest over all rows.
pub fn block(sc: *Scope, m: *const Model, st: *State, li: usize, x: A, cpre: A, p0: usize, sh: *Shared, span: usize, ds: ?DsKeys, segs: []const AttnSeg) !Pair {
    return blockInto(sc, m, st, li, x, cpre, p0, sh, span, ds, segs, null);
}

pub fn blockInto(sc: *Scope, m: *const Model, st: *State, li: usize, x: A, cpre: A, p0: usize, sh: *Shared, span: usize, ds: ?DsKeys, segs: []const AttnSeg, dst_x: ?A) !Pair {
    const out = try blockWith(sc, m, st, li, x, null, cpre, p0, sh, span, ds, segs, false, dst_x);
    return .{ .x = out.x, .pre = out.pre };
}

const projection = @import("dsv41_projection.zig");

pub fn blockWith(sc: *Scope, m: *const Model, st: *State, li: usize, x: A, in_ex: ?HcPrev, cpre: A, p0: usize, sh: *Shared, span: usize, ds: ?DsKeys, segs: []const AttnSeg, defer_expand: bool, dst_x: ?A) !BlockOut {
    const c = &m.cfg;
    const active = st.ablation;
    const project = active != null or projection.any();
    const ly = &m.layers[li];
    var pa = try w_mod.hcPre(sc, c, m.fused, m.hc_mix_nax, x, in_ex, cpre, &ly.hc_attn, ly.attn_norm);
    const x_attn = pa.x1;
    const h = pa.h;
    if (prof(m, dim(x_attn, 0))) |p| {
        const s = pa.mix.sp orelse qat_mod.Split{ .pre = pa.mix.z, .post = pa.mix.z, .comb = pa.mix.z };
        try p.mark(.hc_attn, &.{ h, s.pre, s.post, s.comb });
    }
    try tapInput(m, li, .attn_in, h);
    if (w_mod.shared().width_probe) |t| try t.put("attn_in_{d}", .{li}, h);
    if (m.trace) |t| {
        const sa = try pa.mix.split(sc, c);
        try t.put("hc_pre_{d}", .{li}, sa.pre);
        try t.put("hc_post_{d}", .{li}, sa.post);
        try t.put("hc_comb_{d}", .{li}, sa.comb);
        try t.put("attn_in_{d}", .{li}, h);
    }
    // The attention's and the FFN's intermediates live in scopes of their own, so evaluating the layer can free them.
    // `expanded`: the attention's last finish wrote the stream the FFN stage reads, and `a` is that stream.
    var expanded = false;
    const a = blk: {
        var asc = sc.child();
        defer asc.deinit();
        const actx = m.attnCtx();
        // The attention's rotation splits this stage's mixes beside itself, so the FFN stage reads the split.
        // When `project` is active, disallow folding hcExpand into wo_b so `o_sum` stays `[L, dim]` for residual projection.
        var rode: ?qat_mod.Split = null;
        const ride: ?RideSplit = if (pa.mix.sp == null) .{ .z = pa.mix.z, .out = &rode, .x = x_attn, .expanded = &expanded, .allow_expand = !project } else null;
        const o = if (ds) |d|
            try mla.dsparkAttention(&asc, actx, li, h, d, p0, ride)
        else if (segs.len > 0)
            try mla.attentionRows(&asc, actx, li, h, segs, ride)
        else
            try mla.attention(&asc, actx, st, li, h, p0, sh, span, ride);
        const o_sum = try tp.sum(&asc, o);
        if (rode) |r| pa.mix.sp = .{ .pre = try sc.keep(asc.out(r.pre)), .post = try sc.keep(asc.out(r.post)), .comb = try sc.keep(asc.out(r.comb)) };
        break :blk try sc.keep(asc.out(if (project) try projection.write(&asc, o_sum, active) else o_sum));
    };
    if (m.trace) |t| try t.put("attn_{d}", .{li}, a);
    if (w_mod.shared().width_probe) |t| try t.put("attn_{d}", .{li}, a);
    const rows = dim(x_attn, 0);
    const K = ly.top_k;
    const mctx = m.moeCtx();
    const seg_max_rows: usize = 8;
    const tp1_stream_seg = !tp.on() and c.expert_dec != null and @import("../expert_plan_types.zig").shared().pick_tolerance == 0 and (expanded or kernels.hcExpandProbed());
    const seg_ok = (tp.on() or tp1_stream_seg) and fusedOn(sc, m) and sh.img.ctx == null and !moe_mod.needsRowBias(ly, sh.bos.kind) and rows <= seg_max_rows and
        c.dim >= 512 and c.dim % 512 == 0 and
        m.trace == null and m.tap == null and w_mod.shared().width_probe == null and prof(m, rows) == null and
        pa.mix.sp != null and (li >= c.layers or moe_mod.residentLayer(mctx, li) or tp1_stream_seg) and
        kernels.segFfnInServes(sc.s, rows, c.dim, dim(ly.gate_w, 0), K, c.hc_mult, dim(ly.hc_ffn.fn_w, 0), x_attn, ly.ffn_norm, ly.gate_w);
    const ffn_in: moe_mod.SegFfnIn = if (seg_ok)
        try moe_mod.segFfnIn(sc, mctx, li, x_attn, a, expanded, pa.mix.sp.?, sh.bos, sh.spec_on)
    else blk: {
        const pf = if (expanded)
            try w_mod.hcPre(sc, c, m.fused, m.hc_mix_nax, a, null, pa.mix.sp.?.pre, &ly.hc_ffn, ly.ffn_norm)
        else
            try w_mod.hcPre(sc, c, m.fused, m.hc_mix_nax, x_attn, .{ .y = a, .prev = pa.mix }, none, &ly.hc_ffn, ly.ffn_norm);
        var mix = pf.mix;
        const x1_p = pf.x1;
        const h2_p = pf.h;
        if (prof(m, rows)) |p| {
            const s = try mix.splitOnce(sc, c);
            try p.mark(.hc_ffn, &.{ h2_p, x1_p, s.pre, s.post, s.comb });
        }
        try tapInput(m, li, .ffn_in, h2_p);
        if (m.trace) |t| try t.put("ffn_in_{d}", .{li}, h2_p);
        if (w_mod.shared().width_probe) |t| try t.put("ffn_in_{d}", .{li}, h2_p);
        if (!project and sh.img.ctx == null) if (try moe_mod.ffnDecode(sc, mctx, li, h2_p, x1_p, sh.bos, &mix)) |x2| return .{ .x = sc.out(x2), .pre = sc.out(mix.sp.?.pre) };
        const r_p = try moe_mod.router(sc, mctx, li, h2_p, sh.img, sh.bos, &mix, sh.spec_on);
        const sf_p = try mix.splitOnce(sc, c);
        break :blk .{ .x1 = x1_p, .h2 = h2_p, .r = r_p, .sf = sf_p };
    };
    const x1 = ffn_in.x1;
    const h2 = ffn_in.h2;
    const r = ffn_in.r;
    if (comptime build_options.test_seams) {
        if (w_mod.shared().route_picks_for_test) |picks| try store_mod.shareInto(&picks[li], r.idx);
    }
    if (m.route_stats) |stats| {
        if (li < c.layers and rows >= 4 and rows <= 32 and plan_api.current().mode != .dry)
            try stats.record(rows, r.idx);
    }
    const sf = ffn_in.sf;
    const folded = !project and moe_mod.foldsExpand(mctx, sh, li, x1);
    moe_mod.shared().expands_folded += @intFromBool(folded);
    const y = blk: {
        var fsc = sc.child();
        defer fsc.deinit();
        const expand: ?Expand = if (folded) .{ .x = x1, .post = sf.post, .comb = sf.comb } else null;
        const y_raw = try moe_mod.moe(&fsc, mctx, li, h2, sh, r, &.{ sf.pre, sf.post, sf.comb }, expand);
        const sum = try tp.sum(&fsc, y_raw);
        break :blk try sc.keep(fsc.out(sum));
    };
    if (sh.spec) |*u| {
        u.x1 = sc.out(x1);
        u.post = sc.out(sf.post);
        u.comb = sc.out(sf.comb);
        u.pre = sc.out(sf.pre);
    }
    if (m.trace) |t| try t.put("ffn_{d}", .{li}, y);
    if (w_mod.shared().width_probe) |t| try t.put("ffn_{d}", .{li}, y);
    if (project) {
        var sub = sc.child();
        defer sub.deinit();
        const yp = try projection.write(&sub, y, active);
        if (try w_mod.hcExpandIntoFixed(&sub, m.fused, dst_x, x1, yp, sf.post, sf.comb)) |fx| {
            return .{ .x = fx, .pre = sc.out(sf.pre) };
        }
        return .{ .x = sub.out(try w_mod.hcExpand(&sub, m.fused, x1, yp, sf.post, sf.comb)), .pre = sc.out(sf.pre) };
    }
    if (defer_expand and !folded) {
        return .{
            .x = sc.out(x1),
            .pre = sc.out(sf.pre),
            .pend_ex = .{ .y = sc.out(y), .post = sc.out(sf.post), .comb = sc.out(sf.comb) },
        };
    }
    if (!folded) {
        if (try w_mod.hcExpandIntoFixed(sc, m.fused, dst_x, x1, y, sf.post, sf.comb)) |fx| {
            return .{ .x = fx, .pre = sc.out(sf.pre) };
        }
    }
    return .{ .x = sc.out(if (folded) y else try w_mod.hcExpand(sc, m.fused, x1, y, sf.post, sf.comb)), .pre = sc.out(sf.pre) };
}

// ── request / seat lifecycle ─────────────────────────────────────────────

/// A slot's DeepSeek request: the decode state while the request runs. At one row one state is resident: the request
/// takes the model's parked one at its first forward and parks it again at its end, so the next turn rolls back onto it.
/// With joined rows it runs a seat's conversation (`takeSeat`) and parks the state on that seat at its end.
pub const Request = types.Request;

/// A conversation a load that joins rows keeps live between its turns: the state its last request left, which the
/// next turn's request takes over (`takeSeat`). The cache keeps each seat's record (`dsv41_prefix.Lives`).
pub const Seat = types.Seat;

/// Fixes the load's seats: `n` conversations stay live between their turns (a load that joins rows: its
/// `max_concurrent`). Seats fixed before are refitted in place when none is held or parks live state.
pub fn setSeats(m: *Model, n: usize) !void {
    for (m.seats) |*seat| if (seat.holder != null or seat.req.state != null) return error.Dsv41SeatsInUse;
    const want = @min(n, arch_seats.max);
    if (m.seats.len == want and want > 0) return;
    const seats = try m.gpa.alloc(Seat, want);
    if (m.seats.len > 0) m.gpa.free(m.seats);
    for (seats, 0..) |*seat, i| seat.* = .{ .req = .{ .seat = @intCast(i) } };
    m.seats = seats;
}

/// `r` runs seat `i`'s conversation from here: it takes the state the seat parks and gives it back at its end
/// (`Request.reset`).
pub fn takeSeat(m: *Model, r: *Request, i: usize) void {
    const seat = &m.seats[i];
    std.debug.assert(seat.holder == null and r.state == null and r.seat == null);
    m.seat_clock += 1;
    seat.used = m.seat_clock;
    seat.holder = r;
    r.seat = @intCast(i);
    r.model = m;
    r.rows_base = 0;
    r.pending_turn = .{};
    r.state = seat.req.state;
    seat.req.state = null;
    if (r.state) |*st| {
        st.reach = 0;
        if (tp.on() and st.n > 0) st.tp_sync_needed = true;
    }
}

/// Frees the state seat `i` parks; a held seat's state is its request's, and stays.
pub fn dropSeat(m: *Model, i: usize) void {
    const seat = &m.seats[i];
    if (seat.holder != null) return;
    moe_mod.drainQuietly(m.pipeCtx(), "[dsv41] a pipelined layer failed as a parked state was released: {s}\n");
    if (seat.req.state) |*st| st.deinit();
    seat.req.state = null;
    seat.turn = .{};
}

/// Runs `r`'s state from here on: `r` takes the model's parked state. One state is resident at one row, so a request
/// holds one only while bound; one that holds another is refused, never dropped beside the parked one. A load that
/// joins rows keeps a state per request, parked on a seat between its turns: `r` runs its own (its seat's, or made at
/// its first forward), and only until the forward ends (`unbindRows`).
pub fn bind(m: *Model, r: *Request) !void {
    if (m.bound == r) return;
    // Layers in flight read the state where it is: a failed wait moves nothing.
    try moe_mod.pipeDrain(m.pipeCtx());
    if (m.serves_rows) {
        r.model = m;
        m.bound = r;
        return;
    }
    if (r.state != null) return error.Dsv41TwoStatesResident;
    if (m.bound) |other| other.park();
    r.state = m.dec_state;
    m.dec_state = null;
    r.model = m;
    m.bound = r;
}

/// A forward of a load that joins rows ran its request's state for its span only: off the forward, a hook lends the
/// state it means. `was` is what was bound before the forward bound its own.
pub fn unbindRows(m: *Model, was: ?*Request) void {
    if (!m.serves_rows) return;
    m.bound = was;
    m.own_lent = false;
}

/// The model runs `r`'s state until `end`, without taking or parking any: a joined forward's request, a hook's
/// slot, or a test's.
pub fn lend(m: *Model, r: *Request) Lent {
    return Lent.lend(&m.bound, &m.own_lent, &m.serves_rows, r);
}

/// The model runs its own state until `end`: with joined rows, what a forward that carries no slot request runs.
pub fn lendOwn(m: *Model) Lent {
    return Lent.lendOwn(&m.bound, &m.own_lent, &m.serves_rows);
}

/// A forward's scope over the request its context carries (`bind`); with none, the state lent around it, else the model's
/// own. With joined rows it ends with the forward (`Lent.endForward`); at one row the bound request stays bound.
pub fn enterForward(m: *Model, r: ?*Request) !Lent {
    if (m.loop != null) if (r) |req| if (req.ablation != null) return error.Dsv41AblationUnsupportedLoop;
    const was = Lent.capture(&m.bound, &m.own_lent, &m.serves_rows);
    if (r) |req| try bind(m, req) else if (m.serves_rows and m.bound == null) m.own_lent = true;
    return was;
}

/// `lend` of a load that joins rows, for the request a forward context or a slot carries; null at one row, where the
/// bound request is the one running, or with no request.
pub fn lendFor(m: *Model, r: ?*Request) ?Lent {
    if (!m.serves_rows) return null;
    return lend(m, r orelse return null);
}

pub const Lent = types.Lent;

/// A load that joins rows reads a state only where one is lent, so a hook that lends none reads no other request's.
pub fn checkLent(m: *const Model) !void {
    if (!arch_seats.isLent(m.serves_rows, m.bound != null, m.own_lent)) return error.Dsv41StateNotLent;
}

/// Where the state the model runs is kept: the bound request's, else the model's own.
pub fn liveSlot(m: *Model) !*?State {
    try checkLent(m);
    return if (m.bound) |r| &r.state else &m.dec_state;
}

/// Sizes the running/parked state for a request reaching `reach` tokens (pre-allocating row stores and fixed owners
/// between requests so forwards make zero state allocations).
pub fn reserveFor(m: *Model, reach: usize) !void {
    const st = try ensureState(m);
    try store_mod.reserveStateWith(st, &m.cfg, m.act, m.dspark != null, m.hasVerifySlack(), reach, stateStream(m));
    if (m.bound) |r| if (m.logits_fixed[0] != null) try m.makeRequestLogits(r);
}

/// Ensures a state exists and reserves it to `reach` tokens before a lookup.
pub fn reserveNew(m: *Model, reach: usize) !void {
    _ = try ensureState(m);
    try reserveFor(m, reach);
}

/// Ensures persistent fixed owners exist and rows fit `st.n + n` for an unbound forward outside `beginWide`.
pub fn prepareUnboundForward(m: *Model, n: usize) !void {
    const st = try ensureState(m);
    const s = stateStream(m);
    try store_mod.ensureFixedOwnersWith(st, &m.cfg, m.act, m.dspark != null, m.hasVerifySlack(), s);
    for (st.layers, 0..) |*ls, li| {
        const r = m.layers[li].ratio;
        if (r == 0) continue;
        const add = (st.n + n) / r - st.n / r;
        if (add == 0) continue;
        // With SSD KV offload the compressed store lives in the offload runtime, not in
        // `ls.comp` (its buffer is `.none`); only grow the index-key store.
        if (st.offload_rt == null) if (ls.comp) |*rows| {
            if (rows.used + add > rows.cap) {
                store_mod.shared().store_grows += 1;
                const cap = cfg_mod.grownRows(rows.cap, rows.used, add, rows.goal);
                try rows.growTo(cap, s, true);
            }
        };
        if (ls.idx_k) |*rows| {
            if (rows.used + add > rows.cap) {
                store_mod.shared().store_grows += 1;
                const cap = cfg_mod.grownRows(rows.cap, rows.used, add, rows.goal);
                try rows.growTo(cap, s, true);
            }
        }
    }
}

/// Binds the request that ends at token `end` to the state the model runs: every row store is made the rows it holds at
/// that last row (and a verify block past it) before the first forward, so no append grows one. `fresh`: the request
/// starts at position 0, so the state it runs is made new here and its first forward keeps it. Between forwards, with no
/// cap, as a restore makes its slack (`restoreState`).
pub fn bindRequest(m: *Model, end: usize, fresh: bool) !void {
    const cap = mlx.engine.uncapped();
    defer mlx.engine.capped(cap);
    if (fresh) resetState(m);
    const st = try ensureState(m);
    st.bound_fresh = fresh;
    try store_mod.reserveStateWith(st, &m.cfg, m.act, m.dspark != null, m.hasVerifySlack(), end, stateStream(m));
    if (m.bound) |r| if (m.logits_fixed[0] != null) try m.makeRequestLogits(r);
}

/// Whether the state the model runs was made for the request whose first forward this is (`bindRequest`); the forward
/// takes it, so a second one at position 0 resets as it always did.
pub fn takeBoundState(m: *Model) bool {
    const at = liveSlot(m) catch return false;
    const st = &(at.* orelse return false);
    defer st.bound_fresh = false;
    return st.bound_fresh and st.n == 0;
}

/// The rows each layer's compressed-row store holds now, by layer (`kv_cache.Room.rows`); 0 where a layer has none.
pub fn rowCaps(st: *const State, into: *[cfg_mod.max_layers]u32) void {
    for (st.layers, 0..) |*ls, li| into[li] = if (ls.comp) |r| @intCast(r.cap) else 0;
}

/// The state the model runs; null when it holds none.
pub fn currentState(m: *const Model) !?*const State {
    try checkLent(m);
    const at: *const ?State = if (m.bound) |r| &r.state else &m.dec_state;
    return if (at.*) |*st| st else null;
}

/// Whether the state stands where the forwards of the request over `cache` left it.
pub fn ownedBy(m: *const Model, cache: *const anyopaque) !bool {
    const st = (try currentState(m)) orelse return false;
    return st.owner == @intFromPtr(cache);
}

pub fn ensureState(m: *Model) !*State {
    const at = try liveSlot(m);
    if (at.* == null) at.* = try newState(m);
    if (m.bound) |r| {
        if (m.loop != null and r.ablation != null) return error.Dsv41AblationUnsupportedLoop;
        at.*.?.ablation = r.ablation;
    }
    if (m.loop != null and at.*.?.ablation != null) return error.Dsv41AblationUnsupportedLoop;
    return &at.*.?;
}

pub fn resetState(m: *Model) void {
    // Reached only through a bound forward or a hook that checked its lend.
    const at = liveSlot(m) catch @panic("dsv41: a state reset with no state lent (Dsv41StateNotLent)");
    // Layers in flight read the state about to be freed.
    moe_mod.drainQuietly(m.pipeCtx(), null);
    m.dropAhead();
    if (at.*) |*st| st.deinit();
    at.* = null;
    if (m.bound) |r| {
        r.rows_base = 0;
    } else if (moe_mod.streamsExperts(&m.experts)) {
        m.spec_history.reset();
    }
}

/// From here `m`'s ops go to the engine of our own, and an MLX stream among them is refused by name. Returns the
/// stream `ownEnd` puts back.
pub fn ownBegin(m: *Model) S {
    const was = m.s;
    m.s = mlx.engine.stream();
    if (m.own_depth == 0) m.own_side = mlx.engine.makers(true);
    m.own_depth += 1;
    return was;
}

/// The outermost `ownEnd` gives the engine's scope back as the first `ownBegin` found it.
pub fn ownEnd(m: *Model, was: S) void {
    m.own_depth -= 1;
    if (m.own_depth == 0) m.own_side.end();
    m.s = was;
}

fn setWideArms(m: *Model) void {
    var arms = cfg_mod.WideArms.of(m.fused, kernels.hcExpandProbed());
    arms.grouped_heads = m.fused and m.act == .bfloat16 and m.attn_epilogue;
    if (m.cfg.wide_arms) |prev| {
        arms.loop_extra_layers = prev.loop_extra_layers;
        arms.loop_resident_bytes = prev.loop_resident_bytes;
    }
    m.cfg.wide_arms = arms;
}

/// Sets the kernels off (the diagnostic `SUSHI_DSV41_COMPOSED`, the KLD A/B's teacher arm) or on, and says which.
pub fn setFused(m: *Model, composed: bool) void {
    m.fused = !composed;
    setWideArms(m);
    log.info("[dsv41] fused kernels {s}{s}, hc expand kernel {s}\n", .{ if (m.fused) "on" else "off", if (composed) " (diag)" else "", if (m.fused and kernels.hcExpandProbed()) "on" else "off" });
}

/// Keeps the matrix-unit attention arm only if its trial against the SIMD kernel at this model's head shape is within
/// `bar` of the peak; a declined arm leaves the SIMD kernel serving.
pub fn setAttnNax(m: *Model, bar: f64) !void {
    if (!m.attn_nax or !kernels.attnNaxFits(m.cfg.heads, m.cfg.head_dim)) {
        m.attn_nax = false;
        return;
    }
    m.attn_nax = try arm_trial.run(m.s, kernels.attnNaxTrial, .{ m.gpa, m.s, m.cfg.heads, m.cfg.head_dim, m.cfg.rope_dim, m.cfg.o_groups, bar });
    if (m.attn_nax) log.info("[dsv41] attention kernel on the matrix units\n", .{}) else log.warn("[dsv41] attention kernel: the matrix-unit trial differs from the SIMD kernel (bar={e:.2}), SIMD serves\n", .{bar});
}

/// Keeps the matrix-unit hyper-connection mix only if its trial against the ALU kernel at this model's stream shape is
/// within `bar` of the peak; a declined arm leaves the ALU kernel serving.
pub fn setHcMixNax(m: *Model, bar: f64) !void {
    const c = &m.cfg;
    if (!m.hc_mix_nax or !kernels.hcMixNaxFits(c.hc_mult, c.dim, (2 + c.hc_mult) * c.hc_mult)) {
        m.hc_mix_nax = false;
        return;
    }
    m.hc_mix_nax = try arm_trial.run(m.s, kernels.hcMixNaxTrial, .{ m.gpa, m.s, c.hc_mult, c.dim, bar });
    if (m.hc_mix_nax) log.info("[dsv41] hyper-connection mix on the matrix units\n", .{}) else log.debug("[dsv41] hyper-connection mix: the matrix-unit trial differs from the ALU kernel, the ALU kernel serves\n", .{});
}

/// Keeps the matrix-unit index scan only if its trial gave the scalar kernel's bits on this GPU; a declined arm leaves the
/// scalar kernel serving.
pub fn setIndexNax(m: *Model) !void {
    if (!m.index_nax or !kernels.indexNaxFits(.fp4_ue8m0, 32, m.cfg.index_heads, m.cfg.index_head_dim)) {
        m.index_nax = false;
        return;
    }
    m.index_nax = try arm_trial.run(m.s, kernels.indexNaxTrials, .{ m.gpa, m.s });
    if (m.index_nax) log.info("[dsv41] index scan on the matrix units\n", .{}) else log.info("[dsv41] index scan: the matrix-unit trial differs from the scalar kernel, the scalar kernel serves\n", .{});
}

pub fn setDsparkExact(m: *Model, on: bool) void {
    m.dspark_exact = on;
    if (m.hasVerifySlack() and !on) log.info("[dsv41] verify rounds sum by width (SUSHI_DSV41_DSPARK_EXACT=0): greedy text may differ with the round mix\n", .{});
}

// ── single-request pass & forward ────────────────────────────────────────

/// One in-flight speculative streamed layer in `Pass.spec_ring`.
pub const SpecEntry = types.SpecEntry;

pub const SpecRing = types.SpecRing(SpecEntry);

/// One chunk of a request in flight: the residual streams between layers, the Engram rows and what layers hand
/// down, over the state `st` the chunk extends. `extendSpan` runs every layer in turn; a layer-major capture
/// holds one `Pass` per window and runs layer `li` of each before any runs `li + 1`.
pub const Pass = types.Pass;

/// The soft tokens of a request's images, `[1, N, dim]` or `[N, dim]` in prompt order (the tower's whole spans,
/// delimiters included), and how many earlier chunks consumed: the chunk's `image_token_id` positions take the
/// next rows.
pub const VisionRows = types.VisionRows;

/// The residual streams before layer 0 (the embedding in every hyper-connection copy) and the first pre-mix weights.
pub fn startStreams(sc: *Scope, m: *const Model, emb: A, L: usize, active: ?@import("../ablation.zig").Active) !types.StartStreams {
    const c = &m.cfg;
    const token_rows = if (active) |a| try projection.project(sc, emb, a) else emb;
    const x = sc.out(try sc.contiguous(try sc.broadcast(try sc.expand(token_rows, 1), &.{ ci(L), ci(c.hc_mult), ci(c.dim) })));
    errdefer _ = mlx.mlx_array_free(x);
    const first = try sc.op2(mlx.mlx_equal, try sc.arange(0, c.hc_mult), try sc.i(0));
    return .{ x, sc.out(try sc.broadcast(try sc.astype(first, .float32), &.{ ci(L), ci(c.hc_mult) })) };
}

/// Embeds `ids` as the chunk of `st` that starts at position `p0` (extending its Engram history) and returns the
/// pass before layer 0. `ids` must outlive the pass.
pub fn beginPass(m: *Model, st: *State, ids: []const u32, p0: usize, span: usize) !Pass {
    return beginPassWith(m, st, ids, p0, span, null);
}

/// How many of `ids` sit in an image span.
pub fn imageRows(m: *const Model, ids: []const u32) usize {
    return if (m.cfg.image_token_id == 0) 0 else std.mem.count(u32, ids, &.{m.cfg.image_token_id});
}

/// Whether `ids` splices `vision`'s rows. An image id with no row behind it is a plain token, as the release's forward
/// has no image mask without image spans: one a text prompt holds, or one the model emitted (a request's rows are all
/// consumed by then).
pub fn splicesRows(m: *const Model, ids: []const u32, vision: ?VisionRows) bool {
    const vr = vision orelse return false;
    return vr.offset * m.cfg.dim < mlx.mlx_array_size(vr.rows) and imageRows(m, ids) > 0;
}

/// The image positions of `ids` (`id_arr`, its `[L]` int32 ids) take `vision`'s next rows in `emb`. Returns their
/// `[L]` bool mask, a handle the caller frees. Only for `ids` that `splicesRows`.
pub fn spliceImage(sc: *Scope, m: *const Model, ids: []const u32, id_arr: A, vr: VisionRows, emb: *A) !A {
    const c = &m.cfg;
    const L = ids.len;
    for (m.layers[0..c.layers]) |*ly| if (ly.gate_bias_vl.ctx == null) return error.Dsv41VisionBiasMissing;
    const take = try sc.a.alloc(i32, L);
    defer sc.a.free(take);
    var k = vr.offset;
    for (ids, take) |t, *o| {
        o.* = if (t == c.image_token_id) ci(k) else 0;
        k += @intFromBool(t == c.image_token_id);
    }
    if (k * c.dim > mlx.mlx_array_size(vr.rows)) return error.Dsv41VisionRowsShort;
    const is_img = try sc.op2(mlx.mlx_equal, id_arr, try sc.i(@intCast(c.image_token_id)));
    const img = sc.out(is_img);
    errdefer _ = mlx.mlx_array_free(img);
    const picked = try sc.astype(try sc.take(try sc.reshape(vr.rows, &.{ -1, ci(c.dim) }), try sc.ints(take, &.{ci(L)}), 0), m.act);
    emb.* = try sc.where(try sc.expand(is_img, -1), picked, emb.*);
    return img;
}

/// `beginPass` with the images of the request: the span positions of `ids` take `vision`'s rows.
pub fn beginPassWith(m: *Model, st: *State, ids: []const u32, p0: usize, span: usize, vision: ?VisionRows) !Pass {
    return beginSegment(m, st, ids, p0, span, vision, false);
}

pub fn beginSegment(m: *Model, st: *State, ids: []const u32, p0: usize, span: usize, vision: ?VisionRows, joined: bool) !Pass {
    const gpa = m.gpa;
    const L = ids.len;

    const hist0 = st.hist.items.len;
    errdefer st.hist.shrinkRetainingCapacity(hist0);
    var rows: []u32 = &.{};
    errdefer gpa.free(rows);
    if (m.hash) |*hs| {
        const comp = try gpa.alloc(u32, L);
        defer gpa.free(comp);
        for (ids, comp) |t, *o| o.* = m.compressedId(t);
        rows = try gpa.alloc(u32, L * hs.n_layers * hs.cols());
        hs.rows(st.hist.items, comp, rows);
        try st.hist.appendSlice(gpa, comp);
    }

    var sc = m.scope();
    defer sc.deinit();
    const host = try sc.a.alloc(i32, L);
    defer sc.a.free(host);
    for (host, ids) |*o, t| o.* = @intCast(t);
    const id_arr = try sc.ints(host, &.{ci(L)});
    var emb = try m.embed.rows(&sc, id_arr, m.act); // [L, dim]
    var img: A = none;
    errdefer if (img.ctx != null) {
        _ = mlx.mlx_array_free(img);
    };
    if (splicesRows(m, ids, vision)) img = try spliceImage(&sc, m, ids, id_arr, vision.?, &emb);
    if (m.loop != null and st.ablation != null) return error.Dsv41AblationUnsupportedLoop;
    const x, const cpre = try startStreams(&sc, m, emb, L, st.ablation);
    errdefer _ = mlx.mlx_array_free(x);
    errdefer _ = mlx.mlx_array_free(cpre);
    // A decode-width pass builds layer 0 on these lazily: the embedding is a few microseconds of GPU work.
    if (L > exl3.kernels.DECODE_ROWS_MAX) {
        const made: []const A = if (img.ctx != null) &.{ x, cpre, img } else &.{ x, cpre };
        try if (moe_mod.pipeOn(m.moeCtx(), L)) w_mod.submitAll(made) else evalAll(made);
    }
    var sh = try Shared.init(gpa, (L + span - 1) / span);
    errdefer sh.deinit(gpa);
    if (!joined) try sh.setBos(gpa, m.s, &m.cfg, ids);
    return .{
        .st = st,
        .ids = ids,
        .p0 = p0,
        .span = span,
        .rows = rows,
        .x = x,
        .cpre = cpre,
        .sh = sh,
        .img = img,
        .spec_gate = if (moe_mod.streamsExperts(&m.experts)) m.spec_history.seed() else .{},
    };
}

/// Whether layer `li` of the pass is statically eligible to queue its routed chain from the stream's cache map.
fn specEligible(m: *const Model, p: *const Pass, li: usize) bool {
    if (p.st.ablation != null or !m.route_spec or m.sync_layers or p.ids.len > cfg_mod.route_spec_rows) return false;
    if (m.trace != null or m.profile != null or p.tail != null or p.img.ctx != null) return false;
    const hk = switch (m.experts) {
        .resident => return false,
        .hook => |hk| hk,
    };
    const sp = hk.spec orelse return false;
    return sp.can(hk.ctx, li);
}

pub fn adoptInitialPassFixed(m: *const Model, p: *Pass) !void {
    const pf = m.activePassFixed() orelse return;
    if (p.ids.len > NARROW_ROWS) return;
    const fx = try store_mod.storeFixed(&pf.x[0], p.x, pf.x_cap, stateStream(m));
    errdefer _ = mlx.mlx_array_free(fx);
    const fc = try store_mod.storeFixed(&pf.cpre[0], p.cpre, pf.cpre_cap, stateStream(m));
    w_mod.freeHandle(&p.x);
    w_mod.freeHandle(&p.cpre);
    p.x = fx;
    p.cpre = fc;
    p.x_turn = 0;
    p.cpre_turn = 0;
}

/// Whether layer `li` overwrites `sh.topk` or `sh.cand`, requiring any older speculative entries beyond `li - 1`
/// to be settled first so rollback never replays a pre-index layer after `sh.topk`/`sh.cand` changed.
pub fn writesSelection(m: *const Model, li: usize) bool {
    return m.isIndexSource(li) or (m.cfg.cand_source >= 0 and li == @as(usize, @intCast(m.cfg.cand_source)));
}

/// Maximum in-flight speculative depth allowed for `m`: `4` on Cooler when `PassFixed` is inactive (all D97
/// planned loads and `.dry` probes), else `1` (`PassFixed` 2-slot unres ring).
pub fn maxSpecDepth(m: *const Model) usize {
    if (m.activePassFixed() != null) return 1;
    return moe_mod.SpecGate.max_spec_depth;
}

/// Ensures the oldest entry in `ring` has its router picks (`idx`) committed to a GPU CB before waiting on it
/// or queuing a resident/head pass behind it, so `waitWritten` takes `waitForKeepWarm` instead of draining.
pub fn ensureFrontSubmitted(_: *const Model, ring: anytype) !void {
    const f = ring.frontConst() orelse return;
    if (!f.idx_submitted) {
        try mlx.engine.submit();
        ring.markAllSubmitted();
    }
}

/// Checks all unresolved speculative layers on `p` (if any), rolling back and replaying on miss until the ring is empty.
pub fn settleLast(m: *Model, p: *Pass) !bool {
    if (p.spec_ring.isEmpty()) return false;
    w_mod.shared().settle_site = .settle_last;
    defer w_mod.shared().settle_site = .settle;
    var any_missed = false;
    while (!p.spec_ring.isEmpty()) {
        if (try settleOldest(m, p, false)) any_missed = true;
    }
    return any_missed;
}

/// Drains `p.spec_ring` down to at most `keep` entries (preserving overlap when `keep == 1`).
fn drainSpecRingTo(m: *Model, p: *Pass, keep: usize) !void {
    while (p.spec_ring.len > keep) {
        _ = try settleOldest(m, p, keep > 0);
    }
}

/// Settles the oldest entry in `p.spec_ring` (FIFO). On hit, promotes the next entry to front and drops its `Undo`.
/// On miss, restores every newer entry's `Undo` in reverse LIFO order, adopts exact output, and replays those layers.
fn settleOldest(m: *Model, p: *Pass, spec_last_replay: bool) !bool {
    if (p.spec_ring.isEmpty()) return false;
    try ensureFrontSubmitted(m, &p.spec_ring);
    var oldest = p.spec_ring.popFront().?;
    var oldest_alive = true;
    defer if (oldest_alive) oldest.deinit();
    const trailing = bindTrailingCoda(m, oldest.u.li);
    defer trailing.end();
    const latest_visit: usize = if (p.spec_ring.backConst()) |b| b.visit else oldest.visit;
    var exact = try moe_mod.settleRecordAt(m.moeCtx(), &oldest.u, latest_visit) orelse {
        p.spec_gate.noteHit();
        p.spec_ring.dropFrontUndo();
        return false;
    };
    errdefer if (exact.ctx != null) {
        _ = mlx.mlx_array_free(exact);
    };

    var replay_lis: [SpecRing.cap]usize = undefined;
    var replay_visits: [SpecRing.cap]usize = undefined;
    var n_replay: usize = 0;
    for (0..p.spec_ring.len) |i| {
        const e = p.spec_ring.atConst(i);
        replay_lis[n_replay] = e.u.li;
        replay_visits[n_replay] = e.visit;
        n_replay += 1;
    }
    // Restore Undos in strict reverse LIFO order (newest to oldest) and free discarded speculative entries.
    while (p.spec_ring.popBack()) |entry| {
        var e = entry;
        defer e.deinit();
        if (e.undo) |*un| try un.restore();
    }
    if (n_replay > 0) p.sh.clearUnpackedAll();

    if (n_replay == 0) {
        if (m.activePassFixed()) |pf| if (p.ids.len <= NARROW_ROWS) {
            const ex_take = exact;
            exact = none;
            defer _ = mlx.mlx_array_free(ex_take);
            const nxt = p.x_turn ^ 1;
            const fx = try store_mod.storeFixed(&pf.x[nxt], ex_take, pf.x_cap, stateStream(m));
            w_mod.freeHandle(&p.x);
            p.x = fx;
            p.x_turn = nxt;
            oldest.deinit();
            oldest_alive = false;
            p.spec_gate.noteMiss(m.route_spec_rebuilds);
            return true;
        };
        _ = mlx.mlx_array_free(p.x);
        p.x = exact;
        exact = none;
        oldest.deinit();
        oldest_alive = false;
        p.spec_gate.noteMiss(m.route_spec_rebuilds);
        return true;
    }

    _ = mlx.mlx_array_free(p.x);
    _ = mlx.mlx_array_free(p.cpre);
    if (m.activePassFixed() != null and p.ids.len <= NARROW_ROWS) {
        p.x = none;
        p.cpre = none;
        const ex_take = exact;
        exact = none;
        try w_mod.adoptFixedStream(m.pass_fixed.?, &p.x_turn, &p.cpre_turn, &p.x, &p.cpre, ex_take, w_mod.handle(oldest.u.pre), stateStream(m));
    } else {
        p.x = exact;
        exact = none;
        p.cpre = w_mod.handle(oldest.u.pre);
    }
    // Release prior unresolved views before replaying so both `pf.unres` slots stay sole.
    oldest.deinit();
    oldest_alive = false;
    p.spec_gate.noteMiss(m.route_spec_rebuilds);
    try w_mod.submit(p.x);

    for (0..n_replay) |j| {
        const rli = replay_lis[j];
        const is_last = (j + 1 == n_replay);
        const on = is_last and spec_last_replay and specEligible(m, p, rli) and p.spec_gate.canSpec(m.route_spec_rebuilds);
        p.sh.spec_on = on;
        p.sh.spec_ride_cb = false;
        p.sh.visit = replay_visits[j];
        const built = try buildLayer(m, p, rli);
        if (built.unres) |u| {
            p.spec_ring.push(.{
                .u = u,
                .undo = null,
                .uses_fixed_undo = false,
                .visit = p.sh.visit,
                .idx_submitted = built.committed,
            });
            if (built.committed) p.spec_ring.markAllSubmitted();
        }
    }
    return true;
}

// ── Cooler-native looped reasoning (`--loop`) ───────────────────────────

fn ownHostF32(m: *Model, data: []const f32, shape: []const c_int, resident_bytes: *u64) !A {
    const a = try mlx.newData(data.ptr, shape, .float32);
    errdefer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_array_eval(a));
    try m.owned.append(m.gpa, a);
    resident_bytes.* += @as(u64, data.len) * @sizeOf(f32);
    return a;
}

fn ownLoraPair(m: *Model, s: S, opt: ?lora_mod.Pair, scale: f32, round: loop_mod.Round, resident_bytes: *u64) !?w_mod.LoraPair {
    const p = opt orelse return null;
    if (p.b.zero) return null;
    const ash: [3]c_int = if (p.a.groups > 1) .{ ci(p.a.groups), ci(p.a.rows), ci(p.a.cols) } else .{ ci(p.a.rows), ci(p.a.cols), 0 };
    const bsh: [3]c_int = if (p.b.groups > 1) .{ ci(p.b.groups), ci(p.b.rows), ci(p.b.cols) } else .{ ci(p.b.rows), ci(p.b.cols), 0 };
    const a_ndim: usize = if (p.a.groups > 1) 3 else 2;
    const b_ndim: usize = if (p.b.groups > 1) 3 else 2;
    const a_raw = try mlx.newData(p.a.data.ptr, ash[0..a_ndim], .float32);
    defer _ = mlx.mlx_array_free(a_raw);
    const a_t = try loop_ops.prepareLoraAT(s, a_raw);
    errdefer _ = mlx.mlx_array_free(a_t);
    try mlx.check(mlx.mlx_array_eval(a_t));
    try m.owned.append(m.gpa, a_t);
    resident_bytes.* += @as(u64, p.a.data.len) * @sizeOf(f32);
    const b = try ownHostF32(m, p.b.data, bsh[0..b_ndim], resident_bytes);
    return .{
        .a_t = a_t,
        .b = b,
        .scale = scale,
        .round = w_mod.toOpsRound(round),
        .zero = false,
    };
}

fn stackDownPairs(m: *Model, s: S, p0: ?w_mod.LoraPair, p1: ?w_mod.LoraPair, resident_bytes: *u64) !?w_mod.StackedDown {
    const a0 = (p0 orelse return null).a_t;
    const a1 = (p1 orelse return null).a_t;
    const r0 = dim(a0, 0);
    const r1 = dim(a1, 0);
    const k0 = dim(a0, 1);
    if (k0 != dim(a1, 1)) return error.LoraShape;
    const pair_arr = [2]A{ a0, a1 };
    const vec = mlx.mlx_vector_array_new_data(&pair_arr, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    var stacked = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(stacked);
    try mlx.check(mlx.mlx_concatenate_axis(&stacked, vec, 0, s));
    try mlx.check(mlx.mlx_array_eval(stacked));
    try m.owned.append(m.gpa, stacked);
    resident_bytes.* += @as(u64, (r0 + r1) * k0) * @sizeOf(f32);
    return .{ .a_t = stacked, .r0 = r0, .r1 = r1 };
}

fn bindLoopAdapter(m: *Model, s: S, ad: *const lora_mod.Adapter, first: usize, out: []w_mod.LayerLora, round: loop_mod.Round, upload: bool, resident_bytes: *u64) !void {
    if (ad.hasRouted()) return error.LoraRoutedUnsupported;
    for (ad.layers) |al| {
        if (al.index < first or al.index - first >= out.len) return error.LoopAdapterLayers;
        const ly = &m.layers[al.index];
        if (al.q.b.cols != ly.wq_a.outDim() or al.o.b.cols != ly.wo_b.outDim()) return error.LoraShape;
        if (al.wide.q_b) |p| if (p.b.cols != ly.wq_b.outDim()) return error.LoraShape;
        if (al.wide.kv) |p| if (p.b.cols != ly.wkv.outDim()) return error.LoraShape;
        if (al.wide.o_a) |p| if (p.a.groups != m.cfg.o_groups or p.b.groups != m.cfg.o_groups or p.b.cols != m.cfg.o_lora) return error.LoraShape;
        for (al.wide.sh, ly.shared) |op, l| if (op) |p| if (p.b.cols != l.outDim()) return error.LoraShape;
    }
    if (!upload) return;
    for (ad.layers) |al| {
        const sc = ad.scale;
        const q = try ownLoraPair(m, s, al.q, sc, round, resident_bytes);
        const o = try ownLoraPair(m, s, al.o, sc, round, resident_bytes);
        const qb = try ownLoraPair(m, s, al.wide.q_b, sc, round, resident_bytes);
        const kv = try ownLoraPair(m, s, al.wide.kv, sc, round, resident_bytes);
        const oa = try ownLoraPair(m, s, al.wide.o_a, sc, round, resident_bytes);
        const sh0 = try ownLoraPair(m, s, al.wide.sh[0], sc, round, resident_bytes);
        const sh1 = try ownLoraPair(m, s, al.wide.sh[1], sc, round, resident_bytes);
        const sh2 = try ownLoraPair(m, s, al.wide.sh[2], sc, round, resident_bytes);
        out[al.index - first] = .{
            .q = q,
            .o = o,
            .qb = qb,
            .kv = kv,
            .oa = oa,
            .sh = .{ sh0, sh1, sh2 },
            .attn_in_stack = try stackDownPairs(m, s, q, kv, resident_bytes),
            .ffn_in_stack = try stackDownPairs(m, s, sh0, sh1, resident_bytes),
        };
        const ly = &m.layers[al.index];
        if (out[al.index - first].shared() and ly.shared_gu == null) {
            ly.shared_gu = try w_mod.fuseSharedNonDestructive(m.gpa, &m.owned, &m.built, s, &.{ &ly.shared[0], &ly.shared[1] }, resident_bytes);
        }
    }
}

fn stqBytes(q: w_mod.Stq) u64 {
    var n: u64 = 0;
    for ([3]A{ q.p.trellis, q.p.suh, q.p.svh }) |a| {
        if (a.ctx != null) n += @intCast(mlx.mlx_array_size(a) * mlx.mlx_array_itemsize(a));
    }
    return n;
}

fn loadFoldedStqLin(lc: *w_mod.LoadCtx, w: *model_weights.Weights, li: usize, comptime tail: []const u8, dec: exl3.format.Decode, grouped: bool, c: *const Config, bytes_out: *u64) !Lin {
    var buf: w_mod.NameBuf = undefined;
    const base = try w_mod.key(&buf, "model.layers.{d}." ++ tail, .{li});
    var q = (try w_mod.loadStq(lc, w, base)) orelse return error.MissingWeight;
    q.dec = dec;
    if (grouped) {
        try w_mod.expectRank(q.p.trellis, 4);
        if (dim(q.p.trellis, 0) != c.o_groups or q.outDim() != c.o_lora) return error.Dsv41WeightLayout;
    }
    bytes_out.* += stqBytes(q);
    return .{ .w = none, .stq = q };
}

fn loadFoldedLayers(
    m: *Model,
    io: std.Io,
    loop_dir: []const u8,
    ex: *const loop_mod.Loaded,
    core_folded: []?w_mod.FoldedSlot,
    coda_folded: []?w_mod.FoldedSlot,
    resident_bytes: *u64,
) !bool {
    var ldir = try std.Io.Dir.cwd().openDir(io, loop_dir, .{});
    defer ldir.close(io);
    const abs_path = try ldir.realPathFileAlloc(io, loop_mod.folded_filename, m.gpa);
    defer m.gpa.free(abs_path);

    var folded_w = try model_weights.loadWeightsSingleFile(m.gpa, abs_path);
    defer folded_w.deinit();

    const owned_start = m.owned.items.len;
    errdefer {
        while (m.owned.items.len > owned_start) {
            _ = mlx.mlx_array_free(m.owned.pop().?);
        }
        @memset(core_folded, null);
        @memset(coda_folded, null);
    }

    const s = stateStream(m);
    const host_eng = mlx.engine.enter(s);
    defer host_eng.end();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    var batch: InitBatch = .{};
    defer batch.deinit(m.gpa);
    var lc = m.loadCtx();
    lc.s = s;
    lc.init_batch = &batch;

    const folded_dec = exl3.format.Decode{
        .codebook = .spec1,
        .window = .w15,
        .table = exl3.codebook_tables.indexOf("spec1-w15"),
    };
    const c = &m.cfg;
    const mt = ex.meta;
    var added_bytes: u64 = 0;

    const Role = struct {
        ad: ?lora_mod.Adapter,
        first: usize,
        out: []?w_mod.FoldedSlot,
    };
    for ([2]Role{
        .{ .ad = ex.core, .first = mt.core_start, .out = core_folded },
        .{ .ad = ex.coda, .first = mt.core_end, .out = coda_folded },
    }) |role| {
        const ad = role.ad orelse continue;
        for (ad.layers) |al| {
            const li: usize = al.index;
            if (li < role.first or li - role.first >= role.out.len) return error.LoopAdapterLayers;
            const ly = &m.layers[li];
            var folded: w_mod.TrunkSlice = .{
                .wq_a = try loadFoldedStqLin(&lc, &folded_w, li, "attn.wq_a", folded_dec, false, c, &added_bytes),
                .wq_b = try loadFoldedStqLin(&lc, &folded_w, li, "attn.wq_b", folded_dec, false, c, &added_bytes),
                .wkv = try loadFoldedStqLin(&lc, &folded_w, li, "attn.wkv", folded_dec, false, c, &added_bytes),
                .wo_a = try loadFoldedStqLin(&lc, &folded_w, li, "attn.wo_a", folded_dec, true, c, &added_bytes),
                .wo_b = try loadFoldedStqLin(&lc, &folded_w, li, "attn.wo_b", folded_dec, false, c, &added_bytes),
                .shared = .{
                    try loadFoldedStqLin(&lc, &folded_w, li, "ffn.shared_experts.w1", folded_dec, false, c, &added_bytes),
                    try loadFoldedStqLin(&lc, &folded_w, li, "ffn.shared_experts.w3", folded_dec, false, c, &added_bytes),
                    try loadFoldedStqLin(&lc, &folded_w, li, "ffn.shared_experts.w2", folded_dec, false, c, &added_bytes),
                },
            };
            if (ly.comp == null) {
                folded.in_shared = try w_mod.fuseShared(&lc, &.{ &folded.wq_a, &folded.wkv });
            } else if (ly.comp.?.wgate == null) {
                folded.in_shared = try w_mod.fuseSharedNonDestructive(m.gpa, &m.owned, &m.built, s, &.{ &folded.wq_a, &folded.wkv, &ly.comp.?.wkv }, &added_bytes);
            }
            const sb: exl3.Bank = .{
                .gate = folded.shared[0].stq.?.p,
                .up = folded.shared[1].stq.?.p,
                .down = folded.shared[2].stq.?.p,
            };
            folded.shared_lane = exl3.rate_groups.SharedLane.of(sb);
            role.out[li - role.first] = .{
                .stock = w_mod.TrunkSlice.capture(ly),
                .folded = folded,
            };
        }
    }
    try batch.flush();
    resident_bytes.* += added_bytes;
    return true;
}

fn disownLin(lc: *w_mod.LoadCtx, lin: Lin) void {
    if (lin.stq) |q| {
        lc.disown(q.p.trellis);
        lc.disown(q.p.suh);
        lc.disown(q.p.svh);
    } else {
        lc.disown(lin.w);
        lc.disown(lin.s);
    }
}

fn disownShared(lc: *w_mod.LoadCtx, sh: exl3.linear.Shared) void {
    lc.disown(sh.p.trellis);
    lc.disown(sh.p.suh);
    lc.disown(sh.p.svh);
}

fn loadFoldedDsparkStqLin(
    lc: *w_mod.LoadCtx,
    w: *model_weights.Weights,
    base: []const u8,
    dec: exl3.format.Decode,
    grouped: bool,
    want_in: usize,
    want_out: usize,
    c: *const Config,
    bytes_out: *u64,
) !Lin {
    var q = (try w_mod.loadStq(lc, w, base)) orelse return error.MissingWeight;
    q.dec = dec;
    try w_mod.expectRank(q.p.trellis, 4);
    const tsh = mlx.getShape(q.p.trellis);
    if (grouped) {
        if (tsh[0] != @as(c_int, @intCast(c.o_groups)) or @as(usize, @intCast(tsh[1])) * 16 != want_in or q.outDim() != want_out)
            return error.Dsv41WeightLayout;
    } else {
        if (tsh[0] != 1 or @as(usize, @intCast(tsh[1])) * 16 != want_in or q.outDim() != want_out)
            return error.Dsv41WeightLayout;
    }
    bytes_out.* += stqBytes(q);
    return .{ .w = none, .stq = q };
}

/// Loads verified `<loop_dir>/folded_dspark.safetensors` into `m.owned`, rebuilds each stage's fused
/// `in_shared` and `shared_lane`, and atomically swaps into `m.dspark.?` and `m.layers[c.layers..]`
/// while disowning and freeing every replaced stock DSpark array (0 leaks, 0 double-frees).
fn loadFoldedDspark(
    m: *Model,
    io: std.Io,
    loop_dir: []const u8,
    dmeta: loop_mod.FoldedDsparkMeta,
) !u64 {
    const c = &m.cfg;
    const ds = &(m.dspark orelse return error.Dsv41NoDspark);
    const n_mtp: usize = c.n_mtp;
    comptime std.debug.assert(loop_mod.folded_dspark_max_block == cfg_mod.ring_slack - 1);
    if (n_mtp == 0 or dmeta.n_mtp != c.n_mtp or m.layers.len < c.layers + n_mtp or dmeta.block_size > loop_mod.folded_dspark_max_block)
        return error.Dsv41WeightLayout;

    var ldir = try std.Io.Dir.cwd().openDir(io, loop_dir, .{});
    defer ldir.close(io);
    const abs_path = try ldir.realPathFileAlloc(io, loop_mod.folded_dspark_filename, m.gpa);
    defer m.gpa.free(abs_path);

    var folded_w = try model_weights.loadWeightsSingleFile(m.gpa, abs_path);
    defer folded_w.deinit();

    const new_stages = try m.gpa.alloc(w_mod.TrunkSlice, n_mtp);
    defer m.gpa.free(new_stages);

    const owned_start = m.owned.items.len;
    const built_before = m.built;
    errdefer {
        while (m.owned.items.len > owned_start) {
            _ = mlx.mlx_array_free(m.owned.pop().?);
        }
        m.built = built_before;
    }

    const s = stateStream(m);
    const host_eng = mlx.engine.enter(s);
    defer host_eng.end();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    var batch: InitBatch = .{};
    defer batch.deinit(m.gpa);
    var lc = m.loadCtx();
    lc.s = s;
    lc.init_batch = &batch;

    const folded_dec = exl3.format.Decode{
        .codebook = .spec1,
        .window = .w15,
        .table = exl3.codebook_tables.indexOf("spec1-w15"),
    };
    const geom = lora_mod.Geometry.of(c);
    const main_in = @as(usize, c.dspark.n_targets) * geom.dim;
    var loaded_bytes: u64 = 0;

    // 1. Load folded mtp.0.main_proj
    const new_main_proj = try loadFoldedDsparkStqLin(&lc, &folded_w, "mtp.0.main_proj", folded_dec, false, main_in, geom.dim, c, &loaded_bytes);

    // 2. Load all n_mtp stages' 8 dense STQ linears + rebuild in_shared & shared_lane
    var kb: w_mod.NameBuf = undefined;
    for (0..n_mtp) |si| {
        var folded: w_mod.TrunkSlice = .{
            .wq_a = try loadFoldedDsparkStqLin(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "attn.wq_a"), folded_dec, false, geom.dim, geom.q_lora, c, &loaded_bytes),
            .wq_b = try loadFoldedDsparkStqLin(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "attn.wq_b"), folded_dec, false, geom.q_lora, geom.q_out, c, &loaded_bytes),
            .wkv = try loadFoldedDsparkStqLin(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "attn.wkv"), folded_dec, false, geom.dim, geom.kv_out, c, &loaded_bytes),
            .wo_a = try loadFoldedDsparkStqLin(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "attn.wo_a"), folded_dec, true, geom.gin, geom.o_lora, c, &loaded_bytes),
            .wo_b = try loadFoldedDsparkStqLin(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "attn.wo_b"), folded_dec, false, geom.o_in, geom.dim, c, &loaded_bytes),
            .shared = .{
                try loadFoldedDsparkStqLin(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "ffn.shared_experts.w1"), folded_dec, false, geom.dim, geom.inter, c, &loaded_bytes),
                try loadFoldedDsparkStqLin(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "ffn.shared_experts.w3"), folded_dec, false, geom.dim, geom.inter, c, &loaded_bytes),
                try loadFoldedDsparkStqLin(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "ffn.shared_experts.w2"), folded_dec, false, geom.inter, geom.dim, c, &loaded_bytes),
            },
        };
        folded.in_shared = try w_mod.fuseShared(&lc, &.{ &folded.wq_a, &folded.wkv });
        const sb: exl3.Bank = .{
            .gate = folded.shared[0].stq.?.p,
            .up = folded.shared[1].stq.?.p,
            .down = folded.shared[2].stq.?.p,
        };
        folded.shared_lane = exl3.rate_groups.SharedLane.of(sb);
        new_stages[si] = folded;
    }

    // 3. Load optional merged Markov head [vocab, rank] in activation dtype
    var new_markov_embed: ?A = null;
    var new_markov_head: ?A = null;
    if (dmeta.has_markov) {
        const last = n_mtp - 1;
        const me = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", last, "markov_head.embed.weight"), m.act);
        const mh = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", last, "markov_head.head.weight"), m.act);
        try w_mod.expectRank(me, 2);
        try w_mod.expectRank(mh, 2);
        if (dim(me, 0) != c.vocab or dim(me, 1) != c.dspark.rank or dim(mh, 0) != c.vocab or dim(mh, 1) != c.dspark.rank)
            return error.Dsv41WeightLayout;
        loaded_bytes += @intCast(mlx.mlx_array_size(me) * mlx.mlx_array_itemsize(me));
        loaded_bytes += @intCast(mlx.mlx_array_size(mh) * mlx.mlx_array_itemsize(mh));
        new_markov_embed = me;
        new_markov_head = mh;
    }

    // 3b. Load optional v2 DSpark extras (3 global + 13 per stage) with exact 1:1 owned-array parity.
    const StageExtras = struct {
        attn_norm: A,
        ffn_norm: A,
        q_norm: A,
        kv_norm: A,
        sink: A,
        gate_w: A,
        gate_bias: A,
        hc_attn: w_mod.Hc,
        hc_ffn: w_mod.Hc,
    };
    var new_conf: ?A = null;
    var new_main_norm: ?A = null;
    var new_norm: ?A = null;
    var new_stage_extras: []StageExtras = &.{};
    defer if (new_stage_extras.len > 0) m.gpa.free(new_stage_extras);
    if (dmeta.has_extras) {
        const last = n_mtp - 1;
        const conf = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", last, "confidence_head.proj.weight"), .float32);
        const main_norm = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", 0, "main_norm.weight"), m.act);
        const final_norm = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", last, "norm.weight"), m.act);
        try w_mod.expectRank(conf, 2);
        try w_mod.expectRank(main_norm, 1);
        try w_mod.expectRank(final_norm, 1);
        if (dim(conf, 0) != 1 or dim(conf, 1) != c.dim + c.dspark.rank or
            dim(main_norm, 0) != c.dim or dim(final_norm, 0) != c.dim)
            return error.Dsv41WeightLayout;
        for ([_]A{ conf, main_norm, final_norm }) |arr|
            loaded_bytes += @intCast(mlx.mlx_array_size(arr) * mlx.mlx_array_itemsize(arr));
        new_conf = conf;
        new_main_norm = main_norm;
        new_norm = final_norm;

        new_stage_extras = try m.gpa.alloc(StageExtras, n_mtp);
        const hc_mix = (2 + c.hc_mult) * c.hc_mult;
        const hc_in = c.hc_mult * c.dim;
        for (0..n_mtp) |si| {
            const attn_norm = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "attn_norm.weight"), m.act);
            const ffn_norm = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "ffn_norm.weight"), m.act);
            const q_norm = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "attn.q_norm.weight"), m.act);
            const kv_norm = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "attn.kv_norm.weight"), m.act);
            const sink = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "attn.attn_sink"), .float32);
            const gate_w = try w_mod.loadStored(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "ffn.gate.weight"));
            if (mlx.mlx_array_dtype(gate_w) != .bfloat16) return error.Dsv41WeightLayout;
            const gate_bias = try w_mod.loadDense(&lc, &folded_w, try w_mod.lkey(&kb, "mtp", si, "ffn.gate.bias"), .float32);
            const hc_attn = try w_mod.loadHc(&lc, &folded_w, "mtp", si, "attn");
            const hc_ffn = try w_mod.loadHc(&lc, &folded_w, "mtp", si, "ffn");

            try w_mod.expectRank(attn_norm, 1);
            try w_mod.expectRank(ffn_norm, 1);
            try w_mod.expectRank(q_norm, 1);
            try w_mod.expectRank(kv_norm, 1);
            try w_mod.expectRank(sink, 3);
            try w_mod.expectRank(gate_w, 2);
            try w_mod.expectRank(gate_bias, 2);
            if (dim(attn_norm, 0) != c.dim or dim(ffn_norm, 0) != c.dim or
                dim(q_norm, 0) != c.q_lora or dim(kv_norm, 0) != c.head_dim or
                dim(sink, 0) != 1 or dim(sink, 1) != c.heads or dim(sink, 2) != 1 or
                dim(gate_w, 0) != c.dspark.experts or dim(gate_w, 1) != c.dim or
                dim(gate_bias, 0) != 1 or dim(gate_bias, 1) != c.dspark.experts or
                dim(hc_attn.fn_w, 0) != hc_mix or dim(hc_attn.fn_w, 1) != hc_in or
                dim(hc_attn.scale, 0) != 3 or dim(hc_attn.base, 0) != hc_mix or
                dim(hc_ffn.fn_w, 0) != hc_mix or dim(hc_ffn.fn_w, 1) != hc_in or
                dim(hc_ffn.scale, 0) != 3 or dim(hc_ffn.base, 0) != hc_mix)
                return error.Dsv41WeightLayout;

            for ([_]A{
                attn_norm,   ffn_norm,     q_norm,       kv_norm,       sink,
                gate_w,      gate_bias,    hc_attn.fn_w, hc_attn.scale, hc_attn.base,
                hc_ffn.fn_w, hc_ffn.scale, hc_ffn.base,
            }) |arr| loaded_bytes += @intCast(mlx.mlx_array_size(arr) * mlx.mlx_array_itemsize(arr));

            new_stage_extras[si] = .{
                .attn_norm = attn_norm,
                .ffn_norm = ffn_norm,
                .q_norm = q_norm,
                .kv_norm = kv_norm,
                .sink = sink,
                .gate_w = gate_w,
                .gate_bias = gate_bias,
                .hc_attn = hc_attn,
                .hc_ffn = hc_ffn,
            };
        }
    }

    // Flush all staged reshapes/casts before committing; everything past this line is infallible.
    try batch.flush();
    lc.init_batch = null;

    // 4. Transactional swap + clean disown of replaced stock DSpark arrays.
    const old_main_proj = ds.main_proj;
    ds.main_proj = new_main_proj;
    disownLin(&lc, old_main_proj);

    if (dmeta.has_markov) {
        m.freeFullMarkovHead();
        const old_me = ds.markov_embed;
        const old_mh = ds.markov_head;
        ds.markov_embed = new_markov_embed.?;
        ds.markov_head = new_markov_head.?;
        lc.disown(old_me);
        lc.disown(old_mh);
    }

    if (dmeta.has_extras) {
        const old_conf = ds.conf;
        const old_main_norm = ds.main_norm;
        const old_norm = ds.norm;
        ds.conf = new_conf.?;
        ds.main_norm = new_main_norm.?;
        ds.norm = new_norm.?;
        lc.disown(old_conf);
        lc.disown(old_main_norm);
        lc.disown(old_norm);

        for (0..n_mtp) |si| {
            const ly = &m.layers[c.layers + si];
            const ex = new_stage_extras[si];
            const old_attn_norm = ly.attn_norm;
            const old_ffn_norm = ly.ffn_norm;
            const old_q_norm = ly.q_norm;
            const old_kv_norm = ly.kv_norm;
            const old_sink = ly.sink;
            const old_gate_w = ly.gate_w;
            const old_gate_bias = ly.gate_bias;
            const old_hc_attn = ly.hc_attn;
            const old_hc_ffn = ly.hc_ffn;

            ly.attn_norm = ex.attn_norm;
            ly.ffn_norm = ex.ffn_norm;
            ly.q_norm = ex.q_norm;
            ly.kv_norm = ex.kv_norm;
            ly.sink = ex.sink;
            ly.gate_w = ex.gate_w;
            ly.gate_bias = ex.gate_bias;
            ly.hc_attn = ex.hc_attn;
            ly.hc_ffn = ex.hc_ffn;

            lc.disown(old_attn_norm);
            lc.disown(old_ffn_norm);
            lc.disown(old_q_norm);
            lc.disown(old_kv_norm);
            lc.disown(old_sink);
            lc.disown(old_gate_w);
            lc.disown(old_gate_bias);
            lc.disown(old_hc_attn.fn_w);
            lc.disown(old_hc_attn.scale);
            lc.disown(old_hc_attn.base);
            lc.disown(old_hc_ffn.fn_w);
            lc.disown(old_hc_ffn.scale);
            lc.disown(old_hc_ffn.base);
        }
    }

    for (0..n_mtp) |si| {
        const ly = &m.layers[c.layers + si];
        const old_slice = w_mod.TrunkSlice.capture(ly);
        const old_shared_gu = ly.shared_gu;
        new_stages[si].applyTo(ly);
        ly.shared_gu = null;

        disownLin(&lc, old_slice.wq_a);
        disownLin(&lc, old_slice.wq_b);
        disownLin(&lc, old_slice.wkv);
        disownLin(&lc, old_slice.wo_a);
        disownLin(&lc, old_slice.wo_b);
        disownLin(&lc, old_slice.shared[0]);
        disownLin(&lc, old_slice.shared[1]);
        disownLin(&lc, old_slice.shared[2]);
        if (old_slice.in_shared) |sh| disownShared(&lc, sh);
        if (old_shared_gu) |sh| disownShared(&lc, sh);
    }

    if (dmeta.block_size > 0) {
        m.cfg.dspark.block = dmeta.block_size;
    }

    return loaded_bytes;
}

/// Attaches a validated loop export `ex` at pass depth `depth` once at load time before any state is created.
/// Uploads pre-baked `tanh(gs)` (f32, `gs_is_tanh = true`), pre-baked `tanh(gm)` when `delta_rms_match` is set,
/// pre-transposed `a_t` (`loop_ops.prepareLoraAT`), and pre-stacked shared-input LoRA down-projections
/// (`wq_a`+`wkv` and `shexp_w1`+`shexp_w3`).
pub fn attachLoop(m: *Model, ex: *const loop_mod.Loaded, depth: usize) !void {
    return attachLoopWithFolded(m, ex, depth, null, null, .{});
}

/// `attachLoop` with optional `<loop_dir>/folded_trunk.safetensors` verification & loading against `pack_dir`.
/// Falls back cleanly to live LoRA when `SUSHI_LOOP_LIVE=1`, when `folded_trunk.safetensors` is absent, or on
/// any header/hash/shape mismatch (never crashes).
pub fn attachLoopWithFolded(
    m: *Model,
    ex: *const loop_mod.Loaded,
    depth: usize,
    loop_dir: ?[]const u8,
    pack_dir: ?[]const u8,
    spec: loop_mod.LoopSpec,
) !void {
    const mt = ex.meta;
    const c = &m.cfg;
    if (m.loop != null or m.dec_state != null or m.bound != null) return error.LoopAttachLate;
    if (depth < 1 or depth > loop_mod.max_depth or (mt.control and depth > 1)) return error.LoopDepth;
    if (mt.core_end > c.layers or mt.dim != c.dim or mt.hc != c.hc_mult or ex.entries.len + 1 != mt.passes) return error.LoopGeometry;
    for (mt.core_start..mt.core_end) |li| if (m.layers[li].comp != null or c.isKvSource(li) or c.ratios[li] != 1) return error.LoopCoreNotConsumer;
    if (m.ced_split) |sp| if (mt.core_start <= sp) return error.LoopCoreNotConsumer;
    if (ex.core) |*a| if (a.hasRouted()) return error.LoraRoutedUnsupported;
    if (ex.coda) |*a| if (a.hasRouted()) return error.LoraRoutedUnsupported;

    const adapters_active = depth > 1 or mt.control;
    const lp = try m.gpa.create(Loop);
    errdefer m.gpa.destroy(lp);
    const entries = try m.gpa.alloc(w_mod.EntryW, if (adapters_active) ex.entries.len else 0);
    errdefer m.gpa.free(entries);
    const core = try m.gpa.alloc(w_mod.LayerLora, mt.coreLen());
    errdefer m.gpa.free(core);
    const coda = try m.gpa.alloc(w_mod.LayerLora, c.layers - mt.core_end);
    errdefer m.gpa.free(coda);
    const core_folded = try m.gpa.alloc(?w_mod.FoldedSlot, mt.coreLen());
    errdefer m.gpa.free(core_folded);
    const coda_folded = try m.gpa.alloc(?w_mod.FoldedSlot, c.layers - mt.core_end);
    errdefer m.gpa.free(coda_folded);
    @memset(core, .{});
    @memset(coda, .{});
    @memset(core_folded, null);
    @memset(coda_folded, null);

    const s = stateStream(m);
    var resident_bytes: u64 = 0;
    var folded_active = false;
    var folded_digest: u64 = 0;
    var folded_rate_n: u32 = 0;
    var folded_dspark_active = false;
    var folded_dspark_has_markov = false;
    var folded_dspark_has_extras = false;
    var folded_dspark_block_size: u32 = 0;
    var folded_dspark_digest: u64 = 0;
    var folded_dspark_rate_n: u32 = 0;

    // Try verified calibrated LDLQ folded trunk before entering the Cooler upload scope (loadWeightsSingleFile
    // maps directly into sushi-owned GPU weight regions).
    if (adapters_active and c.trunk_dec != null and !tp.on()) {
        if (loop_dir) |ldir| {
            const pdir = pack_dir orelse "";
            const io = std.Io.Threaded.global_single_threaded.io();
            switch (loop_mod.inspectFoldedTrunk(m.gpa, io, ldir, pdir, ex, lora_mod.Geometry.of(c))) {
                .absent => {},
                .skipped_live_env => {
                    log.info("[dsv41] loop: SUSHI_LOOP_LIVE=1 set, bypassing folded_trunk.safetensors (live LoRA)\n", .{});
                },
                .mismatch => |why| {
                    log.warn("[dsv41] loop: {s}; falling back to live LoRA\n", .{why});
                },
                .verified => |fmeta| {
                    if (loadFoldedLayers(m, io, ldir, ex, core_folded, coda_folded, &resident_bytes)) |_| {
                        folded_active = true;
                        folded_digest = fmeta.digest();
                        folded_rate_n = fmeta.rate_n;
                        log.info("[dsv41] loop: calibrated LDLQ folded_trunk.safetensors active (spec1-w15 rate_n={d}, {d} core + {d} coda layers, {d:.1} MB)\n", .{
                            fmeta.rate_n,
                            if (ex.core) |co| co.layers.len else 0,
                            fmeta.coda_layers,
                            @as(f64, @floatFromInt(resident_bytes)) / (1024.0 * 1024.0),
                        });
                    } else |err| {
                        log.warn("[dsv41] loop: failed loading folded_trunk.safetensors ({s}); falling back to live LoRA\n", .{@errorName(err)});
                        @memset(core_folded, null);
                        @memset(coda_folded, null);
                    }
                },
            }
        }
    }

    {
        const host = mlx.engine.enter(s);
        defer host.end();
        const wide = mlx.engine.widePhase();
        defer wide.end();

        if (adapters_active) {
            const D: c_int = ci(mt.dim);
            const gs_tmp = try m.gpa.alloc(f32, @as(usize, mt.hc) * mt.dim);
            defer m.gpa.free(gs_tmp);
            for (ex.entries, entries) |e, *w| {
                for (e.gs, gs_tmp) |v, *o| o.* = std.math.tanh(v);
                const gs_tanh = try ownHostF32(m, gs_tmp, &.{ ci(mt.hc), D }, &resident_bytes);
                const gm_src = if (mt.delta_rms_match) blk: {
                    for (e.gm, gs_tmp) |v, *o| o.* = std.math.tanh(v);
                    break :blk gs_tmp;
                } else e.gm;
                const gm = try ownHostF32(m, gm_src, &.{ ci(mt.hc), D }, &resident_bytes);
                const a_raw = try mlx.newData(e.a.ptr, &.{ 2 * D, ci(mt.entry_rank) }, .float32);
                defer _ = mlx.mlx_array_free(a_raw);
                const a_t = try loop_ops.prepareLoraAT(s, a_raw);
                errdefer _ = mlx.mlx_array_free(a_t);
                try mlx.check(mlx.mlx_array_eval(a_t));
                try m.owned.append(m.gpa, a_t);
                resident_bytes += @as(u64, e.a.len) * @sizeOf(f32);
                const b = try ownHostF32(m, e.b, &.{ ci(mt.entry_rank), D }, &resident_bytes);
                w.* = .{
                    .bufs = .{
                        .gs = gs_tanh,
                        .gm = gm,
                        .a_t = a_t,
                        .b = b,
                        .s_hat_mode = .rms_match,
                        .gs_is_tanh = true,
                        .delta_rms_match = mt.delta_rms_match,
                        .eps = 1e-6,
                    },
                    .zero = e.zero,
                };
            }
        }
        errdefer for (m.layers) |*ly| {
            ly.shared_gu = null;
        };
        // Skip live LoRA uploads and `shared_gu` construction when folded_trunk covers all adapted layers.
        const upload_live = adapters_active and !folded_active;
        if (ex.core) |*a| try bindLoopAdapter(m, s, a, mt.core_start, core, mt.round, upload_live, &resident_bytes);
        if (ex.coda) |*a| try bindLoopAdapter(m, s, a, mt.core_end, coda, mt.round, upload_live, &resident_bytes);
    }

    // Try verified calibrated LDLQ folded DSpark (ONLY when --loop T > 1 and DSpark is resident).
    // Placed strictly after all fallible entry/LoRA uploads and outside `mlx.engine.enter` so nothing
    // past this swap can fail and leave stock DSpark overwritten. Stock T = 1 (--loop off) never
    // calls attachLoopWithFolded and never touches folded_dspark.safetensors.
    if (depth > 1 and m.dspark != null and c.trunk_dec != null and !tp.on()) {
        if (loop_dir) |ldir| {
            const pdir = pack_dir orelse "";
            const io = std.Io.Threaded.global_single_threaded.io();
            switch (loop_mod.verifyFoldedDspark(m.gpa, io, ldir, pdir, loop_mod.DsparkGeometry.of(c))) {
                .absent => {},
                .skipped_env => {
                    log.info("[dsv41] loop: SUSHI_LOOP_LIVE/SUSHI_LOOP_DSPARK_OFF set, bypassing folded_dspark.safetensors (stock DSpark)\n", .{});
                },
                .mismatch => |why| {
                    log.warn("[dsv41] loop: {s}; keeping stock DSpark\n", .{why});
                },
                .verified => |dmeta| {
                    if (loadFoldedDspark(m, io, ldir, dmeta)) |loaded_bytes| {
                        folded_dspark_active = true;
                        folded_dspark_has_markov = dmeta.has_markov;
                        folded_dspark_has_extras = dmeta.has_extras;
                        folded_dspark_block_size = dmeta.block_size;
                        folded_dspark_digest = dmeta.digest();
                        folded_dspark_rate_n = dmeta.rate_n;
                        log.info("[dsv41] loop: calibrated LDLQ folded_dspark.safetensors active (spec1-w15 rate_n={d}, {d} stage(s), block={d}, markov={s}, extras={s}, {d:.1} MB)\n", .{
                            dmeta.rate_n,
                            dmeta.n_mtp,
                            m.cfg.dspark.block,
                            if (dmeta.has_markov) "merged" else "stock",
                            if (dmeta.has_extras) "v2" else "none",
                            @as(f64, @floatFromInt(loaded_bytes)) / (1024.0 * 1024.0),
                        });
                    } else |err| {
                        log.warn("[dsv41] loop: failed loading folded_dspark.safetensors ({s}); keeping stock DSpark\n", .{@errorName(err)});
                    }
                },
            }
        }
    }

    const early_exit_res = loop_mod.resolveEarlyExitCosDetailed(spec, loop_mod.rawEarlyExitCosEnv());
    const early_exit_cos: f32 = switch (early_exit_res.source) {
        .none => 0,
        .cli, .env, .setting => blk: {
            const thr = early_exit_res.cos;
            if (thr <= 0.0) break :blk 0;
            const label: []const u8 = switch (early_exit_res.source) {
                .cli => "--loop-exit-cos",
                .env => loop_mod.early_exit_cos_env,
                .setting => "loop_exit_cos",
                else => unreachable,
            };
            if (tp.on()) {
                log.info("[dsv41] loop: {s}={d:.4} ignored under tensor parallel (tp={d})\n", .{
                    label, thr, tp.shared().size,
                });
                break :blk 0;
            }
            if (depth >= 3) {
                log.info("[dsv41] loop: early exit active ({s}={d:.4}, depth={d}, max_rows={d})\n", .{
                    label, thr, depth, loop_mod.early_exit_max_rows,
                });
                break :blk thr;
            }
            log.info("[dsv41] loop: {s}={d:.4} ignored at depth={d} (requires depth >= 3)\n", .{
                label, thr, depth,
            });
            break :blk 0;
        },
        .env_invalid => blk: {
            log.warn("[dsv41] loop: invalid {s} (expected float in (0.0, 1.0), or 0/1 for off); early exit disabled\n", .{
                loop_mod.early_exit_cos_env,
            });
            break :blk 0;
        },
    };

    const base_digest = ex.digest();
    lp.* = .{
        .meta = mt,
        .depth = depth,
        .entries = entries,
        .core = core,
        .coda = coda,
        .core_folded = core_folded,
        .coda_folded = coda_folded,
        .folded_active = folded_active,
        .folded_digest = folded_digest,
        .folded_rate_n = folded_rate_n,
        .folded_dspark_active = folded_dspark_active,
        .folded_dspark_has_markov = folded_dspark_has_markov,
        .folded_dspark_has_extras = folded_dspark_has_extras,
        .folded_dspark_block_size = folded_dspark_block_size,
        .folded_dspark_digest = folded_dspark_digest,
        .folded_dspark_rate_n = folded_dspark_rate_n,
        .base_digest = base_digest,
        .digest = loop_mod.digestFromBaseWithFoldedAll(
            base_digest,
            depth,
            if (folded_active) folded_digest else null,
            if (folded_dspark_active) folded_dspark_digest else null,
        ),
        .resident_bytes = resident_bytes,
        .early_exit_cos = early_exit_cos,
        .ring_window = loop_mod.ringWindow(),
    };
    if (lp.ring_window > 0) {
        log.info("[dsv41] loop: SUSHI_LOOP_RING_WINDOW={d} active for extra passes q >= 1 (swa={d}, q=0 full context)\n", .{
            lp.ring_window,
            loop_mod.extraRingWindow(c.window, lp.ring_window),
        });
    }
    c.setLoopStats(@intCast(lp.extraLayers()), resident_bytes);
    m.loop = lp;
}

pub const verifyMax = types.verifyMax;

/// Reconfigures an already-attached loop adapter in place (`depth`, `cd_omega`, `cd_ref`, `early_exit_cos`)
/// for zero-reload offline KLD sweeps. Requires all decode state to have been reset (`m.dec_state == null`
/// and `m.plans == null`) so extra-pass rings and stock/folded layer bindings match the new arm cleanly.
pub fn setLoopParams(m: *Model, depth: usize, cd_omega: f32, cd_ref: loop_mod.CdRef, exit_cos: f32) !void {
    const default_exit = @import("../loop_spec.zig").default_exit_cos;
    const lp = m.loop orelse {
        if (depth == 1 and cd_omega == 0 and exit_cos >= default_exit) return;
        return error.LoopMissing;
    };
    if (m.plans != null) return error.LoopSweepUnsupported;
    if (depth < 1 or depth > loop_mod.max_depth or (lp.meta.control and depth > 1)) return error.LoopDepth;
    if (m.dec_state != null) return error.LoopAttachLate;
    restoreLoopStock(m, lp);
    lp.depth = depth;
    lp.digest = lp.computeDigest(depth);
    lp.cd_omega = if (depth > 1) cd_omega else 0;
    lp.cd_ref = cd_ref;
    lp.early_exit_cos = if (depth >= 3 and !tp.on() and std.math.isFinite(exit_cos) and exit_cos > 0.0 and exit_cos < default_exit)
        exit_cos
    else
        0;
    lp.resetEarlyExitStats();
    m.cfg.setLoopStats(@intCast(lp.extraLayers()), lp.resident_bytes);
}

/// Restores all stock trunk slices and clears active LoRAs on every backbone layer.
pub const restoreLoopStock = types.restoreLoopStock;

/// Binds core pass `q` (`q == 0` stock unless `control`; `q >= 1` folded trunk when available else live LoRA).
pub fn bindCorePass(m: *Model, lp: *const Loop, q: usize) void {
    const cs: usize = lp.meta.core_start;
    const ce: usize = lp.meta.core_end;
    const adapted = q > 0 or lp.meta.control;
    for (cs..ce) |li| {
        const j = li - cs;
        if (adapted) {
            if (j < lp.core_folded.len) if (lp.core_folded[j]) |*sl| {
                sl.folded.applyTo(&m.layers[li]);
                m.layers[li].folded_active = true;
                m.layers[li].lora = null;
                continue;
            };
            m.layers[li].lora = &lp.core[j];
        } else {
            if (j < lp.core_folded.len) if (lp.core_folded[j]) |*sl| {
                sl.stock.applyTo(&m.layers[li]);
            };
            m.layers[li].folded_active = false;
            m.layers[li].lora = null;
        }
    }
}

/// Binds coda layers (`ce..layers`): folded trunk when available else live LoRA when `depth > 1 or control`.
pub fn bindCodaPass(m: *Model, lp: *const Loop) void {
    const ce: usize = lp.meta.core_end;
    const adapted = lp.depth > 1 or lp.meta.control;
    for (ce..m.cfg.layers) |li| {
        const j = li - ce;
        if (adapted) {
            if (j < lp.coda_folded.len) if (lp.coda_folded[j]) |*sl| {
                sl.folded.applyTo(&m.layers[li]);
                m.layers[li].folded_active = true;
                m.layers[li].lora = null;
                continue;
            };
            m.layers[li].lora = &lp.coda[j];
        } else {
            if (j < lp.coda_folded.len) if (lp.coda_folded[j]) |*sl| {
                sl.stock.applyTo(&m.layers[li]);
            };
            m.layers[li].folded_active = false;
            m.layers[li].lora = null;
        }
    }
}

pub const TrailingCodaGuard = struct {
    m: *Model,
    li: usize,
    bound_lora: bool = false,
    bound_folded: bool = false,

    pub fn end(self: TrailingCodaGuard) void {
        if (self.bound_lora) self.m.layers[self.li].lora = null;
        if (self.bound_folded) {
            if (self.m.loop) |lp| {
                const j = self.li - lp.meta.core_end;
                if (j < lp.coda_folded.len) if (lp.coda_folded[j]) |*sl| {
                    sl.stock.applyTo(&self.m.layers[self.li]);
                };
            }
            self.m.layers[self.li].folded_active = false;
        }
    }
};

/// Temporarily restores coda weights (folded trunk or live LoRA) on `li` when settling a trailing coda layer
/// after `runLayers`/`runLayersRows` has returned and restored stock weights.
pub fn bindTrailingCoda(m: *Model, li: usize) TrailingCodaGuard {
    const lp = m.loop orelse return .{ .m = m, .li = li };
    if (li < lp.meta.core_end or !(lp.depth > 1 or lp.meta.control)) return .{ .m = m, .li = li };
    const j = li - lp.meta.core_end;
    if (j < lp.coda_folded.len) if (lp.coda_folded[j]) |*sl| {
        if (m.layers[li].folded_active) return .{ .m = m, .li = li };
        sl.folded.applyTo(&m.layers[li]);
        m.layers[li].folded_active = true;
        m.layers[li].lora = null;
        return .{ .m = m, .li = li, .bound_folded = true };
    };
    if (m.layers[li].lora != null) return .{ .m = m, .li = li };
    m.layers[li].lora = &lp.coda[j];
    return .{ .m = m, .li = li, .bound_lora = true };
}

/// Swaps the core layers' window rings with pass `q`'s `extra_rings` slots (`q >= 1`); pair with `defer` swap-back.
pub fn swapPassRings(st: *State, lp: *const Loop, q: usize) void {
    const cs: usize = lp.meta.core_start;
    const core_len: usize = lp.meta.coreLen();
    const base_extra = (q - 1) * core_len;
    for (0..core_len) |j| st.swapPassRing(cs + j, base_extra + j);
}

/// Copies the `n` newly written KV rows at positions `[p0, p0 + n)` from active core pass `exited_q`
/// (currently swapped into `st.layers[core_start..core_end]`) into every skipped pass `q2 > exited_q`
/// (`st.extra_rings[(q2 - 1) * core_len .. q2 * core_len]`), keeping all pass rings 100% position-aligned.
pub fn syncSkippedPassRings(st: *State, lp: *const Loop, exited_q: usize, p0: usize, n: usize, s: S) !void {
    if (n == 0 or exited_q + 1 >= lp.depth) return;
    const cs: usize = lp.meta.core_start;
    const core_len: usize = lp.meta.coreLen();
    var q2: usize = exited_q + 1;
    while (q2 < lp.depth) : (q2 += 1) {
        const base_extra = (q2 - 1) * core_len;
        for (0..core_len) |j| {
            const dst = &st.extra_rings[base_extra + j].win;
            try dst.copyRowsFrom(&st.layers[cs + j].win, p0, n, s);
        }
    }
}

/// Stores `x` into `lp.early_exit_prev_x` (fixed Cooler owner, lazily allocated in `widePhase` if null)
/// and returns a zero-copy view reshaped to `x`'s exact shape.
pub fn storeEarlyExitPrev(lp: *Loop, x: A, x_cap: c_int, s: S) !A {
    if (lp.early_exit_prev_x == null) {
        const wide = mlx.engine.widePhase();
        defer wide.end();
        return store_mod.storeFixed(&lp.early_exit_prev_x, x, x_cap, s);
    }
    return store_mod.storeFixed(&lp.early_exit_prev_x, x, x_cap, s);
}

/// Returns true iff every row `r in 0..L` of `cur` and `prev` (`[L, hc, dim]`) has finite f32 cosine
/// similarity `>= threshold`. Zero-norm or non-finite rows return `false`. Under D97 `.dry` probes,
/// evaluates the GPU reduction so arena sizing accounts for it, then defers branching to `plan_api.choose`.
pub fn convergedRows(cur: A, prev: A, threshold: f32, s: S) !bool {
    if (!std.math.isFinite(threshold) or threshold <= 0.0) return false;
    const L = dim(cur, 0);
    if (L == 0 or L > loop_mod.early_exit_max_rows) return false;
    const total = mlx.mlx_array_size(cur);
    if (total == 0 or mlx.mlx_array_size(prev) != total) return false;
    const W = total / L;

    var cur_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cur_2d);
    var prev_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prev_2d);
    const sh2 = [2]c_int{ ci(L), ci(W) };
    try mlx.check(mlx.mlx_reshape(&cur_2d, cur, &sh2, 2, s));
    try mlx.check(mlx.mlx_reshape(&prev_2d, prev, &sh2, 2, s));

    var u_cast = none;
    defer w_mod.freeHandle(&u_cast);
    var v_cast = none;
    defer w_mod.freeHandle(&v_cast);
    const uf: A = if (mlx.mlx_array_dtype(cur_2d) == .float32) cur_2d else blk: {
        u_cast = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&u_cast, cur_2d, .float32, s));
        break :blk u_cast;
    };
    const vf: A = if (mlx.mlx_array_dtype(prev_2d) == .float32) prev_2d else blk: {
        v_cast = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&v_cast, prev_2d, .float32, s));
        break :blk v_cast;
    };

    var dot_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dot_s);
    {
        var prod = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(prod);
        try mlx.check(mlx.mlx_multiply(&prod, uf, vf, s));
        try mlx.check(mlx.mlx_sum_axis(&dot_s, prod, 1, false, s));
    }

    var nu_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(nu_s);
    {
        var sq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sq);
        try mlx.check(mlx.mlx_multiply(&sq, uf, uf, s));
        try mlx.check(mlx.mlx_sum_axis(&nu_s, sq, 1, false, s));
    }

    var nv_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(nv_s);
    {
        var sq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sq);
        try mlx.check(mlx.mlx_multiply(&sq, vf, vf, s));
        try mlx.check(mlx.mlx_sum_axis(&nv_s, sq, 1, false, s));
    }

    try evalAll(&.{ dot_s, nu_s, nv_s });
    if (plan_api.current().mode == .dry) return plan_api.choose(@src(), bool, false);

    const dots = (mlx.mlx_array_data_float32(dot_s) orelse return error.HostRead)[0..L];
    const nus = (mlx.mlx_array_data_float32(nu_s) orelse return error.HostRead)[0..L];
    const nvs = (mlx.mlx_array_data_float32(nv_s) orelse return error.HostRead)[0..L];
    const thr: f64 = @floatCast(threshold);
    for (0..L) |r| {
        const d = dots[r];
        const nu = nus[r];
        const nv = nvs[r];
        if (!std.math.isFinite(d) or !std.math.isFinite(nu) or !std.math.isFinite(nv)) return false;
        if (nu <= 0.0 or nv <= 0.0) return false;
        const denom = @sqrt(@as(f64, nu) * @as(f64, nv));
        if (!std.math.isFinite(denom) or denom <= 0.0) return false;
        const cos = @as(f64, d) / denom;
        if (!std.math.isFinite(cos) or cos < thr) return false;
    }
    return true;
}

/// Records one eligible decode step for early-exit telemetry and logs periodic summaries.
/// Skipped during D97 plan recording so dry/real probe passes do not skew live counters.
pub fn recordEarlyExitStep(lp: *Loop, exited: bool) void {
    if (plan_api.recording()) return;
    const elig = lp.early_exit_eligible_steps.fetchAdd(1, .monotonic) + 1;
    const ex = if (exited) lp.early_exit_steps.fetchAdd(1, .monotonic) + 1 else lp.early_exit_steps.load(.monotonic);
    if (elig % 256 == 0) {
        const rate = (@as(f64, @floatFromInt(ex)) * 100.0) / @as(f64, @floatFromInt(elig));
        log.info("[dsv41] loop early-exit: {d}/{d} steps ({d:.1}%, cos>={d:.4})\n", .{ ex, elig, rate, lp.early_exit_cos });
    }
}

/// Logical visit index of physical layer `li` in core pass `q` (`li` when loop is off or `depth <= 1`).
pub fn visitOf(m: *const Model, q: usize, li: usize) usize {
    const lp = m.loop orelse return li;
    return loop_mod.visitOf(lp.meta, lp.depth, q, li);
}

/// The selection the index sources hand down (`Shared.topk` / `Shared.cand`), saved at the core anchor
/// so every core pass re-reads the exact anchor selection (and clears unpacked KV caches on restore).
/// Uses inline `[1]A`/`[1]u8` storage for the narrow `spans <= 1` hot path (zero host heap allocations)
/// and swaps `PassFixed` backing slots in `take` so both `take` and `put` perform zero GPU copies even
/// when core layers include `index_sources` that overwrite `sh.topk[0]`.
pub const Selection = struct {
    pub const Target = enum { anchor, coda };

    topk_inline: [1]A = .{none},
    cand_inline: [1]A = .{none},
    ratio_inline: [1]u8 = .{0},
    topk_heap: []A = &.{},
    cand_heap: []A = &.{},
    ratio_heap: []u8 = &.{},
    len: usize = 0,
    heap: bool = false,

    fn topkSlice(self: *const Selection) []const A {
        return if (!self.heap) self.topk_inline[0..self.len] else self.topk_heap;
    }

    fn candSlice(self: *const Selection) []const A {
        return if (!self.heap) self.cand_inline[0..self.len] else self.cand_heap;
    }

    fn ratioSlice(self: *const Selection) []const u8 {
        return if (!self.heap) self.ratio_inline[0..self.len] else self.ratio_heap;
    }

    pub fn take(m: *const Model, sh: *const Shared) !Selection {
        return takeFor(m, sh, .anchor);
    }

    pub fn takeFor(m: *const Model, sh: *const Shared, target: Target) !Selection {
        if (sh.topk.len <= 1 and sh.cand.len == sh.topk.len and sh.topk_ratio.len == sh.topk.len) {
            var sel: Selection = .{ .len = sh.topk.len, .heap = false };
            if (sh.topk.len == 0) return sel;
            errdefer sel.deinit(m.gpa);
            sel.ratio_inline[0] = sh.topk_ratio[0];
            if (m.activePassFixed()) |pf| if (sh.slot < store_mod.max_joined_slots) {
                const s = stateStream(m);
                const slot = sh.slot;
                const pin_topk: ?*?A = switch (target) {
                    .anchor => &pf.sel_topk[slot],
                    .coda => if (m.loop) |lp| &lp.coda_sel_topk[slot] else null,
                };
                const pin_ci32: ?*?A = switch (target) {
                    .anchor => &pf.sel_cand_i32[slot],
                    .coda => if (m.loop) |lp| &lp.coda_sel_cand_i32[slot] else null,
                };
                const pin_cbool: ?*?A = switch (target) {
                    .anchor => &pf.sel_cand_bool[slot],
                    .coda => if (m.loop) |lp| &lp.coda_sel_cand_bool[slot] else null,
                };
                if (sh.topk[0].ctx != null) {
                    const fits_topk = pin_topk != null and pin_topk.?.* != null and pf.topk_cap >= 0 and
                        dim(sh.topk[0], 0) <= store_mod.slot_row_cap and
                        mlx.mlx_array_size(sh.topk[0]) <= @as(usize, @intCast(pf.topk_cap));
                    sel.topk_inline[0] = if (fits_topk)
                        try store_mod.pinFixedSlot(&pf.topk[slot], pin_topk.?, sh.topk[0], pf.topk_cap, s)
                    else
                        w_mod.handle(sh.topk[0]);
                }
                if (sh.cand[0].ctx != null) {
                    const cdt = mlx.mlx_array_dtype(sh.cand[0]);
                    const cand_rows_ok = dim(sh.cand[0], 0) <= store_mod.slot_row_cap;
                    const cand_sz = mlx.mlx_array_size(sh.cand[0]);
                    if (cdt == .int32 and cand_rows_ok and pin_ci32 != null and pin_ci32.?.* != null and pf.cand_i32_cap >= 0 and cand_sz <= @as(usize, @intCast(pf.cand_i32_cap))) {
                        sel.cand_inline[0] = try store_mod.pinFixedSlot(&pf.cand_i32[slot], pin_ci32.?, sh.cand[0], pf.cand_i32_cap, s);
                    } else if (cdt == .bool_ and cand_rows_ok and pin_cbool != null and pin_cbool.?.* != null and pf.cand_bool_cap >= 0 and cand_sz <= @as(usize, @intCast(pf.cand_bool_cap))) {
                        sel.cand_inline[0] = try store_mod.pinFixedSlot(&pf.cand_bool[slot], pin_cbool.?, sh.cand[0], pf.cand_bool_cap, s);
                    } else {
                        sel.cand_inline[0] = w_mod.handle(sh.cand[0]);
                    }
                }
                return sel;
            };
            sel.topk_inline[0] = w_mod.handle(sh.topk[0]);
            sel.cand_inline[0] = w_mod.handle(sh.cand[0]);
            return sel;
        }
        const gpa = m.gpa;
        const t = try gpa.alloc(A, sh.topk.len);
        errdefer gpa.free(t);
        const r = try gpa.dupe(u8, sh.topk_ratio);
        errdefer gpa.free(r);
        const cd = try gpa.alloc(A, sh.cand.len);
        errdefer gpa.free(cd);
        for (sh.topk, t) |x, *o| o.* = w_mod.handle(x);
        for (sh.cand, cd) |x, *o| o.* = w_mod.handle(x);
        return .{ .topk_heap = t, .ratio_heap = r, .cand_heap = cd, .len = sh.topk.len, .heap = true };
    }

    pub fn put(self: *const Selection, m: *const Model, sh: *Shared) !void {
        _ = m;
        // On the narrow `PassFixed` path, `takeFor` already pinned the selection into `pf.sel_*` / `lp.coda_sel_*`
        // (swapping a fresh sole owner into `pf.topk[slot]`/`pf.cand_*[slot]`). Re-aliasing `sh` to the immutable
        // pinned view frees any prior pass's view of `pf.topk[slot]` (leaving it sole for core `index_source` writes)
        // with zero GPU copies.
        for (sh.topk, self.topkSlice()) |*x, a| {
            if (x.ctx != null) _ = mlx.mlx_array_free(x.*);
            x.* = w_mod.handle(a);
        }
        for (sh.cand, self.candSlice()) |*x, a| {
            if (x.ctx != null) _ = mlx.mlx_array_free(x.*);
            x.* = w_mod.handle(a);
        }
        @memcpy(sh.topk_ratio, self.ratioSlice());
        sh.clearUnpackedAll();
        sh.clearTopkWindowed();
    }

    pub fn deinit(self: *Selection, gpa: std.mem.Allocator) void {
        if (!self.heap) {
            if (self.len == 1) {
                w_mod.freeHandle(&self.topk_inline[0]);
                w_mod.freeHandle(&self.cand_inline[0]);
            }
            self.len = 0;
            return;
        }
        for (self.topk_heap) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        for (self.cand_heap) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        gpa.free(self.topk_heap);
        gpa.free(self.ratio_heap);
        gpa.free(self.cand_heap);
        self.topk_heap = &.{};
        self.ratio_heap = &.{};
        self.cand_heap = &.{};
        self.len = 0;
        self.heap = false;
    }
};

/// Minimum chunk row count for 2-microbatch TP GPU||RDMA encoder overlap.
pub const tp_microbatch_min_rows: usize = 2048;

/// Test seams for synthetic small-config GPU parity testing without real RDMA or L=2048.
pub const forceTpMicrobatchForTestPtr = types.forceTpMicrobatchForTestPtr;
pub const tpMicrobatchMinRowsForTestPtr = types.tpMicrobatchMinRowsForTestPtr;
/// Simulates row-sharded index picks and Engram across this many ranks in one process (`mla.SpRows.sim`).
pub const tpSpSimForTestPtr = types.tpSpSimForTestPtr;

/// Pure parser for `SUSHI_DSV41_TP_MICROBATCH` (default ON; `0`/`off`/`false` disables).
pub const tpMicrobatchEnabledWith = types.tpMicrobatchEnabledWith;

/// `SUSHI_DSV41_TP_MICROBATCH` kill switch (default ON when `tp.on() and L >= 2048`).
pub const tpMicrobatchEnabled = types.tpMicrobatchEnabled;

/// `SUSHI_DSV41_TP_SP_INDEXER` opt-in switch for row-sharded index-source picks (default OFF; `1`/`on`/`true` enables).
pub const tpSpIndexerEnabled = types.tpSpIndexerEnabled;

fn killSwitchOn(comptime name: [:0]const u8) bool {
    const Cache = struct {
        const key = name;
        var cached: std.atomic.Value(u8) = .init(0);
    };
    const v = Cache.cached.load(.monotonic);
    if (v != 0) return v == 2;
    const raw = if (std.c.getenv(Cache.key)) |p| std.mem.sliceTo(p, 0) else null;
    const on = tpMicrobatchEnabledWith(raw);
    Cache.cached.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn optInSwitchOn(comptime name: [:0]const u8) bool {
    const Cache = struct {
        const key = name;
        var cached: std.atomic.Value(u8) = .init(0);
    };
    const v = Cache.cached.load(.monotonic);
    if (v != 0) return v == 2;
    const on = blk: {
        const raw = if (std.c.getenv(Cache.key)) |p| std.mem.sliceTo(p, 0) else break :blk false;
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (s.len == 0) break :blk false;
        break :blk std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "true");
    };
    Cache.cached.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn lcmUsize(a: usize, b: usize) usize {
    if (a == 0 or b == 0) return @max(a, b);
    return (a / std.math.gcd(a, b)) *| b;
}

/// Computes the microbatch split point `half` for 2-microbatch GPU||RDMA encoder prefill (`A = [0..half)`,
/// `B = [half..L)`), or null when the pass is ineligible.
/// Guarantees `half` is aligned to `16` and every encoder compression ratio (and to `span` when `L >= 2 * span`),
/// and that both halves stay strictly above `NARROW_ROWS` (`16`).
pub fn microbatchSplit(m: *const Model, L: usize, span: usize, end_layer: usize) ?usize {
    if (!tpMicrobatchEnabled()) return null;
    const forced = if (comptime build_options.test_seams) types.forceTpMicrobatchForTestPtr().* else false;
    if (!tp.on() and !forced) return null;
    const min_rows: usize = if (comptime build_options.test_seams) (types.tpMicrobatchMinRowsForTestPtr().* orelse tp_microbatch_min_rows) else tp_microbatch_min_rows;
    if (L < min_rows) return null;
    if (m.loop != null or m.tap != null or m.trace != null or w_mod.shared().width_probe != null or prof(m, L) != null) return null;
    if (m.borrowable_pools or moe_mod.streamsExperts(&m.experts)) return null;
    const split = m.ced_split orelse return null;
    if (end_layer == 0 or end_layer != split or split > m.cfg.layers) return null;
    if (split < m.cfg.layers and !m.isIndexSource(split)) return null;

    var align_step: usize = 16;
    for (0..end_layer) |li| {
        const r = m.ratio(li);
        if (r > 1) align_step = lcmUsize(align_step, r);
    }
    if (engramShard()) |sp| align_step = lcmUsize(align_step, sp.size);
    if (spIndexRows()) |sp| align_step = lcmUsize(align_step, sp.size);
    const span_step = if (span > 0) lcmUsize(align_step, span) else align_step;
    const step = if (L >= 2 * span_step) span_step else align_step;
    const half = ((L / 2) / step) * step;
    if (half <= NARROW_ROWS or L - half <= NARROW_ROWS) return null;
    return half;
}

fn microEligible(p: *const Pass) bool {
    return projection.shared().spans.len == 0 and p.img.ctx == null and p.st.verify == null and p.spec_ring.isEmpty() and p.pend_ex == null;
}

/// Returns the aligned microbatch split point `half` if `p` can execute layers `0..end_layer` with
/// 2-microbatch GPU||RDMA overlap, else null.
pub fn canRunEncoderMicrobatch(m: *const Model, p: *const Pass, end_layer: usize) ?usize {
    if (!microEligible(p)) return null;
    return microbatchSplit(m, p.ids.len, p.span, end_layer);
}

fn takeEngramAt(m: *Model, pf: *engram.Prefetch, at: usize, ei: usize, n: usize) !A {
    // Hand off the open GPU pass only when `pf.take` would actually block on Engram SSD reads, so already-ready
    // prefetches (including full-resident models with warm/finished Engram prefetches) never split a GPU CB.
    if (!pf.isReady(at, ei, 0)) try mlx.engine.submit();
    const raw = try pf.take(at, ei, 0);
    defer raw.deinit(m.gpa);
    if (raw.w.len < n * m.engrams[ei].table.w_row) return error.EngramRead;
    return m.engrams[ei].table.dequantAs(raw, n, m.act, m.s);
}

pub fn takeEngram(m: *Model, p: *Pass, pf: *engram.Prefetch, ei: usize, n: usize) !A {
    if (p.engram_inputs[ei]) |rows| {
        p.engram_inputs[ei] = null;
        defer rows.deinit(m.gpa);
        return rows.dequant(&m.engrams[ei].table, n, m.act, m.s);
    }
    if (pf.isSharded()) {
        // Flush any open GPU pass (e.g. Layer 0) before waiting on local SSD reads or the peer's
        // TP vote/exchange so prior GPU compute overlaps SSD I/O and collective wait.
        try mlx.engine.submit();
        const rows = try pf.exchangeInput(p.p0, ei, 0);
        defer rows.deinit(m.gpa);
        return rows.dequant(&m.engrams[ei].table, n, m.act, m.s);
    }
    const nc = m.hash.?.cols();
    const read_tokens = n / nc;
    if (pf.covers(p.p0, read_tokens)) {
        return takeEngramAt(m, pf, p.p0, ei, n);
    }
    // Reassemble a 2-microbatch split local prefetch when consumed monolithically (e.g. direct passLayer call).
    var slice_buf: [2][2]usize = undefined;
    const slices = engramLocalSlices(m, p, p.ids.len, p.span, &slice_buf) orelse return error.EngramRead;
    if (slices.len != 2) return error.EngramRead;
    const len_a = slices[0][1] - slices[0][0];
    const len_b = slices[1][1] - slices[1][0];
    if (len_a + len_b != read_tokens) return error.EngramRead;
    if (!pf.covers(p.p0, len_a) or !pf.covers(p.p0 + len_a, len_b)) return error.EngramRead;
    const a_rows = try takeEngramAt(m, pf, p.p0, ei, len_a * nc);
    defer _ = mlx.mlx_array_free(a_rows);
    const b_rows = try takeEngramAt(m, pf, p.p0 + len_a, ei, len_b * nc);
    defer _ = mlx.mlx_array_free(b_rows);
    var sc = m.scope();
    defer sc.deinit();
    return sc.out(try sc.concat(&.{ a_rows, b_rows }, 0));
}

fn loadMicrobatchEngramSpan(m: *Model, p: *Pass, pf: *engram.Prefetch, ei: usize, at: usize, n: usize, last_span: bool) !A {
    const io = std.Io.Threaded.global_single_threaded.io();
    const t0 = std.Io.Timestamp.now(io, .boot);
    defer {
        const dt: u64 = @intCast(@max(@as(i96, 0), t0.untilNow(io, .boot).nanoseconds));
        m.engram_wait_ns += dt;
        timeline.recordCpuSpan("cpu.engram_wait", dt, @intCast(m.cfg.engram.layers[ei]));
    }
    const rt = w_mod.readStart();
    defer w_mod.readDone(.engram, rt);
    const rows = try takeEngramAt(m, pf, at, ei, n);
    if (last_span and ei + 1 == m.engrams.len and plan_api.current().mode != .dry) aheadEngram(m, p) catch {};
    return rows;
}

fn loadMicrobatchEngramPair(
    m: *Model,
    p: *Pass,
    pf: *engram.Prefetch,
    ei: usize,
    at0: usize,
    n0: usize,
    at1: usize,
    n1: usize,
    last_span: bool,
) !A {
    const io = std.Io.Threaded.global_single_threaded.io();
    const t0 = std.Io.Timestamp.now(io, .boot);
    defer {
        const dt: u64 = @intCast(@max(@as(i96, 0), t0.untilNow(io, .boot).nanoseconds));
        m.engram_wait_ns += dt;
        timeline.recordCpuSpan("cpu.engram_wait", dt, @intCast(m.cfg.engram.layers[ei]));
    }
    const rt = w_mod.readStart();
    defer w_mod.readDone(.engram, rt);
    const r0 = try takeEngramAt(m, pf, at0, ei, n0);
    defer _ = mlx.mlx_array_free(r0);
    const r1 = try takeEngramAt(m, pf, at1, ei, n1);
    defer _ = mlx.mlx_array_free(r1);
    if (last_span and ei + 1 == m.engrams.len and plan_api.current().mode != .dry) aheadEngram(m, p) catch {};
    var sc = m.scope();
    defer sc.deinit();
    return sc.out(try sc.concat(&.{ r0, r1 }, 0));
}

/// Starts reading `p.ahead` as soon as the current pass's Engram prefetch has finished all SSD reads,
/// instead of waiting until Layer 14 GPU executes (giving the next chunk ~800 ms of extra SSD overlap).
fn maybeAheadEngram(m: *Model, p: *Pass) void {
    if (p.ahead_started or p.ahead.len == 0 or plan_api.current().mode == .dry) return;
    if (p.engram_pf) |pf| {
        if (pf.finished()) aheadEngram(m, p) catch {};
    }
}

fn matchesCarriedEngram(pf: *const engram.Prefetch, p0: usize, want_rows: []const u32, slices: ?[]const [2]usize, stride: usize, read_tokens: usize, sharded: bool) bool {
    if (pf.isSharded() != sharded) return false;
    if (!sharded) if (slices) |sl| if (sl.len == 2) {
        const len_a = sl[0][1] - sl[0][0];
        const len_b = sl[1][1] - sl[1][0];
        return pf.spanLen() >= @max(len_a, len_b) and
            pf.matches(p0, want_rows[0 .. len_a * stride]) and
            pf.matches(p0 + len_a, want_rows[len_a * stride ..]);
    };
    return pf.spanLen() >= read_tokens and pf.matches(p0, want_rows);
}

fn loadMicrobatchEngram(m: *Model, p: *Pass, ei: usize) !A {
    const gpa = m.gpa;
    const L = p.ids.len;
    const hs = &m.hash.?;
    const nc = hs.cols();
    const e = &m.engrams[ei];
    const io = std.Io.Threaded.global_single_threaded.io();
    const t0 = std.Io.Timestamp.now(io, .boot);
    defer {
        const dt: u64 = @intCast(@max(@as(i96, 0), t0.untilNow(io, .boot).nanoseconds));
        m.engram_wait_ns += dt;
        timeline.recordCpuSpan("cpu.engram_wait", dt, @intCast(m.cfg.engram.layers[ei]));
    }
    if (p.engram_rows[ei].ctx == null) {
        const rt = w_mod.readStart();
        defer w_mod.readDone(.engram, rt);
        const raw_eng = if (plan_api.current().mode == .dry)
            try e.table.dequantDryAs(gpa, engramRows(p, L, nc), m.act, m.s)
        else if (p.engram_pf) |pf|
            try takeEngram(m, p, pf, ei, engramRows(p, L, nc))
        else blk: {
            const mine = try gpa.alloc(u32, L * nc);
            defer gpa.free(mine);
            for (0..L) |t| @memcpy(mine[t * nc ..][0..nc], p.rows[(t * hs.n_layers + ei) * nc ..][0..nc]);
            if (try e.table.tryReadCached(gpa, mine)) |raw| {
                defer raw.deinit(gpa);
                break :blk try e.table.dequantAs(raw, mine.len, m.act, m.s);
            }
            break :blk try e.table.gatherAs(gpa, mine, m.act, m.s);
        };
        p.engram_rows[ei] = raw_eng;
    }
    if (ei + 1 == m.engrams.len and plan_api.current().mode != .dry) aheadEngram(m, p) catch {};
    return p.engram_rows[ei];
}

/// The row shards for row-sharded index-source picks (`SUSHI_DSV41_TP_SP_INDEXER`).
const spIndexRows = types.spIndexRows;

const engramShard = types.engramShard;

/// Shared local Engram shard partitioning used by both `engramLocalSlices` and `prefetchExtendEarly`
/// so early prefetch and pass consumption always agree on local vs sharded prefetch grids.
fn engramLocalSlicesFor(m: *const Model, L: usize, span: usize, micro_eligible: bool, out: *[2][2]usize) ?[]const [2]usize {
    if (m.tap != null or m.loop != null or L <= NARROW_ROWS) return null;
    const sp = engramShard() orelse return null;
    if (sp.sim) return null;
    const ctx = m.moeCtx();
    const half = if (micro_eligible) (if (m.ced_split) |split| microbatchSplit(m, L, span, split) else null) else null;
    const parts: [2][2]usize = if (half) |h| .{ .{ 0, h }, .{ h, L } } else .{ .{ 0, L }, .{ L, L } };
    var n: usize = 0;
    for (parts) |part| {
        if (part[0] == part[1]) continue;
        const shard = moe_mod.engramShardFits(ctx, part[1] - part[0]) orelse return null;
        const rows = (part[1] - part[0]) / shard.size;
        out[n] = .{ part[0] + shard.rank * rows, part[0] + (shard.rank + 1) * rows };
        n += 1;
    }
    return out[0..n];
}

/// The `[lo, hi)` token ranges of an `L`-row wide chunk whose Engram rows this rank needs: with `wkv` row-sharded, a rank
/// applies only its own `L / size` rows of each microbatch (or of the whole chunk), so it reads only those and nothing
/// is exchanged. Null when any apply of the chunk takes whole rows. It repeats the decisions of
/// `canRunEncoderMicrobatch` and `moe_mod.engramShardFits`: one that differs makes the apply refuse the local rows.
fn engramLocalSlices(m: *const Model, p: *const Pass, L: usize, span: usize, out: *[2][2]usize) ?[]const [2]usize {
    return engramLocalSlicesFor(m, L, span, microEligible(p), out);
}

/// The rows `takeEngram` hands a pass: its local tokens' or the whole chunk's.
fn engramRows(p: *const Pass, L: usize, nc: usize) usize {
    return (if (p.engram_local_tokens != 0) p.engram_local_tokens else L) * nc;
}

fn sliceTokens(slices: []const [2]usize) usize {
    var n: usize = 0;
    for (slices) |sl| n += sl[1] - sl[0];
    return n;
}

fn replaceHandle(dst: *A, v: A) void {
    w_mod.freeHandle(dst);
    dst.* = v;
}

/// An in-flight all-sum collective of a microbatch and the scope that holds its input until it lands.
const Flight = struct {
    sc: Scope,
    h: tp.AsyncSum = .{},
    live: bool = false,
    open: bool = true,

    /// Starts an async all-sum on `x`, taking ownership of handle `x`.
    fn start(m: *const Model, x: A) !Flight {
        var f: Flight = .{ .sc = m.scope() };
        errdefer f.sc.deinit();
        const held = try f.sc.keep(x);
        f.h = try tp.sumBegin(&f.sc, held);
        f.live = true;
        return f;
    }

    /// The landed rows, moved into `dst`; the input's scope closes.
    fn land(self: *Flight, dst: *Scope) !A {
        const raw = try tp.sumAwait(&self.sc, &self.h);
        self.live = false;
        const kept = try dst.keep(self.sc.out(raw));
        self.sc.deinit();
        self.open = false;
        return kept;
    }

    fn deinit(self: *Flight) void {
        if (self.live) self.h.deinit();
        self.live = false;
        if (self.open) self.sc.deinit();
        self.open = false;
    }
};

/// One microbatch of an encoder pass, rows `[off, off + len)` of the chunk.
const Micro = struct {
    off: usize,
    len: usize,
    sh: Shared,
    x: A = none,
    cpre: A = none,
    /// The stream and split mixes the stage in progress leaves the next one.
    x1: A = none,
    pre: A = none,
    post: A = none,
    comb: A = none,

    fn init(m: *const Model, p: *const Pass, off: usize, len: usize) !Micro {
        var mb: Micro = .{ .off = off, .len = len, .sh = try Shared.init(m.gpa, (len + p.span - 1) / p.span) };
        errdefer mb.deinit(m.gpa);
        try mb.sh.setBos(m.gpa, m.s, &m.cfg, p.ids[off..][0..len]);
        mb.sh.floor = p.sh.floor;
        var sc = m.scope();
        defer sc.deinit();
        mb.x = sc.out(try sc.contiguous(try sc.slice(p.x, 0, off, off + len)));
        mb.cpre = sc.out(try sc.contiguous(try sc.slice(p.cpre, 0, off, off + len)));
        return mb;
    }

    fn deinit(self: *Micro, gpa: std.mem.Allocator) void {
        for ([_]*A{ &self.x, &self.cpre, &self.x1, &self.pre, &self.post, &self.comb }) |h| w_mod.freeHandle(h);
        self.sh.deinit(gpa);
    }

    /// Lands the routed experts' collective and expands the stream with it; the FFN stage's pre becomes `cpre`.
    fn expand(self: *Micro, m: *const Model, f: *Flight, active: ?@import("../ablation.zig").Active) !void {
        var esc = m.scope();
        defer esc.deinit();
        const y_raw = try f.land(&esc);
        const y = if (active) |act| try projection.project(&esc, y_raw, act) else y_raw;
        replaceHandle(&self.x, esc.out(try w_mod.hcExpand(&esc, m.fused, self.x1, y, self.post, self.comb)));
        replaceHandle(&self.cpre, self.pre);
        self.pre = none;
        for ([_]*A{ &self.x1, &self.post, &self.comb }) |h| w_mod.freeHandle(h);
    }
};

const MicroEngram = struct { ei: usize, table: A, nc: usize };

/// Layer `li`'s attention for `mb`, returning its in-flight all-sum collective.
fn microAttn(m: *Model, p: *Pass, mb: *Micro, li: usize, eng: ?MicroEngram, tgt: ?*A, actx: mla.AttnCtx, ectx: moe_mod.MoeCtx) !Flight {
    const c = &m.cfg;
    const ly = &m.layers[li];
    var asc = m.scope();
    defer asc.deinit();
    var x = mb.x;
    if (eng) |e| {
        x = try moe_mod.engramWrite(&asc, ectx, &m.engrams[e.ei], x, try asc.slice(e.table, 0, mb.off * e.nc, (mb.off + mb.len) * e.nc), none);
    }
    if (tgt) |t| replaceHandle(t, asc.out(try asc.astype(try asc.mean(try asc.astype(x, .float32), 1, false), m.act)));
    var pa = try w_mod.hcPre(&asc, c, m.fused, m.hc_mix_nax, x, null, mb.cpre, &ly.hc_attn, ly.attn_norm);
    const sa = try pa.mix.splitOnce(&asc, c);
    if (eng != null) replaceHandle(&mb.x, asc.out(x));
    replaceHandle(&mb.x1, asc.out(pa.x1));
    replaceHandle(&mb.pre, asc.out(sa.pre));
    replaceHandle(&mb.post, asc.out(sa.post));
    replaceHandle(&mb.comb, asc.out(sa.comb));
    const o = try mla.attention(&asc, actx, p.st, li, pa.h, p.p0 + mb.off, &mb.sh, p.span, null);
    return Flight.start(m, asc.out(o));
}

/// Lands the previous layer's deferred MoE collective `pend`, fuses `hcExpand + hcPre` for layer `li`'s attention
/// in one `w_mod.hcPre` pass (zero intermediate `[L, 4, 5120]` DRAM round-trip), and runs attention, returning its
/// in-flight collective. Only called on layers with no Engram and no DSpark target.
fn microAttnWithPend(m: *Model, p: *Pass, mb: *Micro, li: usize, pend: *?Flight, active: ?@import("../ablation.zig").Active, actx: mla.AttnCtx) !Flight {
    const c = &m.cfg;
    const ly = &m.layers[li];
    var asc = m.scope();
    defer asc.deinit();
    var f = pend.*.?;
    pend.* = null;
    defer f.deinit();
    const y_raw = try f.land(&asc);
    const y = if (active) |act| try projection.project(&asc, y_raw, act) else y_raw;
    const prev: HcPrev = .{ .y = y, .prev = .{ .sp = .{ .pre = mb.pre, .post = mb.post, .comb = mb.comb } } };
    var pa = try w_mod.hcPre(&asc, c, m.fused, m.hc_mix_nax, mb.x1, prev, none, &ly.hc_attn, ly.attn_norm);
    const sa = try pa.mix.splitOnce(&asc, c);
    replaceHandle(&mb.x1, asc.out(pa.x1));
    replaceHandle(&mb.pre, asc.out(sa.pre));
    replaceHandle(&mb.post, asc.out(sa.post));
    replaceHandle(&mb.comb, asc.out(sa.comb));
    w_mod.freeHandle(&mb.x);
    w_mod.freeHandle(&mb.cpre);
    const o = try mla.attention(&asc, actx, p.st, li, pa.h, p.p0 + mb.off, &mb.sh, p.span, null);
    return Flight.start(m, asc.out(o));
}

/// Lands `mb`'s attention collective, runs the FFN stage's hcPre, router, and routed experts, and starts the MoE collective.
fn microFfn(m: *const Model, mb: *Micro, li: usize, f: *Flight, active: ?@import("../ablation.zig").Active, mctx: moe_mod.MoeCtx) !Flight {
    const c = &m.cfg;
    const ly = &m.layers[li];
    var fsc = m.scope();
    defer fsc.deinit();
    const a_raw = try f.land(&fsc);
    const a = if (active) |act| try projection.project(&fsc, a_raw, act) else a_raw;
    const prev: HcPrev = .{ .y = a, .prev = .{ .sp = .{ .pre = mb.pre, .post = mb.post, .comb = mb.comb } } };
    var pf = try w_mod.hcPre(&fsc, c, m.fused, m.hc_mix_nax, mb.x1, prev, none, &ly.hc_ffn, ly.ffn_norm);
    const routes = try moe_mod.router(&fsc, mctx, li, pf.h, none, mb.sh.bos, &pf.mix, false);
    const sf = try pf.mix.splitOnce(&fsc, c);
    replaceHandle(&mb.x1, fsc.out(pf.x1));
    replaceHandle(&mb.pre, fsc.out(sf.pre));
    replaceHandle(&mb.post, fsc.out(sf.post));
    replaceHandle(&mb.comb, fsc.out(sf.comb));
    const y = try moe_mod.moe(&fsc, mctx, li, pf.h, &mb.sh, routes, &.{ mb.pre, mb.post, mb.comb }, null);
    return Flight.start(m, fsc.out(y));
}

const EngramFlight = struct {
    sc: Scope,
    h: tp.AsyncSum = .{},
    live: bool = false,
    open: bool = true,

    fn start(m: *const Model, ectx: moe_mod.MoeCtx, e: *const w_mod.EngramLayer, x: A, rows: A, sp: moe_mod.EngramShard) !EngramFlight {
        var f: EngramFlight = .{ .sc = m.scope() };
        errdefer f.sc.deinit();
        const packed_local = try moe_mod.engramPackLocal(&f.sc, ectx, e, x, rows, sp);
        f.h = if (sp.sim)
            .{ .result = packed_local, .active = true, .passthrough = true }
        else
            try tp.allGatherBegin(&f.sc, packed_local);
        f.live = true;
        return f;
    }

    fn land(self: *EngramFlight, ectx: moe_mod.MoeCtx, dst: *A) !void {
        const packed_all = try tp.allGatherAwait(&self.sc, &self.h);
        self.live = false;
        const updated = try moe_mod.engramApplyPacked(&self.sc, ectx, dst.*, packed_all);
        replaceHandle(dst, self.sc.out(updated));
        self.sc.deinit();
        self.open = false;
    }

    fn deinit(self: *EngramFlight) void {
        if (self.live) self.h.deinit();
        self.live = false;
        if (self.open) self.sc.deinit();
        self.open = false;
    }
};

fn startMicroEngram(m: *const Model, mb: *const Micro, eng: MicroEngram, ectx: moe_mod.MoeCtx, sp: moe_mod.EngramShard) !EngramFlight {
    var rsc = m.scope();
    defer rsc.deinit();
    const per = if (sp.rows_local) sp.size else 1;
    const r0 = mb.off / per;
    const rows = try rsc.slice(eng.table, 0, r0 * eng.nc, (r0 + mb.len / per) * eng.nc);
    return EngramFlight.start(m, ectx, &m.engrams[eng.ei], mb.x, rows, sp);
}

/// 4-quarter sub-split of a 2-microbatch encoder Chunk 0 (`[0, half)` -> `Q0, Q1`, `[half, L)` -> `Q2, Q3`).
/// `Q0.len` and `Q2.len` are exact multiples of `span` (and all encoder alignment steps) so `Q0+Q1` and
/// `Q2+Q3` rejoin into `MB0` and `MB1` at `rejoin_layer` with exact 1-to-1 `Shared` span transfer.
pub const QuarterPlan = struct {
    len: [4]usize,
    off: [4]usize,
    l0_local: [4][2]usize,
    later_local: [4][2]usize,
    local_len: [4]usize,
    sp: [4]moe_mod.EngramShard,
    k0: usize,
    rejoin_layer: usize,
};

/// Even solo-prelude depth `K0` (`2` or `4`) for the 4-quarter convergent Chunk-0 schedule:
/// `Q0` runs `K0` layers solo while `Q1` reads from NVMe, then all remaining steps pair two quarters
/// until `(Q0, Q1) -> MB0` and `(Q2, Q3) -> MB1` rejoin at `l0 + (5 * K0) / 2` strictly before
/// `@min(end_layer, next_eng)` — eliminating Phase-3 solo epilogue `fence_wait` and halving `Q0` wait.
pub fn quarterConvergeK(len_b_local: usize, l0: usize, next_eng: usize, end_layer: usize) usize {
    if (l0 >= end_layer or next_eng <= l0) return 0;
    const avail = @min(end_layer, next_eng) - l0;
    const want: usize = if (len_b_local >= 768) 4 else if (len_b_local >= 512) 2 else 0;
    if (want == 4 and avail >= 11) return 4;
    if (want >= 2 and avail >= 6) return 2;
    return 0;
}

/// Deterministic 4-quarter Chunk-0 plan shared by `prefetchExtendEarly`, `prefetchEngram`, and
/// `runEncoderMicrobatch` so both TP ranks always arm identical `Prefetch` grids before any sync.
fn engramQuarterPlanFor(m: *const Model, st: *const State, L: usize, span: usize, p0: usize, has_vision: bool) ?QuarterPlan {
    if (p0 != 0 or has_vision or span == 0 or m.sync_layers or st.offload_rt != null or st.verify != null) return null;
    if (m.tap != null or m.loop != null or projection.shared().spans.len != 0) return null;
    if (m.engrams.len == 0 or m.hash == null or moe_mod.streamsExperts(&m.experts)) return null;
    if (comptime build_options.test_seams) if (m.visits_built != null) return null;
    const split = m.ced_split orelse return null;
    const c = &m.cfg;
    if (c.engram.n == 0) return null;
    const l0: usize = c.engram.layers[0];
    const next_eng: usize = if (c.engram.n > 1) c.engram.layers[1] else split;
    if (l0 >= split) return null;
    if (l0 > 0 and (c.index_sources & ((@as(u64, 1) << @intCast(@min(l0, 63))) - 1)) != 0) return null;
    if (m.drafting(st)) {
        for (c.dspark.targets[0..c.dspark.n_targets]) |tl| if (tl < split) return null;
    }
    const half = microbatchSplit(m, L, span, split) orelse return null;
    const ctx = m.moeCtx();
    const sp_a = moe_mod.engramShardFits(ctx, half) orelse return null;
    const sp_b = moe_mod.engramShardFits(ctx, L - half) orelse return null;
    if (sp_a.sim or sp_b.sim or sp_a.size != sp_b.size or sp_a.rank != sp_b.rank) return null;

    var align_step: usize = 16;
    for (0..split) |li| {
        const r = m.ratio(li);
        if (r > 1) align_step = lcmUsize(align_step, r);
    }
    align_step = lcmUsize(align_step, sp_a.size);
    if (spIndexRows()) |sp| align_step = lcmUsize(align_step, sp.size);
    const step = lcmUsize(align_step, span);
    const test_min_override = if (comptime build_options.test_seams) types.tpMicrobatchMinRowsForTestPtr().* != null else false;
    const min_q: usize = if (test_min_override) NARROW_ROWS + 1 else 512;

    const ha = ((half / 2) / step) * step;
    const hb = (((L - half) / 2) / step) * step;
    const lens = [4]usize{ ha, half - ha, hb, (L - half) - hb };
    for (lens) |ql| if (ql < min_q or ql <= NARROW_ROWS) return null;
    const offs = [4]usize{ 0, ha, half, half + hb };

    var sps: [4]moe_mod.EngramShard = undefined;
    var local_len: [4]usize = undefined;
    var l0_local: [4][2]usize = undefined;
    for (0..4) |q| {
        var sp = moe_mod.engramShardFits(ctx, lens[q]) orelse return null;
        if (sp.sim or sp.size != sp_a.size or sp.rank != sp_a.rank) return null;
        sp.rows_local = true;
        sps[q] = sp;
        local_len[q] = lens[q] / sp.size;
        l0_local[q] = .{ offs[q] + sp.rank * local_len[q], offs[q] + (sp.rank + 1) * local_len[q] };
    }
    const a_local = half / sp_a.size;
    const b_local = (L - half) / sp_b.size;
    if (local_len[0] + local_len[1] != a_local or local_len[2] + local_len[3] != b_local) return null;

    const eff_b_local = if (test_min_override) @max(b_local, 1536) else b_local;
    const k0 = quarterConvergeK(eff_b_local, l0, next_eng, split);
    if (k0 == 0) return null;
    const rejoin_layer = l0 + (5 * k0) / 2;
    if (rejoin_layer >= @min(split, next_eng)) return null;

    const mb0_base = sp_a.rank * a_local;
    const mb1_base = half + sp_b.rank * b_local;
    const later_local = [4][2]usize{
        .{ mb0_base, mb0_base + local_len[0] },
        .{ mb0_base + local_len[0], mb0_base + a_local },
        .{ mb1_base, mb1_base + local_len[2] },
        .{ mb1_base + local_len[2], mb1_base + b_local },
    };
    return .{
        .len = lens,
        .off = offs,
        .l0_local = l0_local,
        .later_local = later_local,
        .local_len = local_len,
        .sp = sps,
        .k0 = k0,
        .rejoin_layer = rejoin_layer,
    };
}

fn hasQuarterPrefetch(pf: *const engram.Prefetch, p0: usize, qp: QuarterPlan) bool {
    const l = qp.local_len;
    return pf.covers(p0, l[0]) and
        pf.covers(p0 + l[0], l[1]) and
        pf.covers(p0 + l[0] + l[1], l[2]) and
        pf.covers(p0 + l[0] + l[1] + l[2], l[3]) and
        !pf.covers(p0, l[0] + l[1]);
}

fn startQuarterPrefetch(m: *const Model, tables: []const *const engram.Table, rows: []const u32, p0: usize, n_layers: usize, nc: usize, qp: QuarterPlan) !*engram.Prefetch {
    const stride = n_layers * nc;
    const want_rows = try engram.sliceQuarterIds(m.gpa, rows, n_layers, nc, qp.l0_local, qp.later_local);
    defer m.gpa.free(want_rows);
    var specs: [4]engram.Prefetch.Spec = undefined;
    var at_tok = p0;
    var off_u32: usize = 0;
    var max_len: usize = 0;
    for (0..4) |q| {
        const ql = qp.local_len[q];
        specs[q] = .{ .at = at_tok, .len = ql, .ids = want_rows[off_u32 .. off_u32 + ql * stride] };
        at_tok += ql;
        off_u32 += ql * stride;
        max_len = @max(max_len, ql);
    }
    return engram.Prefetch.startLayerMajor(m.engram_pool, m.gpa, tables, &specs, nc, max_len, true);
}

/// Deterministic causal wavefront stagger depth `K` (layers MB0 leads MB1) when MB1's Layer-1
/// Engram rows are cold on Chunk 0 (`p0 == 0`) and 4-quarter convergence is unavailable. Zero disables stagger.
pub fn encoderStaggerLayers(len_b_local: usize, l0: usize, next_eng: usize, end_layer: usize) usize {
    if (l0 >= end_layer or next_eng <= l0) return 0;
    const max_no_eng = @min(end_layer, next_eng) - l0;
    // Require at least 1 interleaved wavefront step (`l0 + K < end_layer`) and K >= 2.
    const max_k = @min(max_no_eng, (end_layer - l0) -| 1);
    if (max_k < 2) return 0;
    const want_k: usize = if (len_b_local >= 1536) 5 else if (len_b_local >= 768) 4 else if (len_b_local >= 256) 2 else 0;
    const k = @min(want_k, max_k);
    return if (k >= 2) k else 0;
}

fn detectColdMb1(m: *const Model, p: *const Pass, ectx: moe_mod.MoeCtx, qplan: ?QuarterPlan) !bool {
    if (m.engrams.len == 0 or m.hash == null) return false;
    const e0 = &m.engrams[0];
    const local_cold: bool = if (e0.table.isMapped())
        false
    else if (e0.table.cache) |cache| blk: {
        const probe_slice: [2]usize = if (qplan) |qp|
            qp.l0_local[3]
        else b2: {
            var slice_buf: [2][2]usize = undefined;
            const slices = engramLocalSlices(m, p, p.ids.len, p.span, &slice_buf) orelse break :blk false;
            if (slices.len != 2) break :blk false;
            break :b2 slices[1];
        };
        const hs = &m.hash.?;
        const nc = hs.cols();
        break :blk engram.sampleSliceCold(cache, p.rows, hs.n_layers * nc, nc, probe_slice);
    } else true;
    const sim = if (ectx.engram_shard) |sp| sp.sim else true;
    if (tp.on() and tp.configured() and !sim) {
        const all_warm = (try tp.minU32(@intFromBool(!local_cold))) != 0;
        return !all_warm;
    }
    return local_cold;
}

fn splitMicroFrom(m: *const Model, p: *const Pass, src: *const Micro, rel_off: usize, len: usize) !Micro {
    var mb: Micro = .{
        .off = src.off + rel_off,
        .len = len,
        .sh = try Shared.init(m.gpa, (len + p.span - 1) / p.span),
    };
    errdefer mb.deinit(m.gpa);
    try mb.sh.setBos(m.gpa, m.s, &m.cfg, p.ids[mb.off..][0..len]);
    mb.sh.floor = src.sh.floor;
    var sc = m.scope();
    defer sc.deinit();
    mb.x = sc.out(try sc.contiguous(try sc.slice(src.x, 0, rel_off, rel_off + len)));
    mb.cpre = sc.out(try sc.contiguous(try sc.slice(src.cpre, 0, rel_off, rel_off + len)));
    return mb;
}

fn moveSharedSpans(dst: *Shared, src: *Shared, dst_span_off: usize) void {
    const n = src.topk.len;
    std.debug.assert(dst_span_off + n <= dst.topk.len);
    for (0..n) |i| {
        const d = dst_span_off + i;
        w_mod.freeHandle(&dst.topk[d]);
        dst.topk[d] = src.topk[i];
        src.topk[i] = none;
        dst.topk_ratio[d] = src.topk_ratio[i];
        w_mod.freeHandle(&dst.cand[d]);
        dst.cand[d] = src.cand[i];
        src.cand[i] = none;
        dst.clearUnpacked(d);
        dst.urows[d] = src.urows[i];
        src.urows[i] = none;
        dst.uids[d] = src.uids[i];
        src.uids[i] = none;
        dst.usrc[d] = src.usrc[i];
        dst.uclen[d] = src.uclen[i];
        src.usrc[i] = std.math.maxInt(usize);
        src.uclen[i] = 0;
        dst.topk_windowed[d] = src.topk_windowed[i];
    }
}

fn rejoinMicro(m: *const Model, dst: *Micro, left: *Micro, right: *Micro) !void {
    std.debug.assert(left.off == dst.off and right.off == left.off + left.len and left.len + right.len == dst.len);
    var sc = m.scope();
    defer sc.deinit();
    const nx = sc.out(try sc.concat(&.{ left.x, right.x }, 0));
    errdefer _ = mlx.mlx_array_free(nx);
    const npre = sc.out(try sc.concat(&.{ left.cpre, right.cpre }, 0));
    replaceHandle(&dst.x, nx);
    replaceHandle(&dst.cpre, npre);
    w_mod.freeHandle(&left.x);
    w_mod.freeHandle(&left.cpre);
    w_mod.freeHandle(&right.x);
    w_mod.freeHandle(&right.cpre);
    const n_left = left.sh.topk.len;
    std.debug.assert(n_left + right.sh.topk.len == dst.sh.topk.len);
    moveSharedSpans(&dst.sh, &left.sh, 0);
    moveSharedSpans(&dst.sh, &right.sh, n_left);
}

fn stepMicroSolo(
    m: *Model,
    p: *Pass,
    mb: *Micro,
    pend: *?Flight,
    li: usize,
    active: ?@import("../ablation.zig").Active,
    actx: mla.AttnCtx,
    mctx: moe_mod.MoeCtx,
    ectx: moe_mod.MoeCtx,
) !void {
    maybeAheadEngram(m, p);
    mb.sh.visit = li;
    var f = if (pend.* != null)
        try microAttnWithPend(m, p, mb, li, pend, active, actx)
    else
        try microAttn(m, p, mb, li, null, null, actx, ectx);
    defer f.deinit();
    pend.* = try microFfn(m, mb, li, &f, active, mctx);
}

fn stepMicroPair(
    m: *Model,
    p: *Pass,
    a: *Micro,
    pend_a: *?Flight,
    li_a: usize,
    b: *Micro,
    pend_b: *?Flight,
    li_b: usize,
    active: ?@import("../ablation.zig").Active,
    actx: mla.AttnCtx,
    mctx: moe_mod.MoeCtx,
    ectx: moe_mod.MoeCtx,
) !void {
    maybeAheadEngram(m, p);
    a.sh.visit = li_a;
    b.sh.visit = li_b;
    var fa = if (pend_a.* != null)
        try microAttnWithPend(m, p, a, li_a, pend_a, active, actx)
    else
        try microAttn(m, p, a, li_a, null, null, actx, ectx);
    defer fa.deinit();
    var fb = if (pend_b.* != null)
        try microAttnWithPend(m, p, b, li_b, pend_b, active, actx)
    else
        try microAttn(m, p, b, li_b, null, null, actx, ectx);
    defer fb.deinit();
    pend_a.* = try microFfn(m, a, li_a, &fa, active, mctx);
    pend_b.* = try microFfn(m, b, li_b, &fb, active, mctx);
}

const SettlePending = struct { mb: *Micro, pend: *?Flight };

/// Interleaved step where `b` enters Layer `l0` (`li_b == l0`, `pend_b == null`) while `a` runs `li_a`,
/// overlapping `b`'s L1 Engram `allGather` behind `a`'s attention in strict FIFO TP collective order.
fn stepMicroWithEngramB(
    m: *Model,
    p: *Pass,
    pf: *engram.Prefetch,
    a: *Micro,
    pend_a: *?Flight,
    li_a: usize,
    b: *Micro,
    pend_b: *?Flight,
    li_b: usize,
    b_at: usize,
    b_local_n: usize,
    sp_b: moe_mod.EngramShard,
    last_span: bool,
    settle_before_a: ?SettlePending,
    active: ?@import("../ablation.zig").Active,
    actx: mla.AttnCtx,
    mctx: moe_mod.MoeCtx,
    ectx: moe_mod.MoeCtx,
) !void {
    maybeAheadEngram(m, p);
    a.sh.visit = li_a;
    b.sh.visit = li_b;
    const rows_b = try loadMicrobatchEngramSpan(m, p, pf, 0, b_at, b_local_n, last_span);
    defer _ = mlx.mlx_array_free(rows_b);
    var eng_b = try EngramFlight.start(m, ectx, &m.engrams[0], b.x, rows_b, sp_b);
    defer eng_b.deinit();
    var fa = if (settle_before_a) |s| blk: {
        try landPend(m, s.mb, s.pend, active);
        break :blk try microAttn(m, p, a, li_a, null, null, actx, ectx);
    } else try microAttnWithPend(m, p, a, li_a, pend_a, active, actx);
    defer fa.deinit();
    try eng_b.land(ectx, &b.x);
    var fb = try microAttn(m, p, b, li_b, null, null, actx, ectx);
    defer fb.deinit();
    pend_a.* = try microFfn(m, a, li_a, &fa, active, mctx);
    pend_b.* = try microFfn(m, b, li_b, &fb, active, mctx);
}

/// Runs one full-width lockstep `(mb_a, mb_b)` encoder layer `li`, handling both 2-half and 4-quarter
/// split-local Engram prefetches cleanly.
fn runEncoderLockstepLayer(
    m: *Model,
    p: *Pass,
    mb_a: *Micro,
    mb_b: *Micro,
    pend_a: *?Flight,
    pend_b: *?Flight,
    li: usize,
    qplan: ?QuarterPlan,
    cold_mb1: bool,
    defer_expand: bool,
    active: ?@import("../ablation.zig").Active,
    actx: mla.AttnCtx,
    mctx: moe_mod.MoeCtx,
    ectx: moe_mod.MoeCtx,
) !void {
    const gpa = m.gpa;
    const c = &m.cfg;
    mb_a.sh.visit = li;
    mb_b.sh.visit = li;
    if (comptime build_options.test_seams) if (m.visits_built) |l| try l.append(gpa, li);
    maybeAheadEngram(m, p);
    const eng_ei = c.engram.layerAt(li);
    const dspark_slot: ?usize = if (m.drafting(p.st)) blk: {
        for (c.dspark.targets[0..c.dspark.n_targets], 0..) |tl, t| if (tl == li) break :blk t;
        break :blk null;
    } else null;
    var tgt_a = none;
    defer w_mod.freeHandle(&tgt_a);
    var tgt_b = none;
    defer w_mod.freeHandle(&tgt_b);

    const sp_eng_a = if (eng_ei != null) moe_mod.engramShardFits(ectx, mb_a.len) else null;
    const sp_eng_b = if (eng_ei != null) moe_mod.engramShardFits(ectx, mb_b.len) else null;
    const split_local_engram = eng_ei != null and p.engram_local_tokens != 0 and
        sp_eng_a != null and sp_eng_b != null and
        plan_api.current().mode != .dry and
        p.engram_pf != null and !p.engram_pf.?.covers(p.p0, p.engram_local_tokens);

    if (split_local_engram) {
        const ei = eng_ei.?;
        const pf = p.engram_pf.?;
        const nc = m.hash.?.cols();
        const sp_a = sp_eng_a.?;
        const sp_b = sp_eng_b.?;
        const len_a_local = mb_a.len / sp_a.size;
        const len_b_local = mb_b.len / sp_b.size;

        if (qplan) |qp| {
            const ql = qp.local_len;
            const at0 = p.p0;
            const at1 = at0 + ql[0];
            const at2 = at1 + ql[1];
            const at3 = at2 + ql[2];
            if (ei == 0) {
                // Warm Chunk 0 with 4-quarter L1 prefetch: pipeline all 4 quarter `allGather`s
                // in strict FIFO order so every collective hides behind the next quarter's pack or Attn(MB0).
                try landPend(m, mb_a, pend_a, active);
                var xa0 = none;
                defer w_mod.freeHandle(&xa0);
                var xa1 = none;
                defer w_mod.freeHandle(&xa1);
                {
                    var s_sc = m.scope();
                    defer s_sc.deinit();
                    xa0 = s_sc.out(try s_sc.slice(mb_a.x, 0, 0, qp.len[0]));
                    xa1 = s_sc.out(try s_sc.slice(mb_a.x, 0, qp.len[0], mb_a.len));
                }

                const r0 = try loadMicrobatchEngramSpan(m, p, pf, 0, at0, ql[0] * nc, false);
                defer _ = mlx.mlx_array_free(r0);
                var eq0 = try EngramFlight.start(m, ectx, &m.engrams[0], xa0, r0, qp.sp[0]);
                defer eq0.deinit();
                const r1 = try loadMicrobatchEngramSpan(m, p, pf, 0, at1, ql[1] * nc, false);
                defer _ = mlx.mlx_array_free(r1);
                var eq1 = try EngramFlight.start(m, ectx, &m.engrams[0], xa1, r1, qp.sp[1]);
                defer eq1.deinit();

                try landPend(m, mb_b, pend_b, active);
                var xb0 = none;
                defer w_mod.freeHandle(&xb0);
                var xb1 = none;
                defer w_mod.freeHandle(&xb1);
                {
                    var s_sc = m.scope();
                    defer s_sc.deinit();
                    xb0 = s_sc.out(try s_sc.slice(mb_b.x, 0, 0, qp.len[2]));
                    xb1 = s_sc.out(try s_sc.slice(mb_b.x, 0, qp.len[2], mb_b.len));
                }

                const r2 = try loadMicrobatchEngramSpan(m, p, pf, 0, at2, ql[2] * nc, false);
                defer _ = mlx.mlx_array_free(r2);
                var eq2 = try EngramFlight.start(m, ectx, &m.engrams[0], xb0, r2, qp.sp[2]);
                defer eq2.deinit();
                const r3 = try loadMicrobatchEngramSpan(m, p, pf, 0, at3, ql[3] * nc, m.engrams.len == 1);
                defer _ = mlx.mlx_array_free(r3);
                var eq3 = try EngramFlight.start(m, ectx, &m.engrams[0], xb1, r3, qp.sp[3]);
                defer eq3.deinit();

                try eq0.land(ectx, &xa0);
                try eq1.land(ectx, &xa1);
                {
                    var jsc = m.scope();
                    defer jsc.deinit();
                    replaceHandle(&mb_a.x, jsc.out(try jsc.concat(&.{ xa0, xa1 }, 0)));
                }
                var fa = try microAttn(m, p, mb_a, li, null, if (dspark_slot != null) &tgt_a else null, actx, ectx);
                defer fa.deinit();

                try eq2.land(ectx, &xb0);
                try eq3.land(ectx, &xb1);
                {
                    var jsc = m.scope();
                    defer jsc.deinit();
                    replaceHandle(&mb_b.x, jsc.out(try jsc.concat(&.{ xb0, xb1 }, 0)));
                }
                var fb = try microAttn(m, p, mb_b, li, null, if (dspark_slot != null) &tgt_b else null, actx, ectx);
                defer fb.deinit();

                if (dspark_slot) |t| {
                    var jsc = m.scope();
                    defer jsc.deinit();
                    replaceHandle(&p.targets[t], jsc.out(try jsc.concat(&.{ tgt_a, tgt_b }, 0)));
                }
                pend_a.* = try microFfn(m, mb_a, li, &fa, active, mctx);
                pend_b.* = try microFfn(m, mb_b, li, &fb, active, mctx);
            } else {
                // Table >= 1 (`L14`): `(at0, at1)` and `(at2, at3)` hold contiguous MB0/MB1 shards.
                try landPend(m, mb_a, pend_a, active);
                const rows_a = try loadMicrobatchEngramPair(m, p, pf, ei, at0, ql[0] * nc, at1, ql[1] * nc, false);
                defer _ = mlx.mlx_array_free(rows_a);
                var eng_a = try EngramFlight.start(m, ectx, &m.engrams[ei], mb_a.x, rows_a, sp_a);
                defer eng_a.deinit();

                try landPend(m, mb_b, pend_b, active);
                const rows_b = try loadMicrobatchEngramPair(m, p, pf, ei, at2, ql[2] * nc, at3, ql[3] * nc, true);
                defer _ = mlx.mlx_array_free(rows_b);
                var eng_b = try EngramFlight.start(m, ectx, &m.engrams[ei], mb_b.x, rows_b, sp_b);
                defer eng_b.deinit();

                try eng_a.land(ectx, &mb_a.x);
                var fa = try microAttn(m, p, mb_a, li, null, if (dspark_slot != null) &tgt_a else null, actx, ectx);
                defer fa.deinit();

                try eng_b.land(ectx, &mb_b.x);
                var fb = try microAttn(m, p, mb_b, li, null, if (dspark_slot != null) &tgt_b else null, actx, ectx);
                defer fb.deinit();

                if (dspark_slot) |t| {
                    var jsc = m.scope();
                    defer jsc.deinit();
                    replaceHandle(&p.targets[t], jsc.out(try jsc.concat(&.{ tgt_a, tgt_b }, 0)));
                }
                pend_a.* = try microFfn(m, mb_a, li, &fa, active, mctx);
                pend_b.* = try microFfn(m, mb_b, li, &fb, active, mctx);
            }
        } else {
            try landPend(m, mb_a, pend_a, active);
            const rows_a = try loadMicrobatchEngramSpan(m, p, pf, ei, p.p0, len_a_local * nc, false);
            defer _ = mlx.mlx_array_free(rows_a);
            var eng_a = try EngramFlight.start(m, ectx, &m.engrams[ei], mb_a.x, rows_a, sp_a);
            defer eng_a.deinit();

            try landPend(m, mb_b, pend_b, active);

            if (ei == 0 and p.p0 == 0 and cold_mb1) {
                try eng_a.land(ectx, &mb_a.x);
                var fa = try microAttn(m, p, mb_a, li, null, if (dspark_slot != null) &tgt_a else null, actx, ectx);
                defer fa.deinit();

                const rows_b = try loadMicrobatchEngramSpan(m, p, pf, ei, p.p0 + len_a_local, len_b_local * nc, true);
                defer _ = mlx.mlx_array_free(rows_b);
                var eng_b = try EngramFlight.start(m, ectx, &m.engrams[ei], mb_b.x, rows_b, sp_b);
                defer eng_b.deinit();
                try eng_b.land(ectx, &mb_b.x);

                var fb = try microAttn(m, p, mb_b, li, null, if (dspark_slot != null) &tgt_b else null, actx, ectx);
                defer fb.deinit();

                if (dspark_slot) |t| {
                    var jsc = m.scope();
                    defer jsc.deinit();
                    replaceHandle(&p.targets[t], jsc.out(try jsc.concat(&.{ tgt_a, tgt_b }, 0)));
                }
                pend_a.* = try microFfn(m, mb_a, li, &fa, active, mctx);
                pend_b.* = try microFfn(m, mb_b, li, &fb, active, mctx);
            } else {
                const rows_b = try loadMicrobatchEngramSpan(m, p, pf, ei, p.p0 + len_a_local, len_b_local * nc, true);
                defer _ = mlx.mlx_array_free(rows_b);
                var eng_b = try EngramFlight.start(m, ectx, &m.engrams[ei], mb_b.x, rows_b, sp_b);
                defer eng_b.deinit();
                try eng_a.land(ectx, &mb_a.x);

                var fa = try microAttn(m, p, mb_a, li, null, if (dspark_slot != null) &tgt_a else null, actx, ectx);
                defer fa.deinit();

                try eng_b.land(ectx, &mb_b.x);
                var fb = try microAttn(m, p, mb_b, li, null, if (dspark_slot != null) &tgt_b else null, actx, ectx);
                defer fb.deinit();

                if (dspark_slot) |t| {
                    var jsc = m.scope();
                    defer jsc.deinit();
                    replaceHandle(&p.targets[t], jsc.out(try jsc.concat(&.{ tgt_a, tgt_b }, 0)));
                }
                pend_a.* = try microFfn(m, mb_a, li, &fa, active, mctx);
                pend_b.* = try microFfn(m, mb_b, li, &fb, active, mctx);
            }
        }
    } else {
        const eng: ?MicroEngram = if (eng_ei) |ei| .{ .ei = ei, .table = try loadMicrobatchEngram(m, p, ei), .nc = m.hash.?.cols() } else null;
        const fuse_a = defer_expand and pend_a.* != null and eng == null and dspark_slot == null;
        const fuse_b = defer_expand and pend_b.* != null and eng == null and dspark_slot == null;

        if (!fuse_a) try landPend(m, mb_a, pend_a, active);

        var eng_a: ?EngramFlight = if (sp_eng_a) |sp| try startMicroEngram(m, mb_a, eng.?, ectx, sp) else null;
        defer if (eng_a) |*f| f.deinit();

        if (eng_a != null or sp_eng_b != null) try landPend(m, mb_b, pend_b, active);
        var eng_b: ?EngramFlight = if (sp_eng_b) |sp| try startMicroEngram(m, mb_b, eng.?, ectx, sp) else null;
        defer if (eng_b) |*f| f.deinit();
        if (eng_a) |*f| try f.land(ectx, &mb_a.x);

        var fa = if (fuse_a)
            try microAttnWithPend(m, p, mb_a, li, pend_a, active, actx)
        else
            try microAttn(m, p, mb_a, li, if (eng_a == null) eng else null, if (dspark_slot != null) &tgt_a else null, actx, ectx);
        defer fa.deinit();

        if (!fuse_b) {
            if (eng_a == null and eng_b == null) try landPend(m, mb_b, pend_b, active);
            if (eng_b) |*f| try f.land(ectx, &mb_b.x);
        }
        var fb = if (fuse_b)
            try microAttnWithPend(m, p, mb_b, li, pend_b, active, actx)
        else
            try microAttn(m, p, mb_b, li, if (eng_b == null) eng else null, if (dspark_slot != null) &tgt_b else null, actx, ectx);
        defer fb.deinit();

        if (dspark_slot) |t| {
            var jsc = m.scope();
            defer jsc.deinit();
            replaceHandle(&p.targets[t], jsc.out(try jsc.concat(&.{ tgt_a, tgt_b }, 0)));
        }

        pend_a.* = try microFfn(m, mb_a, li, &fa, active, mctx);
        pend_b.* = try microFfn(m, mb_b, li, &fb, active, mctx);
    }

    if (!defer_expand) {
        try landPend(m, mb_a, pend_a, active);
        try landPend(m, mb_b, pend_b, active);
        var ev: std.ArrayList(A) = .empty;
        defer ev.deinit(gpa);
        try ev.appendSlice(gpa, &.{ mb_a.x, mb_a.cpre, mb_b.x, mb_b.cpre });
        if (dspark_slot) |t| try ev.append(gpa, p.targets[t]);
        try w_mod.appendStateArrays(gpa, &ev, &p.st.layers[li]);
        try evalAll(ev.items);
    }
}

/// Cold Chunk-0 4-quarter convergent schedule covering `l0 .. qp.rejoin_layer` (inclusive):
/// splits `MB0 -> (Q0, Q1)` and `MB1 -> (Q2, Q3)`, starts `Q0` as soon as its quarter lands from NVMe
/// (halving cold L1 wait), pairs every subsequent step across two quarters so RDMA AllReduces and
/// `Q1..Q3` Engram `allGather`s stay 100% overlapped, and rejoins `(Q0, Q1) -> MB0` and `(Q2, Q3) -> MB1`
/// at `qp.rejoin_layer` so all remaining layers (`rejoin_layer + 1 .. end_layer`, incl. `L14` Engram)
/// execute in full-width lockstep with zero Phase-3 solo epilogue `fence_wait`.
fn runEncoderQuarterConverge(
    m: *Model,
    p: *Pass,
    mb_a: *Micro,
    mb_b: *Micro,
    pend_a: *?Flight,
    pend_b: *?Flight,
    qp: QuarterPlan,
    l0: usize,
    active: ?@import("../ablation.zig").Active,
    actx: mla.AttnCtx,
    mctx: moe_mod.MoeCtx,
    ectx: moe_mod.MoeCtx,
) !void {
    const gpa = m.gpa;
    const pf = p.engram_pf.?;
    const nc = m.hash.?.cols();
    const k0 = qp.k0;
    const half_k = k0 / 2;
    const ql = qp.local_len;
    const at = [4]usize{ p.p0, p.p0 + ql[0], p.p0 + ql[0] + ql[1], p.p0 + ql[0] + ql[1] + ql[2] };

    var qs: [4]?Micro = .{ null, null, null, null };
    defer for (&qs) |*qm| if (qm.*) |*mb| mb.deinit(gpa);
    var pends: [4]?Flight = .{ null, null, null, null };
    defer for (&pends) |*fp| if (fp.*) |*f| f.deinit();

    // Land `pend_a` (MB0 L0 FFN), split `MB0 -> (Q0, Q1)`, load `Q0` L1 Engram while `pend_b` is in flight,
    // overlap `Q0` L1 `allGather` behind `landPend(MB1)` + splitting `MB1 -> (Q2, Q3)` in strict FIFO order.
    try landPend(m, mb_a, pend_a, active);
    qs[0] = try splitMicroFrom(m, p, mb_a, 0, qp.len[0]);
    qs[1] = try splitMicroFrom(m, p, mb_a, qp.len[0], qp.len[1]);
    w_mod.freeHandle(&mb_a.x);
    w_mod.freeHandle(&mb_a.cpre);

    const q0 = &qs[0].?;
    const q1 = &qs[1].?;
    q0.sh.visit = l0;
    const rows_q0 = try loadMicrobatchEngramSpan(m, p, pf, 0, at[0], ql[0] * nc, false);
    defer _ = mlx.mlx_array_free(rows_q0);
    var eng_q0 = try EngramFlight.start(m, ectx, &m.engrams[0], q0.x, rows_q0, qp.sp[0]);
    defer eng_q0.deinit();

    try landPend(m, mb_b, pend_b, active);
    qs[2] = try splitMicroFrom(m, p, mb_b, 0, qp.len[2]);
    qs[3] = try splitMicroFrom(m, p, mb_b, qp.len[2], qp.len[3]);
    w_mod.freeHandle(&mb_b.x);
    w_mod.freeHandle(&mb_b.cpre);
    const q2 = &qs[2].?;
    const q3 = &qs[3].?;

    try eng_q0.land(ectx, &q0.x);

    // Stage 1: Q0 solo `l0 .. l0 + k0` while NVMe finishes Q1's L1 quarter.
    for (l0..l0 + k0) |li| {
        try stepMicroSolo(m, p, q0, &pends[0], li, active, actx, mctx, ectx);
    }

    // Stage 2: Pair `(Q0: l0+k0..l0+2*k0, Q1: l0..l0+k0)` while NVMe finishes Q2's L1 quarter.
    try stepMicroWithEngramB(m, p, pf, q0, &pends[0], l0 + k0, q1, &pends[1], l0, at[1], ql[1] * nc, qp.sp[1], false, null, active, actx, mctx, ectx);
    for (1..k0) |s| {
        try stepMicroPair(m, p, q0, &pends[0], l0 + k0 + s, q1, &pends[1], l0 + s, active, actx, mctx, ectx);
    }

    // Stage 3: Pause Q0 at `l0 + 2*k0`; pair `(Q1: l0+k0..l0+2*k0, Q2: l0..l0+k0)` while NVMe finishes Q3's L1 quarter.
    try landPend(m, q0, &pends[0], active);
    try stepMicroWithEngramB(m, p, pf, q1, &pends[1], l0 + k0, q2, &pends[2], l0, at[2], ql[2] * nc, qp.sp[2], false, null, active, actx, mctx, ectx);
    for (1..k0) |s| {
        try stepMicroPair(m, p, q1, &pends[1], l0 + k0 + s, q2, &pends[2], l0 + s, active, actx, mctx, ectx);
    }

    // Stage 4: Pause Q2 at `l0 + k0`; catch Q3 up `l0..l0+k0` by pairing `half_k` steps with Q0 and `half_k` steps with Q1,
    // advancing both Q0 and Q1 equally to `rejoin_layer = l0 + 2*k0 + half_k`.
    try landPend(m, q1, &pends[1], active);
    const l_st4 = l0 + 2 * k0;
    try stepMicroWithEngramB(m, p, pf, q0, &pends[0], l_st4, q3, &pends[3], l0, at[3], ql[3] * nc, qp.sp[3], m.engrams.len == 1, .{ .mb = q2, .pend = &pends[2] }, active, actx, mctx, ectx);
    for (1..half_k) |s| {
        try stepMicroPair(m, p, q0, &pends[0], l_st4 + s, q3, &pends[3], l0 + s, active, actx, mctx, ectx);
    }
    try landPend(m, q0, &pends[0], active);
    for (0..half_k) |s| {
        try stepMicroPair(m, p, q1, &pends[1], l_st4 + s, q3, &pends[3], l0 + half_k + s, active, actx, mctx, ectx);
    }

    // Stage 5: Catch `(Q2, Q3)` up together `l0+k0 .. rejoin_layer` while Q0 & Q1 rest at `rejoin_layer`.
    try landPend(m, q1, &pends[1], active);
    for (l0 + k0..qp.rejoin_layer) |li| {
        try stepMicroPair(m, p, q2, &pends[2], li, q3, &pends[3], li, active, actx, mctx, ectx);
    }

    // Rejoin `(Q0, Q1) -> MB0` and `(Q2, Q3) -> MB1` and execute `rejoin_layer` in full-width lockstep,
    // overlapping `pends[3]` behind `MB0`'s attention in strict FIFO collective order.
    maybeAheadEngram(m, p);
    const rl = qp.rejoin_layer;
    mb_a.sh.visit = rl;
    mb_b.sh.visit = rl;
    try rejoinMicro(m, mb_a, q0, q1);
    try landPend(m, q2, &pends[2], active);
    var fa = try microAttn(m, p, mb_a, rl, null, null, actx, ectx);
    defer fa.deinit();
    try landPend(m, q3, &pends[3], active);
    try rejoinMicro(m, mb_b, q2, q3);
    var fb = try microAttn(m, p, mb_b, rl, null, null, actx, ectx);
    defer fb.deinit();
    pend_a.* = try microFfn(m, mb_a, rl, &fa, active, mctx);
    pend_b.* = try microFfn(m, mb_b, rl, &fb, active, mctx);
}

/// 2-microbatch pipelined encoder prefill (`0..end_layer`): splits `L` rows into `A = [0..half)` and
/// `B = [half..L)` so causal Attention(A) writes KV rows `p0..p0+half`, starts its collective, and immediately runs
/// causal Attention(B) (reading A's committed KV rows) while A's crosses TB5 RDMA; likewise overlaps the
/// Attention(B) / MoE(A) / MoE(B) collectives with the other microbatch's GPU work, carrying MoE(B)'s collective
/// across the layer boundary into `li + 1`.
pub fn runEncoderMicrobatch(m: *Model, p: *Pass, end_layer: usize, half: usize) !void {
    const gpa = m.gpa;
    const c = &m.cfg;
    const L = p.ids.len;
    const actx = m.attnCtx();
    const mctx = m.moeCtx();
    var ectx = mctx;
    const active = p.st.ablation;
    ectx.ablation = active;
    if (p.engram_local_tokens != 0) {
        if (ectx.engram_shard) |*sp| sp.rows_local = true else return error.TpLost;
    }
    var mb_a = try Micro.init(m, p, 0, half);
    defer mb_a.deinit(gpa);
    var mb_b = try Micro.init(m, p, half, L - half);
    defer mb_b.deinit(gpa);

    var pend_a: ?Flight = null;
    defer if (pend_a) |*f| f.deinit();
    var pend_b: ?Flight = null;
    defer if (pend_b) |*f| f.deinit();
    const defer_expand = !m.sync_layers;

    // On Chunk 0 (`p0 == 0`) with split local Engram, check once before Layer 0 (while TP worker is
    // idle) whether Chunk 0 is cold. Warm chunks stay on the zero-overhead 2-microbatch lockstep path;
    // cold large chunks use the 4-quarter convergent schedule (halving cold L1 wait + eliminating Phase-3
    // solo epilogue `fence_wait`), falling back to 2-half wavefront stagger on smaller cold chunks.
    const l0: usize = if (c.engram.n > 0) c.engram.layers[0] else end_layer;
    const next_eng: usize = if (c.engram.n > 1) c.engram.layers[1] else end_layer;
    const sp_l0_a = if (l0 < end_layer) moe_mod.engramShardFits(ectx, mb_a.len) else null;
    const sp_l0_b = if (l0 < end_layer) moe_mod.engramShardFits(ectx, mb_b.len) else null;
    const visits_untracked = if (comptime build_options.test_seams) m.visits_built == null else true;
    const no_encoder_dspark = blk: {
        if (!m.drafting(p.st)) break :blk true;
        for (c.dspark.targets[0..c.dspark.n_targets]) |tl| if (tl < end_layer) break :blk false;
        break :blk true;
    };
    const qplan: ?QuarterPlan = blk: {
        if (plan_api.current().mode == .dry or p.engram_local_tokens == 0) break :blk null;
        const pf = p.engram_pf orelse break :blk null;
        const qp = engramQuarterPlanFor(m, p.st, L, p.span, p.p0, p.img.ctx != null) orelse break :blk null;
        if (!hasQuarterPrefetch(pf, p.p0, qp)) break :blk null;
        break :blk qp;
    };
    const can_check_cold = p.p0 == 0 and defer_expand and p.st.offload_rt == null and
        !moe_mod.streamsExperts(&m.experts) and
        plan_api.current().mode != .dry and
        p.engram_local_tokens != 0 and p.engram_pf != null and !p.engram_pf.?.covers(p.p0, p.engram_local_tokens) and
        l0 < end_layer and sp_l0_a != null and sp_l0_b != null and
        m.hash != null and m.engrams.len > 0 and visits_untracked and no_encoder_dspark;
    const cold_mb1: bool = if (can_check_cold) try detectColdMb1(m, p, ectx, qplan) else false;
    const use_quarter_converge = cold_mb1 and qplan != null;
    const stagger_k: usize = if (cold_mb1 and !use_quarter_converge)
        encoderStaggerLayers(mb_b.len / sp_l0_b.?.size, l0, next_eng, end_layer)
    else
        0;

    const normal_end = if (use_quarter_converge or stagger_k > 0) l0 else end_layer;
    for (0..normal_end) |li| {
        try runEncoderLockstepLayer(m, p, &mb_a, &mb_b, &pend_a, &pend_b, li, qplan, cold_mb1, defer_expand, active, actx, mctx, ectx);
    }

    if (use_quarter_converge) {
        const qp = qplan.?;
        try runEncoderQuarterConverge(m, p, &mb_a, &mb_b, &pend_a, &pend_b, qp, l0, active, actx, mctx, ectx);
        for (qp.rejoin_layer + 1..end_layer) |li| {
            try runEncoderLockstepLayer(m, p, &mb_a, &mb_b, &pend_a, &pend_b, li, qplan, false, defer_expand, active, actx, mctx, ectx);
        }
    } else if (stagger_k > 0) {
        const pf = p.engram_pf.?;
        const nc = m.hash.?.cols();
        const sp_a = sp_l0_a.?;
        const sp_b = sp_l0_b.?;
        const len_a_local = mb_a.len / sp_a.size;
        const len_b_local = mb_b.len / sp_b.size;

        // Phase 1: MB0 solo prelude `l0 .. l0 + stagger_k` (`L1 .. L(stagger_k)`).
        // Runs causally ahead (MB0 reads/writes only `[0, half)`) while NVMe reads MB1's Layer-1 rows.
        {
            maybeAheadEngram(m, p);
            mb_a.sh.visit = l0;
            try landPend(m, &mb_a, &pend_a, active);
            const rows_a = try loadMicrobatchEngramSpan(m, p, pf, 0, p.p0, len_a_local * nc, false);
            defer _ = mlx.mlx_array_free(rows_a);
            var eng_a = try EngramFlight.start(m, ectx, &m.engrams[0], mb_a.x, rows_a, sp_a);
            defer eng_a.deinit();
            try landPend(m, &mb_b, &pend_b, active);
            try eng_a.land(ectx, &mb_a.x);
            var fa = try microAttn(m, p, &mb_a, l0, null, null, actx, ectx);
            defer fa.deinit();
            pend_a = try microFfn(m, &mb_a, l0, &fa, active, mctx);
        }
        for (l0 + 1..l0 + stagger_k) |li_a| {
            try stepMicroSolo(m, p, &mb_a, &pend_a, li_a, active, actx, mctx, ectx);
        }

        // Phase 2: Wavefront interleaved `(li_a = l0 + stagger_k + s, li_b = l0 + s)` keeping 100%
        // GPU||RDMA overlap across all remaining layers (both MB0 and MB1 remain strictly monotonic).
        const wave_steps = end_layer - (l0 + stagger_k);
        for (0..wave_steps) |s| {
            const li_a = l0 + stagger_k + s;
            const li_b = l0 + s;
            maybeAheadEngram(m, p);
            mb_a.sh.visit = li_a;
            mb_b.sh.visit = li_b;
            const eng_a_ei = c.engram.layerAt(li_a);
            const eng_b_ei = c.engram.layerAt(li_b);

            if (eng_a_ei != null) {
                const ei_a = eng_a_ei.?;
                try landPend(m, &mb_a, &pend_a, active);
                const rows_a = try loadMicrobatchEngramSpan(m, p, pf, ei_a, p.p0, len_a_local * nc, false);
                defer _ = mlx.mlx_array_free(rows_a);
                var eng_a = try EngramFlight.start(m, ectx, &m.engrams[ei_a], mb_a.x, rows_a, sp_a);
                defer eng_a.deinit();

                try landPend(m, &mb_b, &pend_b, active);
                var eng_b: ?EngramFlight = null;
                defer if (eng_b) |*f| f.deinit();
                if (eng_b_ei) |ei_b| {
                    const rows_b = try loadMicrobatchEngramSpan(m, p, pf, ei_b, p.p0 + len_a_local, len_b_local * nc, true);
                    defer _ = mlx.mlx_array_free(rows_b);
                    eng_b = try EngramFlight.start(m, ectx, &m.engrams[ei_b], mb_b.x, rows_b, sp_b);
                }

                try eng_a.land(ectx, &mb_a.x);
                var fa = try microAttn(m, p, &mb_a, li_a, null, null, actx, ectx);
                defer fa.deinit();

                if (eng_b) |*f| try f.land(ectx, &mb_b.x);
                var fb = try microAttn(m, p, &mb_b, li_b, null, null, actx, ectx);
                defer fb.deinit();

                pend_a = try microFfn(m, &mb_a, li_a, &fa, active, mctx);
                pend_b = try microFfn(m, &mb_b, li_b, &fb, active, mctx);
            } else if (eng_b_ei) |ei_b| {
                // Keep FIFO TP collective order: await `pend_a` (and launch `fa`), then await `pend_b`,
                // overlap `eng_b` allGather behind `fa`, then launch `fb`, `microFfn(A)`, `microFfn(B)`.
                var fa = if (pend_a != null)
                    try microAttnWithPend(m, p, &mb_a, li_a, &pend_a, active, actx)
                else
                    try microAttn(m, p, &mb_a, li_a, null, null, actx, ectx);
                defer fa.deinit();

                try landPend(m, &mb_b, &pend_b, active);
                const rows_b = try loadMicrobatchEngramSpan(m, p, pf, ei_b, p.p0 + len_a_local, len_b_local * nc, true);
                defer _ = mlx.mlx_array_free(rows_b);
                var eng_b = try EngramFlight.start(m, ectx, &m.engrams[ei_b], mb_b.x, rows_b, sp_b);
                defer eng_b.deinit();
                try eng_b.land(ectx, &mb_b.x);

                var fb = try microAttn(m, p, &mb_b, li_b, null, null, actx, ectx);
                defer fb.deinit();

                pend_a = try microFfn(m, &mb_a, li_a, &fa, active, mctx);
                pend_b = try microFfn(m, &mb_b, li_b, &fb, active, mctx);
            } else {
                try stepMicroPair(m, p, &mb_a, &pend_a, li_a, &mb_b, &pend_b, li_b, active, actx, mctx, ectx);
            }
        }

        // Phase 3: MB1 solo epilogue `end_layer - stagger_k .. end_layer` (FIFO collective order
        // drains `pend_a` before MB1's final epilogue `pend_b` lands, then both join after the loop).
        for (end_layer - stagger_k..end_layer) |li_b| {
            if (c.engram.layerAt(li_b)) |ei_b| {
                maybeAheadEngram(m, p);
                mb_b.sh.visit = li_b;
                try landPend(m, &mb_b, &pend_b, active);
                const rows_b = try loadMicrobatchEngramSpan(m, p, pf, ei_b, p.p0 + len_a_local, len_b_local * nc, true);
                defer _ = mlx.mlx_array_free(rows_b);
                var eng_b = try EngramFlight.start(m, ectx, &m.engrams[ei_b], mb_b.x, rows_b, sp_b);
                defer eng_b.deinit();
                try eng_b.land(ectx, &mb_b.x);
                try stepMicroSolo(m, p, &mb_b, &pend_b, li_b, active, actx, mctx, ectx);
            } else {
                try stepMicroSolo(m, p, &mb_b, &pend_b, li_b, active, actx, mctx, ectx);
            }
        }
    }

    // Land the final layer's MoE collectives and rejoin A + B into `p.x` and `p.cpre`.
    try landPend(m, &mb_a, &pend_a, active);
    try landPend(m, &mb_b, &pend_b, active);
    {
        var join_sc = m.scope();
        defer join_sc.deinit();
        const x_j = try join_sc.concat(&.{ mb_a.x, mb_b.x }, 0);
        const c_j = try join_sc.concat(&.{ mb_a.cpre, mb_b.cpre }, 0);
        const nx = join_sc.out(x_j);
        const npre = join_sc.out(c_j);
        _ = mlx.mlx_array_free(p.x);
        _ = mlx.mlx_array_free(p.cpre);
        p.x = nx;
        p.cpre = npre;
    }
    if (m.sync_layers) try evalAll(&.{ p.x, p.cpre });
}

fn landPend(m: *const Model, mb: *Micro, pend: *?Flight, active: ?@import("../ablation.zig").Active) !void {
    const f = if (pend.*) |*f| f else return;
    defer {
        f.deinit();
        pend.* = null;
    }
    try mb.expand(m, f, active);
}

/// Runs backbone layers `[from, to)` for single-request `p`, inserting the Cooler-native loop core
/// (`entryApply`, `swapPassRings`, core/coda LoRAs, and `loopCdHidden`) when `m.loop != null`.
pub fn runLayers(m: *Model, p: *Pass, from: usize, to: usize) !void {
    const lp_active = if (m.loop) |lp| (if (lp.depth > 1 or lp.meta.control) lp else null) else null;
    const lp = lp_active orelse {
        var start = from;
        if (from == 0) {
            if (m.ced_split) |split| if (split <= to) {
                if (canRunEncoderMicrobatch(m, p, split)) |half| {
                    try runEncoderMicrobatch(m, p, split, half);
                    start = split;
                }
            };
        }
        for (start..to) |li| try passLayer(m, p, li);
        try drainSpecRingTo(m, p, 1);
        return;
    };
    const cs: usize = lp.meta.core_start;
    const ce: usize = lp.meta.core_end;
    std.debug.assert(from <= cs and to == m.cfg.layers);
    defer {
        restoreLoopStock(m, lp);
        p.loop_q = 0;
        m.loop_pass = 0;
    }

    restoreLoopStock(m, lp);
    p.loop_q = 0;
    m.loop_pass = 0;
    for (from..cs) |li| try passLayer(m, p, li);

    var anchor_x = none;
    var anchor_pre = none;
    var cd_ref = none;
    var prev_pass_x = none;
    defer {
        w_mod.freeHandle(&anchor_x);
        w_mod.freeHandle(&anchor_pre);
        w_mod.freeHandle(&cd_ref);
        w_mod.freeHandle(&prev_pass_x);
    }
    var sel: ?Selection = null;
    defer if (sel) |*sl| sl.deinit(m.gpa);
    // When `0 < ring_window <= cfg.window`, `compressedPicks` returns empty on `q >= 1` without
    // reading/mutating `sh.topk`/`sh.cand`, so skip `sel` take/put and keep `q = 0`'s post-core selection intact.
    const skip_pass_sel = lp.ring_window > 0 and lp.ring_window <= m.cfg.window;
    const save_coda_sel = lp.needsCodaSelection(&m.cfg) and ce < to;
    var coda_sel: ?Selection = null;
    defer if (coda_sel) |*sl| sl.deinit(m.gpa);

    const use_fixed = m.activePassFixed() != null and p.ids.len <= NARROW_ROWS;
    const pf_opt: ?*store_mod.PassFixed = if (use_fixed) m.pass_fixed else null;
    const s_state = stateStream(m);
    const cd_at = lp.cdPass();
    const early_exit_eligible = lp.earlyExitActive() and !tp.on() and p.ids.len >= 1 and p.ids.len <= loop_mod.early_exit_max_rows;
    var early_exited = false;
    for (0..lp.depth) |q| {
        var pin_anchor: ?AnchorPin = null;
        if (q == 0 and lp.depth > 1) {
            // Drain older prelude entries down to at most 1 (layer `cs - 1`), leaving `sh.topk`/`sh.cand` exact
            // without a hard queue-empty drain before resident core layer `cs`.
            try drainSpecRingTo(m, p, 1);
            if (!p.spec_ring.isEmpty() and !moe_mod.residentLayer(m.moeCtx(), cs)) {
                _ = try settleLast(m, p);
            }
            if (pf_opt) |pf| {
                anchor_x = try store_mod.pinFixedSlot(&pf.x[p.x_turn], &pf.anchor_x, p.x, pf.x_cap, s_state);
                anchor_pre = try store_mod.pinFixedSlot(&pf.cpre[p.cpre_turn], &pf.anchor_pre, p.cpre, pf.cpre_cap, s_state);
            } else {
                anchor_x = w_mod.handle(p.x);
                anchor_pre = w_mod.handle(p.cpre);
            }
            if (!skip_pass_sel) sel = try Selection.takeFor(m, &p.sh, .anchor);
            if (!p.spec_ring.isEmpty()) pin_anchor = .{ .x = &anchor_x, .pf = pf_opt, .s_state = s_state };
        } else if (q > 0) {
            const e = lp.entries[lp.meta.entryOf(q) - 1];
            try w_mod.applyEntryStream(pf_opt, &p.x_turn, &p.x, anchor_x, e, m.s, s_state);
            // `anchor_pre` is immutable across core passes (`pf.anchor_pre` on `use_fixed`); re-aliasing avoids
            // copying `cpre` on every pass while leaving both `pf.cpre[0..1]` sole for layer `cs`.
            w_mod.freeHandle(&p.cpre);
            p.cpre = w_mod.handle(anchor_pre);
            if (sel) |*sl| try sl.put(m, &p.sh);
        }
        p.loop_q = q;
        m.loop_pass = q;
        bindCorePass(m, lp, q);
        if (q > 0) {
            swapPassRings(p.st, lp, q);
            p.sh.loop_window = lp.ring_window;
            p.sh.clearTopkWindowed();
        }
        defer if (q > 0) {
            swapPassRings(p.st, lp, q);
            p.sh.loop_window = 0;
            p.sh.clearTopkWindowed();
        };
        for (cs..ce) |li| try passLayerWithAnchor(m, p, li, if (li == cs) pin_anchor else null);
        // Settle core's last layer before `entryApply` / `cd_ref` capture / `loopCdHidden`; skip on the final pass
        // transitioning directly into coda with no LoopCD so coda layer `ce` overlaps route speculation cleanly.
        if (q + 1 < lp.depth or cd_at != null or cd_ref.ctx != null or ce >= to) {
            _ = try settleLast(m, p);
        } else {
            try drainSpecRingTo(m, p, 1);
        }
        if (q == 0 and save_coda_sel) coda_sel = try Selection.takeFor(m, &p.sh, .coda);
        if (early_exit_eligible and q >= 1 and q + 1 < lp.depth and prev_pass_x.ctx != null) {
            if (try convergedRows(p.x, prev_pass_x, lp.early_exit_cos, m.s)) {
                try syncSkippedPassRings(p.st, lp, q, p.p0, p.ids.len, s_state);
                if (cd_at != null and lp.cd_ref == .prev) {
                    w_mod.freeHandle(&cd_ref);
                    if (use_fixed) {
                        cd_ref = try store_mod.storeFixed(&m.pass_fixed.?.cd_ref, prev_pass_x, m.pass_fixed.?.x_cap, s_state);
                        w_mod.freeHandle(&prev_pass_x);
                    } else {
                        cd_ref = prev_pass_x;
                        prev_pass_x = none;
                    }
                }
                early_exited = true;
                break;
            }
        }
        if (cd_at) |at| if (at == q) {
            w_mod.freeHandle(&cd_ref);
            cd_ref = if (pf_opt) |pf|
                try store_mod.pinFixedSlot(&pf.x[p.x_turn], &pf.cd_ref, p.x, pf.x_cap, s_state)
            else
                w_mod.handle(p.x);
        };
        if (early_exit_eligible) {
            w_mod.freeHandle(&prev_pass_x);
            if (q + 2 < lp.depth) {
                prev_pass_x = if (use_fixed)
                    try storeEarlyExitPrev(lp, p.x, m.pass_fixed.?.x_cap, s_state)
                else
                    w_mod.handle(p.x);
            }
        }
    }
    if (early_exit_eligible) recordEarlyExitStep(lp, early_exited);

    if (coda_sel) |*sl| {
        try sl.put(m, &p.sh);
        sl.deinit(m.gpa);
        coda_sel = null;
    }

    if (cd_ref.ctx != null) {
        try w_mod.applyLoopCdStream(pf_opt, &p.x_turn, &p.x, cd_ref, lp.cd_omega, 0xFFFF_FFFF, m.s, s_state);
    }

    // Release loop anchor/CD/selection/early-exit pins before coda so all fixed loop slots return to sole immediately.
    w_mod.freeHandle(&anchor_x);
    w_mod.freeHandle(&anchor_pre);
    w_mod.freeHandle(&cd_ref);
    w_mod.freeHandle(&prev_pass_x);
    if (sel) |*sl| {
        sl.deinit(m.gpa);
        sel = null;
    }

    p.loop_q = 0;
    m.loop_pass = 0;
    bindCodaPass(m, lp);
    for (ce..to) |li| try passLayer(m, p, li);
    // Drain older coda entries while coda weights are still bound, leaving at most the final layer for head overlap.
    try drainSpecRingTo(m, p, 1);
}

const AnchorPin = struct {
    x: *A,
    pf: ?*store_mod.PassFixed,
    s_state: S,

    fn release(self: AnchorPin) void {
        w_mod.freeHandle(self.x);
    }

    fn repin(self: AnchorPin, live_x: A, x_turn: u1) !void {
        if (self.pf) |pf| {
            self.x.* = try store_mod.pinFixedSlot(&pf.x[x_turn], &pf.anchor_x, live_x, pf.x_cap, self.s_state);
        } else {
            self.x.* = w_mod.handle(live_x);
        }
    }
};

pub fn activeLoopCoreEnd(m: *const Model) usize {
    return if (m.loop) |lp| (if (lp.depth > 1 or lp.meta.control) lp.meta.core_end else 0) else 0;
}

pub fn canNextSpecSolo(m: *const Model, p: *const Pass, li: usize) bool {
    const nxt = li + 1;
    if (nxt >= m.cfg.layers) return false;
    if (m.loop) |lp| {
        if (lp.depth > 1 or lp.meta.control) {
            if (nxt == lp.meta.core_start or nxt == lp.meta.core_end) return false;
        }
    }
    if (writesSelection(m, nxt)) return false;
    if (moe_mod.residentLayer(m.moeCtx(), nxt)) return false;
    return specEligible(m, p, nxt);
}

/// Layer `li` over the pass's rows, evaluated, with the new state arrays. At decode widths the layer's routed chain is
/// queued from the stream's cache map and settled asynchronously up to `SpecGate.targetDepth()` layers later, so the
/// host never drains the GPU between layers; a miss rolls back all newer layers in reverse LIFO order and replays exact.
pub fn passLayer(m: *Model, p: *Pass, li: usize) !void {
    return passLayerWithAnchor(m, p, li, null);
}

fn passLayerWithAnchor(m: *Model, p: *Pass, li: usize, anchor_pin: ?AnchorPin) !void {
    const mctx = m.moeCtx();
    const eligible = specEligible(m, p, li);
    const is_resident = moe_mod.residentLayer(mctx, li);
    var on = eligible and p.spec_gate.canSpec(m.route_spec_rebuilds);

    if (writesSelection(m, li) and p.spec_ring.len > 1) {
        try drainSpecRingTo(m, p, 1);
        on = eligible and p.spec_gate.canSpec(m.route_spec_rebuilds);
    }

    // Resident layer following unresolved streamed layer(s): queue resident `li` speculatively behind `li - 1`
    // without draining the GPU queue, then settle `li - 1` (rebuilding `li` and re-pinning `anchor_x` on miss).
    if (!on and is_resident and !p.spec_ring.isEmpty()) {
        if (p.spec_ring.len > 1) try drainSpecRingTo(m, p, 1);
        p.spec_gate.noteResident();
        if (p.spec_ring.isEmpty()) {
            p.sh.spec_on = false;
            p.sh.spec_ride_cb = false;
            p.sh.visit = visitOf(m, p.loop_q, li);
            if (comptime build_options.test_seams) if (m.visits_built) |l| try l.append(m.gpa, p.sh.visit);
            _ = try buildLayer(m, p, li);
            return;
        }
        try ensureFrontSubmitted(m, &p.spec_ring);
        const use_fixed_undo = p.spec_ring.acquireFixedUndo();
        var undo_slot_held = use_fixed_undo;
        defer if (undo_slot_held) p.spec_ring.releaseFixedUndo(true);
        var undo = try w_mod.Undo.takeAt(&m.cfg, p.st, li, p.ids.len, m.s, use_fixed_undo);
        defer undo.deinit();
        p.sh.spec_on = false;
        p.sh.spec_ride_cb = false;
        p.sh.visit = visitOf(m, p.loop_q, li);
        if (comptime build_options.test_seams) if (m.visits_built) |l| try l.append(m.gpa, p.sh.visit);
        _ = try buildLayer(m, p, li);

        var prior = p.spec_ring.popFront().?;
        var prior_alive = true;
        defer if (prior_alive) prior.deinit();
        const trailing = bindTrailingCoda(m, prior.u.li);
        defer trailing.end();
        var exact = try moe_mod.settleRecordAt(m.moeCtx(), &prior.u, p.sh.visit) orelse {
            p.spec_gate.noteHit();
            return;
        };
        errdefer if (exact.ctx != null) {
            _ = mlx.mlx_array_free(exact);
        };
        try undo.restore();
        undo.deinit();
        if (undo_slot_held) {
            p.spec_ring.releaseFixedUndo(true);
            undo_slot_held = false;
        }
        p.sh.clearUnpackedAll();
        if (anchor_pin) |ap| ap.release();
        _ = mlx.mlx_array_free(p.x);
        _ = mlx.mlx_array_free(p.cpre);
        if (m.activePassFixed() != null and p.ids.len <= NARROW_ROWS) {
            p.x = none;
            p.cpre = none;
            const ex_take = exact;
            exact = none;
            try w_mod.adoptFixedStream(m.pass_fixed.?, &p.x_turn, &p.cpre_turn, &p.x, &p.cpre, ex_take, w_mod.handle(prior.u.pre), stateStream(m));
        } else {
            p.x = exact;
            exact = none;
            p.cpre = w_mod.handle(prior.u.pre);
        }
        if (anchor_pin) |ap| try ap.repin(p.x, p.x_turn);
        prior.deinit();
        prior_alive = false;
        p.spec_gate.noteMiss(m.route_spec_rebuilds);
        try w_mod.submit(p.x);
        p.sh.spec_on = false;
        p.sh.spec_ride_cb = false;
        _ = try buildLayer(m, p, li);
        return;
    }

    if (!on) {
        if (!p.spec_ring.isEmpty()) _ = try settleLast(m, p);
        if (eligible) {
            p.spec_gate.noteSkipped();
        } else if (is_resident) {
            p.spec_gate.noteResident();
        }
        p.sh.spec_on = false;
        p.sh.spec_ride_cb = false;
        p.sh.visit = visitOf(m, p.loop_q, li);
        if (comptime build_options.test_seams) if (m.visits_built) |l| try l.append(m.gpa, p.sh.visit);
        _ = try buildLayer(m, p, li);
        return;
    }

    const max_depth = maxSpecDepth(m);
    var depth = @min(p.spec_gate.targetDepth(), max_depth);
    while (p.spec_ring.len >= SpecRing.cap or (depth > 1 and p.spec_ring.len >= depth)) {
        _ = try settleOldest(m, p, true);
        on = eligible and p.spec_gate.canSpec(m.route_spec_rebuilds);
        if (!on) {
            if (!p.spec_ring.isEmpty()) _ = try settleLast(m, p);
            p.spec_gate.noteSkipped();
            p.sh.spec_on = false;
            p.sh.spec_ride_cb = false;
            p.sh.visit = visitOf(m, p.loop_q, li);
            if (comptime build_options.test_seams) if (m.visits_built) |l| try l.append(m.gpa, p.sh.visit);
            _ = try buildLayer(m, p, li);
            return;
        }
        depth = @min(p.spec_gate.targetDepth(), max_depth);
    }

    const cb_stride = p.spec_gate.cbStride(max_depth);
    const ride_cb = moe_mod.shouldRideSpecCB(cb_stride, p.spec_ring.cb_batch_pos, canNextSpecSolo(m, p, li));

    var undo: ?w_mod.Undo = null;
    var use_fixed_undo = false;
    var undo_slot_held = false;
    defer if (undo) |*un| un.deinit();
    defer if (undo_slot_held) p.spec_ring.releaseFixedUndo(true);
    if (!p.spec_ring.isEmpty()) {
        use_fixed_undo = p.spec_ring.acquireFixedUndo();
        undo_slot_held = use_fixed_undo;
        undo = try w_mod.Undo.takeAt(&m.cfg, p.st, li, p.ids.len, m.s, use_fixed_undo);
    }

    p.sh.spec_on = true;
    p.sh.spec_ride_cb = ride_cb;
    p.sh.visit = visitOf(m, p.loop_q, li);
    if (comptime build_options.test_seams) if (m.visits_built) |l| try l.append(m.gpa, p.sh.visit);
    const built = try buildLayer(m, p, li);
    p.sh.spec_ride_cb = false;

    if (built.unres) |u| {
        p.spec_ring.push(.{
            .u = u,
            .undo = undo,
            .uses_fixed_undo = use_fixed_undo,
            .visit = p.sh.visit,
            .idx_submitted = built.committed,
        });
        undo = null;
        undo_slot_held = false;
        if (built.committed) {
            p.spec_ring.markAllSubmitted();
        } else {
            p.spec_ring.cb_batch_pos += 1;
        }
    }

    while (p.spec_ring.len > depth) {
        _ = try settleOldest(m, p, true);
    }
}

// Retain the actual picks until the head completes without changing dispatch through a tap.
pub const RoutePicks = types.RoutePicks;
pub inline fn routePicksForTestPtr() *?*RoutePicks {
    comptime std.debug.assert(build_options.test_seams);
    return &w_mod.shared().route_picks_for_test;
}

pub inline fn layerInputsForTestPtr() *?*[cfg_mod.max_layers]usize {
    comptime std.debug.assert(build_options.test_seams);
    return &w_mod.shared().layer_inputs_for_test;
}

/// What a request's own rows take before layer `li`'s block: its Engram write and the DSpark targets its state keeps.
pub fn layerInput(m: *Model, p: *Pass, li: usize, sc: *Scope, ev: *std.ArrayList(A), wait: bool) !void {
    if (comptime build_options.test_seams) {
        if (w_mod.shared().layer_inputs_for_test) |counts| counts[li] += 1;
    }
    const gpa = m.gpa;
    const L = p.ids.len;
    if (m.cfg.engram.layerAt(li)) |ei| {
        const hs = &m.hash.?;
        const nc = hs.cols();
        const e = &m.engrams[ei];
        const io = std.Io.Threaded.global_single_threaded.io();
        const t0 = std.Io.Timestamp.now(io, .boot);
        defer {
            const dt: u64 = @intCast(@max(@as(i96, 0), t0.untilNow(io, .boot).nanoseconds));
            m.engram_wait_ns += dt;
            timeline.recordCpuSpan("cpu.engram_wait", dt, @intCast(li));
        }
        if (p.engram_rows[ei].ctx == null) {
            const rt = w_mod.readStart();
            defer w_mod.readDone(.engram, rt);
            const raw_eng = if (plan_api.current().mode == .dry)
                try e.table.dequantDryAs(gpa, engramRows(p, L, nc), m.act, m.s)
            else if (p.engram_pf) |pf|
                try takeEngram(m, p, pf, ei, engramRows(p, L, nc))
            else blk: {
                const mine = try gpa.alloc(u32, L * nc);
                defer gpa.free(mine);
                for (0..L) |t| @memcpy(mine[t * nc ..][0..nc], p.rows[(t * hs.n_layers + ei) * nc ..][0..nc]);
                if (try e.table.tryReadCached(gpa, mine)) |raw| {
                    defer raw.deinit(gpa);
                    break :blk try e.table.dequantAs(raw, mine.len, m.act, m.s);
                }
                // Hand off the open GPU pass before reading Engram table rows from SSD so GPU work overlaps disk I/O.
                try mlx.engine.submit();
                break :blk try e.table.gatherAs(gpa, mine, m.act, m.s); // [L * cols, head_dim]
            };
            if (m.activePassFixed()) |pf| if (L <= NARROW_ROWS and pf.engram_rows[ei] != null) {
                defer _ = mlx.mlx_array_free(raw_eng);
                p.engram_rows[ei] = try store_mod.storeFixed(&pf.engram_rows[ei], raw_eng, pf.engram_cap, m.s);
            } else {
                p.engram_rows[ei] = sc.out(try sc.keep(raw_eng));
            } else {
                p.engram_rows[ei] = sc.out(try sc.keep(raw_eng));
            }
        }
        const table_rows = p.engram_rows[ei];
        var ectx = m.moeCtx();
        ectx.ablation = p.st.ablation;
        if (p.engram_local_tokens != 0) {
            if (ectx.engram_shard) |*sp| sp.rows_local = true else return error.TpLost;
        }
        const nx = try moe_mod.engramWrite(sc, ectx, e, p.x, table_rows, p.img);
        if (m.activePassFixed()) |pf| if (L <= NARROW_ROWS and p.targets_fixed) {
            const nxt = p.x_turn ^ 1;
            const fx = try store_mod.storeFixed(&pf.x[nxt], nx, pf.x_cap, sc.s);
            w_mod.freeHandle(&p.x);
            p.x = fx;
            p.x_turn = nxt;
        } else {
            _ = mlx.mlx_array_free(p.x);
            p.x = sc.out(nx);
        } else {
            _ = mlx.mlx_array_free(p.x);
            p.x = sc.out(nx);
        }
        if (prof(m, L)) |pf| try pf.mark(.engram, &.{p.x});
    }
    if (m.tap != null and m.cfg.isDsparkTarget(li)) {
        const mean = try sc.mean(p.x, 1, false);
        try tapInput(m, li, .dspark_in, try sc.astype(mean, m.act));
    }
    if (m.cfg.engram.layerAt(li)) |ei| if (ei + 1 == m.engrams.len and plan_api.current().mode != .dry) aheadEngram(m, p) catch {};
    maybeAheadEngram(m, p);
    const c = &m.cfg;
    if (m.drafting(p.st)) for (c.dspark.targets[0..c.dspark.n_targets], 0..) |tl, t| if (tl == li) {
        if (p.targets[t].ctx != null) {
            _ = mlx.mlx_array_free(p.targets[t]);
            p.targets[t] = none;
        }
        const tgt = try sc.astype(try sc.mean(try sc.astype(p.x, .float32), 1, false), m.act);
        if (m.activePassFixed()) |pf| if (L <= NARROW_ROWS and p.targets_fixed and pf.targets[t] != null) {
            p.targets[t] = try store_mod.storeFixed(&pf.targets[t], tgt, pf.target_cap, sc.s);
        } else {
            p.targets[t] = sc.out(tgt);
            try if (wait) mlx.check(mlx.mlx_array_eval(p.targets[t])) else ev.append(gpa, p.targets[t]);
        } else {
            p.targets[t] = sc.out(tgt);
            try if (wait) mlx.check(mlx.mlx_array_eval(p.targets[t])) else ev.append(gpa, p.targets[t]);
        }
    };
}

const BuildOut = struct {
    unres: ?Unresolved = null,
    committed: bool = true,
};

/// Physical indices repeat in the loop. Keep the Engram kickoff and first short burst,
/// then let Cooler split longer runs at its own dispatch and freed-byte limits.
pub fn residentRidesCB(layers: usize, li: usize, rows: usize) bool {
    if (li == 0 or li == 3 or li + 1 >= layers) return false;
    return if (rows <= NARROW_ROWS) (li & 15) != 15 else (li & 3) != 3;
}

const RouteStats = types.RouteStats;

/// Pure host-testable eligibility check for deferring layer `li`'s FFN `hcExpand` into layer `li + 1`'s
/// attention `hcStageFastEx` (eliminating a standalone `hcExpand` dispatch + `[L, 4, D]` DRAM roundtrip).
/// Safe across `L == 1..NARROW_ROWS` (`hcStageFastEx` uses `RBLK = @min(L, 8) = 1` at `L == 1`, precompiled
/// in `sushi.metallib` and bit-exact on `x1`/`h`) and with `activePassFixed() != null` (`adoptFixedStream`
/// writes fresh `out.x`/`out.pre` into the sole opposite ping-pong slot `pf.x[x_turn ^ 1]`/`pf.cpre[cpre_turn ^ 1]`
/// while `p.pend_ex` holds fresh `{y, post, comb}` consumed by `li + 1`'s `hcStageFastEx` without aliasing `pf`).
/// Requires `spec_ring_empty` so an earlier speculative miss rollback can never leave stale `p.pend_ex`.
pub const DeferExpandGate = struct {
    tp_on: bool,
    has_loop: bool,
    li: usize,
    layers: usize,
    spec_on: bool,
    spec_ring_empty: bool,
    rows: usize,
    piped: bool,
    wait: bool,
    has_trace: bool,
    has_tap: bool,
    has_width_probe: bool,
    has_prof: bool,
    has_img: bool,
    next_has_engram: bool,
    next_is_dspark_target: bool,
    next_is_ced_replay: bool,
    fused: bool,
    next_hc_mix_ok: bool,
    dim_mod32_ok: bool,
    next_stage_fast_fits: bool,
};

pub fn canDeferExpand(g: DeferExpandGate) bool {
    return g.tp_on and !g.has_loop and g.li + 1 < g.layers and !g.spec_on and g.spec_ring_empty and
        g.rows >= 1 and g.rows <= NARROW_ROWS and !g.piped and !g.wait and
        !g.has_trace and !g.has_tap and !g.has_width_probe and !g.has_prof and !g.has_img and
        !g.next_has_engram and !g.next_is_dspark_target and !g.next_is_ced_replay and
        g.fused and g.next_hc_mix_ok and g.dim_mod32_ok and g.next_stage_fast_fits;
}

fn buildLayer(m: *Model, p: *Pass, li: usize) !BuildOut {
    const gpa = m.gpa;
    if (p.tail) |t| if (li == m.ced_split.?) {
        try cedReplay(m, p, li, t);
        p.tail = null;
    };
    const L = p.ids.len;
    if (prof(m, L)) |pf| {
        pf.restart();
        pf.decoder = if (m.ced_split) |split| li >= split else false;
    }
    // At decode widths a layer is submitted, not waited on: the next layer's router picks are the one host read.
    const mctx = m.moeCtx();
    const piped = moe_mod.pipeOn(mctx, L);
    const wait = (m.sync_layers or L > exl3.kernels.DECODE_ROWS_MAX) and !piped;
    var ev: std.ArrayList(A) = .empty;
    defer ev.deinit(gpa);
    var new_unres: ?Unresolved = null;
    errdefer if (new_unres) |*u| u.deinit();
    {
        var sc = m.scope();
        defer sc.deinit();
        try layerInput(m, p, li, &sc, &ev, wait);
        p.sh.img = p.img;
        if (w_mod.shared().width_probe) |t| try t.put("x_in_{d}", .{li}, p.x);
        const in_ex: ?HcPrev = if (p.pend_ex) |ex| .{ .y = ex.y, .prev = .{ .sp = .{ .pre = p.cpre, .post = ex.post, .comb = ex.comb } } } else null;
        const has_next = li + 1 < m.cfg.layers;
        const can_defer = canDeferExpand(.{
            .tp_on = tp.on(),
            .has_loop = m.loop != null,
            .li = li,
            .layers = m.cfg.layers,
            .spec_on = p.sh.spec_on,
            .spec_ring_empty = p.spec_ring.isEmpty(),
            .rows = L,
            .piped = piped,
            .wait = wait,
            .has_trace = m.trace != null,
            .has_tap = m.tap != null,
            .has_width_probe = w_mod.shared().width_probe != null,
            .has_prof = prof(m, L) != null,
            .has_img = p.img.ctx != null,
            .next_has_engram = has_next and m.cfg.engram.layerAt(li + 1) != null,
            .next_is_dspark_target = has_next and m.drafting(p.st) and m.cfg.isDsparkTarget(li + 1),
            .next_is_ced_replay = m.ced_split != null and p.tail != null and li + 1 == m.ced_split.?,
            .fused = m.fused,
            .next_hc_mix_ok = has_next and dim(m.layers[li + 1].hc_attn.fn_w, 0) == (2 + m.cfg.hc_mult) * m.cfg.hc_mult,
            .dim_mod32_ok = dim(p.x, 2) % 32 == 0,
            .next_stage_fast_fits = has_next and kernels.hcStageFastFits(p.x, .{ .fn_w = m.layers[li + 1].hc_attn.fn_w, .scale = m.layers[li + 1].hc_attn.scale, .base = m.layers[li + 1].hc_attn.base }),
        });
        const dst_x: ?A = if (m.activePassFixed()) |pf| if (L <= NARROW_ROWS) pf.x[p.x_turn ^ 1] else null else null;
        const out = try blockWith(&sc, m, p.st, li, p.x, in_ex, p.cpre, p.p0, &p.sh, p.span, null, &.{}, can_defer, dst_x);
        var next_pend_ex = out.pend_ex;
        errdefer if (next_pend_ex) |ex| ex.deinit();
        if (p.pend_ex) |ex| {
            ex.deinit();
            p.pend_ex = null;
        }
        new_unres = p.sh.spec;
        p.sh.spec = null;
        if (m.activePassFixed() != null and L <= NARROW_ROWS) {
            try w_mod.adoptFixedStream(m.pass_fixed.?, &p.x_turn, &p.cpre_turn, &p.x, &p.cpre, out.x, out.pre, sc.s);
            p.pend_ex = next_pend_ex;
            next_pend_ex = null;
            if (new_unres) |*u| try w_mod.adoptFixedUnresolved(m.pass_fixed, &p.unres_turn, u, sc.s);
        } else {
            _ = mlx.mlx_array_free(p.x);
            _ = mlx.mlx_array_free(p.cpre);
            p.x = out.x;
            p.cpre = out.pre;
            p.pend_ex = next_pend_ex;
            next_pend_ex = null;
        }
    }
    if (new_unres) |u| try ev.append(gpa, u.idx);
    try ev.append(gpa, p.x);
    try ev.append(gpa, p.cpre);
    if (p.pend_ex) |ex| {
        try ev.append(gpa, ex.y);
        try ev.append(gpa, ex.post);
        try ev.append(gpa, ex.comb);
    }
    try w_mod.appendStateArrays(gpa, &ev, &p.st.layers[li]);
    try w_mod.appendVerifyArrays(gpa, &ev, p.st, li);
    if (m.trace) |t| try t.put("stream_{d}", .{li}, p.x);
    if (prof(m, L)) |pf| {
        try pf.mark(.expand, ev.items);
        return .{ .unres = new_unres, .committed = true };
    }
    if (piped) {
        try moe_mod.pipeSubmit(m.pipeCtx(), ev.items, p.x);
        return .{ .unres = new_unres, .committed = true };
    }
    if (wait) {
        try evalAll(ev.items);
        return .{ .unres = new_unres, .committed = true };
    }
    // Streamed runs retain their core boundaries. TP already submits at both reductions.
    const streamed = moe_mod.streamsExperts(&m.experts) and !tp.on();
    const core_end = activeLoopCoreEnd(m);
    if (li > 0 and (tp.on() or if (streamed) moe_mod.residentRidesCB(m.cfg.layers, core_end, li) else residentRidesCB(m.cfg.layers, li, L)) and moe_mod.residentLayer(mctx, li) and new_unres == null) {
        return .{ .unres = null, .committed = false };
    }
    // On Cooler, skip the redundant trailing `asyncEval` when either:
    // - `queueOpaque` already submitted `idx + pred` (`early_submitted`), so MoE(li) coalesces directly into
    //   Undo(li+1) + Attn(li+1) + Router(li+1), OR
    // - this speculative layer rides an open multi-layer CB (`spec_ride_cb`).
    if (new_unres) |u| {
        if (u.early_submitted or p.sh.spec_ride_cb) {
            try w_mod.settleEngineArrays(ev.items);
            return .{ .unres = new_unres, .committed = u.early_submitted };
        }
    }
    const vec = mlx.mlx_vector_array_new_data(ev.items.ptr, ev.items.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try w_mod.asyncEval(vec);
    return .{ .unres = new_unres, .committed = true };
}

/// The pass's logits (f32; `[1, vocab]` for the last position or `[L, vocab]` for every one; the caller frees);
/// the state now covers the chunk.
pub fn finishPass(m: *Model, p: *Pass, want: Want) !A {
    return finishPassHead(m, p, want, try preparePassHead(m, p, want));
}

fn preparePassHead(m: *Model, p: *Pass, want: Want) !A {
    const L = p.ids.len;
    if (p.spec_ring.len > 1) try drainSpecRingTo(m, p, 1);
    // The head is queued before the host checks the last layer, so the GPU goes from that layer to the logits; a miss
    // there builds the head again from the exact stream.
    const queued = !p.spec_ring.isEmpty() and prof(m, L) == null;
    if (queued) try ensureFrontSubmitted(m, &p.spec_ring);
    var res = none;
    res = if (queued) try queuedHead(m, p, want) else none;
    errdefer if (res.ctx != null) {
        _ = mlx.mlx_array_free(res);
    };
    if (try settleLast(m, p) and queued) {
        _ = mlx.mlx_array_free(res);
        res = none;
    }
    if (plan_api.current().mode != .dry and moe_mod.streamsExperts(&m.experts)) {
        m.spec_history.record(&p.spec_gate);
    }
    try advancePass(m, p);
    return res;
}

pub fn advancePass(m: *Model, p: *Pass) !void {
    const c = &m.cfg;
    const L = p.ids.len;
    reportChunk(m, if (p.report_rows != 0) p.report_rows else L);
    p.st.n = p.p0 + L;
    if (m.drafting(p.st)) {
        var msc = m.scope();
        defer msc.deinit();
        const main_rows = try msc.concat(p.targets[0..c.dspark.n_targets], -1); // [L, targets * dim]
        if (p.st.verify) |*v| {
            // Read only by `finishVerify`'s lazy commit, from targets the layers already evaluated.
            if (v.mh.ctx != null) _ = mlx.mlx_array_free(v.mh);
            v.mh = none;
            try store_mod.writeFixed(&p.st.verify_mh, main_rows, &.{ ci(cfg_mod.verifySlack()), ci(c.dspark.n_targets * c.dim) }, msc.s);
            v.mh = try store_mod.headRows(p.st.verify_mh.?, L, msc.s);
        } else try commitMain(&msc, m, p.st, main_rows, p.p0, if (L > exl3.kernels.DECODE_ROWS_MAX) .wait else .lazy);
    }
}

fn finishPassHead(m: *Model, p: *Pass, want: Want, queued: A) !A {
    const c = &m.cfg;
    const L = p.ids.len;
    var res = queued;
    errdefer if (res.ctx != null) {
        _ = mlx.mlx_array_free(res);
    };
    if (m.tap) |t| {
        var tsc = m.scope();
        defer tsc.deinit();
        try t.callInput(c.layers, .head_in, try tsc.rms(try w_mod.hcCollapse(&tsc, p.x, p.cpre), m.norm, c.eps));
    }
    if (res.ctx == null) res = try headLogits(m, p, want);
    if (w_mod.shared().width_probe) |t| try t.put("logits", .{}, res);
    if (prof(m, L)) |pf| {
        pf.restart();
        try pf.mark(.head, &.{res});
        pf.report(L, p.p0);
    }
    // The caller's own evaluation of a value built on the logits waits for the head, so the host does not wake between them.
    if (m.defer_head and m.tap == null and prof(m, L) == null) {
        try w_mod.submit(res);
        m.heads_deferred += 1;
        w_mod.reportReads(L);
        return res;
    }
    try waitHead(m, res, L);
    return res;
}

pub fn waitHead(m: *Model, logits: A, rows: usize) !void {
    const t0 = w_mod.readStart();
    defer w_mod.readDone(.head, t0);
    try mlx.check(mlx.mlx_array_eval(logits));
    try moe_mod.pipeDrain(m.pipeCtx());
    w_mod.reportReads(rows);
}

pub inline fn dryGreedyHeadsForTestPtr() *usize {
    comptime std.debug.assert(build_options.test_seams);
    return &w_mod.shared().dry_greedy_heads_for_test;
}
/// Set by `dsv41_plan.recordSweepAt`: `headLogits` runs after all 40 layers on `want == .last` (1 row),
/// independent of chunk start `p0`. `wideNeed`'s `p0_hi` probe covers both greedy and non-greedy branches.
pub const dry_skip_greedy_choose_tls = types.dry_skip_greedy_choose_tls;

fn headLogits(m: *Model, p: *const Pass, want: Want) !A {
    const L = p.ids.len;
    var sc = m.scope();
    defer sc.deinit();
    const xs = if (want == .last) try sc.slice(p.x, 0, L - 1, L) else p.x;
    const ps = if (want == .last) try sc.slice(p.cpre, 0, L - 1, L) else p.cpre;
    const local = try projectHead(&sc, m, xs, ps);
    const rows: usize = if (want == .last) 1 else L;
    const greedy = m.greedy_head and !m.want_logprobs;
    if (m.vocabSharded() and (want == .last or L == 1 or (m.logits_rows > 0 and rows <= @as(usize, @intCast(m.logits_rows)))) and
        (if (m.adaptive_tp) (!(dry_skip_greedy_choose_tls.get().* and plan_api.current().mode == .dry) and plan_api.choose(@src(), bool, greedy)) else greedy and plan_api.current().mode != .dry))
    {
        if (comptime build_options.test_seams) if (plan_api.current().mode == .dry) {
            w_mod.shared().dry_greedy_heads_for_test += 1;
        };
        const mask_opt: ?A = if (m.use_suppress) m.suppress_slice else null;
        const packed_local = try kernels.localMaxIdxMasked(&sc, local, m.vocab_lo, mask_opt);
        const gathered = try tp.allGather(&sc, packed_local);
        const pick = sc.out(try kernels.globalPickU32Rows(&sc, gathered, rows));
        if (m.pick_fixed[0] != null and m.logits_rows > 0 and rows <= @as(usize, @intCast(m.logits_rows))) {
            defer _ = mlx.mlx_array_free(pick);
            const blocks: *[2]?A = if (m.bound) |r| &r.pick_fixed else &m.pick_fixed;
            const turn_ptr: *u1 = if (m.bound) |r| &r.pick_turn else &m.pick_turn;
            const turn = try store_mod.pickSolePair(blocks, turn_ptr, sc.s);
            const out_blk = &blocks[turn];
            try store_mod.writeFixed(out_blk, pick, &.{m.logits_rows}, sc.s);
            var view = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(view);
            try mlx.check(mlx.mlx_slice(&view, out_blk.*.?, &[_]c_int{0}, 1, &[_]c_int{ci(rows)}, 1, &[_]c_int{1}, 1, sc.s));
            return view;
        }
        return pick;
    }
    const raw = sc.out(if (m.vocabSharded()) try mla.allGatherVocab(&sc, local, m.head_plan.?) else local);
    if (m.logits_fixed[0] != null and m.logits_rows > 0 and rows <= @as(usize, @intCast(m.logits_rows))) {
        defer _ = mlx.mlx_array_free(raw);
        const blocks: *[2]?A = if (m.bound) |r| &r.logits_fixed else &m.logits_fixed;
        const turn_ptr: *u1 = if (m.bound) |r| &r.logits_turn else &m.logits_turn;
        const turn = try store_mod.pickSolePair(blocks, turn_ptr, sc.s);
        const out_blk = &blocks[turn];
        try store_mod.writeFixed(out_blk, raw, &.{ m.logits_rows, @intCast(m.cfg.vocab) }, sc.s);
        var view = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_slice(&view, out_blk.*.?, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ ci(rows), @intCast(m.cfg.vocab) }, 2, &[_]c_int{ 1, 1 }, 2, sc.s));
        return view;
    }
    return raw;
}

pub fn projectHead(sc: *Scope, m: *Model, xs: A, ps: A) !A {
    const hn = try sc.rms(try w_mod.hcCollapse(sc, xs, ps), m.norm, m.cfg.eps);
    return m.head.apply(sc, try sc.astype(hn, .float32));
}

/// `headLogits`, submitted.
fn queuedHead(m: *Model, p: *const Pass, want: Want) !A {
    const res = try headLogits(m, p, want);
    errdefer _ = mlx.mlx_array_free(res);
    try w_mod.submit(res);
    return res;
}

/// Advances the request by `ids` and returns the logits (f32; `[1, vocab]` for the last position or
/// `[L, vocab]` for every one; the caller frees). `span` narrows the attention spans (tests).
pub fn extendSpan(m: *Model, ids: []const u32, want: Want, span: usize) !A {
    return extendVision(m, ids, want, span, null);
}

/// `extendSpan` over a chunk that may hold image spans, whose rows `vision` carries.
pub fn extendVision(m: *Model, ids: []const u32, want: Want, span: usize, vision: ?VisionRows) !A {
    return extendAhead(m, ids, want, span, vision, &.{});
}

/// Starts the Engram prefetch for `extendAhead` before `beginPassWith` builds embeddings,
/// `startStreams`, `evalAll`/`submitAll`, and `setBos`, overlapping SSD reads behind pass setup
/// as well as Layer 0. Leaves carried lookahead (`m.engram_ahead != null`) and vision passes to
/// `prefetchEngram`.
fn prefetchExtendEarly(m: *Model, st: *const State, ids: []const u32, span: usize, vision: ?VisionRows) !?*engram.Prefetch {
    if (plan_api.current().mode == .dry or m.engram_ahead != null or m.engrams.len == 0 or
        ids.len == 0 or vision != null or (!m.decode_engram_ahead and ids.len <= NARROW_ROWS)) return null;
    const hs = &(m.hash orelse return null);
    const nc = hs.cols();
    const stride = hs.n_layers * nc;

    var stack_comp: [NARROW_ROWS]u32 = undefined;
    const heap_comp = if (ids.len > stack_comp.len) try m.gpa.alloc(u32, ids.len) else null;
    defer if (heap_comp) |c| m.gpa.free(c);
    const comp = heap_comp orelse stack_comp[0..ids.len];
    for (ids, comp) |t, *o| o.* = m.compressedId(t);

    var stack_rows: [NARROW_ROWS * cfg_mod.max_engram * engram.MAX_COLS]u32 = undefined;
    const total_ids = ids.len * stride;
    const heap_rows = if (total_ids > stack_rows.len) try m.gpa.alloc(u32, total_ids) else null;
    defer if (heap_rows) |r| m.gpa.free(r);
    const rows = heap_rows orelse stack_rows[0..total_ids];
    hs.rows(st.hist.items, comp, rows);

    var tables: [cfg_mod.max_engram]*const engram.Table = undefined;
    for (m.engrams, 0..) |*e, i| tables[i] = &e.table;

    if (ids.len <= NARROW_ROWS) {
        var all_cached = true;
        var stack_mine: [NARROW_ROWS * engram.MAX_COLS]u32 = undefined;
        for (m.engrams, 0..) |*e, ei| {
            const cache = e.table.cache orelse {
                all_cached = false;
                break;
            };
            const mine = stack_mine[0 .. ids.len * nc];
            for (0..ids.len) |t| @memcpy(mine[t * nc ..][0..nc], rows[(t * hs.n_layers + ei) * nc ..][0..nc]);
            if (!cache.hasAll(mine)) {
                all_cached = false;
                break;
            }
        }
        if (all_cached) return null;
        return try engram.Prefetch.startPriority(m.engram_pool, m.gpa, tables[0..m.engrams.len], &.{.{ .at = st.n, .len = ids.len, .ids = rows }}, nc, ids.len);
    }

    // Wide chunk: match `engramLocalSlices` / `prefetchEngram` partitioning exactly.
    if (engramQuarterPlanFor(m, st, ids.len, span, st.n, vision != null)) |qp| {
        return try startQuarterPrefetch(m, tables[0..m.engrams.len], rows, st.n, hs.n_layers, nc, qp);
    }
    var slice_buf: [2][2]usize = undefined;
    const slices = engramLocalSlicesFor(m, ids.len, span, projection.shared().spans.len == 0 and st.verify == null, &slice_buf);
    const sharded_ex = if (slices != null) null else engram.tpShardExchange(ids.len);
    if (sharded_ex) |ex| {
        return try engram.Prefetch.startSharded(m.engram_pool, m.gpa, tables[0..m.engrams.len], &.{.{ .at = st.n, .len = ids.len, .ids = rows }}, nc, ids.len, ex);
    }
    const want_rows = if (slices) |sl| try engram.Prefetch.sliceIds(m.gpa, rows, stride, sl) else rows;
    defer if (slices != null) m.gpa.free(want_rows);
    if (slices) |sl| if (sl.len == 2) {
        const len_a = sl[0][1] - sl[0][0];
        const len_b = sl[1][1] - sl[1][0];
        const specs = [_]engram.Prefetch.Spec{
            .{ .at = st.n, .len = len_a, .ids = want_rows[0 .. len_a * stride] },
            .{ .at = st.n + len_a, .len = len_b, .ids = want_rows[len_a * stride ..] },
        };
        return try engram.Prefetch.startLayerMajor(m.engram_pool, m.gpa, tables[0..m.engrams.len], &specs, nc, @max(len_a, len_b), true);
    };
    const read_tokens = if (slices) |sl| sliceTokens(sl) else ids.len;
    return try engram.Prefetch.startPriority(m.engram_pool, m.gpa, tables[0..m.engrams.len], &.{.{ .at = st.n, .len = read_tokens, .ids = want_rows }}, nc, read_tokens);
}

/// `extendVision` of a prefill chunk whose request goes on with the tokens `ahead`: their Engram rows are read while
/// this chunk runs, and the next pass starts with them when it is that chunk. Any other pass reads its own.
pub fn extendAhead(m: *Model, ids: []const u32, want: Want, span: usize, vision: ?VisionRows, ahead: []const u32) !A {
    const exact_f32 = if (w_mod.shared().exact_matmul) mlx.engine.exactF32() else null;
    defer if (exact_f32) |ex| ex.end();
    errdefer m.dropAhead();
    defer m.dropDraftEngramWarm();
    const st = try ensureState(m);
    transient_peak.begin();
    defer transient_peak.end(if (st.verify != null) .verify else if (ids.len > NARROW_ROWS) .prefill_chunk else .decode, ids.len, null);
    const early = prefetchExtendEarly(m, st, ids, span, vision) catch null;
    var pass = beginPassWith(m, st, ids, st.n, span, vision) catch |err| {
        if (early) |pf| pf.finish();
        return err;
    };
    pass.engram_pf = early;
    defer pass.deinit(m.gpa);
    try adoptInitialPassFixed(m, &pass);
    pass.ahead = ahead;
    planCed(m, &pass, want);
    try prefetchEngram(m, &pass);
    try runLayers(m, &pass, 0, m.cfg.layers);
    const logits = try finishPass(m, &pass, want);
    return logits;
}

/// A wide chunk's TP overlap line (`SUSHI_TP_OVERLAP_STATS`), and at debug level the Engram wait of each wide chunk
/// and the mean of every 64 decode forwards.
pub fn reportChunk(m: *Model, L: usize) void {
    if (L > NARROW_ROWS) tp.logOverlapStats(L);
    if (m.engrams.len == 0 or !log.isDebug()) return;
    const wide = L > NARROW_ROWS;
    if (!wide) {
        m.engram_forwards += 1;
        if (m.engram_forwards < 64) return;
    }
    const per = @as(f64, @floatFromInt(m.engram_wait_ns)) / 1e6 / @as(f64, @floatFromInt(if (wide) 1 else m.engram_forwards));
    log.debug("[dsv41] engram wait_ms={d:.3} per {s} ({d} rows)\n", .{ per, if (wide) "chunk" else "decode forward, mean of 64", L });
    m.engram_wait_ns = 0;
    m.engram_forwards = 0;
}

/// A chunk's Engram rows start reading now, one grid of one span per table, so each table's reads hide behind the
/// layers before it (a decode token's: layer 0 for layer 1, layers 0-13 for layer 14).
pub fn prefetchEngram(m: *Model, p: *Pass) !void {
    var slice_buf: [2][2]usize = undefined;
    const slices = engramLocalSlices(m, p, p.ids.len, p.span, &slice_buf);
    p.engram_local_tokens = if (slices) |sl| sliceTokens(sl) else 0;
    if (plan_api.current().mode == .dry) return;
    const carried = m.engram_ahead;
    m.engram_ahead = null;
    var adopted = false;
    defer if (carried) |pf| if (!adopted) pf.finish();
    const hs = &(m.hash orelse return);
    if (m.engrams.len == 0 or (!m.decode_engram_ahead and p.ids.len <= NARROW_ROWS)) return;
    const sharded_ex = if (slices != null) null else engram.tpShardExchange(p.ids.len);
    const stride = hs.n_layers * hs.cols();
    const want_rows = if (slices) |sl| try engram.Prefetch.sliceIds(m.gpa, p.rows, stride, sl) else p.rows;
    defer if (slices != null) m.gpa.free(want_rows);
    const read_tokens = if (slices != null) p.engram_local_tokens else p.ids.len;
    if (carried) |pf| if (matchesCarriedEngram(pf, p.p0, want_rows, slices, stride, read_tokens, sharded_ex != null)) {
        adopted = true;
        p.engram_pf = pf;
        m.engram_ahead_used += 1;
        log.debug("[dsv41] engram rows of the chunk at {d} were read ahead ({d} rows)\n", .{ p.p0, p.ids.len });
    };
    if (p.engram_pf == null) {
        if (p.ids.len <= NARROW_ROWS) {
            const nc = hs.cols();
            var all_cached = true;
            var stack_mine: [NARROW_ROWS * engram.MAX_COLS]u32 = undefined;
            for (m.engrams, 0..) |*e, ei| {
                const cache = e.table.cache orelse {
                    all_cached = false;
                    break;
                };
                const mine = stack_mine[0 .. p.ids.len * nc];
                for (0..p.ids.len) |t| @memcpy(mine[t * nc ..][0..nc], p.rows[(t * hs.n_layers + ei) * nc ..][0..nc]);
                if (!cache.hasAll(mine)) {
                    all_cached = false;
                    break;
                }
            }
            if (all_cached) {
                aheadEngram(m, p) catch {};
                return;
            }
        }
        var tables: [cfg_mod.max_engram]*const engram.Table = undefined;
        for (m.engrams, 0..) |*e, i| tables[i] = &e.table;
        if (sharded_ex) |ex| {
            p.engram_pf = try engram.Prefetch.startSharded(m.engram_pool, m.gpa, tables[0..m.engrams.len], &.{.{ .at = p.p0, .len = p.ids.len, .ids = p.rows }}, hs.cols(), p.ids.len, ex);
        } else if (engramQuarterPlanFor(m, p.st, p.ids.len, p.span, p.p0, p.img.ctx != null)) |qp| {
            p.engram_pf = try startQuarterPrefetch(m, tables[0..m.engrams.len], p.rows, p.p0, hs.n_layers, hs.cols(), qp);
        } else if (slices != null and slices.?.len == 2) {
            const sl = slices.?;
            const len_a = sl[0][1] - sl[0][0];
            const len_b = sl[1][1] - sl[1][0];
            const specs = [_]engram.Prefetch.Spec{
                .{ .at = p.p0, .len = len_a, .ids = want_rows[0 .. len_a * stride] },
                .{ .at = p.p0 + len_a, .len = len_b, .ids = want_rows[len_a * stride ..] },
            };
            // Layer-major priority: reads Layer 1 MB0, then Layer 1 MB1, then Layer 14 MB0/MB1,
            // so MB0 starts Layer 1 GPU compute as soon as its half lands instead of waiting for MB1.
            p.engram_pf = try engram.Prefetch.startLayerMajor(m.engram_pool, m.gpa, tables[0..m.engrams.len], &specs, hs.cols(), @max(len_a, len_b), true);
        } else {
            // Priority (`imminent = true` on table 0): gives c=1 plain (24 rows) and c=1 mtp_verify
            // (96-144 rows) parallel NVMe queue depth instead of 4-thread serial reads, and jumps
            // ahead of any normal warm/ahead job queued on the shared pool.
            p.engram_pf = try engram.Prefetch.startPriority(m.engram_pool, m.gpa, tables[0..m.engrams.len], &.{.{ .at = p.p0, .len = read_tokens, .ids = want_rows }}, hs.cols(), read_tokens);
        }
    }
    if (p.engram_pf) |pf| {
        // Do NOT synchronously block on `pf.exchangeInput` before Layer 0: let Layer 0 GPU compute
        // overlap Table 0 NVMe reads and run `exchangeInput` lazily at Layer 1 / Layer 14 in `takeEngram`.
        if (pf.finished()) aheadEngram(m, p) catch {};
    }
}

/// Prefetches `t1`'s Table-0 Engram rows on `m.engram_pool` while the GPU runs `draftPass`,
/// hiding Layer 1's `t1` SSD reads behind the draft pass without blocking on Table 1.
/// Stored in `m.draft_engram_warm` (separate from `m.engram_ahead`) so `prefetchEngram` does not
/// cancel or wait on it before Layer 0 submits; joined/freed after verify or on next draft/reset/deinit.
pub fn warmDraftEngram(m: *Model, st: *const State, t1: u32) void {
    m.dropDraftEngramWarm();
    if (plan_api.current().mode == .dry) return;
    const pool = m.engram_pool orelse return;
    if (m.engrams.len == 0 or !m.decode_engram_ahead or m.tap != null or m.profile != null) return;
    const hs = &(m.hash orelse return);
    const e0 = &m.engrams[0];
    const cache = e0.table.cache orelse return;
    if (e0.wkv.stq == null) return;
    const nc = hs.cols();
    const n_layers = hs.n_layers;
    if (n_layers == 0 or n_layers != m.engrams.len or nc == 0 or nc > engram.MAX_COLS) return;
    const n_total = n_layers * nc;
    var all_rows: [cfg_mod.max_engram * engram.MAX_COLS]u32 = undefined;
    if (n_total > all_rows.len) return;
    const comp = [1]u32{m.compressedId(t1)};
    hs.rows(st.hist.items, &comp, all_rows[0..n_total]);
    const mine0 = all_rows[0..nc];
    if (cache.hasAll(mine0)) return;
    const tables = [_]*const engram.Table{&e0.table};
    // Priority (`imminent = true`) fans all 24 rows across parallel threads so the warm finishes
    // in ~0.25 ms inside `draftPass` instead of holding `PoolCore.part_busy` into `verify`.
    m.draft_engram_warm = engram.Prefetch.startPriority(pool, m.gpa, &tables, &.{.{ .at = st.n, .len = 1, .ids = mine0 }}, nc, 1) catch null;
}

/// Starts reading the rows of `p.ahead` (a chunk of the request after this one) once this pass's own are in RAM, so they
/// arrive while its layers run and the SSD is not shared. Host memory: one chunk's rows, 264 B for each of the
/// 24 row ids of 2 tables a token. A failure leaves the next pass to read its own.
fn aheadEngram(m: *Model, p: *Pass) !void {
    if (plan_api.current().mode == .dry) return;
    if (p.ahead_started or p.ahead.len == 0) return;
    p.ahead_started = true;
    const hs = &(m.hash orelse return);
    if (m.engrams.len == 0) return;
    const gpa = m.gpa;
    const comp = try gpa.alloc(u32, p.ahead.len);
    defer gpa.free(comp);
    for (p.ahead, comp) |t, *o| o.* = m.compressedId(t);
    const rows = try gpa.alloc(u32, comp.len * hs.n_layers * hs.cols());
    defer gpa.free(rows);
    hs.rows(p.st.hist.items, comp, rows);
    var tables: [cfg_mod.max_engram]*const engram.Table = undefined;
    for (m.engrams, 0..) |*e, i| tables[i] = &e.table;
    m.dropAhead();
    var slice_buf: [2][2]usize = undefined;
    if (engramLocalSlices(m, p, comp.len, p.span, &slice_buf)) |sl| {
        const stride = hs.n_layers * hs.cols();
        const mine = try engram.Prefetch.sliceIds(gpa, rows, stride, sl);
        defer gpa.free(mine);
        if (sl.len == 2) {
            const len_a = sl[0][1] - sl[0][0];
            const len_b = sl[1][1] - sl[1][0];
            const specs = [_]engram.Prefetch.Spec{
                .{ .at = p.st.hist.items.len, .len = len_a, .ids = mine[0 .. len_a * stride] },
                .{ .at = p.st.hist.items.len + len_a, .len = len_b, .ids = mine[len_a * stride ..] },
            };
            m.engram_ahead = try engram.Prefetch.startLayerMajor(m.engram_pool, gpa, tables[0..m.engrams.len], &specs, hs.cols(), @max(len_a, len_b), false);
            return;
        }
        const tokens = sliceTokens(sl);
        m.engram_ahead = try engram.Prefetch.startWithPool(m.engram_pool, gpa, tables[0..m.engrams.len], &.{.{ .at = p.st.hist.items.len, .len = tokens, .ids = mine }}, hs.cols(), tokens);
        return;
    }
    m.engram_ahead = if (engram.tpShardExchange(comp.len)) |ex|
        try engram.Prefetch.startSharded(m.engram_pool, gpa, tables[0..m.engrams.len], &.{.{ .at = p.st.hist.items.len, .len = comp.len, .ids = rows }}, hs.cols(), comp.len, ex)
    else
        try engram.Prefetch.startWithPool(m.engram_pool, gpa, tables[0..m.engrams.len], &.{.{ .at = p.st.hist.items.len, .len = comp.len, .ids = rows }}, hs.cols(), comp.len);
}

/// Whether the pass's chunk runs the CED decoder over its last rows only: it does when it is wider than the window and
/// `finishPass` will take the last row's logits.
pub fn planCed(m: *const Model, p: *Pass, want: Want) void {
    p.tail = cedTail(m, p.st, p.ids.len, want);
}

/// The rows of an `L`-row chunk the CED decoder runs over: its last `window` when the chunk is wider and wants the
/// last row's logits (a verify block, all rows' logits and a calibration capture run every layer over every row).
pub fn cedTail(m: *const Model, st: *const State, L: usize, want: Want) ?usize {
    return if (m.tap != null) null else cedRows(m, st, L, want);
}

pub fn cedRows(m: *const Model, st: *const State, L: usize, want: Want) ?usize {
    if (m.ced_split == null or want != .last or st.verify != null) return null;
    const w: usize = m.cfg.window;
    return if (L > w) w else null;
}

/// The CED decoder's first layer `li` over every row of the pass: only its compressor, whose ratio-1 rows (and index
/// keys) every later layer reads.
pub fn cedCompress(sc: *Scope, m: *Model, p: *Pass, li: usize) !void {
    const ly = &m.layers[li];
    const in_ex: ?HcPrev = if (p.pend_ex) |ex| .{ .y = ex.y, .prev = .{ .sp = .{ .pre = p.cpre, .post = ex.post, .comb = ex.comb } } } else null;
    const pa = try w_mod.hcPre(sc, &m.cfg, m.fused, m.hc_mix_nax, p.x, in_ex, p.cpre, &ly.hc_attn, ly.attn_norm);
    try mla.compress(sc, m.attnCtx(), p.st, li, pa.h, p.p0, none, &p.sh, null);
}

/// CED: the decoder's first layer `li` compresses every row of the pass (the ratio-1 rows every later layer reads),
/// then the pass keeps its last `t` rows. The decoder writes no window rows before them, and none of its queries
/// reaches one: the replay's band starts at its first row.
fn cedReplay(m: *Model, p: *Pass, li: usize, t: usize) !void {
    const gpa = m.gpa;
    const L = p.ids.len;
    var x = none;
    errdefer if (x.ctx != null) {
        _ = mlx.mlx_array_free(x);
    };
    var pre = none;
    errdefer if (pre.ctx != null) {
        _ = mlx.mlx_array_free(pre);
    };
    var img = none;
    errdefer if (img.ctx != null) {
        _ = mlx.mlx_array_free(img);
    };
    {
        var sc = m.scope();
        defer sc.deinit();
        try cedCompress(&sc, m, p, li);
        x = sc.out(try sc.slice(p.x, 0, L - t, L));
        pre = sc.out(try sc.slice(p.cpre, 0, L - t, L));
        if (p.img.ctx != null) img = sc.out(try sc.slice(p.img, 0, L - t, L));
    }
    var ev: std.ArrayList(A) = .empty;
    defer ev.deinit(gpa);
    try ev.appendSlice(gpa, &.{ x, pre });
    if (img.ctx != null) try ev.append(gpa, img);
    try w_mod.appendStateArrays(gpa, &ev, &p.st.layers[li]);
    try evalAll(ev.items);
    var sh = try Shared.init(gpa, (t + p.span - 1) / p.span);
    errdefer sh.deinit(gpa);
    try sh.setBos(gpa, m.s, &m.cfg, p.ids[L - t ..]);
    sh.floor = p.p0 + L - t;
    p.sh.deinit(gpa);
    p.sh = sh;
    _ = mlx.mlx_array_free(p.x);
    _ = mlx.mlx_array_free(p.cpre);
    p.x = x;
    p.cpre = pre;
    if (p.img.ctx != null) _ = mlx.mlx_array_free(p.img);
    p.img = img;
    p.ids = p.ids[L - t ..];
    p.p0 += L - t;
    log.debug("[dsv41] CED prefill: {d} rows encoder-only, replay {d} rows\n", .{ L - t, t });
}

pub fn extend(m: *Model, ids: []const u32, want: Want) !A {
    return extendSpan(m, ids, want, SPAN);
}

// ── DSpark main-stream commit & calibration ──────────────────────────────

/// How `commitMain` leaves the stage rings: evaluated before it returns, or as a graph the next pass submits (a draft
/// or a capture reading a ring evaluates it on its own).
pub const Commit = enum { wait, lazy };

/// The stages' window rows for the committed positions [p0, p0 + n): the target layers' main stream
/// `main_norm(main_proj(rows))`, `rows` `[n, targets * dim]`, through each stage's own key path.
pub fn commitMain(sc: *Scope, m: *Model, st: *State, rows: A, p0: usize, how: Commit) !void {
    const ds = &m.dspark.?;
    const c = &m.cfg;
    const total = dim(rows, 0);
    // Stage rings have capacity `c.window`: keep only the trailing `c.window` rows when `total > c.window`, avoiding
    // both redundant projection work and concurrent write-write races into aliased ring slots.
    const drop = if (total > c.window) total - c.window else 0;
    const tail = if (drop > 0) try sc.slice(rows, 0, drop, total) else rows;
    const n = total - drop;
    const base_p0 = p0 + drop;
    const main_x = try sc.rms(try ds.main_proj.apply(sc, tail), ds.main_norm, c.eps);
    if (m.trace) |t| try t.put("ds_mainx", .{}, main_x);
    const pos = try w_mod.posArray(sc, base_p0, n, 1);
    const fus = fusedOn(sc, m) and kernels.kvRowFits(c.head_dim);
    const actx = m.attnCtx();
    for (st.ds, 0..) |*ring, si| {
        const ly = &m.layers[c.layers + si];
        const kv_proj = try ly.wkv.apply(sc, main_x);
        if (st.verify) |*v| if (base_p0 + n > ring.cap) {
            v.ds_dirty = true;
        };
        if (fus and ring.dt == mlx.mlx_array_dtype(kv_proj) and ring.width == c.head_dim and
            try kernels.kvRowRingInPlace(sc, kv_proj, ly.kv_norm, m.rope_plain.freqs, pos, c.rope_dim, c.eps, m.qat_on, ring.buf.array, ring.cap))
        {
            continue;
        }
        try ring.write(try mla.windowRow(sc, actx, ly, kv_proj, m.rope_plain.freqs, pos), base_p0, sc.s);
    }
    if (how == .lazy) return;
    var ev: std.ArrayList(A) = .empty;
    defer ev.deinit(sc.a);
    for (st.ds) |r| try ev.append(sc.a, r.buf.array);
    const t0 = w_mod.readStart();
    defer w_mod.readDone(.state, t0);
    try evalAll(ev.items);
}

/// The DSpark stages over one window's stored main rows `main_rows` `[T, targets * dim]`, for the converter's
/// calibration: each anchor p (1 <= p < T) drafts the block `[ids[p], noise...]` at positions p.. over the stage
/// windows of main rows [p - window, p), as `draft` does after a prefill of p tokens; all anchors run as one batch.
/// Only `m.tap` sees the pass: the stages' inputs and routes as layers `cfg.layers + si`, and the main projection's
/// input as layer `cfg.layers`, kind `.dspark_in`.
pub fn dsparkCalibrate(m: *Model, ids: []const u32, main_rows: A, anchors: []const usize) !void {
    const gpa = m.gpa;
    const c = &m.cfg;
    const ds = &(m.dspark orelse return error.Dsv41NoDspark);
    const T = dim(main_rows, 0);
    if (ids.len != T) return error.Dsv41CalibShape;
    const B = c.dspark.block;
    const rows = anchors.len * B;
    const width = T + rows;
    var sc = m.scope();
    defer sc.deinit();
    const block_ids = try gpa.alloc(i32, rows);
    defer gpa.free(block_ids);
    const block_pos = try gpa.alloc(i32, rows);
    defer gpa.free(block_pos);
    const sees = try gpa.alloc(i32, rows * width);
    defer gpa.free(sees);
    @memset(sees, 0);
    for (anchors, 0..) |p, a| {
        if (p == 0 or p >= T) return error.Dsv41CalibShape;
        for (0..B) |k| {
            const r = a * B + k;
            block_ids[r] = @intCast(if (k == 0) ids[p] else c.dspark.noise_id);
            block_pos[r] = @intCast(p + k);
            const lo = p -| c.window;
            @memset(sees[r * width + lo ..][0 .. p - lo], 1);
            @memset(sees[r * width + T + a * B ..][0..B], 1);
        }
    }
    try tapInput(m, c.layers, .dspark_in, main_rows);
    const main_x = try sc.rms(try ds.main_proj.apply(&sc, main_rows), ds.main_norm, c.eps);
    const all_pos = try w_mod.posArray(&sc, 0, T, 1);
    const band = try sc.ge(try sc.ints(sees, &.{ ci(rows), ci(width) }), try sc.i(1));
    const pos = try sc.ints(block_pos, &.{ci(rows)});
    const emb = try m.embed.rows(&sc, try sc.ints(block_ids, &.{ci(rows)}), m.act);
    var x = try sc.contiguous(try sc.broadcast(try sc.expand(emb, 1), &.{ ci(rows), ci(c.hc_mult), ci(c.dim) }));
    var pre = try sc.broadcast(try sc.astype(try sc.op2(mlx.mlx_equal, try sc.arange(0, c.hc_mult), try sc.i(0)), .float32), &.{ ci(rows), ci(c.hc_mult) });
    var st = try newState(m);
    defer st.deinit();
    var dummy = try Shared.init(gpa, 1);
    defer dummy.deinit(gpa);
    const actx = m.attnCtx();
    for (0..c.n_mtp) |si| {
        const ly = &m.layers[c.layers + si];
        const keys = try mla.windowRow(&sc, actx, ly, try ly.wkv.apply(&sc, main_x), m.rope_plain.freqs, all_pos);
        const out = try block(&sc, m, &st, c.layers + si, x, pre, 0, &dummy, SPAN, .{ .keys = keys, .band = band, .pos = pos }, &.{});
        x = try sc.keep(out.x);
        pre = try sc.keep(out.pre);
        try evalAll(&.{ x, pre });
    }
}

// Compile-time unit checks keep these pure scheduling and counting contracts next to
// the model without requiring a Metal device or a model fixture.
comptime {
    for (1..68) |layers| {
        if (residentRidesCB(layers, layers - 1, 1) or residentRidesCB(layers, layers - 1, NARROW_ROWS + 1))
            @compileError("final resident layer must submit");
    }
    for (0..64) |visit| {
        const li = if (visit < 36) visit else if (visit < 60) 24 + (visit - 36) % 12 else visit - 24;
        const flush = switch (visit) {
            0, 3, 15, 31, 43, 55, 63 => true,
            else => false,
        };
        if (residentRidesCB(40, li, NARROW_ROWS) == flush or residentRidesCB(40, li, 1) == flush)
            @compileError("unexpected resident loop flush boundary");
        if (residentRidesCB(40, li, NARROW_ROWS + 1) != (li != 0 and li % 4 != 3))
            @compileError("unexpected wide resident flush boundary");
    }
}

comptime {
    @setEvalBranchQuota(4000);
    var counts: [384]u32 = undefined;
    var stats: RouteStats = .{ .counts = &counts };
    stats.add(5, &.{ 383, 1, 383, 1, 383, 2, 383, 2, 1, 0 });
    stats.add(4, &.{ 383, 1, 2, 0 });
    if (stats.visits != 2 or stats.total_rows != 9 or stats.total_slots != 14 or
        stats.unique_experts != 8 or !std.mem.eql(u64, &stats.hits, &.{ 5, 1, 1, 1 }))
        @compileError("unexpected per-visit routed expert multiplicities");
}

comptime {
    var counts: [385]u32 = undefined;
    var wide: RouteStats = .{ .counts = &counts };
    wide.add(4, &.{ 384, 0, 384, 0 });
    wide.add(4, &.{ 1, 385, 1, 1 });
    if (wide.visits != 1 or wide.total_slots != 4 or wide.unique_experts != 2 or wide.hits[1] != 2)
        @compileError("count valid experts above 383 and reject invalid visits atomically");
}

comptime {
    const base: DeferExpandGate = .{
        .tp_on = true,
        .has_loop = false,
        .li = 0,
        .layers = 40,
        .spec_on = false,
        .spec_ring_empty = true,
        .rows = 1,
        .piped = false,
        .wait = false,
        .has_trace = false,
        .has_tap = false,
        .has_width_probe = false,
        .has_prof = false,
        .has_img = false,
        .next_has_engram = false,
        .next_is_dspark_target = false,
        .next_is_ced_replay = false,
        .fused = true,
        .next_hc_mix_ok = true,
        .dim_mod32_ok = true,
        .next_stage_fast_fits = true,
    };
    if (!canDeferExpand(base)) @compileError("canDeferExpand must allow L == 1");
    var narrow_hi = base;
    narrow_hi.rows = NARROW_ROWS;
    if (!canDeferExpand(narrow_hi)) @compileError("canDeferExpand must allow L == NARROW_ROWS");
    var wide_rows = base;
    wide_rows.rows = NARROW_ROWS + 1;
    if (canDeferExpand(wide_rows)) @compileError("canDeferExpand must reject L > NARROW_ROWS");
    var zero_rows = base;
    zero_rows.rows = 0;
    if (canDeferExpand(zero_rows)) @compileError("canDeferExpand must reject L == 0");
    var last = base;
    last.li = 39;
    if (canDeferExpand(last)) @compileError("canDeferExpand must reject final layer");
    var loop_g = base;
    loop_g.has_loop = true;
    if (canDeferExpand(loop_g)) @compileError("canDeferExpand must reject active loop");
    var ring_busy = base;
    ring_busy.spec_ring_empty = false;
    if (canDeferExpand(ring_busy)) @compileError("canDeferExpand must reject non-empty spec_ring");
}

comptime {
    if (quarterConvergeK(2048, 1, 14, 20) != 4) @compileError("8192-tok TP2 cold Chunk 0 must use 4-quarter K0=4 (rejoin L11)");
    if (quarterConvergeK(1286, 1, 14, 20) != 4) @compileError("4876-tok TP2 cold Chunk 0 must use 4-quarter K0=4 (rejoin L11)");
    if (quarterConvergeK(512, 1, 14, 20) != 2) @compileError("medium TP2 cold Chunk 0 must use 4-quarter K0=2 (rejoin L6)");
    if (quarterConvergeK(256, 1, 14, 20) != 0) @compileError("small Chunk 0 must skip 4-quarter split");
    if (quarterConvergeK(2048, 1, 12, 20) != 4) @compileError("rejoin L11 < L12 must still allow K0=4");
    if (quarterConvergeK(2048, 1, 11, 20) != 2) @compileError("K0=4 must clamp to K0=2 when next_eng <= 11");
    if (quarterConvergeK(2048, 1, 6, 20) != 0) @compileError("K0=2 must disable when next_eng <= 6");
    if (encoderStaggerLayers(2048, 1, 14, 32) != 5) @compileError("8192-tok TP2 cold Chunk 0 must stagger 5 layers");
    if (encoderStaggerLayers(1219, 1, 14, 32) != 4) @compileError("4876-tok TP2 cold Chunk 0 must stagger 4 layers");
    if (encoderStaggerLayers(512, 1, 14, 32) != 2) @compileError("medium TP2 cold Chunk 0 must stagger 2 layers");
    if (encoderStaggerLayers(128, 1, 14, 32) != 0) @compileError("small Chunk 0 must not stagger");
    if (encoderStaggerLayers(2048, 1, 3, 32) != 2) @compileError("stagger must clamp below next Engram layer");
    if (encoderStaggerLayers(2048, 1, 2, 32) != 0) @compileError("stagger must disable when max_k < 2");
    if (encoderStaggerLayers(2048, 1, 14, 4) != 2) @compileError("stagger must leave >= 1 interleaved wavefront step");
    if (encoderStaggerLayers(2048, 1, 14, 3) != 0) @compileError("stagger must disable when end_layer leaves < 2");
}
