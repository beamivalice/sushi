//! DeepSeek-V4.1-Flash (`deepseek_v41`) served from MLX ops, loaded from the release's own tensors:
//! hyper-connections whose mix each sublayer takes from the one before it, attention over a sliding
//! window plus compressed KV that layers share through an indexer, Engram, and routed experts.
//! Reference: DeepSeek's `inference/model.py`. Ported in part from mlx-serve's `deepseek_v41.zig` (MIT).
//!
//! The request's state lives on the model, so one request runs at a time. A chunk runs one layer at
//! a time over all its rows: a layer's experts are read once per chunk.
const std = @import("std");
const mlx = @import("../mlx.zig");
const arm_trial = @import("../arm_trial.zig");
const arch_seats = @import("../arch/seats.zig");
const log = @import("../log.zig");
const builtin = @import("builtin");
const cfg_mod = @import("dsv41_config.zig");
const mlx_pages = @import("../mlx_pages.zig");
const dsv41_borrow = @import("dsv41_borrow.zig");
const sc_mod = @import("dsv41_scope.zig");
const qat_mod = @import("dsv41_qat.zig");
const kernels = @import("dsv41_kernels.zig");
const engram = @import("dsv41_engram.zig");
const source = @import("dsv41_source.zig");
const owned_mod = @import("../owned_weights.zig");
const model_mod = @import("../model.zig");
const exl3 = @import("sushi_exl3");
const expert_usage = @import("../expert_usage.zig");
const transient_peak = @import("../transient_peak.zig");
const store_mod = @import("dsv41_store.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const fixed_ring = plan_api.fixed_ring;
const tp = @import("../tp.zig");

const A = sc_mod.A;
const S = sc_mod.S;
const Scope = sc_mod.Scope;
const none = sc_mod.none;
const dim = sc_mod.dim;
const ci = sc_mod.ci;
const evalAll = sc_mod.evalAll;
const Config = cfg_mod.Config;
const prefetch_cand_max = @import("../expert_stream/prefetch.zig").Prefetcher.cand_max;

/// Rows one attention span handles: the compressed rows each query gathers are its largest
/// transient (`[span, index_topk, head_dim]` in f32).
pub const SPAN: usize = cfg_mod.attn_span;
/// Index keys scored per matmul: `[rows, index_heads, tile]` in f32.
const INDEX_TILE: usize = 4096;
/// Keys one pass of a wide span's streamed top-k scores (`indexStream`).
const INDEX_STREAM_TILE: usize = @intCast(cfg_mod.index_stream_tile);
/// Tests: the spans whose index top-k streamed.
var index_streams: std.atomic.Value(usize) = .init(0);

/// Index top-ks streamed over key tiles since the process began.
pub fn indexStreams() usize {
    return index_streams.load(.monotonic);
}

/// The smallest tile `indexStream` takes on `m`'s keys: whole key tiles of the kernel and whole candidate blocks.
pub fn indexStreamTileMin(m: *const Model) usize {
    const step = kernels.indexKeyTile(m.act);
    const bs: usize = if (m.cfg.cand_source >= 0) m.cfg.cand_block_size else 0;
    var tile = step;
    while (bs > 0 and tile % bs != 0) tile += step;
    return tile;
}

// ── weights ──────────────────────────────────────────────────────────────

/// Tests: MLX's quantized matmul rounds its f32 inputs (about 5e-4 relative), so the tight f32 bar
/// dequantizes the weights and runs a plain matmul instead.
pub var exact_matmul: bool = false;

fn dequant(sc: *Scope, w: A, s: A, bits: c_int, mode: [*:0]const u8, dt: mlx.mlx_dtype) !A {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_dequantize(&o, w, s, none, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(bits), mode, none, .{ .value = dt, .has_value = true }, sc.s), &o);
}

/// One linear: a dense `[out, in]` weight, or the release's fp8 as MLX `mxfp8`: e4m3 codes four to a
/// u32 and one e8m0 scale per 32 columns of every row (the release's 32x32 block scale repeated down
/// its rows).
pub const Lin = struct {
    w: A,
    s: A = none,
    /// A trellis bank (`trunk_quant`); `w` and `s` are then unused.
    stq: ?Stq = null,

    pub fn outDim(self: *const Lin) usize {
        return if (self.stq) |q| q.outDim() else dim(self.w, 0);
    }

    pub fn apply(self: *const Lin, sc: *Scope, x: A) !A {
        if (self.stq) |q| return q.apply(sc, x);
        if (self.s.ctx == null) return sc.matmul(x, try sc.t2(self.w));
        if (exact_matmul) return sc.matmul(x, try sc.t2(try dequant(sc, self.w, self.s, 8, "mxfp8", mlx.mlx_array_dtype(x))));
        if (sc.prefill_int8 and !exact_matmul and !@import("../fp8_block.zig").reference_route) {
            if (try @import("../fp8_int8_nax.zig").matmulMxfp8(sc.s, x, self.w, self.s)) |out| return sc.keep(out);
        }
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_quantized_matmul(&o, x, self.w, self.s, none, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", sc.s), &o);
    }

    pub fn applyShared(sc: *Scope, x: A, lins: []const *const Lin, outs: []A) !bool {
        if (!sc.prefill_int8 or exact_matmul or @import("../fp8_block.zig").reference_route) return false;
        if (lins.len < 2 or lins.len > 3 or outs.len < lins.len) return false;
        var ws: [3]A = undefined;
        var scs: [3]A = undefined;
        for (lins, 0..) |l, i| {
            if (l.stq != null or l.s.ctx == null) return false;
            ws[i] = l.w;
            scs[i] = l.s;
        }
        var raw: [3]A = .{ none, none, none };
        if (!(try @import("../fp8_int8_nax.zig").matmulMxfp8Multi(sc.s, x, ws[0..lins.len], scs[0..lins.len], &raw))) {
            return false;
        }
        for (raw[0..lins.len], 0..) |r, i| {
            outs[i] = sc.keep(r) catch |e| {
                for (raw[i + 1 .. lins.len]) |rest| if (rest.ctx != null) {
                    _ = mlx.mlx_array_free(rest);
                };
                return e;
            };
        }
        return true;
    }
};

/// A trunk weight as a trellis bank: `p.trellis` `[G, in/16, out/16, n]`, G > 1 only for the grouped `wo_a`.
pub const Stq = struct {
    p: exl3.Proj,
    dec: exl3.format.Decode,
    /// A one-bank weight's non-exact launches (a plain decode's), read once at load.
    geo: ?*const exl3.linear.Geo = null,

    pub fn outDim(self: Stq) usize {
        return dim(self.p.trellis, 2) * 16;
    }

    /// `x` `[..., in]` through the one-bank projection, in x's dtype.
    pub fn apply(self: Stq, sc: *Scope, x: A) !A {
        const sh = mlx.getShape(x);
        const in = sh[sh.len - 1];
        const dt = mlx.mlx_array_dtype(x);
        const rows: c_int = @intCast(@divExact(mlx.mlx_array_size(x), @as(usize, @intCast(in))));
        const on_engine = mlx.engine.isStream(sc.s);
        const x2 = if (on_engine and sh.len == 2) x else try sc.reshape(x, &.{ rows, in });
        // The geo pins bf16 launches.
        const bound = if (self.geo != null and dt == .bfloat16) try exl3.linear.linearGeo(sc.s, x2, rows, self.p, self.geo.?, self.dec, .{ .rows = sc.rows }) else null;
        const y = try sc.keep(bound orelse try exl3.linear.linearWith(sc.s, x2, self.p, self.dec, .{ .rows = sc.rows, .decoded_billed = true, .decoded_max_weights = 1 << 26 }));
        if (on_engine and sh.len == 2 and mlx.mlx_array_dtype(y) == dt) return y;
        var shape: [8]c_int = undefined;
        @memcpy(shape[0..sh.len], sh);
        shape[sh.len - 1] = @intCast(self.outDim());
        return sc.astype(try sc.reshape(y, shape[0..sh.len]), dt);
    }

    /// `x` `[G, rows, in]`, bank g serving `x[g]`.
    pub fn applyGrouped(self: Stq, sc: *Scope, x: A) !A {
        const dt = mlx.mlx_array_dtype(x);
        const y = try sc.keep(try exl3.linear.linearGroupedWith(sc.s, x, self.p, self.dec, .{ .rows = sc.rows, .decoded_billed = true, .decoded_max_weights = 1 << 26 }));
        return if (mlx.mlx_array_dtype(y) == dt) y else sc.astype(y, dt);
    }
};

/// The embedding as MLX's affine triple, resident on the GPU, gathered by row and dequantized. `ids_a` may be lazy: the
/// gather runs on the GPU behind whatever computes it.
pub const Embed = struct {
    w: A,
    scales: A = none,
    biases: A = none,
    bits: c_int = 0,
    group: c_int = 0,

    pub fn rows(self: *const Embed, sc: *Scope, ids_a: A, dt: mlx.mlx_dtype) !A {
        if (self.scales.ctx == null) return sc.take(self.w, ids_a, 0);
        return self.dequantRows(sc, try sc.take(self.w, ids_a, 0), try sc.take(self.scales, ids_a, 0), try sc.take(self.biases, ids_a, 0), dt);
    }

    fn dequantRows(self: *const Embed, sc: *Scope, wt: A, scales: A, biases: A, dt: mlx.mlx_dtype) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_dequantize(&o, wt, scales, biases, mlx.mlx_optional_int.some(self.group), mlx.mlx_optional_int.some(self.bits), "affine", none, .{ .value = dt, .has_value = true }, sc.s), &o);
    }

    pub fn vocab(self: *const Embed) usize {
        return dim(self.w, 0);
    }
};

/// Routed experts of one projection stacked `[E, out, in]`, as MLX `mxfp4` (e2m1 codes eight to a u32,
/// one e8m0 per 32 columns).
pub const Bank = kernels.Quant;
pub const BankSet = kernels.Experts;

pub fn gatherQmm(sc: *Scope, x: A, b: Bank, idx: A) !A {
    var o = mlx.mlx_array_new();
    // A dense bank (tests: the decoded twin of a trellis pack).
    if (b.s.ctx == null) return sc.res(mlx.mlx_gather_mm(&o, x, try sc.transpose(b.w, &.{ 0, 2, 1 }), none, idx, false, sc.s), &o);
    if (exact_matmul) {
        const w = try sc.transpose(try dequant(sc, b.w, b.s, 4, "mxfp4", mlx.mlx_array_dtype(x)), &.{ 0, 2, 1 });
        return sc.res(mlx.mlx_gather_mm(&o, x, w, none, idx, false, sc.s), &o);
    }
    return sc.res(mlx.mlx_gather_qmm(&o, x, b.w, b.s, none, none, idx, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(4), "mxfp4", false, sc.s), &o);
}

/// `x` through the routed experts `idx` (`[L, k]`, ids of `banks`' leading axis) weighted by `wts`
/// (`[L, k]` f32): the clamped SwiGLU of each, summed over the k in f32.
pub fn routedSum(sc: *Scope, cfg: *const Config, act: mlx.mlx_dtype, x: A, banks: BankSet, idx: A, wts: A) !A {
    return routedSumTapped(sc, cfg, act, x, banks, idx, wts, null);
}

/// The layer `li` and the global expert ids of the picks, for a tap to attribute each row's down-projection input.
const ActTap = struct { tap: Tap, li: usize, ids: A };

fn routedSumTapped(sc: *Scope, cfg: *const Config, act: mlx.mlx_dtype, x: A, banks: BankSet, idx: A, wts: A, probe: ?ActTap) !A {
    const L = dim(x, 0);
    const k = dim(idx, 1);
    const d = dim(x, 1);
    const uidx = try sc.astype(idx, .uint32);
    const xe = try sc.reshape(x, &.{ ci(L), 1, 1, ci(d) });
    const gate = try gatherQmm(sc, xe, banks.gate, uidx); // [L, k, 1, inter]
    const up = try gatherQmm(sc, xe, banks.up, uidx);
    const a = try sc.astype(try sc.mul(try clampedSwiglu(sc, gate, up, cfg.swiglu_limit), try sc.reshape(wts, &.{ ci(L), ci(k), 1, 1 })), act);
    if (probe) |p| try p.tap.expert_act(p.tap.ctx, p.li, try sc.reshape(a, &.{ ci(L * k), ci(cfg.moe_inter) }), try sc.reshape(try sc.astype(p.ids, .int32), &.{ ci(L * k), 1 }));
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

/// Where a layer's routed experts come from: stacked banks in memory, or the expert stream.
pub const Experts = union(enum) {
    resident: []BankSet,
    hook: Hook,

    pub const Hook = struct {
        ctx: *anyopaque,
        /// The routed sum (f32 `[L, dim]`) of normed `x` over router picks `idx` (`[L, k]`) weighted `wts`, plus `shared`
        /// (the shared expert's `[L, dim]`) added in f32 when given. `logits` are the router's (`Routes.logits`).
        /// `local` (none when the router made none): the picks' slots in a resident layer's bank, which `slot_map` gave it.
        apply: *const fn (ctx: *anyopaque, sc: *Scope, layer: usize, x: A, idx: A, wts: A, logits: A, local: A, shared: ?SharedOp) anyerror!A,
        /// Layer `layer`'s map from expert id to bank slot (none where it has none), so the router can give the slots with
        /// the picks: the cache map of a `queued` layer, else the map of a layer whose experts are all resident.
        slot_map: ?*const fn (ctx: *anyopaque, layer: usize, queued: bool) A = null,
        /// The layer's picks `idx` (`[L, k]`) made readable as banks, with the ids as slots of those banks. The banks
        /// stay valid until `release`, which the caller calls once everything reading them is evaluated.
        lease: *const fn (ctx: *anyopaque, sc: *Scope, layer: usize, idx: A) anyerror!Lease,
        release: *const fn (ctx: *anyopaque) void,
        /// Profiling: the stream's cumulative host time (SSD reads and cache copies), in ns.
        host_ns: ?*const fn (ctx: *anyopaque) u64 = null,
        /// Experts layer `layer` is expected to pick, read into its pool before its chain is queued: for each of `rows` rows,
        /// `n` ranked candidates with the predicted pick score of each, of which the first `m` the pool lacks are read.
        prefetch: ?*const fn (ctx: *anyopaque, layer: usize, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize) void = null,
        /// Whether `prefetch` would keep a prediction for `layer`; where not, none is computed.
        can_prefetch: ?*const fn (ctx: *anyopaque, layer: usize) bool = null,
        /// Decode widths: the routed chain queued before the host knows the picks, checked one layer late.
        spec: ?Spec = null,
        /// Whether every layer routes through its resident slots right now, so no route writes a slab from the host.
        /// Null: the hook may stream (`streamsExperts`).
        all_resident: ?*const fn (ctx: *anyopaque) bool = null,
        /// The layer's pick-score penalty (`--expert-cache-bias`), f32 `[experts]`, added to the router's bias at decode
        /// widths. Null leaves the pick exact.
        penalty: ?*const fn (ctx: *anyopaque, layer: usize) anyerror!?A = null,
        /// Cooler host-ring cache penalty (`[experts]` f32 written into caller's host slice); false when inactive.
        penalty_host: ?*const fn (ctx: *anyopaque, layer: usize, out: []f32) anyerror!bool = null,
        /// Pure predicate: whether `penalty_host` will apply a penalty on `layer` (checked in dry recordings too).
        has_penalty: ?*const fn (ctx: *anyopaque, layer: usize) bool = null,
        /// Host copy of the layer's `--expert-cache-bias` penalty (`[experts]`) for prefetch ranking; false when off or busy.
        prefetch_penalty: ?*const fn (ctx: *anyopaque, layer: usize, out: []f32) bool = null,
        /// Fixes GPU cache maps in place at load before dry plan recording.
        fix_spec: ?*const fn (ctx: *anyopaque) anyerror!void = null,
    };

    pub const Spec = struct {
        /// Whether layer `layer` can queue its chain from the stream's cache map.
        can: *const fn (ctx: *anyopaque, layer: usize) bool,
        /// The routed sum plus `shared` (as `Hook.apply`) over the slots the map holds for the picks `idx`, with no host
        /// read; `map` is the host copy of that map, kept until the layer is settled.
        /// `ride` is submitted with the picks, in the same command buffer; null leaves the picks to the layer's own submit.
        queue: *const fn (ctx: *anyopaque, sc: *Scope, layer: usize, x: A, idx: A, local: A, wts: A, shared: SharedOp, ride: ?[]const A) anyerror!Queued,
        /// The host's side of a queued layer: null when every pick sat in the slot the GPU read, else the exact sum.
        /// `kept` holds the queued chain's planes, which a settle may reuse for the picks that held.
        settle: *const fn (ctx: *anyopaque, sc: *Scope, layer: usize, x: A, idx: A, wts: A, shared: SharedOp, map: []const i32, kept: exl3.rate_groups.Kept) anyerror!?A,
    };

    pub const Queued = struct {
        out: A,
        /// The picks as int32: the settle reads this array, never a node built after the layer.
        idx: A,
        map: []const i32,
        /// The chain's down planes where it kept them; the caller frees them.
        kept: exl3.rate_groups.Kept = .{},
    };

    pub const Lease = struct { banks: BankSet, local: A };
};

const Hc = struct {
    fn_w: A, // f32 [mix, hc * dim]
    scale: A, // f32 [3]
    base: A, // f32 [mix]
};

/// `shared`: wkv and wgate stacked into one bank (a pooling compressor's two f32 projections of the same rows).
const CompW = struct { wkv: Lin, wgate: ?Lin, norm: A, shared: ?exl3.linear.Shared = null };
const IdxW = struct { wq_b: Lin, weights_proj: Lin, wk: ?Lin, k_norm: A };

const Layer = struct {
    attn_norm: A,
    ffn_norm: A,
    q_norm: A,
    kv_norm: A,
    hc_attn: Hc,
    hc_ffn: Hc,
    wq_a: Lin,
    wq_b: Lin,
    wkv: Lin,
    /// Grouped output projection as `[o_groups, o_lora, in]` views.
    wo_a: Lin,
    wo_b: Lin,
    sink: A, // f32 [1, heads, 1]
    ratio: u8,
    comp: ?CompW,
    idx: ?IdxW,
    gate_w: A, // [E, dim] as stored; the kernels widen it
    gate_bias: A, // f32 [1, E]
    /// The bias an image span's rows pick experts by (`noaux_tc_for_vl`); none on a pack without a tower.
    gate_bias_vl: A = none,
    shared: [3]Lin, // w1 (gate), w3 (up), w2 (down)
    /// The trellis shared bank's lane shapes, read once at load.
    shared_lane: ?exl3.rate_groups.SharedLane = null,
    top_k: usize,
    /// wq_a and wkv (and a ratio-1 compressor's wkv) stacked into one bank: they all project the attention input.
    in_shared: ?exl3.linear.Shared = null,
};

const EngramLayer = struct {
    layer: usize,
    wkv: Lin,
    qk: A, // f32 [hc, dim]: q_weight * k_weight
    table: engram.Table,
};

/// The DSpark drafter around its stages (`Model.layers[cfg.layers..]`): the projection of the target layers' main
/// stream, the last stage's norm, the Markov head and the confidence head.
const DsparkW = struct {
    main_proj: Lin,
    main_norm: A,
    norm: A,
    /// `[vocab, rank]`, the previous token's embedding.
    markov_embed: A,
    /// `[vocab, rank]` as stored: the embedding's bigram bias over the vocabulary.
    markov_head: A,
    /// f32 `[1, dim + rank]`: the confidence logit over `[collapsed stream, markov embedding]`.
    conf: A,
    /// Each stage's routed experts, stacked (FP4), or as trellis banks (`expert_quant`; `banks` then empty).
    banks: []BankSet,
    stq: []exl3.Ragged = &.{},
};

/// Rotary tables as inverse frequencies `[rope_dim / 2]` f32.
const Rope = struct { freqs: A };

// ── state ────────────────────────────────────────────────────────────────

pub const Rows = store_mod.Rows;
pub const Ring = store_mod.Ring;
pub const LState = store_mod.LState;
pub const Verify = store_mod.Verify;
pub const State = store_mod.State;
pub const Points = store_mod.Points;
pub const arrayBytes = store_mod.arrayBytes;
pub const stateBytes = store_mod.stateBytes;

// ── the model ────────────────────────────────────────────────────────────

pub const Opts = struct {
    /// bfloat16 serves; float32 is the tests' tight bar.
    act: mlx.mlx_dtype = .bfloat16,
    /// The activation round trips off (plain math, the reference's `DISABLE_FAKE_QUANT`).
    qat: bool = true,
    experts: bool = true,
    /// Load the DSpark drafter's stages (`mtp.*`); their experts are resident.
    dspark: bool = false,
    /// `--drop-expert`: the backbone routers never pick these. Read while the layers load.
    drop: ?*const expert_usage.Drop = null,
    /// The side the load decided (`cooler_side`): the engine of our own for its whole life.
    on_engine: bool = false,
    /// Optional load-time tensor parallel slicing plan (zero MLX distributed).
    tp_plan: ?tp.SlicePlan = null,
};

pub const Want = enum { last, all };

/// Named intermediates, kept as handles of their own.
pub const Trace = struct {
    gpa: std.mem.Allocator,
    items: std.ArrayList(struct { name: []u8, arr: A }) = .empty,

    pub fn put(self: *Trace, comptime fmt: []const u8, args: anytype, x: A) !void {
        var o = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&o, x);
        errdefer _ = mlx.mlx_array_free(o);
        try self.items.ensureUnusedCapacity(self.gpa, 1);
        self.items.appendAssumeCapacity(.{ .name = try std.fmt.allocPrint(self.gpa, fmt, args), .arr = o });
    }

    pub fn get(self: *const Trace, name: []const u8) ?A {
        for (self.items.items) |it| if (std.mem.eql(u8, it.name, name)) return it.arr;
        return null;
    }

    pub fn deinit(self: *Trace) void {
        for (self.items.items) |it| {
            self.gpa.free(it.name);
            _ = mlx.mlx_array_free(it.arr);
        }
        self.items.deinit(self.gpa);
    }
};

/// Diagnostic: each layer's input stream, the block's intermediates and the logits, kept without turning any arm off
/// (`trace` turns the fused paths off). The width-exactness harness compares a row across verify widths with it.
pub var width_probe: ?*Trace = null;

/// The inputs a calibration capture reads off a forward, by the linears that consume them.
pub const TapKind = enum {
    /// attn_norm output: wq_a, wkv, the compressor projections and the indexer's weights projection.
    attn_in,
    /// q_norm output: wq_b and the indexer's wq_b.
    q_lora,
    /// The pooled, normed latent the indexer's key projection reads (index-key owners only).
    index_latent,
    /// The attention output after its fp8 round trip, `[L, o_groups, group_in]`: wo_a, one input per group.
    wo_a_in,
    /// The grouped projection's output `[L, o_groups * o_lora]`: wo_b.
    wo_b_in,
    /// ffn_norm output: the routed experts' gate and up, and the shared expert's.
    ffn_in,
    /// The shared expert's SwiGLU: its down projection.
    shared_act,
    /// The Engram rows `[L, cols * head_dim]`: the Engram wkv.
    engram_in,
    /// The final norm output, every row: the head.
    head_in,
    /// The mean of the hc copies entering a DSpark target layer `[L, dim]`: what the draft stages' main projection reads.
    dspark_in,
};

/// Reads a forward without changing it. Handles are valid for the call only; a sink that keeps one copies it.
pub const Tap = struct {
    ctx: *anyopaque,
    input: *const fn (ctx: *anyopaque, layer: usize, kind: TapKind, x: A) anyerror!void,
    /// The router's picks `idx` (`[L, k]` int32 expert ids) and the weights `wts` (`[L, k]` f32) the layer applies.
    routes: *const fn (ctx: *anyopaque, layer: usize, idx: A, wts: A) anyerror!void,
    /// The routed experts' down-projection inputs `act` (`[n, inter]`, route weight applied) with the expert id of each row (`[n, 1]` int32).
    expert_act: *const fn (ctx: *anyopaque, layer: usize, act: A, ids: A) anyerror!void,
};

/// Host wall time of a wide chunk per stage, each stage evaluated before the next is built (so graph building counts
/// with the GPU work it queues). `routed` includes the expert fill the `[expert-stream]` line splits out.
pub const Profile = struct {
    pub const Stage = enum { engram, hc_attn, attn_in, q, kv_row, compress, indexer, core, attn_out, hc_ffn, router, shared, fill, routed, expand, head };
    ns: [std.enums.values(Stage).len]u64 = @splat(0),
    /// The CED decoder's layers (from the split on), reported on their own line.
    dec: [std.enums.values(Stage).len]u64 = @splat(0),
    decoder: bool = false,
    io: std.Io,
    last: std.Io.Timestamp,
    /// Decode-width chunks (a verify) are timed too, which gives up their submit-without-waiting schedule.
    narrow: bool = false,

    pub fn init(narrow: bool) Profile {
        const io = std.Io.Threaded.global_single_threaded.io();
        return .{ .io = io, .last = std.Io.Timestamp.now(io, .boot), .narrow = narrow };
    }

    fn restart(self: *Profile) void {
        self.last = std.Io.Timestamp.now(self.io, .boot);
    }

    /// Evaluates the stage's live outputs; an empty one (`none`, an arm the stage did not take) is skipped.
    fn mark(self: *Profile, stage: Stage, xs: []const A) !void {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        for (xs) |x| if (x.ctx != null) try mlx.check(mlx.mlx_vector_array_append_value(vec, x));
        try mlx.check(mlx.mlx_eval(vec));
        const now = std.Io.Timestamp.now(self.io, .boot);
        const into = if (self.decoder) &self.dec else &self.ns;
        into[@backingInt(stage)] += @intCast(self.last.durationTo(now).nanoseconds);
        self.last = now;
    }

    /// Moves the expert stream's host time (SSD reads, cache copies) out of the routed stage it was timed in.
    fn hostShare(self: *Profile, host_ns: u64) void {
        const into = if (self.decoder) &self.dec else &self.ns;
        const moved = @min(host_ns, into[@backingInt(Stage.routed)]);
        into[@backingInt(Stage.routed)] -= moved;
        into[@backingInt(Stage.fill)] += moved;
    }

    fn report(self: *Profile, rows: usize, p0: usize) void {
        for ([_]*[std.enums.values(Stage).len]u64{ &self.ns, &self.dec }, [_][]const u8{ "", "-dec" }) |arr, tag| {
            var buf: [768]u8 = undefined;
            var w = std.Io.Writer.fixed(&buf);
            var total: u64 = 0;
            for (arr, 0..) |v, i| {
                total += v;
                w.print(" {s}={d:.1}", .{ @tagName(@as(Stage, @fromBackingInt(@intCast(i)))), @as(f64, @floatFromInt(v)) / 1e6 }) catch {};
            }
            if (total > 0) log.info("[dsv41-prof{s}] pos={d} rows={d} total_ms={d:.1}{s}\n", .{ tag, p0, rows, @as(f64, @floatFromInt(total)) / 1e6, w.buffered() });
            arr.* = @splat(0);
        }
        self.decoder = false;
    }
};

/// The profile when it times this chunk (wide chunks only: decode keeps its schedule).
fn prof(m: *const Model, rows: usize) ?*Profile {
    const p = m.profile orelse return null;
    return if (rows > NARROW_ROWS or p.narrow) p else null;
}

pub const Model = struct {
    gpa: std.mem.Allocator,
    s: S,
    cfg: Config,
    on_engine: bool,
    act: mlx.mlx_dtype,
    qat_on: bool,
    embed: Embed,
    /// f32 `[vocab, dim]`, or a trellis bank.
    head: Lin,
    norm: A,
    layers: []Layer,
    experts: Experts = .{ .resident = &.{} },
    engrams: []EngramLayer = &.{},
    hash: ?engram.Hash = null,
    token_map: []u32 = &.{},
    rope_plain: Rope,
    rope_yarn: Rope,
    dspark: ?DsparkW = null,
    /// Set while the backbone layers load (`Opts.drop`).
    drop: ?*const expert_usage.Drop = null,
    /// Arrays made at load (casts, views, stacks); freed in `deinit`.
    owned: std.ArrayList(A) = .empty,
    /// Bytes this load built in owned regions rather than read from the shards: widened f32 tensors, shared stacks,
    /// the DSpark ragged storage.
    built: struct { widened: u64 = 0, stacks: u64 = 0, ragged: u64 = 0 } = .{},
    /// The decode state while no request holds it: between requests it is the last one's, parked for the next turn's
    /// rollback (`dsv41_prefix.Live`). A request takes it at its first forward (`bind`).
    dec_state: ?State = null,
    /// The slot request whose state the model runs; null runs `dec_state`.
    bound: ?*Request = null,
    /// The request whose prefill runs over released decoder pools (`dsv41_borrow.Lease`): they stay released until its
    /// own decode-width forward or its end.
    lessee: ?*const Request = null,
    /// Tests: the error the next `pipeDrain` returns, its ring left as it was.
    drain_fault: if (builtin.is_test) ?anyerror else void = if (builtin.is_test) null else {},
    /// Tests: named intermediates of a chunk.
    trace: ?*Trace = null,
    /// A calibration capture's view of the linears' inputs.
    tap: ?Tap = null,
    /// The fused Metal kernels of `dsv41_kernels.zig` serve where they apply; off, the op chains they replace
    /// run (the tests' reference arm). The kernels need the GPU stream either way.
    fused: bool = true,
    /// Wide spans take the f16 core (`kernels.attnWide`): faster, and f16 scores change the output, so it is off
    /// until a KLD run clears it.
    attn_f16: bool = false,
    /// The fused attention kernel's products run on the matrix units where the GPU has them (`kernels.attnNaxFits`) and
    /// the load's trial passed (`setAttnNax`); off, the SIMD kernel serves (the tests' oracle arm).
    attn_nax: bool = true,
    /// The decode indexer's packed scans run on the matrix units (`kernels.indexScoresPackedNax`) where the GPU has them and
    /// the load's trial gave the scalar kernel's bits (`setIndexNax`); off, the scalar kernel serves. Same bytes either way.
    index_nax: bool = true,
    /// A wide block's hyper-connection mixes run on the matrix units (`kernels.hcMixNax`) where the stream fits and the
    /// load's trial passed (`setHcMixNax`); off, the ALU kernel serves, whose mixes are the decode stage's bytes.
    hc_mix_nax: bool = true,
    /// Keys from which a one-row packed scan takes the matrix units; the load lowers it to make that pipeline.
    index_nax_keys: usize = 16384,
    /// A wide span's attention kernel stores the heads as `wo_a` takes them; off, the op chain does (the tests' oracle).
    attn_epilogue: bool = true,
    /// A wide chunk's shared expert rides the routed prefill launches where the trellis chain takes it there; off, it runs
    /// as a chain of its own (the tests' oracle).
    shared_fold: bool = true,
    /// TEMPORARY A/B: a decode-width pass reads its Engram rows ahead (`prefetchEngram`).
    decode_engram_ahead: bool = true,
    /// A DSpark round's trunk linears give a row the same bytes at every verify width, a one-row round included, so greedy
    /// text does not depend on the round mix (`SUSHI_DSV41_DSPARK_EXACT=0` takes the faster arms, which sum by width).
    dspark_exact: bool = true,
    /// The load joins requests as rows of one decode forward (`extendRows`), so a one-row step takes the exact arm.
    serves_rows: bool = false,
    /// Cache-aware joined row ceiling (0 = full hardware `maxJoinedRows`); set on streamed loads with partial expert caches.
    joined_rows_cap: usize = 0,
    /// With joined rows, the model's own state is lent (`lendOwn`): a forward that carries no slot request (a warm, a
    /// test, a tool's run) runs it, as every forward does at one row.
    own_lent: bool = false,
    /// The conversations a load that joins rows keeps live between their turns, fixed at load (`setSeats`); none at one
    /// row, where `dec_state` is the one.
    seats: []Seat = &.{},
    /// Counts each take and park of a seat (`Seat.used`).
    seat_clock: u64 = 0,
    /// The launch mode of the trellis linears of the pass in flight (`arm` sets it).
    rows: exl3.project_rows.Mode = .{},
    /// Optional override for `rowsOf(.rows).lm_head_nax` (null = `!self.dspark_exact`).
    /// Callers may opt unseeded non-greedy joined ticks into `lm_head_nax = true` via `pushRowsLmHeadNax`
    /// without breaking seeded/greedy bit-identity.
    rows_lm_head_nax: ?bool = null,
    /// The next chunk's Engram rows, read while this one runs; the next pass takes them when its row ids are the same.
    engram_ahead: ?*engram.Prefetch = null,
    /// Persistent worker pool for Engram prefetch and multi-part shard preads.
    engram_pool: ?*engram.ReadPool = null,
    engram_ahead_used: u64 = 0,
    /// Prefill chunks that left state only (`extendState`).
    state_only_used: u64 = 0,
    /// A one-row decode hands its logits back unevaluated when the caller asks (`ForwardCtx.lazy_logits`); off, the
    /// head is waited on as every other pass's is (the tests' oracle).
    lazy_head: bool = true,
    /// The next pass's caller evaluates a value computed from its logits at once, so `finishPass` need not wait for them
    /// (a one-row decode, a DSpark verify).
    defer_head: bool = false,
    /// Passes whose logits `finishPass` handed back unevaluated.
    heads_deferred: u64 = 0,
    /// A decode forward queues layer 0 behind the computation of its token before the host reads it (`extendLazy`);
    /// off, the token is read first (the tests' oracle).
    lazy_start: bool = true,
    /// `ownBegin`s open on this model, and whether the engine's scope was open before the first of them.
    own_depth: u32 = 0,
    own_side: mlx.engine.Makers = .{ .was = false },
    /// Decode forwards that queued layer 0 ahead of their token.
    lazy_starts: u64 = 0,
    /// Host time the forwards waited on Engram rows, and the decode forwards since the last report.
    engram_wait_ns: u64 = 0,
    engram_forwards: u64 = 0,
    /// Keys per pass of the streamed index top-k; a test lowers it to stream a tiny context.
    index_stream_tile: usize = INDEX_STREAM_TILE,
    /// Tests: false keeps the compressed and index rows in the activation dtype, the packed form's reference.
    pack_kv: bool = true,
    /// Tests: each layer completes on the GPU before the next is built, the decode schedule's reference.
    sync_layers: bool = false,
    /// Prefill layers allowed in flight: a layer is submitted, not waited on, and the host waits only for the oldest of
    /// more than `pipe_depth`. 0 waits on every layer (the tests' reference).
    pipe_depth: usize = cfg_mod.prefill_pipe_depth,
    pipe: Inflight = .{},
    /// TEMPORARY A/B: a decode-width STQ layer queues its routed chain from the stream's cache map before the host
    /// reads its picks (`Experts.Spec`); off, it waits for them.
    route_spec: bool = true,
    /// A decode block's attention launches its first row apart from the rest (`DecodeArgs.apart`): set by the warm.
    attn_apart: bool = false,
    /// Layers ahead whose picks a layer's router input predicts for the expert prefetch (`Experts.Hook.prefetch`), for a
    /// forward of 2 or more rows (a one-row step pays more for the prediction than it saves); 0 turns it off. Each row
    /// asks for its `prefetch_m` best uncached of its `prefetch_n` ranked.
    prefetch_lead_rows: u8 = 0,
    prefetch_n: u8 = 12,
    prefetch_m: u8 = 1,
    /// Layers a pass may rebuild, plus a third of the layers built so far, before it stops queueing: a cold pool misses
    /// on most layers, and each miss costs the successor's work twice.
    route_spec_rebuilds: u32 = 3,
    /// CED: the decoder's first layer (`Config.cedSplit`); null where the layout has none (and in tests, the full
    /// forward a CED prefill's encoder state is checked against).
    ced_split: ?usize = null,
    /// Diagnostic (`SUSHI_DSV41_PREFILL_PROFILE`): a wide chunk evaluates after every stage and logs where its time went.
    profile: ?*Profile = null,
    /// Fixed Cooler blocks for logits, input ids, and the empty-slot placeholder (zero pool asks in forwards/captures).
    logits_fixed: [2]?A = .{ null, null },
    logits_turn: u1 = 0,
    pick_fixed: [2]?A = .{ null, null },
    pick_turn: u1 = 0,
    logits_rows: c_int = cfg_mod.ring_slack,
    ids_fixed: ?A = null,
    placeholder: ?A = null,
    pass_fixed: ?*store_mod.PassFixed = null,
    plans: ?*@import("dsv41_plan.zig").Plans = null,
    recorded: ?*@import("dsv41_plan.zig").Plans = null,
    /// Transient batching/indexing state alive only during `init` (null once `init` returns).
    init_batch: ?*InitBatch = null,
    /// Tensor-parallel head sharding and greedy argmax/logprobs state.
    skip_head: bool = false,
    vocab_lo: u32 = 0,
    vocab_hi: u32 = 0,
    head_plan: ?tp.SlicePlan = null,
    greedy_head: bool = false,
    use_suppress: bool = false,
    want_logprobs: bool = false,
    suppress_slice: ?A = null,
    suppress_src: ?*anyopaque = null,
    prefill_int8: bool = false,

    const InitBatch = struct {
        const max_count: usize = 256;
        const max_bytes: u64 = 64 << 20;

        pending: std.ArrayList(A) = .empty,
        pending_bytes: u64 = 0,
        owned_idx: std.AutoHashMapUnmanaged(usize, usize) = .empty,
        pending_idx: std.AutoHashMapUnmanaged(usize, usize) = .empty,

        fn deinit(self: *InitBatch, gpa: std.mem.Allocator) void {
            self.pending.deinit(gpa);
            self.owned_idx.deinit(gpa);
            self.pending_idx.deinit(gpa);
        }

        fn flush(self: *InitBatch) !void {
            if (self.pending.items.len == 0) return;
            defer {
                self.pending.clearRetainingCapacity();
                self.pending_idx.clearRetainingCapacity();
                self.pending_bytes = 0;
            }
            try evalAll(self.pending.items);
        }

        fn stage(self: *InitBatch, gpa: std.mem.Allocator, x: A) !void {
            if (x.ctx == null) return;
            const key_ptr = @intFromPtr(x.ctx);
            if (self.pending_idx.contains(key_ptr)) return;
            const bytes: u64 = @as(u64, mlx.mlx_array_size(x)) * mlx.mlx_array_itemsize(x);
            if (self.pending.items.len > 0 and (self.pending.items.len >= max_count or self.pending_bytes +| bytes > max_bytes)) {
                try self.flush();
            }
            try self.pending.ensureUnusedCapacity(gpa, 1);
            try self.pending_idx.ensureUnusedCapacity(gpa, 1);
            const idx = self.pending.items.len;
            self.pending.appendAssumeCapacity(x);
            self.pending_idx.putAssumeCapacityNoClobber(key_ptr, idx);
            self.pending_bytes +|= bytes;
        }

        fn unstage(self: *InitBatch, x: A) void {
            if (x.ctx == null) return;
            const kv = self.pending_idx.fetchRemove(@intFromPtr(x.ctx)) orelse return;
            const idx = kv.value;
            const bytes: u64 = @as(u64, mlx.mlx_array_size(x)) * mlx.mlx_array_itemsize(x);
            self.pending_bytes -|= bytes;
            _ = self.pending.swapRemove(idx);
            if (idx < self.pending.items.len) {
                const moved = self.pending.items[idx];
                if (self.pending_idx.getPtr(@intFromPtr(moved.ctx))) |slot| slot.* = idx;
            }
        }
    };

    pub fn vocabSharded(self: *const Model) bool {
        return self.head_plan != null and self.head_plan.?.headShardActive();
    }

    pub fn localVocab(self: *const Model) usize {
        return @intCast(self.vocab_hi - self.vocab_lo);
    }

    /// What a forward is for: it alone picks the arm the trellis linears launch on (`rowsOf`).
    pub const Forward = enum {
        /// A prefill chunk, or any forward whose rows no later forward has to repeat bit for bit.
        prefill,
        /// One row of decode.
        step,
        /// A round's verify chunk.
        verify,
        /// Requests joined as rows of one decode forward (`extendRows`).
        rows,
    };

    /// A step beside a drafter and a verify row are one token by two roads, so both take the arm whose rows have
    /// their one-row bytes at every width a verify accepts (`Mode.wide`: on a machine with matrix units the rows past
    /// `PROJECT_ROWS_MAX` stay on that arm). With no drafter there are no rounds, and a step keeps the one-row arm
    /// that costs less, unless the load joins requests as rows: a joined row is its request's step by two roads too.
    /// The mode moves the trellis linears only: on a layout that is not `widthExact` the rows still differ by width.
    fn rowsOf(self: *const Model, kind: Forward) exl3.project_rows.Mode {
        return switch (kind) {
            .prefill => .{},
            .step => .{ .exact = (self.dspark != null and self.dspark_exact) or self.serves_rows },
            .verify => .{ .exact = self.dspark_exact, .wide = true },
            .rows => .{ .exact = true, .wide = true, .lm_head_nax = self.rows_lm_head_nax orelse !self.dspark_exact },
        };
    }

    /// The most requests one joined forward takes on this GPU: on a `widthExact` layout, the widest whose rows are their
    /// one-row steps' bits. Reads no runtime cap field so uninitialized-model unit tests remain valid.
    pub fn maxJoinedRows(self: *const Model) usize {
        return @intCast(exl3.project_rows.rowsMax(self.rowsOf(.rows)));
    }

    /// The live joined-row ceiling for this load: `maxJoinedRows()` on resident loads, or `joined_rows_cap` on streamed
    /// loads with partial expert caches.
    pub fn servedJoinedRows(self: *const Model) usize {
        const hw = self.maxJoinedRows();
        return if (self.joined_rows_cap > 0) @min(hw, self.joined_rows_cap) else hw;
    }

    /// The widest verify the trellis arm keeps exact: 16 on a machine with matrix units, 8 without, where the trunk
    /// linears leave the multi-row arm past `PROJECT_ROWS_MAX` for the sorted GEMM and its other sum order. Its rows
    /// are their one-row step's bits on a `widthExact` layout only.
    pub fn exactVerifyRows(self: *const Model) usize {
        return @intCast(exl3.project_rows.rowsMax(self.rowsOf(.verify)));
    }

    /// The model's forwards are `kind`'s from here to `Armed.end`, which puts back what it found. The one writer of
    /// `rows` and `defer_head`.
    pub fn arm(self: *Model, kind: Forward) Armed {
        const was: Armed = .{ .m = self, .rows = self.rows, .defer_head = self.defer_head, .prefill_int8 = self.prefill_int8 };
        self.rows = self.rowsOf(kind);
        self.defer_head = false;
        self.prefill_int8 = (kind == .prefill);
        return was;
    }

    pub const Armed = struct {
        m: *Model,
        rows: exl3.project_rows.Mode,
        defer_head: bool,
        prefill_int8: bool,

        /// The caller takes its verdict from a value built on the logits, whose evaluation waits for the head.
        pub fn lazyHead(self: Armed, on: bool) void {
            self.m.defer_head = on and self.m.lazy_head;
        }

        pub fn end(self: Armed) void {
            self.m.rows = self.rows;
            self.m.defer_head = self.defer_head;
            self.m.prefill_int8 = self.prefill_int8;
        }
    };

    pub const RowsLmHeadNax = struct {
        m: *Model,
        prev: ?bool,

        pub fn end(self: RowsLmHeadNax) void {
            self.m.rows_lm_head_nax = self.prev;
        }
    };

    /// Scoped override of `rowsOf(.rows).lm_head_nax` until `end()`.
    pub fn pushRowsLmHeadNax(self: *Model, v: ?bool) RowsLmHeadNax {
        const saved: RowsLmHeadNax = .{ .m = self, .prev = self.rows_lm_head_nax };
        self.rows_lm_head_nax = v;
        return saved;
    }

    /// A scope over this model's allocator and stream, launching trellis linears in the mode of the pass in flight.
    pub fn scope(self: *const Model) Scope {
        return .{ .a = self.gpa, .s = self.s, .rows = self.rows, .prefill_int8 = self.prefill_int8 };
    }

    /// An STQ layer's structural key at `(li, p0, L)` for `plan.frame` and plan position pruning.
    pub const LayerKey = struct {
        layer: usize,
        rows: usize,
        exact_rows: bool,
        wide_rows: bool,
        first: bool,
        win_full: bool,
        win_edge: bool,
        win_wrap: bool,
        pooled: bool,
        open: bool,
        tail_open: bool,
        closes: usize,
        arm: enum { none, dense, straddle, selected },
        cand_active: bool,
        cand_pad: bool,
        index_nax: bool,
        topk_split: bool,
        packed_scan: bool,
        attn_split: bool,
        attn_straddle: bool,
        has_img: bool,
        has_tail: bool,
        has_verify: bool,
        has_dspark: bool,
        attn_apart: bool,
        route_spec: bool,
    };

    pub fn layerKey(self: *const Model, li: usize, p0: usize, L: usize, has_img: bool, has_tail: bool, has_verify: bool, has_dspark: bool) LayerKey {
        const c = &self.cfg;
        const r = self.layers[li].ratio;
        const w: usize = c.window;
        const ring_cap = w + cfg_mod.ring_slack;
        const nb = if (r > 0) (p0 + L) / r else 0;
        const has_idx = self.layers[li].idx != null;
        const cs = c.cand_source;
        const cand_active = cs >= 0 and blk: {
            const csu: usize = @intCast(cs);
            const r_cs = self.layers[csu].ratio;
            const nb_cs = if (r_cs > 0) (p0 + L) / r_cs else 0;
            break :blk (nb_cs + c.cand_block_size - 1) / @max(c.cand_block_size, 1) > c.cand_blocks;
        };
        const kk = @min(c.index_topk, nb);
        const topk_cols = if (cand_active and cs >= 0 and li > @as(usize, @intCast(cs))) c.cand_blocks * c.cand_block_size else nb;
        const s0 = kernels.attnSplits(w + (if (r > 0) @min(c.index_topk, (p0 + 1) / r) else 0));
        const s_last = kernels.attnSplits(w + (if (r > 0) @min(c.index_topk, (p0 + L) / r) else 0));
        return .{
            .layer = li,
            .rows = L,
            .exact_rows = self.rows.exact,
            .wide_rows = self.rows.wide,
            .first = p0 == 0,
            .win_full = p0 + L > w,
            .win_edge = p0 < w and p0 + L > w,
            .win_wrap = (p0 % ring_cap) + L > ring_cap,
            .pooled = r > 0 and p0 >= r,
            .open = r > 0 and (p0 % r) != 0,
            .tail_open = r > 1 and ((p0 + L) % r) != 0,
            .closes = if (r > 0) (p0 + L) / r - p0 / r else 0,
            .arm = if (r == 0 or nb == 0) .none else if (nb <= c.index_topk) .dense else if (p0 / r < c.index_topk) .straddle else .selected,
            .cand_active = cand_active,
            .cand_pad = cs >= 0 and li == @as(usize, @intCast(cs)) and cand_active and c.cand_block_size > 1 and (nb % c.cand_block_size) != 0,
            .index_nax = has_idx and nb > 0 and self.index_nax and self.qat_on and (L > 1 or nb >= self.index_nax_keys),
            .topk_split = has_idx and nb > 0 and kernels.topkSplits(@intCast(L), @intCast(topk_cols), @intCast(kk)) > 1,
            .packed_scan = has_idx and nb > 0 and self.layers[li].comp == null and nb <= self.index_stream_tile,
            .attn_split = s0 > 1,
            .attn_straddle = s0 != s_last or (self.attn_apart and r > 0 and nb > 0 and L > 1),
            .has_img = has_img,
            .has_tail = has_tail,
            .has_verify = has_verify,
            .has_dspark = has_dspark,
            .attn_apart = self.attn_apart,
            .route_spec = self.route_spec,
        };
    }

    pub fn deinit(self: *Model) void {
        drainQuietly(self, null);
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
                r.seat = null;
                r.model = null;
            }
        }
        self.gpa.free(self.seats);
        self.seats = &.{};
        self.dropAhead();
        if (self.engram_pool) |pool| pool.destroy();
        for (self.engrams) |*e| closeEngram(e);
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
        for (self.owned.items) |x| _ = mlx.mlx_array_free(x);
        self.owned.deinit(self.gpa);
        self.gpa.free(self.layers);
        self.gpa.destroy(self);
    }

    fn activePassFixed(self: *const Model) ?*store_mod.PassFixed {
        if (plan_api.session.mode == .wide) return null;
        return self.pass_fixed;
    }

    pub fn makeLogitsBlocks(self: *Model) !void {
        self.freeLogitsBlocks();
        const owned = mlx.engine.widePhase();
        defer owned.end();
        try fixed_ring.ensureShapeSlice(&self.logits_fixed, &.{ self.logits_rows, @intCast(self.cfg.vocab) }, .float32, stateStream(self));
        try fixed_ring.ensureShapeSlice(&self.pick_fixed, &.{1}, .uint32, stateStream(self));
        self.logits_turn = 0;
        self.pick_turn = 0;
    }

    pub fn freeLogitsBlocks(self: *Model) void {
        fixed_ring.freeSlice(&self.logits_fixed);
        fixed_ring.freeSlice(&self.pick_fixed);
    }

    pub fn makeRequestLogits(self: *Model, r: *Request) !void {
        const owned = mlx.engine.widePhase();
        defer owned.end();
        try fixed_ring.ensureShapeSlice(&r.logits_fixed, &.{ self.logits_rows, @intCast(self.cfg.vocab) }, .float32, stateStream(self));
        try fixed_ring.ensureShapeSlice(&r.pick_fixed, &.{1}, .uint32, stateStream(self));
    }

    pub fn prepareSuppressSlice(self: *Model, suppress_mask: A) !bool {
        if (!self.vocabSharded() or suppress_mask.ctx == null) return false;
        if (self.suppress_src != suppress_mask.ctx or self.suppress_slice == null) {
            const mask_bools = mlx.mlx_array_data_bool(suppress_mask) orelse blk: {
                if (mlx.engine.isOurs(suppress_mask)) {
                    const h = mlx.engine.enter(stateStream(self));
                    defer h.end();
                    try mlx.check(mlx.mlx_array_eval(suppress_mask));
                } else {
                    try mlx.check(mlx.mlx_array_eval(suppress_mask));
                }
                break :blk mlx.mlx_array_data_bool(suppress_mask) orelse return false;
            };
            const mask_bytes: [*]const u8 = @ptrCast(mask_bools);
            const n = self.localVocab();
            if (mlx.mlx_array_size(suppress_mask) < self.vocab_hi) return false;
            if (self.suppress_slice) |old| {
                _ = mlx.mlx_array_free(old);
                self.suppress_slice = null;
            }
            const owned = mlx.engine.widePhase();
            defer owned.end();
            const arr = (try mlx_pages.ringBuffer(&.{@intCast(n)}, .uint8, stateStream(self))).array;
            errdefer _ = mlx.mlx_array_free(arr);
            const dst = try mlx.engine.hostWritable(arr);
            @memcpy(dst[0..n], mask_bytes[self.vocab_lo..self.vocab_hi]);
            self.suppress_slice = arr;
            self.suppress_src = suppress_mask.ctx;
        }
        return self.suppress_slice != null;
    }

    pub const ids_rows: c_int = @import("../bills.zig").PREFILL_CHUNK_LADDER[0];

    pub fn makeIdsBlock(self: *Model) !void {
        if (self.ids_fixed == null) {
            const owned = mlx.engine.widePhase();
            defer owned.end();
            try fixed_ring.ensureShape(&self.ids_fixed, &.{ 1, ids_rows }, .uint32, stateStream(self));
        }
    }

    pub fn makePassFixed(self: *Model, reach: usize) !void {
        self.freePassFixed();
        const has_spec = self.cfg.expert_dec != null and switch (self.experts) {
            .hook => |hk| hk.spec != null,
            .resident => false,
        };
        const engram_cols = if (self.hash) |*hs| hs.cols() else 0;
        const pf = try self.gpa.create(store_mod.PassFixed);
        errdefer self.gpa.destroy(pf);
        pf.* = try store_mod.PassFixed.init(&self.cfg, self.act, self.dspark != null, has_spec, self.hash != null, engram_cols, self.serves_rows, reach, stateStream(self));
        self.pass_fixed = pf;
    }

    pub fn freePassFixed(self: *Model) void {
        if (self.pass_fixed) |pf| {
            pf.deinit();
            self.gpa.destroy(pf);
            self.pass_fixed = null;
        }
    }

    pub fn idsInput(self: *Model, ids: []const i32) !A {
        if (ids.len > ids_rows) return error.Dsv41IdsPastBlock;
        const dst = self.ids_fixed orelse return error.Dsv41IdsBlockMissing;
        const host = std.mem.bytesAsSlice(u32, try mlx.engine.hostWritable(dst));
        for (host[0..ids.len], ids) |*d, v| d.* = @bitCast(v);
        var view = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_slice(&view, dst, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, @intCast(ids.len) }, 2, &[_]c_int{ 1, 1 }, 2, stateStream(self)));
        return view;
    }

    pub fn ensurePlaceholder(self: *Model) !A {
        if (self.placeholder) |p| return p;
        const owned = mlx.engine.widePhase();
        defer owned.end();
        const made = (try mlx_pages.ringBuffer(&.{1}, .uint8, stateStream(self))).array;
        self.placeholder = made;
        return made;
    }

    fn dropAhead(self: *Model) void {
        if (self.engram_ahead) |pf| pf.finish();
        self.engram_ahead = null;
    }

    fn own(self: *Model, x: A) !A {
        errdefer _ = mlx.mlx_array_free(x);
        if (self.init_batch) |b| try b.owned_idx.ensureUnusedCapacity(self.gpa, 1);
        try self.owned.append(self.gpa, x);
        if (self.init_batch) |b| {
            if (x.ctx != null) b.owned_idx.putAssumeCapacity(@intFromPtr(x.ctx), self.owned.items.len - 1);
        }
        return x;
    }

    /// Stages `x` into `init_batch` for chunked `mlx_eval`, or evaluates immediately outside `init`.
    fn stageEval(self: *Model, x: A) !void {
        if (self.init_batch) |b| return b.stage(self.gpa, x);
        try mlx.check(mlx.mlx_array_eval(x));
    }

    /// The result `o` of the op whose status is `rc`, owned by the model; freed when the op failed.
    fn res(self: *Model, rc: c_int, o: *const A) !A {
        mlx.check(rc) catch |e| {
            _ = mlx.mlx_array_free(o.*);
            return e;
        };
        return self.own(o.*);
    }

    /// `x` cast to `dt` and staged for eval, owned by the model. Same-dtype tensors share their handle with zero copy;
    /// a bf16 tensor widened to f32 is built in an owned region.
    fn ownCast(self: *Model, x: A, dt: mlx.mlx_dtype) !A {
        if (mlx.mlx_array_dtype(x) == dt and (!self.on_engine or mlx.engine.isOurs(x))) {
            var made = mlx.mlx_array_new();
            const o = try self.res(mlx.mlx_array_set(&made, x), &made);
            if (!self.on_engine) try self.stageEval(o);
            return o;
        }
        if (dt == .float32) if (try owned_mod.widenF32(x)) |wide| {
            self.built.widened += mlx.mlx_array_size(wide) * 4;
            return self.own(wide);
        };
        var made = mlx.mlx_array_new();
        const o = try self.res(mlx.mlx_astype(&made, x, dt, self.s), &made);
        try self.stageEval(o);
        return o;
    }

    /// The view `x[start..stop]`, staged for eval and owned by the model.
    fn ownSlice(self: *Model, x: A, start: []const c_int, stop: []const c_int) !A {
        var ones: [4]c_int = @splat(1);
        var made = mlx.mlx_array_new();
        const o = try self.res(mlx.mlx_slice(&made, x, start.ptr, start.len, stop.ptr, stop.len, &ones, start.len, self.s), &made);
        try self.stageEval(o);
        return o;
    }

    /// Whether this model's forwards (decode, DSpark rounds and prefill chunks of every width) run on the engine of our
    /// own (`src/tensor`), not on MLX: the side its load decided (`cooler_side`), for its whole life.
    pub fn onEngine(self: *const Model) bool {
        return self.on_engine;
    }

    /// Whether a row has one arm at every width: no linear runs an MLX quantized product (an mxfp8 trunk linear, an
    /// mxfp4 expert bank), whose plan follows the row count. An STQ pack whose trunk and experts are trellis banks is.
    pub fn widthExact(self: *const Model) bool {
        if (self.cfg.expert_dec == null) return false;
        const mlxQuant = struct {
            fn of(l: Lin) bool {
                return l.stq == null and l.s.ctx != null;
            }
        }.of;
        if (mlxQuant(self.head)) return false;
        for (self.layers) |ly| {
            for ([_]Lin{ ly.wq_a, ly.wq_b, ly.wkv, ly.wo_a, ly.wo_b, ly.shared[0], ly.shared[1], ly.shared[2] }) |l| if (mlxQuant(l)) return false;
            if (ly.comp) |cw| if (mlxQuant(cw.wkv) or (cw.wgate != null and mlxQuant(cw.wgate.?))) return false;
            if (ly.idx) |iw| if (mlxQuant(iw.wq_b) or mlxQuant(iw.weights_proj) or (iw.wk != null and mlxQuant(iw.wk.?))) return false;
        }
        for (self.engrams) |e| if (mlxQuant(e.wkv)) return false;
        if (self.dspark) |ds| if (mlxQuant(ds.main_proj)) return false;
        return true;
    }

    /// Frees `x`, an array the model owns, ahead of `deinit`.
    fn disown(self: *Model, x: A) void {
        if (x.ctx == null) return;
        if (self.init_batch) |b| {
            b.unstage(x);
            if (b.owned_idx.fetchRemove(@intFromPtr(x.ctx))) |kv| {
                const i = kv.value;
                _ = mlx.mlx_array_free(self.owned.swapRemove(i));
                if (i < self.owned.items.len) {
                    const moved = self.owned.items[i];
                    if (moved.ctx != null) if (b.owned_idx.getPtr(@intFromPtr(moved.ctx))) |slot| {
                        slot.* = i;
                    };
                }
                return;
            }
        }
        for (self.owned.items, 0..) |a, i| if (a.ctx == x.ctx) {
            _ = mlx.mlx_array_free(self.owned.swapRemove(i));
            return;
        };
    }

    fn ownReshape(self: *Model, x: A, shape: []const c_int) !A {
        var made = mlx.mlx_array_new();
        const o = try self.res(mlx.mlx_reshape(&made, x, shape.ptr, shape.len, self.s), &made);
        try self.stageEval(o);
        return o;
    }

    fn isKvSource(self: *const Model, l: usize) bool {
        return self.cfg.isKvSource(l);
    }
    fn isIndexSource(self: *const Model, l: usize) bool {
        return self.cfg.isIndexSource(l);
    }
    fn ratio(self: *const Model, l: usize) usize {
        return self.cfg.ratios[l];
    }
    fn ropeFor(self: *const Model, li: usize) *const Rope {
        return if (self.ratio(li) > 0) &self.rope_yarn else &self.rope_plain;
    }
    /// A token's Engram id. The image id takes no part in an n-gram wherever it stands, with a row behind it or as a
    /// plain token: a restored prefix rebuilds this history from the ids alone.
    fn compressedId(self: *const Model, t: u32) u32 {
        if (self.cfg.image_token_id != 0 and t == self.cfg.image_token_id) return engram.Hash.DEAD;
        return if (t < self.token_map.len) self.token_map[t] else 0;
    }
};

const NameBuf = [192]u8;

fn key(buf: *NameBuf, comptime fmt: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch error.NameTooLong;
}

/// `<pfx>.<id>.<tail>`: a backbone layer (`layers`) or a DSpark stage (`mtp`).
fn lkey(buf: *NameBuf, pfx: []const u8, id: usize, comptime tail: []const u8) ![]const u8 {
    return key(buf, "{s}.{d}." ++ tail, .{ pfx, id });
}

fn getW(w: *const model_mod.Weights, name: []const u8) !A {
    return w.get(name) orelse {
        log.err("deepseek_v41: missing weight {s}\n", .{name});
        return error.MissingWeight;
    };
}

/// `<base>.weight` as a `Lin`: the release's fp8 + 32x32 block scale becomes mxfp8, a dense one is
/// cast to `dense` (null keeps its dtype).
fn loadLin(m: *Model, w: *model_mod.Weights, base: []const u8, dense: ?mlx.mlx_dtype) !Lin {
    if (try loadStq(m, w, base)) |q| return .{ .w = none, .stq = q };
    var b1: NameBuf = undefined;
    var b2: NameBuf = undefined;
    const wname = try key(&b1, "{s}.weight", .{base});
    const sname = try key(&b2, "{s}.scale", .{base});
    const wt = try getW(w, wname);
    defer {
        source.drop(w, wname);
        source.drop(w, sname);
    }
    if (w.get(sname)) |scales| {
        if (mlx.mlx_array_dtype(wt) != .uint8 or mlx.mlx_array_ndim(wt) != 2 or mlx.mlx_array_dtype(scales) != .uint8) {
            log.err("deepseek_v41: {s} is not an fp8 weight with an e8m0 scale\n", .{base});
            return error.Dsv41WeightLayout;
        }
        const out = dim(wt, 0);
        const inp = dim(wt, 1);
        if (inp % 32 != 0 or dim(scales, 0) != (out + 31) / 32 or dim(scales, 1) != inp / 32) {
            log.err("deepseek_v41: {s} scale grid {d}x{d} does not tile a {d}x{d} weight by 32\n", .{ base, dim(scales, 0), dim(scales, 1), out, inp });
            return error.Dsv41WeightLayout;
        }
        var made = mlx.mlx_array_new();
        const codes = try m.res(mlx.mlx_view(&made, wt, .uint32, m.s), &made);
        // A scale is a weight: built on the host, never an op's result in the pool a forward is capped by.
        if (try owned_mod.repeatRows(scales, out)) |host_rows| {
            const rows = try m.own(host_rows);
            try m.stageEval(codes);
            return .{ .w = codes, .s = rows };
        }
        var rep = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rep);
        try mlx.check(mlx.mlx_repeat_axis(&rep, scales, 32, 0, m.s));
        var sliced = mlx.mlx_array_new();
        const rows = try m.res(mlx.mlx_slice(&sliced, rep, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ ci(out), ci(inp / 32) }, 2, &[_]c_int{ 1, 1 }, 2, m.s), &sliced);
        try m.stageEval(codes);
        try m.stageEval(rows);
        return .{ .w = codes, .s = rows };
    }
    return .{ .w = if (dense) |dt| try m.ownCast(wt, dt) else try m.ownCast(wt, mlx.mlx_array_dtype(wt)) };
}

/// `name` kept in its stored dtype.
fn loadStored(m: *Model, w: *model_mod.Weights, name: []const u8) !A {
    return loadDense(m, w, name, mlx.mlx_array_dtype(try getW(w, name)));
}

/// `embed.weight` dense, or MLX's affine triple with `embed.scales` and `embed.biases` (bits and group from the shapes).
fn loadEmbed(m: *Model, w: *model_mod.Weights) !Embed {
    const scales = w.get("embed.scales") orelse return .{ .w = try loadDense(m, w, "embed.weight", m.act) };
    defer for ([_][]const u8{ "embed.weight", "embed.scales", "embed.biases" }) |n| source.drop(w, n);
    const wt = try getW(w, "embed.weight");
    const biases = try getW(w, "embed.biases");
    const d: usize = m.cfg.dim;
    const groups = dim(scales, 1);
    const words = dim(wt, 1);
    const ok = mlx.mlx_array_dtype(wt) == .uint32 and groups > 0 and d % groups == 0 and (words * 32) % d == 0 and
        dim(wt, 0) == dim(scales, 0) and mlx.mlx_array_size(biases) == mlx.mlx_array_size(scales);
    if (!ok) {
        log.err("deepseek_v41: embed.weight/scales/biases are not an affine triple over dim {d}\n", .{d});
        return error.Dsv41WeightLayout;
    }
    return .{
        .w = try m.ownCast(wt, .uint32),
        .scales = try m.ownCast(scales, m.act),
        .biases = try m.ownCast(biases, m.act),
        .bits = @intCast(words * 32 / d),
        .group = @intCast(d / groups),
    };
}

/// `<base>.{trellis,suh,svh}` as a trellis bank under the pack's `trunk_quant`, or null when the pack stores `<base>`
/// another way. A one-bank weight is stored `[in/16, out/16, n]` with `[in]` and `[out]` scales.
fn loadStq(m: *Model, w: *model_mod.Weights, base: []const u8) !?Stq {
    var bt: NameBuf = undefined;
    var bu: NameBuf = undefined;
    var bv: NameBuf = undefined;
    const tname = try key(&bt, "{s}.trellis", .{base});
    const uname = try key(&bu, "{s}.suh", .{base});
    const vname = try key(&bv, "{s}.svh", .{base});
    const tr = w.get(tname) orelse return null;
    defer for ([_][]const u8{ tname, uname, vname }) |n| source.drop(w, n);
    const dec = m.cfg.trunk_dec orelse {
        log.err("deepseek_v41: {s} is a trellis bank and config.json has no trunk_quant\n", .{base});
        return error.Dsv41WeightLayout;
    };
    const su = try getW(w, uname);
    const sv = try getW(w, vname);
    const one = mlx.mlx_array_ndim(tr) == 3;
    const tsh = mlx.getShape(tr);
    const g: c_int = if (one) 1 else tsh[0];
    const t4 = if (one) [4]c_int{ 1, tsh[0], tsh[1], tsh[2] } else [4]c_int{ tsh[0], tsh[1], tsh[2], tsh[3] };
    const in = t4[1] * 16;
    const out = t4[2] * 16;
    if (mlx.mlx_array_dtype(tr) != .uint16 or (!one and mlx.mlx_array_ndim(tr) != 4) or mlx.mlx_array_dtype(su) != .float16 or
        mlx.mlx_array_dtype(sv) != .float16 or mlx.mlx_array_size(su) != @as(usize, @intCast(g * in)) or mlx.mlx_array_size(sv) != @as(usize, @intCast(g * out)) or
        exl3.format.kFromPackedDim(@intCast(t4[3])) == null)
    {
        log.err("deepseek_v41: {s} is not a trellis bank with f16 scales\n", .{base});
        return error.Dsv41WeightLayout;
    }
    const trellis = try m.ownReshape(tr, &t4);
    return .{ .dec = dec, .geo = if (one) try exl3.linear.Geo.get(trellis, null, .{}) else null, .p = .{
        .trellis = trellis,
        .suh = try m.ownReshape(su, &.{ g, in }),
        .svh = try m.ownReshape(sv, &.{ g, out }),
    } };
}

fn loadDense(m: *Model, w: *model_mod.Weights, name: []const u8, dt: mlx.mlx_dtype) !A {
    const x = try m.ownCast(try getW(w, name), dt);
    source.drop(w, name);
    return x;
}

fn loadHc(m: *Model, w: *model_mod.Weights, pfx: []const u8, id: usize, comptime which: []const u8) !Hc {
    var b: NameBuf = undefined;
    const fn_w = try loadDense(m, w, try lkey(&b, pfx, id, "hc_" ++ which ++ "_fn"), .float32);
    const scale = try loadDense(m, w, try lkey(&b, pfx, id, "hc_" ++ which ++ "_scale"), .float32);
    const base = try loadDense(m, w, try lkey(&b, pfx, id, "hc_" ++ which ++ "_base"), .float32);
    return .{ .fn_w = fn_w, .scale = scale, .base = base };
}

/// The stacked mxfp4 bank of one projection (`w1` gate, `w3` up, `w2` down) over every expert.
fn loadBank(m: *Model, w: *model_mod.Weights, pfx: []const u8, id: usize, comptime proj: []const u8, experts: usize, rows: usize, cols: usize) !Bank {
    var codes = try m.gpa.alloc(A, experts);
    defer m.gpa.free(codes);
    var scales = try m.gpa.alloc(A, experts);
    defer m.gpa.free(scales);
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
        if (mlx.mlx_array_dtype(wt) != .int8 or dim(wt, 0) != rows or dim(wt, 1) * 2 != cols or dim(sc_, 0) != rows or dim(sc_, 1) * 32 != cols) {
            log.err("deepseek_v41: {s} is not a {d}x{d} fp4 expert with an e8m0 scale per 32\n", .{ wname, rows, cols });
            return error.Dsv41WeightLayout;
        }
        codes[e] = mlx.mlx_array_new();
        scales[e] = mlx.mlx_array_new();
        made = e + 1;
        try mlx.check(mlx.mlx_view(&codes[e], wt, .uint32, m.s));
        try mlx.check(mlx.mlx_array_set(&scales[e], sc_));
    }
    var out: Bank = .{ .w = undefined, .s = undefined };
    inline for (.{ .{ "w", codes }, .{ "s", scales } }) |f| {
        // A bank is a weight: on the engine an op would make it in the pool a forward is capped by.
        if (try owned_mod.stack(f[1], .experts)) |stacked| {
            m.built.stacks += mlx.mlx_array_size(stacked) * mlx.mlx_array_itemsize(stacked);
            @field(out, f[0]) = try m.own(stacked);
        } else {
            const vec = mlx.mlx_vector_array_new_data(f[1].ptr, f[1].len);
            defer _ = mlx.mlx_vector_array_free(vec);
            var stacked_o = mlx.mlx_array_new();
            const o = try m.res(mlx.mlx_stack_axis(&stacked_o, vec, 0, m.s), &stacked_o);
            @field(out, f[0]) = o;
            try m.stageEval(o);
        }
    }
    for (0..experts) |e| {
        var b1: NameBuf = undefined;
        var b2: NameBuf = undefined;
        source.drop(w, try key(&b1, "{s}.{d}.ffn.experts.{d}." ++ proj ++ ".weight", .{ pfx, id, e }));
        source.drop(w, try key(&b2, "{s}.{d}.ffn.experts.{d}." ++ proj ++ ".scale", .{ pfx, id, e }));
    }
    return out;
}

/// `bias` `[1, E]` with -inf on the experts `drop` leaves out of layer `layer`: the router picks on score plus bias and
/// weights the picks by the unbiased score, so the kept picks and their weights are the normal path's.
fn maskDropped(m: *Model, bias: A, drop: *const expert_usage.Drop, layer: usize, experts: usize) !A {
    var mask: [expert_usage.max_experts]f32 = undefined;
    for (mask[0..experts], 0..) |*v, e| v.* = if (drop.isDropped(layer, e)) -std.math.inf(f32) else 0;
    const arr = try mlx.newData(&mask, &[_]c_int{ 1, ci(experts) }, .float32);
    defer _ = mlx.mlx_array_free(arr);
    var made = mlx.mlx_array_new();
    const o = try m.res(mlx.mlx_add(&made, bias, arr, m.s), &made);
    try m.stageEval(o);
    return o;
}

/// Layer `li` of `m.layers` from `<pfx>.<id>.*`: backbone layer `id == li` under `layers`, or DSpark stage `id`.
fn loadLayer(m: *Model, w: *model_mod.Weights, pfx: []const u8, id: usize, li: usize) !Layer {
    const c = &m.cfg;
    const act = m.act;
    var b: NameBuf = undefined;
    var base: NameBuf = undefined;
    const og: c_int = ci(c.o_groups);
    const ol: c_int = ci(c.o_lora);
    const r = c.ratios[li];
    const stage = li >= c.layers;
    const experts: usize = if (stage) c.dspark.experts else c.experts;

    var wo_a = try loadLin(m, w, try lkey(&base, pfx, id, "attn.wo_a"), act);
    if (wo_a.stq) |q| {
        if (dim(q.p.trellis, 0) != og or q.outDim() != ol) return error.Dsv41WeightLayout;
    } else {
        wo_a.w = try m.ownReshape(wo_a.w, &.{ og, ol, ci(dim(wo_a.w, 1)) });
        if (wo_a.s.ctx != null) wo_a.s = try m.ownReshape(wo_a.s, &.{ og, ol, ci(dim(wo_a.s, 1)) });
    }

    const sink = try loadDense(m, w, try lkey(&b, pfx, id, "attn.attn_sink"), .float32);
    var ly: Layer = .{
        .attn_norm = try loadDense(m, w, try lkey(&b, pfx, id, "attn_norm.weight"), act),
        .ffn_norm = try loadDense(m, w, try lkey(&b, pfx, id, "ffn_norm.weight"), act),
        .q_norm = try loadDense(m, w, try lkey(&b, pfx, id, "attn.q_norm.weight"), act),
        .kv_norm = try loadDense(m, w, try lkey(&b, pfx, id, "attn.kv_norm.weight"), act),
        .hc_attn = try loadHc(m, w, pfx, id, "attn"),
        .hc_ffn = try loadHc(m, w, pfx, id, "ffn"),
        .wq_a = try loadLin(m, w, try lkey(&base, pfx, id, "attn.wq_a"), act),
        .wq_b = try loadLin(m, w, try lkey(&base, pfx, id, "attn.wq_b"), act),
        .wkv = try loadLin(m, w, try lkey(&base, pfx, id, "attn.wkv"), act),
        .wo_a = wo_a,
        .wo_b = try loadLin(m, w, try lkey(&base, pfx, id, "attn.wo_b"), act),
        .sink = try m.ownReshape(sink, &.{ 1, ci(c.heads), 1 }),
        .ratio = r,
        .comp = null,
        .idx = null,
        .gate_w = try loadStored(m, w, try lkey(&b, pfx, id, "ffn.gate.weight")),
        .gate_bias = undefined,
        .shared = .{
            try loadLin(m, w, try lkey(&base, pfx, id, "ffn.shared_experts.w1"), act),
            try loadLin(m, w, try lkey(&base, pfx, id, "ffn.shared_experts.w3"), act),
            try loadLin(m, w, try lkey(&base, pfx, id, "ffn.shared_experts.w2"), act),
        },
        .top_k = if (stage) c.dspark.top_k else c.top_k,
    };
    ly.gate_bias = try m.ownReshape(try loadDense(m, w, try lkey(&b, pfx, id, "ffn.gate.bias"), .float32), &.{ 1, ci(experts) });
    var vl_name: NameBuf = undefined;
    const vl_key = try lkey(&vl_name, pfx, id, "ffn.gate.bias_vl");
    if (!stage and w.get(vl_key) != null)
        ly.gate_bias_vl = try m.ownReshape(try loadDense(m, w, vl_key, .float32), &.{ 1, ci(experts) });
    if (m.drop) |d| {
        if (!stage) {
            ly.gate_bias = try maskDropped(m, ly.gate_bias, d, li, experts);
            if (ly.gate_bias_vl.ctx != null) ly.gate_bias_vl = try maskDropped(m, ly.gate_bias_vl, d, li, experts);
        }
    }
    if (c.isKvSource(li)) {
        // Pooling runs in f32, weights included (the reference promotes them); a ratio-1 latent is a plain projection.
        const pooled = r > 1;
        ly.comp = .{
            .wkv = try loadLin(m, w, try lkey(&base, pfx, id, "attn.compressor.wkv"), if (pooled) .float32 else act),
            .wgate = if (pooled) try loadLin(m, w, try lkey(&base, pfx, id, "attn.compressor.wgate"), .float32) else null,
            .norm = try loadDense(m, w, try lkey(&b, pfx, id, "attn.compressor.norm.weight"), act),
        };
    }
    if (c.isIndexSource(li)) {
        const owner = c.isKvSource(li);
        ly.idx = .{
            .wq_b = try loadLin(m, w, try lkey(&base, pfx, id, "attn.indexer.wq_b"), act),
            .weights_proj = try loadLin(m, w, try lkey(&base, pfx, id, "attn.indexer.weights_proj"), act),
            .wk = if (owner) try loadLin(m, w, try lkey(&base, pfx, id, "attn.indexer.wk"), act) else null,
            .k_norm = if (owner) try loadDense(m, w, try lkey(&b, pfx, id, "attn.indexer.k_norm.weight"), act) else none,
        };
    }
    var in_lins: [3]*Lin = .{ &ly.wq_a, &ly.wkv, undefined };
    var n_in: usize = 2;
    if (ly.comp) |*cw| if (cw.wgate == null) {
        in_lins[2] = &cw.wkv;
        n_in = 3;
    };
    ly.in_shared = try fuseShared(m, in_lins[0..n_in]);
    if (ly.comp) |*cw| if (cw.wgate) |*g| {
        cw.shared = try fuseShared(m, &.{ &cw.wkv, g });
    };
    if (sharedBank(&ly)) |se| ly.shared_lane = exl3.rate_groups.SharedLane.of(se.bank);
    return ly;
}

/// Stacks STQ linears that read the same rows into one bank and points each at its view of it, so one launch serves
/// them all at decode widths (`exl3.linear.linearShared`) while a wider chunk still runs each alone. Null, with nothing
/// changed, unless every one is a one-bank STQ linear of the same input width, rate and codebook, its width a multiple
/// of 128.
fn fuseShared(m: *Model, lins: []const *Lin) !?exl3.linear.Shared {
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
            m.built.stacks += mlx.mlx_array_size(stacked) * mlx.mlx_array_itemsize(stacked);
            cat[k] = try m.own(stacked);
            continue;
        }
        const v = mlx.mlx_vector_array_new_data(&parts[k], lins.len);
        defer _ = mlx.mlx_vector_array_free(v);
        var made = mlx.mlx_array_new();
        cat[k] = try m.res(mlx.mlx_concatenate_axis(&made, v, @as(c_int, if (k == 0) 2 else if (k == 1) 0 else 1), m.s), &made);
        try m.stageEval(cat[k]);
    }
    const in = t0[1] * 16;
    for (lins, 0..) |l, i| {
        const c0 = cols[i];
        const c1 = cols[i + 1];
        const q = &l.stq.?;
        const old = [3]A{ q.p.trellis, q.p.suh, q.p.svh };
        q.p.trellis = try m.ownSlice(cat[0], &.{ 0, 0, @divExact(c0, 16), 0 }, &.{ 1, t0[1], @divExact(c1, 16), t0[3] });
        q.p.suh = try m.ownSlice(cat[1], &.{ @intCast(i), 0 }, &.{ @intCast(i + 1), in });
        q.p.svh = try m.ownSlice(cat[2], &.{ 0, c0 }, &.{ 1, c1 });
        for (old) |a| m.disown(a);
    }
    return .{ .p = .{ .trellis = cat[0], .suh = cat[1], .svh = cat[2] }, .cols = cols, .count = lins.len };
}

/// `x` through the stacked bank `sh`: `outs[s]` is linear s's `[rows, width]` in x's dtype, owned by `sc`.
fn sharedApply(sc: *Scope, sh: exl3.linear.Shared, dec: exl3.format.Decode, x: A, outs: []A) !void {
    try exl3.linear.linearSharedWith(sc.s, x, sh, dec, outs, .{ .rows = sc.rows });
    for (outs) |o| _ = try sc.keep(o);
}

/// Builds the model from `weights` (the resident tensors, `source.loadResident`); `dir_path` holds the
/// Engram tables. The weight map is emptied of every tensor the model takes.
pub fn init(gpa: std.mem.Allocator, cfg: Config, weights: *model_mod.Weights, dir_path: []const u8, s: S, opts: Opts) !*Model {
    const m = try gpa.create(Model);
    m.* = .{
        .gpa = gpa,
        .s = s,
        .cfg = cfg,
        .on_engine = opts.on_engine,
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
    var batch: Model.InitBatch = .{};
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
    m.embed = try loadEmbed(m, weights);
    m.head = if (try loadStq(m, weights, "head")) |q| .{ .w = none, .stq = q } else .{ .w = try loadDense(m, weights, "head.weight", .float32) };
    m.norm = try loadDense(m, weights, "norm.weight", m.act);
    const expected_head = if (m.vocabSharded()) m.localVocab() else c.vocab;
    if (m.embed.vocab() != c.vocab or m.head.outDim() != expected_head) {
        log.err("deepseek_v41: embed/head have {d} / {d} rows, expected {d} / {d}\n", .{ m.embed.vocab(), m.head.outDim(), c.vocab, expected_head });
        return error.Dsv41WeightLayout;
    }
    var freqs: [256]f32 = undefined;
    const half = c.rope_dim / 2;
    qat_mod.invFreqs(freqs[0..half], c.rope_dim, 0, c.rope_theta, 1, c.beta_fast, c.beta_slow);
    m.rope_plain.freqs = try m.own(try mlx.newData(&freqs, &[_]c_int{ci(half)}, .float32));
    qat_mod.invFreqs(freqs[0..half], c.rope_dim, c.yarn_orig, c.compress_rope_theta, c.yarn_factor, c.beta_fast, c.beta_slow);
    m.rope_yarn.freqs = try m.own(try mlx.newData(&freqs, &[_]c_int{ci(half)}, .float32));

    m.layers = try gpa.alloc(Layer, c.layers);
    @memset(m.layers, std.mem.zeroes(Layer));
    for (0..c.layers) |li| m.layers[li] = try loadLayer(m, weights, "layers", li, li);
    m.drop = null;
    if (opts.experts) {
        const banks = try gpa.alloc(BankSet, c.layers);
        m.experts = .{ .resident = banks };
        for (banks, 0..) |*bs, li| {
            bs.gate = try loadBank(m, weights, "layers", li, "w1", c.experts, c.moe_inter, c.dim);
            bs.up = try loadBank(m, weights, "layers", li, "w3", c.experts, c.moe_inter, c.dim);
            bs.down = try loadBank(m, weights, "layers", li, "w2", c.experts, c.dim, c.moe_inter);
        }
    }
    if (opts.dspark) try initDspark(m, weights);
    if (c.engram.n > 0) try initEngram(m, weights, dir_path);
    try batch.flush();
    if (mlx.streamIsGpu(s)) try kernels.probeHc(gpa, s, c.hc_mult, c.dim, c.hc_iters);
    if (mlx.streamIsGpu(s)) try kernels.probeTopk(s);
    setWideArms(m);
    m.ced_split = c.cedSplit();
    if (opts.on_engine) _ = try m.ensurePlaceholder();
    return m;
}

/// Where the load's weight arrays live: sushi's owned regions or MLX's allocator. Evaluates them.
pub fn memoryAudit(m: *const Model) !owned_mod.Audit {
    var arrays: std.ArrayList(A) = .empty;
    defer arrays.deinit(m.gpa);
    try weightArrays(m, &arrays);
    return owned_mod.audit(m.gpa, arrays.items);
}

/// Every array the load made or took: the weights, none of a request's state.
fn weightArrays(m: *const Model, out: *std.ArrayList(A)) !void {
    try out.appendSlice(m.gpa, m.owned.items);
    if (m.dspark) |ds| for (ds.stq) |rb| try out.appendSlice(m.gpa, rb.storage()[0..9]);
}

pub fn logMemory(m: *const Model) void {
    const gb = struct {
        fn of(b: u64) f64 {
            return @as(f64, @floatFromInt(b)) / 1e9;
        }
    }.of;
    const a = memoryAudit(m) catch |e| return log.warn("[dsv41-mem] audit failed: {s}\n", .{@errorName(e)});
    log.info("[dsv41-mem] owned {d:.2} GB in {d} regions (built here: DSpark storage {d:.2}, f32 widenings {d:.2}, shared stacks {d:.2}), MLX-owned weights {d:.2} GB in {d} arrays ({d} of 1 MiB or more), in the engine's pool {d:.4} GB in {d} arrays, refused {d}\n", .{
        gb(model_mod.owned_bytes.load(.monotonic)), model_mod.ownedRegionCount(), gb(m.built.ragged), gb(m.built.widened),                        gb(m.built.stacks),
        gb(a.mlx_bytes),                            a.mlx_arrays,                 a.mlx_large,        gb(a.pool_bytes),
        a.pool_arrays,                              model_mod.refused_imports.load(.monotonic),
    });
}

/// Loads and casts `name` to `dt` as a caller-owned temporary handle (not added to `m.owned`), dropping `name` from `w`.
/// Never widens into a sushi-owned region (the temporary is only used to compute a derived tensor and then freed).
fn tempCast(m: *Model, w: *model_mod.Weights, name: []const u8, dt: mlx.mlx_dtype) !A {
    const x = try getW(w, name);
    defer source.drop(w, name);
    if (mlx.mlx_array_dtype(x) == dt and (!m.on_engine or mlx.engine.isOurs(x))) {
        var made = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(made);
        try mlx.check(mlx.mlx_array_set(&made, x));
        return made;
    }
    var made = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(made);
    try mlx.check(mlx.mlx_astype(&made, x, dt, m.s));
    return made;
}

fn initEngram(m: *Model, w: *model_mod.Weights, dir_path: []const u8) !void {
    const c = &m.cfg;
    const e = c.engram;
    const token_map = try engram.loadTokenMap(m.gpa, dir_path, c.vocab, e.compressed_vocab);
    errdefer m.gpa.free(token_map);
    if (e.pad_id >= token_map.len) return error.EngramTokenMap;
    const hash = try engram.Hash.init(e, token_map[e.pad_id]);
    const engram_pool = engram.ReadPool.create(m.gpa) catch null;
    errdefer if (engram_pool) |pool| pool.destroy();
    const engrams = try m.gpa.alloc(EngramLayer, e.n);
    errdefer m.gpa.free(engrams);
    var opened: usize = 0;
    errdefer for (engrams[0..opened]) |*t| closeEngram(t);
    var temps: std.ArrayList(A) = .empty;
    defer {
        for (temps.items) |t| _ = mlx.mlx_array_free(t);
        temps.deinit(m.gpa);
    }
    var b: NameBuf = undefined;
    var base: NameBuf = undefined;
    for (0..e.n) |i| {
        const l = e.layers[i];
        const wkv = try loadLin(m, w, try key(&base, "layers.{d}.engram.wkv", .{l}), m.act);
        // Only the product is kept; keep temporary f32 casts alive until the batch evaluates `prod` so MLX never
        // donates a sushi-owned source buffer into `prod`, without touching `m.owned`.
        try temps.ensureUnusedCapacity(m.gpa, 2);
        const qw = try tempCast(m, w, try key(&b, "layers.{d}.engram.q_weight", .{l}), .float32);
        temps.appendAssumeCapacity(qw);
        const kw = try tempCast(m, w, try key(&b, "layers.{d}.engram.k_weight", .{l}), .float32);
        temps.appendAssumeCapacity(kw);
        var made = mlx.mlx_array_new();
        const prod = try m.res(mlx.mlx_multiply(&made, qw, kw, m.s), &made);
        try m.stageEval(prod);
        var table = try engram.openTable(m.gpa, dir_path, l, e.rows[i], e.head_dim);
        errdefer table.close();
        const rows = @min(engram.cache_rows, e.rows[i]);
        if (engram.RowCache.bytesFor(rows, e.head_dim, e.head_dim / 32) > 0) table.cache = try engram.RowCache.create(m.gpa, rows, e.head_dim, e.head_dim / 32);
        table.pool = engram_pool;
        engrams[i] = .{ .layer = l, .wkv = wkv, .qk = prod, .table = table };
        opened = i + 1;
    }
    // Flush staged evals while `temps` still hold `qw`/`kw` alive so MLX allocates `e.qk` fresh rather than donating.
    if (m.init_batch) |batch| try batch.flush();
    m.token_map = token_map;
    m.hash = hash;
    m.engram_pool = engram_pool;
    m.engrams = engrams;
}

fn closeEngram(e: *EngramLayer) void {
    if (e.table.cache) |c| c.destroy();
    e.table.close();
}

/// Where a request's state is made, copied and viewed: the engine's stream on a load whose forwards run there.
pub fn stateStream(m: *const Model) S {
    return if (m.onEngine()) mlx.engine.stream() else m.s;
}

/// The last id a made state took (inference thread).
var state_ids: u64 = 0;

pub fn newState(m: *const Model) !State {
    const c = &m.cfg;
    const layers = try m.gpa.alloc(LState, c.layers);
    var made: usize = 0;
    errdefer {
        for (layers[0..made]) |*l| l.deinit();
        m.gpa.free(layers);
    }
    // With DSpark on, the rings hold the rows of a verify chunk beyond the window, so a rejected row never
    // overwrites a row a later query still reads.
    const slack: usize = if (m.dspark != null) cfg_mod.ring_slack else 0;
    // The rings are made where the forwards write them: a ring of MLX's would be copied or written in place by the
    // engine's first step, by whether MLX had finished making it.
    const s = stateStream(m);
    const owned = mlx.engine.widePhase();
    defer owned.end();
    for (layers, 0..) |*l, li| {
        l.* = .{ .win = try Ring.init(c.window + slack, c.head_dim, m.act, s) };
        made += 1;
        // With the round trips on, the rows are FP4 values and are kept in that format.
        const packed_kv = m.qat_on and m.pack_kv;
        if (m.isKvSource(li)) l.comp = .{ .width = c.head_dim, .dtype = m.act, .pack = if (packed_kv) .{ .mode = .fp4_e4m3, .group = 16 } else null };
        if (c.isOwner(li)) l.idx_k = .{ .width = c.index_head_dim, .dtype = m.act, .pack = if (packed_kv) .{ .mode = .fp4_ue8m0, .group = 32 } else null };
    }
    var ds: []Ring = &.{};
    var rings: usize = 0;
    errdefer {
        for (ds[0..rings]) |*r| r.deinit();
        m.gpa.free(ds);
    }
    if (m.dspark != null) {
        ds = try m.gpa.alloc(Ring, c.n_mtp);
        for (ds) |*r| {
            r.* = try Ring.init(c.window, c.head_dim, m.act, s);
            rings += 1;
        }
    }
    state_ids += 1;
    return .{ .gpa = m.gpa, .id = state_ids, .layers = layers, .ds = ds };
}

// ── hyper-connections ────────────────────────────────────────────────────

/// Collapse the hc copies `[L, hc, D]` with `pre` `[L, hc]`, in f32.
pub fn hcCollapse(sc: *Scope, x: A, pre: A) !A {
    const y = try sc.matmul(try sc.expand(pre, 1), try sc.astype(x, .float32)); // [L, 1, D]
    return sc.astype(try sc.reshape(y, &.{ ci(dim(x, 0)), ci(dim(x, 2)) }), mlx.mlx_array_dtype(x));
}

/// `hcExpandOps` as one kernel where this GPU's f32 matmul is the one the kernel reproduces, else the chain.
fn hcExpand(sc: *Scope, m: *const Model, x: A, y: A, post: A, comb: A) !A {
    if (fusedOn(sc, m) and kernels.hcExpandServes(x)) return kernels.hcExpandFused(sc, x, y, post, comb);
    return hcExpandOps(sc, x, y, post, comb);
}

/// `out[k] = post[k] * y + sum_j comb[j, k] * x[j]` — the new stream.
pub fn hcExpandOps(sc: *Scope, x: A, y: A, post: A, comb: A) !A {
    const xf = try sc.astype(x, .float32);
    const branch = try sc.mul(try sc.expand(post, 2), try sc.expand(try sc.astype(y, .float32), 1));
    const resid = try sc.matmul(try sc.transpose(comb, &.{ 0, 2, 1 }), xf);
    return sc.astype(try sc.add(branch, resid), mlx.mlx_array_dtype(x));
}

/// The pre / post / comb coefficients of the stream `x`, from one projection of its flattened,
/// rms-normalized copies.
fn hcMixes(sc: *Scope, m: *const Model, x: A, hc: *const Hc) !qat_mod.Split {
    const L = dim(x, 0);
    const flat = try sc.reshape(try sc.astype(x, .float32), &.{ ci(L), ci(dim(x, 1) * dim(x, 2)) });
    const rs = try sc.op1(mlx.mlx_rsqrt, try sc.add(try sc.mean(try sc.op1(mlx.mlx_square, flat), -1, true), try sc.f(m.cfg.eps)));
    const mixes = try sc.mul(try sc.matmul(flat, try sc.t2(hc.fn_w)), rs);
    return qat_mod.hcSplit(sc, mixes, hc.scale, hc.base, m.cfg.hc_iters, m.cfg.hc_eps);
}

// ── attention ────────────────────────────────────────────────────────────

pub fn posArray(sc: *Scope, first: usize, n: usize, step: usize) !A {
    return indexArray(sc, .{ .lens = false, .first = first, .n = n, .step = step });
}

/// What `indexArray` builds: `[n]` int32 positions `first + i * step`, or with `lens` the `[n, 1]` group counts
/// `(first + i + 1) / step` a query at position `first + i` sees at ratio `step`.
const IndexKey = struct { lens: bool, first: usize, n: usize, step: usize };

/// Index arrays built since start-up, one per host buffer and `mlx_array_new_data`.
pub var index_arrays_built: std.atomic.Value(usize) = .init(0);

fn indexArray(sc: *Scope, spec: IndexKey) !A {
    _ = index_arrays_built.fetchAdd(1, .monotonic);
    const host = try sc.a.alloc(i32, spec.n);
    defer sc.a.free(host);
    for (host, 0..) |*v, i| v.* = @intCast(if (spec.lens) (spec.first + i + 1) / spec.step else spec.first + i * spec.step);
    const shape: []const c_int = if (spec.lens) &.{ ci(spec.n), 1 } else &.{ci(spec.n)};
    return sc.ints(host, shape);
}

fn tapInput(m: *const Model, layer: usize, kind: TapKind, x: A) !void {
    if (m.tap) |t| try t.input(t.ctx, layer, kind, x);
}

fn qatIf(sc: *Scope, m: *const Model, x: A, mode: qat_mod.Qat, group: usize) !A {
    return if (m.qat_on) qat_mod.qat(sc, x, mode, group) else x;
}

/// The tail of `x` rotated at `pos` (`inverse` turns it back) and, with the QAT round trips on, `qat`'s round trip,
/// in `x`'s dtype or `out_dt`: one kernel, or the op chain.
fn ropeQ(sc: *Scope, m: *const Model, x: A, freqs: A, pos: A, inverse: bool, qat: kernels.RopeQat, out_dt: ?mlx.mlx_dtype) !A {
    const rd = m.cfg.rope_dim;
    if (fusedOn(sc, m)) return kernels.ropeTail(sc, x, freqs, pos, rd, inverse, if (m.qat_on) qat else .none, out_dt);
    const r = try qat_mod.rotate(sc, x, freqs, pos, rd, inverse);
    const q = switch (qat) {
        .none => r,
        .fp8_ue8m0 => try qatIf(sc, m, r, .fp8_ue8m0, 32),
        .fp4_ue8m0 => try qatIf(sc, m, r, .fp4_ue8m0, 32),
        .fp4_e4m3 => try qatIf(sc, m, r, .fp4_e4m3, 16),
    };
    return if (out_dt) |dt| sc.astype(q, dt) else q;
}

/// Whether the f32 kernel sums `l` over the rows `x`: a dense weight at decode width.
fn denseNarrow(fused: bool, l: *const Lin, x: A) bool {
    return fused and l.stq == null and l.s.ctx == null and dim(x, 0) <= NARROW_ROWS and kernels.denseF32xFits(dim(l.w, 0), dim(l.w, 1));
}

/// `x` (f32) through `l`: a dense weight at decode width is summed in f32 by the kernel, as the reference does after
/// widening it; MLX's f32 matmul carries noise of its own.
fn denseLin(sc: *Scope, m: *const Model, l: *const Lin, x: A) !A {
    if (denseNarrow(fusedOn(sc, m), l, x)) return kernels.denseF32x(sc, x, l.w);
    return l.apply(sc, x);
}

/// The indexer's head weights of the rows `x`, in x's dtype. At decode width the kernel sums them: MLX's matmul runs
/// one row on another kernel than several, so a row would not keep its bytes across widths.
fn indexWeights(sc: *Scope, fused: bool, l: *const Lin, x: A) !A {
    if (denseNarrow(fused, l, x)) return kernels.denseF32x(sc, x, l.w);
    return l.apply(sc, x);
}

/// A KV source's compressor: pools each completed group of `ratio` tokens into one latent (a softmax
/// gate in f32 above ratio 1), publishes index keys from the latent before rope when this layer owns
/// them, then ropes the latent at its group's first position and stores it fp4-simulated.
/// `kv_in`: a ratio-1 compressor's projection of `x` when the stacked attention bank made it, else none.
/// `pre_proj`: a ratio>1 compressor's `{ kv, gate }` projections already computed across joined rows, else null.
fn compress(sc: *Scope, m: *const Model, st: *State, li: usize, x: A, p0: usize, kv_in: A, sh: *Shared, pre_proj: ?[2]A) !void {
    const c = &m.cfg;
    const ly = &m.layers[li];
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
                try sharedApply(sc, cw.shared.?, cw.wkv.stq.?.dec, xf, &proj)
            else
                proj = .{ try denseLin(sc, m, &cw.wkv, xf), try denseLin(sc, m, &cw.wgate.?, xf) };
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
        if (m.onEngine()) {
            // Save verify snapshots into `st.verify_pend_*` BEFORE mutating `ls.pend_*` so a mid-layer error never
            // wipes `ls.pend_*` while `v.pend_kv[li]` is still unset.
            if (st.verify) |*v| {
                if (v.pend_kv[li].ctx != null) _ = mlx.mlx_array_free(v.pend_kv[li]);
                if (v.pend_gate[li].ctx != null) _ = mlx.mlx_array_free(v.pend_gate[li]);
                v.pend_kv[li] = none;
                v.pend_gate[li] = none;
                try store_mod.writeFixed(&st.verify_pend_kv[li], kv, &.{ ci(r - 1 + cfg_mod.ring_slack), ci(hd) }, sc.s);
                try store_mod.writeFixed(&st.verify_pend_gate[li], gate, &.{ ci(r - 1 + cfg_mod.ring_slack), ci(hd) }, sc.s);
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
        } else {
            // A wide forward copies its pending rows out: a slice would keep its whole projections in use until the next
            // forward. A narrow one's projections are a few rows, and a decode step makes no copy.
            const wide = rows > cfg_mod.verify_rows;
            const new_kv = if (full == total) none else if (wide) try store_mod.ownedRows(tail[0], total - full, sc.s) else sc.out(tail[0]);
            const new_gate = if (full == total) none else if (wide) store_mod.ownedRows(tail[1], total - full, sc.s) catch |e| {
                _ = mlx.mlx_array_free(new_kv);
                return e;
            } else sc.out(tail[1]);
            if (st.verify) |*v| {
                if (v.pend_kv[li].ctx != null) _ = mlx.mlx_array_free(v.pend_kv[li]);
                if (v.pend_gate[li].ctx != null) _ = mlx.mlx_array_free(v.pend_gate[li]);
                v.pend_kv[li] = sc.out(kv);
                v.pend_gate[li] = sc.out(gate);
            }
            if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
            if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
            ls.pend_kv = new_kv;
            ls.pend_gate = new_gate;
        }
        if (groups == 0) return;
        g0 = (p0 - pend_rows) / r;
        const kg = try sc.reshape(try sc.slice(kv, 0, 0, full), &.{ ci(groups), ci(r), ci(hd) });
        const gg = try sc.reshape(try sc.slice(gate, 0, 0, full), &.{ ci(groups), ci(r), ci(hd) });
        const pooled = try sc.sum(try sc.mul(kg, try sc.softmax(gg, 1)), 1, false);
        latent = try sc.rms(try sc.astype(pooled, m.act), cw.norm, c.eps);
    }
    const pos = try sh.pos(sc, g0 * r, groups, r);
    const rope = m.rope_yarn.freqs;
    if (ly.idx) |*iw| if (iw.wk) |*wk| {
        try tapInput(m, li, .index_latent, latent);
        var k = try sc.rms(try wk.apply(sc, latent), iw.k_norm, c.eps);
        k = try ropeQ(sc, m, k, rope, pos, false, .fp4_ue8m0, null);
        try ls.idx_k.?.append(sc, k);
    };
    const rot = try ropeQ(sc, m, latent, rope, pos, false, .fp4_e4m3, null);
    try ls.comp.?.append(sc, rot);
    sh.clearUnpackedAll();
}

/// The `k` largest of each row of `x` as int32 indices: ascending with ties to the lower index on the kernel, else
/// unordered.
pub fn topkRows(sc: *Scope, m: *const Model, x: A, k: usize) !A {
    if (fusedOn(sc, m) and mlx.mlx_array_ndim(x) == 2) return kernels.topkIndices(sc, try sc.astype(x, .float32), k);
    return sc.astype(try sc.topkIdx(x, k), .int32);
}

/// Level one of the two-level top-k: the `kb` highest-scoring blocks of `bs` index groups per query
/// (`scores` `[L, nb]`, unreachable groups -inf; `lens` `[L, 1]` int32 the groups each query sees),
/// the block holding the query's newest group pinned. A bool mask over `nb`, or none when every
/// block is kept.
pub fn candidateBlocks(sc: *Scope, m: *const Model, li: usize, scores: A, lens: A, bs: usize, kb: usize) !A {
    if ((dim(scores, 1) + bs - 1) / bs <= kb) return none;
    const pinned = tp.on() and fusedOn(sc, m) and m.trace == null;
    const blocks = if (pinned) try kernels.blockMaxPin(sc, scores, lens, bs) else try blockMax(sc, scores, bs);
    return candidateMask(sc, m, li, blocks, lens, bs, kb, pinned);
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
pub fn candidateBlockIds(sc: *Scope, m: *const Model, li: usize, scores: A, lens: A, bs: usize, kb: usize) !A {
    if ((dim(scores, 1) + bs - 1) / bs <= kb) return none;
    const pinned = tp.on() and fusedOn(sc, m) and m.trace == null;
    const blocks = if (pinned) try kernels.blockMaxPin(sc, scores, lens, bs) else try blockMax(sc, scores, bs);
    const p = try candidatePicks(sc, m, li, blocks, lens, bs, kb, pinned);
    return sc.where(p.reach, p.chosen, try sc.i(-1));
}

fn candidateBlockIdsKnownReach(sc: *Scope, m: *const Model, scores: A, lens: A, bs: usize, kb: usize) !A {
    if ((dim(scores, 1) + bs - 1) / bs <= kb) return none;
    const blocks = try kernels.blockMaxPin(sc, scores, lens, bs);
    return topkRows(sc, m, blocks, kb);
}

/// `candidateBlocks` from the block maxima `blocks_in` `[L, n_blocks]`, more than `kb` of them.
fn candidateMask(sc: *Scope, m: *const Model, li: usize, blocks_in: A, lens: A, bs: usize, kb: usize, pinned: bool) !A {
    const p = try candidatePicks(sc, m, li, blocks_in, lens, bs, kb, pinned);
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_put_along_axis(&o, try sc.zeros(&.{ ci(dim(blocks_in, 0)), ci(dim(blocks_in, 1)) }, .bool_), p.chosen, p.reach, -1, sc.s), &o);
}

const CandPicks = struct { chosen: A, reach: A };

/// The `kb` blocks of the maxima `blocks_in` `[L, n_blocks]` a query keeps (the one holding its newest group pinned), and
/// which of them it reaches.
fn candidatePicks(sc: *Scope, m: *const Model, li: usize, blocks_in: A, lens: A, bs: usize, kb: usize, pinned: bool) !CandPicks {
    const n_blocks = dim(blocks_in, 1);
    const ninf = try sc.f(-std.math.inf(f32));
    var blocks = blocks_in;
    if (!pinned) {
        const last = try sc.op1(mlx.mlx_floor, try sc.div(try sc.astype(try sc.sub(lens, try sc.i(1)), .float32), try sc.f(@floatFromInt(bs))));
        const bidx = try sc.astype(try sc.reshape(try sc.arange(0, n_blocks), &.{ 1, ci(n_blocks) }), .float32);
        blocks = try sc.where(try sc.op2(mlx.mlx_equal, bidx, last), try sc.f(std.math.inf(f32)), blocks);
    }
    const chosen = try topkRows(sc, m, blocks, kb);
    if (m.trace) |t| {
        try t.put("cand_scores_{d}", .{li}, blocks);
        try t.put("cand_idx_{d}", .{li}, chosen);
    }
    return .{ .chosen = chosen, .reach = try sc.op2(mlx.mlx_greater, try sc.takeAlong(blocks, chosen, -1), ninf) };
}

/// The indexer's scores `[Ls, nb]` of `q` (f32 `[Ls, ih, ihd]`) against `keys`: sum over heads of the weight (the
/// projection `w` times `wscale`) times relu(q . k), -inf past the groups a query sees. A kernel for a few rows, the
/// matrix kernel for a wide block, else the op chain over key tiles.
pub fn indexScores(sc: *Scope, m: *const Model, q: A, keys: A, w: A, wscale: f32, p0: usize, r: usize) !A {
    const Ls = dim(q, 0);
    const nb = dim(keys, 0);
    const ih = dim(q, 1);
    const ihd = dim(q, 2);
    if (fusedOn(sc, m) and nb > 0) {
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
    return indexStreamMode(sc, rows, nb, q, w, wscale, p0, r, k, tile, mask, bs, kb, lens, false);
}

fn indexStreamMode(sc: *Scope, rows: *const Rows, nb: usize, q: A, w: A, wscale: f32, p0: usize, r: usize, k: usize, tile: usize, mask: A, bs: usize, kb: usize, lens: A, ids_only: bool) !Streamed {
    std.debug.assert(tile % kernels.indexKeyTile(rows.dtype) == 0 and (bs == 0 or tile % bs == 0));
    const n_blocks = if (bs > 0) (nb + bs - 1) / bs else 0;
    const q_cast = try sc.astype(q, rows.dtype);
    var picks = Running{};
    defer picks.free();
    var blocks = Running{};
    defer blocks.free();
    var t0: usize = 0;
    while (t0 < nb) : (t0 += tile) {
        const t1 = @min(nb, t0 + tile);
        var ts = sc.child();
        defer ts.deinit();
        var scores = try kernels.indexScoresTile(&ts, q_cast, try rows.rowsIn(&ts, t0, t1), w, wscale, p0, r, t0);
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
        if (mlx.engine.isStream(sc.s)) try submitAll(ev) else try evalAll(ev);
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

/// The top-`index_topk` compressed groups each of a span's queries keeps (`[Ls, k]` int32, -1 = none),
/// scored against the latest index-key owner's keys. The candidate source also publishes its pinned
/// blocks in `cand`; later index sources score only inside them.
fn indexer(sc: *Scope, m: *const Model, st: *State, li: usize, x: A, qr: A, p0: usize, cand: *A, sh: *Shared, pre: ?PreIdx) !A {
    const c = &m.cfg;
    const Ls = dim(x, 0);
    const r: usize = m.ratio(li);
    const nb = (p0 + Ls) / r;
    const ih = c.index_heads;
    const ihd = c.index_head_dim;
    const iw = &m.layers[li].idx.?;
    const owner = c.latest(li, Config.isOwner);
    const rows = &st.layers[owner].idx_k.?;
    const q = if (pre) |p| p.q else blk: {
        const pos = try sh.pos(sc, p0, Ls, 1);
        break :blk try ropeQ(sc, m, try sc.reshape(try iw.wq_b.apply(sc, qr), &.{ ci(Ls), ci(ih), ci(ihd) }), m.rope_yarn.freqs, pos, false, .fp4_ue8m0, .float32);
    };
    const wscale = 1.0 / @sqrt(@as(f32, @floatFromInt(ihd))) / @sqrt(@as(f32, @floatFromInt(ih)));
    const wts = if (pre) |p| p.wts else try indexWeights(sc, fusedOn(sc, m), &iw.weights_proj, x);
    const lens = try sh.lens(sc, p0, Ls, r);
    const ninf = try sc.f(-std.math.inf(f32));
    const kk = @min(c.index_topk, nb);

    const cs = c.cand_source;
    const is_source = cs >= 0 and li == @as(usize, @intCast(cs));
    const masked = cs >= 0 and li > @as(usize, @intCast(cs)) and cand.ctx != null;
    const bs = if (cs >= 0) c.cand_block_size else 0;
    var idx: A = undefined;
    // The scan's top-k launch gives the picks already masked to each query's groups.
    var below = none;
    if (masked and mlx.mlx_array_dtype(cand.*) == .int32 and rows.pack != null) {
        const pk = rows.pack.?;
        const keys = try sc.slice(rows.buf.array, 0, 0, nb);
        const key_scales = try sc.slice(rows.sbuf.array, 0, 0, nb);
        const scores = if (indexNaxOn(m, pk, q, nb, true))
            try kernels.indexScoresGatherNax(sc, q, keys, key_scales, wts, wscale, p0, r, pk.mode, pk.group, cand.*, bs)
        else
            try kernels.indexScoresGather(sc, q, keys, key_scales, wts, wscale, p0, r, pk.mode, pk.group, cand.*, bs);
        idx = try kernels.candidateKeys(sc, try topkRows(sc, m, scores, kk), cand.*, bs);
    } else if (streamsIndex(sc, m, Ls, nb)) {
        _ = index_streams.fetchAdd(1, .monotonic);
        const kb = if (is_source and (nb + bs - 1) / bs > c.cand_blocks) c.cand_blocks else 0;
        const ids_only = kb > 0 and rows.pack != null and m.trace == null and (c.cand_blocks -| 1) * bs >= c.index_topk and nb > 2 * kb * bs and indexNaxOn(m, rows.pack.?, q, nb, true);
        const got = try indexStreamMode(sc, rows, nb, q, wts, wscale, p0, r, kk, m.index_stream_tile, if (masked) cand.* else none, bs, kb, lens, ids_only);
        if (is_source) {
            if (cand.ctx != null) _ = mlx.mlx_array_free(cand.*);
            cand.* = if (kb > 0) sc.out(got.cand) else none;
        }
        idx = got.idx;
    } else {
        const packed_scan = rows.pack != null and narrowIndex(sc, m, Ls, nb);
        var scores = if (packed_scan) blk: { // [Ls, nb]
            const pk = rows.pack.?;
            const keys = try sc.slice(rows.buf.array, 0, 0, nb);
            const key_scales = try sc.slice(rows.sbuf.array, 0, 0, nb);
            break :blk if (indexNaxOn(m, pk, q, nb, false))
                try kernels.indexScoresPackedNax(sc, q, keys, key_scales, wts, wscale, p0, r, pk.mode, pk.group)
            else
                try kernels.indexScoresPacked(sc, q, keys, key_scales, wts, wscale, p0, r, pk.mode, pk.group);
        } else
            try indexScores(sc, m, q, try rows.rows(sc, nb), wts, wscale, p0, r);
        if (is_source) {
            // A decode block's later layers score only the picked blocks' keys, so they get the ids; the picks are the
            // masked whole scan's while the blocks hold more reachable keys than a query keeps.
            const picks = if (packed_scan and m.trace == null and (c.cand_blocks -| 1) * bs >= c.index_topk)
                (if (tp.on() and (p0 + 1) / r >= c.cand_blocks * bs)
                    try candidateBlockIdsKnownReach(sc, m, scores, lens, bs, c.cand_blocks)
                else
                    try candidateBlockIds(sc, m, li, scores, lens, bs, c.cand_blocks))
            else
                try candidateBlocks(sc, m, li, scores, lens, bs, c.cand_blocks);
            if (cand.ctx != null) {
                _ = mlx.mlx_array_free(cand.*);
                cand.* = none;
            }
            if (picks.ctx != null) {
                cand.* = if (m.activePassFixed()) |pf| if (Ls <= NARROW_ROWS and sh.cand.len == 1 and pf.cand_i32[sh.slot] != null) blk: {
                    const dt = mlx.mlx_array_dtype(picks);
                    const cap = if (dt == .int32) pf.cand_i32_cap else pf.cand_bool_cap;
                    const buf = if (dt == .int32) &pf.cand_i32[sh.slot] else &pf.cand_bool[sh.slot];
                    break :blk try store_mod.storeFixed(buf, picks, cap, sc.s);
                } else sc.out(picks) else sc.out(picks);
            }
        } else if (masked) {
            var o = mlx.mlx_array_new();
            const rep = try sc.res(mlx.mlx_repeat_axis(&o, cand.*, ci(bs), -1, sc.s), &o);
            scores = try sc.where(try sc.slice(rep, -1, 0, nb), scores, ninf);
        }
        const ssh = mlx.getShape(scores);
        if (fusedOn(sc, m) and ssh.len == 2 and kernels.topkSplits(@intCast(ssh[0]), @intCast(ssh[1]), kk) == 1)
            below = try kernels.topkIndicesBelow(sc, try sc.astype(scores, .float32), @intCast(ssh[0]), kk, lens)
        else
            idx = try topkRows(sc, m, scores, kk);
        if (m.trace) |t| try t.put("index_scores_{d}", .{li}, scores);
    }
    const need_lt = if (below.ctx != null) false else if (!tp.on()) true else !((p0 + 1) / r >= kk and (!masked or (bs > 0 and c.cand_blocks > 0 and (p0 + 1) / r >= c.cand_blocks * bs and (c.cand_blocks -| 1) * bs + 1 >= kk)));
    const picked = if (!need_lt) (if (below.ctx != null) below else idx) else try sc.where(try sc.lt(idx, lens), idx, try sc.i(-1));
    if (m.trace) |t| try t.put("index_idx_{d}", .{li}, picked);
    return picked;
}

/// Whether a span's index top-k streams over key tiles: the matrix kernel scores it (so a tile scores the bits of
/// the whole list's columns), the keys outnumber one tile, and no trace wants the whole scores.
fn streamsIndex(sc: *const Scope, m: *const Model, Ls: usize, nb: usize) bool {
    const c = &m.cfg;
    return fusedOn(sc, m) and m.trace == null and !narrowIndex(sc, m, Ls, nb) and nb > m.index_stream_tile and kernels.indexTileFits(c.index_heads, c.index_head_dim, nb);
}

/// Whether a packed scan of `q` (f32 `[Ls, ih, ihd]`, FP4-rounded where QAT is on) runs on the matrix units.
fn indexNaxOn(m: *const Model, pk: Rows.Pack, q: A, nb: usize, gather: bool) bool {
    const rows = dim(q, 0);
    // The extra launch for q does not pay back on one row of a short scan, or on a tiny gather.
    const big = if (gather) rows >= 3 else rows > 1 or nb >= m.index_nax_keys;
    return big and m.index_nax and m.qat_on and kernels.indexNaxFits(pk.mode, pk.group, dim(q, 1), dim(q, 2));
}

/// Whether `indexScores` runs the scalar kernel (a few rows), which reads packed keys as they are.
fn narrowIndex(sc: *const Scope, m: *const Model, Ls: usize, nb: usize) bool {
    return fusedOn(sc, m) and nb > 0 and Ls <= NARROW_ROWS and m.cfg.index_heads * m.cfg.index_head_dim <= 8192;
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

/// What a chunk's layers hand down, per span: the selected compressed groups and the candidate blocks.
const Shared = struct {
    topk: []A,
    /// The compression ratio of the indexer that made each `topk`.
    topk_ratio: []u8,
    cand: []A,
    /// Per-span cached unpacked compressed picks for the latest `(src, clen, topk)`, reused across
    /// non-owner layers sharing the same KV source and indexer top-k.
    urows: []A,
    uids: []A,
    usrc: []usize,
    uclen: []usize,
    /// A CED replay's first position: the decoder has no window rows before it, and its compressor already ran.
    floor: ?usize = null,
    /// `[L]` bool, the chunk's rows inside an image span (none for text): borrowed from the pass.
    img: A = none,
    /// The layer being built queues its routed chain from the cache map, and the record it leaves for `settleRecord`.
    spec_on: bool = false,
    spec: ?Unresolved = null,
    /// The positions and group counts the layers of the pass have in common.
    index_keys: [8]IndexKey = undefined,
    index_arrays: [8]A = @splat(none),
    index_len: usize = 0,
    slot: u8 = 0,

    /// `indexArray` once per distinct `spec` in the pass; the array is the pass's, not the scope's.
    fn index(self: *Shared, sc: *Scope, spec: IndexKey) !A {
        if (plan_api.planned()) return indexArray(sc, spec);
        for (self.index_keys[0..self.index_len], self.index_arrays[0..self.index_len]) |k, a| {
            if (std.meta.eql(k, spec)) return a;
        }
        const made = try indexArray(sc, spec);
        if (self.index_len < self.index_arrays.len) {
            self.index_keys[self.index_len] = spec;
            self.index_arrays[self.index_len] = sc.out(made);
            self.index_len += 1;
        }
        return made;
    }

    fn pos(self: *Shared, sc: *Scope, first: usize, n: usize, step: usize) !A {
        return self.index(sc, .{ .lens = false, .first = first, .n = n, .step = step });
    }

    fn lens(self: *Shared, sc: *Scope, first: usize, n: usize, ratio: usize) !A {
        return self.index(sc, .{ .lens = true, .first = first, .n = n, .step = ratio });
    }

    fn clearUnpacked(self: *Shared, si: usize) void {
        if (self.urows[si].ctx != null) {
            _ = mlx.mlx_array_free(self.urows[si]);
            self.urows[si] = none;
        }
        if (self.uids[si].ctx != null) {
            _ = mlx.mlx_array_free(self.uids[si]);
            self.uids[si] = none;
        }
        self.usrc[si] = std.math.maxInt(usize);
        self.uclen[si] = 0;
    }

    fn clearUnpackedAll(self: *Shared) void {
        for (0..self.urows.len) |si| self.clearUnpacked(si);
    }

    fn setUnpacked(self: *Shared, si: usize, src: usize, clen: usize, rows: A, ids: A) void {
        self.clearUnpacked(si);
        self.urows[si] = rows;
        self.uids[si] = ids;
        self.usrc[si] = src;
        self.uclen[si] = clen;
    }

    fn init(gpa: std.mem.Allocator, spans: usize) !Shared {
        const t = try gpa.alloc(A, spans);
        errdefer gpa.free(t);
        const cd = try gpa.alloc(A, spans);
        errdefer gpa.free(cd);
        const tr = try gpa.alloc(u8, spans);
        errdefer gpa.free(tr);
        const ur = try gpa.alloc(A, spans);
        errdefer gpa.free(ur);
        const ui = try gpa.alloc(A, spans);
        errdefer gpa.free(ui);
        const us = try gpa.alloc(usize, spans);
        errdefer gpa.free(us);
        const uc = try gpa.alloc(usize, spans);
        @memset(t, none);
        @memset(cd, none);
        @memset(tr, 0);
        @memset(ur, none);
        @memset(ui, none);
        @memset(us, std.math.maxInt(usize));
        @memset(uc, 0);
        return .{ .topk = t, .topk_ratio = tr, .cand = cd, .urows = ur, .uids = ui, .usrc = us, .uclen = uc };
    }

    fn deinit(self: *Shared, gpa: std.mem.Allocator) void {
        if (self.spec) |*u| u.deinit();
        for (self.index_arrays[0..self.index_len]) |a| _ = mlx.mlx_array_free(a);
        for (self.topk) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        for (self.cand) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        for (self.urows) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        for (self.uids) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        gpa.free(self.topk);
        gpa.free(self.topk_ratio);
        gpa.free(self.cand);
        gpa.free(self.urows);
        gpa.free(self.uids);
        gpa.free(self.usrc);
        gpa.free(self.uclen);
    }
};

/// `comp_rows`: the picked rows as values, `topk` indexing them. `store`, with `raw`: the compressed store itself, with
/// `topk` the ids into it. `ratio`: the compression ratio the picks were made at.
pub const Picks = struct {
    comp_rows: A = none,
    topk: A = none,
    store: ?*const Rows = null,
    ratio: usize = 0,

    fn any(self: Picks) bool {
        return self.comp_rows.ctx != null or self.store != null;
    }
};

/// The compressed rows span `si` (chunk rows [a, b)) attends to and the groups it picked: the indexer's top-k
/// when this layer owns one, else the one a layer above handed down (`sh`). `raw`: a packed store is handed over
/// as it is, for the kernel that decodes the picks itself.
fn compressedPicks(sc: *Scope, m: *const Model, st: *State, li: usize, h: A, qr: A, p0: usize, a: usize, b: usize, sh: *Shared, si: usize, raw: bool, pre_idx: ?PreIdx) !Picks {
    const c = &m.cfg;
    const ly = &m.layers[li];
    const r = ly.ratio;
    if (r == 0) return .{};
    const clen = (p0 + b) / r;
    if (ly.idx != null and clen > 0) {
        const sp = try indexer(sc, m, st, li, try sc.slice(h, 0, a, b), try sc.slice(qr, 0, a, b), p0 + a, &sh.cand[si], sh, pre_idx);
        if (sh.topk[si].ctx != null) {
            _ = mlx.mlx_array_free(sh.topk[si]);
            sh.topk[si] = none;
        }
        sh.topk[si] = if (m.activePassFixed()) |pf| if (si == 0 and b - a <= NARROW_ROWS and pf.topk[sh.slot] != null)
            try store_mod.storeFixed(&pf.topk[sh.slot], sp, pf.topk_cap, sc.s)
        else
            sc.out(sp) else sc.out(sp);
        sh.topk_ratio[si] = ly.ratio;
        sh.clearUnpacked(si);
    }
    if (clen == 0 or sh.topk[si].ctx == null) return .{};
    const src = c.latest(li, Config.isKvSource);
    const comp = &st.layers[src].comp.?;
    const cache_unpacked = b - a <= NARROW_ROWS and (m.activePassFixed() == null or sh.slot == 0 or b - a == 1);
    var picks: Picks = if (comp.pack == null)
        .{ .topk = sh.topk[si], .comp_rows = try comp.rows(sc, clen) }
    else if (raw)
        .{ .topk = sh.topk[si], .store = comp }
    else if (cache_unpacked and sh.usrc[si] == src and sh.uclen[si] == clen and sh.urows[si].ctx != null)
        .{ .topk = sh.uids[si], .comp_rows = sh.urows[si] }
    else blk: {
        const p = try packedPicks(sc, comp, sh.topk[si], false);
        if (cache_unpacked) {
            sh.clearUnpacked(si);
            if (m.activePassFixed()) |pf| if (si == 0 and pf.urows[sh.slot] != null and pf.uids[sh.slot] != null) {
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

/// The picks `topk` of the packed store `comp`: handed over as they are when `raw`, else unpacked, and then the ids
/// index the unpacked rows in order.
pub fn packedPicks(sc: *Scope, comp: *const Rows, topk: A, raw: bool) !Picks {
    if (raw) return .{ .topk = topk, .store = comp };
    const pk = comp.pack.?;
    const u = try qat_mod.unpackPicks(sc, comp.buf.array, comp.sbuf.array, try sc.astype(topk, .int32), pk.mode, pk.group, comp.dtype);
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
fn windowRow(sc: *Scope, m: *const Model, ly: *const Layer, proj: A, rope: A, pos: A) !A {
    const c = &m.cfg;
    if (fusedOn(sc, m) and kernels.kvRowFits(c.head_dim)) return kernels.kvRow(sc, proj, ly.kv_norm, rope, pos, c.rope_dim, c.eps, m.qat_on);
    return ropeQ(sc, m, try sc.rms(proj, ly.kv_norm, c.eps), rope, pos, false, .fp8_ue8m0, null);
}

/// What a block lends its attention to fold the hyper-connection work around it: the stage's mixes `z`, which a launch
/// splits beside its own work (`out` is set where one did), and the stream `x`, which the output projection's finish
/// then expands (`expanded` is set, and the attention returns the new stream `[L, hc, dim]` in place of its output).
const RideSplit = struct { z: A, out: *?qat_mod.Split, x: A, expanded: *bool };

/// The expand an output projection's finish is asked for; `done` where one served it.
const ExpandReq = struct { e: exl3.project_rows.Expand, done: bool = false };

/// The attention sublayer over a chunk: `h` the normed input `[L, dim]` at positions [p0, p0 + L).
fn attention(sc: *Scope, m: *const Model, st: *State, li: usize, h: A, p0: usize, sh: *Shared, span: usize, ride: ?RideSplit) !A {
    const c = &m.cfg;
    const ly = &m.layers[li];
    const ls = &st.layers[li];
    const L = dim(h, 0);
    const hd = c.head_dim;
    const H = c.heads;
    const rd = c.rope_dim;
    const rope = m.ropeFor(li).freqs;
    const pos = try sh.pos(sc, p0, L, 1);

    const fus = fusedOn(sc, m);
    const pf = prof(m, L);
    if (decodeAttnFits(sc, m, st, li, L) and pf == null and m.tap == null) {
        if (try attentionDecodeFused(sc, m, st, li, h, p0, sh, pos, rope, ride)) |y| return y;
    }
    const in = try attnQuery(sc, m, ly, h, @intCast(exl3.project_rows.rowsMax(sc.rows)));
    if (pf) |p| try p.mark(.attn_in, &in);
    const qr = in[0];
    try tapInput(m, li, .q_lora, qr);
    const q_flat = try ly.wq_b.apply(sc, qr);
    if (decodeAttnFits(sc, m, st, li, L)) {
        const dh = try decodeHeads(sc, m, st, li, h, L, in, q_flat, p0, sh, if (ride) |rs| rs.z else null, .{});
        return decodeOut(sc, m, li, dh, ride);
    }
    const joint = fus and pf == null and kernels.kvRowFits(hd) and mlx.mlx_array_dtype(q_flat) == mlx.mlx_array_dtype(in[1]);
    const window = c.window;
    const ip_q = joint and rd > 0 and try kernels.ropeTailInPlace(sc, q_flat, rope, pos, L, H, hd, rd);
    const q_proj = try sc.reshape(q_flat, &.{ ci(L), ci(H), ci(hd) });
    const rk: ?kernels.QKv = if (joint and !ip_q) try kernels.ropeKv(sc, q_proj, in[1], ly.kv_norm, rope, pos, rd, c.eps, m.qat_on) else null;
    const q = if (ip_q) q_proj else if (rk) |r| r.q else try ropeQ(sc, m, q_proj, rope, pos, false, .none, null);
    if (pf) |p| try p.mark(.q, &.{ qr, q });
    const kv = if (ip_q) try kernels.kvRow(sc, in[1], ly.kv_norm, rope, pos, rd, c.eps, m.qat_on) else if (rk) |r| r.kv else try windowRow(sc, m, ly, in[1], rope, pos);
    if (pf) |p| try p.mark(.kv_row, &.{kv});

    if (ly.comp != null and sh.floor == null) try compress(sc, m, st, li, h, p0, in[2], sh, null);
    if (pf) |p| {
        var ev: std.ArrayList(A) = .empty;
        defer ev.deinit(sc.a);
        try appendStateArrays(sc.a, &ev, ls);
        try p.mark(.compress, ev.items);
    }

    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const one_pass = fus and L > NARROW_ROWS and mlx.mlx_array_dtype(q) == .bfloat16 and kernels.attnFusedFits(H, hd);
    // The kernel's store does attnOut's rotation, round trip and layout; the heads are no longer a tensor to trace.
    const fold = one_pass and rd > 0 and m.attn_epilogue and m.trace == null and m.tap == null and kernels.attnEpilogueFits(H, hd, c.o_groups);
    const n_spans = (L + span - 1) / span;
    // Every span's epilogue writes its rows into the first span's buffer, so the grouped projection reads one input
    // and no join copies the spans.
    const write_grouped = fold and n_spans > 1 and mlx.engine.isStream(sc.s);
    const heads = try sc.a.alloc(A, if (write_grouped) 1 else n_spans);
    defer sc.a.free(heads);
    for (0..n_spans) |si| {
        // A span's intermediates (the gathered rows above all) are released once its heads are made, not held
        // to the layer's end.
        var ssc = sc.child();
        defer ssc.deinit();
        const a = si * span;
        const b = @min(L, a + span);
        const Ls = b - a;
        const lo = @max(sh.floor orelse 0, if (p0 + a >= window - 1) p0 + a - (window - 1) else 0);
        const wk = p0 + b - lo;
        var parts: [2]A = undefined;
        var np: usize = 0;
        if (lo < p0) {
            parts[np] = try ls.win.read(&ssc, lo, p0);
            np += 1;
        }
        parts[np] = try ssc.slice(kv, 0, if (lo > p0) lo - p0 else 0, b);
        np += 1;
        const keys_w = try ssc.concat(parts[0..np], 0);
        const raw_wide = one_pass and (if (ly.ratio > 0) st.layers[c.latest(li, Config.isKvSource)].comp.?.dtype == .bfloat16 else false);
        const picks = try compressedPicks(&ssc, m, st, li, h, qr, p0, a, b, sh, si, raw_wide, null);
        if (pf) |p| try p.mark(.indexer, &.{ keys_w, picks.comp_rows, picks.topk });
        const K = if (picks.any()) dim(picks.topk, 1) else 0;
        const epilogue: ?kernels.Epilogue = if (fold) .{
            .freqs = rope,
            .rd = rd,
            .pos0 = p0 + a,
            .qat = m.qat_on,
            .og = c.o_groups,
            .span = if (write_grouped) .{ .into = if (si == 0) none else heads[0], .first = a, .rows = L } else null,
        } else null;
        const head = if (one_pass)
            try fusedHeads(&ssc, ly.sink, try ssc.slice(q, 0, a, b), keys_w, p0 + a - lo, window, picks, scale, m.act, epilogue, m.attn_nax and kernels.attnNaxFits(H, hd))
        else if (m.attn_f16 and fus and (m.act == .bfloat16 or m.act == .float16) and wk + K <= kernels.attn_softmax_max_cols)
            try kernels.attnWide(&ssc, ly.sink, try ssc.slice(q, 0, a, b), keys_w, p0 + a - lo, window, picks.comp_rows, picks.topk, scale, m.act)
        else blk: {
            // Only this fallback reads the band: the fused and wide arms build it in the kernel.
            const kpos = try ssc.add(try ssc.reshape(try ssc.arange(0, wk), &.{ 1, ci(wk) }), try ssc.i(ci(lo)));
            const qpos = try ssc.add(try ssc.reshape(try ssc.arange(0, Ls), &.{ ci(Ls), 1 }), try ssc.i(ci(p0 + a)));
            const band = try ssc.op2(mlx.mlx_logical_and, try ssc.op2(mlx.mlx_less_equal, kpos, qpos), try ssc.op2(mlx.mlx_greater, kpos, try ssc.sub(qpos, try ssc.i(ci(window)))));
            break :blk try attnCore(&ssc, ly.sink, try ssc.slice(q, 0, a, b), keys_w, band, picks.comp_rows, picks.topk, scale, m.act);
        };
        if (!write_grouped or si == 0) heads[si] = try sc.share(head);
        if (L > NARROW_ROWS) try submit(head);
        if (pf) |p| try p.mark(.core, &.{head});
        if (m.trace) |t| if (si == 0) {
            try t.put("sa_q_{d}", .{li}, try ssc.slice(q, 0, a, b));
            try t.put("sa_kv_{d}", .{li}, keys_w);
            try t.put("sa_o_{d}", .{li}, head);
        };
    }
    try ls.win.write(kv, p0, sc.s);

    const out = if (fold)
        try attnOutGrouped(sc, m, li, ly, try sc.concat(heads, 1), null)
    else
        try attnOut(sc, m, li, ly, try ropeQ(sc, m, try sc.concat(heads, 0), rope, pos, true, .none, null), false, null);
    if (pf) |p| try p.mark(.attn_out, &.{ out, ls.win.buf.array });
    return out;
}

/// Whether the decode kernel serves `L` rows of `st` at layer `li`: a decode block's heads read the ring after this step's
/// write, which the kernel's launch makes.
fn decodeAttnFits(sc: *const Scope, m: *const Model, st: *const State, li: usize, L: usize) bool {
    const c = &m.cfg;
    return fusedOn(sc, m) and L <= NARROW_ROWS and c.rope_dim > 0 and kernels.attnDecodeFits(c.head_dim) and st.layers[li].win.cap >= c.window + L - 1;
}

/// What a decode-width attention leaves before its output projection: the heads (`[og, L, in]` when `grouped`, else
/// `[L, H * hd]`), and the hc split its kernel rode.
const DecodeHeads = struct { o: A, grouped: bool, split: ?kernels.HcSplit };

/// Decode-width single-request `attention` with `ropeKvRing` eliminated: `in_shared`'s finish norms `q_lora` AND
/// updates the KV ring in parallel, and `wq_b` tail-rotates `q` in-register before writing.
fn attentionDecodeFused(sc: *Scope, m: *const Model, st: *State, li: usize, h: A, p0: usize, sh: *Shared, pos: A, rope: A, ride: ?RideSplit) !?A {
    const c = &m.cfg;
    const ly = &m.layers[li];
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
    const use_ip = mlx.engine.isStream(sc.s) and mlx.engine.isOurs(ls.win.buf.array);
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
        const core = @import("../tensor/core.zig");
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
        .qat = m.qat_on,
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
    if (ly.comp != null and sh.floor == null) try compress(sc, m, st, li, h, p0, none, sh, null);
    if (!qr_ring.in_place) ls.win.replace(sc.out(next_ring));
    const picks = try compressedPicks(sc, m, st, li, h, qr, p0, 0, L, sh, 0, false, null);
    if (width_probe) |t| {
        try t.put("a_q_{d}", .{li}, q);
        if (picks.topk.ctx != null) try t.put("a_topk_{d}", .{li}, picks.topk);
    }
    var grouped = false;
    var rode_split: ?kernels.HcSplit = null;
    const o = try kernels.attnDecode(sc, .{
        .q = q,
        .ring = ls.win.buf.array,
        .comp = picks.comp_rows,
        .topk = picks.topk,
        .sink = ly.sink,
        .p0 = p0,
        .window = c.window,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
        .freqs = rope,
        .rd = rd,
        .qat_fp8 = m.qat_on,
        .out_dt = m.act,
        .ratio = picks.ratio,
        .mixes = if (ride) |rs| .{ .z = rs.z, .hc = c.hc_mult, .iters = c.hc_iters, .eps = eps } else null,
        .split = &rode_split,
        .apart = m.attn_apart,
        .nax = m.attn_nax,
        .groups = if (m.tap == null and m.trace == null and width_probe == null and c.heads % c.o_groups == 0) c.o_groups else 0,
        .grouped = &grouped,
    });
    if (width_probe) |t| try t.put("a_o_{d}", .{li}, o);
    return try decodeOut(sc, m, li, .{ .o = o, .grouped = grouped, .split = rode_split }, ride);
}

/// Precomputed per-segment slices hoisted across a joined layer in `attentionRowsJoined`.
const PreJoined = struct {
    q_roped: A = none,
    comp_proj: ?[2]A = null,
    comp_done: bool = false,
    idx: ?PreIdx = null,
};

/// The decode branch of `attention` up to its heads, for one request's rows `h` over its state: `in` (`attnQuery`) and
/// `q_flat` (`wq_b`, `[L, H*hd]`, or none when `pre.q_roped` is supplied) are its rows of projections that read no
/// state, so a joined layer makes them once for every request (`attentionRows`); `z` the mixes the kernel rides.
fn decodeHeads(sc: *Scope, m: *const Model, st: *State, li: usize, h: A, L: usize, in: [3]A, q_flat: A, p0: usize, sh: *Shared, z: ?A, pre: PreJoined) !DecodeHeads {
    const c = &m.cfg;
    const ly = &m.layers[li];
    const ls = &st.layers[li];
    const hd = c.head_dim;
    const H = c.heads;
    const rd = c.rope_dim;
    const rope = m.ropeFor(li).freqs;
    const pos = try sh.pos(sc, p0, L, 1);
    const pf = prof(m, L);
    const qr = in[0];
    const joint = fusedOn(sc, m) and pf == null and kernels.kvRowFits(hd) and (pre.q_roped.ctx != null or mlx.mlx_array_dtype(q_flat) == mlx.mlx_array_dtype(in[1]));
    const ring_joint = joint and ls.win.dt == mlx.mlx_array_dtype(in[1]) and ls.win.width == hd and hd % 8 == 0;

    var q: A = none;
    var kv: A = none;
    var next_ring = none;
    var ring_in_place = false;
    if (pre.q_roped.ctx != null) {
        q = pre.q_roped;
        if (ring_joint and try kernels.kvRowRingInPlace(sc, in[1], ly.kv_norm, rope, pos, rd, c.eps, m.qat_on, ls.win.buf.array, ls.win.cap)) {
            ring_in_place = true;
        } else {
            kv = try windowRow(sc, m, ly, in[1], rope, pos);
        }
    } else if (ring_joint and try kernels.ropeKvRingInPlace(sc, q_flat, in[1], ly.kv_norm, rope, pos, H, rd, c.eps, m.qat_on, ls.win.buf.array, ls.win.cap)) {
        q = try sc.reshape(q_flat, &.{ ci(L), ci(H), ci(hd) });
        ring_in_place = true;
    } else {
        const q_proj = try sc.reshape(q_flat, &.{ ci(L), ci(H), ci(hd) });
        const rk: ?kernels.QKv = if (ring_joint) blk: {
            const r = try kernels.ropeKvRing(sc, q_proj, in[1], ly.kv_norm, rope, pos, rd, c.eps, m.qat_on, ls.win.buf.array, ls.win.cap, ls.win.width);
            next_ring = r.ring;
            break :blk .{ .q = r.q, .kv = none };
        } else if (joint) try kernels.ropeKv(sc, q_proj, in[1], ly.kv_norm, rope, pos, rd, c.eps, m.qat_on) else null;
        q = if (rk) |r| r.q else try ropeQ(sc, m, q_proj, rope, pos, false, .none, null);
        if (pf) |p| try p.mark(.q, &.{ qr, q });
        kv = if (rk) |r| r.kv else try windowRow(sc, m, ly, in[1], rope, pos);
        if (pf) |p| try p.mark(.kv_row, &.{kv});
    }

    if (ly.comp != null and sh.floor == null and !pre.comp_done) try compress(sc, m, st, li, h, p0, in[2], sh, pre.comp_proj);
    if (pf) |p| {
        var ev: std.ArrayList(A) = .empty;
        defer ev.deinit(sc.a);
        try appendStateArrays(sc.a, &ev, ls);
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
    // Unpack once at KV/index-owner layers and reuse via `Shared`'s per-span cache across all 64 MQA heads and
    // non-owner layers: beats per-head in-register FP4 unpacking at 4k+ contexts where K=2048 picks repeat 256x.
    const picks = try compressedPicks(sc, m, st, li, h, qr, p0, 0, L, sh, 0, false, pre.idx);
    if (pf) |p| try p.mark(.indexer, &.{ ls.win.buf.array, if (picks.store) |st_c| st_c.buf.array else picks.comp_rows, picks.topk });
    if (width_probe) |t| {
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
        .window = c.window,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
        .freqs = rope,
        .rd = rd,
        .qat_fp8 = m.qat_on,
        .out_dt = m.act,
        .ratio = picks.ratio,
        // Grouped, the heads are the output projection's banks as they leave: no transposed copy from two rows on.
        .mixes = if (z) |zz| .{ .z = zz, .hc = c.hc_mult, .iters = c.hc_iters, .eps = try kernels.hcEps(sc, c.eps, c.hc_eps) } else null,
        .split = &rode_split,
        .apart = m.attn_apart,
        .nax = m.attn_nax,
        .groups = if (m.tap == null and m.trace == null and width_probe == null and c.heads % c.o_groups == 0) c.o_groups else 0,
        .grouped = &grouped,
    });
    if (pf) |p| try p.mark(.core, &.{o});
    if (width_probe) |t| try t.put("a_o_{d}", .{li}, o);
    return .{ .o = o, .grouped = grouped, .split = rode_split };
}

/// The output projection of decode heads `dh` (every request's rows of a joined layer, or one request's), expanding into
/// the streams where `ride` asks and the projection's finish can.
fn decodeOut(sc: *Scope, m: *const Model, li: usize, dh: DecodeHeads, ride: ?RideSplit) !A {
    const ly = &m.layers[li];
    if (ride) |rs| if (dh.split) |sp| {
        rs.out.* = .{ .pre = sp.pre, .post = sp.post, .comb = sp.comb };
    };
    if (ride) |rs| if (rs.out.*) |sp| if (!tp.on() and ly.wo_b.stq != null and m.trace == null and width_probe == null) {
        var req: ExpandReq = .{ .e = .{ .x = rs.x, .post = sp.post, .comb = sp.comb } };
        const y = if (dh.grouped) try attnOutGrouped(sc, m, li, ly, dh.o, &req) else try attnOut(sc, m, li, ly, dh.o, m.qat_on, &req);
        rs.expanded.* = req.done;
        return y;
    };
    return if (dh.grouped) attnOutGrouped(sc, m, li, ly, dh.o, null) else attnOut(sc, m, li, ly, dh.o, m.qat_on, null);
}

/// `attentionRows` at decode widths with every projection that reads no state joined: `attnQuery`, `wq_b`, in-place Q
/// RoPE, `hcSplitZ`, compressor linear projections and indexer query/weight projections run once across all rows, then
/// each request attends over its own state (`decodeHeads`), followed by one grouped output projection. Null where a
/// request's rows are not decode rows, or a probe or the profile reads the layer per request.
fn attentionRowsJoined(sc: *Scope, m: *const Model, li: usize, h: A, segs: []const AttnSeg, ride: ?RideSplit) !?A {
    const L = dim(h, 0);
    if (prof(m, L) != null or m.tap != null or m.trace != null or width_probe != null) return null;
    for (segs) |sg| if (!decodeAttnFits(sc, m, sg.st, li, sg.rows)) return null;
    const c = &m.cfg;
    const ly = &m.layers[li];
    const n = segs.len;
    const fus = fusedOn(sc, m);
    const rope = m.ropeFor(li).freqs;
    const in = try attnQuery(sc, m, ly, h, m.maxJoinedRows());

    // One flat position vector across every segment's rows feeds fused wq_b tail RoPE, ratio-1 compression, and indexer Q RoPE.
    const pos_host = try sc.a.alloc(i32, L);
    defer sc.a.free(pos_host);
    var all_no_floor = true;
    var any_clen = false;
    for (segs) |sg| {
        if (sg.sh.floor != null) all_no_floor = false;
        if (ly.ratio > 0 and (sg.p0 + sg.rows) / ly.ratio > 0) any_clen = true;
        for (0..sg.rows) |t| pos_host[sg.row + t] = @intCast(sg.p0 + t);
    }
    const pos_all = try sc.ints(pos_host, &.{ci(L)});

    // Fuse Q tail RoPE directly into wq_b in registers across all joined rows; fall back to in-place tail RoPE when unavailable.
    const q_all = blk: {
        if (ly.wq_b.stq) |qb| if (try exl3.linear.linearRope(sc.s, in[0], qb.p, qb.dec, .{ .rows = sc.rows }, .{ .freqs = rope, .pos = pos_all, .hd = ci(c.head_dim), .rd = ci(c.rope_dim) })) |q_flat| {
            break :blk try sc.reshape(try sc.keep(q_flat), &.{ ci(L), ci(c.heads), ci(c.head_dim) });
        };
        const q_flat = try ly.wq_b.apply(sc, in[0]);
        if (fus and try kernels.ropeTailInPlace(sc, q_flat, rope, pos_all, L, c.heads, c.head_dim, c.rope_dim)) {
            break :blk try sc.reshape(q_flat, &.{ ci(L), ci(c.heads), ci(c.head_dim) });
        }
        const q3 = try sc.reshape(q_flat, &.{ ci(L), ci(c.heads), ci(c.head_dim) });
        break :blk try ropeQ(sc, m, q3, rope, pos_all, false, .none, null);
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
                    k_all = try ropeQ(sc, m, try sc.rms(try wk.apply(sc, latent_all), iw.k_norm, c.eps), m.rope_yarn.freqs, pos_all, false, .fp4_ue8m0, null);
                };
                const rot_all = try ropeQ(sc, m, latent_all, m.rope_yarn.freqs, pos_all, false, .fp4_e4m3, null);
                for (segs) |sg| {
                    const r0 = sg.row;
                    const r1 = sg.row + sg.rows;
                    const ls = &sg.st.layers[li];
                    if (k_all.ctx != null) try ls.idx_k.?.append(sc, try sc.slice(k_all, 0, r0, r1));
                    try ls.comp.?.append(sc, try sc.slice(rot_all, 0, r0, r1));
                }
                comp_done_all = true;
            }
        } else if (L <= @as(usize, @intCast(exl3.project_rows.rowsMax(sc.rows)))) {
            if (cw.shared) |sh| {
                const xf = try sc.astype(h, .float32);
                var proj: [2]A = undefined;
                try sharedApply(sc, sh, cw.wkv.stq.?.dec, xf, &proj);
                comp_proj_all = proj;
            } else if (denseNarrow(fus, &cw.wkv, h) and denseNarrow(fus, &cw.wgate.?, h)) {
                const xf = try sc.astype(h, .float32);
                comp_proj_all = .{ try denseLin(sc, m, &cw.wkv, xf), try denseLin(sc, m, &cw.wgate.?, xf) };
            }
        }
    };

    // Split hyper-connection mixes once for all rows (replaces N per-request riding splits and 3 N-way concats).
    const split_all: ?kernels.HcSplit = if (ride) |rs|
        try kernels.hcSplitZ(sc, rs.z, c.hc_mult, c.hc_iters, try kernels.hcEps(sc, c.eps, c.hc_eps))
    else
        null;

    const os = try sc.a.alloc(A, n);
    defer sc.a.free(os);
    const seg_grouped = try sc.a.alloc(bool, n);
    defer sc.a.free(seg_grouped);
    var any_grouped = false;

    var attn_sc = m.scope();
    defer attn_sc.deinit();

    // Hoist indexer query & head-weight projections across all joined rows when any segment scores compressed keys.
    var idx_all: ?PreIdx = null;
    if (ly.idx) |*iw| if (L <= NARROW_ROWS and iw.wq_b.stq != null and (iw.weights_proj.stq != null or denseNarrow(fus, &iw.weights_proj, h))) {
        if (any_clen) {
            const iq = try ropeQ(&attn_sc, m, try attn_sc.reshape(try iw.wq_b.apply(&attn_sc, in[0]), &.{ ci(L), ci(c.index_heads), ci(c.index_head_dim) }), m.rope_yarn.freqs, pos_all, false, .fp4_ue8m0, .float32);
            const iwts = try indexWeights(&attn_sc, fus, &iw.weights_proj, h);
            idx_all = .{ .q = iq, .wts = iwts };
        }
    };

    for (segs, 0..) |sg, i| {
        const clen_sg = if (ly.ratio > 0) (sg.p0 + sg.rows) / ly.ratio else 0;
        // `c.latest(..., isKvSource)` is unreachable when `ly.ratio == 0` (e.g. layers 0..1 before the first KV source).
        const urows_hit = clen_sg > 0 and sg.sh.urows[0].ctx != null and sg.sh.usrc[0] == c.latest(li, Config.isKvSource) and sg.sh.uclen[0] == clen_sg;
        _ = urows_hit;
        var sg_sc = m.scope();
        defer sg_sc.deinit();
        const r0 = sg.row;
        const r1 = sg.row + sg.rows;
        var mine: [3]A = .{ none, none, none };
        for (in, &mine) |a, *o| if (a.ctx != null) {
            o.* = try sg_sc.slice(a, 0, r0, r1);
        };
        const pre: PreJoined = .{
            .q_roped = try sg_sc.slice(q_all, 0, r0, r1),
            .comp_proj = if (comp_proj_all) |cp| .{ try sg_sc.slice(cp[0], 0, r0, r1), try sg_sc.slice(cp[1], 0, r0, r1) } else null,
            .comp_done = comp_done_all,
            .idx = if (idx_all) |ia| .{ .q = try sg_sc.slice(ia.q, 0, r0, r1), .wts = try sg_sc.slice(ia.wts, 0, r0, r1) } else null,
        };
        const dh = try decodeHeads(&sg_sc, m, sg.st, li, try sg_sc.slice(h, 0, r0, r1), r1 - r0, mine, none, sg.p0, sg.sh, null, pre);
        seg_grouped[i] = dh.grouped;
        any_grouped = any_grouped or dh.grouped;
        os[i] = try attn_sc.keep(sg_sc.out(dh.o));
    }
    const res = blk: {
        var post_sc = m.scope();
        defer post_sc.deinit();
        // If a multi-row verify segment crossed an attention split count and returned ungrouped `[Ls, H, hd]` while
        // peer segments returned grouped `[og, Ls, H/og*hd]`, transpose the ungrouped slice to match the grouped banks.
        if (any_grouped) {
            const og = c.o_groups;
            const gin = c.heads * c.head_dim / og;
            for (segs, 0..) |sg, i| if (!seg_grouped[i]) {
                os[i] = try post_sc.transpose(try post_sc.reshape(os[i], &.{ ci(sg.rows), ci(og), ci(gin) }), &.{ 1, 0, 2 });
            };
        }
        const joined: DecodeHeads = .{
            .o = try post_sc.concat(os, if (any_grouped) 1 else 0),
            .grouped = any_grouped,
            .split = split_all,
        };
        const out = try decodeOut(&post_sc, m, li, joined, ride);
        break :blk try sc.keep(post_sc.out(out));
    };
    return res;
}

/// `kernels.attnFused` over a span's `picks`: a packed store is decoded inside the kernel when `q` is the store's dtype.
pub fn fusedHeads(sc: *Scope, sink: A, q: A, keys_w: A, wp: usize, window: usize, picks: Picks, scale: f32, out_dt: mlx.mlx_dtype, epi: ?kernels.Epilogue, nax: bool) !A {
    const rows = picks.store orelse return kernels.attnFused(sc, sink, q, keys_w, wp, window, picks.comp_rows, picks.topk, scale, out_dt, epi, nax);
    const pk = rows.pack.?;
    return kernels.attnFusedPacked(sc, sink, q, keys_w, wp, window, rows.buf.array, rows.sbuf.array, pk.mode, pk.group, picks.topk, scale, out_dt, epi, nax);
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

/// The attention input's projections: wq_a, wkv and (none past the stacked bank) a ratio-1 compressor's wkv, from one
/// launch at decode widths.
fn attnIn(sc: *Scope, ly: *const Layer, h: A, max_rows: usize) ![3]A {
    if (ly.in_shared) |sh| if (dim(h, 0) <= max_rows) {
        var outs: [3]A = .{ none, none, none };
        try sharedApply(sc, sh, ly.wq_a.stq.?.dec, h, outs[0..sh.count]);
        return outs;
    };
    var shared_outs: [2]A = .{ none, none };
    if (try Lin.applyShared(sc, h, &.{ &ly.wq_a, &ly.wkv }, &shared_outs)) {
        return .{ shared_outs[0], shared_outs[1], none };
    }
    return .{ try ly.wq_a.apply(sc, h), try ly.wkv.apply(sc, h), none };
}

/// `attnIn` with its first output through `q_norm`: the query's low-rank row, normed. At decode widths the stacked
/// launch's finish norms it, one dispatch for the two.
fn attnQuery(sc: *Scope, m: *const Model, ly: *const Layer, h: A, max_rows: usize) ![3]A {
    if (ly.in_shared) |sh| if (dim(h, 0) <= max_rows) {
        var outs: [3]A = .{ none, none, none };
        const norm: exl3.project_rows.Norm = .{ .w = ly.q_norm, .eps = try kernels.hcEps(sc, m.cfg.eps, m.cfg.hc_eps), .cols = sh.cols[1] };
        if (try exl3.linear.linearSharedNormed(sc.s, h, sh, ly.wq_a.stq.?.dec, outs[0..sh.count], .{ .rows = sc.rows }, norm)) {
            for (outs[0..sh.count], 0..) |o, i| _ = sc.keep(o) catch |e| {
                for (outs[i + 1 .. sh.count]) |rest| _ = mlx.mlx_array_free(rest);
                return e;
            };
            return outs;
        }
    };
    var in = try attnIn(sc, ly, h, max_rows);
    in[0] = try sc.rms(in[0], ly.q_norm, m.cfg.eps);
    return in;
}

/// A DSpark stage's attention for the draft block `h` `[B, dim]`: every row sees the stage's window of committed main
/// rows and every row of the block, its own too (there is no causal mask). With `ds.batch`, hoists `attnQuery`,
/// `wq_b`, RoPE, `windowRow`, and `attnOut` once across all requests' draft blocks.
fn dsparkAttention(sc: *Scope, m: *const Model, li: usize, h: A, ds: DsKeys, p0: usize, ride: ?RideSplit) !A {
    const c = &m.cfg;
    const ly = &m.layers[li];
    const B = dim(h, 0);
    const hd = c.head_dim;
    const rope = m.rope_plain.freqs;
    if (ds.batch) |batch| {
        const in = try attnQuery(sc, m, ly, h, m.maxJoinedRows());
        const qr = in[0];
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const n = batch.rows.len;
        var all_bf16 = batch.p0s.len == n;
        if (all_bf16) for (batch.keys) |wk| {
            if (mlx.mlx_array_dtype(wk) != .bfloat16) {
                all_bf16 = false;
                break;
            }
        };
        const can_nax_b = m.attn_nax and m.tap == null and m.trace == null and
            fusedOn(sc, m) and mlx.engine.isStream(sc.s) and c.rope_dim > 0 and
            m.act == .bfloat16 and all_bf16 and
            kernels.attnDecodeNaxFits(c.heads, hd, m.act, m.act, false, 0) and
            kernels.attnEpilogueFits(c.heads, hd, c.o_groups) and kernels.kvRowFits(hd);
        if (can_nax_b) {
            const q_flat = if (ly.wq_b.stq) |qb|
                (if (try exl3.linear.linearRope(sc.s, qr, qb.p, qb.dec, .{ .rows = sc.rows }, .{ .freqs = rope, .pos = batch.pos, .hd = ci(hd), .rd = ci(c.rope_dim) })) |y| try sc.keep(y) else null)
            else
                null;
            const q_all = if (q_flat) |qf|
                try sc.reshape(qf, &.{ ci(B), ci(c.heads), ci(hd) })
            else
                try ropeQ(sc, m, try sc.reshape(try ly.wq_b.apply(sc, qr), &.{ ci(B), ci(c.heads), ci(hd) }), rope, batch.pos, false, .none, null);
            const kv_all = try kernels.kvRow(sc, in[1], ly.kv_norm, rope, batch.pos, c.rope_dim, c.eps, m.qat_on);
            const heads_g = try sc.a.alloc(A, n);
            defer sc.a.free(heads_g);
            var r0: usize = 0;
            for (batch.rows, batch.keys, batch.p0s, 0..) |br, win_k, p0_i, i| {
                const r1 = r0 + br;
                heads_g[i] = try kernels.attnDsparkNax(sc, try sc.slice(q_all, 0, r0, r1), win_k, try sc.slice(kv_all, 0, r0, r1), ly.sink, p0_i, scale, rope, c.rope_dim, m.qat_on, c.o_groups, null, null);
                r0 = r1;
            }
            const joined_g = if (n == 1) heads_g[0] else try sc.concat(heads_g, 1);
            return attnOutGrouped(sc, m, li, ly, joined_g, null);
        }
        const q_all = try ropeQ(sc, m, try sc.reshape(try ly.wq_b.apply(sc, qr), &.{ ci(B), ci(c.heads), ci(hd) }), rope, batch.pos, false, .none, null);
        const kv_all = try windowRow(sc, m, ly, in[1], rope, batch.pos);
        const heads = try sc.a.alloc(A, n);
        defer sc.a.free(heads);
        var r0: usize = 0;
        for (batch.rows, batch.keys, 0..) |br, win_k, i| {
            const r1 = r0 + br;
            const keys_i = try sc.concat(&.{ win_k, try sc.slice(kv_all, 0, r0, r1) }, 0);
            const band_i = try sc.ge(try sc.zeros(&.{ ci(br), ci(dim(keys_i, 0)) }, .float32), try sc.f(0));
            heads[i] = try attnCore(sc, ly.sink, try sc.slice(q_all, 0, r0, r1), keys_i, band_i, none, none, scale, m.act);
            r0 = r1;
        }
        return attnOut(sc, m, li, ly, try ropeQ(sc, m, try sc.concat(heads, 0), rope, batch.pos, true, .none, null), false, null);
    }
    const pos = if (ds.pos.ctx != null) ds.pos else try posArray(sc, p0, B, 1);
    const in = try attnQuery(sc, m, ly, h, exl3.project_rows.PROJECT_ROWS_MAX);
    const qr = in[0];
    try tapInput(m, li, .q_lora, qr);
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const can_nax = m.attn_nax and ds.pos.ctx == null and ds.band.ctx == null and m.tap == null and m.trace == null and
        fusedOn(sc, m) and mlx.engine.isStream(sc.s) and c.rope_dim > 0 and
        m.act == .bfloat16 and mlx.mlx_array_dtype(ds.keys) == .bfloat16 and
        kernels.attnDecodeNaxFits(c.heads, hd, m.act, m.act, false, 0) and kernels.attnEpilogueFits(c.heads, hd, c.o_groups) and kernels.kvRowFits(hd);
    if (can_nax) {
        const q_flat = if (ly.wq_b.stq) |qb|
            (if (try exl3.linear.linearRope(sc.s, qr, qb.p, qb.dec, .{ .rows = sc.rows }, .{ .freqs = rope, .pos = pos, .hd = ci(hd), .rd = ci(c.rope_dim) })) |y| try sc.keep(y) else null)
        else
            null;
        const q = if (q_flat) |qf|
            try sc.reshape(qf, &.{ ci(B), ci(c.heads), ci(hd) })
        else
            try ropeQ(sc, m, try sc.reshape(try ly.wq_b.apply(sc, qr), &.{ ci(B), ci(c.heads), ci(hd) }), rope, pos, false, .none, null);
        const kv_blk = try kernels.kvRow(sc, in[1], ly.kv_norm, rope, pos, c.rope_dim, c.eps, m.qat_on);
        const mixes: ?kernels.StageMixes = if (ride) |rs| .{ .z = rs.z, .hc = c.hc_mult, .iters = c.hc_iters, .eps = try kernels.hcEps(sc, c.eps, c.hc_eps) } else null;
        var sp: ?kernels.HcSplit = null;
        const heads_g = try kernels.attnDsparkNax(sc, q, ds.keys, kv_blk, ly.sink, p0, scale, rope, c.rope_dim, m.qat_on, c.o_groups, mixes, &sp);
        if (!tp.on()) if (ride) |rs| if (sp) |s| {
            rs.out.* = .{ .pre = s.pre, .post = s.post, .comb = s.comb };
            var exp: ExpandReq = .{ .e = .{ .x = rs.x, .post = s.post, .comb = s.comb } };
            const y = try attnOutGrouped(sc, m, li, ly, heads_g, &exp);
            rs.expanded.* = exp.done;
            return y;
        };
        return attnOutGrouped(sc, m, li, ly, heads_g, null);
    }
    const q = try ropeQ(sc, m, try sc.reshape(try ly.wq_b.apply(sc, qr), &.{ ci(B), ci(c.heads), ci(hd) }), rope, pos, false, .none, null);
    const keys = try sc.concat(&.{ ds.keys, try windowRow(sc, m, ly, in[1], rope, pos) }, 0);
    const band = if (ds.band.ctx != null) ds.band else try sc.ge(try sc.zeros(&.{ ci(B), ci(dim(keys, 0)) }, .float32), try sc.f(0));
    const heads = try attnCore(sc, ly.sink, q, keys, band, none, none, scale, m.act);
    return attnOut(sc, m, li, ly, try ropeQ(sc, m, heads, rope, pos, true, .none, null), false, null);
}

/// The heads `o` `[L, H, hd]` (already inverse-rotated) through the output projections; `rounded`: they already left
/// the fp8 round trip (the decode kernels fold it in).
fn attnOut(sc: *Scope, m: *const Model, li: usize, ly: *const Layer, o: A, rounded: bool, expand: ?*ExpandReq) !A {
    const c = &m.cfg;
    const L = dim(o, 0);
    const og = c.o_groups;
    const gin = c.heads * c.head_dim / og;
    const grouped = try sc.reshape(o, &.{ ci(L), ci(og), ci(gin) });
    const ob = if (rounded) grouped else try qatIf(sc, m, grouped, .fp8_ue8m0, 32);
    try tapInput(m, li, .wo_a_in, ob);
    return attnOutGrouped(sc, m, li, ly, try sc.transpose(ob, &.{ 1, 0, 2 }), expand);
}

/// `attnOut` from the heads as `[og, L, in]`, rotated and rounded. With `expand`, the last projection's finish may
/// expand its rows into the request's streams (`done`), which then come back in place of the output.
fn attnOutGrouped(sc: *Scope, m: *const Model, li: usize, ly: *const Layer, obg: A, expand: ?*ExpandReq) !A {
    const L = dim(obg, 1);
    // Two trellis projections in a row: at one row the second sums the first's partials where it reads its input, a
    // dispatch fewer. From two rows that finish, repeated in every threadgroup, costs more than the dispatch it saves.
    if (L == 1 and m.tap == null) if (ly.wo_a.stq) |qa| if (ly.wo_b.stq) |qb| {
        if (expand) |q| if (try exl3.linear.linearPair(sc.s, obg, qa.p, qb.p, qa.dec, qb.dec, .{ .rows = sc.rows }, q.e)) |x1| {
            q.done = true;
            return sc.keep(x1);
        };
        if (try exl3.linear.linearPair(sc.s, obg, qa.p, qb.p, qa.dec, qb.dec, .{ .rows = sc.rows }, null)) |y| return sc.keep(y);
    };
    // From two rows the first projection's finish lays its banks side by side in each row, as the second reads them.
    const side: ?A = if (L > 1 and m.tap == null) if (ly.wo_a.stq) |q| try exl3.linear.linearGroupedRows(sc.s, obg, q.p, q.dec, .{ .rows = sc.rows }) else null else null;
    const oa = if (side != null)
        none
    else if (ly.wo_a.stq) |q|
        try q.applyGrouped(sc, obg)
    else if (ly.wo_a.s.ctx == null)
        try sc.matmul(obg, try sc.transpose(ly.wo_a.w, &.{ 0, 2, 1 }))
    else if (exact_matmul)
        try sc.matmul(obg, try sc.transpose(try dequant(sc, ly.wo_a.w, ly.wo_a.s, 8, "mxfp8", mlx.mlx_array_dtype(obg)), &.{ 0, 2, 1 }))
    else blk: {
        if (sc.prefill_int8 and !exact_matmul and !@import("../fp8_block.zig").reference_route and dim(obg, 2) >= 1024) {
            if (try @import("../fp8_int8_nax.zig").matmulMxfp8(sc.s, obg, ly.wo_a.w, ly.wo_a.s)) |out| {
                break :blk try sc.keep(out);
            }
        }
        var ro = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_quantized_matmul(&ro, obg, ly.wo_a.w, ly.wo_a.s, none, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", sc.s), &ro);
    };
    const mid = if (side) |sd| try sc.keep(sd) else try sc.reshape(try sc.transpose(oa, &.{ 1, 0, 2 }), &.{ ci(L), -1 });
    try tapInput(m, li, .wo_b_in, mid);
    if (expand) |q| if (m.tap == null) if (ly.wo_b.stq) |qb| if (try exl3.linear.linearExpanded(sc.s, mid, qb.p, qb.dec, .{ .rows = sc.rows }, q.e)) |x1| {
        q.done = true;
        return sc.keep(x1);
    };
    return ly.wo_b.apply(sc, mid);
}

// ── routed experts, Engram, the block ────────────────────────────────────

/// Rows up to which the per-row kernels (router GEMV, hyper-connection stage, Engram gate) serve; a wider chunk
/// is throughput-bound and keeps the matmul chains.
const NARROW_ROWS: usize = @intCast(cfg_mod.narrow_rows);

/// Whether the fused kernels serve this scope: the model allows them and the ops run on the GPU stream.
fn fusedOn(sc: *const Scope, m: *const Model) bool {
    return m.fused and mlx.streamIsGpu(sc.s);
}

/// The router's picks `idx` (`[L, k]` ids) and their weights `wts` (`[L, k]` f32): sqrt-softplus scores, the f32
/// bias picks only, normalized, times the routed scale.
/// `queued`: the layer's routed chain is queued from the cache map (`Hook.Spec.queue`), whose slots the router then gives.
fn router(sc: *Scope, m: *const Model, li: usize, h: A, img: A, mix: ?*HcMix, queued: bool) !kernels.Routes {
    const c = &m.cfg;
    const ly = &m.layers[li];
    const K = ly.top_k;
    const norm = c.norm_topk and K > 1;
    const rows = dim(h, 0);
    // `img` rows pick by the image bias; the kernel reads a `[L, E]` bias row by row.
    // Scoped to the router so the `[L, E]` bias does not stay pinned in the layer scope through `moe`.
    var bsc = sc.child();
    defer bsc.deinit();
    var bias = if (img.ctx != null and ly.gate_bias_vl.ctx != null) try bsc.where(try bsc.expand(img, -1), ly.gate_bias_vl, ly.gate_bias) else ly.gate_bias;
    // An expert the layer's cache lacks scores lower in a decode-width text pick; the weights stay unbiased.
    if (img.ctx == null and li < c.layers and rows <= exl3.kernels.DECODE_ROWS_MAX) switch (m.experts) {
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
    if (fusedOn(sc, m) and c.experts <= 1024) {
        const logits = if (rows <= NARROW_ROWS and c.dim % 8 == 0)
            try kernels.gateLogits(sc, h, ly.gate_w)
        else
            try gateLogitsWide(sc, h, ly.gate_w);
        var r = if (mix) |mx| blk: {
            if (mx.sp != null or mx.z.ctx == null) break :blk try kernels.route(sc, logits, bias, K, norm, c.route_scale);
            // The FFN stage's mixes are split in the router's launch, and a resident layer's slots are mapped in it.
            const eps = try kernels.hcEps(sc, c.eps, c.hc_eps);
            const map = if (li < c.layers) switch (m.experts) {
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
        try traceRoutes(m, li, logits, r);
        try tapRoutes(sc, m, li, r);
        return r;
    }
    const logits = try gateLogitsWide(sc, h, ly.gate_w); // [L, E]
    const scores = try sc.op1(mlx.mlx_sqrt, try sc.op2(mlx.mlx_logaddexp, logits, try sc.f(0)));
    const idx = try topkRows(sc, m, try sc.add(scores, bias), K);
    var wts = try sc.takeAlong(scores, idx, -1);
    if (norm) wts = try sc.div(wts, try sc.add(try sc.sum(wts, -1, true), try sc.f(1e-20)));
    const r: kernels.Routes = .{ .idx = idx, .wts = try sc.mul(wts, try sc.f(c.route_scale)), .logits = logits };
    try traceRoutes(m, li, logits, r);
    try tapRoutes(sc, m, li, r);
    return r;
}

/// The router's logits of a chunk, `[L, E]` f32: `h` times the router rows `w`, a tile of `gate_tile_rows` rows at a
/// time. The dense product picks its kernel and its k split by the row count (MLX's `steel_matmul`, and the engine's
/// twin of it), and those sum in different orders: with every tile launched as a full one, a row's logits are the
/// same bits whatever the width of the chunk it came in. The engine launches a short tile as a full one over its
/// own rows; MLX offers no such launch, so there the tile is padded by zero rows.
fn gateLogitsWide(sc: *Scope, h: A, w: A) !A {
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
fn traceRoutes(m: *const Model, li: usize, logits: A, r: kernels.Routes) !void {
    if (m.trace) |t| {
        try t.put("route_logits_{d}", .{li}, logits);
        try t.put("route_idx_{d}", .{li}, r.idx);
    }
}

fn tapRoutes(sc: *Scope, m: *const Model, li: usize, r: kernels.Routes) !void {
    if (m.tap) |t| try t.routes(t.ctx, li, try sc.astype(r.idx, .int32), try sc.astype(r.wts, .float32));
}

/// The layer's banks for the picks `idx`: its stacked experts, or the slabs the expert stream leased (the caller
/// `releaseBanks` once the arrays reading them are evaluated).
fn leaseBanks(sc: *Scope, m: *const Model, li: usize, idx: A) !Experts.Lease {
    // A DSpark stage's experts are always resident.
    if (li >= m.cfg.layers) return .{ .banks = m.dspark.?.banks[li - m.cfg.layers], .local = idx };
    return switch (m.experts) {
        .resident => |banks| .{ .banks = banks[li], .local = idx },
        .hook => |hk| hk.lease(hk.ctx, sc, li, idx),
    };
}

fn releaseBanks(m: *const Model, li: usize) void {
    if (li >= m.cfg.layers) return;
    switch (m.experts) {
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

/// One token's FFN as two kernels (routed and shared gate-up, then routed and shared down summed and expanded
/// into `x1` by `sf`): the new stream, or null where they do not apply.
fn ffnDecode(sc: *Scope, m: *const Model, li: usize, h: A, x1: A, mix: *HcMix) !?A {
    const c = &m.cfg;
    if (tp.on() or c.expert_dec != null or m.tap != null or !fusedOn(sc, m) or dim(h, 0) != 1 or !kernels.moeDecodeFits(c.dim, c.moe_inter)) return null;
    const sh = sharedQuant(&m.layers[li]) orelse return null;
    const r = try router(sc, m, li, h, none, mix, false);
    const sf = try mix.splitOnce(sc, m);
    const lease = try leaseBanks(sc, m, li, r.idx);
    defer releaseBanks(m, li);
    errdefer _ = mlx.mlx_synchronize(sc.s);
    const inds = try sc.reshape(lease.local, &.{ci(m.layers[li].top_k)});
    const act = try kernels.moeGateUp(sc, h, lease.banks, sh, inds, try sc.reshape(r.wts, &.{ci(m.layers[li].top_k)}), c.swiglu_limit);
    const out = try kernels.moeDownExpand(sc, act, lease.banks, sh, inds, x1, try sc.reshape(sf.post, &.{ci(c.hc_mult)}), try sc.reshape(sf.comb, &.{ ci(c.hc_mult), ci(c.hc_mult) }));
    // Every slab reader completes before another layer can refill the union.
    try mlx.check(mlx.mlx_array_eval(out));
    if (prof(m, 1)) |p| try p.mark(.routed, &.{out});
    return try sc.reshape(out, mlx.getShape(x1));
}

/// The routed experts over many rows at once, sorted by expert so each bank streams once, plus the shared expert
/// `sy`: `[L, dim]` in the activation dtype.
fn moeWide(sc: *Scope, m: *const Model, li: usize, h: A, r: kernels.Routes, sy: A) !A {
    const c = &m.cfg;
    const L = dim(h, 0);
    const k = m.layers[li].top_k;
    const n = L * k;
    const lease = try leaseBanks(sc, m, li, r.idx);
    defer releaseBanks(m, li);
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
    if (m.tap) |t| {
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
fn routedTapped(sc: *Scope, m: *const Model, t: Tap, li: usize, h: A, r: kernels.Routes) !A {
    const lease = try leaseBanks(sc, m, li, r.idx);
    defer releaseBanks(m, li);
    errdefer _ = mlx.mlx_synchronize(sc.s);
    const out = try routedSumTapped(sc, &m.cfg, m.act, h, lease.banks, lease.local, r.wts, .{ .tap = t, .li = li, .ids = r.idx });
    // Every slab reader completes before another layer can refill the union.
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

/// The stream `x` `[L, hc, dim]` that a routed sum is expanded into: `hcExpand(x, sum, post, comb)`.
pub const Expand = struct { x: A, post: A, comb: A };

/// The shared expert's `[L, dim]` output, or the layer to run it from: at decode width the routed chain takes the
/// expert into its own launches, so it is built only where that chain does not apply.
pub const SharedOp = union(enum) {
    array: A,
    layer: struct { m: *const Model, li: usize, expand: ?Expand = null },

    pub fn value(self: SharedOp, sc: *Scope, x: A) !A {
        return switch (self) {
            .array => |a| a,
            .layer => |l| sharedExpert(sc, l.m, l.li, &l.m.layers[l.li], x),
        };
    }
};

fn sharedBank(ly: *const Layer) ?exl3.rate_groups.SharedExpert {
    const q = [3]Stq{ ly.shared[0].stq orelse return null, ly.shared[1].stq orelse return null, ly.shared[2].stq orelse return null };
    return .{ .bank = .{ .gate = q[0].p, .up = q[1].p, .down = q[2].p }, .dec = q[0].dec, .lane = if (ly.shared_lane) |*l| l else null };
}

fn routedWithShared(sc: *Scope, ly: *const Layer, out_dt: mlx.mlx_dtype, limit: c_int, rb: *const exl3.Ragged, x: A, flat: A, scores: A, k: c_int, expand: ?Expand, keep: ?*exl3.rate_groups.Kept) !?A {
    const se = sharedBank(ly) orelse return null;
    const epi: ?exl3.rate_groups.StreamExpand = if (expand) |e| .{ .x = e.x, .post = e.post, .comb = e.comb } else null;
    const y = try exl3.rate_groups.moeDecodeClampedSharedFusedKeep(sc.s, x, rb, flat, scores, k, out_dt, se, limit, epi, keep) orelse return null;
    shared_rides += 1;
    return try sc.keep(y);
}

fn prefillWithShared(sc: *Scope, ly: *const Layer, limit: c_int, rb: *const exl3.Ragged, x: A, flat: A, scores: A, k: c_int, early: ?*exl3.rate_groups.EarlyPlanes) !?A {
    const se = sharedBank(ly) orelse return null;
    const y = try exl3.rate_groups.moePrefillSharedFusedEarly(sc.s, x, rb, flat, scores, k, limit, se, early) orelse return null;
    return try sc.keep(y);
}

/// `x` `[L, dim]` through the trellis banks `rb` at the picks `slots` (`[L, k]` ids of `rb`) weighted `wts`: the clamped
/// SwiGLU of each, summed, plus the shared expert's output (`[L, dim]`, f32). Decode-width chunks ride the
/// one-dispatch-per-stage decode chain, whose reduce adds the shared expert, wider ones the grouped GEMM.
pub fn stqRouted(sc: *Scope, dec: exl3.format.Decode, limit: c_int, rb: *const exl3.Ragged, x: A, slots: A, wts: A, shared: SharedOp) !A {
    return stqRoutedEarly(sc, dec, limit, rb, x, slots, wts, shared, null, null);
}

/// `stqRouted` at decode width, keeping the down planes of the fused chain in `keep` where that chain runs.
pub fn stqRoutedKept(sc: *Scope, dec: exl3.format.Decode, limit: c_int, rb: *const exl3.Ragged, x: A, slots: A, wts: A, shared: SharedOp, keep: *exl3.rate_groups.Kept) !A {
    return stqRoutedEarly(sc, dec, limit, rb, x, slots, wts, shared, null, keep);
}

/// `stqRouted` over the slots `host_slots` (flat, as `slots`), reusing the planes `kept` holds for every pick not in `bad`
/// (flat positions): the same bytes, with only the picks that changed recomputed. Null where the chain keeps no planes.
pub fn stqRoutedRedo(sc: *Scope, dec: exl3.format.Decode, limit: c_int, rb: *const exl3.Ragged, x: A, slots: A, host_slots: []const u16, wts: A, shared: SharedOp, kept: exl3.rate_groups.Kept, bad: []const u32) !?A {
    if (shared != .layer or dim(x, 0) > exl3.kernels.DECODE_ROWS_MAX) return null;
    const se = sharedBank(&shared.layer.m.layers[shared.layer.li]) orelse return null;
    const L = dim(x, 0);
    const k: c_int = @intCast(dim(slots, 1));
    const flat = try sc.reshape(try sc.astype(slots, .uint32), &.{ci(L) * k});
    const scores = try sc.reshape(try sc.astype(wts, .float32), &.{ci(L) * k});
    try dec.requireTable();
    exl3.kernels.setDecodeParams(dec);
    const out_dt: mlx.mlx_dtype = if (tp.on()) shared.layer.m.act else .float32;
    const y = try exl3.rate_groups.moeDecodeClampedSharedRedo(sc.s, x, rb, flat, host_slots, scores, k, out_dt, se, limit, kept, bad) orelse return null;
    return try sc.reshape(try sc.keep(y), &.{ ci(L), ci(dim(x, 1)) });
}

/// `stqRouted`, a wide chunk keeping each pool's gate and up planes in `early` (`rate_groups.EarlyPlanes`).
pub fn stqRoutedEarly(sc: *Scope, dec: exl3.format.Decode, limit: c_int, rb: *const exl3.Ragged, x: A, slots: A, wts: A, shared: SharedOp, early: ?*exl3.rate_groups.EarlyPlanes, keep: ?*exl3.rate_groups.Kept) !A {
    const L = dim(x, 0);
    const k: c_int = @intCast(dim(slots, 1));
    const flat = try sc.reshape(try sc.astype(slots, .uint32), &.{ci(L) * k});
    const scores = try sc.reshape(try sc.astype(wts, .float32), &.{ci(L) * k});
    try dec.requireTable();
    exl3.kernels.setDecodeParams(dec);
    // `shared.layer.expand`: the new stream rather than the sum, written by the reduce where it can, else by `hcExpand`.
    const expand: ?Expand = if (shared == .layer) shared.layer.expand else null;
    // The decode reduce returns one row as `[dim]`.
    if (L <= exl3.kernels.DECODE_ROWS_MAX) {
        if (shared == .layer) {
            const out_dt: mlx.mlx_dtype = if (tp.on()) shared.layer.m.act else .float32;
            if (try routedWithShared(sc, &shared.layer.m.layers[shared.layer.li], out_dt, limit, rb, x, flat, scores, k, expand, keep)) |y| return sc.reshape(y, if (expand) |e| mlx.getShape(e.x) else &.{ ci(L), ci(dim(x, 1)) });
        }
        const sy = try shared.value(sc, x);
        // The shared chain left its own codec active.
        exl3.kernels.setDecodeParams(dec);
        const y = try sc.reshape(try sc.keep(try exl3.rate_groups.moeDecodeClamped(sc.s, x, rb, flat, scores, k, .float32, sy, null, limit)), &.{ ci(L), ci(dim(x, 1)) });
        return if (expand) |e| hcExpand(sc, shared.layer.m, e.x, try sc.astype(y, shared.layer.m.act), e.post, e.comb) else y;
    }
    if (shared == .layer) {
        if (try prefillWithShared(sc, &shared.layer.m.layers[shared.layer.li], limit, rb, x, flat, scores, k, early)) |y| return y;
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
        if (sharedBank(&shared.layer.m.layers[shared.layer.li])) |se| {
            if (try exl3.rate_groups.moePrefillSharedFusedStaged(sc.s, x, flat, scores, k, limit, se, stages)) |y| return try sc.keep(y);
        }
    }
    const sy = try shared.value(sc, x);
    exl3.kernels.setDecodeParams(dec);
    const y = try sc.astype(try sc.keep(try exl3.rate_groups.moePrefillStaged(sc.s, x, flat, scores, k, limit, stages)), .float32);
    return sc.add(y, try sc.astype(sy, .float32));
}

/// The most layers `pipe_depth` keeps in flight.
const pipe_max = 8;

/// The output streams of the layers in flight, oldest first. It owns the handles it holds.
const Inflight = struct {
    q: [pipe_max]A = @splat(none),
    head: usize = 0,
    n: usize = 0,

    /// Adds `x`; once more than `depth` are in flight, the oldest leaves and is returned for the caller to wait on and free.
    fn push(self: *Inflight, depth: usize, x: A) ?A {
        std.debug.assert(self.n < pipe_max and depth < pipe_max);
        self.q[(self.head + self.n) % pipe_max] = x;
        self.n += 1;
        return if (self.n > depth) self.pop() else null;
    }

    fn pop(self: *Inflight) ?A {
        if (self.n == 0) return null;
        const x = self.q[self.head];
        self.q[self.head] = none;
        self.head = (self.head + 1) % pipe_max;
        self.n -= 1;
        return x;
    }
};

/// Whether a pass of `rows` pipelines its layers: prefill widths only, and none of the diagnostics that time or read a
/// layer when it ends.
///
/// A streamed expert layer reads its picks on the host before it writes any slab, and that read waits for the router,
/// which needs the previous layer's routed output, so no queued layer still reads a slab being refilled. That holds
/// only inside one pass: `extendState` drains before it returns.
fn pipeOn(m: *const Model, rows: usize) bool {
    return m.pipe_depth > 0 and rows > exl3.kernels.DECODE_ROWS_MAX and !m.sync_layers and m.profile == null and m.trace == null and m.tap == null;
}

/// Queues a layer's arrays `ev` and tracks its output stream `x`; past `pipe_depth` layers in flight, waits for the
/// oldest. The same graphs as an evaluation in place: only when the host waits changes.
/// Whether a route may write an expert slab from the host: a hook that does not say every layer is resident.
fn streamsExperts(m: *const Model) bool {
    return switch (m.experts) {
        .resident => false,
        .hook => |hk| if (hk.all_resident) |f| !f(hk.ctx) else true,
    };
}

fn pipeSubmit(m: *Model, ev: []const A, x: A) !void {
    try submitAll(ev);
    if (m.pipe.push(m.pipe_depth, handle(x))) |old| try waitFree(old);
}

fn submitAll(xs: []const A) !void {
    const v = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
    defer _ = mlx.mlx_vector_array_free(v);
    try asyncEval(v);
}

fn waitFree(x: A) !void {
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_array_eval(x));
}

/// Waits for every pipelined layer and for the rest queued on the stream. A failed wait still empties the ring.
/// Returns at once with nothing in flight, so decode and verify passes pay no stream sync for it.
pub fn pipeDrain(m: *Model) !void {
    if (comptime builtin.is_test) if (m.drain_fault) |e| return e;
    if (m.pipe.n == 0) return;
    var first: ?anyerror = null;
    while (m.pipe.pop()) |x| waitFree(x) catch |e| {
        if (first == null) first = e;
    };
    _ = mlx.mlx_synchronize(m.s);
    if (first) |e| return e;
}

/// Drains pipelined layers before moving or dropping state, clearing any newly latched MLX error.
fn drainQuietly(m: *Model, comptime msg: ?[]const u8) void {
    const had = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had);
    pipeDrain(m) catch |e| if (msg) |fmt| log.warn(fmt, .{@errorName(e)});
}

/// Queues `x` on the GPU without waiting for it.
pub fn submit(x: A) !void {
    try submitWith(x, &.{});
}

/// The hc split's three arrays and the prefetch prediction.
const max_ride = 4;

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

/// Command buffers the decode path has queued (one per `mlx_async_eval`); a test counts a pass's.
pub var async_evals: u64 = 0;

fn asyncEval(v: mlx.mlx_vector_array) !void {
    async_evals += 1;
    try mlx.check(mlx.mlx_async_eval(v));
}

fn gatherSorted(sc: *Scope, x: A, b: Bank, sidx: A) !A {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_gather_qmm(&o, x, b.w, b.s, none, none, sidx, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(4), "mxfp4", true, sc.s), &o);
}

/// A trellis shared expert at decode width is one expert of the fused chain (pair GEMV, mid and down, reduce):
/// the clamped SwiGLU stays in f32 registers. Null where the chain does not apply.
fn sharedFused(sc: *Scope, m: *const Model, ly: *const Layer, h: A) !?A {
    const rows = dim(h, 0);
    if (m.tap != null or rows > exl3.kernels.DECODE_ROWS_MAX) return null;
    const q = [3]Stq{ ly.shared[0].stq orelse return null, ly.shared[1].stq orelse return null, ly.shared[2].stq orelse return null };
    const r: c_int = @intCast(rows);
    const zero_ids: [exl3.kernels.DECODE_ROWS_MAX]i32 = @splat(0);
    const unit: [exl3.kernels.DECODE_ROWS_MAX]f32 = @splat(1);
    const zeros = try sc.ints(zero_ids[0..rows], &.{ 1, r, 1 });
    const ones = try sc.floats(unit[0..rows], &.{ 1, r, 1 });
    const x3 = try sc.reshape(h, &.{ 1, r, ci(dim(h, 1)) });
    const bank: exl3.Bank = .{ .gate = q[0].p, .up = q[1].p, .down = q[2].p };
    const y = try sc.keep(try exl3.moeClamped(sc.s, x3, bank, zeros, ones, q[0].dec, @intFromFloat(m.cfg.swiglu_limit)));
    return try sc.reshape(y, &.{ r, ci(dim(h, 1)) });
}

fn sharedExpert(sc: *Scope, m: *const Model, li: usize, ly: *const Layer, h: A) !A {
    if (try sharedFused(sc, m, ly, h)) |y| return y;
    var pair: [2]A = .{ none, none };
    const shared = try Lin.applyShared(sc, h, &.{ &ly.shared[0], &ly.shared[1] }, &pair);
    const g = if (shared) pair[0] else try ly.shared[0].apply(sc, h);
    const u = if (shared) pair[1] else try ly.shared[1].apply(sc, h);
    const act = try sc.astype(try clampedSwiglu(sc, g, u, m.cfg.swiglu_limit), m.act);
    try tapInput(m, li, .shared_act, act);
    return ly.shared[2].apply(sc, act);
}

/// Whether layer `li`'s experts are all resident, so its picks map to slots on the GPU and the host never reads them.
fn residentLayer(m: *const Model, li: usize) bool {
    if (li >= m.cfg.layers) return false;
    const hk = switch (m.experts) {
        .hook => |hk| hk,
        .resident => return false,
    };
    const f = hk.slot_map orelse return false;
    return f(hk.ctx, li, false).ctx != null;
}

/// Whether the layer's routed chain, queued from the cache map or mapped on a resident layer, writes the new
/// hyper-connection stream itself: a trellis layer of the backbone at decode width, where `hcExpand` is the kernel and
/// nothing reads the sum.
fn foldsExpand(m: *const Model, sh: *const Shared, li: usize, x1: A) bool {
    const rows = dim(x1, 0);
    const resident_or_dspark = if (li < m.cfg.layers)
        (sh.spec_on or (residentLayer(m, li) and m.layers[li].shared[0].stq != null)) and m.experts == .hook
    else
        m.dspark != null and m.layers[li].shared[0].stq != null;
    return !tp.on() and m.fused and mlx.streamIsGpu(m.s) and resident_or_dspark and sh.img.ctx == null and m.cfg.expert_dec != null and
        rows <= exl3.kernels.DECODE_ROWS_MAX and m.trace == null and m.tap == null and prof(m, rows) == null and
        kernels.hcExpandServes(x1) and mlx.mlx_array_dtype(x1) == m.act;
}

/// `r`: the router's picks, made in the caller's scope so the hc split they may carry outlives this one.
/// `ride`: arrays independent of the router (the FFN's hc split) that go out with its picks.
/// `expand`: the stream the sum is expanded into, which the route-spec queue and a resident layer take (`foldsExpand`);
/// the result is then the new stream.
fn moe(sc: *Scope, m: *const Model, li: usize, h: A, sh: *Shared, r: kernels.Routes, ride: []const A, expand: ?Expand) !A {
    const c = &m.cfg;
    const ly = &m.layers[li];
    const pf = prof(m, dim(h, 0));
    if (pf) |p| try p.mark(.router, &.{ r.idx, r.wts });
    if (expand) |e| if (!foldsExpand(m, sh, li, e.x)) return error.Dsv41ExpandNotFolded;
    if (c.expert_dec) |dec| {
        if (li >= c.layers) {
            return sc.astype(try stqRouted(sc, dec, @intFromFloat(c.swiglu_limit), &m.dspark.?.stq[li - c.layers], h, r.idx, r.wts, .{ .layer = .{ .m = m, .li = li, .expand = expand } }), m.act);
        }
        const hk = switch (m.experts) {
            .resident => return error.Dsv41StqExpertsStream,
            .hook => |hk| hk,
        };
        if (sh.spec_on) {
            const target = prefetchTarget(m, li, dim(h, 0));
            // Submitted ahead of the chain, with the picks, so the host's read of it waits for nothing but the router.
            // Without a prediction the host reads the picks only after the next layer is submitted: they leave with this layer's.
            const pred = if (target) |j| try predictLogits(sc, m, h, j) else none;
            var rode: [max_ride]A = undefined;
            @memcpy(rode[0..ride.len], ride);
            const rode_n = ride.len + @intFromBool(pred.ctx != null);
            if (pred.ctx != null) rode[ride.len] = pred;
            var q = try hk.spec.?.queue(hk.ctx, sc, li, h, r.idx, r.local, r.wts, .{ .layer = .{ .m = m, .li = li, .expand = expand } }, if (pred.ctx != null) rode[0..rode_n] else null);
            errdefer q.kept.deinit();
            const out = try sc.astype(q.out, m.act);
            sh.spec = .{ .li = li, .map = q.map, .h = sc.out(h), .idx = sc.out(q.idx), .wts = sc.out(r.wts), .kept = q.kept };
            if (pred.ctx != null) {
                sh.spec.?.pred = sc.out(pred);
                sh.spec.?.pred_layer = target.?;
            }
            return out;
        }
        // At decode widths the GPU runs the shared expert while the host reads the picks and fills the misses, and the
        // layer is only submitted: the next layer's picks depend on it, so their read is the one wait per layer.
        // On Cooler resident layers the host never reads the picks, so skip the per-layer CB split.
        const early = !m.sync_layers and dim(h, 0) <= exl3.kernels.DECODE_ROWS_MAX;
        if (early and !(mlx.engine.isStream(m.s) and residentLayer(m, li))) try submitWith(r.idx, ride);
        // A wide chunk's shared expert rides the routed launches when the trellis chain takes it there, and so does a
        // resident layer's at decode widths: no host read of its picks waits for a chain of its own to hide behind.
        const wide = m.tap == null and m.shared_fold and dim(h, 0) > exl3.kernels.DECODE_ROWS_MAX and ly.shared[0].stq != null;
        const rides = !wide and m.tap == null and pf == null and ly.shared[0].stq != null and residentLayer(m, li);
        const sy: SharedOp = if (wide) .{ .layer = .{ .m = m, .li = li } } else if (rides) .{ .layer = .{ .m = m, .li = li, .expand = expand } } else .{ .array = try sharedExpert(sc, m, li, ly, h) };
        if (sy == .array) {
            if (early) try submit(sy.array);
            if (pf) |p| try p.mark(.shared, &.{sy.array});
        }
        const host0 = if (pf != null and hk.host_ns != null) hk.host_ns.?(hk.ctx) else 0;
        const out = try sc.astype(try hk.apply(hk.ctx, sc, li, h, r.idx, r.wts, r.logits, r.local, sy), m.act);
        if (pf) |p| {
            try p.mark(.routed, &.{out});
            if (hk.host_ns) |f| p.hostShare(f(hk.ctx) - host0);
        }
        if (!early) try if (pipeOn(m, dim(h, 0))) submit(out) else mlx.check(mlx.mlx_array_eval(out));
        return out;
    }
    if (fusedOn(sc, m) and dim(h, 0) > 1 and c.dim % 8 == 0) return moeWide(sc, m, li, h, r, try sharedExpert(sc, m, li, ly, h));
    const y = if (li >= c.layers) try routedSum(sc, c, m.act, h, m.dspark.?.banks[li - c.layers], r.idx, r.wts) else if (m.tap) |t| try routedTapped(sc, m, t, li, h, r) else switch (m.experts) {
        .resident => |banks| try routedSum(sc, c, m.act, h, banks[li], r.idx, r.wts),
        .hook => |hk| try hk.apply(hk.ctx, sc, li, h, r.idx, r.wts, r.logits, r.local, null),
    };
    const sy = try sharedExpert(sc, m, li, ly, h);
    return sc.astype(try sc.add(y, try sc.astype(sy, .float32)), m.act);
}

/// The gated write of the n-gram rows into the stream `[L, hc, dim]`: `wkv` turns the rows into one key
/// per copy plus a shared value, and the gate is the sigmoid of the signed sqrt of a per-copy
/// normalized stream-key dot.
fn engramApply(sc: *Scope, m: *const Model, e: *const EngramLayer, x: A, rows: A) !A {
    const reshaped = try sc.reshape(rows, &.{ ci(dim(x, 0)), -1 });
    const wkv_in = if (mlx.mlx_array_dtype(reshaped) == m.act) reshaped else try sc.astype(reshaped, m.act);
    try tapInput(m, e.layer, .engram_in, wkv_in);
    const kv = try e.wkv.apply(sc, wkv_in);
    // One threadgroup a (row, copy) at any width: the op chain's f32 intermediates are ~670 MB each at 8192 rows.
    if (fusedOn(sc, m)) return kernels.engramGate(sc, x, kv, e.qk, m.cfg.eps);
    return engramGateOps(sc, &m.cfg, e.qk, x, kv);
}

/// `engramApply`, except on an image span's rows (`img`, none for text): the reference shuts their gate, so
/// they pass through. The image branch runs `engramApply` in a child scope so the unmasked `[L, hc, D]` copy
/// is freed before `attention` and `moe` run, keeping the layer's pool peak within `dsv41_wide_bytes`.
fn engramWrite(sc: *Scope, m: *const Model, e: *const EngramLayer, x: A, rows: A, img: A) !A {
    if (img.ctx == null) return engramApply(sc, m, e, x, rows);
    var sub = sc.child();
    defer sub.deinit();
    const y = try engramApply(&sub, m, e, x, rows);
    return sc.where(try sub.expand(try sub.expand(img, -1), -1), x, y);
}

/// `engramApply` after `wkv`, as the op chain.
pub fn engramGateOps(sc: *Scope, c: *const Config, qk: A, x: A, kv: A) !A {
    const L = dim(x, 0);
    const hc = c.hc_mult;
    const d = c.dim;
    const key_ = try sc.reshape(try sc.astype(try sc.slice(kv, -1, 0, hc * d), .float32), &.{ ci(L), ci(hc), ci(d) });
    const value = try sc.astype(try sc.slice(kv, -1, hc * d, (hc + 1) * d), .float32);
    const hf = try sc.astype(x, .float32);
    const eps = try sc.f(c.eps);
    const rs_h = try sc.op1(mlx.mlx_rsqrt, try sc.add(try sc.mean(try sc.op1(mlx.mlx_square, hf), -1, false), eps));
    const rs_k = try sc.op1(mlx.mlx_rsqrt, try sc.add(try sc.mean(try sc.op1(mlx.mlx_square, key_), -1, false), eps));
    const dot = try sc.mul(try sc.mul(try sc.sum(try sc.mul(try sc.mul(hf, qk), key_), -1, false), try sc.mul(rs_h, rs_k)), try sc.f(1.0 / @sqrt(@as(f32, @floatFromInt(d)))));
    const mag = try sc.op1(mlx.mlx_sqrt, try sc.maximum(try sc.op1(mlx.mlx_abs, dot), try sc.f(1e-6)));
    const gate = try sc.sigmoid(try sc.where(try sc.lt(dot, try sc.f(0)), try sc.op1(mlx.mlx_negative, mag), mag));
    return sc.astype(try sc.add(hf, try sc.mul(try sc.expand(gate, -1), try sc.expand(value, 1))), mlx.mlx_array_dtype(x));
}

const Pair = struct { x: A, pre: A };

const PendEx = struct {
    y: A,
    post: A,
    comb: A,

    fn deinit(self: PendEx) void {
        if (self.y.ctx != null) _ = mlx.mlx_array_free(self.y);
        if (self.post.ctx != null) _ = mlx.mlx_array_free(self.post);
        if (self.comb.ctx != null) _ = mlx.mlx_array_free(self.comb);
    }
};

const BlockOut = struct { x: A, pre: A, pend_ex: ?PendEx = null };

/// A stage's coefficients: the split, or the mixes `z` of a narrow stage, which splits them in the next stage's kernel
/// and in `split` only for a reader of the arrays.
const HcMix = struct {
    sp: ?qat_mod.Split = null,
    z: A = none,

    fn splitOnce(self: *HcMix, sc: *Scope, m: *const Model) !qat_mod.Split {
        self.sp = try self.split(sc, m);
        return self.sp.?;
    }

    fn split(self: HcMix, sc: *Scope, m: *const Model) !qat_mod.Split {
        if (self.sp) |s| return s;
        const c = &m.cfg;
        const s = try kernels.hcSplitZ(sc, self.z, c.hc_mult, c.hc_iters, try kernels.hcEps(sc, c.eps, c.hc_eps));
        return .{ .pre = s.pre, .post = s.post, .comb = s.comb };
    }
};

const HcPre = struct { mix: HcMix, h: A, x1: A };

/// The stream `hcExpand(x, y, prev.post, prev.comb)`, collapsed by `prev.pre`.
const HcPrev = struct { y: A, prev: HcMix };

/// The coefficients of the stream `x` (of `hcExpand(x, ex.y, previous post, previous comb)` with `ex`, returned as
/// `x1`) and its collapse by the previous pre (`cpre` without `ex`), rms-normed by `norm_w`: one stage kernel at a few
/// rows, the mix and norm kernels on a wide block, else the op chains.
fn hcPre(sc: *Scope, m: *const Model, x: A, ex: ?HcPrev, cpre: A, hc: *const Hc, norm_w: A) !HcPre {
    const c = &m.cfg;
    if (fusedOn(sc, m) and dim(hc.fn_w, 0) == (2 + c.hc_mult) * c.hc_mult and dim(x, 2) % 32 == 0) {
        const eps = try kernels.hcEps(sc, c.eps, c.hc_eps);
        const hw = kernels.HcWeights{ .fn_w = hc.fn_w, .scale = hc.scale, .base = hc.base };
        if (dim(x, 0) <= NARROW_ROWS) {
            if (mlx.engine.isStream(sc.s) and kernels.hcStageFastFits(x, hw) and (ex == null or (tp.on() and kernels.hcExpandProbed()))) {
                if (ex) |e| {
                    const s = try e.prev.split(sc, m);
                    const st = try kernels.hcStageFastEx(sc, x, e.y, s.post, s.comb, s.pre, norm_w, hw, eps);
                    return .{ .mix = .{ .z = st.z }, .h = st.h, .x1 = st.x1 };
                } else {
                    const st = try kernels.hcStageFast(sc, x, cpre, norm_w, hw, eps);
                    return .{ .mix = .{ .z = st.z }, .h = st.h, .x1 = st.x1 };
                }
            }
            const kex: ?kernels.HcExpand = if (ex) |e| blk: {
                const s_opt = e.prev.sp orelse if (dim(e.prev.z, 1) != (2 + c.hc_mult) * c.hc_mult) try e.prev.split(sc, m) else null;
                break :blk .{ .y = e.y, .prev = if (s_opt) |s| .{ .split = .{ .pre = s.pre, .post = s.post, .comb = s.comb } } else .{ .z = .{ .z = e.prev.z, .iters = c.hc_iters } } };
            } else null;
            const st = try kernels.hcStage(sc, x, kex, cpre, norm_w, hw, eps);
            return .{ .mix = .{ .z = st.z }, .h = st.h, .x1 = st.x1 };
        }
        const sp = if (ex) |e| try e.prev.split(sc, m) else null;
        const x1 = if (ex) |e| try hcExpand(sc, m, x, e.y, sp.?.post, sp.?.comb) else x;
        const nax = m.hc_mix_nax and mlx.mlx_array_dtype(x1) == .bfloat16 and kernels.hcMixNaxFits(c.hc_mult, dim(x1, 2), dim(hc.fn_w, 0));
        const z = if (nax) try kernels.hcMixNax(sc, x1, hw, eps) else try kernels.hcMix(sc, x1, hw, eps);
        const n = try kernels.hcNorm(sc, z, x1, if (sp) |s| s.pre else cpre, norm_w, c.hc_iters, eps);
        return .{ .mix = .{ .sp = .{ .pre = n.sp.pre, .post = n.sp.post, .comb = n.sp.comb } }, .h = n.h, .x1 = x1 };
    }
    const sp = if (ex) |e| try e.prev.split(sc, m) else null;
    const x1 = if (ex) |e| try hcExpand(sc, m, x, e.y, sp.?.post, sp.?.comb) else x;
    return .{ .mix = .{ .sp = try hcMixes(sc, m, x1, hc) }, .h = try sc.rms(try hcCollapse(sc, x1, if (sp) |s| s.pre else cpre), norm_w, c.eps), .x1 = x1 };
}

/// A block: attention, then the FFN, each between a collapse of the stream and an expand back. The
/// collapse weights an attention takes are the previous FFN's; the FFN's are this attention's. A DSpark stage
/// (`ds` its window of main rows) attends over those and its own block instead of a backbone window.
/// The attention of a joined layer: each request's rows over its own state and positions, as its own forward runs
/// them (its ride on its slice too), the outputs and the rides' splits joined in row order.
fn attentionRows(sc: *Scope, m: *const Model, li: usize, h: A, segs: []const AttnSeg, ride: ?RideSplit) !A {
    if (try attentionRowsJoined(sc, m, li, h, segs, ride)) |y| {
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
        const own: ?RideSplit = if (ride) |rs| .{ .z = try sc.slice(rs.z, 0, r0, r1), .out = &split, .x = try sc.slice(rs.x, 0, r0, r1), .expanded = &exp } else null;
        outs[i] = try attention(sc, m, sg.st, li, try sc.slice(h, 0, r0, r1), sg.p0, sg.sh, sg.span, own);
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

/// One request's rows in a joined layer (`extendRows`): its state, positions and pass, and where its rows sit.
const AttnSeg = struct { st: *State, p0: usize, sh: *Shared, span: usize, row: usize, rows: usize };

/// `segs`, when any, are the requests whose rows the layer joins: the attention runs per request, the rest over all rows.
fn block(sc: *Scope, m: *const Model, st: *State, li: usize, x: A, cpre: A, p0: usize, sh: *Shared, span: usize, ds: ?DsKeys, segs: []const AttnSeg) !Pair {
    const out = try blockWith(sc, m, st, li, x, null, cpre, p0, sh, span, ds, segs, false);
    return .{ .x = out.x, .pre = out.pre };
}

fn blockWith(sc: *Scope, m: *const Model, st: *State, li: usize, x: A, in_ex: ?HcPrev, cpre: A, p0: usize, sh: *Shared, span: usize, ds: ?DsKeys, segs: []const AttnSeg, defer_expand: bool) !BlockOut {
    const ly = &m.layers[li];
    var pa = try hcPre(sc, m, x, in_ex, cpre, &ly.hc_attn, ly.attn_norm);
    const x_attn = pa.x1;
    const h = pa.h;
    if (prof(m, dim(x_attn, 0))) |p| {
        const s = pa.mix.sp orelse qat_mod.Split{ .pre = pa.mix.z, .post = pa.mix.z, .comb = pa.mix.z };
        try p.mark(.hc_attn, &.{ h, s.pre, s.post, s.comb });
    }
    try tapInput(m, li, .attn_in, h);
    if (width_probe) |t| try t.put("attn_in_{d}", .{li}, h);
    if (m.trace) |t| {
        const sa = try pa.mix.split(sc, m);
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
        // The attention's rotation splits this stage's mixes beside itself, so the FFN stage reads the split.
        var rode: ?qat_mod.Split = null;
        const ride: ?RideSplit = if (pa.mix.sp == null) .{ .z = pa.mix.z, .out = &rode, .x = x_attn, .expanded = &expanded } else null;
        const o = if (ds) |d|
            try dsparkAttention(&asc, m, li, h, d, p0, ride)
        else if (segs.len > 0)
            try attentionRows(&asc, m, li, h, segs, ride)
        else
            try attention(&asc, m, st, li, h, p0, sh, span, ride);
        const o_sum = try tp.sum(&asc, o);
        if (rode) |r| pa.mix.sp = .{ .pre = try sc.keep(asc.out(r.pre)), .post = try sc.keep(asc.out(r.post)), .comb = try sc.keep(asc.out(r.comb)) };
        break :blk try sc.keep(asc.out(o_sum));
    };
    if (m.trace) |t| try t.put("attn_{d}", .{li}, a);
    if (width_probe) |t| try t.put("attn_{d}", .{li}, a);
    const rows = dim(x_attn, 0);
    const c = &m.cfg;
    const K = ly.top_k;
    const seg_max_rows: usize = if (expanded) 4 else 6;
    const seg_ok = tp.on() and fusedOn(sc, m) and sh.img.ctx == null and rows <= seg_max_rows and
        m.trace == null and m.tap == null and width_probe == null and prof(m, rows) == null and
        pa.mix.sp != null and (li >= c.layers or residentLayer(m, li)) and
        kernels.segFfnInServes(sc.s, rows, c.dim, c.experts, K, c.hc_mult, dim(ly.hc_ffn.fn_w, 0), x_attn, ly.ffn_norm, ly.gate_w);
    const ffn_in: struct { x1: A, h2: A, r: kernels.Routes, sf: qat_mod.Split } = if (seg_ok) blk: {
        const sa = pa.mix.sp.?;
        var bias = ly.gate_bias;
        if (li < c.layers and rows <= exl3.kernels.DECODE_ROWS_MAX) switch (m.experts) {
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
        const map = if (li < c.layers) switch (m.experts) {
            .hook => |hk| if (hk.slot_map) |f| f(hk.ctx, li, sh.spec_on) else none,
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
        break :blk .{
            .x1 = sfi.x1,
            .h2 = sfi.h2,
            .r = sfi.routes,
            .sf = .{ .pre = sfi.split.pre, .post = sfi.split.post, .comb = sfi.split.comb },
        };
    } else blk: {
        const pf = if (expanded) try hcPre(sc, m, a, null, pa.mix.sp.?.pre, &ly.hc_ffn, ly.ffn_norm) else try hcPre(sc, m, x_attn, .{ .y = a, .prev = pa.mix }, none, &ly.hc_ffn, ly.ffn_norm);
        var mix = pf.mix;
        const x1_p = pf.x1;
        const h2_p = pf.h;
        if (prof(m, rows)) |p| {
            const s = try mix.splitOnce(sc, m);
            try p.mark(.hc_ffn, &.{ h2_p, x1_p, s.pre, s.post, s.comb });
        }
        try tapInput(m, li, .ffn_in, h2_p);
        if (m.trace) |t| try t.put("ffn_in_{d}", .{li}, h2_p);
        if (width_probe) |t| try t.put("ffn_in_{d}", .{li}, h2_p);
        if (sh.img.ctx == null) if (try ffnDecode(sc, m, li, h2_p, x1_p, &mix)) |x2| return .{ .x = sc.out(x2), .pre = sc.out(mix.sp.?.pre) };
        const r_p = try router(sc, m, li, h2_p, sh.img, &mix, sh.spec_on);
        const sf_p = try mix.splitOnce(sc, m);
        break :blk .{ .x1 = x1_p, .h2 = h2_p, .r = r_p, .sf = sf_p };
    };
    const x1 = ffn_in.x1;
    const h2 = ffn_in.h2;
    const r = ffn_in.r;
    const sf = ffn_in.sf;
    const folded = foldsExpand(m, sh, li, x1);
    expands_folded += @intFromBool(folded);
    const y = blk: {
        var fsc = sc.child();
        defer fsc.deinit();
        const expand: ?Expand = if (folded) .{ .x = x1, .post = sf.post, .comb = sf.comb } else null;
        const y_raw = try moe(&fsc, m, li, h2, sh, r, &.{ sf.pre, sf.post, sf.comb }, expand);
        break :blk try sc.keep(fsc.out(try tp.sum(&fsc, y_raw)));
    };
    if (sh.spec) |*u| {
        u.x1 = sc.out(x1);
        u.post = sc.out(sf.post);
        u.comb = sc.out(sf.comb);
        u.pre = sc.out(sf.pre);
    }
    if (m.trace) |t| try t.put("ffn_{d}", .{li}, y);
    if (width_probe) |t| try t.put("ffn_{d}", .{li}, y);
    if (defer_expand and !folded) {
        return .{
            .x = sc.out(x1),
            .pre = sc.out(sf.pre),
            .pend_ex = .{ .y = sc.out(y), .post = sc.out(sf.post), .comb = sc.out(sf.comb) },
        };
    }
    return .{ .x = sc.out(if (folded) y else try hcExpand(sc, m, x1, y, sf.post, sf.comb)), .pre = sc.out(sf.pre) };
}

// ── the forward ──────────────────────────────────────────────────────────

fn appendStateArrays(gpa: std.mem.Allocator, ev: *std.ArrayList(A), ls: *const LState) !void {
    try ev.append(gpa, ls.win.buf.array);
    for ([_]?Rows{ ls.comp, ls.idx_k }) |rows_| if (rows_) |r| {
        if (r.buf.array.ctx != null) try ev.append(gpa, r.buf.array);
        if (r.sbuf.array.ctx != null) try ev.append(gpa, r.sbuf.array);
    };
    if (ls.pend_kv.ctx != null) try ev.append(gpa, ls.pend_kv);
    if (ls.pend_gate.ctx != null) try ev.append(gpa, ls.pend_gate);
}

fn appendVerifyArrays(gpa: std.mem.Allocator, ev: *std.ArrayList(A), st: *const State, li: usize) !void {
    const v = st.verify orelse return;
    if (v.pend_kv[li].ctx != null) try ev.append(gpa, v.pend_kv[li]);
    if (v.pend_gate[li].ctx != null) try ev.append(gpa, v.pend_gate[li]);
}

/// A slot's DeepSeek request: the decode state while the request runs. At one row one state is resident: the request
/// takes the model's parked one at its first forward and parks it again at its end, so the next turn rolls back onto it.
/// With joined rows it runs a seat's conversation (`takeSeat`) and parks the state on that seat at its end.
pub const Request = struct {
    state: ?State = null,
    /// The model the request is bound to while it holds the state.
    model: ?*Model = null,
    /// The seat whose conversation it runs (`Model.seats`); null at one row, and for a request no seat was free for.
    seat: ?u8 = null,
    /// With joined rows and no seat, the position its restore took from a stored entry: the rows below it are that
    /// entry's, so the SSD tier links them (a seat's record and a one-row load's keep it, `dsv41_prefix.Live.base`).
    rows_base: usize = 0,
    pending_turn: arch_seats.Turn = .{},
    logits_fixed: [2]?A = .{ null, null },
    logits_turn: u1 = 0,
    pick_fixed: [2]?A = .{ null, null },
    pick_turn: u1 = 0,
    tp_led: bool = false,

    pub fn init(_: std.mem.Allocator, _: usize) !Request {
        return .{};
    }

    fn dropRemote(self: *Request) void {
        if (!self.tp_led) return;
        self.tp_led = false;
        if (!tp.canLeadLive()) return;
        const rid: u64 = @intFromPtr(self);
        if (rid != 0) tp.lead(.drop_req, .{ .pos = @truncate(rid), .arg = @truncate(rid >> 32) }, &.{}) catch {};
    }

    /// Parks the state on the model it came from; a request never bound frees its own.
    pub fn deinit(self: *Request) void {
        self.dropRemote();
        self.trimReserve();
        if (self.seat) |i| if (self.model) |m| if (i < m.seats.len and m.seats[i].holder == self) self.parkSeat(m);
        self.park();
        if (self.state) |*st| st.deinit();
        self.state = null;
        for (&self.logits_fixed) |*b| if (b.*) |a| {
            _ = mlx.mlx_array_free(a);
            b.* = null;
        };
        self.logits_turn = 0;
        for (&self.pick_fixed) |*b| if (b.*) |a| {
            _ = mlx.mlx_array_free(a);
            b.* = null;
        };
        self.pick_turn = 0;
    }

    /// Drops this request's decode state cleanly (draining any in-flight pipelined layers first).
    pub fn dropState(self: *Request) void {
        if (self.model) |m| drainQuietly(m, null);
        if (self.state) |*st| st.deinit();
        self.state = null;
    }

    /// The request ended: its state is the model's again, on its seat with joined rows. A joined request that holds no
    /// seat keeps no record, so its state goes with it.
    pub fn reset(self: *Request) void {
        self.endLease();
        self.trimReserve();
        self.logits_turn = 0;
        if (self.model) |m| if (m.serves_rows) self.parkSeat(m);
        self.pending_turn = .{};
        self.park();
        self.dropRemote();
    }

    /// Gives the state back to the seat it was taken from, for the conversation's next turn.
    fn parkSeat(self: *Request, m: *Model) void {
        const seat = &m.seats[self.seat orelse return];
        std.debug.assert(seat.holder == self);
        self.endLease();
        // A failed wait still empties the ring, so nothing in flight reads the state where it moves from.
        drainQuietly(m, "[dsv41] a pipelined layer failed as its request ended: {s}\n");
        if (m.bound == self) m.bound = null;
        self.seat = null;
        self.model = null;
        self.pending_turn = .{};
        seat.holder = null;
        // An empty state (`st.n == 0`) parks nothing; a verify left open is its request's.
        if (self.state) |*st| {
            if (st.n == 0) {
                st.deinit();
                self.state = null;
            } else {
                st.dropVerify();
            }
        }
        seat.req.state = self.state;
        self.state = null;
        if (seat.req.state != null) {
            m.seat_clock += 1;
            seat.used = m.seat_clock;
        } else {
            seat.turn = .{};
        }
    }

    pub fn residentBytes(self: *const Request) u64 {
        const st = &(self.state orelse return 0);
        if (st.points != null or (self.model != null and self.model.?.onEngine())) return store_mod.heldBytes(st);
        return stateBytes(st);
    }

    pub fn position(self: *const Request) usize {
        return if (self.state) |st| st.n else 0;
    }

    /// A request that ends gives its lease back: the next decode-width forward reads the pools back.
    fn endLease(self: *const Request) void {
        const m = self.model orelse return;
        if (m.lessee == self) m.lessee = null;
    }

    /// The rows the request's stores were made for past those it used go back as it ends (`bindRequest`), whether it ran
    /// to its last row or stopped early: what parks on the model or stays for the slot is the rows it used and a
    /// sixteenth over, as a restore leaves them (`Rows.reserve`).
    fn trimReserve(self: *Request) void {
        const m = self.model orelse return;
        const st = &(self.state orelse return);
        const had = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had);
        drainQuietly(m, "[dsv41] a pipelined layer failed as its request ended: {s}\n");
        const cap = mlx.engine.uncapped();
        defer mlx.engine.capped(cap);
        const owned = mlx.engine.widePhase();
        defer owned.end();
        st.reach = 0;
        for (st.layers) |*ls| for ([_]*?Rows{ &ls.comp, &ls.idx_k }) |slot| if (slot.*) |*rows| {
            rows.goal = 0;
            rows.trim(stateStream(m)) catch |e| log.warn("[dsv41] a row store was not trimmed as its request ended: {s}\n", .{@errorName(e)});
        };
    }

    fn park(self: *Request) void {
        self.endLease();
        const m = self.model orelse return;
        // A failed wait still empties the ring, so nothing in flight reads the state where it moves from.
        drainQuietly(m, "[dsv41] a pipelined layer failed as its request ended: {s}\n");
        if (m.bound == self) m.bound = null;
        self.model = null;
        var st = self.state orelse return;
        self.state = null;
        // A joined request reaches here with no seat (`parkSeat` took a seated one's state): nothing keeps its record.
        if (m.serves_rows) return st.deinit();
        // The bound request held the one resident state, so the model parked none (`bind`).
        if (m.dec_state != null) @panic("dsv41: two decode states resident at one row");
        // One that never ran parks nothing.
        if (st.n == 0) return st.deinit();
        st.dropVerify();
        m.dec_state = st;
    }
};

/// A conversation a load that joins rows keeps live between its turns: the state its last request left, which the
/// next turn's request takes over (`takeSeat`). The cache keeps each seat's record (`dsv41_prefix.Lives`).
pub const Seat = struct {
    /// Holds the state while no slot request runs it, and is lent where the model reads it parked (a flush).
    req: Request = .{},
    /// The slot request running the seat's conversation.
    holder: ?*Request = null,
    /// `Model.seat_clock` when it was last taken or parked.
    used: u64 = 0,
    /// The last request seated here (`dsv41_prefix.seatRequest`).
    turn: arch_seats.Turn = .{},
};

/// Fixes the load's seats: `n` conversations stay live between their turns (a load that joins rows: its
/// `max_concurrent`).
pub fn setSeats(m: *Model, n: usize) !void {
    std.debug.assert(m.seats.len == 0);
    const seats = try m.gpa.alloc(Seat, @min(n, arch_seats.max));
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
    drainQuietly(m, "[dsv41] a pipelined layer failed as a parked state was released: {s}\n");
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
    try pipeDrain(m);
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
    const was: Lent = .{ .m = m, .was = m.bound, .was_own = m.own_lent };
    m.bound = r;
    m.own_lent = false;
    return was;
}

/// The model runs its own state until `end`: with joined rows, what a forward that carries no slot request runs.
pub fn lendOwn(m: *Model) Lent {
    const was: Lent = .{ .m = m, .was = m.bound, .was_own = m.own_lent };
    m.bound = null;
    m.own_lent = true;
    return was;
}

/// A forward's scope over the request its context carries (`bind`); with none, the state lent around it, else the model's
/// own. With joined rows it ends with the forward (`Lent.endForward`); at one row the bound request stays bound.
pub fn enterForward(m: *Model, r: ?*Request) !Lent {
    const was: Lent = .{ .m = m, .was = m.bound, .was_own = m.own_lent };
    if (r) |req| try bind(m, req) else if (m.serves_rows and m.bound == null) m.own_lent = true;
    return was;
}

/// `lend` of a load that joins rows, for the request a forward context or a slot carries; null at one row, where the
/// bound request is the one running, or with no request.
pub fn lendFor(m: *Model, r: ?*Request) ?Lent {
    if (!m.serves_rows) return null;
    return lend(m, r orelse return null);
}

pub const Lent = struct {
    m: *Model,
    was: ?*Request,
    was_own: bool = false,

    pub fn end(self: Lent) void {
        self.m.bound = self.was;
        self.m.own_lent = self.was_own;
    }

    /// `end` of a forward's scope (`enterForward`): only joined rows close it.
    pub fn endForward(self: Lent) void {
        if (self.m.serves_rows) self.end();
    }
};

/// A load that joins rows reads a state only where one is lent, so a hook that lends none reads no other request's.
pub fn checkLent(m: *const Model) !void {
    if (m.serves_rows and m.bound == null and !m.own_lent) return error.Dsv41StateNotLent;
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
    try store_mod.reserveState(st, &m.cfg, m.act, m.dspark != null, m.onEngine(), reach, stateStream(m));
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
    if (m.onEngine()) try store_mod.ensureFixedOwners(st, &m.cfg, m.act, m.dspark != null, s);
    for (st.layers, 0..) |*ls, li| {
        const r = m.layers[li].ratio;
        if (r == 0) continue;
        const add = (st.n + n) / r - st.n / r;
        if (add == 0) continue;
        inline for (.{ &ls.comp, &ls.idx_k }) |opt| if (opt.*) |*rows| {
            if (rows.used + add > rows.cap) {
                store_mod.store_grows += 1;
                const cap = rows.pagedCap(cfg_mod.grownRows(rows.cap, rows.used, add, rows.goal), s);
                try rows.growTo(cap, s, true);
            }
        };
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
    if (m.onEngine()) {
        try store_mod.reserveState(st, &m.cfg, m.act, m.dspark != null, true, end, stateStream(m));
        if (m.bound) |r| if (m.logits_fixed[0] != null) try m.makeRequestLogits(r);
        return;
    }
    for (st.layers, 0..) |*ls, li| {
        const goal: usize = @intCast(m.cfg.storeRows(li, end));
        if (ls.comp) |*rows| try rows.bind(goal, stateStream(m));
        if (ls.idx_k) |*rows| try rows.bind(goal, stateStream(m));
    }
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
    return &at.*.?;
}

pub fn resetState(m: *Model) void {
    // Reached only through a bound forward or a hook that checked its lend.
    const at = liveSlot(m) catch @panic("dsv41: a state reset with no state lent (Dsv41StateNotLent)");
    // Layers in flight read the state about to be freed.
    drainQuietly(m, null);
    m.dropAhead();
    if (at.*) |*st| st.deinit();
    at.* = null;
    if (m.bound) |r| r.rows_base = 0;
}

/// Every decode width a request can take (1..16 rows, after a short prefill so compressed rows exist), with DSpark a
/// draft and a verify of every width from one row to the block, and the prefill paths, run once on a throwaway state: a row count is a
/// template arg of the row kernels, so each variant compiles here instead of inside a request. Leaves no state.
pub fn warmKernels(m: *Model) !void {
    return warmKernelsFor(m, .all);
}

/// What a warm runs: everything, or only the forwards on MLX, when the engine's pipelines come from a manifest.
pub const WarmScope = enum { all, mlx };

pub fn warmKernelsFor(m: *Model, scope: WarmScope) !void {
    resetState(m);
    defer resetState(m);
    var ids: [exl3.kernels.DECODE_ROWS_MAX]u32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast(i % m.cfg.vocab);
    // With decode on the engine, MLX runs no forward, so only the engine's decode widths are warmed.
    if (!m.onEngine()) {
        // The first steps hold one compressed row a layer: an input under 8 elements binds as another library.
        for ([_]usize{ 1, 1, 2 }) |w| try warmRun(try extend(m, ids[0..w], .last));
        for (1..ids.len + 1) |w| try warmRun(try extend(m, ids[0..w], .last));
        // A round of one row is the plain step between drafted rounds: it takes the rows' arm of the trunk linears, which
        // a one-row forward outside a round does not. A copy round is wider than the block, up to the ring's slack.
        if (m.dspark != null) for (1..cfg_mod.ring_slack + 1) |w| try warmRound(m, ids[0], w);
    } else if (scope == .all) try warmOwn(m, ids[0], .both);
    // The prefill path: a chunk past the window runs CED and its 256 rows fill 8 GEMM windows (an input of 8 binds as a
    // device array), a narrower chunk runs every layer over 2 windows; at the context they leave a decode step's rows
    // span two attention splits.
    resetState(m);
    var wide: [256]u32 = undefined;
    for (&wide, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % m.cfg.vocab);
    const n = @min(wide.len, m.cfg.max_pos / 4);
    // Where prefill is the engine's, MLX runs no forward at all: with the engine's pipelines read from a manifest there
    // is nothing left to warm, and without one these chunks run on the engine and leave the state its other warms
    // start from.
    if (m.onEngine() and scope == .mlx) return;
    // The last is the held-back span a prompt's last forward runs (`prefill_plan.ssmSnapshotBackoff` + its last token).
    const bm64: usize = if (m.cfg.trunk_dec == null and n >= 64) 64 else 0;
    const wide_ws = [_]usize{ n, bm64, n / 6, @import("../prefill_plan.zig").SSM_SNAPSHOT_BACKOFF + 1 };
    {
        const armed = m.arm(.prefill);
        defer armed.end();
        for (wide_ws, 0..) |w, wi| {
            if (w == 0) continue;
            var dup = false;
            for (wide_ws[0..wi]) |prev| {
                if (prev == w) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            const was = if (m.onEngine()) ownBegin(m) else m.s;
            try warmBudget(m, w);
            const chunk = extend(m, wide[0..w], .last);
            if (m.onEngine()) ownEnd(m, was);
            try warmRun(try chunk);
        }
    }
    if (!m.onEngine() and m.cfg.trunk_dec == null) {
        try @import("../fp8_int8_nax.zig").warmMlxKernels(m.s, .{ .dtype = m.act, .mxfp8_dense = true });
    }
    if (!m.onEngine()) {
        for ([_]usize{ 1, 6 }) |w| try warmRun(try extend(m, ids[0..w], .last));
        if (m.dspark != null) try warmRound(m, ids[0], m.cfg.dspark.block + 1);
    }
    // The engine's kernels have one signature each, so the widths it ran above are not other pipelines here.
    if (m.onEngine() and scope == .all) {
        try warmOwnFills(m, ids[0]);
        try warmOwnBlocks(m, ids[0]);
        try warmOwnLong(m, ids[0]);
        try warmOwnCapture(m);
        try warmOwnImages(m);
        try warmOwnStream(m);
        try warmOwnRows(m, ids[0]);
    }
}

/// A load that joins rows (`serves_rows`): one `.rows` forward at every width it joins. Past the verify widths those
/// take pipelines of their own row count, which only a DSpark round's warm reaches otherwise.
fn warmOwnRows(m: *Model, t1: u32) !void {
    if (!m.serves_rows) return;
    var reqs: [16]Request = @splat(.{});
    defer for (&reqs) |*r| r.deinit();
    const most = m.servedJoinedRows();
    if (most > reqs.len) return error.Dsv41RowsWidth;
    const was = ownBegin(m);
    defer ownEnd(m, was);
    const ids = [1]u32{t1};
    for (reqs[0..most]) |*r| {
        const scope = try enterForward(m, r);
        defer scope.endForward();
        try warmBudget(m, 1);
        try warmRun(try extend(m, &ids, .last));
    }
    var segs: [16]Seg = undefined;
    var seqs: [16]u64 = undefined;
    for (2..most + 1) |n| {
        for ([_]bool{ false, true }) |nax| {
            if (nax and (n <= @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX)) or !m.dspark_exact or !exl3.kernels.gemmNaxOn())) continue;
            for (segs[0..n], seqs[0..n], reqs[0..n]) |*sg, *seq, *r| {
                sg.* = .{ .request = r, .ids = &ids };
                seq.* = r.position() + 1;
            }
            const push = m.pushRowsLmHeadNax(if (nax) true else null);
            defer push.end();
            const armed = m.arm(.rows);
            defer armed.end();
            dsv41_borrow.enterWarmRowsMlx(seqs[0..n], &m.cfg);
            try warmRun(try extendRows(m, segs[0..n]));
        }
    }
    // A load whose plans hold its grouped DSpark ticks makes their pipelines from the plans' own probes, with no
    // forward.
    if (try @import("dsv41_plan.zig").makeGroupPipelines(m, m.gpa)) return;
    if (m.dspark != null and most >= 2) {
        // Off the plans, in the wide region: grouped DSpark `draftBatch` for every total draft width `2..most`,
        // plus one grouped multi-row verify and `finishVerifyJoined`.
        const block_max: usize = m.cfg.dspark.block;
        var rptrs_buf: [16]*Request = undefined;
        var t1s_buf: [16]u32 = undefined;
        var widths_buf: [16]u32 = undefined;
        var drafts_buf: [16]Draft = undefined;
        for (2..most + 1) |total_b| {
            const k: usize = @max(2, (total_b + block_max - 1) / @max(block_max, 1));
            if (k > most) continue;
            var rem = total_b;
            for (0..k) |i| {
                const slots_left = k - i;
                const w = @min(block_max, (rem + slots_left - 1) / slots_left);
                rptrs_buf[i] = &reqs[i];
                t1s_buf[i] = t1;
                widths_buf[i] = @intCast(w);
                rem -= w;
            }
            const armed = m.arm(.rows);
            defer armed.end();
            dsv41_borrow.enterWarmRowsMlx(seqs[0..k], &m.cfg);
            try draftBatch(m, rptrs_buf[0..k], t1s_buf[0..k], widths_buf[0..k], .conf, drafts_buf[0..k]);
            for (drafts_buf[0..k]) |*d| d.deinit();
        }
        if (most >= 4 and cfg_mod.ring_slack >= 2) {
            var rptrs: [2]*Request = .{ &reqs[0], &reqs[1] };
            const v_ids = [2]u32{ t1, t1 };
            try beginVerifyReq(m, &reqs[0], 2);
            errdefer dropVerifyReq(&reqs[0]);
            try beginVerifyReq(m, &reqs[1], 2);
            errdefer dropVerifyReq(&reqs[1]);
            const v_segs = [2]Seg{ .{ .request = &reqs[0], .ids = &v_ids }, .{ .request = &reqs[1], .ids = &v_ids } };
            const v_seqs = [2]u64{ reqs[0].position() + 2, reqs[1].position() + 2 };
            const armed = m.arm(.rows);
            defer armed.end();
            dsv41_borrow.enterWarmRowsMlx(&v_seqs, &m.cfg);
            try warmRun(try extendRows(m, &v_segs));
            try finishVerifyJoined(m, &rptrs, &.{ 0, 1 });
        }
    }
}

/// The engine's pipelines of a restore point's copies, one per dtype the state's rows have. A layer's open pooling
/// group holds the position's remainder by its ratio, so no row where the ratio divides it: the point is taken where
/// the warm forwards left the state and one row on, and each open group holds a row at one of the two.
pub fn warmOwnCapture(m: *Model) !void {
    const slots = try m.gpa.alloc(Slot, slotCount(m));
    defer m.gpa.free(slots);
    @memset(slots, nil_slot);
    defer for (slots) |*sl| freeSlot(sl);
    try captureState(m, slots);
    {
        const was = ownBegin(m);
        defer ownEnd(m, was);
        try warmBudget(m, 1);
        try warmRun(try extend(m, &.{0}, .last));
    }
    for (slots) |*sl| freeSlot(sl);
    @memset(slots, nil_slot);
    try captureState(m, slots);
}

/// The engine's kernels of a step over 131072 keys or more, a context the load cannot build: the one-row index scan
/// on the matrix units, by lowering the key count it starts at for one step, and the split top-k, launched on scores
/// of its own (its pipelines take no row or key count).
fn warmOwnLong(m: *Model, t1: u32) !void {
    const was = ownBegin(m);
    defer ownEnd(m, was);
    const keys = m.index_nax_keys;
    m.index_nax_keys = 0;
    defer m.index_nax_keys = keys;
    try warmBudget(m, 1);
    try warmRun(try extend(m, &.{t1}, .last));
    var sc = m.scope();
    defer sc.deinit();
    const k: usize = m.cfg.index_topk;
    if (k == 0) return;
    const picks = try kernels.topkIndicesSplit(&sc, try sc.zeros(&.{ 1, ci(kernels.topk_splits * k) }, .float32), k, kernels.topk_splits);
    try evalAll(&.{picks});
}

/// The engine's draft at every fill of the stages' windows under a full one, over the rows the state already holds.
/// A stage's attention is MLX's matmul and sum over the rows its window holds, and MLX picks their kernels by that
/// count: a prompt shorter than the window drafts at fills a longer one never shows.
fn warmOwnFills(m: *Model, t1: u32) !void {
    if (m.dspark == null) return;
    const st = try ensureState(m);
    const full = st.n;
    defer st.n = full;
    const was = ownBegin(m);
    defer ownEnd(m, was);
    for (1..@min(full, m.cfg.window)) |fill| {
        st.n = fill;
        try warmBudget(m, 1);
        var d = try draftHeads(m, t1, .conf);
        d.deinit();
        // Keep the `window`-loop warm to full `dspark.block` + `short_drafts` to avoid multiplying cold-warm cost across
        // every clamped width: on release NAX (`attnDsparkNax`), both `B` and `nw` are runtime `meta` args and `warmRound`
        // already warms every solo draft width `1..dspark.block`.
        if (m.cfg.dspark.block > @import("../drafter_rows.zig").Policy.short_drafts) {
            var short = try draftMeasured(m, t1, .conf, @import("../drafter_rows.zig").Policy.short_drafts, null);
            short.deinit();
        }
    }
}

/// The kernels a lent layer's wide route makes and a forward over resident pools does not: a prefill that does not fit
/// the free memory lends decoder pools, and a lent layer reads through the union workspace, so its router is the plain
/// split launch (a resident layer's maps slots in the launch) and its gate and up planes are combined at the expert
/// width. Each pipeline is keyed by template values and dtypes, never by rows, so one row of zeros makes the request's:
/// no forward runs, no pool is lent and nothing is read.
pub fn warmLentRoutes(m: *Model) !void {
    const c = &m.cfg;
    const was = ownBegin(m);
    defer ownEnd(m, was);
    var sc = m.scope();
    defer sc.deinit();
    if (fusedOn(&sc, m) and c.experts <= 1024) {
        // A router launch is keyed by its pick count; layers of one count share it.
        var seen: u64 = 0;
        for (m.layers[0..c.layers]) |*ly| {
            if (ly.top_k >= 64 or seen & (@as(u64, 1) << @intCast(ly.top_k)) != 0) continue;
            seen |= @as(u64, 1) << @intCast(ly.top_k);
            const hc: c_int = @intCast(c.hc_mult);
            const logits = try sc.zeros(&.{ 1, ci(c.experts) }, .float32);
            const bias = try sc.zeros(&.{ 1, ci(c.experts) }, .float32);
            const z = try sc.zeros(&.{ 1, (2 + hc) * hc }, .float32);
            const eps = try kernels.hcEps(&sc, c.eps, c.hc_eps);
            const rs = try kernels.routeSplit(&sc, logits, bias, ly.top_k, c.norm_topk and ly.top_k > 1, c.route_scale, z, c.hc_mult, c.hc_iters, eps);
            try mlx.check(mlx.mlx_array_eval(rs.routes.idx));
        }
    }
    try exl3.rate_groups.warmCombine(m.s, ci(c.moe_inter));
}

/// The engine's decode kernels of the block indexer, which a request reaches only where its context holds more
/// candidate blocks than a query keeps (past 16k tokens on the release pack). The load runs them at a context it can
/// afford by keeping fewer blocks: the count is no kernel's template value, so the pipelines are the request's.
fn warmOwnBlocks(m: *Model, t1: u32) !void {
    const c = &m.cfg;
    if (c.cand_source < 0 or c.cand_block_size == 0) return;
    const kept = c.cand_blocks;
    // The fewest blocks that leave `candidateBlockIds` its arm.
    const few = c.index_topk / c.cand_block_size + 1;
    const rows = (@as(usize, few) + 2) * c.cand_block_size * m.ratio(@intCast(c.cand_source));
    if (few >= kept or rows == 0 or rows + cfg_mod.ring_slack * 40 > c.max_pos) return;
    c.cand_blocks = few;
    defer c.cand_blocks = kept;
    resetState(m);
    const ctx = try m.gpa.alloc(u32, rows);
    defer m.gpa.free(ctx);
    for (ctx, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % c.vocab);
    // The context is a prefill chunk: the engine's where prefill is, as in a request.
    const was = if (m.onEngine()) ownBegin(m) else m.s;
    try warmBudget(m, rows);
    const chunk = extend(m, ctx, .last);
    if (m.onEngine()) ownEnd(m, was);
    try warmRun(try chunk);
    // The indexer's kernels are the same under either schedule of the routed chains.
    try warmOwn(m, t1, .queued);
}

/// The engine's kernels of a chunk whose index top-k streams over key tiles (`indexStream`), which a prompt reaches
/// only past `index_stream_tile` keys. The load runs one such chunk at a context it can afford, with the smallest tile
/// and, as `warmOwnBlocks`, fewer blocks kept: neither count is a kernel's template value.
fn warmOwnStream(m: *Model) !void {
    const c = &m.cfg;
    if (!m.onEngine()) return;
    const tile = indexStreamTileMin(m);
    var r_min: usize = std.math.maxInt(usize);
    var r_max: usize = 0;
    for (m.layers, 0..) |*l, li| if (l.idx != null) {
        r_min = @min(r_min, m.ratio(li));
        r_max = @max(r_max, m.ratio(li));
    };
    if (r_max == 0) return;
    const kept = c.cand_blocks;
    const bs: usize = if (c.cand_source >= 0) c.cand_block_size else 0;
    const few = if (bs > 0) @min(kept, c.index_topk / c.cand_block_size + 1) else kept;
    const block_rows = if (bs > 0) (@as(usize, few) + 2) * bs * m.ratio(@intCast(c.cand_source)) else 0;
    const rows = @min(c.max_pos, @max((2 * tile + 1) * r_max, block_rows));
    // No layer of this context holds a second tile of keys: nor does a prompt's.
    if (rows / r_min <= tile) return;
    c.cand_blocks = few;
    defer c.cand_blocks = kept;
    const served = m.index_stream_tile;
    m.index_stream_tile = tile;
    defer m.index_stream_tile = served;
    resetState(m);
    const ctx = try m.gpa.alloc(u32, rows);
    defer m.gpa.free(ctx);
    for (ctx, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % c.vocab);
    const was = ownBegin(m);
    defer ownEnd(m, was);
    try warmBudget(m, rows);
    try warmRun(try extend(m, ctx, .last));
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

/// The forwards a request runs on the engine of our own, whose pipelines are its own to compile: a one-row step and,
/// with DSpark, a draft and a verify of every block width.
fn warmOwn(m: *Model, t1: u32, schedules: enum { both, queued }) !void {
    const was = ownBegin(m);
    defer ownEnd(m, was);
    const queued = m.route_spec;
    defer m.route_spec = queued;
    // A pass that rebuilt too many layers stops queueing its routed chains and takes the waiting schedule's kernels.
    const arms = [_]bool{ queued, false };
    for (arms[0..if (schedules == .both) 2 else 1]) |spec| {
        m.route_spec = spec;
        for (0..2) |_| {
            try warmBudget(m, 1);
            try warmRun(try extend(m, &.{t1}, .last));
        }
        // Without a drafter no verify warms the narrow widths a prompt's tail or a cached turn's last forward takes;
        // a short prompt's first forward also meets a state of no compressed row or one, which takes other kernels.
        if (m.dspark == null) {
            const tail: [exl3.kernels.DECODE_ROWS_MAX]u32 = @splat(t1);
            for (2..tail.len + 1) |w| {
                try warmBudget(m, w);
                try warmRun(try extend(m, tail[0..w], .last));
            }
            for (0..2) |lead| for (2..tail.len + 1) |w| {
                resetState(m);
                if (lead > 0) {
                    try warmBudget(m, lead);
                    try warmRun(try extend(m, tail[0..lead], .last));
                }
                try warmBudget(m, w);
                try warmRun(try extend(m, tail[0..w], .last));
            };
            resetState(m);
        }
        if (m.dspark != null) for (1..cfg_mod.ring_slack + 1) |w| try warmRound(m, t1, w);
        // A round whose rows fall on two sides of an attention split step launches them apart, on pipelines that carry
        // its row count: no context of the warm reaches a step, so the rounds are told to.
        if (m.dspark != null) {
            m.attn_apart = true;
            defer m.attn_apart = false;
            for (2..cfg_mod.ring_slack + 1) |w| try warmRound(m, t1, w);
        }
    }
}

/// A DSpark draft from `t1` and a verify of `w` rows, all kept: the draft's, and past the block its last one again,
/// as a copy round's rows are whatever the context held.
fn warmRound(m: *Model, t1: u32, w: usize) !void {
    try warmBudget(m, w);
    const limit: ?u32 = if (w >= 2 and w <= m.cfg.dspark.block) @intCast(w - 1) else null;
    var d = try draftMeasured(m, t1, .conf, limit, null);
    defer d.deinit();
    var round: [cfg_mod.ring_slack]u32 = undefined;
    round[0] = t1;
    for (round[1..w], 0..) |*id, i| id.* = d.ids[@min(i, d.ids.len - 1)];
    try warmRun(try verify(m, round[0..w]));
    try finishVerify(m, w - 1);
}

/// The engine's pipelines of a forward that splices image rows (the splice, a routing bias read row by row, the
/// Engram write's row mask): every decode width, where a row kernel carries its row count, and a prefill width. A
/// load without the image bias takes no image and warms nothing.
pub fn warmOwnImages(m: *Model) !void {
    const c = &m.cfg;
    if (!m.onEngine() or c.image_token_id == 0) return;
    for (m.layers[0..c.layers]) |*ly| if (ly.gate_bias_vl.ctx == null) return;
    resetState(m);
    defer resetState(m);
    const was = ownBegin(m);
    defer ownEnd(m, was);
    var ids: [64]u32 = @splat(c.image_token_id);
    const wide = @min(ids.len, c.max_pos / 4);
    var rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rows);
    try mlx.check(mlx.mlx_zeros(&rows, &[_]c_int{ ci(wide), ci(c.dim) }, 2, m.act, m.s));
    for (1..exl3.kernels.DECODE_ROWS_MAX + 1) |w| {
        try warmBudget(m, w);
        try warmRun(try extendVision(m, ids[0..w], .last, SPAN, .{ .rows = rows, .offset = 0 }));
    }
    // A chunk whose first rows are text: the splice picks between the two.
    ids[0] = 0;
    try warmBudget(m, wide);
    try warmRun(try extendVision(m, ids[0..wide], .last, SPAN, .{ .rows = rows, .offset = 0 }));
}

/// While the load's warm runs, the engine budget a request's forward of `rows` at the state's position has.
pub fn warmBudget(m: *const Model, rows: usize) !void {
    if (!m.onEngine()) return;
    const at = if (try currentState(m)) |st| st.n else 0;
    dsv41_borrow.enterWarmMlx(rows, at + rows, &m.cfg, m.onEngine());
}

fn warmRun(logits: A) !void {
    defer _ = mlx.mlx_array_free(logits);
    try mlx.check(mlx.mlx_array_eval(logits));
}

// ── restore points ───────────────────────────────────────────────────────

pub const Slot = store_mod.Slot;
pub const nil_slot = store_mod.nil_slot;
pub const slotCountFor = store_mod.slotCountFor;
pub const rowRatios = store_mod.rowRatios;
pub const present = store_mod.present;

/// Slots a restore point holds: per layer the window ring with the open pooling group, then the compressed and
/// index rows; then one per DSpark stage window.
pub fn slotCount(m: *const Model) usize {
    return slotCountFor(&m.cfg, m.dspark != null);
}

/// The request's state at `st.n` as owned copies in `out` (`slotCount` nil slots); frees them on a failure.
pub fn captureState(m: *Model, out: []Slot) !void {
    return captureInto(m, out, false);
}

/// `captureState` whose compressed rows and index keys are views of the request's own rows: no copy, so the caller
/// must drop them before the next forward appends, or that append copies the whole store.
pub fn captureStateShared(m: *Model, out: []Slot) !void {
    return captureInto(m, out, true);
}

fn captureInto(m: *Model, out: []Slot, share: bool) !void {
    // A resident state-only chunk returns with its last layers in flight.
    try pipeDrain(m);
    const st = try ensureState(m);
    if (st.verify != null) return error.Dsv41VerifyOpen;
    if (out.len != slotCount(m)) return error.Dsv41CheckpointMismatch;
    errdefer for (out) |*sl| freeSlot(sl);
    const s = stateStream(m);
    const host = mlx.engine.enter(s);
    defer host.end();
    const copy_small = !(mlx.engine.isStream(s) and share);
    const owned = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned) |o| o.end();
    if (mlx.engine.isStream(s) and !share) {
        // The copies are the pool's and outlive the last forward's cap: the pool is told of each first.
        const lens = try m.gpa.alloc(usize, 7 * st.layers.len + st.ds.len);
        defer m.gpa.free(lens);
        @memset(lens, 0);
        for (st.layers, 0..) |*ls, li| {
            const of = lens[7 * li ..][0..7];
            of[0] = store_mod.rowBytes(ls.win.buf.array, ls.win.cap);
            of[1] = store_mod.rowBytes(ls.pend_kv, store_mod.rowsOf(ls.pend_kv));
            of[2] = store_mod.rowBytes(ls.pend_gate, store_mod.rowsOf(ls.pend_gate));
            for ([_]?Rows{ ls.comp, ls.idx_k }, 0..) |rows, k| if (rows) |r| {
                of[3 + 2 * k] = store_mod.rowBytes(r.buf.array, r.used);
                of[4 + 2 * k] = store_mod.rowBytes(r.sbuf.array, r.used);
            };
        }
        for (st.ds, 0..) |r, si| lens[7 * st.layers.len + si] = store_mod.rowBytes(r.buf.array, r.cap);
        mlx.engine.room(lens);
    }
    const evals = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(evals);
    for (st.layers, 0..) |*ls, li| {
        const a = &out[2 * li];
        if (copy_small) {
            a[0] = try store_mod.ownedRows(ls.win.buf.array, ls.win.cap, s);
            a[1] = try store_mod.ownedRows(ls.pend_kv, store_mod.rowsOf(ls.pend_kv), s);
            a[2] = try store_mod.ownedRows(ls.pend_gate, store_mod.rowsOf(ls.pend_gate), s);
        } else {
            try store_mod.shareInto(&a[0], ls.win.buf.array);
            try store_mod.shareInto(&a[1], ls.pend_kv);
            try store_mod.shareInto(&a[2], ls.pend_gate);
        }
        const b = &out[2 * li + 1];
        if (ls.comp) |r| {
            b[0] = try if (share) store_mod.headRows(r.buf.array, r.used, s) else store_mod.ownedRows(r.buf.array, r.used, s);
            b[1] = try if (share) store_mod.headRows(r.sbuf.array, r.used, s) else store_mod.ownedRows(r.sbuf.array, r.used, s);
        }
        if (ls.idx_k) |r| {
            b[2] = try if (share) store_mod.headRows(r.buf.array, r.used, s) else store_mod.ownedRows(r.buf.array, r.used, s);
            b[3] = try if (share) store_mod.headRows(r.sbuf.array, r.used, s) else store_mod.ownedRows(r.sbuf.array, r.used, s);
        }
    }
    for (st.ds, 0..) |r, si| {
        if (copy_small) {
            out[2 * st.layers.len + si][0] = try store_mod.ownedRows(r.buf.array, r.cap, s);
        } else {
            try store_mod.shareInto(&out[2 * st.layers.len + si][0], r.buf.array);
        }
    }
    for (out) |sl| for (sl) |x| if (x.ctx != null) try mlx.check(mlx.mlx_vector_array_append_value(evals, x));
    try mlx.check(mlx.mlx_eval(evals));
}

pub fn freeSlot(sl: *Slot) void {
    for (sl) |*x| {
        if (x.ctx != null) _ = mlx.mlx_array_free(x.*);
        x.* = none;
    }
}

fn restoreRows(r: *Rows, buf: A, sbuf: A, want: usize, s: S, on_engine: bool) !void {
    const used: usize = if (present(buf)) dim(buf, 0) else 0;
    if (used != want or (r.pack != null and used > 0 and !present(sbuf))) return error.Dsv41CheckpointMismatch;
    if (used == 0) return;
    if (on_engine) {
        try r.reserveFor(@max(r.goal, used), s);
        const next0 = blk: {
            var up0 = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(up0);
            break :blk try r.buf.write(&up0, buf, &.{ 0, 0 }, &.{ ci(used), ci(dim(buf, 1)) }, s);
        };
        _ = mlx.mlx_array_free(r.buf.array);
        r.buf = next0;
        try next0.landed(s);
        if (r.pack != null) {
            const next1 = blk: {
                var up1 = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(up1);
                break :blk try r.sbuf.write(&up1, sbuf, &.{ 0, 0 }, &.{ ci(used), ci(dim(sbuf, 1)) }, s);
            };
            _ = mlx.mlx_array_free(r.sbuf.array);
            r.sbuf = next1;
            try next1.landed(s);
        }
        r.used = used;
        return;
    }
    try store_mod.shareBuf(&r.buf, buf, .paged);
    try store_mod.shareBuf(&r.sbuf, sbuf, .paged);
    r.used = used;
    r.cap = used;
}

/// Makes the request's state the restore point `slots` at position `n`, over the first `n` of the request's
/// token ids (the Engram history). A failure leaves the state reset.
pub fn restoreState(m: *Model, slots: []const Slot, n: usize, ids: []const u32) !void {
    try pipeDrain(m);
    if (slots.len != slotCount(m) or ids.len < n) return error.Dsv41CheckpointMismatch;
    const s = stateStream(m);
    const owned = if (m.onEngine()) mlx.engine.widePhase() else null;
    defer if (owned) |o| o.end();
    errdefer resetState(m);
    const st = if (m.onEngine()) blk: {
        const cur = try ensureState(m);
        try store_mod.emptyForRestore(cur, &m.cfg, m.act, m.dspark != null, true, @max(n, cur.reach), s);
        break :blk cur;
    } else blk: {
        resetState(m);
        break :blk try ensureState(m);
    };
    if (m.bound) |r| if (m.logits_fixed[0] != null) try m.makeRequestLogits(r);
    for (st.layers, 0..) |*ls, li| {
        const a = slots[2 * li];
        const b = slots[2 * li + 1];
        if (!present(a[0]) or dim(a[0], 0) != ls.win.cap) return error.Dsv41CheckpointMismatch;
        if (m.onEngine()) {
            try ls.win.writeAll(a[0], s);
            ls.win.dt = mlx.mlx_array_dtype(a[0]);
            const r = m.ratio(li);
            if (m.cfg.isKvSource(li) and r > 1) {
                if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
                if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
                ls.pend_kv = none;
                ls.pend_gate = none;
                if (present(a[1])) {
                    try store_mod.writeFixed(&ls.pend_kv_buf, a[1], &.{ ci(r - 1), ci(m.cfg.head_dim) }, s);
                    ls.pend_kv = try store_mod.headRows(ls.pend_kv_buf.?, store_mod.rowsOf(a[1]), s);
                }
                if (present(a[2])) {
                    try store_mod.writeFixed(&ls.pend_gate_buf, a[2], &.{ ci(r - 1), ci(m.cfg.head_dim) }, s);
                    ls.pend_gate = try store_mod.headRows(ls.pend_gate_buf.?, store_mod.rowsOf(a[2]), s);
                }
            }
        } else {
            try store_mod.shareBuf(&ls.win.buf, a[0], .ring);
            ls.win.dt = mlx.mlx_array_dtype(a[0]);
            try store_mod.shareInto(&ls.pend_kv, a[1]);
            try store_mod.shareInto(&ls.pend_gate, a[2]);
        }
        const r = m.ratio(li);
        if (ls.comp) |*rows| try restoreRows(rows, b[0], b[1], n / r, s, m.onEngine());
        if (ls.idx_k) |*rows| try restoreRows(rows, b[2], b[3], n / r, s, m.onEngine());
    }
    for (st.ds, 0..) |*ring, si| {
        const a = slots[2 * st.layers.len + si][0];
        if (!present(a) or dim(a, 0) != ring.cap) return error.Dsv41CheckpointMismatch;
        if (m.onEngine()) try ring.writeAll(a, s) else try store_mod.shareBuf(&ring.buf, a, .ring);
    }
    st.n = n;
    st.tp_sync_needed = true;
    if (m.hash != null) {
        try st.hist.ensureTotalCapacity(m.gpa, n);
        for (ids[0..n]) |t| st.hist.appendAssumeCapacity(m.compressedId(t));
    }
}

/// Readies the request's state for `DiskTier.beginPoint` at `pos` tokens (`dsv41_store.emptyForRestore`), zero pool asks.
pub fn restoreBegin(m: *Model, pos: usize) !void {
    try pipeDrain(m);
    if (!m.onEngine()) return error.Dsv41RestoreOffEngine;
    const st = try ensureState(m);
    try store_mod.emptyForRestore(st, &m.cfg, m.act, m.dspark != null, true, pos, stateStream(m));
    if (m.bound) |r| if (m.logits_fixed[0] != null) try m.makeRequestLogits(r);
}

pub fn restoreDest(m: *Model, snap_li: usize, field: u1, row: usize, dtype: mlx.mlx_dtype, shape: []const c_int) ![]u8 {
    const st = try ensureState(m);
    return store_mod.restoreDest(st, &m.cfg, snap_li, field, row, dtype, shape);
}

pub fn restoreEnd(m: *Model, pos: usize, ids: []const u32, counts: []const [2]usize) !void {
    const st = try ensureState(m);
    errdefer resetState(m);
    const Ctx = struct {
        m: *const Model,
        fn map(ctx: @This(), t: u32) u32 {
            return ctx.m.compressedId(t);
        }
    };
    try store_mod.restoreEnd(st, &m.cfg, m.hash != null, Ctx{ .m = m }, Ctx.map, pos, ids, counts, stateStream(m));
    st.tp_sync_needed = true;
}

fn appendHostBytes(gpa: std.mem.Allocator, out: *std.ArrayList(u8), arr: A, nbytes: usize) !void {
    if (nbytes == 0) return;
    const raw = try mlx.engine.hostWritable(arr);
    if (raw.len < nbytes) return error.Dsv41CheckpointMismatch;
    try out.appendSlice(gpa, raw[0..nbytes]);
}

fn copyHostBytes(dst_arr: A, src: []const u8, at: *usize, nbytes: usize) !void {
    if (nbytes == 0) return;
    if (at.* + nbytes > src.len) return error.Dsv41CheckpointMismatch;
    const raw = try mlx.engine.hostWritable(dst_arr);
    if (raw.len < nbytes) return error.Dsv41CheckpointMismatch;
    @memcpy(raw[0..nbytes], src[at.*..][0..nbytes]);
    at.* += nbytes;
}

/// Packs Rank 0's restored/rolled-back Cooler `State` into a flat host byte buffer for TP broadcast.
/// Caller frees the returned slice with `gpa`.
pub fn packRestoredState(gpa: std.mem.Allocator, m: *Model, st: *const State) ![]u8 {
    if (!m.onEngine()) return error.Dsv41RestoreOffEngine;
    try pipeDrain(m);
    try mlx.engine.submit();
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    const pos = st.n;
    for (st.layers, 0..) |*ls, li| {
        const r = m.cfg.ratios[li];
        const open_want: usize = if (ls.comp != null and r > 1) pos % r else 0;
        const used_rows: usize = if (r > 0) pos / r else 0;
        try appendHostBytes(gpa, &out, ls.win.buf.array, @intCast(store_mod.arrayBytes(ls.win.buf.array)));
        if (open_want > 0) {
            const kv_src = ls.pend_kv_buf orelse ls.pend_kv;
            const gate_src = ls.pend_gate_buf orelse ls.pend_gate;
            try appendHostBytes(gpa, &out, kv_src, store_mod.rowBytes(kv_src, open_want));
            try appendHostBytes(gpa, &out, gate_src, store_mod.rowBytes(gate_src, open_want));
        }
        if (ls.comp) |rows| if (used_rows > 0) {
            try appendHostBytes(gpa, &out, rows.buf.array, store_mod.rowBytes(rows.buf.array, used_rows));
            if (rows.pack != null) try appendHostBytes(gpa, &out, rows.sbuf.array, store_mod.rowBytes(rows.sbuf.array, used_rows));
        };
        if (ls.idx_k) |rows| if (used_rows > 0) {
            try appendHostBytes(gpa, &out, rows.buf.array, store_mod.rowBytes(rows.buf.array, used_rows));
            if (rows.pack != null) try appendHostBytes(gpa, &out, rows.sbuf.array, store_mod.rowBytes(rows.sbuf.array, used_rows));
        };
    }
    for (st.ds) |ring| {
        try appendHostBytes(gpa, &out, ring.buf.array, @intCast(store_mod.arrayBytes(ring.buf.array)));
    }
    return out.toOwnedSlice(gpa);
}

/// Unpacks a broadcast state buffer from `packRestoredState` into Rank > 0's `State` at `pos`.
pub fn unpackRestoredState(m: *Model, pos: usize, goal: usize, hist: []const u32, src: []const u8) !void {
    if (!m.onEngine()) return error.Dsv41RestoreOffEngine;
    try pipeDrain(m);
    const s = stateStream(m);
    const owned = mlx.engine.widePhase();
    defer owned.end();
    errdefer resetState(m);
    const st = try ensureState(m);
    try store_mod.emptyForRestore(st, &m.cfg, m.act, m.dspark != null, true, @max(pos, goal), s);
    if (m.bound) |r| if (m.logits_fixed[0] != null) try m.makeRequestLogits(r);
    var at: usize = 0;
    for (st.layers, 0..) |*ls, li| {
        const r = m.cfg.ratios[li];
        const open_want: usize = if (ls.comp != null and r > 1) pos % r else 0;
        const used_rows: usize = if (r > 0) pos / r else 0;
        try copyHostBytes(ls.win.buf.array, src, &at, @intCast(store_mod.arrayBytes(ls.win.buf.array)));
        ls.win.dt = m.act;
        if (open_want > 0) {
            const kv_dst = ls.pend_kv_buf orelse return error.Dsv41CheckpointMismatch;
            const gate_dst = ls.pend_gate_buf orelse return error.Dsv41CheckpointMismatch;
            try copyHostBytes(kv_dst, src, &at, store_mod.rowBytes(kv_dst, open_want));
            try copyHostBytes(gate_dst, src, &at, store_mod.rowBytes(gate_dst, open_want));
            ls.pend_kv = try store_mod.headRows(kv_dst, open_want, s);
            ls.pend_gate = try store_mod.headRows(gate_dst, open_want, s);
        }
        if (ls.comp) |*rows| {
            if (used_rows > 0) {
                try copyHostBytes(rows.buf.array, src, &at, store_mod.rowBytes(rows.buf.array, used_rows));
                if (rows.pack != null) try copyHostBytes(rows.sbuf.array, src, &at, store_mod.rowBytes(rows.sbuf.array, used_rows));
            }
            rows.used = used_rows;
        }
        if (ls.idx_k) |*rows| {
            if (used_rows > 0) {
                try copyHostBytes(rows.buf.array, src, &at, store_mod.rowBytes(rows.buf.array, used_rows));
                if (rows.pack != null) try copyHostBytes(rows.sbuf.array, src, &at, store_mod.rowBytes(rows.sbuf.array, used_rows));
            }
            rows.used = used_rows;
        }
    }
    for (st.ds) |ring| {
        try copyHostBytes(ring.buf.array, src, &at, @intCast(store_mod.arrayBytes(ring.buf.array)));
    }
    if (at != src.len) return error.Dsv41CheckpointMismatch;
    if (m.hash != null) {
        try st.hist.ensureTotalCapacity(m.gpa, hist.len);
        st.hist.appendSliceAssumeCapacity(hist);
    }
    st.n = pos;
    st.main_lazy = false;
    st.tp_sync_needed = false;
    st.owner = 0;
}

/// Whether any layer's row store holds more capacity than a request of `reach` tokens reserves (`storeRows`).
pub fn storesExceed(m: *const Model, reach: usize) bool {
    const st = (currentState(m) catch return false) orelse return false;
    const s = stateStream(m);
    for (st.layers, 0..) |*ls, li| {
        const billed: usize = @intCast(m.cfg.storeRows(li, reach));
        if (ls.comp) |r| if (!r.fitsBill(billed, s)) return true;
        if (ls.idx_k) |r| if (!r.fitsBill(billed, s)) return true;
    }
    return false;
}

/// Whether no row buffer of the live state is larger than a `prompt_len`-token request's own would be, with the
/// quarter its bill adds (`server.prefillNeededAtChunk`): only then is it paid for (`rollbackState` trims one that is not).
pub fn liveRowsFit(m: *const Model, prompt_len: usize) !bool {
    const st = (try currentState(m)) orelse return false;
    const keep = @max(prompt_len, st.reach);
    for (st.layers, 0..) |*ls, li| for ([_]?Rows{ ls.comp, ls.idx_k }) |rows_| if (rows_) |r| {
        if (!r.fitsBill(billedRows(m.ratio(li), keep), stateStream(m))) return false;
    };
    return true;
}

/// The rows a store of ratio `ratio` is billed for a `prompt_len`-token request: its own with the quarter the bill adds
/// (`server.prefillNeededAtChunk`).
fn billedRows(ratio: usize, prompt_len: usize) usize {
    return @max((prompt_len / ratio + 1) * 5 / 4, 64);
}

/// Makes the live state its own earlier self at `n`: `slots` are the fixed arrays a restore point of the same
/// request held there (`captureState`'s rows are not needed), and the compressed and index rows keep their first
/// `n / ratio`, because rows are append-only. Checked whole before anything changes; the caller guarantees the first `n`
/// of `ids` are the tokens the state was built from.
pub fn rollbackState(m: *Model, slots: []const Slot, n: usize, ids: []const u32) !void {
    try pipeDrain(m);
    const st = if ((try liveSlot(m)).*) |*st| st else return error.Dsv41NoLiveState;
    if (st.verify != null or slots.len != slotCount(m) or ids.len < n or st.n < n) return error.Dsv41CheckpointMismatch;
    if (m.hash != null and st.hist.items.len < n) return error.Dsv41CheckpointMismatch;
    for (st.layers, 0..) |*ls, li| {
        const a = slots[2 * li];
        if (!present(a[0]) or dim(a[0], 0) != ls.win.cap) return error.Dsv41CheckpointMismatch;
        for ([_]?Rows{ ls.comp, ls.idx_k }) |rows_| if (rows_) |rows| if (rows.used < n / m.ratio(li)) return error.Dsv41CheckpointMismatch;
    }
    for (st.ds, 0..) |*ring, si| {
        const a = slots[2 * st.layers.len + si][0];
        if (!present(a) or dim(a, 0) != ring.cap) return error.Dsv41CheckpointMismatch;
    }
    errdefer resetState(m);
    st.owner = 0;
    const s = stateStream(m);
    for (st.layers, 0..) |*ls, li| {
        const a = slots[2 * li];
        if (m.onEngine()) {
            try ls.win.writeAll(a[0], s);
            ls.win.dt = mlx.mlx_array_dtype(a[0]);
            const r = m.ratio(li);
            if (m.cfg.isKvSource(li) and r > 1) {
                if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
                if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
                ls.pend_kv = none;
                ls.pend_gate = none;
                if (present(a[1])) {
                    try store_mod.writeFixed(&ls.pend_kv_buf, a[1], &.{ ci(r - 1), ci(m.cfg.head_dim) }, s);
                    ls.pend_kv = try store_mod.headRows(ls.pend_kv_buf.?, store_mod.rowsOf(a[1]), s);
                }
                if (present(a[2])) {
                    try store_mod.writeFixed(&ls.pend_gate_buf, a[2], &.{ ci(r - 1), ci(m.cfg.head_dim) }, s);
                    ls.pend_gate = try store_mod.headRows(ls.pend_gate_buf.?, store_mod.rowsOf(a[2]), s);
                }
            }
        } else {
            try store_mod.shareBuf(&ls.win.buf, a[0], .ring);
            ls.win.dt = mlx.mlx_array_dtype(a[0]);
            try store_mod.shareInto(&ls.pend_kv, a[1]);
            try store_mod.shareInto(&ls.pend_gate, a[2]);
        }
        if (ls.comp) |*rows| rows.used = n / m.ratio(li);
        if (ls.idx_k) |*rows| rows.used = n / m.ratio(li);
    }
    for (st.ds, 0..) |*ring, si| {
        const src = slots[2 * st.layers.len + si][0];
        if (m.onEngine()) try ring.writeAll(src, s) else try store_mod.shareBuf(&ring.buf, src, .ring);
    }
    st.n = n;
    st.main_lazy = false;
    st.tp_sync_needed = true;
    if (m.hash != null) st.hist.shrinkRetainingCapacity(n);
    // A buffer sized for the reply rolled back from, past what the `ids.len`-token request bills, is cut to the state's
    // own as a restore makes it, as the state's room and not a forward's.
    if (try liveRowsFit(m, ids.len)) return;
    const cap = mlx.engine.uncapped();
    defer mlx.engine.capped(cap);
    const owned = mlx.engine.widePhase();
    defer owned.end();
    const keep = @max(ids.len, st.reach);
    for (st.layers, 0..) |*ls, li| for ([_]*?Rows{ &ls.comp, &ls.idx_k }) |rows_| if (rows_.*) |*rows| {
        if (!rows.fitsBill(billedRows(m.ratio(li), keep), s)) try rows.trim(s);
    };
}

/// The restore point `fixed` (a kept point's fixed arrays) at `n` as `captureStateShared` would hold it, for a state that
/// has since moved on: the fixed arrays are shared, and the compressed and index rows are views of the live rows' first
/// `n / ratio`, which are the point's own because rows are append-only. Checked whole before anything is taken.
pub fn captureLiveShared(m: *Model, fixed: []const Slot, n: usize, out: []Slot) !void {
    const st = if ((try liveSlot(m)).*) |*st| st else return error.Dsv41NoLiveState;
    if (st.verify != null or fixed.len != slotCount(m) or out.len != slotCount(m) or st.n < n) return error.Dsv41CheckpointMismatch;
    for (st.layers, 0..) |*ls, li| for ([_]?Rows{ ls.comp, ls.idx_k }) |rows_| if (rows_) |rows| if (rows.used < n / m.ratio(li)) return error.Dsv41CheckpointMismatch;
    errdefer for (out) |*sl| freeSlot(sl);
    const s = stateStream(m);
    for (st.layers, 0..) |*ls, li| {
        const a = &out[2 * li];
        for (0..3) |k| try store_mod.shareInto(&a[k], fixed[2 * li][k]);
        if (ls.comp == null and ls.idx_k == null) continue;
        const r = n / m.ratio(li);
        const b = &out[2 * li + 1];
        if (ls.comp) |rows| {
            b[0] = try store_mod.headRows(rows.buf.array, r, s);
            b[1] = try store_mod.headRows(rows.sbuf.array, r, s);
        }
        if (ls.idx_k) |rows| {
            b[2] = try store_mod.headRows(rows.buf.array, r, s);
            b[3] = try store_mod.headRows(rows.sbuf.array, r, s);
        }
    }
    for (st.ds, 0..) |_, si| try store_mod.shareInto(&out[2 * st.layers.len + si][0], fixed[2 * st.layers.len + si][0]);
}

fn setWideArms(m: *Model) void {
    var arms = cfg_mod.WideArms.of(m.fused, kernels.hcExpandProbed());
    arms.grouped_heads = m.fused and m.act == .bfloat16 and m.attn_epilogue;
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
    if (m.attn_nax) log.info("[dsv41] attention kernel on the matrix units\n", .{}) else log.debug("[dsv41] attention kernel: the matrix-unit trial differs from the SIMD kernel, SIMD serves\n", .{});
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
    if (m.dspark != null and !on) log.info("[dsv41] DSpark rounds sum by width (SUSHI_DSV41_DSPARK_EXACT=0): greedy text may differ with the round mix\n", .{});
}

/// One chunk of a request in flight: the residual streams between layers, the Engram rows and what layers hand
/// down, over the state `st` the chunk extends. `extendSpan` runs every layer in turn; a layer-major capture
/// holds one `Pass` per window and runs layer `li` of each before any runs `li + 1`.
pub const Pass = struct {
    st: *State,
    ids: []const u32,
    p0: usize,
    span: usize,
    rows: []u32,
    x: A,
    cpre: A,
    sh: Shared,
    /// DSpark: the mean of the hyper-connection copies entering each target layer, `[L, dim]` apiece.
    targets: [cfg_mod.max_targets]A = @splat(none),
    /// CED: the rows the decoder runs over, set by `planCed` (null: every layer runs every row).
    tail: ?usize = null,
    /// The chunk's Engram rows read on a thread while the layers before each Engram layer run.
    engram_pf: ?*engram.Prefetch = null,
    /// The prompt tokens after this chunk, whose Engram rows are read while the chunk runs (`aheadEngram`).
    ahead: []const u32 = &.{},
    ahead_started: bool = false,
    /// `[L]` bool, the rows inside an image span (none for text): they route by the image bias and take no Engram write.
    img: A = none,
    /// The last layer built, when its routed chain was queued from the cache map and the host has not checked it yet.
    unresolved: ?Unresolved = null,
    /// Each Engram layer's rows, read once per pass: a rebuilt layer reuses them.
    engram_rows: [cfg_mod.max_engram]A = @splat(none),
    /// Layers this pass rebuilt after a pick missed the map: past `Model.route_spec_rebuilds` it waits for every layer's picks.
    rollbacks: u32 = 0,
    x_turn: u1 = 0,
    cpre_turn: u1 = 0,
    unres_turn: u1 = 0,
    targets_fixed: bool = true,
    pend_ex: ?PendEx = null,

    pub fn deinit(self: *Pass, gpa: std.mem.Allocator) void {
        if (self.pend_ex) |ex| ex.deinit();
        if (self.unresolved) |*u| u.deinit();
        for (self.engram_rows) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        if (self.engram_pf) |pf| pf.finish();
        if (self.img.ctx != null) _ = mlx.mlx_array_free(self.img);
        gpa.free(self.rows);
        if (self.x.ctx != null) _ = mlx.mlx_array_free(self.x);
        if (self.cpre.ctx != null) _ = mlx.mlx_array_free(self.cpre);
        for (self.targets) |t| if (t.ctx != null) {
            _ = mlx.mlx_array_free(t);
        };
        self.sh.deinit(gpa);
    }
};

/// The soft tokens of a request's images, `[1, N, dim]` or `[N, dim]` in prompt order (the tower's whole spans,
/// delimiters included), and how many earlier chunks consumed: the chunk's `image_token_id` positions take the
/// next rows.
pub const VisionRows = struct { rows: A, offset: usize };

/// The residual streams before layer 0 (the embedding in every hyper-connection copy) and the first pre-mix weights.
fn startStreams(sc: *Scope, m: *const Model, emb: A, L: usize) !struct { A, A } {
    const c = &m.cfg;
    const x = sc.out(try sc.contiguous(try sc.broadcast(try sc.expand(emb, 1), &.{ ci(L), ci(c.hc_mult), ci(c.dim) })));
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

/// `beginPass` with the images of the request: the span positions of `ids` take `vision`'s rows.
pub fn beginPassWith(m: *Model, st: *State, ids: []const u32, p0: usize, span: usize, vision: ?VisionRows) !Pass {
    try flushMain(m, st);
    const gpa = m.gpa;
    const c = &m.cfg;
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
    // An image id with no row behind it is a plain token, as the release's forward has no image mask without image
    // spans: one a text prompt holds, or one the model emitted (a request's rows are all consumed by then).
    const rows_left = if (vision) |vr| vr.offset * c.dim < mlx.mlx_array_size(vr.rows) else false;
    if (rows_left and imageRows(m, ids) > 0) {
        const vr = vision.?;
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
        img = sc.out(is_img);
        const picked = try sc.astype(try sc.take(try sc.reshape(vr.rows, &.{ -1, ci(c.dim) }), try sc.ints(take, &.{ci(L)}), 0), m.act);
        emb = try sc.where(try sc.expand(is_img, -1), picked, emb);
    }
    const x, const cpre = try startStreams(&sc, m, emb, L);
    errdefer _ = mlx.mlx_array_free(x);
    errdefer _ = mlx.mlx_array_free(cpre);
    // A decode-width pass builds layer 0 on these lazily: the embedding is a few microseconds of GPU work.
    if (L > exl3.kernels.DECODE_ROWS_MAX) {
        const made: []const A = if (img.ctx != null) &.{ x, cpre, img } else &.{ x, cpre };
        try if (pipeOn(m, L)) submitAll(made) else evalAll(made);
    }
    return .{ .st = st, .ids = ids, .p0 = p0, .span = span, .rows = rows, .x = x, .cpre = cpre, .sh = try Shared.init(gpa, (L + span - 1) / span), .img = img };
}

/// Diagnostic (`SUSHI_DSV41_READ_DIAG`): the blocking host reads of decode-width forwards by site, printed at debug
/// level as the mean of 64 forwards. `settle_last` is a layer settled before its successor was built.
pub const ReadSite = enum { settle, settle_last, picks_sync, engram, state, head };
const read_sites = std.meta.tags(ReadSite).len;
var read_diag = false;
var read_n: [read_sites]u64 = @splat(0);
var read_ns: [read_sites]u64 = @splat(0);
var read_forwards: u64 = 0;
var read_total: [read_sites]u64 = @splat(0);
/// The site the next settle read is booked to.
pub var settle_site: ReadSite = .settle;

pub fn setReadDiag(on: bool) void {
    read_diag = on;
}

/// Blocking reads booked to `site` since the process began; a test counts a round's.
pub fn readsAt(site: ReadSite) u64 {
    return read_total[@backingInt(site)];
}

/// A timestamp for `readDone`, 0 while the diagnostic is off.
pub fn readStart() u64 {
    if (!read_diag) return 0;
    const io = std.Io.Threaded.global_single_threaded.io();
    return @intCast(std.Io.Timestamp.now(io, .boot).nanoseconds);
}

pub fn readDone(site: ReadSite, t0: u64) void {
    read_total[@backingInt(site)] += 1;
    if (!read_diag) return;
    read_n[@backingInt(site)] += 1;
    read_ns[@backingInt(site)] += readStart() -| t0;
}

fn reportReads(L: usize) void {
    if (!read_diag or L > exl3.kernels.DECODE_ROWS_MAX) return;
    read_forwards += 1;
    if (read_forwards < 64) return;
    if (log.isDebug()) {
        const f: f64 = @floatFromInt(read_forwards);
        inline for (std.meta.tags(ReadSite), 0..) |site, i| {
            log.debug("[dsv41] reads/forward {s}: {d:.2} blocking, {d:.3} ms (mean of 64)\n", .{ @tagName(site), @as(f64, @floatFromInt(read_n[i])) / f, @as(f64, @floatFromInt(read_ns[i])) / 1e6 / f });
        }
    }
    read_n = @splat(0);
    read_ns = @splat(0);
    read_forwards = 0;
}

/// A decode-width layer whose routed chain was queued from the stream's cache map before the host read its picks. The
/// host checks it once the next layer is submitted (`Experts.Spec.settle`); a miss rebuilds the layer from its exact sum
/// and the successor from there. The arrays are what that rebuild reads.
const Unresolved = struct {
    li: usize,
    map: []const i32,
    h: A,
    idx: A,
    wts: A,
    x1: A = none,
    post: A = none,
    comb: A = none,
    pre: A = none,
    /// The router logits of layer `pred_layer` over this layer's router input, for the expert prefetch.
    pred: A = none,
    pred_layer: usize = 0,
    kept: exl3.rate_groups.Kept = .{},

    fn deinit(self: *Unresolved) void {
        self.kept.deinit();
        for ([_]A{ self.h, self.idx, self.wts, self.x1, self.post, self.comb, self.pre, self.pred }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
    }
};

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

fn handle(x: A) A {
    if (x.ctx == null) return none;
    var o = mlx.mlx_array_new();
    _ = mlx.mlx_array_set(&o, x);
    return o;
}

/// What a successor of an unresolved layer changes that its rebuild does not overwrite: the open pooling group (replaced,
/// not written in place), the row counts and, for a chunk of several rows, the window ring (a row's write can land on a
/// slot an earlier row of the chunk still reads). A one-row pass writes only the slot of a position that left the window,
/// and the rows it appends are written again at the same places.
const Undo = struct {
    st: *State,
    li: usize,
    fixed: bool,
    win_saved: bool = false,
    ring: mlx_pages.InPlace = .none,
    comp_used: usize,
    idx_used: usize,
    pend_kv: A = none,
    pend_gate: A = none,
    verify_kv: A = none,
    verify_gate: A = none,
    pend_kv_rows: usize = 0,
    pend_gate_rows: usize = 0,
    verify_kv_rows: usize = 0,
    verify_gate_rows: usize = 0,
    s: S,
    ratio: usize,
    head_dim: usize,

    fn take(c: *const Config, st: *State, li: usize, rows: usize, s: S) !Undo {
        const ls = &st.layers[li];
        const v = if (st.verify) |*vv| vv else null;
        if (st.spec_undo.win.cap > 0 and st.spec_undo.win.cap == ls.win.cap) {
            var su = &st.spec_undo;
            const win_saved = rows > 1;
            if (win_saved) try su.win.writeAll(ls.win.buf.array, s);
            const r = c.ratios[li];
            const hd = c.head_dim;
            const kv_rows = store_mod.rowsOf(ls.pend_kv);
            const gate_rows = store_mod.rowsOf(ls.pend_gate);
            if (kv_rows > 0 and su.pend_kv_buf != null) try store_mod.writeFixed(&su.pend_kv_buf, ls.pend_kv, &.{ ci(su.max_ratio - 1), ci(hd) }, s);
            if (gate_rows > 0 and su.pend_gate_buf != null) try store_mod.writeFixed(&su.pend_gate_buf, ls.pend_gate, &.{ ci(su.max_ratio - 1), ci(hd) }, s);
            var v_kv_rows: usize = 0;
            var v_gate_rows: usize = 0;
            if (v) |vv| {
                v_kv_rows = store_mod.rowsOf(vv.pend_kv[li]);
                v_gate_rows = store_mod.rowsOf(vv.pend_gate[li]);
                if (v_kv_rows > 0 and su.verify_kv_buf != null) try store_mod.writeFixed(&su.verify_kv_buf, vv.pend_kv[li], &.{ ci(su.max_ratio - 1 + cfg_mod.ring_slack), ci(hd) }, s);
                if (v_gate_rows > 0 and su.verify_gate_buf != null) try store_mod.writeFixed(&su.verify_gate_buf, vv.pend_gate[li], &.{ ci(su.max_ratio - 1 + cfg_mod.ring_slack), ci(hd) }, s);
            }
            return .{
                .st = st,
                .li = li,
                .fixed = true,
                .win_saved = win_saved,
                .comp_used = if (ls.comp) |rc| rc.used else 0,
                .idx_used = if (ls.idx_k) |rc| rc.used else 0,
                .pend_kv_rows = kv_rows,
                .pend_gate_rows = gate_rows,
                .verify_kv_rows = v_kv_rows,
                .verify_gate_rows = v_gate_rows,
                .s = s,
                .ratio = r,
                .head_dim = hd,
            };
        }
        return .{
            .st = st,
            .li = li,
            .fixed = false,
            .ring = if (rows > 1) ls.win.buf.share() else .none,
            .comp_used = if (ls.comp) |r| r.used else 0,
            .idx_used = if (ls.idx_k) |r| r.used else 0,
            .pend_kv = handle(ls.pend_kv),
            .pend_gate = handle(ls.pend_gate),
            .verify_kv = if (v) |vv| handle(vv.pend_kv[li]) else none,
            .verify_gate = if (v) |vv| handle(vv.pend_gate[li]) else none,
            .s = s,
            .ratio = c.ratios[li],
            .head_dim = c.head_dim,
        };
    }

    fn give(slot: *A, saved: *A) void {
        if (slot.ctx != null) _ = mlx.mlx_array_free(slot.*);
        slot.* = saved.*;
        saved.* = none;
    }

    fn restoreFixedView(dst_view: *A, dst_buf: *?A, src_buf: A, rows_n: usize, cap_rows: usize, hd: usize, s: S) !void {
        if (dst_view.ctx != null) _ = mlx.mlx_array_free(dst_view.*);
        dst_view.* = none;
        if (rows_n == 0) return;
        const head = try store_mod.headRows(src_buf, rows_n, s);
        defer _ = mlx.mlx_array_free(head);
        try store_mod.writeFixed(dst_buf, head, &.{ ci(cap_rows), ci(hd) }, s);
        dst_view.* = try store_mod.headRows(dst_buf.*.?, rows_n, s);
    }

    fn restore(self: *Undo) !void {
        const ls = &self.st.layers[self.li];
        if (ls.comp) |*r| r.used = self.comp_used;
        if (ls.idx_k) |*r| r.used = self.idx_used;
        if (self.fixed) {
            const su = &self.st.spec_undo;
            if (self.win_saved) try ls.win.writeAll(su.win.buf.array, self.s);
            if (self.ratio > 1) {
                if (su.pend_kv_buf) |pkv| try restoreFixedView(&ls.pend_kv, &ls.pend_kv_buf, pkv, self.pend_kv_rows, self.ratio - 1, self.head_dim, self.s);
                if (su.pend_gate_buf) |pg| try restoreFixedView(&ls.pend_gate, &ls.pend_gate_buf, pg, self.pend_gate_rows, self.ratio - 1, self.head_dim, self.s);
                if (self.st.verify) |*v| {
                    if (su.verify_kv_buf) |vkv| try restoreFixedView(&v.pend_kv[self.li], &self.st.verify_pend_kv[self.li], vkv, self.verify_kv_rows, self.ratio - 1 + cfg_mod.ring_slack, self.head_dim, self.s);
                    if (su.verify_gate_buf) |vg| try restoreFixedView(&v.pend_gate[self.li], &self.st.verify_pend_gate[self.li], vg, self.verify_gate_rows, self.ratio - 1 + cfg_mod.ring_slack, self.head_dim, self.s);
                }
            }
            return;
        }
        if (self.ring.array.ctx != null) {
            ls.win.buf.deinit();
            ls.win.buf = self.ring;
            self.ring = .none;
        }
        give(&ls.pend_kv, &self.pend_kv);
        give(&ls.pend_gate, &self.pend_gate);
        if (self.st.verify) |*v| {
            give(&v.pend_kv[self.li], &self.verify_kv);
            give(&v.pend_gate[self.li], &self.verify_gate);
        }
    }

    fn deinit(self: *Undo) void {
        self.ring.deinit();
        for ([_]A{ self.pend_kv, self.pend_gate, self.verify_kv, self.verify_gate }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
    }
};

fn specCapReached(rollbacks: usize, limit: usize, li: usize) bool {
    const cap = limit + li / 3;
    if (plan_api.session.mode == .dry) return false;
    return rollbacks >= cap;
}

/// Whether layer `li` of the pass queues its routed chain from the stream's cache map.
fn specOn(m: *const Model, p: *const Pass, li: usize) bool {
    if (!m.route_spec or m.sync_layers or p.ids.len > cfg_mod.route_spec_rows or specCapReached(p.rollbacks, m.route_spec_rebuilds, li)) return false;
    if (m.trace != null or m.profile != null or p.tail != null or p.img.ctx != null) return false;
    const hk = switch (m.experts) {
        .resident => return false,
        .hook => |hk| hk,
    };
    const sp = hk.spec orelse return false;
    return sp.can(hk.ctx, li);
}

/// The layer whose picks layer `li`'s router input is used to predict, or null where nothing is prefetched.
fn prefetchTarget(m: *const Model, li: usize, rows: usize) ?usize {
    const hk = switch (m.experts) {
        .resident => return null,
        .hook => |hk| hk,
    };
    if (hk.prefetch == null or rows < 2 or rows > NARROW_ROWS) return null;
    const lead: usize = m.prefetch_lead_rows;
    if (lead == 0 or li + lead >= m.cfg.layers) return null;
    if (hk.can_prefetch) |can| if (!can(hk.ctx, li + lead)) return null;
    return li + lead;
}

/// Layer `j`'s router logits over `h`, the input of an earlier layer's router: the stream drifts slowly enough that
/// its top picks are mostly the ones `j` will make.
fn predictLogits(sc: *Scope, m: *const Model, h: A, j: usize) !A {
    prefetch_predicted += 1;
    const w = m.layers[j].gate_w;
    if (fusedOn(sc, m) and m.cfg.dim % 8 == 0) return kernels.gateLogits(sc, h, w);
    return sc.matmul(try sc.astype(h, .float32), try sc.t2(try sc.astype(w, .float32)));
}

/// The `out.len` experts of `logits` with the highest router pick score (sqrt-softplus plus the pick bias and optional
/// cache-bias penalty), best first; `best` receives their scores.
fn rankPicks(logits: []const f32, bias: []const f32, penalty: ?[]const f32, out: []u16, best: []f32) void {
    var filled: usize = 0;
    for (logits, bias, 0..) |x, b, e| {
        const soft = if (x > 20) x else std.math.log1p(std.math.exp(x));
        const score = @sqrt(soft) + b + (if (penalty) |p| p[e] else 0);
        if (filled == out.len and score <= best[filled - 1]) continue;
        var at = if (filled < out.len) filled else filled - 1;
        while (at > 0 and best[at - 1] < score) : (at -= 1) {
            best[at] = best[at - 1];
            out[at] = out[at - 1];
        }
        best[at] = score;
        out[at] = @intCast(e);
        if (filled < out.len) filled += 1;
    }
}

/// Hands the stream the experts the prefetch layer's router is expected to pick, ranked from `u.pred`.
fn issuePrefetch(m: *const Model, u: *const Unresolved) !void {
    if (plan_api.session.mode == .dry) return;
    const hk = m.experts.hook;
    const prefetch = hk.prefetch orelse return;
    const logits = try sc_mod.hostResultF32(u.pred);
    const bias = try sc_mod.hostF32(m.layers[u.pred_layer].gate_bias);
    const rows = dim(u.pred, 0);
    const E = bias.len;
    var pen_stack: [512]f32 = undefined;
    const pen_buf = if (E <= pen_stack.len) pen_stack[0..E] else try m.gpa.alloc(f32, E);
    defer if (E > pen_stack.len) m.gpa.free(pen_buf);
    const pen: ?[]const f32 = if (hk.prefetch_penalty) |pf_pen| (if (pf_pen(hk.ctx, u.pred_layer, pen_buf)) pen_buf else null) else null;
    const n: usize = @min(if (pen != null) @min(m.prefetch_n, m.cfg.top_k) else m.prefetch_n, prefetch_cand_max, E);
    var cand: [16 * prefetch_cand_max]u16 = undefined;
    var score: [16 * prefetch_cand_max]f32 = undefined;
    for (0..rows) |r| rankPicks(logits[r * E ..][0..E], bias, pen, cand[r * n ..][0..n], score[r * n ..][0..n]);
    prefetch(hk.ctx, u.pred_layer, cand[0 .. rows * n], score[0 .. rows * n], rows, n, m.prefetch_m);
}

/// The host's check of an unresolved layer: null when its queued chain stands, else the layer's exact output stream.
fn settleRecord(m: *const Model, u: *const Unresolved) !?A {
    const hk = m.experts.hook;
    if (u.pred.ctx != null) issuePrefetch(m, u) catch {};
    var sc = m.scope();
    defer sc.deinit();
    const t0 = readStart();
    const sum = try hk.spec.?.settle(hk.ctx, &sc, u.li, u.h, u.idx, u.wts, .{ .layer = .{ .m = m, .li = u.li } }, u.map, u.kept);
    readDone(settle_site, t0);
    if (plan_api.session.mode != .dry) {
        if (sum == null) spec_kept += 1 else spec_rebuilt += 1;
        if ((spec_kept + spec_rebuilt) % 4096 == 0) log.info("[dsv41] route-spec: {d} layers kept, {d} rebuilt after a pick left the map ({d} of those {d} picks recomputed)\n", .{ spec_kept, spec_rebuilt, spec_redo_picks, spec_rebuilt_picks });
    }
    if (sum == null) return null;
    var esc = sc.child();
    defer esc.deinit();
    return esc.out(try hcExpand(&esc, m, u.x1, try esc.astype(sum.?, m.act), u.post, u.comb));
}

fn freeHandle(a: *A) void {
    if (a.ctx != null) {
        _ = mlx.mlx_array_free(a.*);
        a.* = none;
    }
}

fn replaceWithFixed(dst: *A, buf: *?A, cap: c_int, s: S) !void {
    // Store before freeing `dst.*`: callers pass the live handle in `dst` as the source to copy.
    const out = try store_mod.storeFixed(buf, dst.*, cap, s);
    freeHandle(dst);
    dst.* = out;
}

fn adoptFixedStream(m: *const Model, x_turn: *u1, cpre_turn: *u1, x: *A, cpre: *A, new_x: A, new_cpre: A, s: S) !void {
    defer _ = mlx.mlx_array_free(new_x);
    defer _ = mlx.mlx_array_free(new_cpre);
    const pf = m.pass_fixed.?;
    const nx_slot = x_turn.* ^ 1;
    const nc_slot = cpre_turn.* ^ 1;
    const fx = try store_mod.storeFixed(&pf.x[nx_slot], new_x, pf.x_cap, s);
    errdefer _ = mlx.mlx_array_free(fx);
    const fc = try store_mod.storeFixed(&pf.cpre[nc_slot], new_cpre, pf.cpre_cap, s);
    freeHandle(x);
    freeHandle(cpre);
    x.* = fx;
    cpre.* = fc;
    x_turn.* = nx_slot;
    cpre_turn.* = nc_slot;
}

fn adoptInitialPassFixed(m: *const Model, p: *Pass) !void {
    const pf = m.activePassFixed() orelse return;
    if (p.ids.len > NARROW_ROWS) return;
    const fx = try store_mod.storeFixed(&pf.x[0], p.x, pf.x_cap, stateStream(m));
    errdefer _ = mlx.mlx_array_free(fx);
    const fc = try store_mod.storeFixed(&pf.cpre[0], p.cpre, pf.cpre_cap, stateStream(m));
    freeHandle(&p.x);
    freeHandle(&p.cpre);
    p.x = fx;
    p.cpre = fc;
    p.x_turn = 0;
    p.cpre_turn = 0;
}

fn adoptFixedUnresolved(m: *const Model, turn: *u1, u: *Unresolved, s: S) !void {
    const pf = m.pass_fixed orelse return;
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

/// Checks the pass's unresolved layer, if any, and takes its exact output where the queued chain missed.
fn settleLast(m: *Model, p: *Pass) !bool {
    var u = p.unresolved orelse return false;
    p.unresolved = null;
    defer u.deinit();
    settle_site = .settle_last;
    defer settle_site = .settle;
    const exact = try settleRecord(m, &u) orelse return false;
    if (m.activePassFixed()) |pf| if (p.ids.len <= NARROW_ROWS) {
        defer _ = mlx.mlx_array_free(exact);
        const nxt = p.x_turn ^ 1;
        const fx = try store_mod.storeFixed(&pf.x[nxt], exact, pf.x_cap, stateStream(m));
        freeHandle(&p.x);
        p.x = fx;
        p.x_turn = nxt;
        return true;
    };
    _ = mlx.mlx_array_free(p.x);
    p.x = exact;
    return true;
}

/// Layer `li` over the pass's rows, evaluated, with the new state arrays. At decode widths the layer's routed chain is
/// queued from the stream's cache map and the previous layer's is checked after this one is submitted, so the host
/// never waits on a layer's own picks; a miss in the previous layer rebuilds this one from its exact output.
pub fn passLayer(m: *Model, p: *Pass, li: usize) !void {
    var on = specOn(m, p, li);
    // A layer that cannot queue from the map starts from its predecessor's exact output.
    if (p.unresolved != null and !on) _ = try settleLast(m, p);
    var prior = p.unresolved;
    p.unresolved = null;
    defer if (prior) |*u| u.deinit();
    var undo: ?Undo = null;
    defer if (undo) |*u| u.deinit();
    if (prior != null) undo = try Undo.take(&m.cfg, p.st, li, p.ids.len, m.s);
    p.sh.spec_on = on;
    try buildLayer(m, p, li);
    if (prior == null) return;
    const u = &prior.?;
    var exact = try settleRecord(m, u) orelse return;
    errdefer if (exact.ctx != null) {
        _ = mlx.mlx_array_free(exact);
    };
    if (p.unresolved) |*next| next.deinit();
    p.unresolved = null;
    try undo.?.restore();
    p.sh.clearUnpackedAll();
    _ = mlx.mlx_array_free(p.x);
    _ = mlx.mlx_array_free(p.cpre);
    if (m.activePassFixed() != null and p.ids.len <= NARROW_ROWS) {
        p.x = none;
        p.cpre = none;
        const ex_take = exact;
        exact = none;
        try adoptFixedStream(m, &p.x_turn, &p.cpre_turn, &p.x, &p.cpre, ex_take, handle(u.pre), stateStream(m));
    } else {
        p.x = exact;
        exact = none;
        p.cpre = handle(u.pre);
    }
    // Release the prior layer's unresolved views before rebuilding `li` so both `pf.unres` slots stay sole.
    u.deinit();
    prior = null;
    p.rollbacks += 1;
    try submit(p.x);
    on = specOn(m, p, li);
    p.sh.spec_on = on;
    try buildLayer(m, p, li);
}

/// What a request's own rows take before layer `li`'s block: its Engram write and the DSpark targets its state keeps.
fn layerInput(m: *Model, p: *Pass, li: usize, sc: *Scope, ev: *std.ArrayList(A), wait: bool) !void {
    const gpa = m.gpa;
    const L = p.ids.len;
    if (m.cfg.engram.layerAt(li)) |ei| {
        const hs = &m.hash.?;
        const nc = hs.cols();
        const e = &m.engrams[ei];
        const io = std.Io.Threaded.global_single_threaded.io();
        const t0 = std.Io.Timestamp.now(io, .boot);
        defer m.engram_wait_ns += @intCast(t0.untilNow(io, .boot).nanoseconds);
        if (p.engram_rows[ei].ctx == null) {
            const rt = readStart();
            defer readDone(.engram, rt);
            const raw_eng = if (plan_api.session.mode == .dry)
                try e.table.dequantDryAs(gpa, L * nc, m.act, m.s)
            else if (p.engram_pf) |pf| blk: {
                const raw = try pf.take(p.p0, ei, 0);
                defer raw.deinit(gpa);
                break :blk try e.table.dequantAs(raw, L * nc, m.act, m.s);
            } else blk: {
                const mine = try gpa.alloc(u32, L * nc);
                defer gpa.free(mine);
                for (0..L) |t| @memcpy(mine[t * nc ..][0..nc], p.rows[(t * hs.n_layers + ei) * nc ..][0..nc]);
                if (try e.table.tryReadCached(gpa, mine)) |raw| {
                    defer raw.deinit(gpa);
                    break :blk try e.table.dequantAs(raw, mine.len, m.act, m.s);
                }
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
        const nx = try engramWrite(sc, m, e, p.x, table_rows, p.img);
        if (m.activePassFixed()) |pf| if (L <= NARROW_ROWS and p.targets_fixed) {
            const nxt = p.x_turn ^ 1;
            const fx = try store_mod.storeFixed(&pf.x[nxt], nx, pf.x_cap, sc.s);
            freeHandle(&p.x);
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
    if (m.cfg.engram.layerAt(li)) |ei| if (ei + 1 == m.engrams.len and plan_api.session.mode != .dry) aheadEngram(m, p) catch {};
    const c = &m.cfg;
    if (p.st.ds.len > 0) for (c.dspark.targets[0..c.dspark.n_targets], 0..) |tl, t| if (tl == li) {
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

fn buildLayer(m: *Model, p: *Pass, li: usize) !void {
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
    const piped = pipeOn(m, L);
    const wait = (m.sync_layers or L > exl3.kernels.DECODE_ROWS_MAX) and !piped;
    var ev: std.ArrayList(A) = .empty;
    defer ev.deinit(gpa);
    {
        var sc = m.scope();
        defer sc.deinit();
        try layerInput(m, p, li, &sc, &ev, wait);
        p.sh.img = p.img;
        if (width_probe) |t| try t.put("x_in_{d}", .{li}, p.x);
        const in_ex: ?HcPrev = if (p.pend_ex) |ex| .{ .y = ex.y, .prev = .{ .sp = .{ .pre = p.cpre, .post = ex.post, .comb = ex.comb } } } else null;
        const can_defer = tp.on() and li + 1 < m.cfg.layers and !p.sh.spec_on and L >= 2 and L <= NARROW_ROWS and m.activePassFixed() == null and
            mlx.engine.isStream(m.s) and !piped and !wait and m.trace == null and m.tap == null and width_probe == null and
            prof(m, L) == null and p.img.ctx == null and m.cfg.engram.layerAt(li + 1) == null and
            !(p.st.ds.len > 0 and m.cfg.isDsparkTarget(li + 1)) and !(m.ced_split != null and p.tail != null and li + 1 == m.ced_split.?) and
            m.fused and dim(m.layers[li + 1].hc_attn.fn_w, 0) == (2 + m.cfg.hc_mult) * m.cfg.hc_mult and dim(p.x, 2) % 32 == 0 and
            kernels.hcStageFastFits(p.x, .{ .fn_w = m.layers[li + 1].hc_attn.fn_w, .scale = m.layers[li + 1].hc_attn.scale, .base = m.layers[li + 1].hc_attn.base });
        const out = try blockWith(&sc, m, p.st, li, p.x, in_ex, p.cpre, p.p0, &p.sh, p.span, null, &.{}, can_defer);
        if (p.pend_ex) |ex| {
            ex.deinit();
            p.pend_ex = null;
        }
        if (m.activePassFixed() != null and L <= NARROW_ROWS) {
            try adoptFixedStream(m, &p.x_turn, &p.cpre_turn, &p.x, &p.cpre, out.x, out.pre, sc.s);
            p.unresolved = p.sh.spec;
            p.sh.spec = null;
            if (p.unresolved) |*u| try adoptFixedUnresolved(m, &p.unres_turn, u, sc.s);
        } else {
            _ = mlx.mlx_array_free(p.x);
            _ = mlx.mlx_array_free(p.cpre);
            p.x = out.x;
            p.cpre = out.pre;
            p.pend_ex = out.pend_ex;
            p.unresolved = p.sh.spec;
            p.sh.spec = null;
        }
    }
    if (p.unresolved) |u| try ev.append(gpa, u.idx);
    try ev.append(gpa, p.x);
    try ev.append(gpa, p.cpre);
    if (p.pend_ex) |ex| {
        try ev.append(gpa, ex.y);
        try ev.append(gpa, ex.post);
        try ev.append(gpa, ex.comb);
    }
    try appendStateArrays(gpa, &ev, &p.st.layers[li]);
    try appendVerifyArrays(gpa, &ev, p.st, li);
    if (m.trace) |t| try t.put("stream_{d}", .{li}, p.x);
    if (prof(m, L)) |pf| return pf.mark(.expand, ev.items);
    if (piped) return pipeSubmit(m, ev.items, p.x);
    if (wait) return evalAll(ev.items);
    // Submit layer 0 immediately (overlaps with `extendLazy`/Engram) and flush every 4 resident layers so the GPU stays
    // fed without per-layer CB split overhead or 20-layer tail stalls. When `tp.on()`, `tp.sum` already commits at
    // Attention and MoE, so skip the trailing `asyncEval` to coalesce `hcExpand` into the next layer's Attention CB.
    if (li > 0 and (tp.on() or (li & 3) != 3) and mlx.engine.isStream(m.s) and residentLayer(m, li) and p.unresolved == null) return;
    const vec = mlx.mlx_vector_array_new_data(ev.items.ptr, ev.items.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try asyncEval(vec);
}

/// The pass's logits (f32; `[1, vocab]` for the last position or `[L, vocab]` for every one; the caller frees);
/// the state now covers the chunk.
pub fn finishPass(m: *Model, p: *Pass, want: Want) !A {
    return finishPassHead(m, p, want, try preparePassHead(m, p, want));
}

fn preparePassHead(m: *Model, p: *Pass, want: Want) !A {
    const L = p.ids.len;
    // The head is queued before the host checks the last layer, so the GPU goes from that layer to the logits; a miss
    // there builds the head again from the exact stream.
    const queued = p.unresolved != null and prof(m, L) == null;
    var res = none;
    res = if (queued) try queuedHead(m, p, want) else none;
    errdefer if (res.ctx != null) {
        _ = mlx.mlx_array_free(res);
    };
    if (try settleLast(m, p) and queued) {
        _ = mlx.mlx_array_free(res);
        res = none;
    }
    try advancePass(m, p);
    return res;
}

fn advancePass(m: *Model, p: *Pass) !void {
    const c = &m.cfg;
    const L = p.ids.len;
    reportEngramWait(m, L);
    p.st.n = p.p0 + L;
    if (p.st.ds.len > 0) {
        var msc = m.scope();
        defer msc.deinit();
        const main_rows = try msc.concat(p.targets[0..c.dspark.n_targets], -1); // [L, targets * dim]
        if (p.st.verify) |*v| {
            // Read only by `finishVerify`'s lazy commit, from targets the layers already evaluated.
            if (v.mh.ctx != null) _ = mlx.mlx_array_free(v.mh);
            v.mh = none;
            if (m.onEngine()) {
                try store_mod.writeFixed(&p.st.verify_mh, main_rows, &.{ ci(cfg_mod.ring_slack), ci(c.dspark.n_targets * c.dim) }, msc.s);
                v.mh = try store_mod.headRows(p.st.verify_mh.?, L, msc.s);
            } else {
                v.mh = msc.out(main_rows);
            }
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
        try t.input(t.ctx, c.layers, .head_in, try tsc.rms(try hcCollapse(&tsc, p.x, p.cpre), m.norm, c.eps));
    }
    if (res.ctx == null) res = try headLogits(m, p, want);
    if (width_probe) |t| try t.put("logits", .{}, res);
    if (prof(m, L)) |pf| {
        pf.restart();
        try pf.mark(.head, &.{res});
        pf.report(L, p.p0);
    }
    // The caller's own evaluation of a value built on the logits waits for the head, so the host does not wake between them.
    if (m.defer_head and m.tap == null and prof(m, L) == null) {
        try submit(res);
        m.heads_deferred += 1;
        reportReads(L);
        return res;
    }
    try waitHead(m, res, L);
    return res;
}

fn waitHead(m: *Model, logits: A, rows: usize) !void {
    const t0 = readStart();
    defer readDone(.head, t0);
    try mlx.check(mlx.mlx_array_eval(logits));
    try pipeDrain(m);
    reportReads(rows);
}

fn allGatherLogitsDtype() mlx.mlx_dtype {
    const raw = std.c.getenv("SUSHI_DS41_TP_LOGITS_DTYPE") orelse return .float32;
    const s = std.mem.span(raw);
    if (std.mem.eql(u8, s, "bf16") or std.mem.eql(u8, s, "bfloat16")) return .bfloat16;
    if (std.mem.eql(u8, s, "f16") or std.mem.eql(u8, s, "float16")) return .float16;
    return .float32;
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

fn allGatherVocab(sc: *Scope, local_logits: A, plan: tp.SlicePlan) !A {
    const L = dim(local_logits, 0);
    const loc_v = dim(local_logits, 1);
    const comm_dt = allGatherLogitsDtype();
    const wire_local = if (comm_dt != mlx.mlx_array_dtype(local_logits)) try sc.astype(local_logits, comm_dt) else local_logits;
    const pad_vocab = (try tp.grainRange(plan.head_grains, 0, plan.size)).hi * 128;
    const padded = if (loc_v < pad_vocab)
        try sc.concat(&.{ wire_local, try sc.zeros(&.{ ci(L), ci(pad_vocab - loc_v) }, comm_dt) }, 1)
    else
        wire_local;
    const gathered = try tp.allGather(sc, padded);
    const stitched = try stitchVocabShards(sc, gathered, L, plan);
    return if (mlx.mlx_array_dtype(stitched) != .float32) sc.astype(stitched, .float32) else stitched;
}

fn headLogits(m: *Model, p: *const Pass, want: Want) !A {
    const L = p.ids.len;
    var sc = m.scope();
    defer sc.deinit();
    const xs = if (want == .last) try sc.slice(p.x, 0, L - 1, L) else p.x;
    const ps = if (want == .last) try sc.slice(p.cpre, 0, L - 1, L) else p.cpre;
    const local = try projectHead(&sc, m, xs, ps);
    if (m.vocabSharded() and m.greedy_head and !m.want_logprobs and plan_api.session.mode != .dry and (want == .last or L == 1)) {
        const mask_opt: ?A = if (m.use_suppress) m.suppress_slice else null;
        const packed_local = try kernels.localMaxIdxMasked(&sc, local, m.vocab_lo, mask_opt);
        const gathered = try tp.allGather(&sc, packed_local);
        const pick = sc.out(try kernels.globalPickU32(&sc, gathered));
        if (m.pick_fixed[0] != null) {
            defer _ = mlx.mlx_array_free(pick);
            const blocks: *[2]?A = if (m.bound) |r| &r.pick_fixed else &m.pick_fixed;
            const turn_ptr: *u1 = if (m.bound) |r| &r.pick_turn else &m.pick_turn;
            const turn = try store_mod.pickSolePair(blocks, turn_ptr, sc.s);
            const out_blk = &blocks[turn];
            try store_mod.writeFixed(out_blk, pick, &.{1}, sc.s);
            var view = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(view);
            try mlx.check(mlx.mlx_slice(&view, out_blk.*.?, &[_]c_int{0}, 1, &[_]c_int{1}, 1, &[_]c_int{1}, 1, sc.s));
            return view;
        }
        return pick;
    }
    const raw = sc.out(if (m.vocabSharded()) try allGatherVocab(&sc, local, m.head_plan.?) else local);
    const rows: usize = if (want == .last) 1 else L;
    if (m.logits_fixed[0] != null and rows <= @as(usize, @intCast(m.logits_rows))) {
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

fn projectHead(sc: *Scope, m: *Model, xs: A, ps: A) !A {
    const hn = try sc.rms(try hcCollapse(sc, xs, ps), m.norm, m.cfg.eps);
    return m.head.apply(sc, try sc.astype(hn, .float32));
}

/// `headLogits`, submitted.
fn queuedHead(m: *Model, p: *const Pass, want: Want) !A {
    const res = try headLogits(m, p, want);
    errdefer _ = mlx.mlx_array_free(res);
    try submit(res);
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

/// `extendVision` of a prefill chunk whose request goes on with the tokens `ahead`: their Engram rows are read while
/// this chunk runs, and the next pass starts with them when it is that chunk. Any other pass reads its own.
pub fn extendAhead(m: *Model, ids: []const u32, want: Want, span: usize, vision: ?VisionRows, ahead: []const u32) !A {
    errdefer m.dropAhead();
    const st = try ensureState(m);
    transient_peak.begin();
    defer transient_peak.end(if (st.verify != null) .verify else if (ids.len > NARROW_ROWS) .prefill_chunk else .decode, ids.len, null);
    var pass = try beginPassWith(m, st, ids, st.n, span, vision);
    defer pass.deinit(m.gpa);
    try adoptInitialPassFixed(m, &pass);
    pass.ahead = ahead;
    planCed(m, &pass, want);
    try prefetchEngram(m, &pass);
    for (0..m.cfg.layers) |li| try passLayer(m, &pass, li);
    const logits = try finishPass(m, &pass, want);
    return logits;
}

/// One request in a joined forward: its own state, and the ids it steps by.
pub const Seg = struct { request: *Request, ids: []const u32 };

/// Advances each request of `segs` by its `ids` (1 row for plain decode, or `1..ring_slack` rows for grouped DSpark
/// verify) in one forward, and returns the logits of every row (f32 `[sum(sg.ids.len), vocab]` in `segs` order; the
/// caller frees). Each request keeps its own pass and attention state; a layer joins all rows for every projection and
/// routed MoE. A row is its request's solo step/verify bit for bit (`serves_rows`).
pub fn extendRows(m: *Model, segs: []const Seg) !A {
    const n = segs.len;
    const cap = m.servedJoinedRows();
    if (n == 0 or n > cap) return error.Dsv41RowsWidth;
    var total_rows: usize = 0;
    for (segs, 0..) |sg, i| {
        if (sg.ids.len == 0 or sg.ids.len > cfg_mod.ring_slack) return error.Dsv41RowsWidth;
        total_rows += sg.ids.len;
        if (sg.request.state == null) return error.Dsv41NoLiveState;
        for (segs[0..i]) |other| if (other.request == sg.request) return error.Dsv41RowsSameRequest;
    }
    if (total_rows == 0 or total_rows > cap) return error.Dsv41RowsWidth;
    const gpa = m.gpa;
    errdefer m.dropAhead();
    transient_peak.begin();
    defer transient_peak.end(.decode, total_rows, null);
    const passes = try gpa.alloc(Pass, n);
    defer gpa.free(passes);
    var begun: usize = 0;
    defer for (passes[0..begun]) |*p| p.deinit(gpa);
    for (segs, passes, 0..) |sg, *p, i| {
        const st = &sg.request.state.?;
        p.* = try beginPassWith(m, st, sg.ids, st.n, SPAN, null);
        p.sh.slot = @intCast(i);
        p.targets_fixed = false;
        begun += 1;
    }
    var joined = try Shared.init(gpa, 1);
    defer joined.deinit(gpa);
    var rows: JoinedRows = .{};
    defer rows.deinit();
    prefetchJoinedEngram(m, passes, &rows, total_rows);
    for (0..m.cfg.layers) |li| try passLayerRows(m, passes, &joined, li, &rows, total_rows);
    _ = try settleLastRows(m, &rows);
    // One vocabulary projection and one wait for every joined row; a tap, trace or profile keeps each pass's own head.
    if (m.head.stq != null and m.tap == null and m.trace == null and m.profile == null and width_probe == null) {
        var sc = m.scope();
        defer sc.deinit();
        if (!try commitMainJoined(&sc, m, passes)) {
            for (passes) |*p| try advancePass(m, p);
        }
        const local = try projectHead(&sc, m, rows.x, rows.pre);
        const out = if (m.vocabSharded()) try allGatherVocab(&sc, local, m.head_plan.?) else local;
        if (m.defer_head) {
            try submit(out);
            m.heads_deferred += 1;
            reportReads(total_rows);
        } else {
            try waitHead(m, out, total_rows);
        }
        return sc.out(out);
    }
    try rows.split(m, passes);
    const heads = try gpa.alloc(A, n);
    defer gpa.free(heads);
    var made: usize = 0;
    defer for (heads[0..made]) |h| {
        _ = mlx.mlx_array_free(h);
    };
    for (passes, heads) |*p, *h| {
        h.* = try finishPass(m, p, if (p.ids.len > 1) .all else .last);
        made += 1;
    }
    var sc = m.scope();
    defer sc.deinit();
    const out = sc.out(try sc.concat(heads, 0));
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

/// Test seam: true splits a joined forward's rows at every layer, as it did before `layerTakesOwnInput`.
pub var split_every_layer: bool = false;

/// Whether layer `li` reads or writes a request's own rows before its block: its Engram rows or the tap.
/// DSpark targets are captured directly from joined `x` without splitting/concatting rows.
pub fn layerTakesOwnInput(m: *const Model, li: usize) bool {
    return split_every_layer or m.tap != null or m.cfg.engram.layerAt(li) != null;
}

/// Captures DSpark target `mean(x, axis=1)` directly from joined `x` `[L, hc, dim]` into each pass's `p.targets[t]`,
/// avoiding per-layer `rows.split` + `concat` on target layers.
fn captureJoinedTargets(sc: *Scope, m: *const Model, ps: []Pass, segs: []const AttnSeg, li: usize, x: A, ev: *std.ArrayList(A)) !void {
    const c = &m.cfg;
    const ti: usize = for (c.dspark.targets[0..c.dspark.n_targets], 0..) |tl, t| {
        if (tl == li) break t;
    } else return;
    var any = false;
    for (ps) |*p| if (p.st.ds.len > 0) {
        any = true;
        break;
    };
    if (!any) return;
    const mean_all = try sc.astype(try sc.mean(try sc.astype(x, .float32), 1, false), m.act);
    if (m.activePassFixed()) |pf| if (dim(mean_all, 0) <= NARROW_ROWS and pf.targets[ti] != null) {
        // Free prior per-pass views first so `pf.targets[ti]` keeps refcount 1 during `storeFixed` (including arm1 rollback),
        // keeping all returned slices external instead of exporting `mean_all` out of `arm0`/`retry_f`.
        for (ps) |*p| if (p.targets[ti].ctx != null) {
            _ = mlx.mlx_array_free(p.targets[ti]);
            p.targets[ti] = none;
        };
        const fixed_all = try store_mod.storeFixed(&pf.targets[ti], mean_all, pf.target_cap, sc.s);
        defer _ = mlx.mlx_array_free(fixed_all);
        for (ps, segs) |*p, sg| if (p.st.ds.len > 0) {
            p.targets[ti] = sc.out(try sc.slice(fixed_all, 0, sg.row, sg.row + sg.rows));
            if (!mlx.engine.isStream(m.s)) try ev.append(m.gpa, p.targets[ti]);
        };
        return;
    };
    for (ps, segs) |*p, sg| if (p.st.ds.len > 0) {
        if (p.targets[ti].ctx != null) _ = mlx.mlx_array_free(p.targets[ti]);
        p.targets[ti] = sc.out(try sc.slice(mean_all, 0, sg.row, sg.row + sg.rows));
        if (!mlx.engine.isStream(m.s)) try ev.append(m.gpa, p.targets[ti]);
    };
}

/// A joined forward's rows between layers: every request's rows in one array, split per request (`Pass.x`, `Pass.cpre`)
/// only before a layer that takes a request's own input and after the last.
const JoinedRows = struct {
    x: A = none,
    pre: A = none,
    unresolved: ?Unresolved = null,
    rollbacks: usize = 0,
    x_turn: u1 = 0,
    cpre_turn: u1 = 0,
    unres_turn: u1 = 0,
    engram_pf: ?*engram.Prefetch = null,
    engram_rows: [cfg_mod.max_engram]A = @splat(none),

    fn deinitArrays(self: *JoinedRows) void {
        if (self.x.ctx != null) _ = mlx.mlx_array_free(self.x);
        if (self.pre.ctx != null) _ = mlx.mlx_array_free(self.pre);
        self.x = none;
        self.pre = none;
    }

    fn deinit(self: *JoinedRows) void {
        self.deinitArrays();
        if (self.unresolved) |*u| u.deinit();
        self.unresolved = null;
        if (self.engram_pf) |pf| pf.finish();
        self.engram_pf = null;
        for (&self.engram_rows) |*r| if (r.ctx != null) {
            _ = mlx.mlx_array_free(r.*);
            r.* = none;
        };
    }

    /// Each request's rows back into its pass, owned there.
    fn split(self: *JoinedRows, m: *Model, ps: []Pass) !void {
        var sc = m.scope();
        defer sc.deinit();
        var row: usize = 0;
        for (ps) |*p| {
            const r1 = row + p.ids.len;
            p.x = sc.out(try sc.contiguous(try sc.slice(self.x, 0, row, r1)));
            p.cpre = sc.out(try sc.contiguous(try sc.slice(self.pre, 0, row, r1)));
            row = r1;
        }
        self.deinitArrays();
    }
};

/// Starts a background `engram.Prefetch` on `m.engram_pool` for all joined rows before layer 0 whenever any joined
/// Engram row misses `RowCache`, hiding SSD reads behind layer 0 (for layer 1) and layers 0..13 (for layer 14).
fn prefetchJoinedEngram(m: *Model, ps: []const Pass, rows: *JoinedRows, total_rows: usize) void {
    if (plan_api.session.mode == .dry) return;
    const hs = &(m.hash orelse return);
    if (m.engrams.len == 0 or !m.decode_engram_ahead or ps.len <= 1 or split_every_layer or
        m.tap != null or m.profile != null or total_rows == 0 or total_rows > NARROW_ROWS) return;
    for (m.engrams) |*e| if (e.wkv.stq == null) return;
    const cols = hs.cols();
    const n_layers = hs.n_layers;
    if (n_layers != m.engrams.len or cols > engram.MAX_COLS) return;
    var all_ids_buf: [NARROW_ROWS * cfg_mod.max_engram * engram.MAX_COLS]u32 = undefined;
    const all_ids = all_ids_buf[0 .. total_rows * n_layers * cols];
    var off: usize = 0;
    for (ps) |p| {
        @memcpy(all_ids[off..][0..p.rows.len], p.rows);
        off += p.rows.len;
    }
    var mine_buf: [NARROW_ROWS * engram.MAX_COLS]u32 = undefined;
    var all_cached = true;
    for (m.engrams, 0..) |*e, ei| {
        const cache = e.table.cache orelse {
            all_cached = false;
            break;
        };
        const mine = mine_buf[0 .. total_rows * cols];
        for (0..total_rows) |t| @memcpy(mine[t * cols ..][0..cols], all_ids[(t * n_layers + ei) * cols ..][0..cols]);
        if (!cache.hasAll(mine)) {
            all_cached = false;
            break;
        }
    }
    if (all_cached) return;
    var tables: [cfg_mod.max_engram]*const engram.Table = undefined;
    for (m.engrams, 0..) |*e, i| tables[i] = &e.table;
    rows.engram_pf = engram.Prefetch.startWithPool(m.engram_pool, m.gpa, tables[0..m.engrams.len], &.{.{ .at = 0, .len = total_rows, .ids = all_ids }}, cols, total_rows) catch null;
}

/// An Engram layer of a joined forward with an STQ table: every request's ids in one gather and one projection, in
/// request order, the bytes each request's own lookup gives. Null where a request must take its own input.
fn joinedEngram(sc: *Scope, m: *Model, ps: []const Pass, rows: *JoinedRows, li: usize, x: A) !?A {
    const ei = m.cfg.engram.layerAt(li) orelse return null;
    const e = &m.engrams[ei];
    if (x.ctx == null or ps.len == 1 or e.wkv.stq == null or split_every_layer or
        m.tap != null or m.profile != null) return null;

    const cols = m.hash.?.cols();
    var total_tokens: usize = 0;
    for (ps) |p| total_tokens += p.ids.len;

    if (rows.engram_rows[ei].ctx == null) {
        const io = std.Io.Threaded.global_single_threaded.io();
        const t0 = std.Io.Timestamp.now(io, .boot);
        defer m.engram_wait_ns += @intCast(t0.untilNow(io, .boot).nanoseconds);
        const rt = readStart();
        defer readDone(.engram, rt);
        const raw_eng = if (plan_api.session.mode == .dry)
            try e.table.dequantDryAs(sc.a, total_tokens * cols, m.act, m.s)
        else if (rows.engram_pf) |pf| blk: {
            const raw = try pf.take(0, ei, 0);
            defer raw.deinit(m.gpa);
            break :blk try e.table.dequantAs(raw, total_tokens * cols, m.act, m.s);
        } else blk: {
            const ids = try sc.a.alloc(u32, total_tokens * cols);
            defer sc.a.free(ids);
            const n_layers = m.hash.?.n_layers;
            var dst: usize = 0;
            for (ps) |p| {
                for (0..p.ids.len) |t| {
                    @memcpy(ids[dst * cols ..][0..cols], p.rows[(t * n_layers + ei) * cols ..][0..cols]);
                    dst += 1;
                }
            }
            if (try e.table.tryReadCached(sc.a, ids)) |raw| {
                defer raw.deinit(sc.a);
                break :blk try e.table.dequantAs(raw, ids.len, m.act, m.s);
            }
            // Hand off the open GPU pass before reading Engram table rows from SSD so GPU work overlaps disk I/O.
            if (mlx.engine.isStream(m.s)) try mlx.engine.submit();
            break :blk try e.table.gatherAs(sc.a, ids, m.act, m.s);
        };
        if (m.pass_fixed) |pf| if (total_tokens <= NARROW_ROWS and pf.engram_rows[ei] != null) {
            defer _ = mlx.mlx_array_free(raw_eng);
            rows.engram_rows[ei] = try store_mod.storeFixed(&pf.engram_rows[ei], raw_eng, pf.engram_cap, m.s);
        } else {
            rows.engram_rows[ei] = sc.out(try sc.keep(raw_eng));
        } else {
            rows.engram_rows[ei] = sc.out(try sc.keep(raw_eng));
        }
    }
    return try engramApply(sc, m, e, x, rows.engram_rows[ei]);
}

/// Whether layer `li` of a joined forward queues its routed chain speculatively from the stream's cache map.
fn specOnRows(m: *const Model, total_rows: usize, rollbacks: usize, li: usize) bool {
    if (!m.route_spec or m.sync_layers or total_rows > exl3.kernels.DECODE_ROWS_MAX or specCapReached(rollbacks, m.route_spec_rebuilds, li)) return false;
    if (m.trace != null or m.profile != null or m.tap != null) return false;
    const hk = switch (m.experts) {
        .resident => return false,
        .hook => |hk| hk,
    };
    const sp = hk.spec orelse return false;
    return sp.can(hk.ctx, li);
}

/// Settles the joined forward's last unresolved speculative routed layer, if any.
fn settleLastRows(m: *Model, rows: *JoinedRows) !bool {
    var u = rows.unresolved orelse return false;
    rows.unresolved = null;
    defer u.deinit();
    settle_site = .settle_last;
    defer settle_site = .settle;
    const exact = try settleRecord(m, &u) orelse return false;
    if (m.pass_fixed) |pf| {
        defer _ = mlx.mlx_array_free(exact);
        const nxt = rows.x_turn ^ 1;
        const fx = try store_mod.storeFixed(&pf.x[nxt], exact, pf.x_cap, stateStream(m));
        freeHandle(&rows.x);
        rows.x = fx;
        rows.x_turn = nxt;
        return true;
    }
    if (rows.x.ctx != null) _ = mlx.mlx_array_free(rows.x);
    rows.x = exact;
    return true;
}

/// Layer `li` of a joined forward with overlapped route speculation (`passLayer` over all joined requests): submits
/// layer `li` before settling layer `li - 1`'s streamed cache map, rolling back every pass's layer-`li` state on miss.
fn passLayerRows(m: *Model, ps: []Pass, joined: *Shared, li: usize, rows: *JoinedRows, total_rows: usize) !void {
    var on = specOnRows(m, total_rows, rows.rollbacks, li);
    if (rows.unresolved != null and !on) _ = try settleLastRows(m, rows);
    var prior = rows.unresolved;
    rows.unresolved = null;
    defer if (prior) |*u| u.deinit();
    var undos: [16]Undo = undefined;
    var n_undo: usize = 0;
    defer for (undos[0..n_undo]) |*u| u.deinit();
    if (prior != null) {
        for (ps) |*p| {
            undos[n_undo] = try Undo.take(&m.cfg, p.st, li, p.ids.len, m.s);
            n_undo += 1;
        }
    }
    joined.spec_on = on;
    try buildLayerRows(m, ps, joined, li, rows);
    if (prior == null) return;
    const u = &prior.?;
    var exact = try settleRecord(m, u) orelse return;
    errdefer if (exact.ctx != null) {
        _ = mlx.mlx_array_free(exact);
    };
    if (rows.unresolved) |*next| next.deinit();
    rows.unresolved = null;
    for (undos[0..n_undo]) |*un| try un.restore();
    for (ps) |*p| p.sh.clearUnpackedAll();
    rows.deinitArrays();
    if (m.pass_fixed != null and total_rows <= NARROW_ROWS) {
        const ex_take = exact;
        exact = none;
        try adoptFixedStream(m, &rows.x_turn, &rows.cpre_turn, &rows.x, &rows.pre, ex_take, handle(u.pre), stateStream(m));
    } else {
        rows.x = exact;
        exact = none;
        rows.pre = handle(u.pre);
    }
    // Release the prior layer's unresolved views before rebuilding `li` so both `pf.unres` slots stay sole.
    u.deinit();
    prior = null;
    rows.rollbacks += 1;
    try submit(rows.x);
    on = specOnRows(m, total_rows, rows.rollbacks, li);
    joined.spec_on = on;
    try buildLayerRows(m, ps, joined, li, rows);
}

/// Layer `li` of a joined forward: each request's own input, then one block over all rows.
fn buildLayerRows(m: *Model, ps: []Pass, joined: *Shared, li: usize, rows: *JoinedRows) !void {
    const gpa = m.gpa;
    var sc = m.scope();
    defer sc.deinit();
    var ev: std.ArrayList(A) = .empty;
    defer ev.deinit(gpa);
    const segs = try gpa.alloc(AttnSeg, ps.len);
    defer gpa.free(segs);
    var row: usize = 0;
    for (ps, segs) |*p, *sg| {
        sg.* = .{ .st = p.st, .p0 = p.p0, .sh = &p.sh, .span = p.span, .row = row, .rows = p.ids.len };
        row += p.ids.len;
    }
    var x = rows.x;
    var pre = rows.pre;
    if (try joinedEngram(&sc, m, ps, rows, li, x)) |written| {
        x = written;
        try captureJoinedTargets(&sc, m, ps, segs, li, x, &ev);
    } else if (x.ctx == null or layerTakesOwnInput(m, li)) {
        if (x.ctx != null) try rows.split(m, ps);
        const xs = try gpa.alloc(A, ps.len);
        defer gpa.free(xs);
        const pres = try gpa.alloc(A, ps.len);
        defer gpa.free(pres);
        for (ps, xs, pres) |*p, *xx, *pp| {
            try layerInput(m, p, li, &sc, &ev, false);
            xx.* = p.x;
            pp.* = p.cpre;
        }
        x = try sc.concat(xs, 0);
        pre = try sc.concat(pres, 0);
        for (ps) |*p| {
            _ = mlx.mlx_array_free(p.x);
            _ = mlx.mlx_array_free(p.cpre);
            p.x = none;
            p.cpre = none;
        }
    } else {
        try captureJoinedTargets(&sc, m, ps, segs, li, x, &ev);
    }
    const out = try block(&sc, m, ps[0].st, li, x, pre, 0, joined, SPAN, null, segs);
    if (m.pass_fixed != null and dim(out.x, 0) <= NARROW_ROWS) {
        try adoptFixedStream(m, &rows.x_turn, &rows.cpre_turn, &rows.x, &rows.pre, out.x, out.pre, sc.s);
        rows.unresolved = joined.spec;
        joined.spec = null;
        if (rows.unresolved) |*u| try adoptFixedUnresolved(m, &rows.unres_turn, u, sc.s);
    } else {
        rows.deinitArrays();
        rows.x = out.x;
        rows.pre = out.pre;
        rows.unresolved = joined.spec;
        joined.spec = null;
    }
    if (rows.unresolved) |u| try ev.append(gpa, u.idx);
    if (li > 0 and (tp.on() or (li & 3) != 3) and mlx.engine.isStream(m.s) and residentLayer(m, li) and rows.unresolved == null) return;
    try ev.append(gpa, rows.x);
    try ev.append(gpa, rows.pre);
    for (ps) |*p| {
        try appendStateArrays(gpa, &ev, &p.st.layers[li]);
        try appendVerifyArrays(gpa, &ev, p.st, li);
    }
    const vec = mlx.mlx_vector_array_new_data(ev.items.ptr, ev.items.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try asyncEval(vec);
}

/// Whether a decode forward can queue its layer 0 before the host has read its token: that layer reads no Engram rows.
pub fn lazyStartOk(m: *const Model) bool {
    return m.lazy_start and m.lazy_head and m.cfg.engram.layerAt(0) == null and m.trace == null and m.profile == null and m.tap == null and !m.sync_layers;
}

/// `extendAhead` of one token that is still being computed on the GPU: `id` (`[1, 1]` u32, queued by the caller) feeds
/// the embedding gather, and layer 0 is queued behind it, so the GPU goes from the last head into layer 0 while the host
/// reads the token for the Engram rows and the layers after. Text only (no image rows, no ahead ids).
pub fn extendLazy(m: *Model, id: A, host: *[1]u32) !A {
    errdefer m.dropAhead();
    const st = try ensureState(m);
    transient_peak.begin();
    defer transient_peak.end(.decode, 1, null);
    try flushMain(m, st);
    const hist0 = st.hist.items.len;
    errdefer st.hist.shrinkRetainingCapacity(hist0);
    var pass: Pass = .{ .st = st, .ids = host, .p0 = st.n, .span = SPAN, .rows = &.{}, .x = none, .cpre = none, .sh = try Shared.init(m.gpa, 1) };
    defer pass.deinit(m.gpa);
    {
        var sc = m.scope();
        defer sc.deinit();
        pass.x, pass.cpre = try startStreams(&sc, m, try m.embed.rows(&sc, try sc.reshape(id, &.{1}), m.act), 1);
    }
    try adoptInitialPassFixed(m, &pass);
    try passLayer(m, &pass, 0);
    try mlx.check(mlx.mlx_array_eval(id));
    host[0] = (mlx.mlx_array_data_uint32(id) orelse return error.InvalidDsv41Input)[0];
    if (m.hash) |*hs| {
        const comp = m.compressedId(host[0]);
        pass.rows = try m.gpa.alloc(u32, hs.n_layers * hs.cols());
        hs.rows(st.hist.items, &.{comp}, pass.rows);
        try st.hist.append(m.gpa, comp);
    }
    try prefetchEngram(m, &pass);
    for (1..m.cfg.layers) |li| try passLayer(m, &pass, li);
    m.lazy_starts += 1;
    const logits = try finishPass(m, &pass, .last);
    return logits;
}

/// At debug level: the Engram wait of each wide chunk, and the mean of every 64 decode forwards.
fn reportEngramWait(m: *Model, L: usize) void {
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
fn prefetchEngram(m: *Model, p: *Pass) !void {
    if (plan_api.session.mode == .dry) return;
    const carried = m.engram_ahead;
    m.engram_ahead = null;
    var adopted = false;
    defer if (carried) |pf| if (!adopted) pf.finish();
    const hs = &(m.hash orelse return);
    if (m.engrams.len == 0 or (!m.decode_engram_ahead and p.ids.len <= NARROW_ROWS)) return;
    if (carried) |pf| if (pf.matches(p.p0, p.rows)) {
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
        p.engram_pf = try engram.Prefetch.startWithPool(m.engram_pool, m.gpa, tables[0..m.engrams.len], &.{.{ .at = p.p0, .len = p.ids.len, .ids = p.rows }}, hs.cols(), p.ids.len);
    }
    if (p.engram_pf.?.finished()) aheadEngram(m, p) catch {};
}

/// Starts reading the rows of `p.ahead` (a chunk of the request after this one) once this pass's own are in RAM, so they
/// arrive while its layers run and the SSD is not shared. Host memory: one chunk's rows, 264 B for each of the
/// 24 row ids of 2 tables a token. A failure leaves the next pass to read its own.
fn aheadEngram(m: *Model, p: *Pass) !void {
    if (plan_api.session.mode == .dry) return;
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
    m.engram_ahead = try engram.Prefetch.startWithPool(m.engram_pool, gpa, tables[0..m.engrams.len], &.{.{ .at = p.st.hist.items.len, .len = comp.len, .ids = rows }}, hs.cols(), comp.len);
}

/// Whether the pass's chunk runs the CED decoder over its last rows only: it does when it is wider than the window and
/// `finishPass` will take the last row's logits.
pub fn planCed(m: *const Model, p: *Pass, want: Want) void {
    p.tail = cedTail(m, p.st, p.ids.len, want);
}

/// The rows of an `L`-row chunk the CED decoder runs over: its last `window` when the chunk is wider and wants the
/// last row's logits (a verify block, all rows' logits and a calibration capture run every layer over every row).
fn cedTail(m: *const Model, st: *const State, L: usize, want: Want) ?usize {
    return if (m.tap != null) null else cedRows(m, st, L, want);
}

fn cedRows(m: *const Model, st: *const State, L: usize, want: Want) ?usize {
    if (m.ced_split == null or want != .last or st.verify != null) return null;
    const w: usize = m.cfg.window;
    return if (L > w) w else null;
}

/// CED beside a pass that runs every layer over every row (a calibration capture): before the decoder's first layer,
/// the pass's last `window` rows as a pass of their own, which the decoder layers then run after `p` (the compressor
/// skipped, `p` ran it) and whose `finishPass` gives the CED prefill's last-row logits. Null where `p` does not replay.
pub fn cedFork(m: *const Model, p: *const Pass, want: Want) !?Pass {
    const L = p.ids.len;
    const t = cedRows(m, p.st, L, want) orelse return null;
    const gpa = m.gpa;
    var sc = m.scope();
    defer sc.deinit();
    const x = sc.out(try sc.slice(p.x, 0, L - t, L));
    errdefer _ = mlx.mlx_array_free(x);
    const pre = sc.out(try sc.slice(p.cpre, 0, L - t, L));
    errdefer _ = mlx.mlx_array_free(pre);
    const img = if (p.img.ctx != null) sc.out(try sc.slice(p.img, 0, L - t, L)) else none;
    errdefer if (img.ctx != null) {
        _ = mlx.mlx_array_free(img);
    };
    try evalAll(if (img.ctx != null) &.{ x, pre, img } else &.{ x, pre });
    var sh = try Shared.init(gpa, (t + p.span - 1) / p.span);
    errdefer sh.deinit(gpa);
    sh.floor = p.p0 + L - t;
    return .{ .st = p.st, .ids = p.ids[L - t ..], .p0 = p.p0 + L - t, .span = p.span, .rows = try gpa.alloc(u32, 0), .x = x, .cpre = pre, .sh = sh, .img = img };
}

/// A prompt chunk whose CED decoder tail nothing reads: another chunk wider than the window follows it in the same
/// prefill. The tail would only fill the decoder's and the DSpark stages' window rings (`window` rows), and the next
/// chunk's tail overwrites those rows before any query reads one: its band starts at its own first row (`cedReplay`).
/// So the chunk runs the encoder layers and the split layer's compressor over every row, then stops: no decoder, no
/// DSpark rows, no head. A caller that takes a restore point at this boundary, or whose next chunk is no wider than the
/// window, must not use it: the rings it leaves are not the ones the window reads.
pub fn extendState(m: *Model, ids: []const u32, span: usize, vision: ?VisionRows, ahead: []const u32) !void {
    const split = m.ced_split orelse return error.Dsv41NoCedSplit;
    errdefer m.dropAhead();
    const st = try ensureState(m);
    if (st.verify != null or ids.len <= m.cfg.window) return error.Dsv41NoCedSplit;
    transient_peak.begin();
    defer transient_peak.end(.prefill_chunk, ids.len, null);
    var pass = try beginPassWith(m, st, ids, st.n, span, vision);
    defer pass.deinit(m.gpa);
    try adoptInitialPassFixed(m, &pass);
    pass.ahead = ahead;
    try prefetchEngram(m, &pass);
    for (0..split) |li| try passLayer(m, &pass, li);
    _ = try settleLast(m, &pass);
    {
        var sc = m.scope();
        defer sc.deinit();
        try cedCompress(&sc, m, &pass, split);
    }
    var ev: std.ArrayList(A) = .empty;
    defer ev.deinit(m.gpa);
    try appendStateArrays(m.gpa, &ev, &st.layers[split]);
    // With resident experts the next chunk keeps the GPU busy behind this one's last layers; its caller drains
    // (`pipeDrain`) before it reads the state. A streamed expert's next refill must not race a queued reader.
    if (pipeOn(m, ids.len) and !streamsExperts(m)) {
        try submitAll(ev.items);
    } else {
        try evalAll(ev.items);
        try pipeDrain(m);
    }
    reportEngramWait(m, ids.len);
    st.n = pass.p0 + ids.len;
    m.state_only_used += 1;
    if (prof(m, ids.len)) |pf| {
        pf.restart();
        pf.report(ids.len, pass.p0);
    }
}

/// The CED decoder's first layer `li` over every row of the pass: only its compressor, whose ratio-1 rows (and index
/// keys) every later layer reads.
fn cedCompress(sc: *Scope, m: *Model, p: *Pass, li: usize) !void {
    const ly = &m.layers[li];
    const pa = try hcPre(sc, m, p.x, null, p.cpre, &ly.hc_attn, ly.attn_norm);
    try compress(sc, m, p.st, li, pa.h, p.p0, none, &p.sh, null);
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
    try appendStateArrays(gpa, &ev, &p.st.layers[li]);
    try evalAll(ev.items);
    var sh = try Shared.init(gpa, (t + p.span - 1) / p.span);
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

// ── DSpark ───────────────────────────────────────────────────────────────

/// How `commitMain` leaves the stage rings: evaluated before it returns, or as a graph the next pass submits (a draft
/// or a capture reading a ring evaluates it on its own).
const Commit = enum { wait, lazy };

/// The stages' window rows for the committed positions [p0, p0 + n): the target layers' main stream
/// `main_norm(main_proj(rows))`, `rows` `[n, targets * dim]`, through each stage's own key path.
fn commitMain(sc: *Scope, m: *Model, st: *State, rows: A, p0: usize, how: Commit) !void {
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
    const pos = try posArray(sc, base_p0, n, 1);
    const fus = fusedOn(sc, m) and kernels.kvRowFits(c.head_dim);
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
        try ring.write(try windowRow(sc, m, ly, kv_proj, m.rope_plain.freqs, pos), base_p0, sc.s);
    }
    st.main_lazy = how == .lazy and !mlx.engine.isStream(sc.s);
    if (how == .lazy) return;
    var ev: std.ArrayList(A) = .empty;
    defer ev.deinit(sc.a);
    for (st.ds) |r| try ev.append(sc.a, r.buf.array);
    const t0 = readStart();
    defer readDone(.state, t0);
    try evalAll(ev.items);
}

/// Joins `advancePass` + `commitMain` across all non-verify passes of `extendRows` so the ~40 MB `ds.main_proj` and
/// every stage `wkv` are read once instead of N times. Returns false to fall back to per-pass `advancePass`.
fn commitMainJoined(sc: *Scope, m: *Model, passes: []Pass) !bool {
    const ds = &(m.dspark orelse return false);
    if (passes.len <= 1 or m.trace != null or ds.main_proj.stq == null) return false;
    const c = &m.cfg;
    const n_stages = c.n_mtp;
    for (0..n_stages) |si| if (m.layers[c.layers + si].wkv.stq == null) return false;

    var commit_rows: usize = 0;
    var commit_passes: usize = 0;
    for (passes) |*p| {
        if (p.st.ds.len > 0 and p.st.verify == null) {
            commit_rows += p.ids.len;
            commit_passes += 1;
        }
    }
    if (commit_passes <= 1 or commit_rows > m.maxJoinedRows()) return false;

    const parts = try sc.a.alloc(A, commit_passes);
    defer sc.a.free(parts);
    var pi: usize = 0;
    for (passes) |*p| {
        reportEngramWait(m, p.ids.len);
        p.st.n = p.p0 + p.ids.len;
        if (p.st.ds.len == 0) continue;
        const main_rows = try sc.concat(p.targets[0..c.dspark.n_targets], -1);
        if (p.st.verify) |*v| {
            if (v.mh.ctx != null) _ = mlx.mlx_array_free(v.mh);
            v.mh = none;
            if (m.onEngine()) {
                try store_mod.writeFixed(&p.st.verify_mh, main_rows, &.{ ci(cfg_mod.ring_slack), ci(c.dspark.n_targets * c.dim) }, sc.s);
                v.mh = try store_mod.headRows(p.st.verify_mh.?, p.ids.len, sc.s);
            } else {
                v.mh = sc.out(main_rows);
            }
        } else {
            parts[pi] = main_rows;
            pi += 1;
        }
    }
    const all_rows = try sc.concat(parts, 0);
    const main_x = try sc.rms(try ds.main_proj.apply(sc, all_rows), ds.main_norm, c.eps);
    const fus = fusedOn(sc, m) and kernels.kvRowFits(c.head_dim);
    for (0..n_stages) |si| {
        const ly = &m.layers[c.layers + si];
        const kv_all = try ly.wkv.apply(sc, main_x);
        var r0: usize = 0;
        for (passes) |*p| {
            if (p.st.ds.len == 0 or p.st.verify != null) continue;
            const r1 = r0 + p.ids.len;
            const ring = &p.st.ds[si];
            const kv_mine = try sc.slice(kv_all, 0, r0, r1);
            const pos = try posArray(sc, p.p0, p.ids.len, 1);
            if (!(fus and ring.dt == mlx.mlx_array_dtype(kv_mine) and ring.width == c.head_dim and
                try kernels.kvRowRingInPlace(sc, kv_mine, ly.kv_norm, m.rope_plain.freqs, pos, c.rope_dim, c.eps, m.qat_on, ring.buf.array, ring.cap)))
            {
                try ring.write(try windowRow(sc, m, ly, kv_mine, m.rope_plain.freqs, pos), p.p0, sc.s);
            }
            r0 = r1;
        }
    }
    for (passes) |*p| if (p.st.ds.len > 0 and p.st.verify == null) {
        p.st.main_lazy = !mlx.engine.isStream(sc.s);
    };
    return true;
}

/// Submits the commit a step left lazy, so the GPU runs it while the host builds the next pass.
fn flushMain(m: *const Model, st: *State) !void {
    if (!st.main_lazy) return;
    st.main_lazy = false;
    if (mlx.engine.isStream(m.s)) return;
    var bufs: [cfg_mod.max_targets]A = undefined;
    if (st.ds.len > bufs.len) return error.Dsv41NoDspark;
    for (st.ds, bufs[0..st.ds.len]) |r, *b| b.* = r.buf.array;
    const vec = mlx.mlx_vector_array_new_data(&bufs, st.ds.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try asyncEval(vec);
}

/// A drafted block: `ids[0]` the token the draft started from and `ids[1..]` its `block` picks; with the heads' rows
/// on the host when asked for (`logits` `[block, vocab]`, the Markov-biased scores each pick came from; `conf`
/// `[block]`, the confidence head's logit of each).
pub const Draft = struct {
    gpa: std.mem.Allocator,
    ids: []u32,
    logits: []f32,
    conf: []f32,

    pub fn deinit(self: *Draft) void {
        self.gpa.free(self.ids);
        self.gpa.free(self.logits);
        self.gpa.free(self.conf);
    }
};

/// What `draft` hands back besides the picks: the confidence logits only (serving), or also the biased scores (tests).
pub const Heads = enum { none, conf, full };

pub fn draft(m: *Model, t1: u32, with_heads: bool) !Draft {
    return draftHeads(m, t1, if (with_heads) .full else .none);
}

/// One draft pass for the block `[t1, noise...]` at the positions the request is about to fill: the stages over
/// the windows of committed main rows, the trunk head over the last stage's norm, then the Markov bigram bias chained
/// token to token.
pub fn draftHeads(m: *Model, t1: u32, heads_wanted: Heads) !Draft {
    return draftMeasured(m, t1, heads_wanted, null, null);
}

pub fn draftMeasured(m: *Model, t1: u32, heads_wanted: Heads, limit: ?u32, meter: ?*@import("../round_meter.zig").RoundMeter) !Draft {
    const width = @min(m.cfg.dspark.block, limit orelse m.cfg.dspark.block);
    transient_peak.begin();
    defer transient_peak.end(.draft, width, null);
    return draftPass(m, t1, heads_wanted, width, meter);
}

fn draftPass(m: *Model, t1: u32, heads_wanted: Heads, B: u32, meter: ?*@import("../round_meter.zig").RoundMeter) !Draft {
    const gpa = m.gpa;
    const saved_profile = m.profile;
    m.profile = null;
    defer m.profile = saved_profile;
    const with_conf = heads_wanted != .none;
    const with_heads = heads_wanted == .full;
    const c = &m.cfg;
    const st = try ensureState(m);
    const n = st.n;
    const ds = &(m.dspark orelse return error.Dsv41NoDspark);
    var sc = m.scope();
    defer sc.deinit();
    const hc = c.hc_mult;
    var in: [cfg_mod.max_block]i32 = undefined;
    for (in[0..B], 0..) |*v, k| v.* = @intCast(if (k == 0) t1 else c.dspark.noise_id);
    const emb = try m.embed.rows(&sc, try sc.ints(in[0..B], &.{ci(B)}), m.act);
    var x = try sc.contiguous(try sc.broadcast(try sc.expand(emb, 1), &.{ ci(B), ci(hc), ci(c.dim) }));
    var pre = try sc.broadcast(try sc.astype(try sc.op2(mlx.mlx_equal, try sc.arange(0, hc), try sc.i(0)), .float32), &.{ ci(B), ci(hc) });
    var dummy = try Shared.init(gpa, 1);
    defer dummy.deinit(gpa);
    const window = @min(c.window, n);
    for (0..c.n_mtp) |si| {
        const keys = try st.ds[si].read(&sc, n - window, n);
        const out = try block(&sc, m, st, c.layers + si, x, pre, n, &dummy, SPAN, .{ .keys = keys }, &.{});
        x = try sc.keep(out.x);
        pre = try sc.keep(out.pre);
        if (meter) |timing| {
            if (timing.fence_draft) try evalAll(&.{ x, pre });
            timing.mark(.stage);
        }
    }
    if (m.skip_head and !m.vocabSharded()) {
        try evalAll(&.{ x, pre });
        return .{ .gpa = gpa, .ids = &.{}, .logits = &.{}, .conf = &.{} };
    }
    const hout = try hcCollapse(&sc, x, pre); // [B, dim]
    const local_logits = try m.head.apply(&sc, try sc.astype(try sc.rms(hout, ds.norm, c.eps), .float32)); // [B, local_vocab] f32
    const sharded = m.vocabSharded();
    const markov_sharded = sharded and dim(ds.markov_head, 0) == m.localVocab();
    const fused = fusedOn(&sc, m);
    const use_packed = sharded and markov_sharded and !with_heads and fused;
    const logits = if (sharded and !use_packed) try allGatherVocab(&sc, local_logits, m.head_plan.?) else local_logits;
    const mhead = if (markov_sharded and !use_packed) blk: {
        const mh_t = try sc.transpose(ds.markov_head, &.{ 1, 0 });
        const mh_all = try allGatherVocab(&sc, mh_t, m.head_plan.?);
        break :blk try sc.transpose(mh_all, &.{ 1, 0 });
    } else ds.markov_head;
    if (meter) |timing| {
        if (timing.fence_draft) try evalAll(&.{logits});
        timing.mark(.head);
    }
    var cur = try sc.reshape(try sc.i(@intCast(t1)), &.{1});
    var picks: [cfg_mod.max_block]A = undefined;
    var rows: [cfg_mod.max_block]A = undefined;
    var confs: [cfg_mod.max_block]A = undefined;
    for (0..B) |k| {
        if (use_packed) {
            const step = try kernels.markovStepPack(&sc, logits, ds.markov_head, ds.markov_embed, cur, hout, ds.conf, k, m.vocab_lo);
            const gathered = try tp.allGather(&sc, step.packed_pair);
            cur = try kernels.markovPickGlobal(&sc, gathered);
            if (with_conf) confs[k] = step.conf;
            picks[k] = cur;
            continue;
        }
        if (fused) {
            const step = try kernels.markovStepWith(&sc, logits, mhead, ds.markov_embed, cur, hout, ds.conf, k, with_heads);
            rows[k] = step.row;
            if (with_conf) confs[k] = step.conf;
            cur = step.pick;
            picks[k] = cur;
            continue;
        }
        const me = try sc.astype(try sc.take(ds.markov_embed, cur, 0), .float32); // [1, rank]
        const row = try sc.add(try sc.slice(logits, 0, k, k + 1), try sc.matmul(me, try sc.t2(try sc.astype(mhead, .float32))));
        rows[k] = row;
        if (with_conf) confs[k] = try sc.matmul(try sc.concat(&.{ try sc.slice(try sc.astype(hout, .float32), 0, k, k + 1), me }, -1), try sc.t2(ds.conf));
        var am = mlx.mlx_array_new();
        cur = try sc.astype(try sc.reshape(try sc.res(mlx.mlx_argmax_axis(&am, row, -1, false, sc.s), &am), &.{1}), .int32);
        picks[k] = cur;
    }
    const all = try sc.concat(picks[0..B], 0);
    const heads = if (with_heads) try sc.concat(rows[0..B], 0) else all;
    const conf = if (with_conf) try sc.reshape(try sc.concat(confs[0..B], 0), &.{ci(B)}) else all;
    const timed_pick = if (meter) |timing| timing.fence_draft else false;
    if (meter) |timing| if (!timed_pick) timing.mark(.markov);
    try evalAll(&.{ all, heads, conf });
    if (meter) |timing| if (timed_pick) timing.mark(.markov);
    var out: Draft = .{ .gpa = gpa, .ids = &.{}, .logits = &.{}, .conf = &.{} };
    errdefer out.deinit();
    out.ids = try gpa.alloc(u32, B + 1);
    out.ids[0] = t1;
    for (try sc_mod.hostResultI32(all, @intCast(c.vocab)), out.ids[1..]) |v, *o| o.* = @intCast(v);
    out.logits = try gpa.alloc(f32, if (with_heads) B * c.vocab else 0);
    out.conf = try gpa.alloc(f32, if (with_conf) B else 0);
    if (with_heads) @memcpy(out.logits, try sc_mod.hostResultF32(heads));
    if (with_conf) @memcpy(out.conf, try sc_mod.hostResultF32(conf));
    return out;
}

/// Batched DSpark draft across `reqs.len` concurrent requests in ONE joined pass through the DSpark stages and ONE
/// shared `m.head.apply` (reading the ~1.2 GB LM head once instead of N times), with ONE GPU wait for all drafts.
/// Each request `i` drafts `widths[i]` tokens starting from `t1s[i]` (`sum(widths) <= maxJoinedRows()`).
pub fn draftBatch(
    m: *Model,
    reqs: []const *Request,
    t1s: []const u32,
    widths: []const u32,
    heads_wanted: Heads,
    out_drafts: []Draft,
) !void {
    const n_reqs = reqs.len;
    if (n_reqs == 0 or t1s.len != n_reqs or widths.len != n_reqs or out_drafts.len != n_reqs) return error.Dsv41RowsWidth;
    if (n_reqs == 1) {
        const scope = try enterForward(m, reqs[0]);
        defer scope.endForward();
        out_drafts[0] = try draftMeasured(m, t1s[0], heads_wanted, widths[0], null);
        return;
    }
    const c = &m.cfg;
    const ds = &(m.dspark orelse return error.Dsv41NoDspark);
    const cap = m.servedJoinedRows();
    var total_b: usize = 0;
    var rows_usize: [16]usize = undefined;
    if (n_reqs > rows_usize.len) return error.Dsv41RowsWidth;
    for (reqs, widths, 0..) |req, b, i| {
        if (b == 0 or b > c.dspark.block) return error.Dsv41RowsWidth;
        if (req.state == null) return error.Dsv41NoLiveState;
        rows_usize[i] = b;
        total_b += b;
    }
    if (total_b == 0 or total_b > cap or total_b > 16) return error.Dsv41RowsWidth;

    const gpa = m.gpa;
    const saved_profile = m.profile;
    m.profile = null;
    defer m.profile = saved_profile;
    const armed = m.arm(.rows);
    defer armed.end();
    // Draft batch logits only feed argmax + confidences (verified by the target pass);
    // at > 8 rows use 1x NAX on lm_head instead of 2x SIMD split + concat.
    m.rows.lm_head_nax = true;
    transient_peak.begin();
    defer transient_peak.end(.draft, total_b, null);

    for (reqs) |req| try flushMain(m, &req.state.?);
    const with_conf = heads_wanted != .none;
    const with_heads = heads_wanted == .full;
    const hc = c.hc_mult;
    var sc = m.scope();
    defer sc.deinit();

    var in_ids: [16]i32 = undefined;
    var pos_host: [16]i32 = undefined;
    var off: usize = 0;
    for (reqs, t1s, widths) |req, t1, b| {
        const p0 = req.state.?.n;
        for (0..b) |k| {
            in_ids[off] = @intCast(if (k == 0) t1 else c.dspark.noise_id);
            pos_host[off] = @intCast(p0 + k);
            off += 1;
        }
    }
    const pos_all = try sc.ints(pos_host[0..total_b], &.{ci(total_b)});
    const emb = try m.embed.rows(&sc, try sc.ints(in_ids[0..total_b], &.{ci(total_b)}), m.act);
    var x = try sc.contiguous(try sc.broadcast(try sc.expand(emb, 1), &.{ ci(total_b), ci(hc), ci(c.dim) }));
    var pre = try sc.broadcast(try sc.astype(try sc.op2(mlx.mlx_equal, try sc.arange(0, hc), try sc.i(0)), .float32), &.{ ci(total_b), ci(hc) });
    var dummy = try Shared.init(gpa, 1);
    defer dummy.deinit(gpa);

    var stage_keys: [16]A = undefined;
    var stage_p0s: [16]usize = undefined;
    for (reqs, 0..) |req, i| stage_p0s[i] = req.state.?.n;
    for (0..c.n_mtp) |si| {
        for (reqs, 0..) |req, i| {
            const st_i = &req.state.?;
            const win = @min(c.window, st_i.n);
            stage_keys[i] = try st_i.ds[si].read(&sc, st_i.n - win, st_i.n);
        }
        const out = try block(&sc, m, &reqs[0].state.?, c.layers + si, x, pre, 0, &dummy, SPAN, .{
            .batch = .{ .keys = stage_keys[0..n_reqs], .rows = rows_usize[0..n_reqs], .p0s = stage_p0s[0..n_reqs], .pos = pos_all },
        }, &.{});
        x = try sc.keep(out.x);
        pre = try sc.keep(out.pre);
    }

    if (m.skip_head and !m.vocabSharded()) {
        try evalAll(&.{ x, pre });
        return;
    }
    const hout = try hcCollapse(&sc, x, pre); // [total_b, dim]
    const local_logits = try m.head.apply(&sc, try sc.astype(try sc.rms(hout, ds.norm, c.eps), .float32)); // [total_b, local_vocab] f32
    const sharded = m.vocabSharded();
    const markov_sharded = sharded and dim(ds.markov_head, 0) == m.localVocab();
    const fused = fusedOn(&sc, m);
    const use_packed = sharded and markov_sharded and !with_heads and fused;
    const logits = if (sharded and !use_packed) try allGatherVocab(&sc, local_logits, m.head_plan.?) else local_logits;
    const mhead = if (markov_sharded and !use_packed) blk: {
        const mh_t = try sc.transpose(ds.markov_head, &.{ 1, 0 });
        const mh_all = try allGatherVocab(&sc, mh_t, m.head_plan.?);
        break :blk try sc.transpose(mh_all, &.{ 1, 0 });
    } else ds.markov_head;

    var picks_all: [16]A = undefined;
    var rows_all: [16]A = undefined;
    var confs_all: [16]A = undefined;
    var r0: usize = 0;
    const can_batch_markov = !use_packed and fused and n_reqs >= 2 and n_reqs <= 8 and dim(mhead, 1) <= 256;
    if (can_batch_markov) {
        var req_r0: [16]usize = undefined;
        var cur_ids: [16]A = undefined;
        var max_b: usize = 0;
        for (t1s, widths, 0..) |t1, b, i| {
            req_r0[i] = r0;
            cur_ids[i] = try sc.reshape(try sc.i(@intCast(t1)), &.{1});
            if (b > max_b) max_b = b;
            r0 += b;
        }
        for (0..max_b) |k| {
            var active_req: [8]usize = undefined;
            var active_prev: [8]A = undefined;
            var active_row: [8]i32 = undefined;
            var na: usize = 0;
            for (widths, 0..) |b, i| {
                if (k < b) {
                    active_req[na] = i;
                    active_prev[na] = cur_ids[i];
                    active_row[na] = @intCast(req_r0[i] + k);
                    na += 1;
                }
            }
            if (na == 1) {
                const i = active_req[0];
                const lg_i = try sc.slice(logits, 0, req_r0[i], req_r0[i] + widths[i]);
                const h_i = try sc.slice(hout, 0, req_r0[i], req_r0[i] + widths[i]);
                const step = try kernels.markovStepWith(&sc, lg_i, mhead, ds.markov_embed, cur_ids[i], h_i, ds.conf, k, with_heads);
                rows_all[req_r0[i] + k] = step.row;
                if (with_conf) confs_all[req_r0[i] + k] = step.conf;
                cur_ids[i] = step.pick;
                picks_all[req_r0[i] + k] = step.pick;
            } else {
                const prevs_k = try sc.concat(active_prev[0..na], 0);
                const step = try kernels.markovStepBatch(&sc, logits, mhead, ds.markov_embed, prevs_k, hout, ds.conf, active_row[0..na], with_heads);
                for (0..na) |a| {
                    const i = active_req[a];
                    const pos_slot = req_r0[i] + k;
                    const pk = try sc.slice(step.pick, 0, a, a + 1);
                    cur_ids[i] = pk;
                    picks_all[pos_slot] = pk;
                    if (with_heads) rows_all[pos_slot] = try sc.slice(step.row, 0, a, a + 1);
                    if (with_conf) confs_all[pos_slot] = try sc.slice(step.conf, 0, a, a + 1);
                }
            }
        }
    } else for (t1s, widths) |t1, b| {
        const r1 = r0 + b;
        const lg_i = try sc.slice(logits, 0, r0, r1);
        const h_i = try sc.slice(hout, 0, r0, r1);
        var cur = try sc.reshape(try sc.i(@intCast(t1)), &.{1});
        for (0..b) |k| {
            if (use_packed) {
                const step = try kernels.markovStepPack(&sc, lg_i, ds.markov_head, ds.markov_embed, cur, h_i, ds.conf, k, m.vocab_lo);
                const gathered = try tp.allGather(&sc, step.packed_pair);
                cur = try kernels.markovPickGlobal(&sc, gathered);
                if (with_conf) confs_all[r0 + k] = step.conf;
                picks_all[r0 + k] = cur;
                continue;
            }
            if (fused) {
                const step = try kernels.markovStepWith(&sc, lg_i, mhead, ds.markov_embed, cur, h_i, ds.conf, k, with_heads);
                rows_all[r0 + k] = step.row;
                if (with_conf) confs_all[r0 + k] = step.conf;
                cur = step.pick;
                picks_all[r0 + k] = cur;
            } else {
                const me = try sc.astype(try sc.take(ds.markov_embed, cur, 0), .float32);
                const row = try sc.add(try sc.slice(lg_i, 0, k, k + 1), try sc.matmul(me, try sc.t2(try sc.astype(mhead, .float32))));
                rows_all[r0 + k] = row;
                if (with_conf) confs_all[r0 + k] = try sc.matmul(try sc.concat(&.{ try sc.slice(try sc.astype(h_i, .float32), 0, k, k + 1), me }, -1), try sc.t2(ds.conf));
                var am = mlx.mlx_array_new();
                cur = try sc.astype(try sc.reshape(try sc.res(mlx.mlx_argmax_axis(&am, row, -1, false, sc.s), &am), &.{1}), .int32);
                picks_all[r0 + k] = cur;
            }
        }
        r0 = r1;
    }
    const all_p = try sc.concat(picks_all[0..total_b], 0);
    const all_h = if (with_heads) try sc.concat(rows_all[0..total_b], 0) else all_p;
    const all_c = if (with_conf) try sc.reshape(try sc.concat(confs_all[0..total_b], 0), &.{ci(total_b)}) else all_p;
    try evalAll(&.{ all_p, all_h, all_c });

    const p_host = try sc_mod.hostResultI32(all_p, @intCast(c.vocab));
    const h_host = if (with_heads) try sc_mod.hostResultF32(all_h) else &[_]f32{};
    const c_host = if (with_conf) try sc_mod.hostResultF32(all_c) else &[_]f32{};

    var filled: usize = 0;
    errdefer for (out_drafts[0..filled]) |*d| d.deinit();
    r0 = 0;
    for (t1s, widths, out_drafts) |t1, b, *dst| {
        var d: Draft = .{ .gpa = gpa, .ids = &.{}, .logits = &.{}, .conf = &.{} };
        errdefer d.deinit();
        d.ids = try gpa.alloc(u32, b + 1);
        d.ids[0] = t1;
        for (p_host[r0 .. r0 + b], d.ids[1..]) |v, *o| o.* = @intCast(v);
        d.logits = try gpa.alloc(f32, if (with_heads) b * c.vocab else 0);
        d.conf = try gpa.alloc(f32, if (with_conf) b else 0);
        if (with_heads) @memcpy(d.logits, h_host[r0 * c.vocab .. (r0 + b) * c.vocab]);
        if (with_conf) @memcpy(d.conf, c_host[r0 .. r0 + b]);
        dst.* = d;
        filled += 1;
        r0 += b;
    }
}

fn initVerify(gpa: std.mem.Allocator, st: *const State, nl: usize, rows: usize) !Verify {
    const comp_used = try gpa.alloc(usize, nl);
    errdefer gpa.free(comp_used);
    const idx_used = try gpa.alloc(usize, nl);
    errdefer gpa.free(idx_used);
    const pend_kv = try gpa.alloc(A, nl);
    errdefer gpa.free(pend_kv);
    const pend_gate = try gpa.alloc(A, nl);
    errdefer gpa.free(pend_gate);
    for (st.layers, 0..) |*ls, li| {
        comp_used[li] = if (ls.comp) |r| r.used else 0;
        idx_used[li] = if (ls.idx_k) |r| r.used else 0;
        pend_kv[li] = none;
        pend_gate[li] = none;
    }
    return .{
        .n0 = st.n,
        .rows = rows,
        .comp_used = comp_used,
        .idx_used = idx_used,
        .pend_kv = pend_kv,
        .pend_gate = pend_gate,
    };
}

/// Opens a verify snapshot on `st` before a multi-row verify forward (no-op when `rows <= 1`).
pub fn beginVerifyState(m: *Model, st: *State, rows: usize) !void {
    if (st.verify != null) return error.Dsv41VerifyOpen;
    if (rows <= 1) return;
    if (rows > cfg_mod.ring_slack or (st.layers.len > 0 and st.layers[0].win.cap < m.cfg.window + rows - 1)) return error.Dsv41VerifyTooWide;
    st.verify = try initVerify(m.gpa, st, m.cfg.layers, rows);
}

/// Opens a verify snapshot on `req`'s state before a grouped multi-row `extendRows` (no-op when `rows == 1`).
pub fn beginVerifyReq(m: *Model, req: *Request, rows: usize) !void {
    const st = &(req.state orelse return error.Dsv41NoLiveState);
    return beginVerifyState(m, st, rows);
}

/// Aborts an open verify snapshot on `req` (on error before `finishVerifyJoined`).
pub fn dropVerifyReq(req: *Request) void {
    if (req.state) |*st| st.dropVerify();
}

/// Rolls back any state mutations written by a failed grouped verify pass back to `v.n0`, then drops the verify
/// snapshot. Falls back to resetting the request's state if pending-group restoration fails.
pub fn abortVerifyReq(m: *Model, req: *Request) void {
    const st = &(req.state orelse return);
    defer if (req.state) |*cur| cur.dropVerify();
    const v = &(st.verify orelse return);
    const restorePending = struct {
        fn run(mdl: *Model, state: *State, ver: *const Verify) !void {
            try pipeDrain(mdl);
            const c = &mdl.cfg;
            if (ver.ds_dirty) return error.Dsv41VerifyTooWide;
            if (state.layers.len > 0 and state.layers[0].win.cap < c.window + ver.rows and ver.n0 >= c.window) {
                return error.Dsv41VerifyTooWide;
            }
            var sc = mdl.scope();
            defer sc.deinit();
            const end = ver.n0;
            for (state.layers, 0..) |*ls, li| {
                const r = mdl.ratio(li);
                if (r == 0) continue;
                if (ls.comp) |*rows| rows.used = ver.comp_used[li];
                if (ls.idx_k) |*rows| rows.used = ver.idx_used[li];
                if (r > 1 and ver.pend_kv[li].ctx != null) {
                    const hi = end % r;
                    const tail: [2]mlx.mlx_array = if (hi > 0) .{ try sc.slice(ver.pend_kv[li], 0, 0, hi), try sc.slice(ver.pend_gate[li], 0, 0, hi) } else .{ none, none };
                    if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
                    if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
                    ls.pend_kv = none;
                    ls.pend_gate = none;
                    if (hi > 0) {
                        if (mdl.onEngine()) {
                            try store_mod.writeFixed(&ls.pend_kv_buf, tail[0], &.{ ci(r - 1), ci(c.head_dim) }, sc.s);
                            try store_mod.writeFixed(&ls.pend_gate_buf, tail[1], &.{ ci(r - 1), ci(c.head_dim) }, sc.s);
                            ls.pend_kv = try store_mod.headRows(ls.pend_kv_buf.?, hi, sc.s);
                            ls.pend_gate = store_mod.headRows(ls.pend_gate_buf.?, hi, sc.s) catch |e| {
                                _ = mlx.mlx_array_free(ls.pend_kv);
                                ls.pend_kv = none;
                                return e;
                            };
                        } else {
                            ls.pend_kv = sc.out(tail[0]);
                            ls.pend_gate = sc.out(tail[1]);
                        }
                    }
                } else if (r > 1) {
                    const hi = end % r;
                    if (store_mod.rowsOf(ls.pend_kv) != hi or store_mod.rowsOf(ls.pend_gate) != hi) {
                        return error.Dsv41VerifyTooWide;
                    }
                }
            }
            state.n = end;
            if (state.hist.items.len > end) state.hist.shrinkRetainingCapacity(end);
        }
    }.run;
    restorePending(m, st, v) catch {
        const lent = lend(m, req);
        defer lent.end();
        resetState(m);
    };
}

/// Cuts back every request's open verify snapshot to `accepteds[i] + 1` rows in O(1), and joins all kept main-row
/// commits into ONE `ds.main_proj` + stage `wkv` pass (reading the ~40 MB `ds.main_proj` once instead of N times).
pub fn finishVerifyJoined(m: *Model, reqs: []const *Request, accepteds: []const usize) !void {
    if (reqs.len != accepteds.len or reqs.len > 16) return error.Dsv41RowsWidth;
    for (reqs, accepteds) |req, accepted| {
        const st = &(req.state orelse return error.Dsv41NoLiveState);
        if (st.verify) |v| {
            if (accepted + 1 > v.rows) return error.Dsv41VerifyTooWide;
        } else if (accepted != 0) return error.Dsv41NoVerify;
    }
    var finished = false;
    defer if (finished) for (reqs) |req| if (req.state) |*st| st.dropVerify();
    const armed = m.arm(.rows);
    defer armed.end();
    var sc = m.scope();
    defer sc.deinit();
    const c = &m.cfg;

    var kept_mh: [16]A = undefined;
    var kept_st: [16]*State = undefined;
    var kept_n0: [16]usize = undefined;
    var kept_len: [16]usize = undefined;
    var n_commit: usize = 0;
    var total_kept: usize = 0;

    for (reqs, accepteds) |req, accepted| {
        const st = &req.state.?;
        const v = &(st.verify orelse continue);
        const keep = accepted + 1;
        const end = v.n0 + keep;
        if (keep < v.rows) {
            for (st.layers, 0..) |*ls, li| {
                const r = m.ratio(li);
                if (r == 0) continue;
                if (ls.comp) |*rows| rows.used = v.comp_used[li] + (end / r - v.n0 / r);
                if (ls.idx_k) |*rows| rows.used = v.idx_used[li] + (end / r - v.n0 / r);
                if (r > 1 and v.pend_kv[li].ctx != null) {
                    const first = v.n0 - v.n0 % r;
                    const lo = end - end % r - first;
                    const hi = end - first;
                    const tail: [2]mlx.mlx_array = if (hi > lo) .{ try sc.slice(v.pend_kv[li], 0, lo, hi), try sc.slice(v.pend_gate[li], 0, lo, hi) } else .{ none, none };
                    if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
                    if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
                    ls.pend_kv = none;
                    ls.pend_gate = none;
                    if (hi > lo) {
                        if (m.onEngine()) {
                            try store_mod.writeFixed(&ls.pend_kv_buf, tail[0], &.{ ci(r - 1), ci(c.head_dim) }, sc.s);
                            try store_mod.writeFixed(&ls.pend_gate_buf, tail[1], &.{ ci(r - 1), ci(c.head_dim) }, sc.s);
                            ls.pend_kv = try store_mod.headRows(ls.pend_kv_buf.?, hi - lo, sc.s);
                            ls.pend_gate = store_mod.headRows(ls.pend_gate_buf.?, hi - lo, sc.s) catch |e| {
                                _ = mlx.mlx_array_free(ls.pend_kv);
                                ls.pend_kv = none;
                                return e;
                            };
                        } else {
                            ls.pend_kv = sc.out(tail[0]);
                            ls.pend_gate = sc.out(tail[1]);
                        }
                    }
                }
            }
            st.n = end;
            if (st.hist.items.len > end) st.hist.shrinkRetainingCapacity(end);
        }
        if (v.mh.ctx != null) {
            kept_mh[n_commit] = try sc.slice(v.mh, 0, 0, keep);
            kept_st[n_commit] = st;
            kept_n0[n_commit] = v.n0;
            kept_len[n_commit] = keep;
            n_commit += 1;
            total_kept += keep;
        }
    }

    if (n_commit == 0) {
        finished = true;
        return;
    }
    const ds = &(m.dspark orelse {
        finished = true;
        return;
    });
    var stage_stq = ds.main_proj.stq != null and n_commit > 1 and total_kept <= m.maxJoinedRows() and m.trace == null;
    if (stage_stq) for (0..c.n_mtp) |si| {
        if (m.layers[c.layers + si].wkv.stq == null) stage_stq = false;
    };
    if (stage_stq) {
        const all_rows = try sc.concat(kept_mh[0..n_commit], 0);
        const main_x = try sc.rms(try ds.main_proj.apply(&sc, all_rows), ds.main_norm, c.eps);
        const fus = fusedOn(&sc, m) and kernels.kvRowFits(c.head_dim);
        for (0..c.n_mtp) |si| {
            const ly = &m.layers[c.layers + si];
            const kv_all = try ly.wkv.apply(&sc, main_x);
            var r0: usize = 0;
            for (0..n_commit) |i| {
                const r1 = r0 + kept_len[i];
                const ring = &kept_st[i].ds[si];
                const kv_mine = try sc.slice(kv_all, 0, r0, r1);
                const pos = try posArray(&sc, kept_n0[i], kept_len[i], 1);
                if (kept_st[i].verify) |*v| if (kept_n0[i] + kept_len[i] > ring.cap) {
                    v.ds_dirty = true;
                };
                if (!(fus and ring.dt == mlx.mlx_array_dtype(kv_mine) and ring.width == c.head_dim and
                    try kernels.kvRowRingInPlace(&sc, kv_mine, ly.kv_norm, m.rope_plain.freqs, pos, c.rope_dim, c.eps, m.qat_on, ring.buf.array, ring.cap)))
                {
                    try ring.write(try windowRow(&sc, m, ly, kv_mine, m.rope_plain.freqs, pos), kept_n0[i], sc.s);
                }
                r0 = r1;
            }
        }
        for (0..n_commit) |i| kept_st[i].main_lazy = !mlx.engine.isStream(sc.s);
        finished = true;
        return;
    }
    for (0..n_commit) |i| try commitMain(&sc, m, kept_st[i], kept_mh[i], kept_n0[i], .lazy);
    finished = true;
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
    const all_pos = try posArray(&sc, 0, T, 1);
    const band = try sc.ge(try sc.ints(sees, &.{ ci(rows), ci(width) }), try sc.i(1));
    const pos = try sc.ints(block_pos, &.{ci(rows)});
    const emb = try m.embed.rows(&sc, try sc.ints(block_ids, &.{ci(rows)}), m.act);
    var x = try sc.contiguous(try sc.broadcast(try sc.expand(emb, 1), &.{ ci(rows), ci(c.hc_mult), ci(c.dim) }));
    var pre = try sc.broadcast(try sc.astype(try sc.op2(mlx.mlx_equal, try sc.arange(0, c.hc_mult), try sc.i(0)), .float32), &.{ ci(rows), ci(c.hc_mult) });
    var st = try newState(m);
    defer st.deinit();
    var dummy = try Shared.init(gpa, 1);
    defer dummy.deinit(gpa);
    for (0..c.n_mtp) |si| {
        const ly = &m.layers[c.layers + si];
        const keys = try windowRow(&sc, m, ly, try ly.wkv.apply(&sc, main_x), m.rope_plain.freqs, all_pos);
        const out = try block(&sc, m, &st, c.layers + si, x, pre, 0, &dummy, SPAN, .{ .keys = keys, .band = band, .pos = pos }, &.{});
        x = try sc.keep(out.x);
        pre = try sc.keep(out.pre);
        try evalAll(&.{ x, pre });
    }
}

/// Advances the request by `ids` (`[t1, drafts...]`) as a chunk it can give back: the logits of every row (f32
/// `[L, vocab]`; the caller frees). `finishVerify` keeps a prefix.
pub fn verify(m: *Model, ids: []const u32) !A {
    const st = try ensureState(m);
    if (st.verify != null) return error.Dsv41VerifyOpen;
    const armed = m.arm(.verify);
    defer armed.end();
    armed.lazyHead(true);
    if (ids.len == 1) return extend(m, ids, .all);
    try beginVerifyState(m, st, ids.len);
    errdefer st.dropVerify();
    return extend(m, ids, .all);
}

/// Keeps `accepted + 1` of the verify chunk's rows: the positions, the compressed rows and index keys past them, and each
/// pooling compressor's open group are cut back to the kept rows, and their main rows join the stages' windows.
pub fn finishVerify(m: *Model, accepted: usize) !void {
    const st = try ensureState(m);
    defer st.dropVerify();
    // A one-row chunk opens no verify: it keeps its row and had nothing to give back.
    const v = &(st.verify orelse return if (accepted == 0) {} else error.Dsv41NoVerify);
    const keep = accepted + 1;
    if (keep > v.rows) return error.Dsv41VerifyTooWide;
    var sc = m.scope();
    defer sc.deinit();
    const end = v.n0 + keep;
    if (keep < v.rows) {
        for (st.layers, 0..) |*ls, li| {
            const r = m.ratio(li);
            if (r == 0) continue;
            if (ls.comp) |*rows| rows.used = v.comp_used[li] + (end / r - v.n0 / r);
            if (ls.idx_k) |*rows| rows.used = v.idx_used[li] + (end / r - v.n0 / r);
            if (r > 1 and v.pend_kv[li].ctx != null) {
                const first = v.n0 - v.n0 % r; // the position of row 0 of the saved open group
                const lo = end - end % r - first;
                const hi = end - first;
                // Slices of the round's evaluated rows, left lazy on MLX or landed into fixed blocks on Cooler.
                const tail: [2]mlx.mlx_array = if (hi > lo) .{ try sc.slice(v.pend_kv[li], 0, lo, hi), try sc.slice(v.pend_gate[li], 0, lo, hi) } else .{ none, none };
                if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
                if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
                ls.pend_kv = none;
                ls.pend_gate = none;
                if (hi > lo) {
                    if (m.onEngine()) {
                        try store_mod.writeFixed(&ls.pend_kv_buf, tail[0], &.{ ci(r - 1), ci(m.cfg.head_dim) }, sc.s);
                        try store_mod.writeFixed(&ls.pend_gate_buf, tail[1], &.{ ci(r - 1), ci(m.cfg.head_dim) }, sc.s);
                        ls.pend_kv = try store_mod.headRows(ls.pend_kv_buf.?, hi - lo, sc.s);
                        ls.pend_gate = store_mod.headRows(ls.pend_gate_buf.?, hi - lo, sc.s) catch |e| {
                            _ = mlx.mlx_array_free(ls.pend_kv);
                            ls.pend_kv = none;
                            return e;
                        };
                    } else {
                        ls.pend_kv = sc.out(tail[0]);
                        ls.pend_gate = sc.out(tail[1]);
                    }
                }
            }
        }
        st.n = end;
        if (st.hist.items.len > end) st.hist.shrinkRetainingCapacity(end);
    }
    if (v.mh.ctx != null) try commitMain(&sc, m, st, try sc.slice(v.mh, 0, 0, keep), v.n0, .lazy);
}

/// DSpark stage `si`'s routed experts as trellis banks, `mtp.<si>.mlp.switch_mlp.<P>[.g<N>].{trellis,suh,svh}`, held as one
/// ragged bank (router order is group order).
fn loadStqExperts(m: *Model, w: *model_mod.Weights, si: usize) !exl3.Ragged {
    const c = &m.cfg;
    var banks: [exl3.group_layout.max_groups]exl3.Bank = undefined;
    var names: [exl3.group_layout.max_groups * 9]NameBuf = undefined;
    var lens: [exl3.group_layout.max_groups * 9]usize = undefined;
    var named: usize = 0;
    defer for (names[0..named], lens[0..named]) |*b, n| source.drop(w, b[0..n]);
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
        const Ctx = struct { w: *model_mod.Weights, names: []const NameBuf, lens: []const usize };
        fn run(raw: ?*anyopaque, g: usize) void {
            const ctx: *const Ctx = @ptrCast(@alignCast(raw.?));
            for (ctx.names[g * 9 ..][0..9], ctx.lens[g * 9 ..][0..9]) |*b, n| source.drop(ctx.w, b[0..n]);
        }
    };
    var drop_ctx: drop_group.Ctx = .{ .w = w, .names = names[0 .. count * 9], .lens = lens[0 .. count * 9] };
    var rb = try owned_mod.raggedOwned(m.s, banks[0..count], order, .{ .ctx = &drop_ctx, .run = drop_group.run });
    errdefer rb.deinit();
    if (rb.experts != c.dspark.experts or rb.hidden != c.dim or rb.inter != c.moe_inter) {
        log.err("deepseek_v41: DSpark stage {d}'s trellis experts are {d} of {d}x{d}, config says {d} of {d}x{d}\n", .{ si, rb.experts, rb.hidden, rb.inter, c.dspark.experts, c.dim, c.moe_inter });
        return error.Dsv41WeightLayout;
    }
    for (rb.storage()[0..9]) |a| m.built.ragged += mlx.mlx_array_size(a) * mlx.mlx_array_itemsize(a);
    return rb;
}

fn initDspark(m: *Model, w: *model_mod.Weights) !void {
    const c = &m.cfg;
    if (c.dspark.block == 0) return error.Dsv41NoDspark;
    const stages = c.n_mtp;
    m.layers = try m.gpa.realloc(m.layers, c.layers + stages);
    @memset(m.layers[c.layers..], std.mem.zeroes(Layer));
    const banks = try m.gpa.alloc(BankSet, if (c.expert_dec != null) 0 else stages);
    errdefer m.gpa.free(banks);
    const stq = try m.gpa.alloc(exl3.Ragged, if (c.expert_dec != null) stages else 0);
    var stq_made: usize = 0;
    errdefer {
        for (stq[0..stq_made]) |*rb| rb.deinit();
        m.gpa.free(stq);
    }
    for (0..stages) |si| {
        m.layers[c.layers + si] = try loadLayer(m, w, "mtp", si, c.layers + si);
        if (c.expert_dec != null) {
            stq[si] = try loadStqExperts(m, w, si);
            stq_made += 1;
            for (stq[si].storage()) |a| try m.stageEval(a);
            continue;
        }
        const ex = c.dspark.experts;
        banks[si].gate = try loadBank(m, w, "mtp", si, "w1", ex, c.moe_inter, c.dim);
        banks[si].up = try loadBank(m, w, "mtp", si, "w3", ex, c.moe_inter, c.dim);
        banks[si].down = try loadBank(m, w, "mtp", si, "w2", ex, c.dim, c.moe_inter);
    }
    var b: NameBuf = undefined;
    var base: NameBuf = undefined;
    const last = stages - 1;
    const rank = c.dspark.rank;
    const conf = try loadDense(m, w, try lkey(&b, "mtp", last, "confidence_head.proj.weight"), .float32);
    const ds: DsparkW = .{
        .main_proj = try loadLin(m, w, try lkey(&base, "mtp", 0, "main_proj"), m.act),
        .main_norm = try loadDense(m, w, try lkey(&b, "mtp", 0, "main_norm.weight"), m.act),
        .norm = try loadDense(m, w, try lkey(&b, "mtp", last, "norm.weight"), m.act),
        .markov_embed = try loadDense(m, w, try lkey(&b, "mtp", last, "markov_head.embed.weight"), m.act),
        .markov_head = try loadDense(m, w, try lkey(&b, "mtp", last, "markov_head.head.weight"), m.act),
        .conf = conf,
        .banks = banks,
        .stq = stq,
    };
    if (dim(ds.markov_embed, 1) != rank or dim(ds.markov_head, 1) != rank or ds.main_proj.outDim() != c.dim or dim(conf, 1) != c.dim + rank) {
        log.err("deepseek_v41: the DSpark heads do not match rank {d} over dim {d}\n", .{ rank, c.dim });
        return error.Dsv41WeightLayout;
    }
    m.dspark = ds;
}

// ── tests: DeepSeek's reference on a tiny checkpoint (tests/dsv41/dump_dsv41_fixtures.py) ──

const testing = std.testing;

pub fn fixtureDir() ![]const u8 {
    const raw = std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest;
    return std.mem.span(raw);
}

pub fn loadFixture(dir: []const u8, name: []const u8) !model_mod.Weights {
    const path = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/{s}", .{ dir, name }, 0);
    defer testing.allocator.free(path);
    var w = model_mod.Weights.init(testing.allocator);
    errdefer w.deinit();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    try model_mod.loadSafetensorsFile(testing.allocator, &w, path.ptr, s, true);
    return w;
}

pub fn tinyModel(dir: []const u8, opts: Opts, s: S) !*Model {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cfg = try cfg_mod.readFile(io, testing.allocator, dir);
    var w = try source.loadResident(io, testing.allocator, dir, .{ .experts = opts.experts, .dspark = opts.dspark });
    defer w.deinit();
    return init(testing.allocator, cfg, &w, dir, s, opts);
}

pub fn hostRows(sc: *Scope, a: A) ![]f32 {
    return testing.allocator.dupe(f32, try sc_mod.hostF32(try sc.astype(a, .float32)));
}

/// Max |a - b| against `tol` times the tensor's peak magnitude (at least 1), and the cosine.
fn compare(label: []const u8, got: []const f32, want: []const f32, tol: f32) !void {
    return compareCos(label, got, want, tol, 0.99999);
}

fn compareCos(label: []const u8, got: []const f32, want: []const f32, tol: f32, min_cos: f64) !void {
    try testing.expectEqual(want.len, got.len);
    var worst: f32 = 0;
    var dot: f64 = 0;
    var ng: f64 = 0;
    var nw: f64 = 0;
    var peak: f32 = 1;
    for (got, want) |a, b| {
        peak = @max(peak, @abs(b));
        worst = @max(worst, @abs(a - b));
        dot += @as(f64, a) * b;
        ng += @as(f64, a) * a;
        nw += @as(f64, b) * b;
    }
    const cos = dot / @sqrt(ng * nw + 1e-30);
    const atol = tol * peak;
    if (worst > atol or cos < min_cos) {
        std.debug.print("{s}: max |diff| {e} (bar {e}), cosine {d:.7} (bar {d:.7})\n", .{ label, worst, atol, cos, min_cos });
        return error.FixtureMismatch;
    }
}

pub fn tokens(sc: *Scope, fx: *model_mod.Weights) ![]u32 {
    const ids = try sc_mod.hostI32(try sc.astype(fx.get("ids").?, .int32));
    const out = try testing.allocator.alloc(u32, ids.len);
    for (ids, out) |v, *o| o.* = @intCast(v);
    return out;
}

const TINY_S = 40;

test "dsv41 rows: a load that joins requests as rows steps one row on the exact arm, drafter or not, and joins rows only as wide as stay exact" {
    var m: Model = undefined;
    m.dspark = null;
    m.dspark_exact = true;
    m.serves_rows = false;
    m.rows_lm_head_nax = null;
    try testing.expect(!m.rowsOf(.step).exact);
    m.serves_rows = true;
    try testing.expect(m.rowsOf(.step).exact);
    try testing.expect(m.rowsOf(.rows).exact and m.rowsOf(.rows).wide);
    try testing.expect(!m.rowsOf(.rows).lm_head_nax and !m.rowsOf(.verify).lm_head_nax);
    {
        const push = m.pushRowsLmHeadNax(true);
        defer push.end();
        try testing.expect(m.rowsOf(.rows).lm_head_nax and !m.rowsOf(.verify).lm_head_nax);
    }
    try testing.expect(!m.rowsOf(.rows).lm_head_nax);
    m.dspark_exact = false;
    try testing.expect(m.rowsOf(.rows).exact and m.rowsOf(.step).exact);
    try testing.expect(m.rowsOf(.rows).lm_head_nax and !m.rowsOf(.verify).lm_head_nax);
    try testing.expectEqual(@as(usize, @intCast(exl3.project_rows.rowsMax(.{ .exact = true, .wide = true }))), m.maxJoinedRows());
}

test "dsv41 fixture: prefill matches DeepSeek's reference in f32 with the QAT round trips off, whole and in chunks (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const want = try hostRows(&sc, fx.get("logits_full").?);
    defer testing.allocator.free(want);
    // The GPU's f32 matmul keeps about 11 bits: the tight bar runs on the CPU stream, which is exact.
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    exact_matmul = true;
    defer exact_matmul = false;
    const m = try tinyModel(dir, .{ .act = .float32, .qat = false }, cpu);
    defer m.deinit();
    var trace: Trace = .{ .gpa = testing.allocator };
    defer trace.deinit();
    m.trace = &trace;
    {
        const logits = try extendSpan(m, ids, .all, 64);
        defer _ = mlx.mlx_array_free(logits);
        // the ladder, in the order the reference computes it: the first name to disagree is the bug
        for (trace.items.items) |it| {
            if (std.mem.startsWith(u8, it.name, "sa_") and !std.mem.endsWith(u8, it.name, "_0")) continue;
            if (std.mem.startsWith(u8, it.name, "hc_") or std.mem.startsWith(u8, it.name, "attn_in")) {
                if (!std.mem.endsWith(u8, it.name, "_0")) continue;
            }
            const ref = fx.get(it.name) orelse continue;
            const got = try hostRows(&sc, it.arr);
            defer testing.allocator.free(got);
            const want_ref = try hostRows(&sc, ref);
            defer testing.allocator.free(want_ref);
            try compare(it.name, got, want_ref, 1e-4);
        }
        const got = try hostRows(&sc, logits);
        defer testing.allocator.free(got);
        try compare("logits_full", got, want, 2e-3);
    }
    m.trace = null;
    resetState(m);
    // 13-row chunks (an odd split, not a multiple of the ratio) and 5-row spans
    var done: usize = 0;
    var all: std.ArrayList(f32) = .empty;
    defer all.deinit(testing.allocator);
    while (done < ids.len) {
        const n = @min(13, ids.len - done);
        const logits = try extendSpan(m, ids[done..][0..n], .all, 5);
        defer _ = mlx.mlx_array_free(logits);
        const got = try hostRows(&sc, logits);
        defer testing.allocator.free(got);
        try all.appendSlice(testing.allocator, got);
        done += n;
    }
    try compare("logits_chunked", all.items, want, 2e-3);
}

test "dsv41 fixture: decode one token at a time after a prefill matches the reference (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const want = try hostRows(&sc, fx.get("logits_decode").?);
    defer testing.allocator.free(want);
    // The GPU's f32 matmul keeps about 11 bits: the tight bar runs on the CPU stream, which is exact.
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    exact_matmul = true;
    defer exact_matmul = false;
    const m = try tinyModel(dir, .{ .act = .float32, .qat = false }, cpu);
    defer m.deinit();
    // The reference runs every layer over every row; CED runs the decoder over the last window only.
    m.ced_split = null;
    const pre = try extend(m, ids[0..TINY_S], .last);
    _ = mlx.mlx_array_free(pre);
    const vocab = m.head.outDim();
    for (ids[TINY_S..], 0..) |t, i| {
        const logits = try extend(m, &.{t}, .last);
        defer _ = mlx.mlx_array_free(logits);
        const got = try hostRows(&sc, logits);
        defer testing.allocator.free(got);
        try compare("logits_decode", got, want[i * vocab ..][0..vocab], 2e-3);
    }
}

test "dsv41 fixture: with the QAT round trips on, the layers up to the first rounding flip match the reference (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    exact_matmul = true;
    defer exact_matmul = false;
    const m = try tinyModel(dir, .{ .act = .float32, .qat = true }, cpu);
    defer m.deinit();
    var trace: Trace = .{ .gpa = testing.allocator };
    defer trace.deinit();
    m.trace = &trace;
    const logits = try extendSpan(m, ids, .all, 64);
    defer _ = mlx.mlx_array_free(logits);
    // A quantizer step is a jump: an input within an ulp of a midpoint lands on the other side, so
    // only the first layers are held tight and the logits to a cosine.
    for (trace.items.items) |it| {
        const layer = std.fmt.parseInt(usize, it.name[std.mem.lastIndexOfScalar(u8, it.name, '_').? + 1 ..], 10) catch continue;
        if (layer > 1 or !(std.mem.startsWith(u8, it.name, "attn_") or std.mem.startsWith(u8, it.name, "ffn_") or std.mem.startsWith(u8, it.name, "stream_"))) continue;
        const ref = fx.get(it.name) orelse continue;
        const got = try hostRows(&sc, it.arr);
        defer testing.allocator.free(got);
        const want_ref = try hostRows(&sc, ref);
        defer testing.allocator.free(want_ref);
        try compare(it.name, got, want_ref, 1e-3);
    }
    const got = try hostRows(&sc, logits);
    defer testing.allocator.free(got);
    const want = try hostRows(&sc, fx.get("logits_full").?);
    defer testing.allocator.free(want);
    var dot: f64 = 0;
    var ng: f64 = 0;
    var nw: f64 = 0;
    for (got, want) |a, b| {
        dot += @as(f64, a) * b;
        ng += @as(f64, a) * a;
        nw += @as(f64, b) * b;
    }
    const cos = dot / @sqrt(ng * nw);
    if (cos < 0.99) {
        std.debug.print("logits_full: cosine {d:.5}\n", .{cos});
        return error.FixtureMismatch;
    }
}

/// The fused arm's traces of layers 0 to 2 against the reference's: before a routing near-tie can flip an expert,
/// the GPU's f32 matmul noise is all that separates them. On TF32 tiles (MLX's first reading holds for the process) a
/// product keeps 10 mantissa bits of each operand, and by layer 2 MLX's own op chain lands 7 units of 2^-10 off.
fn expectTracesMatchFixture(sc: *Scope, got: *const Trace, fx: *model_mod.Weights) !void {
    const tol: f32 = if ((try @import("../tensor/matmul.zig").gpu()).tf32) 16.0 / 1024.0 else 4e-3;
    var checked: usize = 0;
    for (got.items.items) |it| {
        const layer = std.fmt.parseInt(usize, it.name[std.mem.lastIndexOfScalar(u8, it.name, '_').? + 1 ..], 10) catch continue;
        if (layer > 2 or !(std.mem.startsWith(u8, it.name, "attn_") or std.mem.startsWith(u8, it.name, "ffn_") or std.mem.startsWith(u8, it.name, "stream_"))) continue;
        if (std.mem.startsWith(u8, it.name, "attn_in") and layer != 0) continue;
        const ref = fx.get(it.name) orelse continue;
        const a = try hostRows(sc, it.arr);
        defer testing.allocator.free(a);
        const b = try hostRows(sc, ref);
        defer testing.allocator.free(b);
        // An error of the bar's size leaves this cosine.
        try compareCos(it.name, a, b, tol, @min(0.99999, 1 - tol * tol / 2));
        checked += 1;
    }
    try testing.expect(checked > 0);
}

/// Past a routing near-tie the GPU breaks the other way, the logits hold only their direction.
fn expectSameDirection(label: []const u8, got: []const f32, want: []const f32) !void {
    try testing.expectEqual(want.len, got.len);
    var dot: f64 = 0;
    var ng: f64 = 0;
    var nw: f64 = 0;
    for (got, want) |a, b| {
        dot += @as(f64, a) * b;
        ng += @as(f64, a) * a;
        nw += @as(f64, b) * b;
    }
    const cos = dot / @sqrt(ng * nw);
    if (cos < 0.99) {
        std.debug.print("{s}: cosine {d:.5}\n", .{ label, cos });
        return error.FixtureMismatch;
    }
}

test "dsv41 fused: decode with the kernels on the GPU in f32 holds DeepSeek's reference (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const want = try hostRows(&sc, fx.get("logits_decode").?);
    defer testing.allocator.free(want);
    const m = try tinyModel(dir, .{ .act = .float32, .qat = false }, mlx.gpuStream());
    defer m.deinit();
    try testing.expect(m.fused);
    // The reference runs every layer over every row; CED runs the decoder over the last window only.
    m.ced_split = null;
    _ = mlx.mlx_array_free(try extend(m, ids[0..TINY_S], .last));
    var got: std.ArrayList(f32) = .empty;
    defer got.deinit(testing.allocator);
    for (ids[TINY_S..]) |t| {
        const logits = try extend(m, &.{t}, .last);
        defer _ = mlx.mlx_array_free(logits);
        try got.appendSlice(testing.allocator, try sc_mod.hostF32(logits));
    }
    try expectSameDirection("logits_decode", got.items, want);
}

test "dsv41 fused: prefill with the kernels on the GPU in f32 holds DeepSeek's reference (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const want = try hostRows(&sc, fx.get("logits_full").?);
    defer testing.allocator.free(want);
    const m = try tinyModel(dir, .{ .act = .float32, .qat = false }, mlx.gpuStream());
    defer m.deinit();
    try testing.expect(m.fused);
    var trace: Trace = .{ .gpa = testing.allocator };
    defer trace.deinit();
    m.trace = &trace;
    const lg = try extendSpan(m, ids, .all, 64);
    m.trace = null;
    defer _ = mlx.mlx_array_free(lg);
    const got = try hostRows(&sc, lg);
    defer testing.allocator.free(got);
    try expectTracesMatchFixture(&sc, &trace, &fx);
    try expectSameDirection("logits_full", got, want);
}

test "dsv41 decode: a pass builds each position and group-count array once, not once per layer (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const m = try tinyModel(dir, .{ .act = .bfloat16, .qat = false }, mlx.gpuStream());
    defer m.deinit();
    _ = mlx.mlx_array_free(try extend(m, ids[0..TINY_S], .last));
    // One position array, the group counts of each index layer's ratio, and a compressor's group positions.
    const distinct = 4;
    try testing.expect(m.cfg.layers > distinct);
    for (ids[TINY_S..@min(ids.len, TINY_S + 6)]) |t| {
        const before = index_arrays_built.load(.monotonic);
        _ = mlx.mlx_array_free(try extend(m, &.{t}, .last));
        try testing.expect(index_arrays_built.load(.monotonic) - before <= distinct);
    }
}

test "dsv41 loader: the composed diagnostic turns the fused kernels off and says so (DSV41_TINY)" {
    try mlx.requireGpu();
    const m = try tinyModel(try fixtureDir(), .{ .act = .float32, .qat = false }, mlx.gpuStream());
    defer m.deinit();
    try testing.expect(m.fused);
    setFused(m, true);
    try testing.expect(!m.fused);
    setFused(m, false);
    try testing.expect(m.fused);
}

test "dsv41 fused: the f16 attention arm gives the f32 chain's first-layer heads to bf16 ulps (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const m = try tinyModel(dir, .{ .act = .bfloat16, .qat = false }, mlx.gpuStream());
    defer m.deinit();
    var tr: [2]Trace = .{ .{ .gpa = testing.allocator }, .{ .gpa = testing.allocator } };
    defer for (&tr) |*t| t.deinit();
    for ([_]bool{ false, true }, 0..) |f16_arm, k| {
        resetState(m);
        m.attn_f16 = f16_arm;
        m.trace = &tr[k];
        const lg = try extendSpan(m, ids[0..TINY_S], .all, 16);
        _ = mlx.mlx_array_free(lg);
    }
    m.trace = null;
    // Later layers drift apart through bf16 routing near-ties; the first layer is the wiring check.
    const a = try hostRows(&sc, tr[0].get("sa_o_0").?);
    defer testing.allocator.free(a);
    const b = try hostRows(&sc, tr[1].get("sa_o_0").?);
    defer testing.allocator.free(b);
    try compare("sa_o_0", b, a, 1.0 / 64.0);
}

// ── DSpark: the drafter's heads against the reference, and a verify round's rollback ──

fn argmaxRow(row: []const f32) u32 {
    var best: usize = 0;
    for (row, 0..) |v, i| if (v > row[best]) {
        best = i;
    };
    return @intCast(best);
}

/// A model over the tiny pack prefilled with `ids[0..n]`; the logits of its last row.
fn prefilledTiny(dir: []const u8, ids: []const u32, n: usize, s: S, last: *[]f32) !*Model {
    const m = try tinyModel(dir, .{ .act = .float32, .qat = false, .dspark = true }, s);
    errdefer m.deinit();
    const lg = try extend(m, ids[0..n], .last);
    defer _ = mlx.mlx_array_free(lg);
    last.* = try testing.allocator.dupe(f32, try sc_mod.hostF32(lg));
    return m;
}

test "dsv41 DSpark: a verify round keeps exactly its accepted prefix, whatever the count, and the next steps follow serial decode (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var sc = Scope.plain(testing.allocator, cpu);
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    exact_matmul = true;
    defer exact_matmul = false;
    const P = TINY_S - 5; // an odd pooling-group boundary against the ratio-2 layers
    var first: []f32 = undefined;
    const serial = try prefilledTiny(dir, ids, P, cpu, &first);
    defer serial.deinit();
    defer testing.allocator.free(first);
    const B = serial.cfg.dspark.block;
    const V = serial.cfg.vocab;
    // the serial continuation: greedy tokens and the logits that picked them
    const G = 24;
    var chain: [G]u32 = undefined;
    var chain_logits: [G][]f32 = undefined;
    var made: usize = 0;
    defer for (chain_logits[0..made]) |l| testing.allocator.free(l);
    chain[0] = argmaxRow(first);
    for (0..G - 1) |i| {
        const lg = try extend(serial, chain[i .. i + 1], .last);
        defer _ = mlx.mlx_array_free(lg);
        chain_logits[i] = try testing.allocator.dupe(f32, try sc_mod.hostF32(lg));
        made = i + 1;
        chain[i + 1] = argmaxRow(chain_logits[i]);
    }

    // Every draft rejected and every draft kept: a count between takes the same rollback.
    for ([_]usize{ 0, B }) |accept| {
        var l0: []f32 = undefined;
        const m = try prefilledTiny(dir, ids, P, cpu, &l0);
        defer m.deinit();
        defer testing.allocator.free(l0);
        // [t1, the next `accept` serial tokens, then a token the trunk will not pick]
        var round: [16]u32 = undefined;
        round[0] = chain[0];
        for (0..B) |k| round[1 + k] = if (k < accept) chain[1 + k] else (chain[1 + k] + 1) % @as(u32, @intCast(V));
        const vl = try verify(m, round[0 .. B + 1]);
        defer _ = mlx.mlx_array_free(vl);
        const rows = try sc_mod.hostF32(vl);
        var accepted: usize = 0;
        while (accepted < B and argmaxRow(rows[accepted * V ..][0..V]) == round[1 + accepted]) accepted += 1;
        try testing.expectEqual(accept, accepted);
        try finishVerify(m, accepted);
        try testing.expectEqual(P + 1 + accepted, (try ensureState(m)).n);
        // the rolled-back model decodes on as serial does
        for (accepted + 1..accepted + 5) |i| {
            const lg = try extend(m, chain[i .. i + 1], .last);
            defer _ = mlx.mlx_array_free(lg);
            try compare("rolled-back decode", try sc_mod.hostF32(lg), chain_logits[i], 2e-3);
        }
        // and a second round over the rolled-back state agrees too
        const at = accepted + 5;
        var round2: [16]u32 = undefined;
        round2[0] = chain[at];
        for (0..B) |k| round2[1 + k] = chain[at + 1 + k];
        const vl2 = try verify(m, round2[0 .. B + 1]);
        defer _ = mlx.mlx_array_free(vl2);
        const rows2 = try sc_mod.hostF32(vl2);
        for (0..B + 1) |k| try compare("second round row", rows2[k * V ..][0..V], chain_logits[at + k], 2e-3);
        try finishVerify(m, B);
    }
}

test "dsv41 DSpark: after a rollback the next draft is the serial model's draft (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var sc = Scope.plain(testing.allocator, cpu);
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    exact_matmul = true;
    defer exact_matmul = false;
    const P = TINY_S - 3;
    var l0: []f32 = undefined;
    const spec = try prefilledTiny(dir, ids, P, cpu, &l0);
    defer spec.deinit();
    defer testing.allocator.free(l0);
    var l1: []f32 = undefined;
    const serial = try prefilledTiny(dir, ids, P, cpu, &l1);
    defer serial.deinit();
    defer testing.allocator.free(l1);
    const B = spec.cfg.dspark.block;
    const V = spec.cfg.vocab;
    // three rounds with real drafts, the serial model walking the committed tokens one at a time
    var t1 = argmaxRow(l0);
    for (0..3) |_| {
        var d = try draft(spec, t1, false);
        defer d.deinit();
        const vl = try verify(spec, d.ids[0 .. B + 1]);
        defer _ = mlx.mlx_array_free(vl);
        const rows = try sc_mod.hostF32(vl);
        var accepted: usize = 0;
        while (accepted < B and argmaxRow(rows[accepted * V ..][0..V]) == d.ids[1 + accepted]) accepted += 1;
        const next = argmaxRow(rows[accepted * V ..][0..V]);
        try finishVerify(spec, accepted);
        for (d.ids[0 .. accepted + 1]) |tok| {
            const lg = try extend(serial, &.{tok}, .last);
            _ = mlx.mlx_array_free(lg);
        }
        var want = try draft(serial, next, true);
        defer want.deinit();
        var got = try draft(spec, next, true);
        defer got.deinit();
        try testing.expectEqualSlices(u32, want.ids, got.ids);
        try compare("draft after rollback", got.logits, want.logits, 2e-3);
        t1 = next;
    }
}

fn expectDraftsEqual(want: Draft, got: Draft) !void {
    try testing.expectEqualSlices(u32, want.ids, got.ids);
    try testing.expectEqualSlices(f32, want.logits, got.logits);
    try testing.expectEqualSlices(f32, want.conf, got.conf);
}

test "dsv41 DSpark: a one-row verify round opens no verify and leaves the rings for the next pass (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const P = TINY_S - 5;
    var l1: []f32 = undefined;
    const one = try prefilledTiny(dir, ids, P, mlx.gpuStream(), &l1);
    defer one.deinit();
    defer testing.allocator.free(l1);
    var t = argmaxRow(l1);
    for (0..6) |i| {
        const got = try verify(one, &.{t});
        defer _ = mlx.mlx_array_free(got);
        const st = try ensureState(one);
        try testing.expect(st.verify == null);
        try testing.expect(st.main_lazy);
        try finishVerify(one, 0);
        try testing.expectEqual(P + i + 1, st.n);
        t = argmaxRow(try sc_mod.hostF32(got));
    }
    var d = try draft(one, t, true);
    defer d.deinit();
    try testing.expectError(error.Dsv41NoVerify, finishVerify(one, 1));
}

test "dsv41 DSpark: a verify round waits on neither its head, its main rows nor a rolled-back group, and gives the waited round's rows, drafts and steps (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const P = TINY_S - 5;
    var l0: []f32 = undefined;
    const lazy = try prefilledTiny(dir, ids, P, mlx.gpuStream(), &l0);
    defer lazy.deinit();
    defer testing.allocator.free(l0);
    var l1: []f32 = undefined;
    const waited = try prefilledTiny(dir, ids, P, mlx.gpuStream(), &l1);
    defer waited.deinit();
    defer testing.allocator.free(l1);
    waited.lazy_head = false;
    const B = lazy.cfg.dspark.block;
    const V = lazy.cfg.vocab;
    var t1 = argmaxRow(l0);
    var rejected: usize = 0;
    var kept_groups: usize = 0;
    for (0..6) |round| {
        var want = try draft(waited, t1, true);
        defer want.deinit();
        var got = try draft(lazy, t1, true);
        defer got.deinit();
        try expectDraftsEqual(want, got);
        var chunk: [16]u32 = undefined;
        @memcpy(chunk[0 .. B + 1], got.ids[0 .. B + 1]);
        if (round % 2 == 1) chunk[B] = (chunk[B] + 1) % @as(u32, @intCast(V));

        const head0, const state0 = .{ readsAt(.head), readsAt(.state) };
        const vl = try verify(lazy, chunk[0 .. B + 1]);
        defer _ = mlx.mlx_array_free(vl);
        try testing.expectEqual(head0, readsAt(.head));
        try testing.expectEqual(state0, readsAt(.state));
        const ve = try verify(waited, chunk[0 .. B + 1]);
        defer _ = mlx.mlx_array_free(ve);
        try testing.expectEqual(head0 + 1, readsAt(.head));
        const rows = try sc_mod.hostF32(vl);
        try testing.expectEqualSlices(f32, try sc_mod.hostF32(ve), rows);

        var accepted: usize = 0;
        while (accepted < B and argmaxRow(rows[accepted * V ..][0..V]) == chunk[1 + accepted]) accepted += 1;
        const state1 = readsAt(.state);
        try finishVerify(lazy, accepted);
        try testing.expectEqual(state1, readsAt(.state));
        try finishVerify(waited, accepted);
        if (accepted < B) {
            rejected += 1;
            for ((try ensureState(lazy)).layers) |ls| kept_groups += @intFromBool(ls.pend_kv.ctx != null);
        }

        t1 = argmaxRow(rows[accepted * V ..][0..V]);
        for (0..2) |_| {
            const a = try extend(lazy, &.{t1}, .last);
            defer _ = mlx.mlx_array_free(a);
            const b = try extend(waited, &.{t1}, .last);
            defer _ = mlx.mlx_array_free(b);
            const row = try sc_mod.hostF32(a);
            try testing.expectEqualSlices(f32, try sc_mod.hostF32(b), row);
            t1 = argmaxRow(row);
        }
    }
    try testing.expect(rejected > 0);
    try testing.expect(kept_groups > 0);
}

/// Bytes of every array a DSpark load holds beyond the trunk.
fn dsparkHeldBytes(m: *const Model) u64 {
    const lin = struct {
        fn of(l: Lin) u64 {
            if (l.stq) |q| return arrayBytes(q.p.trellis) + arrayBytes(q.p.suh) + arrayBytes(q.p.svh);
            return arrayBytes(l.w) + arrayBytes(l.s);
        }
    }.of;
    var bytes: u64 = 0;
    for (m.layers[m.cfg.layers..]) |ly| {
        for ([_]A{ ly.attn_norm, ly.ffn_norm, ly.q_norm, ly.kv_norm, ly.sink, ly.gate_w, ly.gate_bias, ly.hc_attn.fn_w, ly.hc_attn.scale, ly.hc_attn.base, ly.hc_ffn.fn_w, ly.hc_ffn.scale, ly.hc_ffn.base }) |a| bytes += arrayBytes(a);
        for ([_]Lin{ ly.wq_a, ly.wq_b, ly.wkv, ly.wo_a, ly.wo_b, ly.shared[0], ly.shared[1], ly.shared[2] }) |l| bytes += lin(l);
    }
    const ds = m.dspark.?;
    for (ds.banks) |b| for ([_]Bank{ b.gate, b.up, b.down }) |q| {
        bytes += arrayBytes(q.w) + arrayBytes(q.s);
    };
    for (ds.stq) |rb| for (rb.storage()[0..9]) |a| {
        bytes += arrayBytes(a);
    };
    for ([_]A{ ds.main_norm, ds.norm, ds.markov_embed, ds.markov_head, ds.conf }) |a| bytes += arrayBytes(a);
    return bytes + lin(ds.main_proj);
}

test "dsv41 DSpark bills: the load's resident bytes and the state's windows are what the model holds (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    const io = std.Io.Threaded.global_single_threaded.io();
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    const with = try tinyModel(dir, .{ .act = .bfloat16, .dspark = true }, cpu);
    defer with.deinit();
    const without = try tinyModel(dir, .{ .act = .bfloat16 }, cpu);
    defer without.deinit();
    try testing.expectEqual(try source.dsparkBytes(io, testing.allocator, dir, false), dsparkHeldBytes(with));
    try testing.expect(source.shipsDspark(io, testing.allocator, dir));

    var st_with = try newState(with);
    defer st_with.deinit();
    var st_without = try newState(without);
    defer st_without.deinit();
    try testing.expectEqual(with.cfg.stateFixedBytes(true) - with.cfg.stateFixedBytes(false), stateBytes(&st_with) - stateBytes(&st_without));
}

test "dsv41 index stream: a prefill whose index top-k streams over key tiles gives the whole scores' logits bit for bit, packed keys, the candidate masks and decode after it (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const m = try tinyModel(dir, .{ .act = .float32 }, s);
    defer m.deinit();
    var rows: [2][]f32 = undefined;
    var streamed: [2]usize = undefined;
    for (&rows, &streamed, [_]usize{ INDEX_STREAM_TILE, 32 }) |*r, *n, tile| {
        resetState(m);
        m.index_stream_tile = tile;
        const before = index_streams.load(.monotonic);
        var all: std.ArrayList(f32) = .empty;
        errdefer all.deinit(testing.allocator);
        for ([_]usize{ TINY_S, 1, 1, 3 }, [_]usize{ 0, TINY_S, TINY_S + 1, TINY_S + 2 }) |len, at| {
            const lg = try extend(m, ids[at..][0..len], .all);
            defer _ = mlx.mlx_array_free(lg);
            const h = try hostRows(&sc, lg);
            defer testing.allocator.free(h);
            try all.appendSlice(testing.allocator, h);
        }
        r.* = try all.toOwnedSlice(testing.allocator);
        n.* = index_streams.load(.monotonic) - before;
    }
    defer for (rows) |r| testing.allocator.free(r);
    try testing.expectEqual(@as(usize, 0), streamed[0]);
    try testing.expect(streamed[1] >= 2);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(rows[0]), std.mem.sliceAsBytes(rows[1]));
}

test "dsv41 packed KV: compressed rows and index keys kept as FP4 stay within the state's bill, through decode, a verify and its rollback (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const m = try tinyModel(dir, .{ .act = .bfloat16, .dspark = true }, s);
    defer m.deinit();
    try testing.expect(m.pack_kv);
    const B = m.cfg.dspark.block;
    var at: usize = 0;
    for ([_]usize{ 29, 1, 1, 3 }) |n| {
        _ = mlx.mlx_array_free(try extend(m, ids[at..][0..n], .all));
        at += n;
    }
    // A verify chunk that keeps two of its rows, then decode on.
    var round: [16]u32 = undefined;
    @memcpy(round[0 .. B + 1], ids[at..][0 .. B + 1]);
    _ = mlx.mlx_array_free(try verify(m, round[0 .. B + 1]));
    try finishVerify(m, 1);
    at += 2;
    _ = mlx.mlx_array_free(try extend(m, ids[at..][0..1], .last));
    // The packed state stays within its bill: the rows per token, the fixed rings and groups, and the growth slack.
    const st = try ensureState(m);
    const c = &m.cfg;
    try testing.expect(stateBytes(st) <= c.stateFixedBytes(true) + 64 * c.stateBytesPerToken() * (cfg_mod.rows_grow_div + 1) / cfg_mod.rows_grow_div + 64 * 1024);
}

const Run = struct {
    rows: std.ArrayList(f32) = .empty,
    slots: []Slot = &.{},

    fn deinit(self: *Run) void {
        self.rows.deinit(testing.allocator);
        for (self.slots) |*sl| freeSlot(sl);
        testing.allocator.free(self.slots);
    }

    fn take(self: *Run, sc: *Scope, lg: A) !void {
        defer _ = mlx.mlx_array_free(lg);
        const h = try hostRows(sc, lg);
        defer testing.allocator.free(h);
        try self.rows.appendSlice(testing.allocator, h);
    }
};

/// What a request does from position `p` of `ids`: odd-width prefill chunks, decode, a verify round that keeps two
/// rows, decode on; every logit row and the state it ends in.
fn continueFrom(m: *Model, sc: *Scope, ids: []const u32, p: usize) !Run {
    var run: Run = .{};
    errdefer run.deinit();
    var at = p;
    for ([_]usize{ 7, 4, 1, 1 }) |n| {
        try run.take(sc, try extend(m, ids[at..][0..n], .all));
        at += n;
    }
    const B = m.cfg.dspark.block;
    try run.take(sc, try verify(m, ids[at..][0 .. B + 1]));
    try finishVerify(m, 1);
    at += 2;
    try run.take(sc, try extend(m, ids[at..][0..1], .last));
    run.slots = try testing.allocator.alloc(Slot, slotCount(m));
    @memset(run.slots, nil_slot);
    try captureState(m, run.slots);
    return run;
}

pub fn expectSlotsBits(sc: *Scope, want: []const Slot, got: []const Slot) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got) |x, y| for (x, y) |u, v| {
        try testing.expectEqual(u.ctx == null, v.ctx == null);
        if (u.ctx == null) continue;
        try testing.expectEqualSlices(c_int, mlx.getShape(u), mlx.getShape(v));
        try testing.expectEqual(mlx.mlx_array_dtype(u), mlx.mlx_array_dtype(v));
        const hu = try hostRows(sc, u);
        defer testing.allocator.free(hu);
        const hv = try hostRows(sc, v);
        defer testing.allocator.free(hv);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(hu), std.mem.sliceAsBytes(hv));
    };
}

test "dsv41 restore point: a state restored at a position continues bit for bit like the cold run, through prefill, decode and a verify round (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    {
        const m = try tinyModel(dir, .{ .act = .bfloat16, .qat = true, .dspark = true }, s);
        defer m.deinit();
        // odd positions leave an open pooling group on the ratio-2 layers; past 8 the window ring has wrapped
        for ([_]usize{ 5, 16 }) |p| {
            resetState(m);
            _ = mlx.mlx_array_free(try extend(m, ids[0..p], .last));
            const cp = try testing.allocator.alloc(Slot, slotCount(m));
            @memset(cp, nil_slot);
            defer {
                for (cp) |*sl| freeSlot(sl);
                testing.allocator.free(cp);
            }
            try captureState(m, cp);
            var cold = try continueFrom(m, &sc, ids, p);
            defer cold.deinit();

            try restoreState(m, cp, p, ids);
            try testing.expectEqual(p, (try ensureState(m)).n);
            var warm = try continueFrom(m, &sc, ids, p);
            defer warm.deinit();
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(cold.rows.items), std.mem.sliceAsBytes(warm.rows.items));
            try expectSlotsBits(&sc, cold.slots, warm.slots);

            // the checkpoint was shared, never written: a second restore gives the same run again
            try restoreState(m, cp, p, ids);
            var again = try continueFrom(m, &sc, ids, p);
            defer again.deinit();
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(cold.rows.items), std.mem.sliceAsBytes(again.rows.items));
        }
    }
}

test "dsv41 restore point: a checkpoint of another position or shape is refused and leaves the state reset (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const m = try tinyModel(dir, .{ .act = .bfloat16, .dspark = true }, s);
    defer m.deinit();
    _ = mlx.mlx_array_free(try extend(m, ids[0..9], .last));
    const cp = try testing.allocator.alloc(Slot, slotCount(m));
    @memset(cp, nil_slot);
    defer {
        for (cp) |*sl| freeSlot(sl);
        testing.allocator.free(cp);
    }
    try captureState(m, cp);
    // the rows say position 9; claiming 12 would read rows that are not there
    try testing.expectError(error.Dsv41CheckpointMismatch, restoreState(m, cp, 12, ids));
    try testing.expectEqual(@as(usize, 0), (try ensureState(m)).n);
    try testing.expectError(error.Dsv41CheckpointMismatch, restoreState(m, cp[1..], 9, ids));
    try testing.expectError(error.Dsv41CheckpointMismatch, restoreState(m, cp, 9, ids[0..4]));
}
/// Cosine and the largest absolute difference over the peak of two rows.
fn rowDiff(a: []const f32, b: []const f32) struct { cos: f64, err: f64, same_max: bool } {
    var dot: f64 = 0;
    var aa: f64 = 0;
    var bb: f64 = 0;
    var worst: f64 = 0;
    var peak: f64 = 0;
    var ia: usize = 0;
    var ib: usize = 0;
    for (a, b, 0..) |x, y, k| {
        if (x > a[ia]) ia = k;
        if (y > b[ib]) ib = k;
        dot += @as(f64, x) * y;
        aa += @as(f64, x) * x;
        bb += @as(f64, y) * y;
        worst = @max(worst, @abs(@as(f64, x) - y));
        peak = @max(peak, @abs(@as(f64, y)));
    }
    return .{ .cos = dot / @sqrt(aa * bb), .err = worst / peak, .same_max = ia == ib };
}

/// One prefill of `ids` in `chunks`, then `steps` one-token decodes: the last prefill row and each decode row, and the
/// state the prefill left.
fn cedArm(m: *Model, sc: *Scope, ids: []const u32, chunks: []const usize, steps: usize, split: ?usize) !Run {
    m.ced_split = split;
    resetState(m);
    var run: Run = .{};
    errdefer run.deinit();
    var at: usize = 0;
    var last = none;
    for (chunks) |n| {
        if (last.ctx != null) _ = mlx.mlx_array_free(last);
        last = try extend(m, ids[at..][0..n], .last);
        at += n;
    }
    try run.take(sc, last);
    run.slots = try testing.allocator.alloc(Slot, slotCount(m));
    @memset(run.slots, nil_slot);
    try captureState(m, run.slots);
    for (0..steps) |i| try run.take(sc, try extend(m, ids[at + i ..][0..1], .last));
    return run;
}

test "dsv41 CED: a prefill's encoder state and the decoder's compressed rows are the full forward's bits, and the same prompt in other chunks gives the same state and logits (DSV41_TINY)" {
    try mlx.requireGpu();

    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    // The CPU stream in f32 with exact matmuls: the GPU forward is not batch-invariant, and on the random tiny model
    // its noise flips index picks under a chunking change with or without CED.
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    exact_matmul = true;
    defer exact_matmul = false;
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const m = try tinyModel(dir, .{ .act = .float32, .qat = false, .dspark = true }, s);
    defer m.deinit();
    const split = m.ced_split orelse return error.TestUnexpectedResult;
    const w: usize = m.cfg.window;
    const st0 = try ensureState(m);
    try testing.expectEqual(@as(?usize, null), cedTail(m, st0, w, .last));
    try testing.expectEqual(@as(?usize, w), cedTail(m, st0, w + 1, .last));
    try testing.expectEqual(@as(?usize, null), cedTail(m, st0, w + 1, .all));
    const report = @import("../trunk.zig").diagEnvOn("SUSHI_DSV41_CED_REPORT");
    const N: usize = 40;
    const steps = ids.len - N;
    const V: usize = m.cfg.vocab;
    var whole = try cedArm(m, &sc, ids, &.{N}, steps, split);
    defer whole.deinit();
    // Every layer before the split and the split's compressor run every row: the full forward's bytes.
    var full = try cedArm(m, &sc, ids, &.{N}, 0, null);
    defer full.deinit();
    try expectSlotsBits(&sc, full.slots[0 .. 2 * split], whole.slots[0 .. 2 * split]);
    try expectSlotsBits(&sc, full.slots[2 * split + 1 ..][0..1], whole.slots[2 * split + 1 ..][0..1]);
    // A short first chunk (fewer rows than the window: the full forward) or a replayed one, then a replayed chunk whose
    // decoder window starts again at its own tail: the prefill's last row and the decode steps after it.
    const plans = [_][]const usize{ &.{ w - 3, N - w + 3 }, &.{ 13, N - 13 }, &.{ 2 * w + 4, N - 2 * w - 4 } };
    for (plans) |plan| {
        var run = try cedArm(m, &sc, ids, plan, steps, split);
        defer run.deinit();
        for (0..steps + 1) |r| {
            const d = rowDiff(run.rows.items[r * V ..][0..V], whole.rows.items[r * V ..][0..V]);
            if (report) std.debug.print("CED plan {any} row {d}: cos {d:.7} max err/peak {e:.2} argmax {} \n", .{ plan, r, d.cos, d.err, d.same_max });
            try testing.expect(d.err < 1e-4 and d.same_max);
        }
    }
}

/// `slots` of two states at position `n` agree bit for bit where a later pass can read them: a decoder layer's window
/// ring keeps `ring_slack` rows no query reaches, which a state-only chunk leaves as an earlier pass wrote them.
fn expectSlotsLive(sc: *Scope, m: *const Model, want: []const Slot, got: []const Slot, n: usize) !void {
    const split = m.ced_split.?;
    for (want, got, 0..) |x, y, i| {
        if (i % 2 != 0 or i >= 2 * m.cfg.layers or i / 2 < split) {
            try expectSlotsBits(sc, want[i..][0..1], got[i..][0..1]);
            continue;
        }
        const cap = dim(x[0], 0);
        const hx = try hostRows(sc, x[0]);
        defer testing.allocator.free(hx);
        const hy = try hostRows(sc, y[0]);
        defer testing.allocator.free(hy);
        const w = dim(x[0], 1);
        for (n - m.cfg.window..n) |p| try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(hx[p % cap * w ..][0..w]), std.mem.sliceAsBytes(hy[p % cap * w ..][0..w]));
        try expectSlotsBits(sc, &.{.{ none, x[1], x[2], x[3] }}, &.{.{ none, y[1], y[2], y[3] }});
    }
}

const StateArm = struct {
    last: []f32 = &.{},
    run: Run = .{},
    mid: []Slot = &.{},
    mid_n: usize = 0,

    fn deinit(self: *StateArm) void {
        testing.allocator.free(self.last);
        self.run.deinit();
        for (self.mid) |*sl| freeSlot(sl);
        testing.allocator.free(self.mid);
    }
};

/// A prefill in `chunks` (a chunk with `skip` set leaves state only), then a one-row pass and `steps` decodes. The last
/// chunk's logits, its state, and the rows after.
fn stateArm(m: *Model, sc: *Scope, ids: []const u32, chunks: []const usize, skip: []const bool, steps: usize, vision: ?A, span: usize) !StateArm {
    resetState(m);
    var arm: StateArm = .{};
    errdefer arm.deinit();
    var at: usize = 0;
    var consumed: usize = 0;
    for (chunks, skip) |n, state_only| {
        const chunk = ids[at..][0..n];
        const vr: ?VisionRows = if (vision) |rows| .{ .rows = rows, .offset = consumed } else null;
        if (state_only) {
            try extendState(m, chunk, span, vr, &.{});
        } else {
            const lg = try extendVision(m, chunk, .last, span, vr);
            defer _ = mlx.mlx_array_free(lg);
            testing.allocator.free(arm.last);
            arm.last = try hostRows(sc, lg);
        }
        consumed += imageRows(m, chunk);
        at += n;
    }
    arm.mid = try testing.allocator.alloc(Slot, slotCount(m));
    @memset(arm.mid, nil_slot);
    try captureState(m, arm.mid);
    arm.mid_n = at;
    for (0..steps + 1) |i| {
        const vr: ?VisionRows = if (vision) |rows| .{ .rows = rows, .offset = consumed } else null;
        try arm.run.take(sc, try extendVision(m, ids[at + i ..][0..1], .last, span, vr));
    }
    arm.run.slots = try testing.allocator.alloc(Slot, slotCount(m));
    @memset(arm.run.slots, nil_slot);
    try captureState(m, arm.run.slots);
    return arm;
}

fn expectArmsEqual(sc: *Scope, m: *const Model, want: *const StateArm, got: *const StateArm) !void {
    try expectSlotsLive(sc, m, want.mid, got.mid, want.mid_n);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want.last), std.mem.sliceAsBytes(got.last));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want.run.rows.items), std.mem.sliceAsBytes(got.run.rows.items));
    try expectSlotsLive(sc, m, want.run.slots, got.run.slots, want.mid_n + got.run.rows.items.len / m.cfg.vocab);
}

/// A tiny model whose window is wider than a decode-width pass, as the release's is: a replay of fewer rows reads the
/// ring below its first row on the GPU (`attnDecode`), which the release never does.
fn wideWindowModel(dir: []const u8, opts: Opts, s: S) !*Model {
    const m = try tinyModel(dir, opts, s);
    m.cfg.window = NARROW_ROWS + 4;
    return m;
}

fn syntheticPrompt(ids: []const u32, n: usize) ![]u32 {
    const out = try testing.allocator.alloc(u32, n);
    for (out, 0..) |*t, i| t.* = ids[(i * 5 + 3) % ids.len];
    return out;
}

test "dsv41 state-only chunks: a chunk another chunk wider than the window follows leaves the logits and state of the full pass (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const base = try tokens(&sc, &fx);
    defer testing.allocator.free(base);
    const ids = try syntheticPrompt(base, 120);
    defer testing.allocator.free(ids);
    // The served load: DSpark's stage rings are the plain state and more.
    const m = try wideWindowModel(dir, .{ .act = .bfloat16, .qat = true, .dspark = true }, s);
    defer m.deinit();
    const w = m.cfg.window;
    const plans = [_]struct { chunks: []const usize, skip: []const bool }{
        .{ .chunks = &.{ 33, 29, 25 }, .skip = &.{ true, true, false } },
        .{ .chunks = &.{ 22, 40, 21 }, .skip = &.{ false, true, false } },
        .{ .chunks = &.{ w + 1, w + 1, w + 1, w + 1 }, .skip = &.{ true, true, true, false } },
    };
    const no_skip: [4]bool = @splat(false);
    for (plans) |plan| {
        var full = try stateArm(m, &sc, ids, plan.chunks, no_skip[0..plan.chunks.len], 3, null, SPAN);
        defer full.deinit();
        var lean = try stateArm(m, &sc, ids, plan.chunks, plan.skip, 3, null, SPAN);
        defer lean.deinit();
        try expectArmsEqual(&sc, m, &full, &lean);
    }
}

test "dsv41 state-only chunks: a resident chunk returns with its last layers in flight, and the next chunk gives the drained run's logits (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const base = try tokens(&sc, &fx);
    defer testing.allocator.free(base);
    const ids = try syntheticPrompt(base, 120);
    defer testing.allocator.free(ids);
    const m = try wideWindowModel(dir, .{ .act = .bfloat16, .qat = true, .dspark = true }, s);
    defer m.deinit();
    const w = m.cfg.window;
    try testing.expect(pipeOn(m, w + 1) and !streamsExperts(m));
    var lasts: [2][]f32 = undefined;
    for (&lasts, [_]bool{ false, true }) |*last, overlap| {
        resetState(m);
        try extendState(m, ids[0 .. w + 1], SPAN, null, &.{});
        if (overlap) try testing.expect(m.pipe.n > 0) else try pipeDrain(m);
        const lg = try extendVision(m, ids[w + 1 ..][0 .. w + 1], .last, SPAN, null);
        defer _ = mlx.mlx_array_free(lg);
        try testing.expectEqual(@as(usize, 0), m.pipe.n);
        last.* = try hostRows(&sc, lg);
    }
    defer for (lasts) |l| testing.allocator.free(l);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(lasts[0]), std.mem.sliceAsBytes(lasts[1]));
}

test "dsv41 state-only chunks: skipping before a chunk the window covers leaves stale rows, which the logits show (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const base = try tokens(&sc, &fx);
    defer testing.allocator.free(base);
    const ids = try syntheticPrompt(base, 120);
    defer testing.allocator.free(ids);
    const m = try wideWindowModel(dir, .{ .act = .bfloat16, .qat = true, .dspark = true }, s);
    defer m.deinit();
    const w = m.cfg.window;
    // The second chunk has `window` rows: no replay, so its first rows read the ring the skipped chunk left stale.
    const chunks = [_]usize{ 33, w };
    var full = try stateArm(m, &sc, ids, &chunks, &.{ false, false }, 3, null, SPAN);
    defer full.deinit();
    var lean = try stateArm(m, &sc, ids, &chunks, &.{ true, false }, 3, null, SPAN);
    defer lean.deinit();
    try testing.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(full.last), std.mem.sliceAsBytes(lean.last)));
}

test "dsv41 state-only chunks: an image prompt cut by skipped chunks gives the logits and state of the full passes (DSV41_TINY)" {
    const dir = try fixtureDir();
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, cpu);
    defer sc.deinit();
    const base = try tokens(&sc, &fx);
    defer testing.allocator.free(base);
    exact_matmul = true;
    defer exact_matmul = false;
    const t = try visionTinyModel(dir, cpu);
    defer t.m.deinit();
    const m = t.m;
    const ids = try testing.allocator.dupe(u32, base[0..TINY_S]);
    defer testing.allocator.free(ids);
    for (ids[5..15]) |*id| id.* = t.image_id;
    const rows = try routerRows(&sc, m.cfg.dim, 10, 0x1a6e);
    const chunks = [_]usize{ 14, 14, 9 };
    var full = try stateArm(m, &sc, ids, &chunks, &.{ false, false, false }, 2, rows, 5);
    defer full.deinit();
    var lean = try stateArm(m, &sc, ids, &chunks, &.{ true, true, false }, 2, rows, 5);
    defer lean.deinit();
    try expectArmsEqual(&sc, m, &full, &lean);
}

test "dsv41 Engram: each table keeps a row cache of exactly the bytes the load bills (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    const m = try tinyModel(dir, .{ .act = .bfloat16, .qat = true }, mlx.gpuStream());
    defer m.deinit();
    var held: u64 = 0;
    for (m.engrams) |e| {
        const c = e.table.cache orelse return error.TestExpectedRowCache;
        held += c.keys.len * 4 + c.ages.len * 4 + c.w.len + c.s.len;
    }
    try testing.expect(held > 0);
    try testing.expectEqual(engram.cacheBytes(m.cfg.engram), held);
}

test "dsv41 Engram: a chunk's rows read ahead on a thread give the bytes of the rows read at the layer, wide and decode (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const m = try tinyModel(dir, .{ .act = .bfloat16, .qat = true }, s);
    defer m.deinit();
    try testing.expect(m.engrams.len > 0 and ids.len > NARROW_ROWS + 1);
    const prompt = ids[0 .. ids.len - 1];
    var rows: [2][2][]f32 = undefined;
    for (&rows, [_]bool{ true, false }) |*r, ahead| {
        resetState(m);
        const st = try ensureState(m);
        for ([_][]const u32{ prompt, ids[ids.len - 1 ..] }, r) |chunk, *out| {
            var p = try beginPass(m, st, chunk, st.n, SPAN);
            defer p.deinit(m.gpa);
            planCed(m, &p, .last);
            if (ahead) try prefetchEngram(m, &p);
            try testing.expectEqual(ahead, p.engram_pf != null);
            for (0..m.cfg.layers) |li| try passLayer(m, &p, li);
            const lg = try finishPass(m, &p, .last);
            defer _ = mlx.mlx_array_free(lg);
            out.* = try hostRows(&sc, lg);
        }
    }
    defer for (rows) |pair| for (pair) |r| testing.allocator.free(r);
    for (rows[0], rows[1]) |a, b| try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(b), std.mem.sliceAsBytes(a));
}

const Told = enum { off, next, long, short, wrong };

/// A prefill of `ids[from..]` cut as `chunks`; each chunk is told the tokens that follow it as `told` says (the next
/// chunk's, five more than it, half of it, or others). Every chunk's last-row logits and the state it ends in.
fn aheadArm(m: *Model, sc: *Scope, ids: []const u32, from: usize, chunks: []const usize, told: Told, rows: ?A) !Run {
    var run: Run = .{};
    errdefer run.deinit();
    var other: [64]u32 = undefined;
    var at = from;
    var consumed: usize = 0;
    for (chunks, 0..) |n, c| {
        var ahead: []const u32 = &.{};
        if (told != .off and c + 1 < chunks.len) {
            const next = chunks[c + 1];
            ahead = ids[at + n ..][0..switch (told) {
                .long => @min(next + 5, ids.len - at - n),
                .short => next / 2,
                else => next,
            }];
            if (told == .wrong) {
                for (other[0..ahead.len], ahead) |*o, t| o.* = (t + 1) % m.cfg.vocab;
                ahead = other[0..ahead.len];
            }
        }
        const vision: ?VisionRows = if (rows) |r| .{ .rows = r, .offset = consumed } else null;
        try run.take(sc, try extendAhead(m, ids[at..][0..n], .last, 5, vision, ahead));
        consumed += imageRows(m, ids[at..][0..n]);
        at += n;
    }
    run.slots = try testing.allocator.alloc(Slot, slotCount(m));
    @memset(run.slots, nil_slot);
    try captureState(m, run.slots);
    return run;
}

fn beginAheadArm(m: *Model, restore: ?[]const Slot, ids: []const u32, from: usize) !void {
    if (restore) |slots| try restoreState(m, slots, from, ids) else resetState(m);
}

fn expectAheadArms(m: *Model, sc: *Scope, ids: []const u32, from: usize, chunks: []const usize, rows: ?A, restore: ?[]const Slot) !void {
    try beginAheadArm(m, restore, ids, from);
    const used0 = m.engram_ahead_used;
    var plain = try aheadArm(m, sc, ids, from, chunks, .off, rows);
    defer plain.deinit();
    try testing.expectEqual(used0, m.engram_ahead_used);
    const hist = try testing.allocator.dupe(u32, (try ensureState(m)).hist.items);
    defer testing.allocator.free(hist);
    for ([_]Told{ .next, .long, .short, .wrong }) |told| {
        try beginAheadArm(m, restore, ids, from);
        const used = m.engram_ahead_used;
        var run = try aheadArm(m, sc, ids, from, chunks, told, rows);
        defer run.deinit();
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(plain.rows.items), std.mem.sliceAsBytes(run.rows.items));
        try expectSlotsBits(sc, plain.slots, run.slots);
        try testing.expectEqualSlices(u32, hist, (try ensureState(m)).hist.items);
        // The rows told are taken when they are the next chunk's ids, or more: the cut falls inside n-grams, after a
        // restored prefix and inside an image span.
        const taken: u64 = switch (told) {
            .next, .long => chunks.len - 1,
            else => 0,
        };
        try testing.expectEqual(taken, m.engram_ahead_used - used);
    }
}

test "dsv41 Engram: a prefill that reads each chunk's successor ahead gives the logits and state of one that does not (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const m = try tinyModel(dir, .{ .act = .bfloat16, .qat = true }, s);
    defer m.deinit();
    try testing.expect(m.engrams.len > 0 and ids.len >= TINY_S);
    try expectAheadArms(m, &sc, ids[0..TINY_S], 0, &.{ 13, 9, 10, 8 }, null, null);

    // From a restored prefix, whose history the first look-ahead continues.
    resetState(m);
    _ = mlx.mlx_array_free(try extend(m, ids[0..9], .last));
    const cp = try testing.allocator.alloc(Slot, slotCount(m));
    @memset(cp, nil_slot);
    defer {
        for (cp) |*sl| freeSlot(sl);
        testing.allocator.free(cp);
    }
    try captureState(m, cp);
    try expectAheadArms(m, &sc, ids[0..TINY_S], 9, &.{ 12, 11, 8 }, null, cp);
}

test "dsv41 Engram: the look-ahead holds across an image span cut by a chunk (DSV41_TINY)" {
    const dir = try fixtureDir();
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, cpu);
    defer sc.deinit();
    const base = try tokens(&sc, &fx);
    defer testing.allocator.free(base);
    const t = try visionTinyModel(dir, cpu);
    defer t.m.deinit();
    const ids = try testing.allocator.dupe(u32, base[0..TINY_S]);
    defer testing.allocator.free(ids);
    for (ids[5..15]) |*id| id.* = t.image_id;
    const rows = try routerRows(&sc, t.m.cfg.dim, 10, 0x1a6e);
    try expectAheadArms(t.m, &sc, ids, 0, &.{ 8, 8, 12, 12 }, rows, null);
    try testing.expectEqual(@as(usize, 10), std.mem.count(u32, (try ensureState(t.m)).hist.items, &.{engram.Hash.DEAD}));
}

test "dsv41 Engram: the carried look-ahead is freed by a reset, by a failed pass and by the model's unload (DSV41_TINY)" {
    const dir = try fixtureDir();
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, cpu);
    defer sc.deinit();
    const base = try tokens(&sc, &fx);
    defer testing.allocator.free(base);
    const t = try visionTinyModel(dir, cpu);
    defer t.m.deinit();
    const m = t.m;
    const ids = try testing.allocator.dupe(u32, base[0..TINY_S]);
    defer testing.allocator.free(ids);
    try testing.expectEqual(@as(usize, 0), imageRows(m, ids));
    _ = mlx.mlx_array_free(try extendAhead(m, ids[0..20], .last, 5, null, ids[20..]));
    try testing.expect(m.engram_ahead != null);
    resetState(m);
    try testing.expect(m.engram_ahead == null);

    // The next chunk holds an image span longer than the rows given for it: the pass fails, and the rows read for it go.
    for (ids[22..26]) |*id| id.* = t.image_id;
    _ = mlx.mlx_array_free(try extendAhead(m, ids[0..20], .last, 5, null, ids[20..]));
    try testing.expect(m.engram_ahead != null);
    const short: VisionRows = .{ .rows = try routerRows(&sc, m.cfg.dim, 2, 7), .offset = 0 };
    try testing.expectError(error.Dsv41VisionRowsShort, extendAhead(m, ids[20..], .last, 5, short, &.{}));
    try testing.expect(m.engram_ahead == null);

    // A request that ends here leaves its look-ahead to the unload.
    resetState(m);
    _ = mlx.mlx_array_free(try extendAhead(m, ids[0..20], .last, 5, null, ids[20..]));
    try testing.expect(m.engram_ahead != null);
}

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

fn maxRelErr(got: []const f32, want: []const f32) f64 {
    var peak: f64 = 1e-30;
    for (want) |v| peak = @max(peak, @abs(v));
    var worst: f64 = 0;
    for (got, want) |g, w| {
        const e = @abs(@as(f64, g) - @as(f64, w));
        if (std.math.isNan(e)) return std.math.inf(f64);
        worst = @max(worst, e);
    }
    return worst / peak;
}

/// How far the fused kernel's error, relative to the peak, may sit above the composed core's, in f32 ulps: the
/// two accumulate the same sums in another order.
const NO_WORSE_F32_ULPS = 128;

test "dsv41 fused attention: the one-pass kernel is no further from the f32 truth than the composed core (release span shapes)" {
    try mlx.requireGpu();
    const gpu = mlx.gpuStream();
    if (!mlx.streamIsGpu(gpu)) return error.SkipZigTest;
    var sc = Scope.plain(testing.allocator, gpu);
    defer sc.deinit();
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var cs = Scope.plain(testing.allocator, cpu);
    defer cs.deinit();
    const cases = [_]AttnCase{
        .{ .L = 256, .wp = 127, .K = 512, .nc = 700 },
        .{ .L = 256, .wp = 127, .K = 0, .nc = 0 },
        .{ .L = 100, .wp = 63, .K = 512, .nc = 40 },
        .{ .L = 40, .wp = 0, .K = 48, .nc = 700, .holes = false },
        .{ .L = 17, .wp = 5, .K = 512, .nc = 9 },
        .{ .L = 40, .wp = 3, .K = 24, .nc = 30, .H = 16, .hd = 64, .window = 8 },
    };
    for (cases, 0..) |c, ci_| {
        const d = try attnCaseData(&sc, c, 0xa77 + ci_);
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.hd)));
        const truth = try sc_mod.hostF32(try attnCore(&cs, d.sink, d.q, d.keys, d.band, d.comp, d.topk, scale, .float32));
        const core = try sc_mod.hostF32(try attnCore(&sc, d.sink, d.q, d.keys, d.band, d.comp, d.topk, scale, .float32));
        const err_core = maxRelErr(core, truth);
        for ([_]bool{ false, true }) |nax| {
            if (nax and !kernels.attnNaxFits(c.H, c.hd)) continue;
            const fused = try sc_mod.hostF32(try kernels.attnFused(&sc, d.sink, d.q, d.keys, c.wp, c.window, d.comp, d.topk, scale, .float32, null, nax));
            const err_fused = maxRelErr(fused, truth);
            errdefer std.debug.print("case {d} nax {}: core {e}, fused {e}\n", .{ ci_, nax, err_core, err_fused });
            // Without NAX the composed core's GEMMs are true f32 and sit near the kernel's own accumulation noise.
            try testing.expect(err_fused <= err_core + NO_WORSE_F32_ULPS * 0x1p-23);
            try testing.expect(err_fused < 3e-5);
        }
    }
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

test "dsv41 packed picks: the fused kernel reading the picked rows packed gives the heads of the unpacked and gathered rows, byte for byte (release span shapes)" {
    try mlx.requireGpu();
    const gpu = mlx.gpuStream();
    if (!mlx.streamIsGpu(gpu)) return error.SkipZigTest;
    const cases = [_]AttnCase{
        .{ .L = 256, .wp = 127, .K = 512, .nc = 700 },
        .{ .L = 256, .wp = 127, .K = 512, .nc = 4096, .holes = false },
        .{ .L = 100, .wp = 63, .K = 512, .nc = 40 },
        .{ .L = 17, .wp = 5, .K = 512, .nc = 9 },
        .{ .L = 40, .wp = 3, .K = 24, .nc = 30, .H = 16, .hd = 64, .window = 8 },
    };
    for (cases, 0..) |c, ci_| {
        var sc = Scope.plain(testing.allocator, gpu);
        defer sc.deinit();
        const d = try attnCaseData(&sc, c, 0xb11 + ci_);
        var rows = try packedStore(&sc, d.comp);
        defer rows.deinit();
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.hd)));
        for ([_]bool{ false, true }) |nax| {
            if (nax and !kernels.attnNaxFits(c.H, c.hd)) continue;
            var heads: [2][]f32 = undefined;
            for (&heads, [_]bool{ false, true }) |*h, raw| {
                const picks = try packedPicks(&sc, &rows, d.topk, raw);
                try testing.expectEqual(raw, picks.store != null);
                h.* = try hostRows(&sc, try fusedHeads(&sc, d.sink, d.q, d.keys, c.wp, c.window, picks, scale, .bfloat16, null, nax));
            }
            defer for (heads) |h| testing.allocator.free(h);
            errdefer std.debug.print("case {d} nax {}\n", .{ ci_, nax });
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(heads[0]), std.mem.sliceAsBytes(heads[1]));
        }
    }
}

test "dsv41 fused attention: a row's heads are the same bits in one span and in any two the span is cut into, on both arms and with the picks packed (release span shapes)" {
    try mlx.requireGpu();
    const gpu = mlx.gpuStream();
    if (!mlx.streamIsGpu(gpu)) return error.SkipZigTest;
    const cases = [_]AttnCase{
        .{ .L = 256, .wp = 127, .K = 512, .nc = 700 },
        .{ .L = 200, .wp = 0, .K = 512, .nc = 4096, .holes = false },
        .{ .L = 100, .wp = 63, .K = 0, .nc = 0 },
        .{ .L = 80, .wp = 7, .K = 24, .nc = 30, .H = 16, .hd = 64, .window = 20 },
    };
    for (cases, 0..) |c, ci_| {
        var sc = Scope.plain(testing.allocator, gpu);
        defer sc.deinit();
        const d = try attnCaseData(&sc, c, 0xc17 + ci_);
        var store: ?Rows = if (c.K > 0) try packedStore(&sc, d.comp) else null;
        defer if (store) |*r| r.deinit();
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.hd)));
        for ([_]bool{ false, true }) |nax| {
            if (nax and !kernels.attnNaxFits(c.H, c.hd)) continue;
            for ([_]bool{ false, true }) |raw| {
                if (raw and store == null) continue;
                const whole_picks: Picks = if (store) |*r| try packedPicks(&sc, r, d.topk, raw) else .{};
                const whole = try hostRows(&sc, try fusedHeads(&sc, d.sink, d.q, d.keys, c.wp, c.window, whole_picks, scale, .bfloat16, null, nax));
                defer testing.allocator.free(whole);
                const per_row = c.H * c.hd;
                // Cuts at a row of a threadgroup's own, inside the window of the span's first row, and past it.
                for ([_]usize{ 1, c.window + 5, c.L - 1 }) |cut| {
                    if (cut == 0 or cut >= c.L) continue;
                    for ([_][2]usize{ .{ 0, cut }, .{ cut, c.L } }) |span| {
                        const a = span[0];
                        const b = span[1];
                        // The window rows a span keeps before its first row, as `attention` reads them off the ring.
                        const first_key = (c.wp + a) -| (c.window - 1);
                        const keys = try sc.slice(d.keys, 0, first_key, c.wp + b);
                        const topk = if (store != null) try sc.slice(d.topk, 0, a, b) else none;
                        const picks: Picks = if (store) |*r| try packedPicks(&sc, r, topk, raw) else .{};
                        const part = try hostRows(&sc, try fusedHeads(&sc, d.sink, try sc.slice(d.q, 0, a, b), keys, c.wp + a - first_key, c.window, picks, scale, .bfloat16, null, nax));
                        defer testing.allocator.free(part);
                        errdefer std.debug.print("case {d} nax {} raw {} rows {d}..{d}\n", .{ ci_, nax, raw, a, b });
                        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(whole[a * per_row .. b * per_row]), std.mem.sliceAsBytes(part));
                    }
                }
            }
        }
    }
}

fn hostBytes(sc: *Scope, a: A) ![]const u8 {
    const b = try sc.contiguous(try sc.view(a, .uint8));
    try mlx.check(mlx.mlx_array_eval(b));
    return mlx.mlx_array_data_uint8(b).?[0..mlx.mlx_array_size(b)];
}

test "dsv41 packed picks: one kernel gives the rows and ids of the op chain byte for byte (clamped and masked ids, both FP4 stores, release magnitudes)" {
    try mlx.requireGpu();
    const gpu = mlx.gpuStream();
    if (!mlx.streamIsGpu(gpu)) return error.SkipZigTest;
    const cases = [_]struct { L: usize, K: usize, nc: usize, w: usize, mode: qat_mod.Qat, group: usize, dt: mlx.mlx_dtype, holes: bool }{
        .{ .L = 1, .K = 512, .nc = 700, .w = 512, .mode = .fp4_e4m3, .group = 16, .dt = .bfloat16, .holes = true },
        .{ .L = 1, .K = 512, .nc = 1024, .w = 512, .mode = .fp4_e4m3, .group = 16, .dt = .bfloat16, .holes = false },
        .{ .L = 1, .K = 512, .nc = 9, .w = 512, .mode = .fp4_e4m3, .group = 16, .dt = .bfloat16, .holes = true },
        .{ .L = 3, .K = 512, .nc = 300, .w = 512, .mode = .fp4_e4m3, .group = 16, .dt = .bfloat16, .holes = true },
        .{ .L = 16, .K = 512, .nc = 1000, .w = 512, .mode = .fp4_e4m3, .group = 16, .dt = .bfloat16, .holes = true },
        .{ .L = 2, .K = 24, .nc = 30, .w = 128, .mode = .fp4_ue8m0, .group = 32, .dt = .bfloat16, .holes = true },
        .{ .L = 1, .K = 64, .nc = 40, .w = 128, .mode = .fp4_ue8m0, .group = 32, .dt = .float32, .holes = true },
        .{ .L = 5, .K = 7, .nc = 3, .w = 64, .mode = .fp4_e4m3, .group = 16, .dt = .float32, .holes = true },
    };
    for (cases, 0..) |c, ci_| {
        var sc = Scope.plain(testing.allocator, gpu);
        defer sc.deinit();
        var prng = std.Random.DefaultPrng.init(0x9a1 + ci_);
        const rnd = prng.random();
        const host = try testing.allocator.alloc(f32, c.nc * c.w);
        defer testing.allocator.free(host);
        for (host, 0..) |*v, i| {
            // Row magnitudes over many decades, so every scale byte is met; a zero row, and the grid's exact values.
            const row = i / c.w;
            const mag = std.math.pow(f32, 2, @as(f32, @floatFromInt(@as(i32, @intCast(row % 28)) - 18)));
            v.* = if (row % 11 == 4) 0 else rnd.floatNorm(f32) * mag;
        }
        const comp = try sc.astype(try sc.floats(host, &.{ ci(c.nc), ci(c.w) }), c.dt);
        var rows = Rows{ .width = @intCast(c.w), .dtype = c.dt, .pack = .{ .mode = c.mode, .group = c.group } };
        defer rows.deinit();
        const x = try qat_mod.qat(&sc, comp, c.mode, c.group);
        try rows.append(&sc, try sc.slice(x, 0, 0, c.nc / 2));
        try rows.append(&sc, try sc.slice(x, 0, c.nc / 2, c.nc));
        const ids = try testing.allocator.alloc(i32, c.L * c.K);
        defer testing.allocator.free(ids);
        for (ids, 0..) |*v, i| {
            const hole = c.holes and (i / c.K % 4 == 1 or rnd.uintLessThan(u32, 7) == 0);
            v.* = if (hole) -1 else @intCast(rnd.uintLessThan(u32, @intCast(c.nc)));
        }
        if (c.holes) ids[0] = -1;
        ids[ids.len - 1] = @intCast(c.nc - 1);
        const topk = try sc.ints(ids, &.{ ci(c.L), ci(c.K) });
        const want = try packedPicksOps(&sc, &rows, topk);
        const got = try qat_mod.unpackPicks(&sc, rows.buf.array, rows.sbuf.array, topk, c.mode, c.group, c.dt);
        const wr = try hostBytes(&sc, want.comp_rows);
        const gr = try hostBytes(&sc, got.rows);
        const wi = try hostBytes(&sc, want.topk);
        const gi = try hostBytes(&sc, got.ids);
        errdefer std.debug.print("case {d}\n", .{ci_});
        try testing.expectEqualSlices(u8, wr, gr);
        try testing.expectEqualSlices(u8, wi, gi);
    }
}

test "dsv41 attention epilogue: the kernel's store gives attnOut's rotated, fp8-rounded, grouped heads of the op chain, byte for byte (release span shapes, both row sources)" {
    try mlx.requireGpu();
    const gpu = mlx.gpuStream();
    if (!mlx.streamIsGpu(gpu)) return error.SkipZigTest;
    const cases = [_]struct { c: AttnCase, pos0: usize, qat: bool }{
        .{ .c = .{ .L = 256, .wp = 127, .K = 512, .nc = 700 }, .pos0 = 30720, .qat = true },
        .{ .c = .{ .L = 256, .wp = 127, .K = 512, .nc = 4096, .holes = false }, .pos0 = 0, .qat = true },
        .{ .c = .{ .L = 128, .wp = 127, .K = 0, .nc = 0 }, .pos0 = 1048000, .qat = true },
        .{ .c = .{ .L = 100, .wp = 63, .K = 512, .nc = 40 }, .pos0 = 777, .qat = false },
        .{ .c = .{ .L = 17, .wp = 5, .K = 512, .nc = 9 }, .pos0 = 5, .qat = true },
    };
    const og = 8;
    var f: [32]f32 = undefined;
    qat_mod.invFreqs(&f, 64, 65536, 160000, 16, 32, 1);
    for (cases, 0..) |t, ci_| {
        const c = t.c;
        var sc = Scope.plain(testing.allocator, gpu);
        defer sc.deinit();
        const d = try attnCaseData(&sc, c, 0xe91 + ci_);
        var rows = try packedStore(&sc, if (c.K > 0) d.comp else try sc.zeros(&.{ 2, 512 }, .bfloat16));
        defer rows.deinit();
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.hd)));
        const freqs = try sc.floats(&f, &.{32});
        const pos = try posArray(&sc, t.pos0, c.L, 1);
        const epi: kernels.Epilogue = .{ .freqs = freqs, .rd = 64, .pos0 = t.pos0, .qat = t.qat, .og = og };
        for ([_]bool{ false, true }) |nax| {
            if (nax and !kernels.attnNaxFits(c.H, c.hd)) continue;
            for ([_]bool{ false, true }) |raw| {
                if (raw and c.K == 0) continue;
                const picks: Picks = if (c.K > 0) try packedPicks(&sc, &rows, d.topk, raw) else .{};
                const heads = try fusedHeads(&sc, d.sink, d.q, d.keys, c.wp, c.window, picks, scale, .bfloat16, null, nax);
                const rot = try kernels.ropeTail(&sc, heads, freqs, pos, 64, true, .none, null);
                const gin = c.H * c.hd / og;
                const grouped = try sc.reshape(rot, &.{ ci(c.L), og, ci(gin) });
                const rounded = if (t.qat) try qat_mod.qat(&sc, grouped, .fp8_ue8m0, 32) else grouped;
                const want = try hostRows(&sc, try sc.contiguous(try sc.transpose(rounded, &.{ 1, 0, 2 })));
                defer testing.allocator.free(want);
                const got = try hostRows(&sc, try fusedHeads(&sc, d.sink, d.q, d.keys, c.wp, c.window, picks, scale, .bfloat16, epi, nax));
                defer testing.allocator.free(got);
                errdefer std.debug.print("case {d} raw {} nax {}\n", .{ ci_, raw, nax });
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
                // The comparison sees a rotation by the wrong position.
                if (ci_ == 0 and !nax and !raw) {
                    var off = epi;
                    off.pos0 += 1;
                    const bad = try hostRows(&sc, try fusedHeads(&sc, d.sink, d.q, d.keys, c.wp, c.window, picks, scale, .bfloat16, off, nax));
                    defer testing.allocator.free(bad);
                    try testing.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(bad)));
                }
            }
        }
    }
}

test "dsv41 attention NAX trial: the release head shape passes it, and a trial outside its bar declines the arm so the SIMD kernel serves" {
    try mlx.requireGpu();
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !kernels.attnNaxFits(64, 512)) return error.SkipZigTest;
    try testing.expect(try arm_trial.run(mlx.gpuStream(), kernels.attnNaxTrial, .{ testing.allocator, mlx.gpuStream(), 64, 512, 64, 8, kernels.attn_nax_bar }));
    try testing.expect(!try arm_trial.run(mlx.gpuStream(), kernels.attnNaxTrial, .{ testing.allocator, mlx.gpuStream(), 64, 512, 64, 8, 0 }));
    // a head shape the kernel does not serve is declined without a launch
    try testing.expect(!try arm_trial.run(mlx.gpuStream(), kernels.attnNaxTrial, .{ testing.allocator, mlx.gpuStream(), 8, 512, 64, 8, kernels.attn_nax_bar }));

    const dir = try epiFixtureDir();
    const m = try tinyModel(dir, .{ .act = .bfloat16, .qat = true }, mlx.gpuStream());
    defer m.deinit();
    try testing.expect(m.attn_nax);
    try setAttnNax(m, 0);
    try testing.expect(!m.attn_nax);
    // a declined arm stays declined
    try setAttnNax(m, kernels.attn_nax_bar);
    try testing.expect(!m.attn_nax);
}

test "dsv41 hc mix NAX arm: a load keeps it where the stream fits and its trial passes, and a trial outside its bar leaves the ALU kernel serving" {
    try mlx.requireGpu();
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !kernels.hcMixNaxFits(4, 5120, 24)) return error.SkipZigTest;
    const dir = try epiFixtureDir();
    const m = try tinyModel(dir, .{ .act = .bfloat16, .qat = true }, mlx.gpuStream());
    defer m.deinit();
    const c = &m.cfg;
    try setHcMixNax(m, kernels.hc_mix_nax_bar);
    try testing.expectEqual(kernels.hcMixNaxFits(c.hc_mult, c.dim, (2 + c.hc_mult) * c.hc_mult), m.hc_mix_nax);
    m.hc_mix_nax = true;
    try setHcMixNax(m, 0);
    try testing.expect(!m.hc_mix_nax);
    // a declined arm stays declined
    try setHcMixNax(m, kernels.hc_mix_nax_bar);
    try testing.expect(!m.hc_mix_nax);
}

test "dsv41 NAX trials on the engine's stream: the release shapes pass with nothing asked of MLX, and a trial that cannot run is an error, never a declined arm" {
    try mlx.requireGpu();
    if (!mlx.engine.matrixUnits() or !kernels.attnNaxFits(64, 512) or !kernels.indexNaxFits(.fp4_ue8m0, 32, 32, 128)) return error.SkipZigTest;
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    const s = mlx.engine.stream();
    // As a load that is the engine's runs them.
    mlx.engine.hold();
    defer @import("../arch/handle.zig").engineHoldEnd();
    const calls = mlx.engine.mlxCalls();
    try testing.expect(try kernels.attnNaxTrial(testing.allocator, s, 64, 512, 64, 8, kernels.attn_nax_bar));
    try testing.expect(!try kernels.attnNaxTrial(testing.allocator, s, 64, 512, 64, 8, 0));
    try testing.expect(try kernels.indexNaxTrials(testing.allocator, s));
    try testing.expect(try kernels.hcMixNaxTrial(testing.allocator, s, 4, 5120, kernels.hc_mix_nax_bar));
    try testing.expect(!try kernels.hcMixNaxTrial(testing.allocator, s, 4, 5120, 0));
    try testing.expectEqual(calls, mlx.engine.mlxCalls());

    // A trial that meets an MLX stream there: the refusal comes back, the arm is not declined.
    const had = mlx.errorPending();
    try testing.expectError(error.MlxError, kernels.attnNaxTrial(testing.allocator, mlx.gpuStream(), 64, 512, 64, 8, kernels.attn_nax_bar));
    mlx.dropLatchedErrorUnless(had);
}

test "dsv41 index NAX trial: the release shape passes it, and a model whose index heads the kernel does not serve keeps the scalar kernel" {
    try mlx.requireGpu();
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !kernels.indexNaxFits(.fp4_ue8m0, 32, 32, 128)) return error.SkipZigTest;
    try testing.expect(try arm_trial.run(mlx.gpuStream(), kernels.indexNaxTrials, .{ testing.allocator, mlx.gpuStream() }));
    const m = try tinyModel(try epiFixtureDir(), .{ .act = .bfloat16, .qat = true }, mlx.gpuStream());
    defer m.deinit();
    try testing.expect(m.index_nax);
    try setIndexNax(m);
    try testing.expect(!m.index_nax);
}

fn epiFixtureDir() ![]const u8 {
    return std.mem.span(std.c.getenv("DSV41_EPI_TINY") orelse return error.SkipZigTest);
}

test "dsv41 attention epilogue: a prefill on the kernel's store gives the op chain's logits and state, byte for byte (DSV41_EPI_TINY)" {
    try mlx.requireGpu();
    const dir = try epiFixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    for ([_]bool{ true, false }) |qat| {
        const m = try tinyModel(dir, .{ .act = .bfloat16, .qat = qat }, s);
        defer m.deinit();
        try testing.expect(kernels.attnEpilogueFits(m.cfg.heads, m.cfg.head_dim, m.cfg.o_groups));
        for ([_]bool{ false, true }) |nax| {
            if (nax and !kernels.attnNaxFits(m.cfg.heads, m.cfg.head_dim)) continue;
            m.attn_nax = nax;
            var runs: [2]Run = .{ .{}, .{} };
            defer for (&runs) |*r| r.deinit();
            for ([_]bool{ false, true }, &runs) |epi, *r| {
                m.attn_epilogue = epi;
                resetState(m);
                // wider than a verify block, so every chunk is a wide span; the second starts past the first's window
                try r.take(&sc, try extendSpan(m, ids[0..20], .all, 16));
                try r.take(&sc, try extendSpan(m, ids[20..TINY_S], .all, 16));
                r.slots = try testing.allocator.alloc(Slot, slotCount(m));
                @memset(r.slots, nil_slot);
                try captureState(m, r.slots);
            }
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(runs[0].rows.items), std.mem.sliceAsBytes(runs[1].rows.items));
            try expectSlotsBits(&sc, runs[0].slots, runs[1].slots);
        }
    }
}

const StreamCase = struct { L: usize, nb: usize, r: usize, tile: usize, distinct: usize, masked: bool = false };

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

fn expectSameInts(want: A, got: A) !void {
    const w = try sc_mod.hostI32(want);
    const g = try sc_mod.hostI32(got);
    try testing.expectEqualSlices(i32, w, g);
}

test "dsv41 index stream: the streamed top-k is the whole scores' top-k, order and ties included, and its block maxima the candidate mask's (release shapes)" {
    try mlx.requireGpu();
    const gpu = mlx.gpuStream();
    if (!mlx.streamIsGpu(gpu)) return error.SkipZigTest;
    var sc = Scope.plain(testing.allocator, gpu);
    defer sc.deinit();
    var fake: Model = undefined;
    fake.fused = true;
    fake.trace = null;
    const IH = 32;
    const IHD = 128;
    const cases = [_]StreamCase{
        .{ .L = 128, .nb = 24576, .r = 2, .tile = 4096, .distinct = 700, .masked = true },
        .{ .L = 64, .nb = 24576, .r = 1, .tile = 4096, .distinct = 997, .masked = true },
        .{ .L = 40, .nb = 300, .r = 1, .tile = 64, .distinct = 37 },
        .{ .L = 17, .nb = 8200, .r = 2, .tile = 4096, .distinct = 8200 },
    };
    for (cases, 0..) |c, ci_| {
        var rows = try streamKeys(&sc, c.nb, c.distinct, 0x1d0 + ci_);
        defer rows.deinit();
        const p0 = c.nb * c.r - c.L;
        const q = try sc.astype(try sc_mod_randn(&sc, &.{ ci(c.L), IH, IHD }, 0x2d0 + ci_), .float32);
        const w = try sc.astype(try sc_mod_randn(&sc, &.{ ci(c.L), IH }, 0x3d0 + ci_), .bfloat16);
        const wscale: f32 = 1.0 / @sqrt(@as(f32, IHD)) / @sqrt(@as(f32, IH));
        const k = @min(512, c.nb);
        var lens_h: [256]i32 = undefined;
        for (lens_h[0..c.L], 0..) |*v, i| v.* = @intCast((p0 + i + 1) / c.r);
        const lens = try sc.ints(lens_h[0..c.L], &.{ ci(c.L), 1 });
        const keys = try rows.rows(&sc, c.nb);
        const scores = try kernels.indexScoresTile(&sc, try sc.astype(q, .bfloat16), keys, w, wscale, p0, c.r, 0);

        const got = try indexStream(&sc, &rows, c.nb, q, w, wscale, p0, c.r, k, c.tile, none, 8, if (c.masked) 2048 else 0, lens);
        try expectSameInts(try kernels.topkIndices(&sc, scores, k), got.idx);
        if (!c.masked) continue;

        const want_mask = try candidateBlocks(&sc, &fake, 0, scores, lens, 8, 2048);
        try testing.expect(want_mask.ctx != null);
        try expectSameInts(try sc.astype(want_mask, .int32), try sc.astype(got.cand, .int32));

        var o = mlx.mlx_array_new();
        const rep = try sc.res(mlx.mlx_repeat_axis(&o, want_mask, 8, -1, sc.s), &o);
        const held = try sc.where(try sc.slice(rep, -1, 0, c.nb), scores, try sc.f(-std.math.inf(f32)));
        const masked = try indexStream(&sc, &rows, c.nb, q, w, wscale, p0, c.r, k, c.tile, want_mask, 8, 0, lens);
        try expectSameInts(try kernels.topkIndices(&sc, held, k), masked.idx);
    }
}

// A later index source's picks over the candidate blocks' keys alone are the masked whole scan's, ties included (the
// keys repeat every 4096, so scores tie across blocks).
test "dsv41 indexer: a row's head weights are the same bytes alone and beside other rows at decode width" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const K = 5120;
    const H = 32;
    var differing: usize = 0;
    for (0..3) |trial| {
        var ts = sc.child();
        defer ts.deinit();
        const lin: Lin = .{ .w = try ts.astype(try kernels.randn(&ts, &.{ H, K }, .float32, 300 + trial, 0.04), .bfloat16) };
        const x = try ts.astype(try kernels.randn(&ts, &.{ ci(NARROW_ROWS), K }, .float32, 400 + trial, 2.0), .bfloat16);
        const together = try sc_mod.hostF32(try ts.astype(try indexWeights(&ts, true, &lin, x), .float32));
        for (0..NARROW_ROWS) |r| {
            const alone = try sc_mod.hostF32(try ts.astype(try indexWeights(&ts, true, &lin, try ts.slice(x, 0, r, r + 1)), .float32));
            for (alone, together[r * H ..][0..H]) |a, b| differing += @intFromBool(a != b);
        }
    }
    try testing.expectEqual(@as(usize, 0), differing);
}

test "dsv41 index decode: scoring the candidate blocks' keys picks what the masked whole scan picks" {
    const gpu = mlx.gpuStream();
    if (!mlx.streamIsGpu(gpu)) return error.SkipZigTest;
    var sc = Scope.plain(testing.allocator, gpu);
    defer sc.deinit();
    var fake: Model = undefined;
    fake.fused = true;
    fake.trace = null;
    const nb: usize = 24576;
    var rows = try streamKeys(&sc, nb, 4096, 0x4d0);
    defer rows.deinit();
    const pk = rows.pack.?;
    const codes = try sc.slice(rows.buf.array, 0, 0, nb);
    const scl = try sc.slice(rows.sbuf.array, 0, 0, nb);
    for ([_]usize{ 1, 4, 16 }) |L| {
        const q = try sc.astype(try sc_mod_randn(&sc, &.{ ci(L), 32, 128 }, 0x5d0 + L), .float32);
        const w = try sc.astype(try sc_mod_randn(&sc, &.{ ci(L), 32 }, 0x6d0), .bfloat16);
        const lens_h = try testing.allocator.alloc(i32, L);
        defer testing.allocator.free(lens_h);
        for (lens_h, 0..) |*v, i| v.* = @intCast(nb - L + i + 1);
        const lens = try sc.ints(lens_h, &.{ ci(L), 1 });
        const scores = try kernels.indexScoresPacked(&sc, q, codes, scl, w, 0.01, nb - L, 1, pk.mode, pk.group);
        const mask = try candidateBlocks(&sc, &fake, 0, scores, lens, 8, 2048);
        const ids = try candidateBlockIds(&sc, &fake, 0, scores, lens, 8, 2048);
        var o = mlx.mlx_array_new();
        const rep = try sc.res(mlx.mlx_repeat_axis(&o, mask, 8, -1, sc.s), &o);
        const masked = try sc.where(try sc.slice(rep, -1, 0, nb), scores, try sc.f(-std.math.inf(f32)));
        const want = try sc.where(try sc.lt(try topkRows(&sc, &fake, masked, 512), lens), try topkRows(&sc, &fake, masked, 512), try sc.i(-1));
        const gathered = try kernels.indexScoresGather(&sc, q, codes, scl, w, 0.01, nb - L, 1, pk.mode, pk.group, ids, 8);
        const keys = try kernels.candidateKeys(&sc, try topkRows(&sc, &fake, gathered, 512), ids, 8);
        const got = try sc.where(try sc.lt(keys, lens), keys, try sc.i(-1));
        try expectSameInts(want, got);
    }
}

/// The ids `--drop-expert` leaves out of layer `li` in the router tests: three per layer, one from each of the tiny
/// fixture's rate groups (ids 0..2, 3..5, 6..7), so no group empties.
pub fn testDropIds(li: usize) [3]u16 {
    return .{ @intCast(li % 3), @intCast(3 + (li + 1) % 3), @intCast(6 + li % 2) };
}

pub fn testDrop(layers: usize) !expert_usage.Drop {
    var ids: [64][3]u16 = undefined;
    var rows: [64][]const u16 = undefined;
    for (0..layers) |li| {
        ids[li] = testDropIds(li);
        rows[li] = &ids[li];
    }
    return expert_usage.fixedDrop(testing.allocator, 0, rows[0..layers]);
}

/// Every row of `h` through layer `li`'s router on `cut` (experts dropped) against `full`'s normal path: the picks are
/// the top-k of the kept experts, none dropped, and the weights are the normal path's on those picks.
fn expectMaskedRoute(sc: *Scope, full: *Model, cut: *Model, d: *const expert_usage.Drop, li: usize, h: A, exact: bool) !void {
    const c = &full.cfg;
    const k = c.top_k;
    const rows: usize = @intCast(dim(h, 0));
    const r = try router(sc, cut, li, h, none, null, false);
    const idx = try sc_mod.hostI32(try sc.astype(r.idx, .int32));
    const wts = try sc_mod.hostF32(r.wts);

    // Bit for bit against the router's own tiled product; the fused kernel against a plain product, within its rounding.
    const logits = if (exact)
        try gateLogitsWide(sc, h, full.layers[li].gate_w)
    else
        try sc.matmul(try sc.astype(h, .float32), try sc.t2(try sc.astype(full.layers[li].gate_w, .float32)));
    const scores = try sc.op1(mlx.mlx_sqrt, try sc.op2(mlx.mlx_logaddexp, logits, try sc.f(0)));
    const sel = try sc_mod.hostF32(try sc.add(scores, full.layers[li].gate_bias));
    for (0..rows) |row| {
        var want: [8]bool = @splat(false);
        const best = sel[row * c.experts ..][0..8];
        for (0..k) |_| {
            var at: ?usize = null;
            for (0..c.experts) |e| {
                if (d.isDropped(li, e) or want[e]) continue;
                if (at == null or best[e] > best[at.?]) at = e;
            }
            want[at.?] = true;
        }
        var got: [8]bool = @splat(false);
        for (idx[row * k ..][0..k]) |e| {
            try testing.expect(!d.isDropped(li, @intCast(e)));
            got[@intCast(e)] = true;
        }
        try testing.expectEqualSlices(bool, &want, &got);
    }
    // The normal path's weights for these picks: sqrt-softplus score, normalized over the picks, times the scale.
    var w = try sc.takeAlong(scores, r.idx, -1);
    if (c.norm_topk and k > 1) w = try sc.div(w, try sc.add(try sc.sum(w, -1, true), try sc.f(1e-20)));
    const ref = try sc_mod.hostF32(try sc.mul(w, try sc.f(c.route_scale)));
    for (ref, wts) |a, b| {
        if (exact) try testing.expectEqual(a, b) else try testing.expectApproxEqRel(a, b, 1e-5);
    }
}

fn routerRows(sc: *Scope, dim_: usize, rows: usize, seed: u64) !A {
    const data = try testing.allocator.alloc(f32, rows * dim_);
    defer testing.allocator.free(data);
    var prng = std.Random.DefaultPrng.init(seed);
    for (data) |*v| v.* = prng.random().floatNorm(f32);
    return sc.floats(data, &.{ ci(rows), ci(dim_) });
}

test "dsv41 router: a bf16 router stays bf16 once loaded (DSV41_TINY)" {
    try mlx.requireGpu();
    const m = try tinyModel(try fixtureDir(), .{ .act = .float32, .experts = false, .dspark = true }, mlx.gpuStream());
    defer m.deinit();
    for (m.layers) |ly| try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(ly.gate_w));
}

test "dsv41 drop: the router with experts masked picks the top-k of the kept experts and weights them as the normal path, bit for bit on the CPU stream (DSV41_TINY)" {
    const dir = try fixtureDir();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const full = try tinyModel(dir, .{ .act = .float32, .experts = false }, s);
    defer full.deinit();
    var d = try testDrop(full.cfg.layers);
    defer d.deinit();
    const cut = try tinyModel(dir, .{ .act = .float32, .experts = false, .drop = &d }, s);
    defer cut.deinit();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const h = try routerRows(&sc, full.cfg.dim, 24, 0xd20b);
    for (0..full.cfg.layers) |li| try expectMaskedRoute(&sc, full, cut, &d, li, h, true);
}

test "dsv41 drop: the fused router kernel masks the same experts and weights the picks within the kernel's rounding (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    const s = mlx.gpuStream();
    const full = try tinyModel(dir, .{ .act = .float32, .experts = false }, s);
    defer full.deinit();
    var d = try testDrop(full.cfg.layers);
    defer d.deinit();
    const cut = try tinyModel(dir, .{ .act = .float32, .experts = false, .drop = &d }, s);
    defer cut.deinit();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    // One row is the GEMV width, more is the matmul one.
    for ([_]usize{ 1, 24 }) |rows| {
        const h = try routerRows(&sc, full.cfg.dim, rows, 0xd20c + rows);
        for (0..full.cfg.layers) |li| try expectMaskedRoute(&sc, full, cut, &d, li, h, false);
    }
}

test "dsv41 drop: the backbone routers mask their dropped experts and a DSpark stage's router masks none (DSV41_TINY)" {
    const dir = try fixtureDir();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var d = try testDrop(8);
    defer d.deinit();
    const m = try tinyModel(dir, .{ .act = .float32, .experts = false, .dspark = true, .drop = &d }, s);
    defer m.deinit();
    try testing.expectEqual(@as(usize, 8), m.cfg.layers);
    for (m.layers, 0..) |*ly, li| {
        const bias = try sc_mod.hostF32(ly.gate_bias);
        for (bias, 0..) |v, e| {
            const masked = li < m.cfg.layers and d.isDropped(li, e);
            try testing.expectEqual(masked, v == -std.math.inf(f32));
            try testing.expect(masked or std.math.isFinite(v));
        }
    }
    try testing.expect(m.layers.len > m.cfg.layers);
}

// ── image input ──

/// A tiny model on the CPU stream whose layers all carry an image routing bias far from the text one, and the
/// token id its image spans use.
fn visionTinyModel(dir: []const u8, s: S) !struct { m: *Model, image_id: u32 } {
    const m = try tinyModel(dir, .{ .act = .float32, .qat = false }, s);
    errdefer m.deinit();
    const image_id: u32 = m.cfg.vocab - 1;
    m.cfg.image_token_id = image_id;
    for (m.layers[0..m.cfg.layers]) |*ly| {
        const bias = try sc_mod.hostF32(ly.gate_bias);
        const shifted = try testing.allocator.alloc(f32, bias.len);
        defer testing.allocator.free(shifted);
        for (bias, shifted, 0..) |b, *o, e| o.* = b + (if (e % 2 == 0) @as(f32, 6) else -6);
        ly.gate_bias_vl = try m.own(mlx.mlx_array_new_data(shifted.ptr, &[_]c_int{ 1, ci(bias.len) }, 2, .float32));
    }
    return .{ .m = m, .image_id = image_id };
}

test "dsv41 vision: the span rows replace the embeddings, and the logits are the same however the prompt is chunked (DSV41_TINY)" {
    const dir = try fixtureDir();
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, cpu);
    defer sc.deinit();
    const base = try tokens(&sc, &fx);
    defer testing.allocator.free(base);
    exact_matmul = true;
    defer exact_matmul = false;
    const t = try visionTinyModel(dir, cpu);
    defer t.m.deinit();
    const m = t.m;
    const ids = try testing.allocator.dupe(u32, base[0..TINY_S]);
    defer testing.allocator.free(ids);
    for (ids[5..15]) |*id| id.* = t.image_id; // ten image rows, split by every chunk cut below
    const rows = try routerRows(&sc, m.cfg.dim, 10, 0x1a6e);

    const whole = try extendVision(m, ids, .last, 64, .{ .rows = rows, .offset = 0 });
    defer _ = mlx.mlx_array_free(whole);
    const want = try hostRows(&sc, whole);
    defer testing.allocator.free(want);

    resetState(m);
    var got: []f32 = &.{};
    defer testing.allocator.free(got);
    var at: usize = 0;
    var consumed: usize = 0;
    for ([_]usize{ 8, 16, 40 }) |end| {
        const chunk = ids[at..end];
        const logits = try extendVision(m, chunk, .last, 5, .{ .rows = rows, .offset = consumed });
        defer _ = mlx.mlx_array_free(logits);
        consumed += imageRows(m, chunk);
        testing.allocator.free(got);
        got = try hostRows(&sc, logits);
        at = end;
    }
    try testing.expectEqual(@as(usize, 10), consumed);
    try compare("image prompt in chunks", got, want, 2e-3);

    // The rows are what the trunk reads: other rows, other logits.
    resetState(m);
    const other = try extendVision(m, ids, .last, 64, .{ .rows = try routerRows(&sc, m.cfg.dim, 10, 0x2b7f), .offset = 0 });
    defer _ = mlx.mlx_array_free(other);
    const moved = try hostRows(&sc, other);
    defer testing.allocator.free(moved);
    var worst: f32 = 0;
    for (moved, want) |a, b| worst = @max(worst, @abs(a - b));
    try testing.expect(worst > 1e-3);
}

test "dsv41 vision: an image id with no row behind it is a plain token, in a request without images as after the last row of one with them (DSV41_TINY)" {
    const dir = try fixtureDir();
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var sc = Scope.plain(testing.allocator, cpu);
    defer sc.deinit();
    const t = try visionTinyModel(dir, cpu);
    defer t.m.deinit();
    const ids = [_]u32{ 3, t.image_id, t.image_id, 4, 5 };
    const spent: VisionRows = .{ .rows = try routerRows(&sc, t.m.cfg.dim, 2, 7), .offset = 2 };
    var logits: [3][]f32 = undefined;
    var made: usize = 0;
    defer for (logits[0..made]) |l| testing.allocator.free(l);
    // The whole prompt without images, the same with a request's rows already taken, and the id fed alone as a
    // token the model emitted.
    for ([_]?VisionRows{ null, spent, null }, 0..) |vision, which| {
        resetState(t.m);
        var last: A = none;
        defer _ = mlx.mlx_array_free(last);
        if (which == 2) {
            for (ids) |id| {
                _ = mlx.mlx_array_free(last);
                last = try extendVision(t.m, &.{id}, .last, 64, vision);
            }
        } else last = try extendVision(t.m, &ids, .last, 64, vision);
        logits[which] = try hostRows(&sc, last);
        made += 1;
    }
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(logits[0]), std.mem.sliceAsBytes(logits[1]));
    try compare("an image id fed alone", logits[2], logits[0], 2e-3);
    // Its Engram id stays the dead one, as a restored prefix rebuilds it from the ids alone.
    try testing.expectEqual(@as(usize, 2), std.mem.count(u32, (try ensureState(t.m)).hist.items, &.{engram.Hash.DEAD}));
}

test "dsv41 vision: a pack without the image bias, or a span longer than its rows, is refused by name (DSV41_TINY)" {
    const dir = try fixtureDir();
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var sc = Scope.plain(testing.allocator, cpu);
    defer sc.deinit();
    const t = try visionTinyModel(dir, cpu);
    defer t.m.deinit();
    const ids = [_]u32{ 3, t.image_id, t.image_id, 4 };
    const bias = t.m.layers[2].gate_bias_vl;
    t.m.layers[2].gate_bias_vl = none;
    const rows = try routerRows(&sc, t.m.cfg.dim, 2, 7);
    try testing.expectError(error.Dsv41VisionBiasMissing, extendVision(t.m, &ids, .last, 64, .{ .rows = rows, .offset = 0 }));
    t.m.layers[2].gate_bias_vl = bias;
    resetState(t.m);
    try testing.expectError(error.Dsv41VisionRowsShort, extendVision(t.m, &ids, .last, 64, .{ .rows = rows, .offset = 1 }));
}

test "dsv41 vision: an image row picks its experts by the image bias, a text row by the text one (DSV41_TINY)" {
    const dir = try fixtureDir();
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var sc = Scope.plain(testing.allocator, cpu);
    defer sc.deinit();
    const t = try visionTinyModel(dir, cpu);
    defer t.m.deinit();
    const m = t.m;
    const n = 6;
    const h = try routerRows(&sc, m.cfg.dim, n, 0x51de);
    const flags = [n]bool{ true, false, true, false, false, true };
    const img = try sc.keep(mlx.mlx_array_new_data(&flags, &[_]c_int{n}, 1, .bool_));
    var moved = false;
    for (0..m.cfg.layers) |li| {
        const ly = &m.layers[li];
        const k = ly.top_k;
        const text = try router(&sc, m, li, h, none, null, false);
        const mixed = try router(&sc, m, li, h, img, null, false);
        const saved = ly.gate_bias;
        ly.gate_bias = ly.gate_bias_vl;
        const vl = try router(&sc, m, li, h, none, null, false);
        ly.gate_bias = saved;
        const mixed_idx = try sc_mod.hostI32(try sc.astype(mixed.idx, .int32));
        const text_idx = try sc_mod.hostI32(try sc.astype(text.idx, .int32));
        const vl_idx = try sc_mod.hostI32(try sc.astype(vl.idx, .int32));
        const mixed_wts = try sc_mod.hostF32(mixed.wts);
        const text_wts = try sc_mod.hostF32(text.wts);
        for (flags, 0..) |is_img, row| {
            const want = if (is_img) vl_idx else text_idx;
            try testing.expectEqualSlices(i32, want[row * k ..][0..k], mixed_idx[row * k ..][0..k]);
            if (!is_img) try testing.expectEqualSlices(f32, text_wts[row * k ..][0..k], mixed_wts[row * k ..][0..k]);
            if (is_img and !std.mem.eql(i32, vl_idx[row * k ..][0..k], text_idx[row * k ..][0..k])) moved = true;
        }
    }
    try testing.expect(moved);
}

test "dsv41 vision: the Engram write leaves an image row's stream untouched (DSV41_TINY)" {
    const dir = try fixtureDir();
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var sc = Scope.plain(testing.allocator, cpu);
    defer sc.deinit();
    const t = try visionTinyModel(dir, cpu);
    defer t.m.deinit();
    const m = t.m;
    const e = &m.engrams[0];
    const n = 5;
    const cols = m.cfg.engram.cols() * m.cfg.engram.head_dim;
    const x = try sc.reshape(try routerRows(&sc, m.cfg.hc_mult * m.cfg.dim, n, 0xe9), &.{ n, ci(m.cfg.hc_mult), ci(m.cfg.dim) });
    const rows = try routerRows(&sc, cols, n, 0xe10);
    const flags = [n]bool{ false, true, true, false, true };
    const img = try sc.keep(mlx.mlx_array_new_data(&flags, &[_]c_int{n}, 1, .bool_));
    const text = try sc_mod.hostF32(try engramWrite(&sc, m, e, x, rows, none));
    const mixed = try sc_mod.hostF32(try engramWrite(&sc, m, e, x, rows, img));
    const plain = try sc_mod.hostF32(x);
    const per = m.cfg.hc_mult * m.cfg.dim;
    for (flags, 0..) |is_img, row| {
        const want = if (is_img) plain else text;
        try testing.expectEqualSlices(f32, want[row * per ..][0..per], mixed[row * per ..][0..per]);
    }
    try testing.expect(!std.mem.eql(f32, text[0..per], plain[0..per]));
}

test "dsv41 vision: an image token takes no part in an n-gram, in the pass and in a restored history (DSV41_TINY)" {
    const dir = try fixtureDir();
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    const t = try visionTinyModel(dir, cpu);
    defer t.m.deinit();
    try testing.expectEqual(engram.Hash.DEAD, t.m.compressedId(t.image_id));
    try testing.expect(t.m.compressedId(t.image_id - 1) != engram.Hash.DEAD);
    try testing.expectEqual(@as(usize, 2), imageRows(t.m, &.{ 1, t.image_id, 2, t.image_id }));
}

test "dsv41 vision: the CED replay keeps the image mask of the rows it replays (DSV41_TINY)" {
    const dir = try fixtureDir();
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, cpu);
    defer sc.deinit();
    const base = try tokens(&sc, &fx);
    defer testing.allocator.free(base);
    const t = try visionTinyModel(dir, cpu);
    defer t.m.deinit();
    const m = t.m;
    const split = m.ced_split orelse return error.TestUnexpectedResult;
    const w: usize = m.cfg.window;
    const ids = try testing.allocator.dupe(u32, base[0..TINY_S]);
    defer testing.allocator.free(ids);
    try testing.expect(ids.len > w);
    // The span straddles the replay's first row: encoder rows and replayed rows both hold image positions.
    const first = ids.len - w - 3;
    for (ids[first .. first + 8]) |*id| id.* = t.image_id;
    const rows = try routerRows(&sc, m.cfg.dim, 8, 0xced1);
    const st = try ensureState(m);
    var pass = try beginPassWith(m, st, ids, st.n, 5, .{ .rows = rows, .offset = 0 });
    defer pass.deinit(testing.allocator);
    try testing.expectEqual(ids.len, dim(pass.img, 0));
    planCed(m, &pass, .last);
    try testing.expectEqual(@as(?usize, w), pass.tail);
    for (0..split + 1) |li| try passLayer(m, &pass, li);
    try testing.expectEqual(w, dim(pass.img, 0));
    const got = try sc_mod.hostI32(try sc.astype(pass.img, .int32));
    for (got, ids[ids.len - w ..]) |g, id| try testing.expectEqual(@as(i32, @intFromBool(id == t.image_id)), g);
    try testing.expect(std.mem.indexOfScalar(i32, got, 1) != null and std.mem.indexOfScalar(i32, got, 0) != null);
}

fn stqFixtureDir() ![]const u8 {
    return std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
}

test "dsv41 owned: every weight array of an STQ load with DSpark lies in a sushi-owned region (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqFixtureDir();
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    const min = model_mod.import_min_bytes;
    model_mod.import_min_bytes = 1;
    defer model_mod.import_min_bytes = min;
    const m = try tinyModel(dir, .{ .act = .bfloat16, .experts = false, .dspark = true }, cpu);
    defer m.deinit();
    // The rope tables and Engram's q.k product are built by MLX ops from a few KiB.
    var mlx_made: std.ArrayList(?*anyopaque) = .empty;
    defer mlx_made.deinit(testing.allocator);
    try mlx_made.appendSlice(testing.allocator, &.{ m.rope_plain.freqs.ctx, m.rope_yarn.freqs.ctx });
    for (m.engrams) |e| try mlx_made.append(testing.allocator, e.qk.ctx);
    var outside: usize = 0;
    for (m.owned.items) |a| {
        try mlx.check(mlx.mlx_array_eval(a));
        if (model_mod.ownsPointer(mlx.mlx_array_data_uint8(a))) continue;
        outside += 1;
        try testing.expect(std.mem.indexOfScalar(?*anyopaque, mlx_made.items, a.ctx) != null);
    }
    try testing.expectEqual(mlx_made.items.len, outside);
    for (m.dspark.?.stq) |rb| for (rb.storage()[0..9]) |a| try testing.expect(model_mod.ownsPointer(mlx.mlx_array_data_uint8(a)));
    try testing.expect(m.built.ragged > 0 and m.built.widened > 0 and m.built.stacks > 0);
    const audit = try memoryAudit(m);
    try testing.expectEqual(outside, audit.mlx_arrays);
}

test "dsv41 embed: a row gathered on the GPU is the dequantized stored row, for host and lazy ids" {
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    const rows: usize = 40;
    const words: usize = 8;
    const groups: usize = 2;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 }) |sdtype| {
        const esize: usize = if (sdtype == .float32) 4 else 2;
        var w: [rows * words]u32 = undefined;
        for (&w, 0..) |*x, i| x.* = @truncate((i *% 2654435761) >> 3);
        var sb: [2][rows * groups * 4]u8 = undefined;
        for (&sb, 0..) |*b, k| for (b[0 .. rows * groups * esize], 0..) |*byte, i| {
            byte.* = @truncate((i + k * 7) *% 2654435761 >> 7);
            // A scale or bias is a finite number of about 1 (the top byte of a little-endian float).
            if (i % esize == esize - 1) byte.* = 0x30 | (byte.* & 0x0f);
        };
        var sc = Scope.plain(testing.allocator, cpu);
        defer sc.deinit();
        const shape = [_]c_int{ rows, groups };
        const sa = try sc.keep(mlx.mlx_array_new_data(&sb[0], &shape, 2, sdtype));
        const ba = try sc.keep(mlx.mlx_array_new_data(&sb[1], &shape, 2, sdtype));
        const wa = try sc.keep(mlx.mlx_array_new_data(&w, &[_]c_int{ rows, words }, 2, .uint32));
        const resident: Embed = .{ .w = wa, .scales = try sc.astype(sa, .bfloat16), .biases = try sc.astype(ba, .bfloat16), .bits = 4, .group = 32 };
        try testing.expectEqual(rows, resident.vocab());
        var ids: [70]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = @intCast((i * 13 + i / 7) % rows);
        ids[0] = 0;
        ids[1] = rows - 1;
        ids[2] = 0;
        for ([_]usize{ 1, 3, ids.len }) |n| {
            var as_i32: [70]i32 = undefined;
            for (ids[0..n], as_i32[0..n]) |id, *o| o.* = @intCast(id);
            const id_arr = try sc.ints(as_i32[0..n], &.{@intCast(n)});
            // What a row read from the shard went through: its stored bytes as arrays of their own, cast, dequantized.
            var rw: [70 * words]u32 = undefined;
            var rs: [2][70 * groups * 4]u8 = undefined;
            for (ids[0..n], 0..) |id, i| {
                @memcpy(rw[i * words ..][0..words], w[id * words ..][0..words]);
                for (0..2) |k| @memcpy(rs[k][i * groups * esize ..][0 .. groups * esize], sb[k][id * groups * esize ..][0 .. groups * esize]);
            }
            const rshape = [_]c_int{ @intCast(n), groups };
            const rwa = try sc.keep(mlx.mlx_array_new_data(&rw, &[_]c_int{ @intCast(n), words }, 2, .uint32));
            const rsa = try sc.keep(mlx.mlx_array_new_data(&rs[0], &rshape, 2, sdtype));
            const rba = try sc.keep(mlx.mlx_array_new_data(&rs[1], &rshape, 2, sdtype));
            const want = try hostRows(&sc, try resident.dequantRows(&sc, rwa, try sc.astype(rsa, .bfloat16), try sc.astype(rba, .bfloat16), .bfloat16));
            defer testing.allocator.free(want);
            const got = try hostRows(&sc, try resident.rows(&sc, id_arr, .bfloat16));
            defer testing.allocator.free(got);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
            const lazy = try hostRows(&sc, try resident.rows(&sc, try sc.add(id_arr, try sc.i(0)), .bfloat16));
            defer testing.allocator.free(lazy);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(lazy));
            try testing.expect(std.mem.indexOfNone(u8, std.mem.sliceAsBytes(want), &.{0}) != null);
        }
    }
}

test "dsv41 submit: arrays riding the picks' submit are computed with it, and the hc split's bytes are the split evaluated alone" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const eps = try kernels.hcEps(&sc, 1e-6, 1e-6);
    var prng = std.Random.DefaultPrng.init(0x64a1);
    const rnd = prng.random();
    for ([_]f32{ 0.05, 1.0, 40.0 }) |mag| {
        var z: [24]f32 = undefined;
        for (&z) |*v| v.* = (rnd.float(f32) * 2 - 1) * mag;
        const alone = try kernels.hcSplitZ(&sc, try sc.floats(&z, &.{ 1, 24 }), 4, 20, eps);
        const want = [_][]const f32{ try sc_mod.hostF32(alone.pre), try sc_mod.hostF32(alone.post), try sc_mod.hostF32(alone.comb) };
        const rode = try kernels.hcSplitZ(&sc, try sc.floats(&z, &.{ 1, 24 }), 4, 20, eps);
        const idx = try sc.add(try sc.floats(&z, &.{ 1, 24 }), try sc.f(1));
        try submitWith(idx, &.{ rode.pre, rode.post, rode.comb });
        try mlx.check(mlx.mlx_array_eval(idx));
        for ([_]A{ rode.pre, rode.post, rode.comb }) |a| {
            var ready = false;
            try mlx.check(mlx._mlx_array_is_available(&ready, a));
            try testing.expect(ready);
        }
        const got = [_][]const f32{ try sc_mod.hostF32(rode.pre), try sc_mod.hostF32(rode.post), try sc_mod.hostF32(rode.comb) };
        for (got, want) |g, w| try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(w), std.mem.sliceAsBytes(g));
    }
}

test "dsv41 profile: a stage mark evaluates every live array it is given and skips the empty ones" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const a = try sc.add(try sc.floats(&.{ 1, 2 }, &.{2}), try sc.f(1));
    const b = try sc.mul(try sc.floats(&.{ 3, 4 }, &.{2}), try sc.f(2));
    var pf = Profile.init(false);
    try pf.mark(.indexer, &.{ a, none, b });
    for ([_]A{ a, b }) |x| {
        var avail = false;
        _ = mlx._mlx_array_is_available(&avail, x);
        try testing.expect(avail);
    }
}

test "dsv41 pipeline: the ring hands back the oldest layer once more than the depth are in flight" {
    const h = struct {
        fn at(i: usize) A {
            return .{ .ctx = @ptrFromInt(i) };
        }
    };
    var ring: Inflight = .{};
    try testing.expectEqual(@as(?A, null), ring.push(2, h.at(1)));
    try testing.expectEqual(@as(?A, null), ring.push(2, h.at(2)));
    try testing.expectEqual(h.at(1).ctx, ring.push(2, h.at(3)).?.ctx);
    try testing.expectEqual(@as(usize, 2), ring.n);
    for (4..4 + 2 * pipe_max) |i| try testing.expectEqual(h.at(i - 2).ctx, ring.push(2, h.at(i)).?.ctx);
    try testing.expectEqual(h.at(2 + 2 * pipe_max).ctx, ring.pop().?.ctx);
    try testing.expectEqual(h.at(3 + 2 * pipe_max).ctx, ring.pop().?.ctx);
    try testing.expectEqual(@as(?A, null), ring.pop());
    try testing.expectEqual(@as(usize, 0), ring.n);
}

test "dsv41 rows a restore reserves at served geometry on MLX fit the bill of the request they serve" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var sc = Scope.plain(std.testing.allocator, s);
    defer sc.deinit();
    const prompt_len: usize = 4096;
    const ratio: usize = 4;
    const billed = billedRows(ratio, prompt_len);
    // The compressed KV (head_dim 512, FP4 E4M3 group 16) and the index keys (128, UE8M0 group 32) of a ratio-4 layer.
    for ([_][2]usize{ .{ 512, 16 }, .{ 128, 32 } }) |g| {
        var rows = Rows{ .width = g[0], .dtype = .bfloat16, .pack = .{ .mode = if (g[1] == 16) .fp4_e4m3 else .fp4_ue8m0, .group = g[1] } };
        defer rows.deinit();
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_ones(&x, &[_]c_int{ @intCast(prompt_len / ratio), @intCast(g[0]) }, 2, .bfloat16, s));
        try rows.append(&sc, x);
        try rows.reserve(s);
        try std.testing.expectEqual(true, rows.fitsBill(billed, s));
        // A store on the grid one step past the bill's rows is not the bill's.
        try std.testing.expectEqual(false, rows.fitsBill(rows.used - 1, s));
    }
}

test "dsv41 rows on MLX append in place when MLX's pool holds buffers a page past them, and the grid adds under one step" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var sc = Scope.plain(std.testing.allocator, s);
    defer sc.deinit();
    // A 512-wide BF16 compressed-KV layer (1 KiB a row): 3,000 rows, then single rows until the store grows by its
    // sixteenth: 3,187 rows are 199.2 pages, a free 201-page buffer is theirs and MLX never donates it; on the grid
    // the grow takes 3,200 rows, 200 pages, and the same buffer is donated.
    var rows: Rows = .{ .width = 512, .dtype = .bfloat16 };
    defer rows.deinit();
    var big = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(big);
    try mlx.check(mlx.mlx_ones(&big, &[_]c_int{ 3000, 512 }, 2, .bfloat16, s));
    var one = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(one);
    try mlx.check(mlx.mlx_ones(&one, &[_]c_int{ 1, 512 }, 2, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(big));
    try mlx.check(mlx.mlx_array_eval(one));
    try rows.append(&sc, big);
    try mlx.check(mlx.mlx_array_eval(rows.buf.array));
    try mlx.check(mlx.mlx_synchronize(s));
    try @import("../test_support.zig").seedMlxPool(s, 201 * 16384, 16);
    const before = rows.cap;
    var grown_at: ?[*]const u8 = null;
    var after: usize = 0;
    var moved: usize = 0;
    while (after < 5) {
        try rows.append(&sc, one);
        try mlx.check(mlx.mlx_array_eval(rows.buf.array));
        try mlx.check(mlx.mlx_synchronize(s));
        if (rows.cap == before) continue;
        const p = mlx.mlx_array_data_uint8(rows.buf.array);
        if (grown_at) |g| {
            if (p != g) moved += 1;
            after += 1;
        } else grown_at = p;
    }
    try std.testing.expectEqual(@as(usize, 0), moved);
    const asked = before + before / cfg_mod.rows_grow_div;
    try std.testing.expect((rows.cap - asked) * 1024 < mlx_pages.gridStepBytes(&.{1024}));
}

test "dsv41 rows write in place only into a buffer on MLX's page grid, whichever function made it, and a ring keeps its own rows off it" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row);
    try mlx.check(mlx.mlx_ones(&row, &[_]c_int{ 1, 512 }, 2, .bfloat16, s));
    // 1,000 rows of 1 KiB are 62.5 pages: off the grid, so every write into it could copy all of it.
    var made = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&made, &[_]c_int{ 1000, 512 }, 2, .bfloat16, s));
    var off = mlx_pages.InPlace.adopt(made, .paged);
    defer off.deinit();
    try std.testing.expectError(error.InPlaceBufferOffPageGrid, Rows.put(&off, row, 0, s));
    var on = try mlx_pages.inPlaceBuffer(&.{ 1008, 512 }, .bfloat16, s);
    defer on.deinit();
    try Rows.put(&on, row, 0, s);
    // A ring's rows are fixed: 144 rows of 1 KiB are 9 pages, 150 are 9.4.
    var ring = try Ring.init(150, 512, .bfloat16, s);
    defer ring.deinit();
    try ring.write(row, 3, s);
}

/// A packed store of two parts (codes `[cap, 16]`, scales `[cap, 2]`) holding `used` rows of `codes`/`scales`, on `s`.
fn twoPartStore(cap: usize, used: usize, codes: []const u8, scales: []const u8, s: S) !Rows {
    var rows = Rows{ .width = 32, .dtype = .bfloat16, .pack = .{ .mode = .fp4_e4m3, .group = 16 } };
    errdefer rows.deinit();
    try rows.regrow(cap, s);
    const c = try mlx.newData(codes.ptr, &[_]c_int{ ci(used), 16 }, .uint8);
    defer _ = mlx.mlx_array_free(c);
    const sc_ = try mlx.newData(scales.ptr, &[_]c_int{ ci(used), 2 }, .uint8);
    defer _ = mlx.mlx_array_free(sc_);
    try Rows.put(&rows.buf, c, 0, s);
    try Rows.put(&rows.sbuf, sc_, 0, s);
    rows.used = used;
    return rows;
}

/// Every part of `rows` is `rows.cap` rows long, and its first `rows.used` rows are `codes` and `scales`.
fn expectPartsAgree(rows: *const Rows, codes: []const u8, scales: []const u8, s: S) !void {
    for ([_]mlx_pages.InPlace{ rows.buf, rows.sbuf }, [_][]const u8{ codes, scales }, [_]c_int{ 16, 2 }) |part, want, cols| {
        try std.testing.expectEqual(ci(rows.cap), mlx.getShape(part.array)[0]);
        var head = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(head);
        try mlx.check(mlx.mlx_slice(&head, part.array, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ ci(rows.used), cols }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_contiguous(&flat, head, false, s));
        try mlx.check(mlx.mlx_array_eval(flat));
        const got = mlx.mlx_array_data_uint8(flat) orelse return error.HostRead;
        try std.testing.expectEqualSlices(u8, want[0 .. rows.used * @as(usize, @intCast(cols))], got[0 .. rows.used * @as(usize, @intCast(cols))]);
    }
}

test "dsv41 rows: a grow that fails at any MLX call leaves both parts, the rows and the cap as they were, upward and down, and frees what it built" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var codes: [128 * 16]u8 = undefined;
    for (&codes, 0..) |*v, i| v.* = @intCast((i % 251) + 1);
    var scales: [128 * 2]u8 = undefined;
    for (&scales, 0..) |*v, i| v.* = @intCast((i % 241) + 1);
    const settled = @import("../test_support.zig").mlxSettledActiveBytes;

    // Upward: 64 rows in a store of 64, regrown to 128 as a reserve or bind does (written now) and as an append does
    // (left pending). Down: 10 rows in a store of 128, trimmed to `reserve`'s 64.
    const Case = struct { cap: usize, used: usize, to: usize, trim: bool, written: bool = true, min_calls: usize };
    const cases = [_]Case{
        .{ .cap = 64, .used = 64, .to = 128, .trim = false, .min_calls = 8 },
        .{ .cap = 64, .used = 64, .to = 128, .trim = false, .written = false, .min_calls = 6 },
        .{ .cap = 128, .used = 10, .to = 64, .trim = true, .min_calls = 8 },
    };
    for (cases) |c| {
        const base = settled(s);
        var calls: usize = 0;
        var k: u64 = 1;
        while (true) : (k += 1) {
            var rows = try twoPartStore(c.cap, c.used, &codes, &scales, s);
            defer rows.deinit();
            mlx.fault.arm(k);
            const res = if (c.trim) rows.trim(s) else rows.growTo(c.to, s, c.written);
            const fired = mlx.fault.didFire();
            mlx.fault.disarm();
            if (!fired) {
                try res;
                try std.testing.expectEqual(c.to, rows.cap);
                try expectPartsAgree(&rows, &codes, &scales, s);
                break;
            }
            calls += 1;
            try std.testing.expectError(error.MlxError, res);
            try std.testing.expectEqual(c.cap, rows.cap);
            try std.testing.expectEqual(c.used, rows.used);
            try expectPartsAgree(&rows, &codes, &scales, s);
            // The store is still one a grow takes: the same grow, unarmed, lands every part at once.
            try if (c.trim) rows.trim(s) else rows.growTo(c.to, s, c.written);
            try std.testing.expectEqual(c.to, rows.cap);
            try expectPartsAgree(&rows, &codes, &scales, s);
        }
        // Each part makes a buffer, slices its rows and writes them, and a written grow evaluates each part.
        try std.testing.expect(calls >= c.min_calls);
        try std.testing.expectEqual(base, settled(s));
    }
}

test "dsv41 rows: nine through sixteen joined queries and KV inputs keep their solo stacked K5 projections at release shape" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    sc.rows = .{ .exact = true, .wide = true };
    var rnd = std.Random.DefaultPrng.init(0x451a);
    var q = try exl3.synth.makeBank(rnd.random(), 5120, 1280, .{ 80, 80, 80 }, 1, 0.02, 1);
    defer exl3.synth.freeBank(&q);
    var kv = try exl3.synth.makeBank(rnd.random(), 5120, 512, .{ 80, 80, 80 }, 1, 0.02, 1);
    defer exl3.synth.freeBank(&kv);
    const dec = exl3.format.Decode.tabled(.spec1, .w15);
    var ly: Layer = undefined;
    ly.wq_a = .{ .w = none, .stq = .{ .p = q.gate, .dec = dec } };
    ly.wkv = .{ .w = none, .stq = .{ .p = kv.gate, .dec = dec } };
    ly.in_shared = .{ .count = 2, .cols = .{ 0, 1280, 1792, 1792, 1792 }, .p = .{
        .trellis = try sc.contiguous(try sc.concat(&.{ q.gate.trellis, kv.gate.trellis }, 2)),
        .suh = try sc.concat(&.{ q.gate.suh, kv.gate.suh }, 0),
        .svh = try sc.concat(&.{ q.gate.svh, kv.gate.svh }, 1),
    } };
    ly.q_norm = try sc.astype(try kernels.randn(&sc, &.{1280}, .float32, 7142, 1), .bfloat16);
    var m: Model = undefined;
    m.cfg = .{ .eps = 1e-6 };
    const x = try sc.astype(try kernels.randn(&sc, &.{ 16, 5120 }, .float32, 7141, 2), .bfloat16);
    const norm: exl3.project_rows.Norm = .{ .w = ly.q_norm, .eps = try kernels.hcEps(&sc, m.cfg.eps, m.cfg.hc_eps), .cols = 1280 };
    var joined: [8][3]A = undefined;
    for (&joined, 9..) |*result, width| {
        result.* = try attnQuery(&sc, &m, &ly, try sc.slice(x, 0, 0, width), m.maxJoinedRows());
    }
    const Capture = struct {
        fn query(ctx: *anyopaque, _: usize, kind: TapKind, value: A) !void {
            if (kind != .q_lora) return error.UnexpectedTap;
            const dst: *A = @ptrCast(@alignCast(ctx));
            dst.* = handle(value);
            return error.QueryCaptured;
        }
        fn unexpected(_: *anyopaque, _: usize, _: A, _: A) !void {
            return error.UnexpectedTap;
        }
    };
    var layer_states: [1]LState = undefined;
    var state: State = .{ .gpa = testing.allocator, .layers = &layer_states };
    var shared = try Shared.init(testing.allocator, 1);
    defer shared.deinit(testing.allocator);
    var layers = [_]Layer{ly};
    m.layers = &layers;
    m.profile = null;
    m.rope_plain = .{ .freqs = none };
    m.fused = true;
    m.dspark_exact = true;
    sc.rows = m.rowsOf(.verify);
    var verified: [8]A = undefined;
    for (&verified, 9..) |*result, width| {
        var capture = none;
        m.tap = .{ .ctx = &capture, .input = Capture.query, .routes = Capture.unexpected, .expert_act = Capture.unexpected };
        try testing.expectError(error.QueryCaptured, attention(&sc, &m, &state, 0, try sc.slice(x, 0, 0, width), 0, &shared, width, null));
        result.* = try sc.keep(capture);
    }
    m.tap = null;
    for (0..16) |row| {
        var solo: [2]A = .{ none, none };
        const input = try sc.slice(x, 0, row, row + 1);
        try testing.expect(try exl3.linear.linearSharedNormed(sc.s, input, ly.in_shared.?, dec, &solo, .{ .rows = .{ .exact = true } }, norm));
        defer for (solo) |a| {
            _ = mlx.mlx_array_free(a);
        };
        for (solo, 0..) |want, projection| {
            const expected = try hostRows(&sc, want);
            defer testing.allocator.free(expected);
            for (joined, 9..) |result, width| {
                if (row >= width) continue;
                const actual = try hostRows(&sc, try sc.slice(result[projection], 0, row, row + 1));
                defer testing.allocator.free(actual);
                errdefer std.debug.print("joined width {d}, row {d}, projection {d}\n", .{ width, row, projection });
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), std.mem.sliceAsBytes(actual));
                if (projection == 0) {
                    const query = try hostRows(&sc, try sc.slice(verified[width - 9], 0, row, row + 1));
                    defer testing.allocator.free(query);
                    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), std.mem.sliceAsBytes(query));
                }
            }
        }
    }
}

test "dsv41 fused prefill attention spans issue no standalone causal band" {
    try mlx.requireGpu();
    const dir = try epiFixtureDir();
    const core = @import("../tensor/core.zig");
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    const s = mlx.engine.stream();
    const m = try tinyModel(dir, .{ .on_engine = true, .experts = false }, s);
    defer m.deinit();
    var st = try newState(m);
    defer st.deinit();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    var sh = try Shared.init(testing.allocator, 2);
    defer sh.deinit(testing.allocator);
    const h = try sc.zeros(&.{ 32, ci(m.cfg.dim) }, m.act);

    try core.sync();
    const old_prof = core.kernel_prof_hook;
    core.kernel_prof_hook = true;
    defer core.kernel_prof_hook = old_prof;
    core.resetKernelProfile();
    defer core.resetKernelProfile();
    _ = try attention(&sc, m, &st, 0, h, 0, &sh, 16, null);
    try core.sync();
    var spans: u64 = 0;
    var masks: u64 = 0;
    for (core.kernelProfile()) |k| {
        if (std.mem.indexOf(u8, k.name, "dsv41_attn_fused") != null or std.mem.indexOf(u8, k.name, "dsv41_attn_nax") != null) spans += k.dispatches;
        if (std.mem.indexOf(u8, k.name, "bin_logical_and") != null) masks += k.dispatches;
    }
    try testing.expectEqual(@as(u64, 2), spans);
    try testing.expectEqual(@as(u64, 0), masks);
}

test "dsv41 grouped prefill heads reach the projection without a span join" {
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    const s = mlx.engine.stream();
    const m = try tinyModel(try epiFixtureDir(), .{ .on_engine = true, .experts = false }, s);
    defer m.deinit();
    m.attn_epilogue = true;
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const vals = try testing.allocator.alloc(f32, 43 * m.cfg.dim);
    defer testing.allocator.free(vals);
    var rng = std.Random.DefaultPrng.init(317);
    for (vals) |*v| v.* = rng.random().float(f32) - 0.5;
    const h = try sc.astype(try sc.floats(vals, &.{ 43, ci(m.cfg.dim) }), m.act);
    var outputs: [2]A = undefined;
    for ([_]usize{ 43, 16 }, &outputs) |span, *out| {
        var st = try newState(m);
        defer st.deinit();
        var sh = try Shared.init(testing.allocator, 3);
        defer sh.deinit(testing.allocator);
        try core.sync();
        const old_prof = core.kernel_prof_hook;
        core.kernel_prof_hook = true;
        defer core.kernel_prof_hook = old_prof;
        core.resetKernelProfile();
        defer core.resetKernelProfile();
        out.* = try attention(&sc, m, &st, 0, h, 0, &sh, span, null);
        try core.sync();
        if (span == 16) {
            var spans: u64 = 0;
            var joins: u64 = 0;
            for (core.kernelProfile()) |k| {
                if (std.mem.indexOf(u8, k.name, "dsv41_attn_fused") != null or std.mem.indexOf(u8, k.name, "dsv41_attn_nax") != null) spans += k.dispatches;
                if (std.mem.indexOf(u8, k.name, "sushi_ops_concat3") != null) joins += k.dispatches;
            }
            try testing.expectEqual(@as(u64, 3), spans);
            try testing.expectEqual(@as(u64, 0), joins);
        }
    }
    try testing.expectEqualSlices(u8, try hostBytes(&sc, outputs[0]), try hostBytes(&sc, outputs[1]));
}

test "dsv41 packed prefill attention resumes after a fully masked key tile" {
    try mlx.requireGpu();
    const gpu = mlx.gpuStream();
    if (!kernels.attnNaxFits(64, 512)) return error.SkipZigTest;
    var sc = Scope.plain(testing.allocator, gpu);
    defer sc.deinit();
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var cs = Scope.plain(testing.allocator, cpu);
    defer cs.deinit();
    const c = AttnCase{ .L = 17, .wp = 5, .K = 65, .nc = 53 };
    const d = try attnCaseData(&sc, c, 0xa540);
    var ids: [c.L * c.K]i32 = undefined;
    for (&ids, 0..) |*id, i| {
        const k = i % c.K;
        id.* = if ((k >= 9 and k < 46) or k % 7 == 0) -1 else @intCast((11 * i + 5) % c.nc);
    }
    const topk = try sc.ints(&ids, &.{ c.L, c.K });
    var rows = try packedStore(&sc, d.comp);
    defer rows.deinit();
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.hd)));
    const values = try rows.rows(&sc, c.nc);
    const truth = try sc_mod.hostF32(try attnCore(&cs, d.sink, d.q, d.keys, d.band, values, topk, scale, .float32));
    const actual = try fusedHeads(&sc, d.sink, d.q, d.keys, c.wp, c.window, try packedPicks(&sc, &rows, topk, true), scale, .float32, null, true);
    const err = maxRelErr(try sc_mod.hostF32(actual), truth);
    errdefer std.debug.print("relative error {e}\n", .{err});
    try testing.expect(err < kernels.attn_nax_bar);
}

test "dsv41 Shared caches unpacked compressed picks per span and invalidates cleanly" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    var sh = try Shared.init(testing.allocator, 2);
    defer sh.deinit(testing.allocator);

    const d = try attnCaseData(&sc, .{ .L = 3, .wp = 4, .K = 8, .nc = 16 }, 0xcafe);
    var rows = try packedStore(&sc, d.comp);
    defer rows.deinit();
    var ids: [3 * 8]i32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 5 + 1) % 16);
    const topk = try sc.ints(&ids, &.{ 3, 8 });

    const fresh = try packedPicks(&sc, &rows, topk, false);
    const ref_rows = try hostBytes(&sc, fresh.comp_rows);
    const ref_ids = try hostBytes(&sc, fresh.topk);

    const p0 = try packedPicks(&sc, &rows, topk, false);
    sh.setUnpacked(0, 4, 16, sc.out(p0.comp_rows), sc.out(p0.topk));
    try testing.expectEqual(@as(usize, 4), sh.usrc[0]);
    try testing.expectEqual(@as(usize, 16), sh.uclen[0]);
    try testing.expectEqualSlices(u8, ref_rows, try hostBytes(&sc, sh.urows[0]));
    try testing.expectEqualSlices(u8, ref_ids, try hostBytes(&sc, sh.uids[0]));

    sh.clearUnpacked(0);
    try testing.expectEqual(std.math.maxInt(usize), sh.usrc[0]);
    try testing.expect(sh.urows[0].ctx == null and sh.uids[0].ctx == null);

    const p1 = try packedPicks(&sc, &rows, topk, false);
    sh.setUnpacked(1, 7, 16, sc.out(p1.comp_rows), sc.out(p1.topk));
    sh.clearUnpackedAll();
    try testing.expectEqual(std.math.maxInt(usize), sh.usrc[1]);
    try testing.expect(sh.urows[1].ctx == null and sh.uids[1].ctx == null);
}

test "dsv41 fused normedRing and linearRope match ropeKvRing bit-for-bit at r=1 and r=6" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const alloc = testing.allocator;
    const dec = exl3.kernels.SPEC1_W15;
    try dec.requireTable();
    defer exl3.kernels.setDecodeParams(.mul1);

    var sc = Scope.plain(alloc, s);
    defer sc.deinit();

    const in_dim: c_int = 5120;
    const q_dim: c_int = 1280;
    const kv_dim: c_int = 512;
    const tot_dim: c_int = q_dim + kv_dim;
    const n_heads: c_int = 16;
    const q_out: c_int = n_heads * kv_dim;
    const rd: usize = 64;
    const cap: usize = 32;
    const eps_f: f32 = 1e-6;
    const eps = try kernels.hcEps(&sc, eps_f, eps_f);

    const mkU16 = struct {
        fn make(a: std.mem.Allocator, shape: []const c_int, seed: u64) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try a.alloc(u16, n);
            defer a.free(buf);
            var prng = std.Random.DefaultPrng.init(seed);
            prng.random().bytes(std.mem.sliceAsBytes(buf));
            return mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .uint16);
        }
        fn signs(a: std.mem.Allocator, shape: []const c_int, seed: u64) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try a.alloc(u16, n);
            defer a.free(buf);
            var prng = std.Random.DefaultPrng.init(seed);
            const rnd = prng.random();
            for (buf) |*v| v.* = if (rnd.boolean()) 0x3C00 else 0xBC00;
            return mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float16);
        }
        fn gauss(scope: *Scope, shape: []const c_int, seed: u64, dt: mlx.mlx_dtype) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try scope.a.alloc(f32, n);
            defer scope.a.free(buf);
            var prng = std.Random.DefaultPrng.init(seed);
            const rnd = prng.random();
            for (buf) |*v| v.* = @floatCast(rnd.floatNorm(f64) * 0.5);
            const f = try scope.floats(buf, shape);
            return if (dt == .float32) f else scope.astype(f, dt);
        }
    };

    const sh_in: exl3.linear.Shared = .{
        .p = .{
            .trellis = try sc.keep(try mkU16.make(alloc, &.{ 1, @divExact(in_dim, 16), @divExact(tot_dim, 16), 80 }, 0x9101)),
            .suh = try sc.keep(try mkU16.signs(alloc, &.{ 2, in_dim }, 0x9102)),
            .svh = try sc.keep(try mkU16.signs(alloc, &.{ 1, tot_dim }, 0x9103)),
        },
        .cols = .{ 0, q_dim, tot_dim, tot_dim, tot_dim },
        .count = 2,
    };
    const qb_p: exl3.Proj = .{
        .trellis = try sc.keep(try mkU16.make(alloc, &.{ 1, @divExact(q_dim, 16), @divExact(q_out, 16), 80 }, 0x9201)),
        .suh = try sc.keep(try mkU16.signs(alloc, &.{ 1, q_dim }, 0x9202)),
        .svh = try sc.keep(try mkU16.signs(alloc, &.{ 1, q_out }, 0x9203)),
    };

    const q_norm = try mkU16.gauss(&sc, &.{q_dim}, 0x9301, .bfloat16);
    const kv_norm = try mkU16.gauss(&sc, &.{kv_dim}, 0x9302, .bfloat16);
    const freqs = try mkU16.gauss(&sc, &.{@divExact(rd, 2)}, 0x9303, .float32);
    const ring0 = try mkU16.gauss(&sc, &.{ @intCast(cap), kv_dim }, 0x9304, .bfloat16);

    for ([_]c_int{ 1, 6 }) |L| {
        const h = try mkU16.gauss(&sc, &.{ L, in_dim }, 0x9400 + @as(u64, @intCast(L)), .bfloat16);
        var pos_d: [6]i32 = undefined;
        for (0..@as(usize, @intCast(L))) |i| pos_d[i] = @intCast(29 + i);
        const pos = try sc.ints(pos_d[0..@intCast(L)], &.{L});

        for ([_]bool{ false, true }) |qat| {
            var ref_outs: [2]mlx.mlx_array = .{ .{}, .{} };
            const norm: exl3.project_rows.Norm = .{ .w = q_norm, .eps = eps, .cols = q_dim };
            try testing.expect(try exl3.linear.linearSharedNormed(s, h, sh_in, dec, &ref_outs, .{ .rows = .{ .exact = false } }, norm));
            const ref_qr = try sc.keep(ref_outs[0]);
            const ref_kv = try sc.keep(ref_outs[1]);
            const ref_qp = try sc.reshape(try sc.keep(try exl3.linear.linearWith(s, ref_qr, qb_p, dec, .{ .rows = .{ .exact = false } })), &.{ L, n_heads, kv_dim });
            const ref_rk = try kernels.ropeKvRing(&sc, ref_qp, ref_kv, kv_norm, freqs, pos, rd, eps_f, qat, ring0, cap, @intCast(kv_dim));

            const kr: exl3.project_rows.KvRing = .{
                .kw = kv_norm,
                .freqs = freqs,
                .pos = pos,
                .ring = ring0,
                .cap = @intCast(cap),
                .kv_dim = kv_dim,
                .rd = @intCast(rd),
                .qat = qat,
            };
            const got_qr_ring = (try exl3.linear.linearSharedNormedRing(s, h, sh_in, dec, .{ .rows = .{ .exact = false } }, norm, kr)).?;
            const got_qr = try sc.keep(got_qr_ring.q);
            const got_ring = try sc.keep(got_qr_ring.ring);
            const got_q = try sc.reshape(try sc.keep((try exl3.linear.linearRope(s, got_qr, qb_p, dec, .{ .rows = .{ .exact = false } }, .{ .freqs = freqs, .pos = pos, .hd = kv_dim, .rd = @intCast(rd) })).?), &.{ L, n_heads, kv_dim });

            try testing.expectEqualSlices(u8, try hostBytes(&sc, ref_qr), try hostBytes(&sc, got_qr));
            try testing.expectEqualSlices(u8, try hostBytes(&sc, ref_rk.ring), try hostBytes(&sc, got_ring));
            try testing.expectEqualSlices(u8, try hostBytes(&sc, ref_rk.q), try hostBytes(&sc, got_q));
        }
    }
}

test "dsv41 fused normedRing in-place matches out-of-place bit-for-bit and CoWs shared rings on Cooler" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    const alloc = testing.allocator;
    const core = @import("../tensor/core.zig");
    const dec = exl3.kernels.SPEC1_W15;
    try dec.requireTable();
    defer exl3.kernels.setDecodeParams(.mul1);

    var sc = Scope.plain(alloc, s);
    defer sc.deinit();

    const in_dim: c_int = 5120;
    const q_dim: c_int = 1280;
    const kv_dim: c_int = 512;
    const tot_dim: c_int = q_dim + kv_dim;
    const rd: usize = 64;
    const cap: usize = 32;
    const eps_f: f32 = 1e-6;
    const eps = try kernels.hcEps(&sc, eps_f, eps_f);

    const mk = struct {
        fn u16s(a: std.mem.Allocator, shape: []const c_int, seed: u64) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try a.alloc(u16, n);
            defer a.free(buf);
            var prng = std.Random.DefaultPrng.init(seed);
            prng.random().bytes(std.mem.sliceAsBytes(buf));
            return mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .uint16);
        }
        fn signs(a: std.mem.Allocator, shape: []const c_int, seed: u64) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try a.alloc(u16, n);
            defer a.free(buf);
            var prng = std.Random.DefaultPrng.init(seed);
            const rnd = prng.random();
            for (buf) |*v| v.* = if (rnd.boolean()) 0x3C00 else 0xBC00;
            return mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float16);
        }
        fn gauss(scope: *Scope, shape: []const c_int, seed: u64, dt: mlx.mlx_dtype) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try scope.a.alloc(f32, n);
            defer scope.a.free(buf);
            var prng = std.Random.DefaultPrng.init(seed);
            const rnd = prng.random();
            for (buf) |*v| v.* = @floatCast(rnd.floatNorm(f64) * 0.5);
            const f = try scope.floats(buf, shape);
            return if (dt == .float32) f else scope.astype(f, dt);
        }
    };

    const sh_in: exl3.linear.Shared = .{
        .p = .{
            .trellis = try sc.keep(try mk.u16s(alloc, &.{ 1, @divExact(in_dim, 16), @divExact(tot_dim, 16), 80 }, 0xa101)),
            .suh = try sc.keep(try mk.signs(alloc, &.{ 2, in_dim }, 0xa102)),
            .svh = try sc.keep(try mk.signs(alloc, &.{ 1, tot_dim }, 0xa103)),
        },
        .cols = .{ 0, q_dim, tot_dim, tot_dim, tot_dim },
        .count = 2,
    };
    const q_norm = try mk.gauss(&sc, &.{q_dim}, 0xa301, .bfloat16);
    const kv_norm = try mk.gauss(&sc, &.{kv_dim}, 0xa302, .bfloat16);
    const freqs = try mk.gauss(&sc, &.{@divExact(rd, 2)}, 0xa303, .float32);
    const ring_base = try mk.gauss(&sc, &.{ @intCast(cap), kv_dim }, 0xa304, .bfloat16);
    const ring_base_bytes = try hostBytes(&sc, ring_base);

    for ([_]c_int{ 1, 6 }) |L| {
        const h = try mk.gauss(&sc, &.{ L, in_dim }, 0xa400 + @as(u64, @intCast(L)), .bfloat16);
        var pos_d: [6]i32 = undefined;
        for (0..@as(usize, @intCast(L))) |i| pos_d[i] = @intCast(29 + i);
        const pos = try sc.ints(pos_d[0..@intCast(L)], &.{L});
        const norm: exl3.project_rows.Norm = .{ .w = q_norm, .eps = eps, .cols = q_dim };

        for ([_]bool{ false, true }) |qat| {
            // Out-of-place reference on Cooler.
            const ref = (try exl3.linear.linearSharedNormedRing(s, h, sh_in, dec, .{ .rows = .{ .exact = false } }, norm, .{
                .kw = kv_norm,
                .freqs = freqs,
                .pos = pos,
                .ring = ring_base,
                .cap = @intCast(cap),
                .kv_dim = kv_dim,
                .rd = @intCast(rd),
                .qat = qat,
            })).?;
            const ref_q = try sc.keep(ref.q);
            const ref_ring = try sc.keep(ref.ring);
            try testing.expect(!ref.in_place);
            const want_q = try hostBytes(&sc, ref_q);
            const want_ring = try hostBytes(&sc, ref_ring);

            // 1. Sole-owned ring: in-place update modifies ring directly without copying.
            const sole_ring = try mk.gauss(&sc, &.{ @intCast(cap), kv_dim }, 0xa304, .bfloat16);
            const qt1 = try core.freshOut(.bfloat16, &.{ L, q_dim });
            const qout1 = try sc.keep(core.handle(qt1));
            const ip1 = (try exl3.linear.linearSharedNormedRing(s, h, sh_in, dec, .{ .rows = .{ .exact = false } }, norm, .{
                .kw = kv_norm,
                .freqs = freqs,
                .pos = pos,
                .ring = sole_ring,
                .cap = @intCast(cap),
                .kv_dim = kv_dim,
                .rd = @intCast(rd),
                .qat = qat,
                .qout_in_place = qout1,
            })).?;
            try testing.expect(ip1.in_place);
            try testing.expectEqualSlices(u8, want_q, try hostBytes(&sc, qout1));
            try testing.expectEqualSlices(u8, want_ring, try hostBytes(&sc, sole_ring));

            // 2. Shared ring (refcount > 1): CoW preserves snapshot while updated ring matches reference.
            const shared_ring = try mk.gauss(&sc, &.{ @intCast(cap), kv_dim }, 0xa304, .bfloat16);
            const snap_alias = try sc.reshape(shared_ring, &.{ @intCast(cap), kv_dim });
            const qt2 = try core.freshOut(.bfloat16, &.{ L, q_dim });
            const qout2 = try sc.keep(core.handle(qt2));
            const ip2 = (try exl3.linear.linearSharedNormedRing(s, h, sh_in, dec, .{ .rows = .{ .exact = false } }, norm, .{
                .kw = kv_norm,
                .freqs = freqs,
                .pos = pos,
                .ring = shared_ring,
                .cap = @intCast(cap),
                .kv_dim = kv_dim,
                .rd = @intCast(rd),
                .qat = qat,
                .qout_in_place = qout2,
            })).?;
            try testing.expect(ip2.in_place);
            try testing.expectEqualSlices(u8, want_q, try hostBytes(&sc, qout2));
            try testing.expectEqualSlices(u8, want_ring, try hostBytes(&sc, shared_ring));
            try testing.expectEqualSlices(u8, ring_base_bytes, try hostBytes(&sc, snap_alias));
        }
    }
}

test "dsv41 initEngram: mid-loop failure unwinds without double-free or uninitialized engram cleanup" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try td.dir.writeFile(io, .{ .sub_path = "engram_token_map.json", .data = "[0, 1, 2, 3]" });

    // Minimal safetensors file holding only layer 0's Engram table ([5, 32] F8_E4M3 + [5, 1] F8_E8M0).
    // Layer 0 opens cleanly (advancing `opened = 1`); layer 1's missing weights trigger mid-loop unwind.
    const hdr = "{\"layers.0.engram.embed.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[5,32],\"data_offsets\":[0,160]},\"layers.0.engram.embed.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":[5,1],\"data_offsets\":[160,165]}}";
    var file_bytes: [8 + hdr.len + 165]u8 = @splat(0);
    std.mem.writeInt(u64, file_bytes[0..8], hdr.len, .little);
    @memcpy(file_bytes[8..][0..hdr.len], hdr);
    try td.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &file_bytes });

    var dir_buf: [512]u8 = undefined;
    const dir = dir_buf[0..try td.dir.realPath(io, &dir_buf)];

    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var w = model_mod.Weights.init(testing.allocator);
    defer w.deinit();
    const putZeros = struct {
        fn run(map: *model_mod.Weights, name: []const u8, shape: []const c_int, dt: mlx.mlx_dtype, st: S) !void {
            var arr = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(arr);
            try mlx.check(mlx.mlx_zeros(&arr, shape.ptr, @intCast(shape.len), dt, st));
            try map.map.put(try map.allocator.dupe(u8, name), arr);
        }
    }.run;
    try putZeros(&w, "layers.0.engram.wkv.weight", &.{ 32, 32 }, .bfloat16, s);
    try putZeros(&w, "layers.0.engram.q_weight", &.{ 1, 32 }, .float32, s);
    try putZeros(&w, "layers.0.engram.k_weight", &.{ 1, 32 }, .float32, s);

    const m = try testing.allocator.create(Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{
            .vocab = 4,
            .dim = 32,
            .engram = .{
                .n = 2,
                .layers = .{ 0, 1, 0, 0 },
                .hash_ids = .{ 0, 1, 0, 0 },
                .rows = .{ 5, 7, 0, 0 },
                .max_ngram = 2,
                .vocab_size = 5,
                .heads = 1,
                .head_dim = 32,
                .pad_id = 0,
                .compressed_vocab = 4,
            },
        },
        .on_engine = false,
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = none },
        .head = .{ .w = none },
        .norm = none,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
    };
    defer m.deinit();

    try testing.expectError(error.MissingWeight, initEngram(m, &w, dir));
    try testing.expectEqual(@as(usize, 0), m.engrams.len);
    try testing.expect(m.engram_pool == null);
    try testing.expectEqual(@as(usize, 0), m.token_map.len);
}

test "dsv41 initDspark: head layout mismatch unwinds without double-freeing banks" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var w = model_mod.Weights.init(testing.allocator);
    defer w.deinit();
    const putZeros = struct {
        fn run(map: *model_mod.Weights, name: []const u8, shape: []const c_int, dt: mlx.mlx_dtype, st: S) !void {
            var arr = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(arr);
            try mlx.check(mlx.mlx_zeros(&arr, shape.ptr, @intCast(shape.len), dt, st));
            try map.map.put(try map.allocator.dupe(u8, name), arr);
        }
    }.run;

    for ([_][]const u8{
        "mtp.0.attn.wo_a.weight",           "mtp.0.attn.wq_a.weight",
        "mtp.0.attn.wq_b.weight",           "mtp.0.attn.wkv.weight",
        "mtp.0.attn.wo_b.weight",           "mtp.0.ffn.gate.weight",
        "mtp.0.ffn.shared_experts.w1.weight", "mtp.0.ffn.shared_experts.w3.weight",
        "mtp.0.ffn.shared_experts.w2.weight", "mtp.0.main_proj.weight",
    }) |n| try putZeros(&w, n, &.{ 32, 32 }, .bfloat16, s);
    for ([_][]const u8{
        "mtp.0.attn_norm.weight", "mtp.0.ffn_norm.weight",
        "mtp.0.attn.q_norm.weight", "mtp.0.attn.kv_norm.weight",
        "mtp.0.main_norm.weight", "mtp.0.norm.weight",
    }) |n| try putZeros(&w, n, &.{32}, .bfloat16, s);
    for ([_][]const u8{
        "mtp.0.hc_attn_fn", "mtp.0.hc_attn_scale", "mtp.0.hc_attn_base",
        "mtp.0.hc_ffn_fn",  "mtp.0.hc_ffn_scale",  "mtp.0.hc_ffn_base",
    }) |n| try putZeros(&w, n, &.{1}, .float32, s);
    try putZeros(&w, "mtp.0.attn.attn_sink", &.{1}, .float32, s);
    try putZeros(&w, "mtp.0.ffn.gate.bias", &.{2}, .float32, s);
    for (0..2) |e| {
        for ([_][]const u8{ "w1", "w3", "w2" }) |p| {
            var wb: NameBuf = undefined;
            var sb: NameBuf = undefined;
            try putZeros(&w, try key(&wb, "mtp.0.ffn.experts.{d}.{s}.weight", .{ e, p }), &.{ 32, 16 }, .int8, s);
            try putZeros(&w, try key(&sb, "mtp.0.ffn.experts.{d}.{s}.scale", .{ e, p }), &.{ 32, 1 }, .uint8, s);
        }
    }
    try putZeros(&w, "mtp.0.confidence_head.proj.weight", &.{ 1, 48 }, .float32, s);
    // Deliberate rank mismatch (8 != 16) to trigger Dsv41WeightLayout after banks allocation.
    try putZeros(&w, "mtp.0.markov_head.embed.weight", &.{ 4, 8 }, .bfloat16, s);
    try putZeros(&w, "mtp.0.markov_head.head.weight", &.{ 4, 16 }, .bfloat16, s);

    const m = try testing.allocator.create(Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{
            .vocab = 4,
            .dim = 32,
            .layers = 0,
            .heads = 1,
            .head_dim = 32,
            .o_groups = 1,
            .o_lora = 32,
            .moe_inter = 32,
            .n_mtp = 1,
            .dspark = .{ .block = 2, .experts = 2, .top_k = 1, .rank = 16 },
        },
        .on_engine = false,
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = none },
        .head = .{ .w = none },
        .norm = none,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
    };
    defer m.deinit();

    try testing.expectError(error.Dsv41WeightLayout, initDspark(m, &w));
    try testing.expect(m.dspark == null);
}

test "dsv41 InitBatch: O(1) disown and unstage preserve swap-remove index integrity across interleaved removals" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const m = try testing.allocator.create(Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{},
        .on_engine = false,
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = none },
        .head = .{ .w = none },
        .norm = none,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
    };
    defer m.deinit();
    var batch: Model.InitBatch = .{};
    m.init_batch = &batch;
    defer {
        m.init_batch = null;
        batch.deinit(testing.allocator);
    }

    var arrs: [5]A = undefined;
    for (&arrs, 0..) |*slot, i| {
        const vals = [_]f32{ @floatFromInt(i + 1), @floatFromInt(i + 2) };
        const raw = try mlx.newData(&vals, &[_]c_int{2}, .float32);
        slot.* = try m.own(raw);
        try m.stageEval(slot.*);
    }
    try testing.expectEqual(@as(usize, 5), m.owned.items.len);
    try testing.expectEqual(@as(usize, 5), batch.pending.items.len);

    // Disown index 1 (swaps in index 4), then disown the swapped-in element (was index 4, now index 1), then index 0.
    m.disown(arrs[1]);
    try testing.expectEqual(@as(usize, 4), m.owned.items.len);
    try testing.expectEqual(@as(usize, 4), batch.pending.items.len);
    try testing.expectEqual(@as(?usize, 1), batch.owned_idx.get(@intFromPtr(arrs[4].ctx)));
    try testing.expectEqual(@as(?usize, 1), batch.pending_idx.get(@intFromPtr(arrs[4].ctx)));

    m.disown(arrs[4]);
    try testing.expectEqual(@as(usize, 3), m.owned.items.len);
    try testing.expectEqual(@as(usize, 3), batch.pending.items.len);
    try testing.expectEqual(@as(?usize, 1), batch.owned_idx.get(@intFromPtr(arrs[3].ctx)));
    try testing.expectEqual(@as(?usize, 1), batch.pending_idx.get(@intFromPtr(arrs[3].ctx)));

    m.disown(arrs[0]);
    try testing.expectEqual(@as(usize, 2), m.owned.items.len);
    try testing.expectEqual(@as(usize, 2), batch.pending.items.len);

    try batch.flush();
    try testing.expectEqual(@as(usize, 0), batch.pending.items.len);
    try testing.expectEqual(@as(u64, 0), batch.pending_bytes);
}

test "dsv41 abortVerifyReq drains pipelined layers and falls back to resetState on drain error" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const m = try testing.allocator.create(Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{ .layers = 0, .window = 4 },
        .on_engine = false,
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = none },
        .head = .{ .w = none },
        .norm = none,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
    };
    defer m.deinit();

    var req: Request = .{ .model = m };
    defer req.deinit();
    req.state = .{
        .gpa = testing.allocator,
        .n = 3,
        .layers = try testing.allocator.alloc(LState, 0),
    };
    try beginVerifyReq(m, &req, 2);
    req.state.?.n = 5;

    // Seed an in-flight pipelined array: abortVerifyReq must drain it before rolling back.
    const inflight = try mlx.newData(&[_]f32{1.0}, &[_]c_int{1}, .float32);
    try testing.expect(m.pipe.push(2, inflight) == null);
    try testing.expectEqual(@as(usize, 1), m.pipe.n);

    abortVerifyReq(m, &req);
    try testing.expectEqual(@as(usize, 0), m.pipe.n);
    try testing.expect(req.state != null);
    try testing.expectEqual(@as(usize, 3), req.state.?.n);
    try testing.expect(req.state.?.verify == null);

    // When pipeDrain fails, abortVerifyReq must fall back cleanly to resetState without UB or leaks.
    try beginVerifyReq(m, &req, 2);
    req.state.?.n = 5;
    m.drain_fault = error.OutOfMemory;
    defer m.drain_fault = null;
    abortVerifyReq(m, &req);
    try testing.expect(req.state == null);
}

test "dsv41 finishVerifyJoined preserves verify snapshots on error for caller abortVerifyReq rollback" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const m = try testing.allocator.create(Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{ .layers = 0, .window = 4, .n_mtp = 0, .dim = 2, .eps = 1e-6 },
        .on_engine = false,
        .serves_rows = true,
        .act = .float32,
        .qat_on = false,
        .embed = .{ .w = none },
        .head = .{ .w = none },
        .norm = none,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
    };
    defer m.deinit();

    // Give main_proj a [2, 2] weight and main_norm a [2] weight so req0's [keep, 2] commitMain succeeds
    // while req1's mismatched [keep, 5] mh fails inside commitMain.
    const w_proj = try m.own(try mlx.newData(&[_]f32{ 1, 0, 0, 1 }, &[_]c_int{ 2, 2 }, .float32));
    const w_norm = try m.own(try mlx.newData(&[_]f32{ 1, 1 }, &[_]c_int{2}, .float32));
    m.dspark = .{
        .main_proj = .{ .w = w_proj },
        .main_norm = w_norm,
        .norm = none,
        .markov_embed = none,
        .markov_head = none,
        .conf = none,
        .banks = &.{},
    };

    var req0: Request = .{ .model = m };
    defer req0.deinit();
    req0.state = .{ .gpa = testing.allocator, .n = 2, .layers = try testing.allocator.alloc(LState, 0) };
    var req1: Request = .{ .model = m };
    defer req1.deinit();
    req1.state = .{ .gpa = testing.allocator, .n = 2, .layers = try testing.allocator.alloc(LState, 0) };

    try beginVerifyReq(m, &req0, 3);
    try beginVerifyReq(m, &req1, 3);
    req0.state.?.n = 5;
    req1.state.?.n = 5;
    req0.state.?.verify.?.mh = try mlx.newData(&[_]f32{ 1, 2, 3, 4, 5, 6 }, &[_]c_int{ 3, 2 }, .float32);
    req1.state.?.verify.?.mh = try mlx.newData(&[_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 }, &[_]c_int{ 3, 5 }, .float32);

    const res = finishVerifyJoined(m, &.{ &req0, &req1 }, &.{ 1, 0 });
    try testing.expect(std.meta.isError(res));
    var err_buf: [512]u8 = undefined;
    try testing.expect(mlx.takeError(&err_buf) != null);
    // Verify snapshots must remain intact after failure so caller errdefer -> abortVerifyReq can roll back both.
    try testing.expect(req0.state.?.verify != null);
    try testing.expect(req1.state.?.verify != null);

    abortVerifyReq(m, &req0);
    abortVerifyReq(m, &req1);
    try testing.expectEqual(@as(usize, 2), req0.state.?.n);
    try testing.expectEqual(@as(usize, 2), req1.state.?.n);
    try testing.expect(req0.state.?.verify == null);
    try testing.expect(req1.state.?.verify == null);

    // If a wrapped DSpark stage ring was already dirtied (`ds_dirty`), abortVerifyReq must fall back to resetState
    // instead of keeping stale stage rows, and Request.park must drop any open verify snapshot before parking.
    try beginVerifyReq(m, &req0, 3);
    req0.state.?.verify.?.ds_dirty = true;
    abortVerifyReq(m, &req0);
    try testing.expect(req0.state == null);

    m.serves_rows = false;
    req1.state.?.n = 2;
    try beginVerifyReq(m, &req1, 2);
    try testing.expect(req1.state.?.verify != null);
    req1.park();
    try testing.expect(req1.state == null);
    try testing.expect(m.dec_state != null);
    try testing.expect(m.dec_state.?.verify == null);
}

test "dsv41 Request.dropState clears pipeDrain error latch on drain_fault and faulted async pipe wait" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const m = try testing.allocator.create(Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{ .layers = 0, .window = 4, .n_mtp = 0, .dim = 2, .eps = 1e-6 },
        .on_engine = false,
        .serves_rows = true,
        .act = .float32,
        .qat_on = false,
        .embed = .{ .w = none },
        .head = .{ .w = none },
        .norm = none,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
    };
    defer m.deinit();

    var req0: Request = .{ .model = m };
    defer req0.deinit();
    req0.state = .{ .gpa = testing.allocator, .n = 2, .layers = try testing.allocator.alloc(LState, 0) };
    m.drain_fault = error.OutOfMemory;
    defer m.drain_fault = null;
    req0.dropState();
    m.drain_fault = null;
    try testing.expect(req0.state == null);
    try testing.expect(!mlx.errorPending());

    var req1: Request = .{ .model = m };
    defer req1.deinit();
    req1.state = .{ .gpa = testing.allocator, .n = 2, .layers = try testing.allocator.alloc(LState, 0) };
    const inflight = try mlx.newData(&[_]f32{1.0}, &[_]c_int{1}, .float32);
    try testing.expect(m.pipe.push(2, inflight) == null);
    mlx.armLatchingFaultForTest(1);
    defer mlx.armLatchingFaultForTest(0);
    req1.dropState();
    const fired = mlx.latchingFaultFiredForTest();
    mlx.armLatchingFaultForTest(0);
    try testing.expect(fired);
    try testing.expectEqual(@as(usize, 0), m.pipe.n);
    try testing.expect(req1.state == null);
    try testing.expect(!mlx.errorPending());
}
