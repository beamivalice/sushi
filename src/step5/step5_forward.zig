//! Step-5-Preview Cooler-only forward engine (attention, DSA indexer, dense MLP, MoE, and per-layer entry).
//!
//! Reference semantics verified from Step-5-Preview-BF16 `inference/{model,kernel}.py`:
//! - Residual stream stays **FP32** across all layers (`residual = embed_tokens(ids).float()`).
//! - `input_layernorm` and `post_attention_layernorm` normalize FP32 `residual` directly with `(1.0 + w.float())`,
//!   casting to **BF16** (`narrow_in = false`). Only final `model.norm` narrows `residual` to BF16 first (`narrow_in = true`).
//! - Attention (`3 sliding : 1 full`, GQA): packed QKV -> per-head `q_norm`/`k_norm` -> BF16 -> NeoX partial RoPE -> BF16
//!   -> sliding ring or DSA sparse region attention -> pre-`o_proj` sigmoid head gate -> `o_proj` -> FP32 residual add.
//! - Dense MLP & shared expert: post-SiLU `clamped_swiglu(7.0)` (`min(silu(gate), limit) * clamp(up, -limit, limit)` -> BF16).
//! - MoE: FP32 router (`sigmoid + router_bias`, `weights = (s + b) - b`, renorm `1e-20`, `* scaling_factor`),
//!   BF16 multi-vector expert GEMV (`step5_expert_mv`), slot-order FP32 accumulate -> BF16, FP32 combine with `share_expert`.
const std = @import("std");
const api = @import("../tensor/api.zig");
const mlx_pages = @import("../tensor_pages.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const exl3 = @import("sushi_trellis");
const step5_config = @import("step5_config.zig");
const step5_norm = @import("step5_norm.zig");
const step5_rope = @import("step5_rope.zig");
const step5_route = @import("step5_route.zig");
const step5_index = @import("step5_index.zig");
const step5_attn = @import("step5_attn.zig");
const step5_kv = @import("step5_kv.zig");
const step5_store = @import("step5_store.zig");
const step5_offload = @import("step5_offload.zig");
const step5_stq = @import("step5_stq.zig");
const step5_expert_mv = @import("step5_expert_mv.zig");
const Arr = api.Arr;

/// Test seam: toggle custom Metal kernels vs pure stock-op reference path on GPU streams.
pub var kernels_on: bool = true;

/// Maximum concurrent request slots joined in one tick (decoupled from the 32-row grouped verify ceiling).
pub const max_joined_slots: usize = 16;

/// Maximum concurrent decode rows joined in one tick (32 with NAX matrix units, 8 on SIMD).
pub fn joinedRowsMax() c_int {
    return exl3.project_rows.rowsMax(.{ .exact = true, .wide = true });
}

/// Widest solo speculative verify window (pending `t1` + up to 3 MTP drafts).
pub const verify_rows_max: c_int = 4;

/// Fair per-slot verify width budget for `slots` concurrent requests under `cap` joined rows and `drafts` MTP layers.
pub fn groupRows(drafts: usize, cap: usize, slots: usize) usize {
    if (drafts == 0 or slots < 2 or cap < slots) return 1;
    return @min(@min(drafts + 1, @as(usize, @intCast(verify_rows_max))), cap / slots);
}

fn useGpuKernels(o: *const Ops) bool {
    return kernels_on and api.streamIsGpu(o.s);
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

// ── Weights & Tap Structs ────────────────────────────────────────────────────────────────────────

/// A trunk linear projection (`[out, in]` BF16 weight or STQ trellis bank).
pub const Lin = step5_stq.Lin;

pub const DenseMlp = struct {
    gate: Lin,
    up: Lin,
    down: Lin,
};

pub const Moe = struct {
    gate: Arr,
    router_bias: ?Arr = null,
    gate_proj: Arr,
    up_proj: Arr,
    down_proj: Arr,
    share: DenseMlp,
};

pub const Indexer = struct {
    q: Lin,
    q_norm: Arr,
    k: Lin,
    k_norm_w: Arr,
    k_norm_b: Arr,
    z: Lin,
    /// `sparse_indexer_w.weight` `[num_heads, hidden]` F32 (rounded to BF16 before linear per `kernel.py:1995`).
    w: Arr,
    /// Optional pre-cast BF16 copy of `w` (`[num_heads, hidden]` BF16) populated at load to avoid per-token casts.
    w_bf16: ?Arr = null,
};

pub const Attn = struct {
    /// Optional packed `[q_size + 2 * kv_size, hidden]` BF16 weight (assembled at load for dense BF16 layers).
    qkv: ?Arr = null,
    /// Optional packed `[2 * kv_size, hidden]` BF16 weight (assembled at load when `q` is STQ and `k`/`v` are BF16).
    kv_packed: ?Arr = null,
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    g: ?Lin = null,
    q_norm: Arr,
    k_norm: Arr,
    indexer: ?Indexer = null,
};

pub const Ffn = union(enum) {
    dense: DenseMlp,
    moe: Moe,
};

pub const Layer = struct {
    idx: usize,
    input_norm: Arr,
    post_norm: Arr,
    attn: Attn,
    /// Precomputed `inv_freq` `[rotary_span / 2]` FP32 for attention Q/K RoPE.
    attn_inv_freq: Arr,
    /// Precomputed `inv_freq` `[rope_dim / 2]` FP32 for sparse indexer Q/K RoPE (when sparse).
    idx_inv_freq: ?Arr = null,
    ffn: Ffn,
};

/// Calibration tap points for `step5_layer_major.zig` (STQ/AWQ/Hessian capture).
pub const TapKind = enum {
    attn_in,
    o_in,
    ffn_in,
    shared_act,
    head_in,
};

pub const Tap = struct {
    ctx: *anyopaque,
    input: *const fn (ctx: *anyopaque, layer: usize, kind: TapKind, x: Arr) anyerror!void,
    routes: *const fn (ctx: *anyopaque, layer: usize, picks: []const u32, weights: Arr) anyerror!void,
    expert_act: *const fn (ctx: *anyopaque, layer: usize, act: Arr, experts: []const u32) anyerror!void,
};

pub const At = struct {
    tap: *const Tap,
    layer: usize,

    pub fn input(at: ?At, kind: TapKind, x: Arr) !void {
        if (at) |a| try a.tap.input(a.tap.ctx, a.layer, kind, x);
    }
};

/// Optional per-layer debug captures for oracle verification (arrays owned by caller's `Ops` arena).
pub const LayerDebug = struct {
    /// Attention output before residual add `[T, hidden]` F32.
    attn_out: ?Arr = null,
    /// Feed-forward output before residual add `[T, hidden]` F32 (`mlp` or `moe + share_expert`).
    mlp_out: ?Arr = null,
    /// Post-layer FP32 residual `[T, hidden]` F32.
    layer_out: ?Arr = null,
    /// MoE router picks `[T, top_k]` U32.
    router_ids: ?Arr = null,
    /// MoE router weights `[T, top_k]` F32.
    router_weights: ?Arr = null,
    /// DSA completed FP8 E4M3fn summaries `[R_comp, 1, D_p]` U8.
    summary_fp8: ?Arr = null,
    /// DSA selected logical region IDs `[G, T, topk + 1]` I32 (`-1` padded, current region appended).
    topk_regions: ?Arr = null,
};

// ── Primitive Helpers ────────────────────────────────────────────────────────────────────────────

/// `a · b` with each of `a`'s `2..=verify_rows_max` rows computed as its own 1-row `gemv` product,
/// matching `mmByRow` so every verify row matches 1-row decode bit-for-bit instead of switching
/// to `gemv_wide` (BF16) / `steel` (F32) with a different K-reduction order.
pub fn mmByRow(o: *Ops, a: Arr, b: Arr) !Arr {
    const t = api.getShape(a)[0];
    if (t < 2 or t > verify_rows_max) return o.binary(.mm, a, b);
    const tu: usize = @intCast(t);
    var rows: [verify_rows_max]Arr = undefined;
    for (0..tu) |r| {
        const ri: c_int = @intCast(r);
        rows[r] = try o.binary(.mm, try o.slice(a, 0, ri, ri + 1), b);
    }
    return o.concat(rows[0..tu], 0);
}

pub fn linearBf16(o: *Ops, x: Arr, lin: Lin) !Arr {
    if (lin.stq) |bank| return step5_stq.applyStored(o, x, bank);
    const xb = if (api.dtype(x) == .bfloat16) x else try o.cast(x, .bfloat16);
    return mmByRow(o, xb, try o.transpose(lin.w, &.{ 1, 0 }));
}

pub fn linearF32(o: *Ops, x: Arr, lin: Lin, lm_head_nax: bool) !Arr {
    if (lin.stq) |bank| return step5_stq.applyWith(o, x, bank, lm_head_nax);
    const xb = if (api.dtype(x) == .bfloat16) x else try o.cast(x, .bfloat16);
    return o.cast(try mmByRow(o, xb, try o.transpose(lin.w, &.{ 1, 0 })), .float32);
}

pub const Routed = struct {
    picks: Arr,
    weights: Arr,
    slots: ?Arr = null,
};

/// Dynamic DSA prefill score span keeping `[G * span, n_comp]` FP32 score scratch <= 64 MiB up to 1M context.
pub fn dsaScoreSpan(g: usize, n_comp: usize) usize {
    const max_elems: usize = 16 * 1024 * 1024;
    return std.math.clamp(max_elems / @max(@as(usize, 1), g * @max(n_comp, 1)), 1, 256);
}

fn readHostPicks(o: *Ops, picks: Arr, result: ?u32, eval_always: bool) ![]const u32 {
    const c = if (api.dtype(picks) == .uint32) try o.contiguous(picks) else try o.contiguous(try o.cast(picks, .uint32));
    if (eval_always or !api.isStream(o.s)) try api.eval(c);
    return if (result) |experts|
        try api.hostResult(u32, c, experts)
    else
        (try api.data(u32, c))[0..api.size(c)];
}

fn copyPicksInto(gpa: std.mem.Allocator, out: *std.ArrayList(u32), raw: []const u32) ![]u32 {
    out.clearRetainingCapacity();
    try out.ensureTotalCapacity(gpa, raw.len);
    out.items.len = raw.len;
    @memcpy(out.items, raw);
    return out.items;
}

/// Reads router picks `[T, k]` as flat host u32 ids (dry-safe when `result` = expert count is given).
pub fn hostPicks(gpa: std.mem.Allocator, o: *Ops, picks: Arr, result: ?u32) ![]u32 {
    const raw = try readHostPicks(o, picks, result, true);
    const out = try gpa.alloc(u32, raw.len);
    @memcpy(out, raw);
    return out;
}

pub fn hostPicksInto(gpa: std.mem.Allocator, out: *std.ArrayList(u32), o: *Ops, picks: Arr, result: ?u32) ![]u32 {
    return copyPicksInto(gpa, out, try readHostPicks(o, picks, result, true));
}

pub fn hostPicksAsyncInto(gpa: std.mem.Allocator, out: *std.ArrayList(u32), o: *Ops, picks: Arr, result: ?u32) ![]u32 {
    return copyPicksInto(gpa, out, try readHostPicks(o, picks, result, false));
}

/// Allocates a zero-initialized `[rows, cols]` FP32 ring buffer for multi-group streamed MoE accumulation.
pub fn placedZeros(s: api.Stream, rows: c_int, cols: c_int) !Arr {
    if (api.isStream(s)) {
        var out = (try mlx_pages.ringBuffer(&.{ rows, cols }, .float32, s)).array;
        errdefer api.free(out);
        const z = try api.zeros(&.{ rows, cols }, .float32);
        defer api.free(z);
        const written = blk: {
            var up = api.empty();
            errdefer api.free(up);
            break :blk try mlx_pages.InPlace.adopt(out, .ring).write(&up, z, &.{ 0, 0 }, &.{ rows, cols }, s);
        };
        api.free(out);
        out = written.array;
        try written.landed(s);
        return out;
    }
    return api.zeros(&.{ rows, cols }, .float32);
}

/// Writes `val` `[rows, cols]` FP32 into `dst.*` in place.
pub fn landRowsAsync(s: api.Stream, dst: *Arr, val: Arr) !void {
    const sh = api.getShape(val);
    if (api.isStream(s)) {
        const written = blk: {
            var up = api.empty();
            errdefer api.free(up);
            break :blk try mlx_pages.InPlace.adopt(dst.*, .ring).write(&up, val, &.{ 0, 0 }, &.{ sh[0], sh[1] }, s);
        };
        api.free(dst.*);
        dst.* = written.array;
        try written.landed(s);
    } else {
        try api.set(dst, val);
    }
}

/// Zero-centered `Step5RMSNorm`: `x * rsqrt(mean(x^2) + eps) * (1.0 + w.float())` -> `out_dt`.
pub fn rmsNorm(o: *Ops, x: Arr, w: Arr, eps: f32, narrow_in: bool, out_dt: api.Dtype) !Arr {
    if (useGpuKernels(o) and step5_norm.rmsApplies(o.s, x, w)) {
        return o.own(try step5_norm.rms(o.s, x, w, eps, 1.0, narrow_in, out_dt));
    }
    var xf = if (narrow_in)
        try o.cast(try o.cast(x, .bfloat16), .float32)
    else
        try o.cast(x, .float32);
    const mean_sq = try o.reduce(try o.binary(.mul, xf, xf), -1, true, true);
    const inv = try o.unary(.rsqrt, try o.binary(.add, mean_sq, try o.scalar(eps, .float32)));
    const wf = try o.binary(.add, try o.cast(w, .float32), try o.scalar(1.0, .float32));
    xf = try o.binary(.mul, try o.binary(.mul, xf, inv), wf);
    return o.cast(xf, out_dt);
}

/// Post-SiLU `clamped_swiglu`: `min(silu(gate.float()), limit) * clamp(up.float(), -limit, limit)` -> BF16.
pub fn clampedSwiglu(o: *Ops, gate: Arr, up: Arr, limit: f32) !Arr {
    if (useGpuKernels(o) and step5_norm.clampedSwigluApplies(o.s, gate, up)) {
        return o.own(try step5_norm.clampedSwiglu(o.s, try o.contiguous(gate), try o.contiguous(up), limit, .bfloat16));
    }
    const gf = try o.cast(gate, .float32);
    const uf = try o.cast(up, .float32);
    const silu = try o.binary(.mul, gf, try o.unary(.sigmoid, gf));
    const lim_hi = try o.scalar(limit, .float32);
    const lim_lo = try o.scalar(-limit, .float32);
    const act = try o.binary(.min, silu, lim_hi);
    const bnd = try o.binary(.max, try o.binary(.min, uf, lim_hi), lim_lo);
    return o.cast(try o.binary(.mul, act, bnd), .bfloat16);
}

/// Fused dense MLP (`Step5MLP`): `down(clamped_swiglu(gate(x), up(x), limit))` -> `[T, H]` BF16.
pub fn forwardDenseMlp(o: *Ops, x: Arr, mlp: DenseMlp, limit: f32, at: ?At) !Arr {
    const exact = api.engine.exactF32();
    defer exact.end();
    const g = try linearBf16(o, x, mlp.gate);
    const u = try linearBf16(o, x, mlp.up);
    const act = try clampedSwiglu(o, g, u, limit);
    try At.input(at, .shared_act, act);
    return linearBf16(o, act, mlp.down);
}

// ── Layer Forward ────────────────────────────────────────────────────────────────────────────────

pub const PostAttn = struct {
    residual_mid: Arr,
    ffn_in: Arr,
};

/// Pre-attention zero-centered RMSNorm (FP32 residual -> BF16 normed).
pub fn preAttn(o: *Ops, cfg: *const step5_config.Config, layer: *const Layer, residual_in: Arr, at: ?At) !Arr {
    const attn_in = try rmsNorm(o, residual_in, layer.input_norm, cfg.rms_norm_eps, false, .bfloat16);
    try At.input(at, .attn_in, attn_in);
    return attn_in;
}

/// Fused FP32 residual add + `post_attention_layernorm` (FP32 residual_mid -> BF16 ffn_in).
pub fn postAttn(o: *Ops, cfg: *const step5_config.Config, layer: *const Layer, residual_in: Arr, attn_out: Arr, at: ?At) !PostAttn {
    const eps = cfg.rms_norm_eps;
    const use_gpu = useGpuKernels(o);
    var residual_mid: Arr = undefined;
    var ffn_in: Arr = undefined;
    if (use_gpu and step5_norm.addRmsApplies(o.s, residual_in, attn_out, null, layer.post_norm)) {
        const ar = try step5_norm.addRms(
            o.s,
            try o.contiguous(residual_in),
            try o.contiguous(attn_out),
            null,
            layer.post_norm,
            eps,
            1.0,
            false,
            .bfloat16,
        );
        residual_mid = try o.own(ar.residual);
        ffn_in = try o.own(ar.normed);
    } else {
        residual_mid = try o.binary(.add, residual_in, try o.cast(attn_out, .float32));
        ffn_in = try rmsNorm(o, residual_mid, layer.post_norm, eps, false, .bfloat16);
    }
    try At.input(at, .ffn_in, ffn_in);
    return .{ .residual_mid = residual_mid, .ffn_in = ffn_in };
}

/// Executes one Step-5 decoder layer on FP32 `residual_in [T, H]`, returning FP32 `residual_out [T, H]`.
pub fn forwardLayer(
    o: *Ops,
    gpa: std.mem.Allocator,
    cfg: *const step5_config.Config,
    layer: *const Layer,
    residual_in: Arr,
    state: *step5_store.LayerState,
    pos: usize,
    at: ?At,
    dbg: ?*LayerDebug,
) !Arr {
    const attn_in = try preAttn(o, cfg, layer, residual_in, at);
    const attn_out = try forwardAttn(o, gpa, cfg, layer, attn_in, state, pos, at, dbg);
    if (dbg) |d| d.attn_out = try o.cast(attn_out, .float32);

    const mid = try postAttn(o, cfg, layer, residual_in, attn_out, at);

    // 4. Feed-forward (Dense MLP or MoE + Shared Expert) + FP32 residual add.
    const residual_out = switch (layer.ffn) {
        .dense => |mlp| blk: {
            const mlp_out = try forwardDenseMlp(o, mid.ffn_in, mlp, cfg.swigluLimit(layer.idx), at);
            const mlp_f32 = try o.cast(mlp_out, .float32);
            if (dbg) |d| d.mlp_out = mlp_f32;
            break :blk try o.binary(.add, mid.residual_mid, mlp_f32);
        },
        .moe => |moe| blk: {
            const combined = try forwardMoe(o, gpa, cfg, layer.idx, moe, mid.ffn_in, at, dbg);
            if (dbg) |d| d.mlp_out = combined;
            break :blk try o.binary(.add, mid.residual_mid, combined);
        },
    };
    if (dbg) |d| d.layer_out = residual_out;
    return residual_out;
}

/// Final `model.norm` (`model.py:2199`: narrows FP32 residual to BF16 FIRST!) + `lm_head`.
pub fn forwardHead(
    o: *Ops,
    cfg: *const step5_config.Config,
    residual: Arr,
    final_norm: Arr,
    lm_head: Lin,
    all_logits: bool,
    at: ?At,
) !Arr {
    return forwardHeadWith(o, cfg, residual, final_norm, lm_head, all_logits, false, false, at);
}

pub fn forwardHeadWith(
    o: *Ops,
    cfg: *const step5_config.Config,
    residual: Arr,
    final_norm: Arr,
    lm_head: Lin,
    all_logits: bool,
    hidden_last: bool,
    lm_head_nax: bool,
    at: ?At,
) !Arr {
    const sh = api.getShape(residual);
    const t = sh[0];
    const target = if (!all_logits and t > 1 and at == null)
        try o.slice(residual, 0, t - 1, t)
    else
        residual;
    const normed = try rmsNorm(o, target, final_norm, cfg.rms_norm_eps, true, .bfloat16);
    try At.input(at, .head_in, normed);
    const to_head = if (!all_logits and t > 1 and at != null)
        try o.slice(normed, 0, t - 1, t)
    else
        normed;
    if (hidden_last) return o.cast(to_head, .float32);
    return linearF32(o, to_head, lm_head, lm_head_nax);
}

// ── Attention & DSA ──────────────────────────────────────────────────────────────────────────────

const QkvTriplet = struct { q: Arr, k: Arr, v: Arr };

fn computeQkvRope(
    o: *Ops,
    gpa: std.mem.Allocator,
    cfg: *const step5_config.Config,
    layer: *const Layer,
    normed: Arr,
    pos: usize,
    use_gpu: bool,
) !QkvTriplet {
    const sh = api.getShape(normed);
    const t: usize = @intCast(sh[0]);
    const hq: usize = cfg.num_attention_heads;
    const g: usize = cfg.num_attention_groups;
    const d: usize = cfg.head_dim;
    const rot_span: usize = cfg.rotarySpan(layer.idx);
    const half: usize = rot_span / 2;
    const eps = cfg.rms_norm_eps;
    const attn = layer.attn;

    if (use_gpu) {
        if (attn.qkv) |qkv_w| {
            const qkv = try linearBf16(o, normed, .{ .w = qkv_w });
            const res = try step5_rope.qknormRope(
                o.s,
                try o.contiguous(qkv),
                attn.q_norm,
                attn.k_norm,
                layer.attn_inv_freq,
                ci(pos),
                ci(hq),
                ci(g),
                ci(d),
                ci(half),
                eps,
            );
            return .{
                .q = try o.own(res.q),
                .k = try o.own(res.k),
                .v = try o.own(res.v),
            };
        }
        const q_raw = try linearBf16(o, normed, attn.q);
        var k_raw: Arr = undefined;
        var v_raw: Arr = undefined;
        if (attn.kv_packed) |kv_w| {
            const kv_dim: c_int = ci(g * d);
            const kv_raw = try linearBf16(o, normed, .{ .w = kv_w });
            k_raw = try o.slice(kv_raw, 1, 0, kv_dim);
            v_raw = try o.contiguous(try o.slice(kv_raw, 1, kv_dim, 2 * kv_dim));
        } else {
            k_raw = try linearBf16(o, normed, attn.k);
            v_raw = try linearBf16(o, normed, attn.v);
        }
        const pv = [_]c_int{ci(pos)};
        return .{
            .q = try o.own(try step5_rope.headNormRope(o.s, try o.contiguous(q_raw), attn.q_norm, layer.attn_inv_freq, &pv, false, ci(hq), ci(d), ci(half), eps)),
            .k = try o.own(try step5_rope.headNormRope(o.s, try o.contiguous(k_raw), attn.k_norm, layer.attn_inv_freq, &pv, false, ci(g), ci(d), ci(half), eps)),
            .v = try o.reshape(v_raw, &.{ ci(t), ci(g), ci(d) }),
        };
    }

    var q_2d: Arr = undefined;
    var k_2d: Arr = undefined;
    var v_2d: Arr = undefined;
    if (attn.qkv) |qkv_w| {
        const q_dim: c_int = ci(hq * d);
        const kv_dim: c_int = ci(g * d);
        const qkv = try linearBf16(o, normed, .{ .w = qkv_w });
        q_2d = try o.contiguous(try o.slice(qkv, 1, 0, q_dim));
        k_2d = try o.contiguous(try o.slice(qkv, 1, q_dim, q_dim + kv_dim));
        v_2d = try o.contiguous(try o.slice(qkv, 1, q_dim + kv_dim, q_dim + 2 * kv_dim));
    } else if (attn.kv_packed) |kv_w| {
        const kv_dim: c_int = ci(g * d);
        q_2d = try linearBf16(o, normed, attn.q);
        const kv_raw = try linearBf16(o, normed, .{ .w = kv_w });
        k_2d = try o.contiguous(try o.slice(kv_raw, 1, 0, kv_dim));
        v_2d = try o.contiguous(try o.slice(kv_raw, 1, kv_dim, 2 * kv_dim));
    } else {
        q_2d = try linearBf16(o, normed, attn.q);
        k_2d = try linearBf16(o, normed, attn.k);
        v_2d = try linearBf16(o, normed, attn.v);
    }
    const q_raw = try o.reshape(q_2d, &.{ ci(t), ci(hq), ci(d) });
    const k_raw = try o.reshape(k_2d, &.{ ci(t), ci(g), ci(d) });
    const v_raw = try o.reshape(v_2d, &.{ ci(t), ci(g), ci(d) });
    const qn = try rmsNorm3dRef(o, q_raw, attn.q_norm, eps);
    const kn = try rmsNorm3dRef(o, k_raw, attn.k_norm, eps);
    return .{
        .q = try neoxRopeRef(o, gpa, qn, layer.attn_inv_freq, pos, rot_span),
        .k = try neoxRopeRef(o, gpa, kn, layer.attn_inv_freq, pos, rot_span),
        .v = v_raw,
    };
}

fn computeQkvRopeJoined(
    o: *Ops,
    gpa: std.mem.Allocator,
    cfg: *const step5_config.Config,
    layer: *const Layer,
    normed: Arr,
    positions: []const c_int,
    use_gpu: bool,
) !QkvTriplet {
    const max_rows: usize = @intCast(exl3.project_rows.NAX_ROWS_MAX);
    const total_rows = positions.len;
    const hq: usize = cfg.num_attention_heads;
    const g: usize = cfg.num_attention_groups;
    const d: usize = cfg.head_dim;
    const rot_span: usize = cfg.rotarySpan(layer.idx);
    const half: usize = rot_span / 2;
    const eps = cfg.rms_norm_eps;
    const attn = layer.attn;

    if (use_gpu) {
        if (attn.qkv) |qkv_w| {
            const qkv = try linearBf16(o, normed, .{ .w = qkv_w });
            const res = try step5_rope.qknormRopePerRow(
                o.s,
                try o.contiguous(qkv),
                attn.q_norm,
                attn.k_norm,
                layer.attn_inv_freq,
                positions,
                ci(hq),
                ci(g),
                ci(d),
                ci(half),
                eps,
            );
            return .{
                .q = try o.own(res.q),
                .k = try o.own(res.k),
                .v = try o.own(res.v),
            };
        }
        const q_raw = try linearBf16(o, normed, attn.q);
        var k_raw: Arr = undefined;
        var v_raw: Arr = undefined;
        if (attn.kv_packed) |kv_w| {
            const kv_dim: c_int = ci(g * d);
            const kv_raw = try linearBf16(o, normed, .{ .w = kv_w });
            k_raw = try o.slice(kv_raw, 1, 0, kv_dim);
            v_raw = try o.contiguous(try o.slice(kv_raw, 1, kv_dim, 2 * kv_dim));
        } else {
            k_raw = try linearBf16(o, normed, attn.k);
            v_raw = try linearBf16(o, normed, attn.v);
        }
        return .{
            .q = try o.own(try step5_rope.headNormRope(o.s, try o.contiguous(q_raw), attn.q_norm, layer.attn_inv_freq, positions, true, ci(hq), ci(d), ci(half), eps)),
            .k = try o.own(try step5_rope.headNormRope(o.s, try o.contiguous(k_raw), attn.k_norm, layer.attn_inv_freq, positions, true, ci(g), ci(d), ci(half), eps)),
            .v = try o.reshape(v_raw, &.{ ci(total_rows), ci(g), ci(d) }),
        };
    }

    var q_2d: Arr = undefined;
    var k_2d: Arr = undefined;
    var v_2d: Arr = undefined;
    if (attn.qkv) |qkv_w| {
        const q_dim: c_int = ci(hq * d);
        const kv_dim: c_int = ci(g * d);
        const qkv = try linearBf16(o, normed, .{ .w = qkv_w });
        q_2d = try o.contiguous(try o.slice(qkv, 1, 0, q_dim));
        k_2d = try o.contiguous(try o.slice(qkv, 1, q_dim, q_dim + kv_dim));
        v_2d = try o.contiguous(try o.slice(qkv, 1, q_dim + kv_dim, q_dim + 2 * kv_dim));
    } else if (attn.kv_packed) |kv_w| {
        const kv_dim: c_int = ci(g * d);
        q_2d = try linearBf16(o, normed, attn.q);
        const kv_raw = try linearBf16(o, normed, .{ .w = kv_w });
        k_2d = try o.contiguous(try o.slice(kv_raw, 1, 0, kv_dim));
        v_2d = try o.contiguous(try o.slice(kv_raw, 1, kv_dim, 2 * kv_dim));
    } else {
        q_2d = try linearBf16(o, normed, attn.q);
        k_2d = try linearBf16(o, normed, attn.k);
        v_2d = try linearBf16(o, normed, attn.v);
    }
    const q_raw = try o.reshape(q_2d, &.{ ci(total_rows), ci(hq), ci(d) });
    const k_raw = try o.reshape(k_2d, &.{ ci(total_rows), ci(g), ci(d) });
    const v_raw = try o.reshape(v_2d, &.{ ci(total_rows), ci(g), ci(d) });
    const qn = try rmsNorm3dRef(o, q_raw, attn.q_norm, eps);
    const kn = try rmsNorm3dRef(o, k_raw, attn.k_norm, eps);
    var q_parts: [max_rows]Arr = undefined;
    var k_parts: [max_rows]Arr = undefined;
    for (0..total_rows) |i| {
        const ri: c_int = @intCast(i);
        q_parts[i] = try neoxRopeRef(o, gpa, try o.slice(qn, 0, ri, ri + 1), layer.attn_inv_freq, @intCast(positions[i]), rot_span);
        k_parts[i] = try neoxRopeRef(o, gpa, try o.slice(kn, 0, ri, ri + 1), layer.attn_inv_freq, @intCast(positions[i]), rot_span);
    }
    return .{
        .q = if (total_rows == 1) q_parts[0] else try o.concat(q_parts[0..total_rows], 0),
        .k = if (total_rows == 1) k_parts[0] else try o.concat(k_parts[0..total_rows], 0),
        .v = v_raw,
    };
}

fn dispatchSparseSlabAttn(
    o: *Ops,
    rt: *const step5_offload.Runtime,
    q: Arr,
    phys_packed: Arr,
    counts: Arr,
    n_kv: usize,
    scale: f32,
) !Arr {
    if (rt.layout.isQuant()) {
        return o.own(try step5_attn.sparseRegionsSlabQuant(
            o.s,
            try o.contiguous(q),
            rt.slab_pool_arr,
            phys_packed,
            try o.contiguous(counts),
            ci(n_kv),
            ci(rt.n_slabs),
            rt.layout,
            scale,
        ));
    }
    return o.own(try step5_attn.sparseRegionsSlab(
        o.s,
        try o.contiguous(q),
        rt.slab_pool_arr,
        phys_packed,
        try o.contiguous(counts),
        ci(n_kv),
        ci(rt.n_slabs),
        rt.layout,
        scale,
    ));
}

fn forwardSparseOffloadAttn(
    o: *Ops,
    gpa: std.mem.Allocator,
    cfg: *const step5_config.Config,
    layer: *const Layer,
    normed: Arr,
    dsa: *step5_store.DsaState,
    pos: usize,
    t: usize,
    scale: f32,
    use_gpu: bool,
    dbg: ?*LayerDebug,
) !Arr {
    const off = &dsa.offload.?;
    const rt = off.rt;
    const attn = layer.attn;
    const idx = attn.indexer orelse return error.Step5MissingIndexer;
    const sc = cfg.sparse_config;
    const g: usize = cfg.num_attention_groups;
    const dp: usize = sc.proxy_dim;
    const h_idx: usize = sc.num_heads;
    const hpg_idx: usize = sc.headsPerGroup();
    const rsize: usize = sc.region_block_size;
    const topk: usize = sc.topk;
    const idx_half: usize = if (sc.use_rope) sc.rope_dim / 2 else 0;
    const idx_inv = layer.idx_inv_freq orelse return error.Step5MissingIndexer;
    const eps = cfg.rms_norm_eps;

    const est_comp = @max(dsa.completeRegions(), (dsa.pos + t) / rsize);
    const span_cap = rt.cappedPrefillSpan(dsaScoreSpan(g, est_comp));
    const can_overlap = use_gpu and dbg == null and t <= step5_offload.max_overlap_tokens and t <= span_cap;

    if (can_overlap) {
        // 1. Pre-allocate pinned tail slab(s) for `[pos .. pos + t)` BEFORE signaling CPU resolver.
        const prep = try dsa.prepareTailSlabs(t, o.s);

        // 2. Reordered ExactIndexer BEFORE QKV+RoPE (zero dependency on `k_new`; `appendIndex` precedes `scoreRegions`).
        const iq_raw = try linearBf16(o, normed, idx.q);
        const ik_raw = try linearBf16(o, normed, idx.k);
        const iz = try linearBf16(o, normed, idx.z);
        const pv = [_]c_int{ci(pos)};
        const iq = try o.own(try step5_index.normRope(o.s, try o.contiguous(iq_raw), idx.q_norm, null, idx_inv, &pv, false, ci(h_idx), ci(dp), ci(idx_half), eps, 1.0, false));
        const ik = try o.own(try step5_index.normRope(o.s, try o.contiguous(ik_raw), idx.k_norm_w, idx.k_norm_b, idx_inv, &pv, false, 1, ci(dp), ci(idx_half), eps, 0.0, true));
        try dsa.appendIndex(ik, iz, o.s, true);

        const n_comp = dsa.completeRegions();
        const iw_bf = idx.w_bf16 orelse try o.cast(idx.w, .bfloat16);
        const w_lin = try o.cast(try mmByRow(o, normed, try o.transpose(iw_bf, &.{ 1, 0 })), .float32);
        const w_scale = try o.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(hpg_idx))), .float32);
        const weights = try o.contiguous(try o.binary(.mul, w_lin, w_scale));

        const scores = if (n_comp > 0) blk: {
            const sf = try dsa.readSummariesFp8(o);
            break :blk try o.own(try step5_index.scoreRegions(
                o.s,
                try o.contiguous(iq),
                try o.contiguous(sf),
                weights,
                &pv,
                false,
                ci(g),
                ci(hpg_idx),
                ci(dp),
                ci(rsize),
            ));
        } else try o.zeros(&.{ ci(g * t), 1 }, .float32);
        const sel = try step5_index.selectRegions(
            o.s,
            scores,
            &pv,
            false,
            ci(t),
            ci(g),
            ci(rsize),
            ci(n_comp),
            ci(topk),
        );
        const packed_regions = try o.own(sel.packed_regions);
        const counts = try o.own(sel.counts);

        // 3. Emit `encodeExternalSignal(ev_gpu_step, seq)` — CPU listener resolves LRU + P0 pread-W16 in parallel.
        const page_count: u32 = @intCast((pos + t + rsize - 1) / rsize);
        var win = try rt.scheduleResolve(&.{.{
            .req_slot = off.req_slot,
            .sparse_layer = off.sparse_layer,
            .rows = @intCast(t),
            .page_count = page_count,
            .tap_arr = packed_regions,
            .counts_arr = counts,
        }});
        defer win.deinit();

        // 4. Encoder 1 (overlapping CPU resolution): QKV + QK-Norm + RoPE + `appendKvSlab` into pinned tail slab(s).
        const qkv = try computeQkvRope(o, gpa, cfg, layer, normed, pos, true);
        try dsa.appendKvOffloadPrepared(qkv.k, qkv.v, o.s, prep, win.seq);

        // 5. Dual-path wait (`ev_cpu_ready >= win.seq`): Metal 4 Split-CB / Metal 3 Two-Encoder Same-CB.
        try rt.waitReady(&win);

        // 6. Encoder 2: slab-gathered sparse attention with bit-exact logical `n_kv = dsa.pos`.
        return dispatchSparseSlabAttn(o, rt, qkv.q, win.phys_arrs[0], counts, dsa.pos, scale);
    }

    // Wide prefill / debug path: QKV + chunked offload append -> Indexer -> spanned resolve + slab attention.
    const qkv = try computeQkvRope(o, gpa, cfg, layer, normed, pos, use_gpu);
    try dsa.appendKvOffloadChunked(qkv.k, qkv.v, o.s);

    const iq_raw = try linearBf16(o, normed, idx.q);
    const ik_raw = try linearBf16(o, normed, idx.k);
    const iz = try linearBf16(o, normed, idx.z);
    var iq: Arr = undefined;
    var ik: Arr = undefined;
    if (use_gpu) {
        const pv = [_]c_int{ci(pos)};
        iq = try o.own(try step5_index.normRope(o.s, try o.contiguous(iq_raw), idx.q_norm, null, idx_inv, &pv, false, ci(h_idx), ci(dp), ci(idx_half), eps, 1.0, false));
        ik = try o.own(try step5_index.normRope(o.s, try o.contiguous(ik_raw), idx.k_norm_w, idx.k_norm_b, idx_inv, &pv, false, 1, ci(dp), ci(idx_half), eps, 0.0, true));
    } else {
        iq = try idxNormRopeRef(o, gpa, iq_raw, idx.q_norm, null, idx_inv, pos, h_idx, dp, idx_half, eps, 1.0, false);
        ik = try idxNormRopeRef(o, gpa, ik_raw, idx.k_norm_w, idx.k_norm_b, idx_inv, pos, 1, dp, idx_half, eps, 0.0, true);
    }
    try dsa.appendIndex(ik, iz, o.s, use_gpu);

    const n_comp = dsa.completeRegions();
    if (dbg) |db| if (n_comp > 0) {
        const sf = try dsa.readSummariesFp8(o);
        db.summary_fp8 = try o.reshape(sf, &.{ ci(n_comp), 1, ci(dp) });
    };
    const iw_bf = idx.w_bf16 orelse try o.cast(idx.w, .bfloat16);
    const w_lin = try o.cast(try mmByRow(o, normed, try o.transpose(iw_bf, &.{ 1, 0 })), .float32);
    const w_scale = try o.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(hpg_idx))), .float32);
    const weights = try o.contiguous(try o.binary(.mul, w_lin, w_scale));

    const span_max = rt.cappedPrefillSpan(dsaScoreSpan(g, n_comp));
    const sf_opt: ?Arr = if (n_comp > 0) try o.contiguous(try dsa.readSummariesFp8(o)) else null;
    const n_spans = (t + span_max - 1) / span_max;
    const parts = try gpa.alloc(Arr, n_spans);
    defer gpa.free(parts);

    var q0: usize = 0;
    var si: usize = 0;
    while (q0 < t) : ({
        q0 += span_max;
        si += 1;
    }) {
        const q1 = @min(t, q0 + span_max);
        const span = q1 - q0;
        var so: Ops = .{ .s = o.s };
        defer so.deinit();
        const pv = [_]c_int{ci(pos + q0)};
        const q_s = if (span == t) qkv.q else try so.slice(qkv.q, 0, ci(q0), ci(q1));
        const iq_s = if (span == t) iq else try so.slice(iq, 0, ci(q0), ci(q1));
        const w_s = if (span == t) weights else try so.slice(weights, 0, ci(q0), ci(q1));

        var pr: Arr = undefined;
        var cnt: Arr = undefined;
        if (use_gpu) {
            const scores = if (sf_opt) |sf|
                try so.own(try step5_index.scoreRegions(
                    so.s,
                    try so.contiguous(iq_s),
                    sf,
                    try so.contiguous(w_s),
                    &pv,
                    false,
                    ci(g),
                    ci(hpg_idx),
                    ci(dp),
                    ci(rsize),
                ))
            else
                try so.zeros(&.{ ci(g * span), 1 }, .float32);
            const sel = try step5_index.selectRegions(
                so.s,
                scores,
                &pv,
                false,
                ci(span),
                ci(g),
                ci(rsize),
                ci(n_comp),
                ci(topk),
            );
            pr = try so.own(sel.packed_regions);
            cnt = try so.own(sel.counts);
        } else {
            const sel = try dsaSelectRef(&so, gpa, iq_s, sf_opt, w_s, pos + q0, span, g, hpg_idx, dp, rsize, n_comp, topk);
            pr = sel.packed_regions;
            cnt = sel.counts;
        }
        if (dbg) |db| if (n_spans == 1) {
            db.topk_regions = try unpackLogicalRegions(o, gpa, pr, g, span, topk + 1);
        };

        const page_count: u32 = @intCast((pos + q1 + rsize - 1) / rsize);
        var win = try rt.scheduleResolve(&.{.{
            .req_slot = off.req_slot,
            .sparse_layer = off.sparse_layer,
            .rows = @intCast(span),
            .page_count = page_count,
            .tap_arr = pr,
            .counts_arr = cnt,
        }});
        defer win.deinit();
        try rt.waitReady(&win);

        const part = try dispatchSparseSlabAttn(&so, rt, q_s, win.phys_arrs[0], cnt, dsa.pos, scale);
        parts[si] = try o.own(try so.result(part));
    }
    return if (si == 1) parts[0] else o.concat(parts[0..si], 0);
}

pub fn forwardAttn(
    o: *Ops,
    gpa: std.mem.Allocator,
    cfg: *const step5_config.Config,
    layer: *const Layer,
    normed: Arr,
    state: *step5_store.LayerState,
    pos: usize,
    at: ?At,
    dbg: ?*LayerDebug,
) !Arr {
    const use_gpu = useGpuKernels(o);
    const sh = api.getShape(normed);
    const t: usize = @intCast(sh[0]);
    const hq: usize = cfg.num_attention_heads;
    const g: usize = cfg.num_attention_groups;
    const d: usize = cfg.head_dim;
    const eps = cfg.rms_norm_eps;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
    const attn = layer.attn;

    var attn_out_3d: Arr = undefined;
    // Fast-path sparse SSD KV-offload (strictly gated on `cfg.isSparseLayer` + `dsa.offload != null`).
    if (state.* == .dsa and cfg.isSparseLayer(layer.idx) and state.dsa.offload != null) {
        attn_out_3d = try forwardSparseOffloadAttn(o, gpa, cfg, layer, normed, &state.dsa, pos, t, scale, use_gpu, dbg);
    } else {
        // 1. QKV projection + QK-Norm + BF16 barrier + NeoX partial RoPE -> BF16 `[T, H_q/G, D]`.
        const qkv = try computeQkvRope(o, gpa, cfg, layer, normed, pos, use_gpu);
        const q = qkv.q;
        const k = qkv.k;
        const v = qkv.v;

        // 2. Attention core (Sliding ring OR Full / DSA sparse).
        switch (state.*) {
        .sliding => |*sl| {
            const window = cfg.sliding_window;
            if (t == 1) {
                try sl.append(k, v, o.s);
                if (use_gpu) {
                    if (sl.rawQuantKv()) |qkv_q| {
                        if (step5_attn.appliesQuant(o.s, q, qkv_q)) {
                            const wrapped = sl.pos > window and (sl.pos % window) != 0;
                            const start_slot: c_int = if (wrapped) ci(sl.oldestSlot()) else 0;
                            const ring_len: c_int = if (wrapped) ci(window) else 0;
                            attn_out_3d = try o.own(try step5_attn.slidingRangeQuant(o.s, try o.contiguous(q), qkv_q, 0, -1, start_slot, ring_len, scale));
                        } else {
                            const kv = try sl.readBf16(o, true);
                            attn_out_3d = try runSlidingAttn(o, gpa, q, kv.k, kv.v, 0, -1, scale, use_gpu);
                        }
                    } else {
                        const kv = try sl.readBf16(o, true);
                        attn_out_3d = try runSlidingAttn(o, gpa, q, kv.k, kv.v, 0, -1, scale, use_gpu);
                    }
                } else {
                    const kv = try sl.readBf16(o, true);
                    attn_out_3d = try runSlidingAttn(o, gpa, q, kv.k, kv.v, 0, -1, scale, use_gpu);
                }
            } else if (sl.pos > 0 and sl.pos + t <= window and use_gpu and sl.kv_cfg.isQuant() and
                step5_attn.quantParamsSupported(o.s, q, sl.hkv, sl.head_dim, sl.kv_cfg.bits, sl.kv_cfg.group_size))
            {
                const prev_pos = sl.pos;
                try sl.append(k, v, o.s);
                const qkv_q = sl.rawQuantKv().?;
                attn_out_3d = try o.own(try step5_attn.slidingRangeQuant(o.s, try o.contiguous(q), qkv_q, ci(prev_pos), ci(window), 0, 0, scale));
            } else {
                const cur_kv = try roundTripQuantKv(o, k, v, sl);
                var k_all = cur_kv.k;
                var v_all = cur_kv.v;
                var p0: usize = 0;
                if (sl.pos > 0) {
                    var po: Ops = .{ .s = o.s };
                    defer po.deinit();
                    const prior = try sl.readBf16(&po, true);
                    const live = sl.liveLen();
                    const keep = @min(live, window - 1);
                    const drop = live - keep;
                    const pk = if (drop > 0) try po.slice(prior.k, 0, ci(drop), ci(live)) else prior.k;
                    const pv = if (drop > 0) try po.slice(prior.v, 0, ci(drop), ci(live)) else prior.v;
                    k_all = try o.own(try po.result(try po.concat(&.{ pk, cur_kv.k }, 0)));
                    v_all = try o.own(try po.result(try po.concat(&.{ pv, cur_kv.v }, 0)));
                    p0 = keep;
                }
                attn_out_3d = try runSlidingAttn(o, gpa, q, k_all, v_all, ci(p0), ci(window), scale, use_gpu);
                try sl.append(k, v, o.s);
            }
        },
        .dsa => |*dsa| {
            try dsa.appendKv(k, v, o.s);
            const dsa_qkv = if (use_gpu) dsa.rawQuantKv() else null;
            const use_quant_attn = if (dsa_qkv) |qkv_q| step5_attn.appliesQuant(o.s, q, qkv_q) else false;
            const kv_bf16: step5_store.DsaState.KvPair = if (!use_quant_attn) try dsa.readAllKvBf16(o) else undefined;

            if (cfg.isSparseLayer(layer.idx)) {
                const idx = attn.indexer orelse return error.Step5MissingIndexer;
                const sc = cfg.sparse_config;
                const dp: usize = sc.proxy_dim;
                const h_idx: usize = sc.num_heads;
                const hpg_idx: usize = sc.headsPerGroup();
                const rsize: usize = sc.region_block_size;
                const topk: usize = sc.topk;
                const idx_half: usize = if (sc.use_rope) sc.rope_dim / 2 else 0;
                const idx_inv = layer.idx_inv_freq orelse return error.Step5MissingIndexer;

                // Indexer projections + norm + RoPE (weights rounded to BF16 per kernel.py:1977-1979, 1995).
                const iq_raw = try linearBf16(o, normed, idx.q);
                const ik_raw = try linearBf16(o, normed, idx.k);
                const iz = try linearBf16(o, normed, idx.z);

                var iq: Arr = undefined;
                var ik: Arr = undefined;
                if (use_gpu) {
                    const pv = [_]c_int{ci(pos)};
                    iq = try o.own(try step5_index.normRope(o.s, try o.contiguous(iq_raw), idx.q_norm, null, idx_inv, &pv, false, ci(h_idx), ci(dp), ci(idx_half), eps, 1.0, false));
                    ik = try o.own(try step5_index.normRope(o.s, try o.contiguous(ik_raw), idx.k_norm_w, idx.k_norm_b, idx_inv, &pv, false, 1, ci(dp), ci(idx_half), eps, 0.0, true));
                } else {
                    iq = try idxNormRopeRef(o, gpa, iq_raw, idx.q_norm, null, idx_inv, pos, h_idx, dp, idx_half, eps, 1.0, false);
                    ik = try idxNormRopeRef(o, gpa, ik_raw, idx.k_norm_w, idx.k_norm_b, idx_inv, pos, 1, dp, idx_half, eps, 0.0, true);
                }

                // Append index_k & index_z -> compresses every completed 8-token region into FP8 E4M3fn.
                try dsa.appendIndex(ik, iz, o.s, use_gpu);

                const n_comp = dsa.completeRegions();
                if (dbg) |db| if (n_comp > 0) {
                    const sf = try dsa.readSummariesFp8(o);
                    db.summary_fp8 = try o.reshape(sf, &.{ ci(n_comp), 1, ci(dp) });
                };

                // Indexer head weights: linear(normed, sparse_indexer_w.to(bf16)).float() * (hpg_idx ** -0.5).
                const iw_bf = idx.w_bf16 orelse try o.cast(idx.w, .bfloat16);
                const w_lin = try o.cast(try mmByRow(o, normed, try o.transpose(iw_bf, &.{ 1, 0 })), .float32);
                const w_scale = try o.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(hpg_idx))), .float32);
                const weights = try o.contiguous(try o.binary(.mul, w_lin, w_scale));

                // Score completed regions & select per-group top-k + force-append current region.
                // Span wide prefills (`t > dsa_score_span`) so `[G * span, n_comp]` score scratch stays <= 64 MiB.
                const dsa_score_span = dsaScoreSpan(g, n_comp);
                if (use_gpu and dbg == null and t > dsa_score_span) {
                    const sf_opt: ?Arr = if (n_comp > 0) try o.contiguous(try dsa.readSummariesFp8(o)) else null;
                    const n_spans = (t + dsa_score_span - 1) / dsa_score_span;
                    const parts = try gpa.alloc(Arr, n_spans);
                    defer gpa.free(parts);
                    var q0: usize = 0;
                    var si: usize = 0;
                    while (q0 < t) : ({
                        q0 += dsa_score_span;
                        si += 1;
                    }) {
                        const q1 = @min(t, q0 + dsa_score_span);
                        const span = q1 - q0;
                        var so: Ops = .{ .s = o.s };
                        defer so.deinit();
                        const pv = [_]c_int{ci(pos + q0)};
                        const q_s = try so.slice(q, 0, ci(q0), ci(q1));
                        const iq_s = try so.slice(iq, 0, ci(q0), ci(q1));
                        const w_s = try so.slice(weights, 0, ci(q0), ci(q1));
                        const scores = if (sf_opt) |sf|
                            try so.own(try step5_index.scoreRegions(
                                so.s,
                                try so.contiguous(iq_s),
                                sf,
                                try so.contiguous(w_s),
                                &pv,
                                false,
                                ci(g),
                                ci(hpg_idx),
                                ci(dp),
                                ci(rsize),
                            ))
                        else
                            try so.zeros(&.{ ci(g * span), 1 }, .float32);
                        const sel = try step5_index.selectRegions(
                            so.s,
                            scores,
                            &pv,
                            false,
                            ci(span),
                            ci(g),
                            ci(rsize),
                            ci(n_comp),
                            ci(topk),
                        );
                        const pr = try so.own(sel.packed_regions);
                        const cnt = try so.own(sel.counts);
                        const part = if (use_quant_attn)
                            try so.own(try step5_attn.sparseRegionsQuant(
                                so.s,
                                try so.contiguous(q_s),
                                dsa_qkv.?,
                                try so.contiguous(pr),
                                try so.contiguous(cnt),
                                ci(rsize),
                                scale,
                            ))
                        else
                            try runSparseAttn(&so, gpa, q_s, kv_bf16.k, kv_bf16.v, pr, cnt, ci(rsize), scale, true);
                        parts[si] = try o.own(try so.result(part));
                    }
                    attn_out_3d = try o.concat(parts[0..si], 0);
                } else {
                    var packed_regions: Arr = undefined;
                    var counts: Arr = undefined;
                    if (use_gpu) {
                        const pv = [_]c_int{ci(pos)};
                        const scores = if (n_comp > 0) blk: {
                            const sf = try dsa.readSummariesFp8(o);
                            break :blk try o.own(try step5_index.scoreRegions(
                                o.s,
                                try o.contiguous(iq),
                                try o.contiguous(sf),
                                weights,
                                &pv,
                                false,
                                ci(g),
                                ci(hpg_idx),
                                ci(dp),
                                ci(rsize),
                            ));
                        } else try o.zeros(&.{ ci(g * t), 1 }, .float32);
                        const sel = try step5_index.selectRegions(
                            o.s,
                            scores,
                            &pv,
                            false,
                            ci(t),
                            ci(g),
                            ci(rsize),
                            ci(n_comp),
                            ci(topk),
                        );
                        packed_regions = try o.own(sel.packed_regions);
                        counts = try o.own(sel.counts);
                    } else {
                        const sel = try dsaSelectRef(o, gpa, iq, if (n_comp > 0) try dsa.readSummariesFp8(o) else null, weights, pos, t, g, hpg_idx, dp, rsize, n_comp, topk);
                        packed_regions = sel.packed_regions;
                        counts = sel.counts;
                    }

                    if (dbg) |db| {
                        db.topk_regions = try unpackLogicalRegions(o, gpa, packed_regions, g, t, topk + 1);
                    }

                    attn_out_3d = if (use_quant_attn)
                        try o.own(try step5_attn.sparseRegionsQuant(
                            o.s,
                            try o.contiguous(q),
                            dsa_qkv.?,
                            try o.contiguous(packed_regions),
                            try o.contiguous(counts),
                            ci(rsize),
                            scale,
                        ))
                    else
                        try runSparseAttn(o, gpa, q, kv_bf16.k, kv_bf16.v, packed_regions, counts, ci(rsize), scale, use_gpu);
                }
            } else {
                // Non-sparse full causal attention.
                attn_out_3d = if (use_quant_attn)
                    try o.own(try step5_attn.slidingRangeQuant(o.s, try o.contiguous(q), dsa_qkv.?, ci(pos), 0, 0, 0, scale))
                else
                    try runSlidingAttn(o, gpa, q, kv_bf16.k, kv_bf16.v, ci(pos), 0, scale, use_gpu);
            }
        },
        }
    }

    // 3. Pre-`o_proj` per-head sigmoid gate (`use_head_wise_attn_gate`).
    var o_in: Arr = undefined;
    if (cfg.use_head_wise_attn_gate) {
        const g_lin = attn.g orelse return error.Step5MissingHeadGate;
        const g_logits = try linearBf16(o, normed, g_lin);
        if (use_gpu and step5_norm.headGateApplies(o.s, attn_out_3d, g_logits)) {
            o_in = try o.own(try step5_norm.headGate(o.s, try o.contiguous(attn_out_3d), try o.contiguous(g_logits)));
        } else {
            const gate = try o.reshape(try o.cast(try o.unary(.sigmoid, try o.cast(g_logits, .float32)), .bfloat16), &.{ ci(t), ci(hq), 1 });
            o_in = try o.reshape(try o.binary(.mul, attn_out_3d, gate), &.{ ci(t), ci(hq * d) });
        }
    } else {
        o_in = try o.reshape(attn_out_3d, &.{ ci(t), ci(hq * d) });
    }

    try At.input(at, .o_in, o_in);
    return linearBf16(o, o_in, attn.o);
}

/// Joined single-token decode attention for `N` concurrent requests (`1 <= N <= joinedRowsMax()`).
pub fn forwardAttnJoined(
    o: *Ops,
    gpa: std.mem.Allocator,
    cfg: *const step5_config.Config,
    layer: *const Layer,
    normed: Arr,
    states: []*step5_store.LayerState,
    positions: []const c_int,
) !Arr {
    const max_rows: usize = @intCast(exl3.project_rows.NAX_ROWS_MAX);
    if (states.len == 0 or states.len > max_rows) return error.Step5RowsWidth;
    var lens: [max_rows]u16 = @splat(1);
    return forwardAttnJoinedGroups(o, gpa, cfg, layer, normed, states, lens[0..states.len], positions);
}

/// Joined variable-width attention across `states.len` concurrent requests with per-request widths `row_lens[i]`
/// (`sum(row_lens) == positions.len <= joinedRowsMax()`): batches QKV, per-row RoPE, indexer projections, head gate,
/// and `o_proj` once across all `total_rows` while running each request's independent causal/sliding/DSA attention.
pub fn forwardAttnJoinedGroups(
    o: *Ops,
    gpa: std.mem.Allocator,
    cfg: *const step5_config.Config,
    layer: *const Layer,
    normed: Arr,
    states: []*step5_store.LayerState,
    row_lens: []const u16,
    positions: []const c_int,
) !Arr {
    const max_rows: usize = @intCast(exl3.project_rows.NAX_ROWS_MAX);
    const use_gpu = useGpuKernels(o);
    const n_reqs = states.len;
    const total_rows = positions.len;
    if (n_reqs == 0 or n_reqs > max_rows or row_lens.len != n_reqs or total_rows == 0 or total_rows > max_rows) return error.Step5RowsWidth;
    const hq: usize = cfg.num_attention_heads;
    const g: usize = cfg.num_attention_groups;
    const d: usize = cfg.head_dim;
    const eps = cfg.rms_norm_eps;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
    const window: usize = cfg.sliding_window;
    const attn = layer.attn;

    // Detect homogeneous sparse SSD KV-offload batch across all joined requests.
    var offload_rt: ?*step5_offload.Runtime = null;
    var joined_offload = cfg.isSparseLayer(layer.idx) and use_gpu and n_reqs <= step5_offload.max_joined_reqs;
    if (joined_offload) {
        for (states, row_lens) |st, len_u16| {
            if (len_u16 > step5_offload.max_overlap_tokens or st.* != .dsa) {
                joined_offload = false;
                break;
            }
            if (st.dsa.offload) |off| {
                if (offload_rt == null) {
                    offload_rt = off.rt;
                } else if (offload_rt.? != off.rt) {
                    joined_offload = false;
                    break;
                }
            } else {
                joined_offload = false;
                break;
            }
        }
        if (joined_offload) {
            const rt = offload_rt.?;
            const need_elems: usize = g * total_rows * (cfg.sparse_config.topk + 1);
            if (need_elems > rt.entries_per_window) joined_offload = false;
            if (total_rows > rt.cappedPrefillSpan(total_rows)) joined_offload = false;
        }
    }

    var attn_out_3d: Arr = undefined;
    if (joined_offload) {
        const rt = offload_rt.?;
        const idx = attn.indexer orelse return error.Step5MissingIndexer;
        const sc = cfg.sparse_config;
        const dp: usize = sc.proxy_dim;
        const h_idx: usize = sc.num_heads;
        const hpg_idx: usize = sc.headsPerGroup();
        const rsize: usize = sc.region_block_size;
        const topk: usize = sc.topk;
        const idx_half: usize = if (sc.use_rope) sc.rope_dim / 2 else 0;
        const idx_inv = layer.idx_inv_freq orelse return error.Step5MissingIndexer;

        // Loop 1 (Indexer BEFORE QKV+RoPE): hoisted batched indexer projections + per-request tail prep & selection.
        const iq_raw = try linearBf16(o, normed, idx.q);
        const ik_raw = try linearBf16(o, normed, idx.k);
        const iz_all = try linearBf16(o, normed, idx.z);
        const iq_all = try o.own(try step5_index.normRope(o.s, try o.contiguous(iq_raw), idx.q_norm, null, idx_inv, positions, true, ci(h_idx), ci(dp), ci(idx_half), eps, 1.0, false));
        const ik_all = try o.own(try step5_index.normRope(o.s, try o.contiguous(ik_raw), idx.k_norm_w, idx.k_norm_b, idx_inv, positions, true, 1, ci(dp), ci(idx_half), eps, 0.0, true));
        const iw_bf = idx.w_bf16 orelse try o.cast(idx.w, .bfloat16);
        const w_lin = try o.cast(try mmByRow(o, normed, try o.transpose(iw_bf, &.{ 1, 0 })), .float32);
        const w_scale = try o.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(hpg_idx))), .float32);
        const iw_all = try o.contiguous(try o.binary(.mul, w_lin, w_scale));

        var preps: [step5_offload.max_joined_reqs]step5_store.PreparedTails = undefined;
        var resolve_reqs: [step5_offload.max_joined_reqs]step5_offload.ResolveReq = undefined;
        var count_arrs: [step5_offload.max_joined_reqs]Arr = undefined;

        var r0: usize = 0;
        for (states, row_lens, 0..) |st, len_u16, i| {
            const dsa = &st.dsa;
            const off = &dsa.offload.?;
            const t_i: usize = len_u16;
            const r1: usize = r0 + t_i;
            const pos_i: c_int = positions[r0];

            // Pre-allocate pinned tail slabs BEFORE `encodeExternalSignal(ev_gpu_step)`.
            preps[i] = try dsa.prepareTailSlabs(t_i, o.s);

            const iq_i = try o.slice(iq_all, 0, ci(r0), ci(r1));
            const ik_i = try o.slice(ik_all, 0, ci(r0), ci(r1));
            const iz_i = try o.slice(iz_all, 0, ci(r0), ci(r1));
            const iw_i = try o.slice(iw_all, 0, ci(r0), ci(r1));
            try dsa.appendIndex(ik_i, iz_i, o.s, true);

            const n_comp = dsa.completeRegions();
            const pv = [_]c_int{pos_i};
            const scores = if (n_comp > 0) sc_blk: {
                const sf = try dsa.readSummariesFp8(o);
                break :sc_blk try o.own(try step5_index.scoreRegions(
                    o.s,
                    try o.contiguous(iq_i),
                    try o.contiguous(sf),
                    try o.contiguous(iw_i),
                    &pv,
                    false,
                    ci(g),
                    ci(hpg_idx),
                    ci(dp),
                    ci(rsize),
                ));
            } else try o.zeros(&.{ ci(g * t_i), 1 }, .float32);
            const sel = try step5_index.selectRegions(
                o.s,
                scores,
                &pv,
                false,
                ci(t_i),
                ci(g),
                ci(rsize),
                ci(n_comp),
                ci(topk),
            );
            const packed_i = try o.own(sel.packed_regions);
            const counts_i = try o.own(sel.counts);
            count_arrs[i] = counts_i;
            resolve_reqs[i] = .{
                .req_slot = off.req_slot,
                .sparse_layer = off.sparse_layer,
                .rows = @intCast(t_i),
                .page_count = @intCast((@as(usize, @intCast(pos_i)) + t_i + rsize - 1) / rsize),
                .tap_arr = packed_i,
                .counts_arr = counts_i,
            };
            r0 = r1;
        }

        // ONE `encodeExternalSignal(ev_gpu_step)` for all joined requests.
        var win = try rt.scheduleResolve(resolve_reqs[0..n_reqs]);
        defer win.deinit();

        // Encoder 1 (overlapping CPU resolution of all `n_reqs` requests): batched QKV + RoPE + per-request `appendKvSlab`.
        const qkv = try computeQkvRopeJoined(o, gpa, cfg, layer, normed, positions, true);
        r0 = 0;
        for (states, row_lens, 0..) |st, len_u16, i| {
            const dsa = &st.dsa;
            const t_i: usize = len_u16;
            const r1: usize = r0 + t_i;
            const ki = try o.slice(qkv.k, 0, ci(r0), ci(r1));
            const vi = try o.slice(qkv.v, 0, ci(r0), ci(r1));
            try dsa.appendKvOffloadPrepared(ki, vi, o.s, preps[i], win.seq);
            r0 = r1;
        }

        // ONE dual-path `flushEncoderAndWaitEvent(ev_cpu_ready)` for all joined requests.
        try rt.waitReady(&win);

        // Loop 2 (Encoder 2): per-request slab-gathered sparse attention.
        var row_outs: [step5_offload.max_joined_reqs]Arr = undefined;
        r0 = 0;
        for (states, row_lens, 0..) |st, len_u16, i| {
            const dsa = &st.dsa;
            const t_i: usize = len_u16;
            const r1: usize = r0 + t_i;
            const qi = try o.slice(qkv.q, 0, ci(r0), ci(r1));
            row_outs[i] = try dispatchSparseSlabAttn(o, rt, qi, win.phys_arrs[i], count_arrs[i], dsa.pos, scale);
            r0 = r1;
        }
        attn_out_3d = if (n_reqs == 1) row_outs[0] else try o.concat(row_outs[0..n_reqs], 0);
    } else {
        // 1. Batched QKV projection + QK-Norm + per-row NeoX RoPE across all `total_rows` rows.
        const qkv = try computeQkvRopeJoined(o, gpa, cfg, layer, normed, positions, use_gpu);
        const q = qkv.q;
        const k = qkv.k;
        const v = qkv.v;

        // Hoist batched sparse indexer projections across all `total_rows` when this is a sparse layer.
        var iq_all: ?Arr = null;
        var ik_all: ?Arr = null;
        var iz_all: ?Arr = null;
        var iw_all: ?Arr = null;
        if (cfg.isSparseLayer(layer.idx)) {
            const idx = attn.indexer orelse return error.Step5MissingIndexer;
            const sc = cfg.sparse_config;
            const dp: usize = sc.proxy_dim;
            const h_idx: usize = sc.num_heads;
            const hpg_idx: usize = sc.headsPerGroup();
            const idx_half: usize = if (sc.use_rope) sc.rope_dim / 2 else 0;
            const idx_inv = layer.idx_inv_freq orelse return error.Step5MissingIndexer;

            const iq_raw = try linearBf16(o, normed, idx.q);
            const ik_raw = try linearBf16(o, normed, idx.k);
            iz_all = try linearBf16(o, normed, idx.z);
            if (use_gpu) {
                iq_all = try o.own(try step5_index.normRope(o.s, try o.contiguous(iq_raw), idx.q_norm, null, idx_inv, positions, true, ci(h_idx), ci(dp), ci(idx_half), eps, 1.0, false));
                ik_all = try o.own(try step5_index.normRope(o.s, try o.contiguous(ik_raw), idx.k_norm_w, idx.k_norm_b, idx_inv, positions, true, 1, ci(dp), ci(idx_half), eps, 0.0, true));
            } else {
                var iq_p: [max_rows]Arr = undefined;
                var ik_p: [max_rows]Arr = undefined;
                for (0..total_rows) |i| {
                    const ri: c_int = @intCast(i);
                    iq_p[i] = try idxNormRopeRef(o, gpa, try o.slice(iq_raw, 0, ri, ri + 1), idx.q_norm, null, idx_inv, @intCast(positions[i]), h_idx, dp, idx_half, eps, 1.0, false);
                    ik_p[i] = try idxNormRopeRef(o, gpa, try o.slice(ik_raw, 0, ri, ri + 1), idx.k_norm_w, idx.k_norm_b, idx_inv, @intCast(positions[i]), 1, dp, idx_half, eps, 0.0, true);
                }
                iq_all = if (total_rows == 1) iq_p[0] else try o.concat(iq_p[0..total_rows], 0);
                ik_all = if (total_rows == 1) ik_p[0] else try o.concat(ik_p[0..total_rows], 0);
            }
            const iw_bf = idx.w_bf16 orelse try o.cast(idx.w, .bfloat16);
            const w_lin = try o.cast(try mmByRow(o, normed, try o.transpose(iw_bf, &.{ 1, 0 })), .float32);
            const w_scale = try o.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(hpg_idx))), .float32);
            iw_all = try o.contiguous(try o.binary(.mul, w_lin, w_scale));
        }

        // 2. Per-request KV append and attention core (`t_i = row_lens[i]` rows per request).
        var row_outs: [max_rows]Arr = undefined;
        var r0: usize = 0;
        for (states, row_lens, 0..) |st, len_u16, i| {
            const t_i: usize = len_u16;
            const r1: usize = r0 + t_i;
            const pos_i: c_int = positions[r0];
            var ro: Ops = .{ .s = o.s };
            defer ro.deinit();
            const qi = try ro.slice(q, 0, ci(r0), ci(r1));
            const ki = try ro.slice(k, 0, ci(r0), ci(r1));
            const vi = try ro.slice(v, 0, ci(r0), ci(r1));
            const out_i: Arr = switch (st.*) {
                .sliding => |*sl| blk: {
                    if (t_i == 1) {
                        try sl.append(ki, vi, ro.s);
                        if (use_gpu) {
                            if (sl.rawQuantKv()) |qkv_q| {
                                if (step5_attn.appliesQuant(ro.s, qi, qkv_q)) {
                                    const wrapped = sl.pos > window and (sl.pos % window) != 0;
                                    const start_slot: c_int = if (wrapped) ci(sl.oldestSlot()) else 0;
                                    const ring_len: c_int = if (wrapped) ci(window) else 0;
                                    break :blk try ro.own(try step5_attn.slidingRangeQuant(ro.s, try ro.contiguous(qi), qkv_q, 0, -1, start_slot, ring_len, scale));
                                }
                            }
                        }
                        const kv = try sl.readBf16(&ro, true);
                        break :blk try runSlidingAttn(&ro, gpa, qi, kv.k, kv.v, 0, -1, scale, use_gpu);
                    } else if (sl.pos > 0 and sl.pos + t_i <= window and use_gpu and sl.kv_cfg.isQuant() and
                        step5_attn.quantParamsSupported(ro.s, qi, sl.hkv, sl.head_dim, sl.kv_cfg.bits, sl.kv_cfg.group_size))
                    {
                        const prev_pos = sl.pos;
                        try sl.append(ki, vi, ro.s);
                        const qkv_q = sl.rawQuantKv().?;
                        break :blk try ro.own(try step5_attn.slidingRangeQuant(ro.s, try ro.contiguous(qi), qkv_q, ci(prev_pos), ci(window), 0, 0, scale));
                    } else {
                        const cur_kv = try roundTripQuantKv(&ro, ki, vi, sl);
                        var k_all = cur_kv.k;
                        var v_all = cur_kv.v;
                        var p0: usize = 0;
                        if (sl.pos > 0) {
                            var po: Ops = .{ .s = ro.s };
                            defer po.deinit();
                            const prior = try sl.readBf16(&po, true);
                            const live = sl.liveLen();
                            const keep = @min(live, window - 1);
                            const drop = live - keep;
                            const pk = if (drop > 0) try po.slice(prior.k, 0, ci(drop), ci(live)) else prior.k;
                            const pv = if (drop > 0) try po.slice(prior.v, 0, ci(drop), ci(live)) else prior.v;
                            k_all = try ro.own(try po.result(try po.concat(&.{ pk, cur_kv.k }, 0)));
                            v_all = try ro.own(try po.result(try po.concat(&.{ pv, cur_kv.v }, 0)));
                            p0 = keep;
                        }
                        const attn_r = try runSlidingAttn(&ro, gpa, qi, k_all, v_all, ci(p0), ci(window), scale, use_gpu);
                        try sl.append(ki, vi, ro.s);
                        break :blk attn_r;
                    }
                },
                .dsa => |*dsa| blk: {
                    if (cfg.isSparseLayer(layer.idx) and dsa.offload != null) {
                        const ni = try ro.slice(normed, 0, ci(r0), ci(r1));
                        break :blk try forwardSparseOffloadAttn(&ro, gpa, cfg, layer, ni, dsa, @intCast(pos_i), t_i, scale, use_gpu, null);
                    }
                    try dsa.appendKv(ki, vi, ro.s);
                    const dsa_qkv = if (use_gpu) dsa.rawQuantKv() else null;
                    const use_quant_attn = if (dsa_qkv) |qkv_q| step5_attn.appliesQuant(ro.s, qi, qkv_q) else false;
                    const kv_bf16: step5_store.DsaState.KvPair = if (!use_quant_attn) try dsa.readAllKvBf16(&ro) else undefined;
                    if (cfg.isSparseLayer(layer.idx)) {
                        const sc = cfg.sparse_config;
                        const dp: usize = sc.proxy_dim;
                        const hpg_idx: usize = sc.headsPerGroup();
                        const rsize: usize = sc.region_block_size;
                        const topk: usize = sc.topk;
                        const iq_i = try ro.slice(iq_all.?, 0, ci(r0), ci(r1));
                        const ik_i = try ro.slice(ik_all.?, 0, ci(r0), ci(r1));
                        const iz_i = try ro.slice(iz_all.?, 0, ci(r0), ci(r1));
                        const iw_i = try ro.slice(iw_all.?, 0, ci(r0), ci(r1));
                        try dsa.appendIndex(ik_i, iz_i, ro.s, use_gpu);
                        const n_comp = dsa.completeRegions();
                        var packed_regions: Arr = undefined;
                        var counts: Arr = undefined;
                        if (use_gpu) {
                            const pv = [_]c_int{pos_i};
                            const scores = if (n_comp > 0) sc_blk: {
                                const sf = try dsa.readSummariesFp8(&ro);
                                break :sc_blk try ro.own(try step5_index.scoreRegions(
                                    ro.s,
                                    try ro.contiguous(iq_i),
                                    try ro.contiguous(sf),
                                    try ro.contiguous(iw_i),
                                    &pv,
                                    false,
                                    ci(g),
                                    ci(hpg_idx),
                                    ci(dp),
                                    ci(rsize),
                                ));
                            } else try ro.zeros(&.{ ci(g * t_i), 1 }, .float32);
                            const sel = try step5_index.selectRegions(
                                ro.s,
                                scores,
                                &pv,
                                false,
                                ci(t_i),
                                ci(g),
                                ci(rsize),
                                ci(n_comp),
                                ci(topk),
                            );
                            packed_regions = try ro.own(sel.packed_regions);
                            counts = try ro.own(sel.counts);
                        } else {
                            const sel = try dsaSelectRef(&ro, gpa, iq_i, if (n_comp > 0) try dsa.readSummariesFp8(&ro) else null, iw_i, @intCast(pos_i), t_i, g, hpg_idx, dp, rsize, n_comp, topk);
                            packed_regions = sel.packed_regions;
                            counts = sel.counts;
                        }
                        break :blk if (use_quant_attn)
                            try ro.own(try step5_attn.sparseRegionsQuant(
                                ro.s,
                                try ro.contiguous(qi),
                                dsa_qkv.?,
                                try ro.contiguous(packed_regions),
                                try ro.contiguous(counts),
                                ci(rsize),
                                scale,
                            ))
                        else
                            try runSparseAttn(&ro, gpa, qi, kv_bf16.k, kv_bf16.v, packed_regions, counts, ci(rsize), scale, use_gpu);
                    } else {
                        break :blk if (use_quant_attn)
                            try ro.own(try step5_attn.slidingRangeQuant(ro.s, try ro.contiguous(qi), dsa_qkv.?, pos_i, 0, 0, 0, scale))
                        else
                            try runSlidingAttn(&ro, gpa, qi, kv_bf16.k, kv_bf16.v, pos_i, 0, scale, use_gpu);
                    }
                },
            };
            row_outs[i] = try o.own(try ro.result(out_i));
            r0 = r1;
        }
        attn_out_3d = if (n_reqs == 1) row_outs[0] else try o.concat(row_outs[0..n_reqs], 0);
    }

    // 3. Batched pre-`o_proj` per-head sigmoid gate + `o_proj`.
    var o_in: Arr = undefined;
    if (cfg.use_head_wise_attn_gate) {
        const g_lin = attn.g orelse return error.Step5MissingHeadGate;
        const g_logits = try linearBf16(o, normed, g_lin);
        if (use_gpu and step5_norm.headGateApplies(o.s, attn_out_3d, g_logits)) {
            o_in = try o.own(try step5_norm.headGate(o.s, try o.contiguous(attn_out_3d), try o.contiguous(g_logits)));
        } else {
            const gate = try o.reshape(try o.cast(try o.unary(.sigmoid, try o.cast(g_logits, .float32)), .bfloat16), &.{ ci(total_rows), ci(hq), 1 });
            o_in = try o.reshape(try o.binary(.mul, attn_out_3d, gate), &.{ ci(total_rows), ci(hq * d) });
        }
    } else {
        o_in = try o.reshape(attn_out_3d, &.{ ci(total_rows), ci(hq * d) });
    }
    return linearBf16(o, o_in, attn.o);
}

/// Quantizes and dequantizes newly projected `(k, v)` through the sliding cache's affine KV quantizer so
/// multi-row sliding attention (`sl.pos + t > window` or prefill) sees the exact same quantized K/V values
/// that `sl.append` writes and single-token decode (`t == 1`) attends to.
pub fn roundTripQuantKv(o: *Ops, k: Arr, v: Arr, sl: *const step5_store.SlidingState) !struct { k: Arr, v: Arr } {
    if (!sl.kv_cfg.isQuant()) return .{ .k = k, .v = v };
    const sh = api.getShape(k);
    const t_rows = sh[0];
    const shape3 = [_]c_int{ t_rows, ci(sl.hkv), ci(sl.head_dim) };
    const cols = ci(sl.hkv * sl.head_dim);
    var qo: Ops = .{ .s = o.s };
    defer qo.deinit();
    const kf = try qo.reshape(try qo.contiguous(k), &.{ t_rows, cols });
    const vf = try qo.reshape(try qo.contiguous(v), &.{ t_rows, cols });
    var kq = try step5_kv.quantizeRows(o.s, kf, sl.kv_cfg);
    defer kq.deinit();
    var vq = try step5_kv.quantizeRows(o.s, vf, sl.kv_cfg);
    defer vq.deinit();
    const kd = try qo.own(try step5_kv.dequantizeRows(o.s, kq.q, kq.scales, kq.biases, sl.kv_cfg));
    const vd = try qo.own(try step5_kv.dequantizeRows(o.s, vq.q, vq.scales, vq.biases, sl.kv_cfg));
    return .{
        .k = try o.own(try qo.result(try qo.reshape(kd, &shape3))),
        .v = try o.own(try qo.result(try qo.reshape(vd, &shape3))),
    };
}

fn runSlidingAttn(o: *Ops, gpa: std.mem.Allocator, q: Arr, k: Arr, v: Arr, p0: c_int, window: c_int, scale: f32, use_gpu: bool) !Arr {
    if (use_gpu and step5_attn.applies(o.s, q, k, v)) {
        return o.own(try step5_attn.slidingRange(o.s, try o.contiguous(q), try o.contiguous(k), try o.contiguous(v), p0, window, scale));
    }
    return slidingAttnRef(o, gpa, q, k, v, p0, window, scale);
}

fn runSparseAttn(o: *Ops, gpa: std.mem.Allocator, q: Arr, k: Arr, v: Arr, packed_regions: Arr, counts: Arr, rsize: c_int, scale: f32, use_gpu: bool) !Arr {
    if (use_gpu and step5_attn.applies(o.s, q, k, v)) {
        return o.own(try step5_attn.sparseRegions(
            o.s,
            try o.contiguous(q),
            try o.contiguous(k),
            try o.contiguous(v),
            try o.contiguous(packed_regions),
            try o.contiguous(counts),
            rsize,
            scale,
        ));
    }
    return sparseAttnRef(o, gpa, q, k, v, packed_regions, counts, @intCast(rsize), scale);
}

// ── MoE Forward ──────────────────────────────────────────────────────────────────────────────────

/// Computes FP32 router top-k picks and weights, with optional cache-bias penalty and resident slot map.
pub fn routeLayer(
    o: *Ops,
    gpa: std.mem.Allocator,
    cfg: *const step5_config.Config,
    moe: Moe,
    ffn_in: Arr,
    penalty: ?Arr,
    slot_map: ?Arr,
) !Routed {
    const exact = api.engine.exactF32();
    defer exact.end();
    const use_gpu = useGpuKernels(o);
    const e_num: usize = cfg.moe_num_experts;
    const top_k: usize = cfg.moe_top_k;

    const logits = try mmByRow(o, try o.cast(ffn_in, .float32), try o.transpose(try o.cast(moe.gate, .float32), &.{ 1, 0 }));
    const base_bias = moe.router_bias orelse try o.zeros(&.{ci(e_num)}, .float32);
    const bias = if (penalty) |p| try o.binary(.add, base_bias, p) else base_bias;

    if (use_gpu and step5_route.applies(o.s, logits, bias, ci(top_k))) {
        const picked = try step5_route.pick(
            o.s,
            try o.contiguous(logits),
            try o.contiguous(bias),
            ci(top_k),
            cfg.norm_expert_weight,
            cfg.moe_router_scaling_factor,
            slot_map,
        );
        const picks = o.own(picked.picks) catch |e| {
            api.free(picked.weights);
            if (picked.slots) |sl| api.free(sl);
            return e;
        };
        const weights = o.own(picked.weights) catch |e| {
            if (picked.slots) |sl| api.free(sl);
            return e;
        };
        const slots = if (picked.slots) |sl| try o.own(sl) else null;
        return .{ .picks = picks, .weights = weights, .slots = slots };
    }
    const picked = try routeRef(o, gpa, logits, bias, top_k, cfg.norm_expert_weight, cfg.moe_router_scaling_factor);
    if (slot_map) |sm| {
        const flat = try o.reshape(picked.picks, &.{@intCast(api.size(picked.picks))});
        const mapped = try o.reshape(try o.cast(try o.take(sm, flat, 0), .uint32), api.getShape(picked.picks));
        return .{ .picks = picked.picks, .weights = picked.weights, .slots = mapped };
    }
    return .{ .picks = picked.picks, .weights = picked.weights, .slots = null };
}

/// Runs routed BF16 expert banks (`[S, I, H]`, `[S, I, H]`, `[S, H, I]`) over host slot ids `slot_ids [T * top_k]`,
/// returning `[T, H]` in `out_dt`.
pub fn forwardBf16Banks(
    o: *Ops,
    gpa: std.mem.Allocator,
    ffn_in: Arr,
    slot_ids: []const u32,
    weights_arr: Arr,
    gate_bank: Arr,
    up_bank: Arr,
    down_bank: Arr,
    top_k: usize,
    limit: f32,
    out_dt: api.Dtype,
    at: ?At,
) !Arr {
    const use_gpu = useGpuKernels(o);
    const sh = api.getShape(ffn_in);
    const t: usize = @intCast(sh[0]);
    const h: usize = @intCast(sh[1]);
    const p_len = t * top_k;
    if (use_gpu) {
        const pl = try step5_expert_mv.planMoe(gpa, slot_ids, t, top_k);
        defer pl.deinit();
        const ffn_c = try o.contiguous(ffn_in);
        const act = try o.own(try step5_expert_mv.gateUpSwiglu(
            o.s,
            gate_bank,
            up_bank,
            ffn_c,
            pl.upPlan(),
            ci(p_len),
            limit,
        ));
        if (at) |a| try a.tap.expert_act(a.tap.ctx, a.layer, act, pl.experts_sorted);
        const slot_out = try o.own(try step5_expert_mv.product(
            o.s,
            down_bank,
            act,
            pl.downPlan(),
            ci(p_len),
            .bfloat16,
        ));
        return o.own(try step5_expert_mv.topkGather(o.s, slot_out, try o.contiguous(weights_arr), out_dt));
    }
    const tmp_moe: Moe = .{
        .gate = gate_bank,
        .gate_proj = gate_bank,
        .up_proj = up_bank,
        .down_proj = down_bank,
        .share = undefined,
    };
    const out = try moeRef(o, gpa, tmp_moe, ffn_in, slot_ids, weights_arr, t, h, top_k, limit, at);
    return if (out_dt == .bfloat16) out else o.cast(out, out_dt);
}

/// Runs `share_expert` alone (`[T, H]` BF16) so streamed STQ can launch it on GPU ahead of SSD fills.
pub fn forwardShared(
    o: *Ops,
    cfg: *const step5_config.Config,
    layer_idx: usize,
    moe: Moe,
    ffn_in: Arr,
    at: ?At,
) !Arr {
    return forwardDenseMlp(o, ffn_in, moe.share, cfg.swigluLimitShared(layer_idx), at);
}

fn forwardMoe(
    o: *Ops,
    gpa: std.mem.Allocator,
    cfg: *const step5_config.Config,
    layer_idx: usize,
    moe: Moe,
    ffn_in: Arr,
    at: ?At,
    dbg: ?*LayerDebug,
) !Arr {
    const exact = api.engine.exactF32();
    defer exact.end();
    const e_num: usize = cfg.moe_num_experts;
    const top_k: usize = cfg.moe_top_k;
    const limit = cfg.swigluLimit(layer_idx);

    const routed = try routeLayer(o, gpa, cfg, moe, ffn_in, null, null);
    if (dbg) |d| {
        d.router_ids = routed.picks;
        d.router_weights = routed.weights;
    }

    const ids_host = try hostPicks(gpa, o, routed.picks, @intCast(e_num));
    defer gpa.free(ids_host);
    if (at) |a| try a.tap.routes(a.tap.ctx, a.layer, ids_host, routed.weights);

    const moe_out = try forwardBf16Banks(
        o,
        gpa,
        ffn_in,
        ids_host,
        routed.weights,
        moe.gate_proj,
        moe.up_proj,
        moe.down_proj,
        top_k,
        limit,
        .bfloat16,
        at,
    );
    const shared_out = try forwardShared(o, cfg, layer_idx, moe, ffn_in, at);
    return o.binary(.add, try o.cast(moe_out, .float32), try o.cast(shared_out, .float32));
}

// ── CPU / Reference Fallbacks (`!useGpuKernels`) ─────────────────────────────────────────────────

fn rmsNorm3dRef(o: *Ops, x: Arr, w: Arr, eps: f32) !Arr {
    const xf = try o.cast(x, .float32);
    const mean_sq = try o.reduce(try o.binary(.mul, xf, xf), -1, true, true);
    const inv = try o.unary(.rsqrt, try o.binary(.add, mean_sq, try o.scalar(eps, .float32)));
    const wf = try o.binary(.add, try o.cast(w, .float32), try o.scalar(1.0, .float32));
    return o.cast(try o.binary(.mul, try o.binary(.mul, xf, inv), wf), .bfloat16);
}

fn neoxRopeRef(o: *Ops, gpa: std.mem.Allocator, x: Arr, inv_freq: Arr, pos0: usize, rot_span: usize) !Arr {
    const sh = api.getShape(x);
    const t: usize = @intCast(sh[0]);
    const d: usize = @intCast(sh[2]);
    const half = rot_span / 2;
    if (half == 0) return x;

    const inv_c = try o.contiguous(try o.cast(inv_freq, .float32));
    const inv_d = (try api.data(f32, inv_c))[0..half];

    const cos_host = try gpa.alloc(f32, t * half);
    defer gpa.free(cos_host);
    const sin_host = try gpa.alloc(f32, t * half);
    defer gpa.free(sin_host);
    for (0..t) |ti| {
        const p: f32 = @floatFromInt(pos0 + ti);
        for (0..half) |i| {
            const ang = p * inv_d[i];
            cos_host[ti * half + i] = bf16Round(@cos(ang));
            sin_host[ti * half + i] = bf16Round(@sin(ang));
        }
    }
    const cos_a = try o.own(try api.newData(cos_host.ptr, &.{ ci(t), 1, ci(half) }, .float32));
    const sin_a = try o.own(try api.newData(sin_host.ptr, &.{ ci(t), 1, ci(half) }, .float32));

    const xf = try o.cast(x, .float32);
    const x0 = try o.slice(xf, 2, 0, ci(half));
    const x1 = try o.slice(xf, 2, ci(half), ci(rot_span));
    const r0 = try o.cast(try o.binary(.sub, try o.binary(.mul, x0, cos_a), try o.binary(.mul, x1, sin_a)), .bfloat16);
    const r1 = try o.cast(try o.binary(.add, try o.binary(.mul, x0, sin_a), try o.binary(.mul, x1, cos_a)), .bfloat16);
    if (rot_span == d) return o.concat(&.{ r0, r1 }, 2);
    const tail = try o.slice(x, 2, ci(rot_span), ci(d));
    return o.concat(&.{ r0, r1, tail }, 2);
}

fn idxNormRopeRef(
    o: *Ops,
    gpa: std.mem.Allocator,
    x: Arr,
    w: Arr,
    b: ?Arr,
    inv_freq: Arr,
    pos0: usize,
    nh: usize,
    d: usize,
    half: usize,
    eps: f32,
    w_bias: f32,
    subtract_mean: bool,
) !Arr {
    const sh = api.getShape(x);
    const t: usize = @intCast(sh[0]);
    const x3 = try o.cast(try o.reshape(x, &.{ ci(t), ci(nh), ci(d) }), .float32);
    const centered = if (subtract_mean) blk: {
        const mean = try o.reduce(x3, -1, true, true);
        break :blk try o.binary(.sub, x3, mean);
    } else x3;
    const var_v = try o.reduce(try o.binary(.mul, centered, centered), -1, true, true);
    const inv = try o.unary(.rsqrt, try o.binary(.add, var_v, try o.scalar(eps, .float32)));
    // Round weight/bias through BF16 per kernel.py:1977-1979.
    const wf_bf = try o.cast(try o.cast(w, .bfloat16), .float32);
    const scale_w = if (w_bias != 0.0) try o.binary(.add, wf_bf, try o.scalar(w_bias, .float32)) else wf_bf;
    var y = try o.binary(.mul, try o.binary(.mul, centered, inv), scale_w);
    if (b) |bias_arr| {
        const bf_bf = try o.cast(try o.cast(bias_arr, .bfloat16), .float32);
        y = try o.binary(.add, y, bf_bf);
    }
    const y_bf = try o.cast(y, .bfloat16);
    const rot = try neoxRopeRef(o, gpa, y_bf, inv_freq, pos0, half * 2);
    return o.reshape(rot, &.{ ci(t), ci(nh * d) });
}

fn dsaSelectRef(
    o: *Ops,
    gpa: std.mem.Allocator,
    iq: Arr,
    summary_fp8: ?Arr,
    weights: Arr,
    pos0: usize,
    t: usize,
    g: usize,
    hpg: usize,
    dp: usize,
    rsize: usize,
    n_comp: usize,
    topk: usize,
) !step5_index.SelectedRegions {
    const rows = g * t;
    const stride = topk + 1;
    const packed_host = try gpa.alloc(i32, rows * stride);
    defer gpa.free(packed_host);
    @memset(packed_host, -1);
    const counts_host = try gpa.alloc(i32, rows);
    defer gpa.free(counts_host);

    var q_e4: []f32 = &.{};
    defer if (q_e4.len > 0) gpa.free(q_e4);
    var s_f32: []f32 = &.{};
    defer if (s_f32.len > 0) gpa.free(s_f32);
    var w_host: []const f32 = &.{};

    if (n_comp > 0) {
        const qf = try o.contiguous(try o.cast(iq, .float32));
        const wf = try o.contiguous(weights);
        const sf = try o.contiguous(summary_fp8.?);
        const qd = (try api.data(f32, qf))[0 .. t * g * hpg * dp];
        const sd = (try api.data(u8, sf))[0 .. n_comp * dp];
        w_host = (try api.data(f32, wf))[0 .. t * g * hpg];

        q_e4 = try gpa.alloc(f32, qd.len);
        for (qd, q_e4) |qv, *dst| dst.* = step5_index.hostE4m3ToF32(step5_index.hostF32ToE4m3(qv));
        s_f32 = try gpa.alloc(f32, sd.len);
        for (sd, s_f32) |sv, *dst| dst.* = step5_index.hostE4m3ToF32(sv);
    }

    const ScoreItem = struct { score: f32, reg: usize };
    const items = try gpa.alloc(ScoreItem, @max(n_comp, 1));
    defer gpa.free(items);
    const chosen = try gpa.alloc(usize, topk);
    defer gpa.free(chosen);

    for (0..g) |gi| {
        for (0..t) |ti| {
            const row = gi * t + ti;
            const q_pos = pos0 + ti;
            const cur_reg = q_pos / rsize;
            const visible = @min(cur_reg, n_comp);
            const valid_curr = @min(q_pos + 1 - cur_reg * rsize, rsize);

            if (visible <= topk) {
                for (0..visible) |r| {
                    packed_host[row * stride + r] = @intCast(r | (rsize << 24));
                }
                packed_host[row * stride + visible] = @intCast(cur_reg | (valid_curr << 24));
                counts_host[row] = @intCast(visible + 1);
            } else {
                for (0..visible) |r| {
                    var total: f32 = 0.0;
                    for (0..hpg) |hi| {
                        const qb = ((ti * g + gi) * hpg + hi) * dp;
                        const sb = r * dp;
                        var dot: f32 = 0.0;
                        for (0..dp) |c| dot += q_e4[qb + c] * s_f32[sb + c];
                        total += @max(dot, 0.0) * w_host[(ti * g + gi) * hpg + hi];
                    }
                    items[r] = .{ .score = total, .reg = r };
                }
                std.mem.sortUnstable(ScoreItem, items[0..visible], {}, struct {
                    fn less(_: void, a: ScoreItem, b: ScoreItem) bool {
                        return a.score > b.score or (a.score == b.score and a.reg < b.reg);
                    }
                }.less);
                for (0..topk) |k| chosen[k] = items[k].reg;
                std.mem.sortUnstable(usize, chosen, {}, std.sort.asc(usize));
                for (0..topk) |k| {
                    packed_host[row * stride + k] = @intCast(chosen[k] | (rsize << 24));
                }
                packed_host[row * stride + topk] = @intCast(cur_reg | (valid_curr << 24));
                counts_host[row] = @intCast(topk + 1);
            }
        }
    }

    return .{
        .packed_regions = try o.own(try api.newData(packed_host.ptr, &.{ ci(rows), ci(stride) }, .int32)),
        .counts = try o.own(try api.newData(counts_host.ptr, &.{ci(rows)}, .int32)),
    };
}

fn unpackLogicalRegions(o: *Ops, gpa: std.mem.Allocator, packed_regions: Arr, g: usize, t: usize, stride: usize) !Arr {
    const pc = try o.contiguous(packed_regions);
    const total = g * t * stride;
    const src = (try api.data(i32, pc))[0..total];
    const dst = try gpa.alloc(i32, total);
    defer gpa.free(dst);
    for (src, dst) |v, *d| {
        d.* = if (v < 0) -1 else (v & ((1 << 24) - 1));
    }
    return o.own(try api.newData(dst.ptr, &.{ ci(g), ci(t), ci(stride) }, .int32));
}

pub fn slidingAttnRef(o: *Ops, gpa: std.mem.Allocator, q: Arr, k: Arr, v: Arr, p0: c_int, window: c_int, scale: f32) !Arr {
    const qs = api.getShape(q);
    const ks = api.getShape(k);
    const t: usize = @intCast(qs[0]);
    const hq: usize = @intCast(qs[1]);
    const d: usize = @intCast(qs[2]);
    const n_kv: usize = @intCast(ks[0]);
    const g: usize = @intCast(ks[1]);
    const hpg = hq / g;

    const qf = try o.contiguous(try o.cast(q, .float32));
    const kf = try o.contiguous(try o.cast(k, .float32));
    const vf = try o.contiguous(try o.cast(v, .float32));
    const qd = (try api.data(f32, qf))[0 .. t * hq * d];
    const kd = (try api.data(f32, kf))[0 .. n_kv * g * d];
    const vd = (try api.data(f32, vf))[0 .. n_kv * g * d];

    const out = try gpa.alloc(f32, t * hq * d);
    defer gpa.free(out);
    @memset(out, 0.0);
    const sc = try gpa.alloc(f32, n_kv);
    defer gpa.free(sc);

    for (0..t) |ti| {
        const pos_i: c_int = p0 + @as(c_int, @intCast(ti));
        const c0: usize = if (window < 0) 0 else if (window > 0) @intCast(@max(0, pos_i - window + 1)) else 0;
        const c1_excl: usize = if (window < 0) n_kv else @intCast(@min(pos_i + 1, @as(c_int, @intCast(n_kv))));
        if (c1_excl <= c0) continue;
        for (0..hq) |hi| {
            const gi = hi / hpg;
            const qb = (ti * hq + hi) * d;
            var max_s: f32 = -std.math.inf(f32);
            for (c0..c1_excl) |ki| {
                const kb = (ki * g + gi) * d;
                var dot: f32 = 0.0;
                for (0..d) |di| dot += qd[qb + di] * kd[kb + di];
                const s_val = dot * scale;
                sc[ki] = s_val;
                max_s = @max(max_s, s_val);
            }
            var sum_p: f32 = 0.0;
            for (c0..c1_excl) |ki| {
                const p = @exp(sc[ki] - max_s);
                sc[ki] = p;
                sum_p += p;
            }
            const inv_s = 1.0 / sum_p;
            const ob = (ti * hq + hi) * d;
            for (c0..c1_excl) |ki| {
                const w = sc[ki] * inv_s;
                const vb = (ki * g + gi) * d;
                for (0..d) |di| out[ob + di] += w * vd[vb + di];
            }
        }
    }
    return o.cast(try o.own(try api.newData(out.ptr, &.{ ci(t), ci(hq), ci(d) }, .float32)), .bfloat16);
}

fn sparseAttnRef(
    o: *Ops,
    gpa: std.mem.Allocator,
    q: Arr,
    k: Arr,
    v: Arr,
    packed_regions: Arr,
    counts: Arr,
    rsize: usize,
    scale: f32,
) !Arr {
    const qs = api.getShape(q);
    const ks = api.getShape(k);
    const ps = api.getShape(packed_regions);
    const t: usize = @intCast(qs[0]);
    const hq: usize = @intCast(qs[1]);
    const d: usize = @intCast(qs[2]);
    const n_kv: usize = @intCast(ks[0]);
    const g: usize = @intCast(ks[1]);
    const hpg = hq / g;
    const stride: usize = @intCast(ps[1]);

    const qf = try o.contiguous(try o.cast(q, .float32));
    const kf = try o.contiguous(try o.cast(k, .float32));
    const vf = try o.contiguous(try o.cast(v, .float32));
    const pc = try o.contiguous(packed_regions);
    const cc = try o.contiguous(counts);
    const qd = (try api.data(f32, qf))[0 .. t * hq * d];
    const kd = (try api.data(f32, kf))[0 .. n_kv * g * d];
    const vd = (try api.data(f32, vf))[0 .. n_kv * g * d];
    const pd = (try api.data(i32, pc))[0 .. g * t * stride];
    const cd = (try api.data(i32, cc))[0 .. g * t];

    const out = try gpa.alloc(f32, t * hq * d);
    defer gpa.free(out);
    @memset(out, 0.0);
    var toks: std.ArrayList(usize) = .empty;
    defer toks.deinit(gpa);
    var sc: std.ArrayList(f32) = .empty;
    defer sc.deinit(gpa);

    for (0..g) |gi| {
        for (0..t) |ti| {
            const row = gi * t + ti;
            const cnt: usize = @intCast(cd[row]);
            toks.clearRetainingCapacity();
            for (0..cnt) |sl| {
                const meta = pd[row * stride + sl];
                if (meta < 0) continue;
                const valid: usize = @intCast(meta >> 24);
                const reg: usize = @intCast(meta & ((1 << 24) - 1));
                const base = reg * rsize;
                for (0..valid) |off| {
                    if (base + off < n_kv) try toks.append(gpa, base + off);
                }
            }
            if (toks.items.len == 0) continue;
            try sc.resize(gpa, toks.items.len);
            for (0..hpg) |lh| {
                const hi = gi * hpg + lh;
                const qb = (ti * hq + hi) * d;
                var max_s: f32 = -std.math.inf(f32);
                for (toks.items, 0..) |ki, j| {
                    const kb = (ki * g + gi) * d;
                    var dot: f32 = 0.0;
                    for (0..d) |di| dot += qd[qb + di] * kd[kb + di];
                    const s_val = dot * scale;
                    sc.items[j] = s_val;
                    max_s = @max(max_s, s_val);
                }
                var sum_p: f32 = 0.0;
                for (sc.items) |*sv| {
                    sv.* = @exp(sv.* - max_s);
                    sum_p += sv.*;
                }
                const inv_s = 1.0 / sum_p;
                const ob = (ti * hq + hi) * d;
                for (toks.items, sc.items) |ki, pv| {
                    const w = pv * inv_s;
                    const vb = (ki * g + gi) * d;
                    for (0..d) |di| out[ob + di] += w * vd[vb + di];
                }
            }
        }
    }
    return o.cast(try o.own(try api.newData(out.ptr, &.{ ci(t), ci(hq), ci(d) }, .float32)), .bfloat16);
}

fn routeRef(
    o: *Ops,
    gpa: std.mem.Allocator,
    logits: Arr,
    bias: Arr,
    top_k: usize,
    renorm: bool,
    scale: f32,
) !struct { picks: Arr, weights: Arr } {
    const sh = api.getShape(logits);
    const t: usize = @intCast(sh[0]);
    const e: usize = @intCast(sh[1]);
    const lc = try o.contiguous(logits);
    const bc = try o.contiguous(try o.cast(bias, .float32));
    const ld = (try api.data(f32, lc))[0 .. t * e];
    const bd = (try api.data(f32, bc))[0..e];

    const picks = try gpa.alloc(u32, t * top_k);
    defer gpa.free(picks);
    const weights = try gpa.alloc(f32, t * top_k);
    defer gpa.free(weights);

    const Item = struct { score: f32, idx: u32 };
    const row_items = try gpa.alloc(Item, e);
    defer gpa.free(row_items);

    for (0..t) |ti| {
        for (0..e) |ei| {
            const x = ld[ti * e + ei];
            const prob = 1.0 / (1.0 + @exp(-x));
            row_items[ei] = .{ .score = prob + bd[ei], .idx = @intCast(ei) };
        }
        std.mem.sortUnstable(Item, row_items, {}, struct {
            fn less(_: void, a: Item, b: Item) bool {
                return a.score > b.score or (a.score == b.score and a.idx < b.idx);
            }
        }.less);
        var sum_w: f32 = 0.0;
        for (0..top_k) |k| {
            const id = row_items[k].idx;
            picks[ti * top_k + k] = id;
            const w = row_items[k].score - bd[id];
            weights[ti * top_k + k] = w;
            sum_w += w;
        }
        const denom = if (renorm) (sum_w + 1e-20) else 1.0;
        for (0..top_k) |k| {
            weights[ti * top_k + k] = (weights[ti * top_k + k] / denom) * scale;
        }
    }
    return .{
        .picks = try o.own(try api.newData(picks.ptr, &.{ ci(t), ci(top_k) }, .uint32)),
        .weights = try o.own(try api.newData(weights.ptr, &.{ ci(t), ci(top_k) }, .float32)),
    };
}

fn moeRef(
    o: *Ops,
    gpa: std.mem.Allocator,
    moe: Moe,
    ffn_in: Arr,
    ids_host: []const u32,
    weights_arr: Arr,
    t: usize,
    h: usize,
    top_k: usize,
    limit: f32,
    at: ?At,
) !Arr {
    const wc = try o.contiguous(weights_arr);
    const wd = (try api.data(f32, wc))[0 .. t * top_k];

    const out = try gpa.alloc(f32, t * h);
    defer gpa.free(out);
    @memset(out, 0.0);

    // Exact slot-order accumulation matching Step5MoE.forward (`model.py:2070-2077`).
    for (0..top_k) |slot| {
        for (0..t) |ti| {
            var lo: Ops = .{ .s = o.s };
            defer lo.deinit();
            const e = ids_host[ti * top_k + slot];
            const row = try lo.slice(ffn_in, 0, ci(ti), ci(ti + 1));
            const gw = try lo.reshape(try lo.slice(moe.gate_proj, 0, ci(e), ci(e + 1)), &.{ api.getShape(moe.gate_proj)[1], ci(h) });
            const uw = try lo.reshape(try lo.slice(moe.up_proj, 0, ci(e), ci(e + 1)), &.{ api.getShape(moe.up_proj)[1], ci(h) });
            const dw = try lo.reshape(try lo.slice(moe.down_proj, 0, ci(e), ci(e + 1)), &.{ ci(h), api.getShape(moe.down_proj)[2] });
            const g_out = try lo.binary(.mm, row, try lo.transpose(gw, &.{ 1, 0 }));
            const u_out = try lo.binary(.mm, row, try lo.transpose(uw, &.{ 1, 0 }));
            const act = try clampedSwiglu(&lo, g_out, u_out, limit);
            if (at) |a| {
                const ex_arr = [_]u32{e};
                try a.tap.expert_act(a.tap.ctx, a.layer, act, &ex_arr);
            }
            const contrib = try lo.contiguous(try lo.cast(try lo.binary(.mm, act, try lo.transpose(dw, &.{ 1, 0 })), .float32));
            const cd = (try api.data(f32, contrib))[0..h];
            const w = wd[ti * top_k + slot];
            for (0..h) |hi| out[ti * h + hi] += cd[hi] * w;
        }
    }
    return o.cast(try o.own(try api.newData(out.ptr, &.{ ci(t), ci(h) }, .float32)), .bfloat16);
}

fn bf16Round(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return x;
    const lsb = (bits >> 16) & 1;
    return @bitCast((bits +% 0x7FFF +% lsb) & 0xFFFF_0000);
}
