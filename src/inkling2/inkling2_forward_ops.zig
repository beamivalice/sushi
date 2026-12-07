//! Inkling-2 prefill forward on GPU ops: `inkling2_ref_model.forward` (one sequence, no cache) as a graph of the
//! verified primitives of `inkling2_ops.zig`, in `step`'s layer order: attn_input -> attn -> attn_sconv -> mlp_input
//! -> MoE -> mlp_sconv -> finalize, then output_query, final_norm, lm_head, the logit softcap and the vocab mask.
//! f32 throughout. The MoE is dense here: every expert runs on every row and the router weights combine them (zero
//! for the experts a row did not pick); the STQ experts replace it later (`inkling2_experts.zig`).
//!
//! Ownership: every array `upload` and `forward` return belongs to the `Ops` they ran on; host slices are borrowed.
const std = @import("std");
const mlx = @import("../mlx.zig");
const mlx_ops = @import("../mlx_ops.zig");
const ref_model = @import("inkling2_ref_model.zig");
const ref_attn = @import("inkling2_ref_attn.zig");
const prim = @import("inkling2_ops.zig");

const Ops = mlx_ops.Ops;
const Arr = mlx.mlx_array;
const Config = ref_model.Config;

/// `ref_model.Weights` on the GPU, each with its documented shape. Per-layer lists keep their index; `null` where
/// the oracle leaves the slice empty (a global layer's `attn_norm`, a local layer's `k_sconv_proj`, ...).
pub const GpuWeights = struct {
    embed: Arr, // [vocab, hidden]
    embed_norm: Arr, // [hidden]
    final_norm: Arr, // [hidden]
    lm_head: Arr, // [vocab, hidden]
    attn_norm: []?Arr, // [hidden], local layers
    q_input_norm: []?Arr, // [hidden], global layers
    k_input_norm: []?Arr,
    v_input_norm: []?Arr,
    mlp_norm: []?Arr, // [hidden]
    kvqr: []?Arr, // [split_sum, hidden], rows K, V, Q, R, GATE, SINK
    q_l2_scale: []?Arr, // [heads*hd]
    r_l2_scale: []?Arr, // [heads*d_rel]
    rel_proj: []?Arr, // [d_rel, extent_L]
    k_sconv_static: []?Arr, // local [kvhd, K]; global [K, kvhd]
    k_sconv_proj: []?Arr, // global [kv*K, hidden]
    v_sconv_static: []?Arr,
    v_sconv_proj: []?Arr,
    wo: []?Arr, // [hidden, heads*hd]
    attn_sconv: []?Arr, // [hidden, K]
    mlp_sconv: []?Arr,
    gate_w: []?Arr, // [experts, hidden]
    gate_bias: []?Arr, // [experts]
    w13: []?Arr, // [experts, 2*inter, hidden], rows interleaved (gate, up)
    w2: []?Arr, // [experts, hidden, inter]
    attn_queries: Arr, // [(n-1)*3, hidden]: layer L's stream i query at row (L-1)*3+i
    mlp_queries: Arr, // [n, hidden]
    output_query: Arr, // [hidden]

    /// Frees the list containers; the arrays belong to the `Ops` `upload` ran on.
    pub fn deinit(self: GpuWeights, allocator: std.mem.Allocator) void {
        const lists = [_][]?Arr{
            self.attn_norm,    self.q_input_norm,   self.k_input_norm, self.v_input_norm,
            self.mlp_norm,     self.kvqr,           self.q_l2_scale,   self.r_l2_scale,
            self.rel_proj,     self.k_sconv_static, self.k_sconv_proj, self.v_sconv_static,
            self.v_sconv_proj, self.wo,             self.attn_sconv,   self.mlp_sconv,
            self.gate_w,       self.gate_bias,      self.w13,          self.w2,
        };
        for (lists) |list| allocator.free(list);
    }
};

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn up(o: *Ops, data: []const f32, shape: []const c_int) !Arr {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    if (data.len != n) return error.ShapeMismatch;
    return o.own(try mlx.newData(data.ptr, shape, .float32));
}

fn upOpt(o: *Ops, data: []const f32, shape: []const c_int) !?Arr {
    return if (data.len == 0) null else try up(o, data, shape);
}

fn upList(o: *Ops, allocator: std.mem.Allocator, list: [][]f32, shape: []const c_int) ![]?Arr {
    const out = try allocator.alloc(?Arr, list.len);
    errdefer allocator.free(out);
    for (list, out) |slice, *dst| dst.* = try upOpt(o, slice, shape);
    return out;
}

/// Uploads every slice of `w` with the shape `ref_model.Weights` documents. On error the lists already built leak
/// their containers only (the arrays stay with `o`); a caller that fails here tears the whole `Ops` down.
pub fn upload(o: *Ops, allocator: std.mem.Allocator, cfg: Config, w: ref_model.Weights) !GpuWeights {
    const H = ci(cfg.hidden);
    const K = ci(cfg.sconv_kernel);
    const kvhd = ci(cfg.kv_heads * cfg.head_dim);
    const qdim = ci(cfg.heads * cfg.head_dim);
    const split_sum = 2 * kvhd + qdim + ci(cfg.heads * cfg.d_rel) + qdim + ci(cfg.heads);
    const n = cfg.n_layers;
    if (n == 0 or cfg.local.len < n or cfg.n_layers_per_block == 0) return error.ShapeMismatch;
    // rel_proj and the k/v static convs change shape with the layer kind.
    const rel_proj = try allocator.alloc(?Arr, n);
    const k_static = try allocator.alloc(?Arr, n);
    const v_static = try allocator.alloc(?Arr, n);
    for (0..n) |l| {
        const extent = ci(if (cfg.local[l]) cfg.sliding_window else cfg.rel_extent);
        rel_proj[l] = try upOpt(o, w.rel_proj[l], &.{ ci(cfg.d_rel), extent });
        const conv_shape: []const c_int = if (cfg.local[l]) &.{ kvhd, K } else &.{ K, kvhd };
        k_static[l] = try upOpt(o, w.k_sconv_static[l], conv_shape);
        v_static[l] = try upOpt(o, w.v_sconv_static[l], conv_shape);
    }
    const E = ci(cfg.experts);
    const I = ci(cfg.intermediate);
    return .{
        .embed = try up(o, w.embed, &.{ ci(cfg.vocab), H }),
        .embed_norm = try up(o, w.embed_norm, &.{H}),
        .final_norm = try up(o, w.final_norm, &.{H}),
        .lm_head = try up(o, w.lm_head, &.{ ci(cfg.vocab), H }),
        .attn_norm = try upList(o, allocator, w.attn_norm, &.{H}),
        .q_input_norm = try upList(o, allocator, w.q_input_norm, &.{H}),
        .k_input_norm = try upList(o, allocator, w.k_input_norm, &.{H}),
        .v_input_norm = try upList(o, allocator, w.v_input_norm, &.{H}),
        .mlp_norm = try upList(o, allocator, w.mlp_norm, &.{H}),
        .kvqr = try upList(o, allocator, w.kvqr, &.{ split_sum, H }),
        .q_l2_scale = try upList(o, allocator, w.q_l2_scale, &.{qdim}),
        .r_l2_scale = try upList(o, allocator, w.r_l2_scale, &.{ci(cfg.heads * cfg.d_rel)}),
        .rel_proj = rel_proj,
        .k_sconv_static = k_static,
        .k_sconv_proj = try upList(o, allocator, w.k_sconv_proj, &.{ ci(cfg.kv_heads) * K, H }),
        .v_sconv_static = v_static,
        .v_sconv_proj = try upList(o, allocator, w.v_sconv_proj, &.{ ci(cfg.kv_heads) * K, H }),
        .wo = try upList(o, allocator, w.wo, &.{ H, qdim }),
        .attn_sconv = try upList(o, allocator, w.attn_sconv, &.{ H, K }),
        .mlp_sconv = try upList(o, allocator, w.mlp_sconv, &.{ H, K }),
        .gate_w = try upList(o, allocator, w.gate_w, &.{ E, H }),
        .gate_bias = try upList(o, allocator, w.gate_bias, &.{E}),
        .w13 = try upList(o, allocator, w.w13, &.{ E, 2 * I, H }),
        .w2 = try upList(o, allocator, w.w2, &.{ E, H, I }),
        .attn_queries = try up(o, w.attn_queries, &.{ ci((n - 1) * 3), H }),
        .mlp_queries = try up(o, w.mlp_queries, &.{ ci(n), H }),
        .output_query = try up(o, w.output_query, &.{H}),
    };
}

fn raw1(o: *Ops, comptime f: anytype, a: Arr) !Arr {
    const out = try o.slot();
    try mlx.check(f(out, a, o.s));
    return out.*;
}

fn raw2(o: *Ops, comptime f: anytype, a: Arr, b: Arr) !Arr {
    const out = try o.slot();
    try mlx.check(f(out, a, b, o.s));
    return out.*;
}

/// `x [T, in] @ w^T` for `w [out, in]`.
fn linear(o: *Ops, x: Arr, w: Arr) !Arr {
    return o.binary(.mm, x, try o.transpose(w, &.{ 1, 0 }));
}

/// Row `r` of a `[R, H]` array as `[H]`.
fn row(o: *Ops, a: Arr, r: usize, h: c_int) !Arr {
    return o.reshape(try o.slice(a, 0, ci(r), ci(r + 1)), &.{h});
}

fn need(a: ?Arr) !Arr {
    return a orelse error.ShapeMismatch;
}

/// The dense MoE of `step` (route, each picked expert's softcapped SwiGLU, weighted sum) as ops: every expert runs on
/// every row and a `[T, E]` weight matrix (the router's weights at the picked experts, zero elsewhere) combines them.
fn moeDense(outer: *Ops, cfg: Config, gw: GpuWeights, l: usize, x: Arr) !Arr {
    var scratch = Ops{ .s = outer.s };
    defer scratch.deinit();
    const o = &scratch;
    const t = mlx.getShape(x)[0];
    const H = ci(cfg.hidden);
    const E = ci(cfg.experts);
    const I = ci(cfg.intermediate);
    const k = ci(cfg.top_k);
    const r = try prim.route(o, x, try need(gw.gate_w[l]), try need(gw.gate_bias[l]), k, cfg.route_scale);
    var ids_host: [256]u32 = undefined;
    if (cfg.experts > ids_host.len) return error.ShapeMismatch;
    for (0..cfg.experts) |e| ids_host[e] = @intCast(e);
    const ids = try o.own(try mlx.newData(&ids_host, &.{ 1, 1, E }, .uint32));
    const hit = try o.cast(try raw2(o, mlx.mlx_equal, try o.reshape(r.picks, &.{ t, k, 1 }), ids), .float32);
    const dense_w = try o.reduce(try o.binary(.mul, hit, try o.reshape(r.weights, &.{ t, k, 1 })), 1, false, false);
    var out = try o.zeros(&.{ t, H }, .float32);
    const w13 = try need(gw.w13[l]);
    const w2 = try need(gw.w2[l]);
    for (0..cfg.experts) |e| {
        const w13e = try o.reshape(try o.slice(w13, 0, ci(e), ci(e + 1)), &.{ 2 * I, H });
        // Rows interleaved (gate, up): output column 2i is gate i, 2i+1 is up i.
        const gu = try o.reshape(try linear(o, x, w13e), &.{ t, I, 2 });
        const gate = try o.reshape(try o.slice(gu, 2, 0, 1), &.{ t, I });
        const upv = try o.reshape(try o.slice(gu, 2, 1, 2), &.{ t, I });
        const act = try prim.softcapSwiGLU(o, gate, upv, cfg.gate_softcap, cfg.up_softcap);
        const w2e = try o.reshape(try o.slice(w2, 0, ci(e), ci(e + 1)), &.{ H, I });
        const y = try linear(o, act, w2e);
        const we = try o.slice(dense_w, 1, ci(e), ci(e + 1));
        out = try o.binary(.add, out, try o.binary(.mul, y, we));
    }
    return outer.own(try Ops.share(out));
}

fn attnLayer(cfg: Config, l: usize) ref_attn.Layer {
    const is_local = cfg.local[l];
    return .{
        .heads = @intCast(cfg.heads),
        .kv_heads = @intCast(cfg.kv_heads),
        .head_dim = @intCast(cfg.head_dim),
        .d_rel = @intCast(cfg.d_rel),
        .extent = @intCast(if (is_local) cfg.sliding_window else cfg.rel_extent),
        .qk_threshold = cfg.qk_l2_threshold,
        .rel_threshold = cfg.rel_l2_threshold,
        .window = if (is_local) @intCast(cfg.sliding_window) else null,
        .n_floor = if (!is_local and cfg.log_scaling_n_floor > 0) cfg.log_scaling_n_floor else null,
        .alpha = cfg.log_scaling_alpha,
        .v_norm_eps = cfg.rms_norm_eps,
    };
}

/// `ref_model.forward` on the GPU: logits `[T, vocab]` f32 (the softcap applied, ids `>= unpadded_vocab` at -inf),
/// positions `0..T-1`, no cache.
pub fn forward(o: *Ops, allocator: std.mem.Allocator, cfg: Config, gw: GpuWeights, ids: []const u32) !Arr {
    const T = ci(ids.len);
    const H = ci(cfg.hidden);
    const K = ci(cfg.sconv_kernel);
    const kvhd = ci(cfg.kv_heads * cfg.head_dim);
    const qdim = ci(cfg.heads * cfg.head_dim);
    const rdim = ci(cfg.heads * cfg.d_rel);
    const split_sum = 2 * kvhd + qdim + rdim + qdim + ci(cfg.heads);
    const eps = cfg.rms_norm_eps;
    if (ids.len == 0) return error.ShapeMismatch;
    const positions = try allocator.alloc(u32, ids.len);
    defer allocator.free(positions);
    for (positions, 0..) |*p, i| p.* = @intCast(i);

    const id_arr = try o.own(try mlx.newData(ids.ptr, &.{T}, .uint32));
    var partial = try o.rms(try o.take(gw.embed, id_arr, 0), gw.embed_norm, eps);
    var blocks: std.ArrayList(Arr) = .empty;
    defer blocks.deinit(allocator);
    var srcs: std.ArrayList(Arr) = .empty;
    defer srcs.deinit(allocator);

    for (0..cfg.n_layers) |l| {
        // One scratch graph per layer (an `Ops` holds a bounded number of arrays); what the next layer reads
        // (`partial`, the closed blocks) moves to `o`.
        var lo = Ops{ .s = o.s };
        defer lo.deinit();
        const is_local = cfg.local[l];
        const n_streams: usize = if (is_local) 1 else 3;
        var streams: [3]Arr = undefined;
        for (0..n_streams) |i| {
            if (blocks.items.len == 0) {
                streams[i] = partial;
            } else {
                srcs.clearRetainingCapacity();
                try srcs.appendSlice(allocator, blocks.items);
                try srcs.append(allocator, partial);
                streams[i] = try prim.depthAttend(&lo, srcs.items, null, try row(&lo, gw.attn_queries, (l - 1) * 3 + i, H), cfg.normalize_values);
            }
        }
        if (is_local) {
            streams[0] = try lo.rms(streams[0], try need(gw.attn_norm[l]), eps);
        } else {
            streams[0] = try lo.rms(streams[0], try need(gw.q_input_norm[l]), eps);
            streams[1] = try lo.rms(streams[1], try need(gw.k_input_norm[l]), eps);
            streams[2] = try lo.rms(streams[2], try need(gw.v_input_norm[l]), eps);
        }

        // kvqr: one source -> one projection; three -> k from sources.k, v from sources.v, the rest from sources.q.
        const kvqr = try need(gw.kvqr[l]);
        const pq = try linear(&lo, streams[0], kvqr);
        const pk = if (is_local) pq else try linear(&lo, streams[1], kvqr);
        const pv = if (is_local) pq else try linear(&lo, streams[2], kvqr);
        const kc = try lo.slice(pk, 1, 0, kvhd);
        const vc = try lo.slice(pv, 1, kvhd, 2 * kvhd);
        const q = try lo.slice(pq, 1, 2 * kvhd, 2 * kvhd + qdim);
        const r = try lo.slice(pq, 1, 2 * kvhd + qdim, 2 * kvhd + qdim + rdim);
        const gate = try lo.slice(pq, 1, 2 * kvhd + qdim + rdim, 2 * kvhd + 2 * qdim + rdim);
        const sinks = try lo.slice(pq, 1, 2 * kvhd + 2 * qdim + rdim, split_sum);

        // k/v convs: static on a local layer; dynamic on a global one, taps = weight_proj . its input stream.
        var k_conv: Arr = undefined;
        var v_conv: Arr = undefined;
        if (is_local) {
            k_conv = (try prim.shortConv(&lo, kc, try need(gw.k_sconv_static[l]), null)).out;
            v_conv = (try prim.shortConv(&lo, vc, try need(gw.v_sconv_static[l]), null)).out;
        } else {
            const kvh = ci(cfg.kv_heads);
            const taps_k = try lo.reshape(try linear(&lo, streams[1], try need(gw.k_sconv_proj[l])), &.{ T, kvh, K });
            const taps_v = try lo.reshape(try linear(&lo, streams[2], try need(gw.v_sconv_proj[l])), &.{ T, kvh, K });
            k_conv = (try prim.dynamicConv(&lo, kc, kvh, taps_k, try need(gw.k_sconv_static[l]), null)).out;
            v_conv = (try prim.dynamicConv(&lo, vc, kvh, taps_v, try need(gw.v_sconv_static[l]), null)).out;
        }
        const scales: prim.Scales = .{ .q = gw.q_l2_scale[l], .k = null, .r = gw.r_l2_scale[l] };
        const attn_out = try prim.attention(&lo, attnLayer(cfg, l), q, k_conv, v_conv, r, gate, sinks, scales, try need(gw.rel_proj[l]), positions, positions);
        const attention = (try prim.shortConv(&lo, try linear(&lo, attn_out, try need(gw.wo[l])), try need(gw.attn_sconv[l]), null)).out;

        // mlp_input + mlp_norm.
        const boundary = l % cfg.n_layers_per_block == 0;
        srcs.clearRetainingCapacity();
        try srcs.appendSlice(allocator, blocks.items);
        try srcs.append(allocator, partial);
        if (boundary) try srcs.append(allocator, attention);
        const mlp_raw = try prim.depthAttend(&lo, srcs.items, if (boundary) null else attention, try row(&lo, gw.mlp_queries, l, H), cfg.normalize_values);
        const mlp_in = try lo.rms(mlp_raw, try need(gw.mlp_norm[l]), eps);
        const mlp_out = (try prim.shortConv(&lo, try moeDense(&lo, cfg, gw, l, mlp_in), try need(gw.mlp_sconv[l]), null)).out;

        // finalize_layer.
        const sum = try lo.binary(.add, attention, mlp_out);
        if (boundary) {
            try blocks.append(allocator, partial);
            partial = try o.own(try Ops.share(sum));
        } else {
            partial = try o.own(try Ops.share(try lo.binary(.add, partial, sum)));
        }
    }

    // compute_output + final norm + lm_head + softcap + the vocab mask.
    srcs.clearRetainingCapacity();
    try srcs.appendSlice(allocator, blocks.items);
    try srcs.append(allocator, partial);
    const hidden = try o.rms(try prim.depthAttend(o, srcs.items, null, gw.output_query, cfg.normalize_values), gw.final_norm, eps);
    const raw = try linear(o, hidden, gw.lm_head);
    const c = cfg.logit_softcap;
    const capped = try o.binary(.mul, try o.scalar(c, .float32), try raw1(o, mlx.mlx_tanh, try o.binary(.mul, raw, try o.scalar(1.0 / c, .float32))));
    const mask = try allocator.alloc(f32, cfg.vocab);
    defer allocator.free(mask);
    for (mask, 0..) |*m, v| m.* = if (v >= cfg.unpadded_vocab) -std.math.inf(f32) else 0;
    const mask_arr = try o.own(try mlx.newData(mask.ptr, &.{ 1, ci(cfg.vocab) }, .float32));
    return o.binary(.add, capped, mask_arr);
}

// ---------------------------------------------------------------------------------------------
// Tests: the GPU forward against `ref_model.forward` on the oracle's tiny config.
// ---------------------------------------------------------------------------------------------

const testing = std.testing;

fn checkAgainstOracle(ids: []const u32) !void {
    try mlx.requireGpu();
    const a = testing.allocator;
    const cfg = ref_model.tiny;
    const w = try ref_model.randomWeights(a, cfg, 1);
    defer w.deinit(a);
    const want = try a.alloc(f32, ids.len * cfg.vocab);
    defer a.free(want);
    try ref_model.forward(a, cfg, w, ids, want);

    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var o = Ops{ .s = s };
    defer o.deinit();
    const gw = try upload(&o, a, cfg, w);
    defer gw.deinit(a);
    const logits = try forward(&o, a, cfg, gw, ids);
    try mlx.check(mlx.mlx_array_eval(logits));
    const got = (mlx.mlx_array_data_float32(logits) orelse return error.HostRead)[0..want.len];

    var max_err: f32 = 0;
    for (want, got, 0..) |wv, gv, i| {
        if (i % cfg.vocab >= cfg.unpadded_vocab) {
            try testing.expect(std.math.isNegativeInf(wv) and std.math.isNegativeInf(gv));
            continue;
        }
        max_err = @max(max_err, @abs(wv - gv));
    }
    if (max_err >= 1e-3) std.debug.print("inkling2 forward_ops: {d} tokens, max |logit err| {d}\n", .{ ids.len, max_err });
    try testing.expect(max_err < 1e-3);
}

test "inkling2_forward_ops: 6 tokens match ref_model.forward" {
    try checkAgainstOracle(&.{ 3, 17, 5, 29, 0, 11 });
}

test "inkling2_forward_ops: 10 tokens, past the sliding window and the rel extent, match ref_model.forward" {
    try checkAgainstOracle(&.{ 1, 4, 9, 16, 25, 2, 7, 14, 21, 28 });
}
