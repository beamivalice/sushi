//! Inkling-2's bundled block drafter (`mtp.safetensors`, a DFlash/DSpark-style MTP head), greedy, one lane.
//!
//! A block of one anchor row (the committed token as the trunk's stream enters visit 0: `embed_norm(embed(t1))`) and
//! `block - 1` copies of the trained `mask_embed` runs through a few pre-norm layers. Each layer mixes the trunk's
//! taps (`stepTaps`: the stream entering a few visits and the final-normed output) with its own softmax weights, norms
//! the mix and projects it to context keys and values (rotated at their absolute positions); the block attends that
//! context and itself in both directions. The mask rows go through the trunk's LM head, and an RNN Markov head adds
//! each row a bias from the token drafted before it, so the block chains left to right off one forward. Drafts only:
//! the trunk verifies every one. Ported from oMLX/mlx-serve's `draft.zig` (Apache-2.0) single-lane path.

const std = @import("std");
const mlx = @import("../mlx.zig");
const mlx_ops = @import("../mlx_ops.zig");
const mtp_load = @import("inkling2_mtp_load.zig");
const QW = @import("inkling2_forward_ops.zig").QW;

const Ops = mlx_ops.Ops;
const Arr = mlx.mlx_array;

pub const Geometry = struct {
    hidden: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    rank: u32,
    /// Real vocabulary rows (the LM head may be padded past it).
    vocab: u32,
    block: u32 = 8,
    /// Local layers attend the newest `window - 1` committed positions; the others attend all of them.
    window: u32 = 1024,
    local: []const bool,
    eps: f32 = 1e-6,
    theta: f32 = 1e6,
};

/// Incremental context cache for `draftCached`: per layer the projected, normed and rotated context K and V
/// (`[1, kv_heads, len, hd]` bf16) plus the last taps row (for `newest`). `len` is the number of covered
/// positions: rows `0..len` are cached.
pub const ContextCache = struct {
    alloc: std.mem.Allocator,
    k: []Arr,
    v: []Arr,
    last: Arr,
    len: usize,

    pub fn init(alloc: std.mem.Allocator, layers: usize) !ContextCache {
        const k = try alloc.alloc(Arr, layers);
        errdefer alloc.free(k);
        const v = try alloc.alloc(Arr, layers);
        errdefer alloc.free(v);
        for (k) |*a| a.* = mlx.mlx_array_new();
        for (v) |*a| a.* = mlx.mlx_array_new();
        return .{ .alloc = alloc, .k = k, .v = v, .last = mlx.mlx_array_new(), .len = 0 };
    }

    pub fn deinit(c: *ContextCache) void {
        for (c.k) |a| _ = mlx.mlx_array_free(a);
        for (c.v) |a| _ = mlx.mlx_array_free(a);
        _ = mlx.mlx_array_free(c.last);
        c.alloc.free(c.k);
        c.alloc.free(c.v);
    }
};

pub const Drafter = struct {
    w: *const mtp_load.MtpArrays,
    geo: Geometry,
    lm_head: Arr,
    embed: Arr,
    embed_norm: Arr,
    /// `astype(astype(softmax(f32(fuse_weight)), bf16), f32)` as `[layers + 1, taps, 1]`.
    alpha: Arr,
    /// The Markov latent folded through `hidden_out` and the LM head: `[rank, vocab_pad]` and `[vocab_pad]`.
    fold: Arr,
    fold_bias: Arr,
    /// The trunk's quantized LM head (`GpuWeights.lm_head_q`), when it has one: the block rows go through it.
    lm_head_q: ?QW = null,

    pub fn init(s: mlx.mlx_stream, w: *const mtp_load.MtpArrays, geo: Geometry, lm_head: Arr, embed: Arr, embed_norm: Arr) !Drafter {
        var o = Ops{ .s = s };
        defer o.deinit();
        const fsh = mlx.getShape(w.fuse_weight);
        if (fsh.len != 2 or fsh[0] != @as(c_int, @intCast(w.layers.len + 1))) return error.Inkling2DraftGeometry;
        const sm = try o.softmax(try o.cast(w.fuse_weight, .float32), -1);
        const alpha = try o.reshape(try o.cast(try o.cast(sm, .bfloat16), .float32), &.{ fsh[0], fsh[1], 1 });
        // head(hidden_out(latent)) = latent @ (head @ hidden_out)ᵀ + head @ hidden_out_bias.
        const head32 = try o.cast(lm_head, .float32);
        const fold_vr = try o.binary(.mm, head32, try o.cast(w.markov_hidden_out_weight, .float32)); // [V, R]
        const fold = try o.cast(try o.transpose(fold_vr, &.{ 1, 0 }), .bfloat16);
        const ob = try o.reshape(try o.cast(w.markov_hidden_out_bias, .float32), &.{ -1, 1 });
        const fold_bias = try o.reshape(try o.binary(.mm, head32, ob), &.{-1});
        const keep = [_]Arr{ alpha, fold, fold_bias };
        for (keep) |a| try mlx.check(mlx.mlx_array_eval(a));
        return .{
            .w = w,
            .geo = geo,
            .lm_head = lm_head,
            .embed = embed,
            .embed_norm = embed_norm,
            .alpha = try Ops.share(alpha),
            .fold = try Ops.share(fold),
            .fold_bias = try Ops.share(fold_bias),
        };
    }

    fn head(d: *const Drafter, o: *Ops, rows: Arr) !Arr {
        const q = d.lm_head_q orelse return linear(o, rows, d.lm_head);
        const xb = if (mlx.mlx_array_dtype(rows) != .bfloat16) try o.cast(rows, .bfloat16) else rows;
        return o.cast(try o.qmmBits(xb, q.w, q.s, q.b, true, q.bits), .float32);
    }

    pub fn deinit(d: *Drafter) void {
        for ([_]Arr{ d.alpha, d.fold, d.fold_bias }) |a| _ = mlx.mlx_array_free(a);
    }

    /// Projects, norms and rotates ONLY the new taps rows `first .. first + m` of `taps_new [m, taps, hidden]`
    /// into `cache`, which must satisfy `first == cache.len`. Appends per-layer bf16 context K/V and stores the
    /// last taps row (for `newest`). The caller owns and frees the cache.
    pub fn appendContext(d: *const Drafter, o: *Ops, cache: *ContextCache, taps_new: Arr, first: usize) !void {
        if (first != cache.len) return error.Inkling2DraftCacheGap;
        const taps32 = try o.cast(taps_new, .float32);
        const m: c_int = @intCast(mlx.getShape(taps32)[0]);
        if (m < 1) return error.Inkling2DraftCacheEmpty;
        const at: c_int = @intCast(first);
        for (d.w.layers, 0..) |*L, i| {
            const ctx = try d.mix(o, taps32, i, L.dflare_norm);
            const kc = try o.cast(try d.heads(o, try linear(o, ctx, L.k_proj_ctx), d.geo.kv_heads, L.k_norm_ctx, at), .bfloat16);
            const vc = try o.cast(try d.heads(o, try linear(o, ctx, L.v_proj_ctx), d.geo.kv_heads, null, null), .bfloat16);
            const old_k = cache.k[i];
            const old_v = cache.v[i];
            if (cache.len == 0) {
                cache.k[i] = try Ops.share(kc);
                cache.v[i] = try Ops.share(vc);
            } else {
                cache.k[i] = try Ops.share(try o.concat(&.{ old_k, kc }, 2));
                cache.v[i] = try Ops.share(try o.concat(&.{ old_v, vc }, 2));
            }
            _ = mlx.mlx_array_free(old_k);
            _ = mlx.mlx_array_free(old_v);
        }
        // Evaluated now, so the cache never carries a growing chain of lazy concats.
        for (cache.k, cache.v) |kx, vx| {
            try mlx.check(mlx.mlx_array_eval(kx));
            try mlx.check(mlx.mlx_array_eval(vx));
        }
        const last = try Ops.share(try o.slice(taps32, 0, m - 1, m));
        _ = mlx.mlx_array_free(cache.last);
        cache.last = last;
        cache.len += @intCast(m);
    }

    /// Drops cached positions `len..cache.len` (when positions are undone; normally not needed because only
    /// accepted rows are appended). `last` stays until the next `appendContext` overwrites it.
    pub fn truncateContext(d: *const Drafter, o: *Ops, cache: *ContextCache, len: usize) !void {
        if (len > cache.len) return error.Inkling2DraftCacheGap;
        const to: c_int = @intCast(len);
        for (d.w.layers, 0..) |_, i| {
            const old_k = cache.k[i];
            const old_v = cache.v[i];
            cache.k[i] = try Ops.share(try o.slice(old_k, 2, 0, to));
            cache.v[i] = try Ops.share(try o.slice(old_v, 2, 0, to));
            _ = mlx.mlx_array_free(old_k);
            _ = mlx.mlx_array_free(old_v);
        }
        cache.len = len;
    }

    /// The taps `[n, taps, hidden]` f32 mixed with weight row `row` and normed by `norm`: `[n, hidden]`.
    fn mix(d: *const Drafter, o: *Ops, taps: Arr, row: usize, norm: Arr) !Arr {
        const r: c_int = @intCast(row);
        const a = try o.slice(d.alpha, 0, r, r + 1); // [1, taps, 1]
        const mixed = try o.reduce(try o.binary(.mul, taps, a), 1, false, false);
        return o.rms(mixed, norm, d.geo.eps);
    }

    /// `x [n, count*hd]` as heads `[1, count, n, hd]`, normed per head (null = not), rotated from position `at` (null = not).
    fn heads(d: *const Drafter, o: *Ops, x: Arr, count: u32, norm: ?Arr, at: ?c_int) !Arr {
        const n = mlx.getShape(x)[0];
        const hd: c_int = @intCast(d.geo.head_dim);
        var h = try o.reshape(x, &.{ n, @intCast(count), hd });
        if (norm) |nw| h = try o.rms(h, nw, d.geo.eps);
        h = try o.transpose(try o.reshape(h, &.{ 1, n, @intCast(count), hd }), &.{ 0, 2, 1, 3 });
        const p = at orelse return h;
        const out = try o.slot();
        try mlx.check(mlx.mlx_fast_rope(out, h, hd, false, .{ .value = d.geo.theta, .has_value = true }, 1.0, p, .{ .ctx = null }, o.s));
        return out.*;
    }

    /// Proposes `block - 1` tokens after `t1`, the token committed at position `P` = `taps.shape[0]`.
    /// `taps [P, taps, hidden]` are the trunk's taps for positions `0..P` (`stepTaps`). Recomputes the context
    /// keys and values every call. The returned array `[block - 1]` int32 is lazy; the caller evaluates it.
    pub fn draft(d: *const Drafter, o: *Ops, taps: Arr, t1: u32) !Arr {
        const g = d.geo;
        const P = mlx.getShape(taps)[0];
        if (P < 1) return error.Inkling2DraftNoContext;
        const block: c_int = @intCast(g.block);
        const hidden: c_int = @intCast(g.hidden);
        const taps32 = try o.cast(taps, .float32);

        // The anchor (`embed_norm(embed(t1))`, the stream entering visit 0) and `block - 1` mask rows.
        const t1_arr = try o.own(mlx.mlx_array_new_data(&@as(i32, @intCast(t1)), &[_]c_int{1}, 1, .int32));
        const anchor = try o.rms(try o.cast(try o.take(d.embed, t1_arr, 0), .float32), d.embed_norm, g.eps);
        const masks = try o.broadcast(try o.reshape(try o.cast(d.w.mask_embed, .float32), &.{ 1, hidden }), &.{ block - 1, hidden });
        var h = try o.concat(&.{ anchor, masks }, 0); // [block, H]

        const none_mask = try o.own(mlx.mlx_array_new());
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(g.head_dim)));
        for (d.w.layers, 0..) |*L, i| {
            const local = i < g.local.len and g.local[i];
            const keep: c_int = @intCast(g.window - 1);
            const c0: c_int = if (local and P > keep) P - keep else 0;
            const ctx_taps = if (c0 == 0) taps32 else try o.slice(taps32, 0, c0, P);
            const ctx = try d.mix(o, ctx_taps, i, L.dflare_norm);
            const kc = try d.heads(o, try linear(o, ctx, L.k_proj_ctx), g.kv_heads, L.k_norm_ctx, c0);
            const vc = try d.heads(o, try linear(o, ctx, L.v_proj_ctx), g.kv_heads, null, null);

            const x = try o.rms(h, L.input_layernorm, g.eps);
            const q = try d.heads(o, try linear(o, x, L.q_proj), g.heads, L.q_norm, P);
            const kb = try d.heads(o, try linear(o, x, L.k_proj), g.kv_heads, L.k_norm, P);
            const vb = try d.heads(o, try linear(o, x, L.v_proj), g.kv_heads, null, null);
            const keys = try o.concat(&.{ kc, kb }, 2);
            const values = try o.concat(&.{ vc, vb }, 2);
            const att = try o.slot();
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(att, q, keys, values, scale, "", none_mask, .{ .ctx = null }, false, o.s));
            const read = try o.reshape(try o.transpose(att.*, &.{ 0, 2, 1, 3 }), &.{ block, -1 });
            const mid = try o.binary(.add, h, try linear(o, read, L.o_proj));
            const y = try o.rms(mid, L.post_attention_layernorm, g.eps);
            const act = try o.binary(.mul, try o.silu(try linear(o, y, L.gate_proj)), try linear(o, y, L.up_proj));
            h = try o.binary(.add, mid, try linear(o, act, L.down_proj));
        }

        const rows = try o.slice(try o.rms(h, d.w.norm, g.eps), 0, 1, block); // [block-1, H]
        const base = try d.head(o, rows); // [block-1, Vpad] f32
        const newest = try d.mix(o, try o.slice(taps32, 0, P - 1, P), d.w.layers.len, d.w.markov_dflare_norm); // [1, H]

        // The Markov chain: each row's logits get a bias from the token drafted before it.
        const R: c_int = @intCast(g.rank);
        var state = try o.zeros(&.{ 1, R }, .float32);
        var prev = t1_arr;
        var drafted: [16]Arr = undefined;
        const steps: usize = @intCast(block - 1);
        const one = try o.scalar(1, .float32);
        for (0..steps) |si| {
            const at: c_int = @intCast(si);
            const last = try o.cast(try o.take(d.w.markov_w1, prev, 0), .float32); // [1, R]
            const fed = try o.concat(&.{ state, last, try o.slice(rows, 0, at, at + 1), newest }, 1);
            const p = try o.binary(.add, try linear(o, fed, d.w.markov_rnn_proj_weight), try o.cast(d.w.markov_rnn_proj_bias, .float32));
            const keep_gate = try o.unary(.sigmoid, try o.slice(p, 1, 0, R));
            const cand = try tanh(o, try o.slice(p, 1, R, 2 * R));
            state = try o.binary(.add, try o.binary(.mul, keep_gate, state), try o.binary(.mul, try o.binary(.sub, one, keep_gate), cand));
            const latent = try tanh(o, try o.slice(p, 1, 2 * R, 3 * R));
            const bias = try o.binary(.add, try o.binary(.mm, try o.cast(latent, .bfloat16), d.fold), try o.cast(d.fold_bias, .bfloat16));
            const base_row = try o.slice(base, 0, at, at + 1);
            const with_bias = try o.binary(.add, base_row, try o.cast(bias, .float32));
            const logits = try o.slice(with_bias, 1, 0, @intCast(g.vocab));
            const am = try o.slot();
            try mlx.check(mlx.mlx_argmax_axis(am, logits, 1, false, o.s));
            prev = try o.cast(am.*, .int32);
            drafted[si] = prev;
        }
        return o.concat(drafted[0..steps], 0);
    }

    /// Like `draft`, but the context keys and values come from `cache` (local layers read only the newest
    /// `window - 1` cached positions; global ones read all of them) and `newest` from the stored last taps row.
    /// `P = cache.len`. The returned array `[block - 1]` int32 is lazy; the caller evaluates it.
    pub fn draftCached(d: *const Drafter, o: *Ops, cache: *const ContextCache, t1: u32) !Arr {
        const g = d.geo;
        const P = cache.len;
        if (P < 1) return error.Inkling2DraftNoContext;
        const block: c_int = @intCast(g.block);
        const hidden: c_int = @intCast(g.hidden);
        const Pc: c_int = @intCast(P);

        // The anchor (`embed_norm(embed(t1))`, the stream entering visit 0) and `block - 1` mask rows.
        const t1_arr = try o.own(mlx.mlx_array_new_data(&@as(i32, @intCast(t1)), &[_]c_int{1}, 1, .int32));
        const anchor = try o.rms(try o.cast(try o.take(d.embed, t1_arr, 0), .float32), d.embed_norm, g.eps);
        const masks = try o.broadcast(try o.reshape(try o.cast(d.w.mask_embed, .float32), &.{ 1, hidden }), &.{ block - 1, hidden });
        var h = try o.concat(&.{ anchor, masks }, 0); // [block, H]

        const none_mask = try o.own(mlx.mlx_array_new());
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(g.head_dim)));
        for (d.w.layers, 0..) |*L, i| {
            const local = i < g.local.len and g.local[i];
            const keep: c_int = @intCast(g.window - 1);
            const c0: c_int = if (local and P > keep) Pc - keep else 0;
            const kc = try o.cast(try o.slice(cache.k[i], 2, c0, Pc), .float32);
            const vc = try o.cast(try o.slice(cache.v[i], 2, c0, Pc), .float32);

            const x = try o.rms(h, L.input_layernorm, g.eps);
            const q = try d.heads(o, try linear(o, x, L.q_proj), g.heads, L.q_norm, Pc);
            const kb = try d.heads(o, try linear(o, x, L.k_proj), g.kv_heads, L.k_norm, Pc);
            const vb = try d.heads(o, try linear(o, x, L.v_proj), g.kv_heads, null, null);
            const keys = try o.concat(&.{ kc, kb }, 2);
            const values = try o.concat(&.{ vc, vb }, 2);
            const att = try o.slot();
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(att, q, keys, values, scale, "", none_mask, .{ .ctx = null }, false, o.s));
            const read = try o.reshape(try o.transpose(att.*, &.{ 0, 2, 1, 3 }), &.{ block, -1 });
            const mid = try o.binary(.add, h, try linear(o, read, L.o_proj));
            const y = try o.rms(mid, L.post_attention_layernorm, g.eps);
            const act = try o.binary(.mul, try o.silu(try linear(o, y, L.gate_proj)), try linear(o, y, L.up_proj));
            h = try o.binary(.add, mid, try linear(o, act, L.down_proj));
        }

        const rows = try o.slice(try o.rms(h, d.w.norm, g.eps), 0, 1, block); // [block-1, H]
        const base = try d.head(o, rows); // [block-1, Vpad] f32
        const newest = try d.mix(o, cache.last, d.w.layers.len, d.w.markov_dflare_norm); // [1, H]

        // The Markov chain: each row's logits get a bias from the token drafted before it.
        const R: c_int = @intCast(g.rank);
        var state = try o.zeros(&.{ 1, R }, .float32);
        var prev = t1_arr;
        var drafted: [16]Arr = undefined;
        const steps: usize = @intCast(block - 1);
        const one = try o.scalar(1, .float32);
        for (0..steps) |si| {
            const at: c_int = @intCast(si);
            const last = try o.cast(try o.take(d.w.markov_w1, prev, 0), .float32); // [1, R]
            const fed = try o.concat(&.{ state, last, try o.slice(rows, 0, at, at + 1), newest }, 1);
            const p = try o.binary(.add, try linear(o, fed, d.w.markov_rnn_proj_weight), try o.cast(d.w.markov_rnn_proj_bias, .float32));
            const keep_gate = try o.unary(.sigmoid, try o.slice(p, 1, 0, R));
            const cand = try tanh(o, try o.slice(p, 1, R, 2 * R));
            state = try o.binary(.add, try o.binary(.mul, keep_gate, state), try o.binary(.mul, try o.binary(.sub, one, keep_gate), cand));
            const latent = try tanh(o, try o.slice(p, 1, 2 * R, 3 * R));
            const bias = try o.binary(.add, try o.binary(.mm, try o.cast(latent, .bfloat16), d.fold), try o.cast(d.fold_bias, .bfloat16));
            const base_row = try o.slice(base, 0, at, at + 1);
            const with_bias = try o.binary(.add, base_row, try o.cast(bias, .float32));
            const logits = try o.slice(with_bias, 1, 0, @intCast(g.vocab));
            const am = try o.slot();
            try mlx.check(mlx.mlx_argmax_axis(am, logits, 1, false, o.s));
            prev = try o.cast(am.*, .int32);
            drafted[si] = prev;
        }
        return o.concat(drafted[0..steps], 0);
    }
};

fn linear(o: *Ops, x: Arr, w: Arr) !Arr {
    if (mlx.mlx_array_dtype(w) == .bfloat16) {
        const xb = if (mlx.mlx_array_dtype(x) != .bfloat16) try o.cast(x, .bfloat16) else x;
        return o.cast(try o.binary(.mm, xb, try o.transpose(w, &.{ 1, 0 })), .float32);
    }
    const xf = if (mlx.mlx_array_dtype(x) != .float32) try o.cast(x, .float32) else x;
    return o.binary(.mm, xf, try o.transpose(w, &.{ 1, 0 }));
}

fn tanh(o: *Ops, x: Arr) !Arr {
    const out = try o.slot();
    try mlx.check(mlx.mlx_tanh(out, x, o.s));
    return out.*;
}

// ── tests ──

const testing = std.testing;

/// A deterministic pseudo-random f32 array of `shape` scaled by `scale`.
fn randArr(o: *Ops, shape: []const c_int, seed: u64, scale: f32) !Arr {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const buf = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(buf);
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (buf) |*v| v.* = (r.float(f32) * 2 - 1) * scale;
    const a = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
    const owned = try o.own(a);
    try mlx.check(mlx.mlx_array_eval(owned));
    return owned;
}

fn tinyWeights(o: *Ops, layers: []mtp_load.MtpLayer, H: c_int, heads: c_int, kvh: c_int, hd: c_int, inter: c_int, R: c_int, V: c_int) !mtp_load.MtpArrays {
    var seed: u64 = 7;
    const S = struct {
        fn next(sd: *u64) u64 {
            sd.* += 1;
            return sd.*;
        }
    };
    for (layers) |*L| {
        L.* = .{
            .dflare_norm = try randArr(o, &.{H}, S.next(&seed), 1),
            .input_layernorm = try randArr(o, &.{H}, S.next(&seed), 1),
            .post_attention_layernorm = try randArr(o, &.{H}, S.next(&seed), 1),
            .gate_proj = try randArr(o, &.{ inter, H }, S.next(&seed), 0.3),
            .up_proj = try randArr(o, &.{ inter, H }, S.next(&seed), 0.3),
            .down_proj = try randArr(o, &.{ H, inter }, S.next(&seed), 0.3),
            .q_proj = try randArr(o, &.{ heads * hd, H }, S.next(&seed), 0.3),
            .k_proj = try randArr(o, &.{ kvh * hd, H }, S.next(&seed), 0.3),
            .v_proj = try randArr(o, &.{ kvh * hd, H }, S.next(&seed), 0.3),
            .k_proj_ctx = try randArr(o, &.{ kvh * hd, H }, S.next(&seed), 0.3),
            .v_proj_ctx = try randArr(o, &.{ kvh * hd, H }, S.next(&seed), 0.3),
            .o_proj = try randArr(o, &.{ H, heads * hd }, S.next(&seed), 0.3),
            .q_norm = try randArr(o, &.{hd}, S.next(&seed), 1),
            .k_norm = try randArr(o, &.{hd}, S.next(&seed), 1),
            .k_norm_ctx = try randArr(o, &.{hd}, S.next(&seed), 1),
        };
    }
    return .{
        .fuse_weight = try randArr(o, &.{ @intCast(layers.len + 1), 4 }, 101, 1),
        .mask_embed = try randArr(o, &.{H}, 102, 1),
        .norm = try randArr(o, &.{H}, 103, 1),
        .markov_dflare_norm = try randArr(o, &.{H}, 104, 1),
        .markov_hidden_out_bias = try randArr(o, &.{H}, 105, 0.3),
        .markov_hidden_out_weight = try randArr(o, &.{ H, R }, 106, 0.3),
        .markov_w1 = try randArr(o, &.{ V, R }, 107, 0.3),
        .markov_rnn_proj_bias = try randArr(o, &.{3 * R}, 108, 0.3),
        .markov_rnn_proj_weight = try randArr(o, &.{ 3 * R, 2 * R + 2 * H }, 109, 0.3),
        .layers = layers,
        .rank = @intCast(R),
        .intermediate = @intCast(inter),
    };
}

test "inkling2_drafter: tiny random drafter proposes block-1 valid tokens, deterministically" {
    const s = mlx.gpuStream();
    var o = Ops{ .s = s };
    defer o.deinit();
    var ow = Ops{ .s = s };
    defer ow.deinit();
    const H: c_int = 16;
    const V: c_int = 50;
    var layers: [3]mtp_load.MtpLayer = undefined;
    const w = try tinyWeights(&ow, &layers, H, 4, 2, 4, 32, 8, V);
    const local = [_]bool{ true, false, true };
    const geo: Geometry = .{ .hidden = 16, .heads = 4, .kv_heads = 2, .head_dim = 4, .rank = 8, .vocab = 45, .window = 4, .local = &local };
    const lm_head = try randArr(&o, &.{ V, H }, 201, 0.5);
    const embed = try randArr(&o, &.{ V, H }, 202, 0.5);
    const embed_norm = try randArr(&o, &.{H}, 203, 1);
    var d = try Drafter.init(s, &w, geo, lm_head, embed, embed_norm);
    defer d.deinit();
    const taps = try randArr(&o, &.{ 6, 4, H }, 204, 1);
    var got: [2][7]i32 = undefined;
    for (0..2) |k| {
        var od = Ops{ .s = s };
        defer od.deinit();
        const toks = try d.draft(&od, taps, 3);
        try mlx.check(mlx.mlx_array_eval(toks));
        try testing.expectEqualSlices(c_int, &.{7}, mlx.getShape(toks));
        const data = (mlx.mlx_array_data_int32(toks) orelse return error.HostRead)[0..7];
        @memcpy(&got[k], data);
        for (data) |t| try testing.expect(t >= 0 and t < 45);
    }
    try testing.expectEqualSlices(i32, &got[0], &got[1]);
    // A different anchor changes the chain (the Markov head reads the token before each row).
    var od = Ops{ .s = s };
    defer od.deinit();
    const other = try d.draft(&od, taps, 11);
    try mlx.check(mlx.mlx_array_eval(other));
}

test "inkling2_drafter: draftCached after appending taps in chunks matches draft exactly" {
    const s = mlx.gpuStream();
    var o = Ops{ .s = s };
    defer o.deinit();
    var ow = Ops{ .s = s };
    defer ow.deinit();
    const H: c_int = 16;
    const V: c_int = 50;
    var layers: [3]mtp_load.MtpLayer = undefined;
    const w = try tinyWeights(&ow, &layers, H, 4, 2, 4, 32, 8, V);
    const local = [_]bool{ true, false, true };
    const geo: Geometry = .{ .hidden = 16, .heads = 4, .kv_heads = 2, .head_dim = 4, .rank = 8, .vocab = 45, .window = 4, .local = &local };
    const lm_head = try randArr(&o, &.{ V, H }, 201, 0.5);
    const embed = try randArr(&o, &.{ V, H }, 202, 0.5);
    const embed_norm = try randArr(&o, &.{H}, 203, 1);
    var d = try Drafter.init(s, &w, geo, lm_head, embed, embed_norm);
    defer d.deinit();
    const taps = try randArr(&o, &.{ 6, 4, H }, 204, 1);

    var od = Ops{ .s = s };
    defer od.deinit();
    const toks = try d.draft(&od, taps, 3);
    try mlx.check(mlx.mlx_array_eval(toks));
    const want = (mlx.mlx_array_data_int32(toks) orelse return error.HostRead)[0..7];

    var cache = try ContextCache.init(testing.allocator, layers.len);
    defer cache.deinit();
    // Append the taps in chunks 2 + 3 + 1 rows, requiring `first == cache.len`.
    const chunks = [_]struct { start: c_int, end: c_int, first: usize }{
        .{ .start = 0, .end = 2, .first = 0 },
        .{ .start = 2, .end = 5, .first = 2 },
        .{ .start = 5, .end = 6, .first = 5 },
    };
    for (chunks) |ch| {
        const part = try o.slice(taps, 0, ch.start, ch.end);
        try d.appendContext(&o, &cache, part, ch.first);
    }
    try testing.expectEqual(@as(usize, 6), cache.len);

    var oc = Ops{ .s = s };
    defer oc.deinit();
    const cached = try d.draftCached(&oc, &cache, 3);
    try mlx.check(mlx.mlx_array_eval(cached));
    const got = (mlx.mlx_array_data_int32(cached) orelse return error.HostRead)[0..7];
    try testing.expectEqualSlices(i32, want, got);
}
