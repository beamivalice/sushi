//! Hy4.1-Flash's forward, composed from the engine's existing ops (`tensor_ops.Ops`) on Sushi 2.0 Cooler.
//! Runs on the GPU engine stream when served and on the CPU stream in parity tests. Each piece takes
//! the release's own tensors by their checkpoint names.
const std = @import("std");
const api = @import("../tensor/api.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const hck = @import("../hc_kernels.zig");
const sparse = @import("../sparse_select.zig");
const Arr = api.Arr;
const hy4_stq = @import("hy4_stq.zig");
const hy4_absorb = @import("hy4_absorb.zig");
const hy4_attn = @import("hy4_attn.zig");
const hy4_rope = @import("hy4_rope.zig");
const hy4_norm = @import("hy4_norm.zig");
const hy4_chain = @import("hy4_chain.zig");
const hy4_engram_gate = @import("hy4_engram_gate.zig");
const hy4_route = @import("hy4_route.zig");
const hy4_row = @import("hy4_row.zig");
const hy4_hc = @import("hy4_hc.zig");
const hy4_index = @import("hy4_index.zig");
const hy4_front = @import("hy4_front.zig");
const router_pf_nax = @import("../router_pf_nax.zig");
const types = @import("hy4_forward_types.zig");
const tp = @import("../tp_types.zig");

noinline fn tpSumBf16(o: *Ops, x: Arr) !Arr {
    return tp.sum(o, try o.cast(x, .bfloat16));
}

/// Sums two partial tensors into one BF16 tensor for TP AllReduce with minimal dispatches:
/// - BF16 + BF16: 1 dispatch (`bin_add_bf16`, zero f32 round-trip casts).
/// - F32 + F32: 2 dispatches (`bin_add_f32` + `cast_bf16`, preserving f32 sum precision).
/// - Mixed: 2 dispatches (`cast_bf16` + `bin_add_bf16`).
pub fn sumPairBf16Local(o: *Ops, a: Arr, b: Arr) !Arr {
    const ad = api.dtype(a);
    const bd = api.dtype(b);
    if (ad == .bfloat16 and bd == .bfloat16) return o.binary(.add, a, b);
    if (ad == .float32 and bd == .float32) return o.cast(try o.binary(.add, a, b), .bfloat16);
    return o.binary(.add, try o.cast(a, .bfloat16), try o.cast(b, .bfloat16));
}

noinline fn tpSumPairBf16(o: *Ops, a: Arr, b: Arr) !Arr {
    return tp.sum(o, try sumPairBf16Local(o, a, b));
}
/// A trunk linear: the stored weight, or an STQ pack's trellis bank (`hy4_stq`).
pub const Lin = types.Lin;

/// One hyper-connection mix's tensors: `hc_fn` [2n, n·D], `hc_base` [2n], `hc_scale` [2] (f32 in the release).
pub const Mix = types.Mix;

/// What a mix gives: `post` [T, n], the weight each stream takes of the sublayer's output, and `x` [T, D], the
/// collapsed row the sublayer reads.
pub const Mixed = types.Mixed;

/// What a calibration tap reads, by the linears that read it.
pub const TapKind = types.TapKind;

/// Reads a forward without changing it. Arrays are valid for the call only; a sink that keeps one copies it.
pub const Tap = types.Tap;

/// The tap and the layer a piece of the forward runs for; null on the default path, which then makes no call of the
/// tap's.
pub const At = types.At;

/// The iHC pre/post mix over the `n` streams `h` [T, n, D] (transformers `HYV4HyperConnection`, llama.cpp `hc_mixes`):
/// `m = (flat · fnᵀ) · rsqrt(mean(flat²) + ε_norm)` over `flat` = the streams side by side in f32;
/// `pre = σ(m[:n]·s₀ + b[:n]) + ε`, `post = magnitude·σ(m[n:]·s₁ + b[n:]) + ε`, `x = Σ_c pre_c · h_c`.
pub fn mix(o: *Ops, h: Arr, w: Mix, n: c_int, magnitude: f32, eps: f32, norm_eps: f32) !Mixed {
    const shape = api.getShape(h);
    const t = shape[0];
    const d = shape[2];
    const flat = try o.cast(try o.reshape(h, &.{ t, n * d }), .float32);
    const mixes = try o.binary(.mul, try o.binary(.mm, flat, try o.transpose(try o.cast(w.fn_, .float32), &.{ 1, 0 })), try rowRsqrt(o, flat, norm_eps));
    const scale = try o.cast(w.scale, .float32);
    const base = try o.cast(w.base, .float32);
    const pre_logit = try o.binary(.add, try o.binary(.mul, try o.slice(mixes, 1, 0, n), try o.slice(scale, 0, 0, 1)), try o.slice(base, 0, 0, n));
    const post_logit = try o.binary(.add, try o.binary(.mul, try o.slice(mixes, 1, n, 2 * n), try o.slice(scale, 0, 1, 2)), try o.slice(base, 0, n, 2 * n));
    const epsilon = try o.scalar(eps, .float32);
    const pre = try o.binary(.add, try o.unary(.sigmoid, pre_logit), epsilon);
    const post = try o.binary(.add, try o.binary(.mul, try o.unary(.sigmoid, post_logit), try o.scalar(magnitude, .float32)), epsilon);
    return .{ .post = post, .x = try collapse(o, h, pre) };
}

fn hcKernels(o: *Ops) bool {
    return api.streamIsGpu(o.s);
}

fn hcTiledApplies(hc: c_int, norm_w: Arr) bool {
    return (hc == 2 or hc == 4 or hc == 8) and hy4_hc.f32OrBf16(norm_w);
}

fn hcWeightsF32(o: *Ops, w: Mix) !hck.HcWeights {
    return .{ .fn_w = try o.cast(w.fn_, .float32), .scale = try o.cast(w.scale, .float32), .base = try o.cast(w.base, .float32) };
}

fn ownAll(o: *Ops, arrs: []const Arr) !void {
    for (arrs, 0..) |a, i| {
        _ = o.own(a) catch |e| {
            for (arrs[i + 1 ..]) |rem| api.free(rem);
            return e;
        };
    }
}

fn ownExpanded(o: *Ops, r: hy4_hc.Normed) !Expanded {
    try ownAll(o, &.{ r.m.?, r.post, r.h });
    return .{ .m = r.m.?, .mixed = .{ .post = r.post, .x = r.h } };
}

fn ownIdentityMixed(o: *Ops, r: hy4_hc.IdentityNormed) !Mixed {
    try ownAll(o, &.{ r.pre, r.post, r.h });
    return .{ .post = r.post, .x = r.h };
}

/// `mix`, then the collapsed row rms-normed by `norm_w`: on a GPU stream one mix kernel and one split, collapse and
/// norm kernel, else the op chain.
pub fn mixNorm(o: *Ops, h: Arr, w: Mix, n: c_int, magnitude: f32, eps: f32, norm_eps: f32, norm_w: Arr) !Mixed {
    if (hcKernels(o)) {
        const hf = try o.cast(h, .float32);
        const hw: hck.HcWeights = .{ .fn_w = w.fn_, .scale = w.scale, .base = w.base };
        if (hy4_hc.fusedApplies(o.s, hf, hw, norm_w)) {
            const k = try o.own(try hy4_hc.identityEps(norm_eps, eps, magnitude));
            const r = try hy4_hc.mixNorm(o.s, try o.contiguous(hf), hw, k, norm_w);
            try ownAll(o, &.{ r.post, r.h });
            return .{ .post = r.post, .x = r.h };
        }
        if (hcTiledApplies(api.getShape(hf)[1], norm_w)) {
            const k = try o.own(try hy4_hc.identityEps(norm_eps, eps, magnitude));
            const z = try o.own(try hck.mixTiled(o.s, hf, try hcWeightsF32(o, w), k, hck.shared().hc_mix_tile));
            return ownIdentityMixed(o, try hy4_hc.normIdentity(o.s, z, hf, norm_w, k));
        }
    }
    const m = try mix(o, h, w, n, magnitude, eps, norm_eps);
    return .{ .post = m.post, .x = try norm(o, m.x, norm_w, norm_eps) };
}

/// The most rows W_o finishes its own partials for: a block's last threadgroup to count in finishes every row alone, a
/// tail that past three rows outweighs the partials the mix's threadgroups no longer re-read (hy4-flash-arch.md).
pub const o_rows_max: c_int = 3;

/// Whether `expandMixNormParts` (or `expandMixNormRows`) will take W_o's partials (or rows) for the streams `h`
/// [rows, n, D] and the mix `w`, with W_o's `attn.o` and its norm: a caller asks before it makes them.
pub fn oPartsReady(o: *Ops, h: Arr, w: Mix, attn: Attn) bool {
    if (!hcKernels(o)) return false;
    const b = attn.o.stq orelse return false;
    if (!hy4_hc.applies(o.s, h, w.fn_, w.scale)) return false;
    const hs = api.getShape(h);
    const d = hs[2];
    return hy4_hc.f32OrBf16(w.base) and api.size(w.base) >= @as(usize, @intCast(2 * hs[1])) and
        @rem(d, 128) == 0 and d <= 3072 and b.outDim() == d and
        api.size(attn.post_norm) == @as(usize, @intCast(d)) and hy4_hc.f32OrBf16(attn.post_norm);
}

/// `expandMixNorm(h, post, norm(W_o's rows))` from W_o's k-split partials `op` (`osplit` of them a row, `oPartsReady`),
/// the finish and `attn.post_norm` in the mix's launch (`hy4_hc.mixExpandNormParts`): the same bytes, one launch fewer.
pub fn expandMixNormParts(o: *Ops, h: Arr, post: Arr, op: Arr, osplit: c_int, attn: Attn, o_eps: f32, w: Mix, magnitude: f32, eps: f32, norm_eps: f32, norm_w: Arr) !Expanded {
    const k = try o.own(try hy4_hc.identityEps(norm_eps, eps, magnitude));
    const base = if (hy4_hc.f32OrBf16(w.base)) w.base else try o.cast(w.base, .float32);
    const same_w = api.dtype(attn.post_norm) == api.dtype(norm_w) and hy4_hc.f32OrBf16(attn.post_norm);
    const ow = if (same_w) attn.post_norm else try o.cast(attn.post_norm, .float32);
    const nw = if (same_w) norm_w else try o.cast(norm_w, .float32);
    const hw: hck.HcWeights = .{ .fn_w = w.fn_, .scale = w.scale, .base = base };
    const r = try hy4_hc.mixExpandNormParts(o.s, try o.contiguous(h), try o.contiguous(try o.cast(post, .float32)), op, attn.o.stq.?.svh, osplit, ow, o_eps, hw, k, nw);
    return ownExpanded(o, r);
}

/// `expandMixNormParts` from W_o's finished rows `y` [T, D] f32 (`OLeft.rows`), their norm in the mix's launch
/// (`hy4_hc.mixExpandNormRows`): the same bytes.
pub fn expandMixNormRows(o: *Ops, h: Arr, post: Arr, y: Arr, attn: Attn, o_eps: f32, w: Mix, magnitude: f32, eps: f32, norm_eps: f32, norm_w: Arr) !Expanded {
    const k = try o.own(try hy4_hc.identityEps(norm_eps, eps, magnitude));
    const base = if (hy4_hc.f32OrBf16(w.base)) w.base else try o.cast(w.base, .float32);
    const same_w = api.dtype(attn.post_norm) == api.dtype(norm_w) and hy4_hc.f32OrBf16(attn.post_norm);
    const ow = if (same_w) attn.post_norm else try o.cast(attn.post_norm, .float32);
    const nw = if (same_w) norm_w else try o.cast(norm_w, .float32);
    const hw: hck.HcWeights = .{ .fn_w = w.fn_, .scale = w.scale, .base = base };
    const r = try hy4_hc.mixExpandNormRows(o.s, try o.contiguous(h), try o.contiguous(try o.cast(post, .float32)), y, ow, o_eps, hw, k, nw);
    return ownExpanded(o, r);
}

/// `expandMixNorm` with the attention's `post_proj_norm` of `y` in the same launch on a GPU stream (`hy4_hc.expandNormMixNorm`).
pub fn expandNormMixNorm(o: *Ops, h: Arr, post: Arr, y: Arr, y_norm_w: Arr, y_eps: f32, w: Mix, n: c_int, magnitude: f32, eps: f32, norm_eps: f32, norm_w: Arr) !Expanded {
    if (hcKernels(o)) {
        const hf = try o.contiguous(try o.cast(h, .float32));
        const pf = try o.contiguous(try o.cast(post, .float32));
        const hw: hck.HcWeights = .{ .fn_w = w.fn_, .scale = w.scale, .base = w.base };
        if (hy4_hc.expandNormApplies(o.s, hf, pf, y, y_norm_w, hw, norm_w)) {
            const k = try o.own(try hy4_hc.identityEps(norm_eps, eps, magnitude));
            return ownExpanded(o, try hy4_hc.expandNormMixNorm(o.s, hf, pf, try o.contiguous(y), y_norm_w, y_eps, hw, k, norm_w));
        }
    }
    return expandMixNorm(o, h, post, try norm(o, y, y_norm_w, y_eps), w, n, magnitude, eps, norm_eps, norm_w);
}

/// The streams after a sublayer's write-back `m` [T, n, D] and the next mix of them.
pub const Expanded = types.Expanded;

pub fn expandWhole(o: *Ops, h: Arr, post: Arr, y: Arr, o_left: OLeft, attn: Attn, o_eps: f32, w: Mix, hc: c_int, magnitude: f32, eps: f32, norm_eps: f32, norm_w: Arr) !Expanded {
    return switch (o_left) {
        .parts => |osplit| expandMixNormParts(o, h, post, y, osplit, attn, o_eps, w, magnitude, eps, norm_eps, norm_w),
        .rows => expandMixNormRows(o, h, post, y, attn, o_eps, w, magnitude, eps, norm_eps, norm_w),
        .unnormed => expandNormMixNorm(o, h, post, y, attn.post_norm, o_eps, w, hc, magnitude, eps, norm_eps, norm_w),
        .normed => expandMixNorm(o, h, post, y, w, hc, magnitude, eps, norm_eps, norm_w),
    };
}

/// `expand(h, post, y)`, then `mixNorm` of it: on a GPU stream the expand rides the mix's launch.
pub fn expandMixNorm(o: *Ops, h: Arr, post: Arr, y: Arr, w: Mix, n: c_int, magnitude: f32, eps: f32, norm_eps: f32, norm_w: Arr) !Expanded {
    if (hcKernels(o)) {
        const hf = try o.cast(h, .float32);
        const hw: hck.HcWeights = .{ .fn_w = w.fn_, .scale = w.scale, .base = w.base };
        if (hy4_hc.fusedApplies(o.s, hf, hw, norm_w) and api.dtype(y) == .float32) {
            const k = try o.own(try hy4_hc.identityEps(norm_eps, eps, magnitude));
            return ownExpanded(o, try hy4_hc.mixExpandNorm(o.s, try o.contiguous(hf), try o.contiguous(y), try o.contiguous(try o.cast(post, .float32)), hw, k, norm_w));
        }
        if (hcTiledApplies(api.getShape(hf)[1], norm_w) and hy4_hc.f32OrBf16(y)) {
            const k = try o.own(try hy4_hc.identityEps(norm_eps, eps, magnitude));
            const r = try hy4_hc.mixExpandIdentity(o.s, hf, y, try o.cast(post, .float32), try hcWeightsF32(o, w), k, hck.shared().hc_mix_tile);
            try ownAll(o, &.{ r.m, r.z });
            return .{ .m = r.m, .mixed = try ownIdentityMixed(o, try hy4_hc.normIdentity(o.s, r.z, r.m, norm_w, k)) };
        }
    }
    const m = try expand(o, h, post, y);
    return .{ .m = m, .mixed = try mixNorm(o, m, w, n, magnitude, eps, norm_eps, norm_w) };
}

/// `head`, then the collapsed row rms-normed by `norm_w` (the final norm), as `mixNorm` runs it.
pub fn headNorm(o: *Ops, h: Arr, w: Mix, n: c_int, eps: f32, norm_eps: f32, norm_w: Arr) !Arr {
    if (hcKernels(o)) {
        const hf = try o.cast(h, .float32);
        if (hcTiledApplies(api.getShape(hf)[1], norm_w)) {
            const k = try o.own(try hy4_hc.identityEps(norm_eps, eps, 1.0));
            const z = try o.own(try hck.mixTiled(o.s, hf, try hcWeightsF32(o, w), k, hck.shared().hc_mix_tile));
            const r = try hy4_hc.headIdentity(o.s, z, hf, norm_w, k);
            try ownAll(o, &.{ r.pre, r.h });
            return r.h;
        }
    }
    return norm(o, try head(o, h, w, n, eps, norm_eps), norm_w, norm_eps);
}

/// The head's collapse (`HYV4HyperHead`): one weight a stream, `pre = σ(m·s + b) + ε`, `x = Σ_c pre_c · h_c`; `hc_fn`
/// [n, n·D], `hc_base` [n], `hc_scale` [1].
pub fn head(o: *Ops, h: Arr, w: Mix, n: c_int, eps: f32, norm_eps: f32) !Arr {
    const shape = api.getShape(h);
    const flat = try o.cast(try o.reshape(h, &.{ shape[0], n * shape[2] }), .float32);
    const mixes = try o.binary(.mul, try o.binary(.mm, flat, try o.transpose(try o.cast(w.fn_, .float32), &.{ 1, 0 })), try rowRsqrt(o, flat, norm_eps));
    const logit = try o.binary(.add, try o.binary(.mul, mixes, try o.cast(w.scale, .float32)), try o.cast(w.base, .float32));
    const pre = try o.binary(.add, try o.unary(.sigmoid, logit), try o.scalar(eps, .float32));
    return collapse(o, h, pre);
}

/// A sublayer's output `y` [T, D] written back into the streams: `h'_c = post_c · y + h_c`, in f32 (llama.cpp keeps
/// the streams f32; transformers computes this sum in f32 too).
pub fn expand(o: *Ops, h: Arr, post: Arr, y: Arr) !Arr {
    if (hcKernels(o) and hy4_hc.f32OrBf16(y)) return o.own(try hy4_hc.expandIdentity(o.s, try o.cast(h, .float32), y, try o.cast(post, .float32)));
    const shape = api.getShape(post);
    const yd = api.getShape(y);
    const weighted = try o.binary(.mul, try o.reshape(post, &.{ shape[0], shape[1], 1 }), try o.reshape(try o.cast(y, .float32), &.{ yd[0], 1, yd[1] }));
    return o.binary(.add, weighted, try o.cast(h, .float32));
}

/// `Σ_c w_c · h_c` over the stream axis, in f32: `w` [T, n], `h` [T, n, D].
fn collapse(o: *Ops, h: Arr, w: Arr) !Arr {
    const shape = api.getShape(w);
    const weighted = try o.binary(.mul, try o.reshape(w, &.{ shape[0], shape[1], 1 }), try o.cast(h, .float32));
    return o.reduce(weighted, 1, false, false);
}

/// `rsqrt(mean(x²) + ε)` a row, [T, 1]: the unweighted RMS norm's factor (`HYV4UnweightedRMSNorm`).
fn rowRsqrt(o: *Ops, x: Arr, eps: f32) !Arr {
    const mean = try o.reduce(try o.binary(.mul, x, x), -1, true, true);
    return o.unary(.rsqrt, try o.binary(.add, mean, try o.scalar(eps, .float32)));
}

// ── norms, linears and the feed-forward ─────────────────────────────────────────────────────────────────────────────

/// `RMSNorm_w(x)` (`HYV4RMSNorm`): `w ⊙ x · rsqrt(mean(x²) + ε)`, in f32.
pub fn norm(o: *Ops, x: Arr, w: Arr, eps: f32) !Arr {
    return normAs(o, x, null, w, eps, .float32);
}

/// `norm(x + y, w, eps)` (`y` absent: of `x`; the add in f32) cast to `out_dt`.
pub fn normAs(o: *Ops, x: Arr, y: ?Arr, w: Arr, eps: f32, out_dt: api.Dtype) !Arr {
    if (hy4_norm.applies(o.s, x, y, w)) return o.own(try hy4_norm.rows(o.s, x, y, w, eps, out_dt));
    const v = if (y) |b| try o.binary(.add, try o.cast(x, .float32), try o.cast(b, .float32)) else x;
    return o.cast(try o.rms(try o.cast(v, .float32), try o.cast(w, .float32), eps), out_dt);
}

/// The most of a weight a linear widens to f32 at once.
pub var widen_block_bytes: u64 = default_widen_block_bytes;
pub const default_widen_block_bytes: u64 = 64 << 20;

/// `x · Wᵀ` for a linear's weight `W` [out, in], as f32. At `products` .bf16 a BF16 weight multiplies as stored: the rows rounded to BF16,
/// the sums in f32 (MLX's BF16 product, as transformers' BF16 forward and llama.cpp's BF16 kernels take it), the result
/// widened. Any other weight takes `linearF32`.
pub fn linear(o: *Ops, x: Arr, lin: Lin) !Arr {
    if (lin.stq) |b| return hy4_stq.apply(o, x, b);
    // One row through a BF16 weight with the casts in the launch, the product's bytes.
    const rows = api.getShape(x)[0];
    if (rows >= 1 and rows <= joinedRowsMax() and hy4_row.appliesThru(o.s, x, lin.w)) return o.own(try hy4_row.rowsThru(o.s, x, lin.w));
    return o.cast(try linearStored(o, x, lin), .float32);
}

/// `linear` before its widening, in the dtype its product rounds to: BF16 through a trellis bank or a BF16 weight at
/// `.bf16`, else f32. Widening it is exact, so a caller may hold it narrow.
pub fn linearStored(o: *Ops, x: Arr, lin: Lin) !Arr {
    return linearStoredAs(o, x, lin, null);
}

/// `linearStored` with its product's kernel chosen as for `rows_as` rows on the engine (`matmulRowsAs`). A trellis
/// bank's GEMM gives a row its bytes at any count past its rows arm (`trunk.matmul`), so it takes none.
fn linearStoredAs(o: *Ops, x: Arr, lin: Lin, rows_as: ?c_int) !Arr {
    if (lin.stq) |b| return hy4_stq.applyStored(o, x, b);
    const w = lin.w;
    if (api.dtype(w) != .bfloat16) return linearF32As(o, x, w, rows_as);
    const rows = api.getShape(x)[0];
    if (rows_as == null and rows >= 1 and rows <= verify_rows_max and hy4_row.appliesStored(o.s, x, w))
        return o.own(try hy4_row.rowsStored(o.s, x, w));
    return mmByRow(o, try o.cast(x, .bfloat16), try o.transpose(w, &.{ 1, 0 }), rows_as);
}

/// `x` cast to the dtype `linear` of `lin` reads it in, so a caller may hold it narrow.
pub fn linearInput(o: *Ops, x: Arr, lin: Lin) !Arr {
    return o.cast(x, linearInputDtype(lin));
}

/// The dtype `linearInput` gives `lin`'s rows.
pub fn linearInputDtype(lin: Lin) api.Dtype {
    const narrow = lin.stq != null or (api.dtype(lin.w) == .bfloat16);
    return if (narrow) .bfloat16 else .float32;
}

/// `a · b` of matrices, on the engine with its kernel, tile and k split chosen as for `rows_as` rows of `a`.
fn mmAs(o: *Ops, a: Arr, b: Arr, rows_as: ?c_int) !Arr {
    const r = rows_as orelse return o.binary(.mm, a, b);
    if (r < 2 or api.getShape(a)[0] <= r or !api.isStream(o.s)) return o.binary(.mm, a, b);
    const out = try o.slot();
    try api.check(api.engine.matmulRowsAs(out, a, b, @intCast(r)));
    return out.*;
}

/// The widest block whose rows take their one-row step's shapes (a speculative verify).
pub const verify_rows_max: c_int = @min(hy4_row.max_rows, hy4_absorb.max_rows);

comptime {
    if (@as(u32, @intCast(verify_rows_max)) != @import("hy4_config.zig").verify_rows_max) {
        @compileError("hy4_config.verify_rows_max must match hy4_forward.verify_rows_max");
    }
}

pub fn groupRows(drafts: usize, cap: usize, slots: usize) usize {
    if (slots == 0) return 0;
    const block = @min(drafts + 1, @as(usize, @intCast(verify_rows_max)));
    return @max(1, @min(block, cap / slots));
}

pub fn joinedRowsMax() c_int {
    return @intCast(@import("../arch/sched_types.zig").hwJoinedRowsMax());
}

/// Whether a block (a verify block, or one span of a chunk) of `rows` rows takes the one-row shapes row by row, so
/// each row's bytes are its decode step's. Every 2..8-row site asks this, by the span's own width.
pub fn isVerifyBlock(rows: c_int) bool {
    return rows >= 2 and rows <= verify_rows_max;
}

/// `a · b` with each of `a`'s rows its own one-row product up to `cap`, so a verify or joined row has the bytes its
/// decode step has (MLX's kernel and tile change with the row count).
fn mmByRowCap(o: *Ops, a: Arr, b: Arr, rows_as: ?c_int, cap: c_int) !Arr {
    const t = api.getShape(a)[0];
    if (rows_as != null or t < 2 or t > cap) return mmAs(o, a, b, rows_as);
    const tu: usize = @intCast(t);
    var rows: [hy4_absorb.joined_max_rows]Arr = undefined;
    for (0..tu) |r| {
        const ri: c_int = @intCast(r);
        rows[r] = try o.binary(.mm, try o.slice(a, 0, ri, ri + 1), b);
    }
    return o.concat(rows[0..tu], 0);
}

fn mmByRow(o: *Ops, a: Arr, b: Arr, rows_as: ?c_int) !Arr {
    return mmByRowCap(o, a, b, rows_as, verify_rows_max);
}

/// `a · b` per head with each of `a`'s 2..8 rows its own one-row product: the absorb and value-out fallbacks when
/// `hy4_absorb` does not serve.
fn mmHeadsByRow(o: *Ops, a: Arr, b: Arr) !Arr {
    const t = api.getShape(a)[1];
    if (!isVerifyBlock(t)) return o.binary(.mm, a, b);
    const tu: usize = @intCast(t);
    var rows: [verify_rows_max]Arr = undefined;
    for (0..tu) |r| {
        const ri: c_int = @intCast(r);
        rows[r] = try o.binary(.mm, try o.slice(a, 1, ri, ri + 1), b);
    }
    return o.concat(rows[0..tu], 1);
}

/// `mmHeadsByRow` with its rows computed as `rows_as`-row launches would compute them (`matmulRowsAs`), so a row's
/// bytes do not depend on the span's width.
fn mmHeadsAs(o: *Ops, a: Arr, b: Arr, rows_as: ?c_int) !Arr {
    const r = rows_as orelse return mmHeadsByRow(o, a, b);
    const t = api.getShape(a)[1];
    if (r < 2 or t <= r or !api.isStream(o.s)) return mmHeadsByRow(o, a, b);
    const full = t - @rem(t, r);
    if (full == t) {
        const out = try o.slot();
        try api.check(api.engine.matmulRowsAs(out, a, b, @intCast(r)));
        return out.*;
    }
    const whole = if (full > r) blk: {
        const out = try o.slot();
        try api.check(api.engine.matmulRowsAs(out, try o.slice(a, 1, 0, full), b, @intCast(r)));
        break :blk out.*;
    } else try mmHeadsByRow(o, try o.slice(a, 1, 0, full), b);
    return o.concat(&.{ whole, try mmHeadsByRow(o, try o.slice(a, 1, full, t), b) }, 1);
}

fn wideInt8Tail(rows: c_int) bool {
    return rows > joinedRowsMax() and rows >= @import("sushi_trellis").kernels.DENSE_I8_FAST_MIN_ROWS;
}

fn simdBankTail(full: c_int, tail: c_int, joined_max: c_int, window: c_int) bool {
    // Keep the sorted GEMM's window starts and live counts, including its last partial window.
    return tail > joined_max and @rem(full, window) == 0;
}

/// `linearStored` of `x`'s rows as attention spans of `span` rows give each row its own span's launch: the whole spans
/// in one launch, its product chosen as for one span, and a short last span in a launch of its own (a launch of a few
/// rows takes the vector kernels, other sums).
pub fn linearSpans(o: *Ops, x: Arr, lin: Lin, span: c_int) !Arr {
    const t = api.getShape(x)[0];
    if (t <= span) return linearStored(o, x, lin);
    const full = t - @rem(t, span);
    if (full == t) return linearStoredAs(o, x, lin, span);
    // Beyond both row cutoffs the INT8 bank uses the same GEMM and finish for every row.
    if (lin.stq) |b| {
        if (wideInt8Tail(t - full) and hy4_stq.wideInnerApplies(x, b) and hy4_stq.bankInt8Serves(b))
            return linearStored(o, x, lin);
        const kernels = @import("sushi_trellis").kernels;
        if (api.isStream(o.s) and !kernels.gemmNaxOn() and simdBankTail(full, t - full, joinedRowsMax(), kernels.gemmWindowRows()) and
            hy4_stq.wideInnerApplies(x, b)) return linearStored(o, x, lin);
    }
    const whole = if (full > span) try linearStoredAs(o, try o.slice(x, 0, 0, full), lin, span) else try linearStored(o, try o.slice(x, 0, 0, full), lin);
    return o.concat(&.{ whole, try linearStored(o, try o.slice(x, 0, full, t), lin) }, 0);
}

/// `norm(linear(x, lin), w, eps)`, a trellis bank's finish and the norm in one dispatch where its launch serves it.
pub fn linearNormed(o: *Ops, x: Arr, lin: Lin, w: Arr, eps: f32) !Arr {
    return linearNormedAs(o, x, lin, w, eps, .float32);
}

/// Whether a linear may take `x` as stored: a BF16 or plain weight, a BF16 input, or rows past the BF16 multi-row
/// arm (`ROWS_NAX_BF16_MAX = 16`, where `17..32`-row `projectRowsI8` and wide GEMM natively consume/produce BF16);
/// a `1..16`-row decode/verify/joined step through an STQ bank keeps its BF16 product in the launch.
fn storedCheap(x: Arr, lin: Lin) bool {
    return lin.stq == null or api.dtype(x) == .bfloat16 or api.getShape(x)[0] > @import("sushi_trellis").project_rows.ROWS_NAX_BF16_MAX;
}

fn linearNormedAs(o: *Ops, x: Arr, lin: Lin, w: Arr, eps: f32, out_dt: api.Dtype) !Arr {
    if (out_dt == .float32) if (lin.stq) |b| if (try hy4_stq.applyNormed(o, x, b, w, eps)) |y| return y;
    if (api.streamIsGpu(o.s) and storedCheap(x, lin) and (lin.stq != null or api.getShape(x)[0] > 1))
        return normAs(o, try linearStored(o, x, lin), null, w, eps, out_dt);
    return normAs(o, try linear(o, x, lin), null, w, eps, out_dt);
}

/// `x · Wᵀ` in f32 throughout (f32 rows, the stored weight's values, f32 sums): the head (llama.cpp's f32 head), the
/// router and the indexer, whose picks a rounding could move, and Engram. `W` is widened a block of output rows at a
/// time, each in a scope of its own: a forward holds at most one block's f32 copy (`widen_block_bytes`).
pub fn linearF32(o: *Ops, x: Arr, w: Arr) !Arr {
    return linearF32As(o, x, w, null);
}

/// `linearF32` for prefill spans: rows past `hy4_row.max_rows` take the Steel GEMM path (`rows_as = t`) rather than
/// `2x16` joined `hy4_row` chunking, so per-span `recalledAt(32)` and hoisted `indexPrepare(64..4096, span=32)` match
/// bit-for-bit via 1-dispatch `matmulRowsAs` with zero 512-row cliff.
fn linearF32Prefill(o: *Ops, x: Arr, w: Arr) !Arr {
    const t = api.getShape(x)[0];
    return linearF32As(o, x, w, if (t > hy4_row.max_rows) t else null);
}

// Steel NT: N > K rules out split K, and both widths below the class-d tile boundary
// use the same fused tile. Keep blocked weight widening and the short-row kernels separate.
fn indexQueryTail(span: c_int, tail: c_int, n: c_int, k: c_int) bool {
    return tail > hy4_row.max_rows and n > k and @as(i64, span) * n < 1 << 20 and
        @as(u64, @intCast(n)) * @as(u64, @intCast(k)) * 4 <= widen_block_bytes;
}

/// Keep each span's product order, separating the tail when it can select different arithmetic.
pub fn linearF32Spans(o: *Ops, x: Arr, w: Arr, span: c_int) !Arr {
    const t = api.getShape(x)[0];
    if (t <= span) return linearF32Prefill(o, x, w);
    const full = t - @rem(t, span);
    if (full == t) return linearF32As(o, x, w, span);
    const ws = api.getShape(w);
    if (indexQueryTail(span, t - full, ws[0], ws[1]) and api.isStream(o.s) and !router_pf_nax.naxHardwareAvailable())
        return linearF32As(o, x, w, span);
    const whole = if (full > span) try linearF32As(o, try o.slice(x, 0, 0, full), w, span) else try linearF32Prefill(o, try o.slice(x, 0, 0, full), w);
    return o.concat(&.{ whole, try linearF32Prefill(o, try o.slice(x, 0, full, t), w) }, 0);
}

fn linearF32As(o: *Ops, x: Arr, w: Arr, rows_as: ?c_int) !Arr {
    const shape = api.getShape(w);
    const n: usize = @intCast(shape[0]);
    const k: usize = @intCast(shape[1]);
    const x32 = try o.cast(x, .float32);
    const t = api.getShape(x32)[0];
    // One row (up to `hy4_row.max_rows`) reads a BF16 weight as stored, with the widened product's bytes.
    if ((rows_as == null or t == 1) and hy4_row.applies(o.s, x32, w)) return o.own(try hy4_row.rowF32(o.s, try o.contiguous(x32), w));
    // At 17..32 joined rows (`rows_as == null`), chunk into at most 2 `hy4_row.max_rows` (16) slices so
    // router/indexer/Engram/BF16-head stay bit-exact with 1-row solo decode without widening `w` to f32.
    if (rows_as == null and t > hy4_row.max_rows and t <= joinedRowsMax()) {
        const chunk = hy4_row.max_rows;
        const max_chunks: usize = (@as(usize, @intCast(@import("sushi_trellis").project_rows.NAX_ROWS_MAX)) + @as(usize, @intCast(chunk)) - 1) / @as(usize, @intCast(chunk));
        var ob: Ops = .{ .s = o.s };
        defer ob.deinit();
        const xc = try ob.contiguous(x32);
        const head_x = try ob.slice(xc, 0, 0, chunk);
        if (hy4_row.applies(o.s, head_x, w)) {
            var parts: [max_chunks]Arr = undefined;
            var n_parts: usize = 0;
            var r0: c_int = 0;
            while (r0 < t) : (r0 += chunk) {
                const r1 = @min(t, r0 + chunk);
                const sl = if (r0 == 0) head_x else try ob.slice(xc, 0, r0, r1);
                parts[n_parts] = try ob.own(try hy4_row.rowF32(o.s, try ob.contiguous(sl), w));
                n_parts += 1;
            }
            return o.own(try ob.result(try ob.concat(parts[0..n_parts], 0)));
        }
    }
    const by_row_cap: c_int = @min(joinedRowsMax(), hy4_row.max_rows);
    var per: usize = @max(1, widen_block_bytes / (k * 4));
    if (per >= n) {
        var ob: Ops = .{ .s = o.s };
        defer ob.deinit();
        const wf = try ob.cast(w, .float32);
        return o.own(try ob.result(try mmByRowCap(&ob, x32, try ob.transpose(wf, &.{ 1, 0 }), rows_as, by_row_cap)));
    }
    const max_blocks = 128;
    if ((n + per - 1) / per > max_blocks) per = (n + max_blocks - 1) / max_blocks;
    var parts: [max_blocks]Arr = undefined;
    var count: usize = 0;
    var r0: usize = 0;
    while (r0 < n) : (r0 += per) {
        const r1 = @min(n, r0 + per);
        var ob: Ops = .{ .s = o.s };
        defer ob.deinit();
        const wb = try ob.cast(try ob.slice(w, 0, @intCast(r0), @intCast(r1)), .float32);
        parts[count] = try o.own(try ob.result(try mmByRowCap(&ob, x32, try ob.transpose(wb, &.{ 1, 0 }), rows_as, by_row_cap)));
        count += 1;
    }
    return o.concat(parts[0..count], -1);
}

/// Whether a GPU stream runs Hy4's small f32 chains as `hy4_chain`'s one launch each rather than the ops. A test seam:
/// both give the same bytes.
/// A SwiGLU block's three linears.
pub const Swiglu = types.Swiglu;

/// A wide chunk's trellis SwiGLU with its finishes, the SwiGLU and the down bank's prepare in one launch
/// (`hy4_chain.swigluFinishPrepare`); null where it does not serve (a tap, a narrow chunk, a BF16 bank).
const PreparedDown = union(enum) {
    f16: Arr,
    i8: @import("sushi_trellis").kernels.PreparedI8,
};

fn swigluPreparedDown(o: *Ops, x: Arr, w: Swiglu, at: ?At) !?PreparedDown {
    // The stream query comes first: a reading tap makes the untapped forward's MLX calls.
    if (!api.streamIsGpu(o.s) or at != null) return null;
    const gb = w.gate.stq orelse return null;
    const ub = w.up.stq orelse return null;
    const db = w.down.stq orelse return null;
    if (!hy4_stq.wideInnerApplies(x, gb) or !hy4_stq.wideInnerApplies(x, ub) or gb.outDim() != ub.outDim() or gb.outDim() != db.inDim()) return null;
    if (hy4_stq.bankInt8Serves(gb) and hy4_stq.bankInt8Serves(ub) and hy4_stq.bankInt8Serves(db)) {
        const g_inner = try hy4_stq.applyInnerI8(o, x, gb);
        const u_inner = try hy4_stq.applyInnerI8(o, x, ub);
        const p = try hy4_chain.swigluFinishPrepareI8(o.s, g_inner, gb.svh, u_inner, ub.svh, db.suh);
        const q = blk: {
            errdefer api.free(p[1]);
            break :blk try o.own(p[0]);
        };
        return .{ .i8 = .{ .q = q, .scales = try o.own(p[1]) } };
    }
    const g_inner = try hy4_stq.applyInner(o, x, gb);
    const u_inner = try hy4_stq.applyInner(o, x, ub);
    return .{ .f16 = try o.own(try hy4_chain.swigluFinishPrepare(o.s, g_inner, gb.svh, u_inner, ub.svh, db.suh)) };
}

fn applyPreparedDown(o: *Ops, prep: PreparedDown, b: hy4_stq.Bank) !Arr {
    return switch (prep) {
        .f16 => |a| hy4_stq.applyPreparedStored(o, a, b),
        .i8 => |p| hy4_stq.applyPreparedStoredI8(o, p, b),
    };
}

/// `down(silu(gate·x) ⊙ up·x)`: the dense layer's FFN and the shared expert (`HYV4FlashMLP`, before its norm).
pub fn swiglu(o: *Ops, x: Arr, w: Swiglu, at: ?At) !Arr {
    if (try swigluPreparedDown(o, x, w, at)) |prep| return o.cast(try applyPreparedDown(o, prep, w.down.stq.?), .float32);
    return linear(o, try swigluActAs(o, x, w, if (at == null) linearInputDtype(w.down) else .float32, at), w.down);
}

fn swigluStored(o: *Ops, x: Arr, w: Swiglu, at: ?At) !Arr {
    if (try swigluPreparedDown(o, x, w, at)) |prep| return applyPreparedDown(o, prep, w.down.stq.?);
    return linearStored(o, try swigluActAs(o, x, w, if (at == null) linearInputDtype(w.down) else .float32, at), w.down);
}

/// `swiglu` local partial in BF16 (pre-AllReduce) for 2-microbatch TP prefill.
pub fn swigluLocalBf16(o: *Ops, x: Arr, w: Swiglu) !Arr {
    return o.cast(try swigluStored(o, x, w, null), .bfloat16);
}

/// `norm(swiglu(x, w), norm_w, eps)`: the dense layer's FFN and its `post_fc2_norm` (`linearNormed`).
pub fn swigluNormed(o: *Ops, x: Arr, w: Swiglu, norm_w: Arr, eps: f32, at: ?At) !Arr {
    if (tp.on()) {
        const y = try tpSumBf16(o, try swigluStored(o, x, w, at));
        return normAs(o, y, null, norm_w, eps, .float32);
    }
    if (try swigluPreparedDown(o, x, w, at)) |prep| return normAs(o, try applyPreparedDown(o, prep, w.down.stq.?), null, norm_w, eps, .float32);
    return linearNormed(o, try swigluActAs(o, x, w, if (at == null) linearInputDtype(w.down) else .float32, at), w.down, norm_w, eps);
}

/// `silu(gate·x) ⊙ up·x` in f32, the rows `down` reads: through trellis banks one launch where it serves
/// (`hy4_stq.applySwiglu`), else the two linears and the SwiGLU's launch.
pub fn swigluAct(o: *Ops, x: Arr, w: Swiglu, at: ?At) !Arr {
    return swigluActAs(o, x, w, .float32, at);
}

fn swigluActAs(o: *Ops, x: Arr, w: Swiglu, out_dt: api.Dtype, at: ?At) !Arr {
    if (w.gate.stq) |gb| if (w.up.stq) |ub| if (try hy4_stq.applySwiglu(o, x, gb, ub)) |act| {
        try At.input(at, .shared_act, act);
        return act;
    };
    const narrow = api.streamIsGpu(o.s) and api.getShape(x)[0] > 1 and at == null;
    const stored = narrow and storedCheap(x, w.gate) and storedCheap(x, w.up);
    var g: Arr = undefined;
    var u: Arr = undefined;
    if (w.gate.stq == null and w.up.stq == null and hy4_row.appliesThruHoriz(o.s, x, w.gate.w, w.up.w)) {
        const pair = try hy4_row.rowsThruHoriz(o.s, try o.contiguous(x), w.gate.w, w.up.w, if (stored) .bfloat16 else .float32);
        g = o.own(pair.a) catch |e| {
            api.free(pair.b);
            return e;
        };
        u = try o.own(pair.b);
    } else {
        g = if (stored) try linearStored(o, x, w.gate) else try linear(o, x, w.gate);
        u = if (stored) try linearStored(o, x, w.up) else try linear(o, x, w.up);
    }
    const act = if (hy4_chain.swigluApplies(o.s, g, u))
        try o.own(try hy4_chain.swigluAs(o.s, g, u, if (narrow) out_dt else .float32))
    else
        try o.binary(.mul, try o.silu(try o.cast(g, .float32)), try o.cast(u, .float32));
    try At.input(at, .shared_act, act);
    return act;
}

/// The router's tensors: `gate.weight` [E, D] and the f32 `e_score_correction_bias` [E].
pub const Router = types.Router;

/// The experts a row routes to and the weight each takes: `picks` [T, k] int32, `weights` [T, k] f32.
pub const Routed = types.Routed;

/// `routeMapped` output: routed picks+weights and optional resident-stream slot indices.
pub const MappedRoute = types.MappedRoute;

/// `HYV4TopkRouter` (one group): `s = σ(x·Wᵀ)` in f32, the top `k` of `s + bias` picked, their unbiased `s`
/// normalized to sum 1 and scaled by `scale` (3.998 in the release).
pub fn route(o: *Ops, x: Arr, w: Router, k: c_int, scale: f32) !Routed {
    return (try routeMapped(o, x, w, k, scale, null)).routed;
}

/// `route`, and with `map` [E] int32 (a resident stream's slots) each pick's slot [T, k] uint32: on a GPU stream a
/// decode row's picks, weights and slots are one launch past the logits (`hy4_route.pick`).
pub fn routeMapped(o: *Ops, x: Arr, w: Router, k: c_int, scale: f32, map: ?Arr) !MappedRoute {
    const rows: usize = @intCast(api.getShape(x)[0]);
    const logits: Arr = if (rows >= 64)
        if (try router_pf_nax.matmulRowMajor(o.s, x, w.weight, 64)) |nax| try o.own(nax) else try linearF32(o, x, w.weight)
    else
        try linearF32(o, x, w.weight);
    return routeMappedFromLogits(o, logits, w, k, scale, map);
}

/// Routes precomputed `[T, E]` f32 `logits` using `w.bias` (`[E]` plain or `[2*E]` packed `[eff_bias, mult]`, one row or `T`).
pub fn routeFromLogits(o: *Ops, logits: Arr, w: Router, k: c_int, scale: f32) !Routed {
    return (try routeMappedFromLogits(o, logits, w, k, scale, null)).routed;
}

pub fn routeMappedFromLogits(o: *Ops, logits: Arr, w: Router, k: c_int, scale: f32, map: ?Arr) !MappedRoute {
    if (hy4_route.applies(o.s, logits, w.bias, k)) {
        const p = try hy4_route.pick(o.s, logits, w.bias, k, scale, map);
        if (p.slots) |sl| try ownAll(o, &.{ p.picks, p.weights, sl }) else try ownAll(o, &.{ p.picks, p.weights });
        return .{ .routed = .{ .picks = p.picks, .weights = p.weights }, .slots = p.slots };
    }
    const r = try routeFrom(o, logits, w, k, scale);
    return .{ .routed = r, .slots = if (map) |m| try o.cast(try o.take(m, try o.cast(r.picks, .int32), 0), .uint32) else null };
}

/// `w` with the cache-favoring pick's penalty `pen` (`--expert-cache-bias`, f32 [E]: 0 where the expert cache holds an
/// expert, -n elsewhere) added to its bias, so a held expert within n of a missed one wins; the weights stay the
/// unbiased scores. Null `pen` is `w` as it is.
pub fn cacheBiased(o: *Ops, w: Router, pen: ?Arr) !Router {
    const p = pen orelse return w;
    return .{ .weight = w.weight, .bias = try o.binary(.add, try o.cast(w.bias, .float32), p) };
}

fn routeFrom(o: *Ops, logits: Arr, w: Router, k: c_int, scale: f32) !Routed {
    const scores = try o.unary(.sigmoid, logits);
    const e_dim = api.getShape(logits)[1];
    const bias_f32 = try o.cast(w.bias, .float32);
    const b_shape = api.getShape(w.bias);
    const choice = if (b_shape[b_shape.len - 1] == e_dim * 2) blk: {
        const axis = b_shape.len - 1;
        const eff_bias = try o.slice(bias_f32, axis, 0, e_dim);
        const mult = try o.slice(bias_f32, axis, e_dim, e_dim * 2);
        break :blk try o.binary(.add, try o.binary(.mul, scores, mult), eff_bias);
    } else try o.binary(.add, scores, bias_f32);
    const order = try o.own(try api.argpartitionAxis(try o.unary(.negative, choice), k - 1, -1));
    const picks = try o.slice(order, 1, 0, k);
    const picked = try o.own(try api.takeAlongAxis(scores, picks, -1));
    const total = try o.binary(.add, try o.reduce(picked, -1, false, true), try o.scalar(1e-20, .float32));
    const weights = try o.binary(.mul, try o.binary(.div, picked, total), try o.scalar(scale, .float32));
    return .{ .picks = picks, .weights = weights };
}

/// A latent MoE layer's tensors (`HYV4FlashMoE`): the router, the fused banks `gate_up` [E, 2I, L] (gate rows first)
/// and `down` [E, L, I], the latent `lat_down` [L, D] and `lat_up` [D, L], the shared expert and the combine norm.
pub const Moe = types.Moe;

pub const MoeGeometry = types.MoeGeometry;
pub const MoeOut = types.MoeOut;

/// The latent MoE over `x` [T, D] with every expert resident: route, read the picks, then `moeTail` over the banks by
/// pick.
pub fn moe(gpa: std.mem.Allocator, o: *Ops, x: Arr, w: Moe, g: MoeGeometry, at: ?At) !MoeOut {
    const r = try route(o, x, w.router, g.top_k, g.scale);
    const picks = try hostPicks(gpa, o, r.picks, @intCast(api.getShape(w.router.weight)[0]));
    defer gpa.free(picks);
    if (at) |a| try a.tap.routes(a.tap.ctx, a.layer, picks, r.weights);
    return .{ .y = try moeTail(gpa, o, x, w, g, r, w.gate_up, w.down, picks, at), .routed = r };
}

fn readHostPicks(o: *Ops, picks: Arr, result: ?u32, eval_always: bool) ![]const u32 {
    const c = if (api.dtype(picks) == .uint32) try o.contiguous(picks) else try o.contiguous(try o.cast(picks, .uint32));
    if (eval_always or !api.isStream(o.s)) try api.eval(c);
    return if (result) |experts| try api.hostResult(u32, c, experts) else try api.data(u32, c);
}

fn copyPicksInto(gpa: std.mem.Allocator, out: *std.ArrayList(u32), raw: []const u32) ![]u32 {
    out.clearRetainingCapacity();
    try out.ensureTotalCapacity(gpa, raw.len);
    out.items.len = raw.len;
    @memcpy(out.items, raw);
    return out.items;
}

/// The picks [T, k] as host ids, position-major. With `result` (the experts they index), a readback that steers no
/// shape, made up in a dry recording: the resident route bounds the groups they make (`hy4_expert_mv.plan`). Without, a
/// plain readback, which a dry recording refuses: a streamed route's groups follow the picks.
pub fn hostPicks(gpa: std.mem.Allocator, o: *Ops, picks: Arr, result: ?u32) ![]u32 {
    const raw = try readHostPicks(o, picks, result, true);
    const out = try gpa.alloc(u32, raw.len);
    @memcpy(out, raw);
    return out;
}

/// `hostPicks` writing into a reusable caller-owned `ArrayList(u32)` scratch buffer.
pub fn hostPicksInto(gpa: std.mem.Allocator, out: *std.ArrayList(u32), o: *Ops, picks: Arr, result: ?u32) ![]u32 {
    return copyPicksInto(gpa, out, try readHostPicks(o, picks, result, true));
}

/// Like `hostPicksInto`, but reads contiguous `uint32` picks directly and waits only on the pass that wrote `picks`
/// (`core.hostRead` via `mlx.hostResult`), skipping `evalPoint` (`syncState`) so later submitted GPU passes
/// (e.g. `lat_down` + `moeShared`) run concurrently with host SSD fills.
pub fn hostPicksAsyncInto(gpa: std.mem.Allocator, out: *std.ArrayList(u32), o: *Ops, picks: Arr, result: ?u32) ![]u32 {
    return copyPicksInto(gpa, out, try readHostPicks(o, picks, result, false));
}

/// The latent MoE after its route: `lat = x·lat_downᵀ`, the routed experts (`routedExperts`) over `rows` (host, [T·k]:
/// each pick's row in `gate_up_bank` [S, 2I, L] and `down_bank` [S, L, I], the layer's banks by expert when resident,
/// the expert stream's slots when streamed), `lat_up` back to D, the shared expert added, then the combine norm.
pub fn moeTail(gpa: std.mem.Allocator, o: *Ops, x: Arr, w: Moe, g: MoeGeometry, r: Routed, gate_up_bank: Arr, down_bank: Arr, rows: []const u32, at: ?At) !Arr {
    const lat = try linear(o, x, w.lat_down);
    try At.input(at, .expert_in, lat);
    const tap: ?ExpertTap = if (at) |a| .{ .at = a, .experts = rows } else null;
    const routed = try o.own(try routedExperts(gpa, o.s, lat, r.weights, null, rows, g, gate_up_bank, down_bank, tap));
    return moeFinish(o, x, w, g, routed, at);
}

/// The shared expert alone, for callers that start it ahead of a host wait (`moeStqStreamed`).
pub fn moeShared(o: *Ops, x: Arr, w: Moe, at: ?At) !Arr {
    const narrow = api.streamIsGpu(o.s) and api.getShape(x)[0] > 1;
    return if (narrow and storedCheap(x, w.shared.down)) try swigluStored(o, x, w.shared, at) else try swiglu(o, x, w.shared, at);
}

/// The MoE after its routed sum `routed` (in the latent): out through W_lat_up, the shared expert added, the combine
/// norm. The routed sum is linear in the picks, so a caller may build it from groups of picks.
pub fn moeFinish(o: *Ops, x: Arr, w: Moe, g: MoeGeometry, routed: Arr, at: ?At) !Arr {
    return (try moeFinishBack(o, x, w, g, routed, at, null)).y;
}

/// `moeFinish` reusing a precomputed `shared` expert output (from `moeShared`).
pub fn moeFinishWithShared(o: *Ops, x: Arr, w: Moe, g: MoeGeometry, routed: Arr, shared: Arr, at: ?At) !Arr {
    try At.input(at, .lat_up_in, routed);
    const narrow = api.streamIsGpu(o.s) and api.getShape(x)[0] > 1;
    const tp_stored = tp.on() and at == null and api.streamIsGpu(o.s);
    const up = if ((narrow and storedCheap(routed, w.lat_up)) or tp_stored) try linearStored(o, routed, w.lat_up) else try linear(o, routed, w.lat_up);
    if (tp.on()) {
        const combined = try tpSumPairBf16(o, up, shared);
        return normAs(o, combined, null, w.combine, g.eps, .float32);
    }
    return normAs(o, up, shared, w.combine, g.eps, .float32);
}

/// Fused single-tensor combine/post-FFN norm + stream write-back (`expand`) + optional next-layer
/// `mixNorm`: used after TP AllReduce in `moeFinishBack` and when landing 2-microbatch FFN flights.
/// Runs `hy4_hc.expandNormMixNorm` (1 launch, 4-row tiled on wide prefill, wide 8-TG on decode/verify)
/// when `back.next` is set, or `hy4_norm.rowsExpand` (1 launch) when `back.next` is null.
pub fn finishSingleBack(o: *Ops, combined: Arr, norm_w: Arr, norm_eps: f32, back: ?Back) !Fin {
    if (back) |b| if (hcKernels(o)) {
        const h = try o.contiguous(try o.cast(b.h, .float32));
        const post = try o.contiguous(try o.cast(b.post, .float32));
        if (b.next) |nx| {
            const hw: hck.HcWeights = .{ .fn_w = nx.mix.fn_, .scale = nx.mix.scale, .base = nx.mix.base };
            if (back_mix_on and hy4_hc.expandNormApplies(o.s, h, post, combined, norm_w, hw, nx.norm_w)) {
                const k = try o.own(try hy4_hc.identityEps(nx.norm_eps, nx.eps, nx.magnitude));
                const ex = try ownExpanded(o, try hy4_hc.expandNormMixNorm(o.s, h, post, try o.contiguous(combined), norm_w, norm_eps, hw, k, nx.norm_w));
                return .{ .y = ex.m, .expanded = true, .next = ex.mixed };
            }
        }
        if (hy4_norm.expandApplies(o.s, combined, null, norm_w, h, post))
            return .{ .y = try o.own(try hy4_norm.rowsExpand(o.s, combined, null, norm_w, norm_eps, h, post)), .expanded = true };
    };
    return .{ .y = try normAs(o, combined, null, norm_w, norm_eps, .float32), .expanded = false };
}

/// Computes resident STQ MoE local partial `bf16(lat_up(routed) + shared)` (pre-AllReduce)
/// for 2-microbatch TP prefill (`t >= 128`, resident experts, no tap).
pub fn moeStqLocalBf16(
    o: *Ops,
    x: Arr,
    m: Moe,
    g: MoeGeometry,
    dec: @import("sushi_trellis").format.Decode,
    rb: *const @import("sushi_trellis").Ragged,
    slot_map: ?Arr,
    routed_nax: bool,
) !Arr {
    const share_bf = api.getShape(x)[0] > 1 and linearInputDtype(m.lat_down) == .bfloat16 and
        linearInputDtype(m.shared.gate) == .bfloat16 and linearInputDtype(m.shared.up) == .bfloat16;
    const x_bf = if (share_bf) try o.cast(x, .bfloat16) else x;
    const router_x = if (api.getShape(x)[0] >= 64 and api.dtype(m.router.weight) == .bfloat16) x_bf else x;
    const rm = try routeMapped(o, router_x, m.router, g.top_k, g.scale, slot_map);
    const r = rm.routed;
    const lat = try expertLatent(o, x_bf, m.lat_down, null);
    const picks = rm.slots orelse r.picks;
    const routed_dt: api.Dtype = if (api.getShape(x)[0] > 1 and linearInputDtype(m.lat_up) == .bfloat16) .bfloat16 else .float32;
    const routed = try o.own(try hy4_stq.routedAsWith(o.s, dec, g.swiglu_limit, rb, lat, picks, r.weights, routed_dt, routed_nax));
    const shared = try swigluStored(o, x_bf, m.shared, null);
    const up = try linearStored(o, routed, m.lat_up);
    return sumPairBf16Local(o, up, shared);
}

/// The next layer's attention mix and norm (`mixNorm`'s operands), which a layer's write-back may run in its launch.
pub const NextMix = types.NextMix;

/// The streams a layer's FFN output is written back into (`expand`): `h` [T, n, D] and the mix's `post` [T, n]; with
/// `next`, the next layer's mix of the streams after it.
pub const Back = types.Back;

/// A sublayer's output, or with `expanded` the streams after its write-back; `next` is `Back.next`'s mix of them when
/// the launch ran it.
pub const Fin = types.Fin;

/// Whether a layer's combine norm and write-back run the next layer's mix and norm in their launch (`hy4_hc.backMixNorm`)
/// rather than the norm's launch and the mix's. A test seam: both give the same bytes.
pub var back_mix_on = true;

/// `moeFinish`, and with `back` on a GPU stream the write-back `expand(back.h, back.post, y)` in the combine norm's
/// launch (`hy4_norm.rowsExpand`, `hc_ident_expand`'s arithmetic), the streams returned instead of `y`; with
/// `back.next`, that launch also runs the next layer's `mixNorm` of them (`hy4_hc.backMixNorm`).
pub fn moeFinishBack(o: *Ops, x: Arr, w: Moe, g: MoeGeometry, routed: Arr, at: ?At, back: ?Back) !Fin {
    try At.input(at, .lat_up_in, routed);
    // The shared expert first: launches that finish themselves run in the order made, so it runs beside the routed
    // experts rather than after W_lat_up.
    const narrow = api.streamIsGpu(o.s) and api.getShape(x)[0] > 1;
    if (!tp.on()) if (back) |b| if (narrow and hcKernels(o)) {
        if (w.shared.down.stq) |db| if (w.lat_up.stq) |ub| if (hy4_stq.wideInnerApplies(routed, ub)) {
            if (try swigluPreparedDown(o, x, w.shared, at)) |prep| {
                const shared_in = switch (prep) {
                    .f16 => |a| try hy4_stq.applyPreparedInner(o, a, db),
                    .i8 => |p| try hy4_stq.applyPreparedInnerI8(o, p, db),
                };
                const up_in = if (hy4_stq.bankInt8Serves(ub)) try hy4_stq.applyInnerI8(o, routed, ub) else try hy4_stq.applyInner(o, routed, ub);
                const h = try o.contiguous(try o.cast(b.h, .float32));
                const post = try o.contiguous(try o.cast(b.post, .float32));
                if (b.next) |nx| {
                    const hw: hck.HcWeights = .{ .fn_w = nx.mix.fn_, .scale = nx.mix.scale, .base = nx.mix.base };
                    if (back_mix_on and hy4_hc.backInnerApplies(o.s, h, post, up_in, ub.svh, shared_in, db.svh, w.combine, hw, nx.norm_w)) {
                        const k = try o.own(try hy4_hc.identityEps(nx.norm_eps, nx.eps, nx.magnitude));
                        const ex = try ownExpanded(o, try hy4_hc.backMixNormInner(o.s, h, post, up_in, ub.svh, shared_in, db.svh, w.combine, g.eps, hw, k, nx.norm_w));
                        return .{ .y = ex.m, .expanded = true, .next = ex.mixed };
                    }
                }
                if (hy4_norm.expandInnerApplies(o.s, up_in, ub.svh, shared_in, db.svh, w.combine, h, post))
                    return .{ .y = try o.own(try hy4_norm.rowsExpandInner(o.s, up_in, ub.svh, shared_in, db.svh, w.combine, g.eps, h, post)), .expanded = true };
            }
        };
    };
    const tp_stored = tp.on() and at == null and api.streamIsGpu(o.s);
    const shared = if ((narrow and storedCheap(x, w.shared.down)) or tp_stored) try swigluStored(o, x, w.shared, at) else try swiglu(o, x, w.shared, at);
    const up = if ((narrow and storedCheap(routed, w.lat_up)) or tp_stored) try linearStored(o, routed, w.lat_up) else try linear(o, routed, w.lat_up);
    if (tp.on()) {
        const combined = try tpSumPairBf16(o, up, shared);
        return finishSingleBack(o, combined, w.combine, g.eps, back);
    }
    if (back) |b| if (hcKernels(o)) {
        const h = try o.contiguous(try o.cast(b.h, .float32));
        const post = try o.contiguous(try o.cast(b.post, .float32));
        if (b.next) |nx| {
            const hw: hck.HcWeights = .{ .fn_w = nx.mix.fn_, .scale = nx.mix.scale, .base = nx.mix.base };
            if (back_mix_on and hy4_hc.backApplies(o.s, h, post, up, shared, w.combine, hw, nx.norm_w)) {
                const k = try o.own(try hy4_hc.identityEps(nx.norm_eps, nx.eps, nx.magnitude));
                const ex = try ownExpanded(o, try hy4_hc.backMixNorm(o.s, h, post, up, shared, w.combine, g.eps, hw, k, nx.norm_w));
                return .{ .y = ex.m, .expanded = true, .next = ex.mixed };
            }
        }
        if (hy4_norm.expandApplies(o.s, up, shared, w.combine, h, post))
            return .{ .y = try o.own(try hy4_norm.rowsExpand(o.s, up, shared, w.combine, g.eps, h, post)), .expanded = true };
    };
    return .{ .y = try normAs(o, up, shared, w.combine, g.eps, .float32), .expanded = false };
}

/// The latent `x · W_lat_downᵀ` [T, L] the trellis experts read: as stored, BF16, from a trellis bank where no tap reads
/// it (its launch rounds the rows, the bytes of the f32 latent cast), else f32 as `linear` gives it.
pub fn expertLatent(o: *Ops, x: Arr, w: Lin, at: ?At) !Arr {
    return if (at == null and w.stq != null) linearStored(o, x, w) else linear(o, x, w);
}

/// A tap on the routed experts: each pick's expert id, beside `rows` (its bank row, a slot when streamed).
pub const ExpertTap = types.ExpertTap;

/// The most picks one gathered block runs (`routedExperts`): a 4,096-row chunk's 65,536 picks in one block would hold
/// about 5 GB of planes.
pub const pick_block: usize = 8192;

/// The routed experts over `lat` [T, L], summed by their weights [T, k] into [T, L] f32. `picks`: the flat [T, k]
/// positions this call runs (a group of the stream's), or null for every pick in order; `rows`: each one's bank row.
/// Each runs its bank row's clamped SwiGLU (`gate ≤ limit`, `|up| ≤ limit`) by two gathered products over the banks as
/// stored (BF16, f32 sums; the SwiGLU in f32), is weighted, and lands at its position; each row then sums its k. A
/// position no pick of this call names adds exactly nothing. The caller frees the result.
pub fn routedExperts(gpa: std.mem.Allocator, s: api.Stream, lat: Arr, weights: Arr, picks: ?[]const u32, rows: []const u32, g: MoeGeometry, gate_up_bank: Arr, down_bank: Arr, tap: ?ExpertTap) !Arr {
    if (picks == null and rows.len <= pick_block) return (try runExperts(gpa, s, lat, weights, null, rows, g, gate_up_bank, down_bank, tap, null)).?;
    const t = api.getShape(lat)[0];
    var placed = try placedZeros(s, t, g.top_k, api.getShape(lat)[1]);
    defer api.free(placed);
    _ = try runExperts(gpa, s, lat, weights, picks, rows, g, gate_up_bank, down_bank, tap, &placed);
    return sumPlaced(s, placed, t, g.top_k);
}

/// The most sorted picks one `routedBatched` gate-up block holds, bounding the SwiGLU's f32 planes.
pub const batched_block: usize = 32768;

/// `routedExperts` over the rows of several pieces at once, each piece's sum as `routedExperts` gives it, byte for byte:
/// the picks are sorted by bank row so each expert's matrix is read once for many rows (`hy4_expert_mv`), where
/// `routedExperts` reads it once per pick. `lat[i]` [T_i, L] and `weights[i]` [T_i, k] are piece `i`'s, `bank_rows` the
/// bank row of each pick of every piece in order and `experts` its expert id (the tap's). `sums[i]` are the pieces'
/// [T_i, L] f32 sums, lazy over the banks: the caller evaluates them before the banks are given back. The products are
/// `products`' (BF16 or f32) over the BF16 banks, on the GPU.
pub fn routedBatched(gpa: std.mem.Allocator, s: api.Stream, lat: []const Arr, weights: []const Arr, bank_rows: []const u32, experts: []const u32, g: MoeGeometry, gate_up_bank: Arr, down_bank: Arr, at: ?At, sums: []Arr) !void {
    if (api.dtype(gate_up_bank) != .bfloat16 or !api.streamIsGpu(s)) return error.Hy4BatchedNeedsBf16BanksOnGpu;
    const round: api.Dtype = .bfloat16;
    const k: usize = @intCast(g.top_k);
    if (lat.len == 0 or weights.len != lat.len or sums.len != lat.len) return error.Hy4PicksNotRows;
    var total_rows: usize = 0;
    for (lat) |a| total_rows += @intCast(api.getShape(a)[0]);
    const picks = total_rows * k;
    if (picks == 0 or bank_rows.len != picks or experts.len != picks) return error.Hy4PicksNotRows;
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const l = api.getShape(lat[0])[1];
    const slots_n = api.getShape(gate_up_bank)[0];
    const gu_bank = try o.reshape(gate_up_bank, &.{ slots_n, 2 * g.inter, l });
    const down = try o.reshape(down_bank, &.{ slots_n, l, g.inter });
    const x = try o.cast(try o.concat(lat, 0), round);
    const w_all = try o.reshape(try o.cast(try o.concat(weights, 0), .float32), &.{ @intCast(picks), 1 });

    // The picks by bank row, a row's picks in position order.
    const slots: usize = @intCast(slots_n);
    const cursor = try gpa.alloc(u32, slots + 1);
    defer gpa.free(cursor);
    @memset(cursor, 0);
    for (bank_rows) |r| {
        if (r >= slots) return error.ExpertOutOfRange;
        cursor[r + 1] += 1;
    }
    for (1..cursor.len) |i| cursor[i] += cursor[i - 1];
    const order = try gpa.alloc(u32, picks);
    defer gpa.free(order);
    for (bank_rows, 0..) |r, q| {
        order[cursor[r]] = @intCast(q);
        cursor[r] += 1;
    }
    const operand = try gpa.alloc(u32, picks);
    defer gpa.free(operand);
    for (order, operand) |q, *d| d.* = q / @as(u32, @intCast(k));
    const iota = try gpa.alloc(u32, picks);
    defer gpa.free(iota);
    for (iota, 0..) |*d, i| d.* = @intCast(i);
    const tapped = try gpa.alloc(u32, if (at != null) picks else 0);
    defer gpa.free(tapped);
    if (at != null) {
        for (tapped, order) |*d, q| d.* = experts[q];
    }

    const total_t = api.getShape(x)[0];
    const x_3d = try o.reshape(x, &.{ total_t, 1, l });
    const gu_t = try o.transpose(gu_bank, &.{ 0, 2, 1 });
    const dn_t = try o.transpose(down, &.{ 0, 2, 1 });
    const sorted_rows = try gpa.alloc(u32, picks);
    defer gpa.free(sorted_rows);
    for (order, sorted_rows) |q, *d| d.* = bank_rows[q];
    var acts: std.ArrayList(Arr) = .empty;
    defer {
        for (acts.items) |a| api.free(a);
        acts.deinit(gpa);
    }
    var b0: usize = 0;
    while (b0 < picks) : (b0 += batched_block) {
        const b1 = @min(picks, b0 + batched_block);
        const pb: c_int = @intCast(b1 - b0);
        var ob: Ops = .{ .s = s };
        defer ob.deinit();
        const lhs = try ob.own(try api.newData(operand[b0..b1].ptr, &.{pb}, .uint32));
        const rhs = try ob.own(try api.newData(sorted_rows[b0..b1].ptr, &.{pb}, .uint32));
        const gu = try ob.reshape(try ob.cast(try ob.own(try api.gatherMm(x_3d, gu_t, lhs, rhs, false)), .float32), &.{ pb, 2 * g.inter });
        const limit = try ob.scalar(g.swiglu_limit, .float32);
        const gate = try ob.binary(.min, try ob.slice(gu, 1, 0, g.inter), limit);
        const up = try ob.binary(.max, try ob.binary(.min, try ob.slice(gu, 1, g.inter, 2 * g.inter), limit), try ob.unary(.negative, limit));
        const act = try ob.cast(try ob.binary(.mul, try ob.silu(gate), up), round);
        if (at) |a| try a.tap.expert_act(a.tap.ctx, a.layer, act, tapped[b0..b1]);
        try acts.ensureUnusedCapacity(gpa, 1);
        const kept = try ob.result(act);
        errdefer api.free(kept);
        try api.eval(kept);
        acts.appendAssumeCapacity(kept);
    }
    const act_all = try o.concat(acts.items, 0);
    const rhs_all = try o.own(try api.newData(sorted_rows.ptr, &.{@intCast(picks)}, .uint32));
    const sorted_out = try o.own(try api.gatherMm(try o.reshape(act_all, &.{ @intCast(picks), 1, g.inter }), dn_t, api.none, rhs_all, false));
    const inv = try gpa.alloc(u32, picks);
    defer gpa.free(inv);
    for (order, 0..) |q, si| inv[q] = @intCast(si);
    const inv_arr = try o.own(try api.newData(inv.ptr, &.{@intCast(picks)}, .uint32));
    const out = try o.take(try o.reshape(sorted_out, &.{ @intCast(picks), l }), inv_arr, 0);
    try api.eval(out);
    var q0: c_int = 0;
    var made: usize = 0;
    errdefer for (sums[0..made]) |a| {
        api.free(a);
    };
    for (lat, sums) |piece, *sum| {
        const t = api.getShape(piece)[0];
        var ob: Ops = .{ .s = s };
        defer ob.deinit();
        const rows = try ob.slice(out, 0, q0 * g.top_k, (q0 + t) * g.top_k);
        const weighted = try ob.binary(.mul, try ob.cast(rows, .float32), try ob.slice(w_all, 0, q0 * g.top_k, (q0 + t) * g.top_k));
        sum.* = try ob.result(try ob.reduce(try ob.reshape(weighted, &.{ t, g.top_k, api.getShape(piece)[1] }), 1, false, false));
        made += 1;
        q0 += t;
    }
}

/// The [T·k, L] f32 zeros `placeExperts` lands picks in, written on the GPU on the engine (a prefill chunk's are too
/// large for the host ring). The caller frees it.
pub fn placedZeros(s: api.Stream, t: c_int, k: c_int, l: c_int) !Arr {
    _ = s;
    return api.zerosOnGpu(&.{ t * k, l }, .float32);
}

/// `routedExperts`' picks `picks` (flat [T, k] positions; null: every pick in order) landed in `placed` [T·k, L] at their
/// positions, each its weighted output: picks placed in any groups sum (`sumPlaced`) to the one call's bytes.
pub fn placeExperts(gpa: std.mem.Allocator, s: api.Stream, placed: *Arr, lat: Arr, weights: Arr, picks: ?[]const u32, rows: []const u32, g: MoeGeometry, gate_up_bank: Arr, down_bank: Arr, tap: ?ExpertTap) !void {
    _ = try runExperts(gpa, s, lat, weights, picks, rows, g, gate_up_bank, down_bank, tap, placed);
}

/// `sum` [T, L] set to `value` [T, L] row by row (`ids` 0..T-1) and evaluated: on the engine in `sum`'s own bytes, so a
/// `plan.choose` arm that writes it hands up nothing it made.
pub fn landRows(o: *Ops, sum: *Arr, value: Arr, ids: []const u32) !void {
    try landRowsAsync(o, sum, value, ids);
    if (api.isStream(o.s)) return api.eval(sum.*);
}

/// `landRows` without the synchronous GPU wait: safe when the caller defers releasing backing slabs until a downstream
/// dependency (e.g. next layer's `hostPicks` or forward readout) synchronizes the stream.
pub fn landRowsAsync(o: *Ops, sum: *Arr, value: Arr, ids: []const u32) !void {
    const t: c_int = @intCast(ids.len);
    const l = api.getShape(value)[1];
    const at = try o.broadcast(try o.reshape(try o.own(try api.newData(ids.ptr, &.{t}, .uint32)), &.{ t, 1 }), &.{ t, l });
    if (api.isStream(o.s)) return api.engine.putAlongInPlace(sum.*, at, value, 0);
    const next = try api.putAlongAxis(sum.*, at, value, 0);
    errdefer api.free(next);
    try api.eval(next);
    api.free(sum.*);
    sum.* = next;
}

/// Each row's sum of its k placed picks, [T, L] f32. The caller frees it.
pub fn sumPlaced(s: api.Stream, placed: Arr, t: c_int, k: c_int) !Arr {
    var o: Ops = .{ .s = s };
    defer o.deinit();
    return o.result(try o.reduce(try o.reshape(placed, &.{ t, k, api.getShape(placed)[1] }), 1, false, false));
}

/// The routed experts' blocks: summed per row when `placed` is null (every pick in order, one block), else landed in
/// `placed`.
fn runExperts(gpa: std.mem.Allocator, s: api.Stream, lat: Arr, weights: Arr, picks: ?[]const u32, rows: []const u32, g: MoeGeometry, gate_up_bank: Arr, down_bank: Arr, tap: ?ExpertTap, placed: ?*Arr) !?Arr {
    const k: c_int = g.top_k;
    const t = api.getShape(lat)[0];
    const l = api.getShape(lat)[1];
    const all: c_int = t * k;
    const p: c_int = @intCast(rows.len);
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const slots = api.getShape(gate_up_bank)[0];
    const round: api.Dtype = if (api.dtype(gate_up_bank) == .bfloat16) .bfloat16 else .float32;
    const dt: api.Dtype = if (api.streamIsGpu(s)) round else .float32;
    // Each pick's flat position, its row of `lat` (position / k) and its bank row.
    const pos = try gpa.alloc(u32, rows.len);
    defer gpa.free(pos);
    if (picks) |ps| {
        @memcpy(pos, ps);
    } else {
        for (pos, 0..) |*d, i| d.* = @intCast(i);
    }
    const row_of = try gpa.alloc(u32, rows.len);
    defer gpa.free(row_of);
    for (row_of, pos) |*d, q| d.* = q / @as(u32, @intCast(k));
    const x = try o.reshape(try o.cast(try o.cast(lat, round), dt), &.{ t, 1, l });
    // A BF16 bank on the GPU runs `hy4_expert_mv`: it reads the bank as stored and widens in the register, gather_mm's
    // bytes at either product, each expert's matrix read once for up to `vectors` of its picks; no widened bank copy.
    const gu_bank = try o.reshape(gate_up_bank, &.{ slots, 2 * g.inter, l });
    const dn_bank = try o.reshape(down_bank, &.{ slots, l, g.inter });
    const w_gu = try o.transpose(try o.cast(gu_bank, dt), &.{ 0, 2, 1 }); // [S, L, 2I]
    const w_down = try o.transpose(try o.cast(dn_bank, dt), &.{ 0, 2, 1 }); // [S, I, L]
    const w_flat = try o.reshape(try o.cast(weights, .float32), &.{all});
    // Every pick in order in one block lands as it is; otherwise each block of at most `pick_block` picks lands at its
    // positions in a [T·k, L] sum, so a wide chunk holds one block's planes.
    const direct = placed == null;
    if (direct and (picks != null or p > pick_block)) return error.Hy4PicksNotOneBlock;
    var b0: usize = 0;
    while (b0 < rows.len) : (b0 += pick_block) {
        const b1 = @min(rows.len, b0 + pick_block);
        const pb: c_int = @intCast(b1 - b0);
        var ob: Ops = .{ .s = s };
        defer ob.deinit();
        const lhs = try ob.own(try api.newData(row_of[b0..b1].ptr, &.{pb}, .uint32));
        const rhs = try ob.own(try api.newData(rows[b0..b1].ptr, &.{pb}, .uint32));
        const at = try ob.own(try api.newData(pos[b0..b1].ptr, &.{pb}, .uint32));
        const gu_out = try ob.own(try api.gatherMm(x, w_gu, lhs, rhs, false));
        const gu = try ob.reshape(try ob.cast(try ob.cast(gu_out, round), .float32), &.{ pb, 2 * g.inter }); // [P, 2I]
        const limit = try ob.scalar(g.swiglu_limit, .float32);
        const gate = try ob.binary(.min, try ob.slice(gu, 1, 0, g.inter), limit);
        const up = try ob.binary(.max, try ob.binary(.min, try ob.slice(gu, 1, g.inter, 2 * g.inter), limit), try ob.unary(.negative, limit));
        const act = try ob.cast(try ob.binary(.mul, try ob.silu(gate), up), round);
        if (tap) |et| try et.at.tap.expert_act(et.at.tap.ctx, et.at.layer, act, et.experts[b0..b1]);
        const out = try ob.own(try api.gatherMm(try ob.reshape(try ob.cast(act, dt), &.{ pb, 1, g.inter }), w_down, api.none, rhs, false));
        const w_at = try ob.reshape(try ob.take(w_flat, at, 0), &.{ pb, 1 });
        const weighted = try ob.binary(.mul, try ob.reshape(try ob.cast(try ob.cast(out, round), .float32), &.{ pb, l }), w_at); // [P, L]
        if (direct) return try o.result(try ob.reduce(try ob.reshape(weighted, &.{ t, k, l }), 1, false, false));
        // On the engine each block lands its picks in the sum's own bytes, so no block hands a copy of it up.
        if (api.isStream(s)) {
            try api.engine.putAlongInPlace(placed.?.*, try ob.broadcast(try ob.reshape(at, &.{ pb, 1 }), &.{ pb, l }), weighted, 0);
            try api.eval(placed.?.*);
            continue;
        }
        // The positions broadcast along the row: the engine's put takes indices of the values' shape.
        const at_rows = try ob.broadcast(try ob.reshape(at, &.{ pb, 1 }), &.{ pb, l });
        const next = try api.putAlongAxis(placed.?.*, at_rows, weighted, 0);
        errdefer api.free(next);
        try api.eval(next);
        api.free(placed.?.*);
        placed.?.* = next;
    }
    return null;
}

// ── attention ───────────────────────────────────────────────────────────────────────────────────────────────────────

/// An MLA layer's tensors, by the release's names: `q_a_proj`, `q_a_layernorm`, `q_b_proj`, `kv_a_proj_with_mqa`,
/// `kv_a_layernorm`, `kv_b_proj`, `linear_gate`, `o_proj`, `post_proj_norm`, `learnable_sink_param` (f32).
pub const Attn = types.Attn;

pub const AttnGeometry = types.AttnGeometry;

/// `rope(x)` over the trailing `rope` dims of `x` [H, T, d] at positions `pos0..pos0+T`: consecutive pairs
/// (`(x₂ᵢ, x₂ᵢ₊₁)`, ggml `NORM`; transformers' hy_v4_vl `rotate_half`), `inv_freqᵢ = θ^(-2i/rope)`.
pub fn rope(o: *Ops, x: Arr, rope_dims: c_int, theta: f32, pos0: c_int) !Arr {
    return ropeScaled(o, x, rope_dims, theta, pos0, 1);
}

/// `rope` with row t at position `(pos0 + t) · step`: the indexer's group keys sit at their groups' first slots.
pub fn ropeScaled(o: *Ops, x: Arr, rope_dims: c_int, theta: f32, pos0: c_int, step: c_int) !Arr {
    return ropeScaledAs(o, x, rope_dims, theta, pos0, step, .float32, .{});
}

/// Whether a GPU stream rotates through `hy4_rope.tail`'s one launch rather than the slice, rope and concat. A test
/// seam: both give the same bytes.
/// `ropeScaled` cast to `out_dt` (the kernel writes it so).
fn ropeScaledAs(o: *Ops, x: Arr, rope_dims: c_int, theta: f32, pos0: c_int, step: c_int, out_dt: api.Dtype, rotary: types.Rotary) !Arr {
    if (hy4_rope.applies(o.s, x, rope_dims)) return o.own(try hy4_rope.mapped(o.s, x, rope_dims, theta, pos0, step, out_dt, false, rotary));
    return o.cast(try ropeChain(o, x, rope_dims, theta, pos0, step), out_dt);
}

fn ropeChain(o: *Ops, x: Arr, rope_dims: c_int, theta: f32, pos0: c_int, step: c_int) !Arr {
    const d = api.getShape(x)[2];
    const pass = try o.slice(x, 2, 0, d - rope_dims);
    const rot = try o.contiguous(try o.slice(x, 2, d - rope_dims, d));
    const out = try o.own(try api.fastRope(rot, rope_dims, true, theta, @floatFromInt(step), pos0, api.none));
    return o.concat(&.{ pass, out }, 2);
}

/// What an MLA layer's attention gives: its output [T, D] (after `post_proj_norm`) and `q_resid` [T, q_lora], which
/// the indexer reads.
pub const AttnOut = types.AttnOut;

/// MLA over the rows `x` [T, D] at positions `pos0..` (`HYV4FlashAttention`): `q = W_qb·RMS(W_qa·x)` split into nope and
/// rope; the latent `[c | k_pe] = W_kva·x`, `c = RMS(c)`, `[k_nope | v] = W_kvb·c` per head; the rope parts rotated;
/// scores `q·k · (nope+rope)^-½` plus `mask` [T, T] (0 or -inf), a learned sink logit per head beside them in the
/// softmax and dropped after; the output gated by `σ(W_gate·x)`, then `W_o` and `post_proj_norm`. Expanded per head
/// as transformers runs it; llama.cpp's absorbed form is the same sum.
pub fn attention(o: *Ops, x: Arr, w: Attn, g: AttnGeometry, pos0: c_int, mask: Arr) !AttnOut {
    const p = try project(o, x, w, g, pos0);
    // The key rows as the cache holds them at its BF16 width.
    return .{ .y = try attend(o, x, p.q, try o.cast(p.c, .bfloat16), try o.cast(p.k_pe, .bfloat16), w, g, mask, null), .q_resid = p.q_resid };
}

/// The new rows' projections: the rotated queries `q` [H, T, qk], the normalized latent `c` [T, latent] and the
/// rotated `k_pe` [T, rope] at the cache's BF16 (a row the cache keeps for every later query), and `q_resid` for the
/// indexer; a decode row also keeps `q_raw`, its queries before the rotation, for the absorb to read beside the rope.
pub const Projected = types.Projected;

pub fn project(o: *Ops, x: Arr, w: Attn, g: AttnGeometry, pos0: c_int) !Projected {
    return projectWith(o, x, w, g, pos0, .float32, .float32, .float32, null);
}

/// `project` with the q residual written in `q_dt`: BF16 where `W_qb` reads its input at BF16 anyway.
pub fn projectAsQ(o: *Ops, x: Arr, w: Attn, g: AttnGeometry, pos0: c_int, c_dt: api.Dtype, q_dt: api.Dtype) !Projected {
    return projectWith(o, x, w, g, pos0, c_dt, .bfloat16, q_dt, null);
}

fn soloRopeRows(o: *Ops, q: Arr, g: AttnGeometry, pos0: c_int) !Arr {
    const tail = try o.slice(q, 2, g.nope, g.nope + g.rope);
    return o.own(try hy4_rope.mapped(o.s, tail, g.rope, g.theta, pos0, 1, .float32, true, g.rotary));
}

/// `projectAsQ` writing BF16 `c` and rotated `k_pe` directly into `into` (ring or sparse store) in one launch when
/// `hy4_front.intoApplies` serves (`stored_into == true`), skipping separate `copy_into_bf16` writes.
/// For short KV8 writes, q may be just the packed [T,H,rope] tail paired with the unrotated q_raw.
pub fn projectAsQInto(o: *Ops, x: Arr, w: Attn, g: AttnGeometry, pos0: c_int, c_dt: api.Dtype, q_dt: api.Dtype, into: ?hy4_front.Into) !Projected {
    return projectWith(o, x, w, g, pos0, c_dt, .bfloat16, q_dt, into);
}

fn projectWith(o: *Ops, x: Arr, w: Attn, g: AttnGeometry, pos0: c_int, c_dt: api.Dtype, k_dt: api.Dtype, q_dt: api.Dtype, into: ?hy4_front.Into) !Projected {
    const t = api.getShape(x)[0];
    const qk = g.nope + g.rope;
    const use_front = k_dt == .bfloat16;
    var q_resid: Arr = undefined;
    var ckv: Arr = undefined;
    if (w.q_a.stq == null and w.kv_a.stq == null and (t == 1 or use_front) and hy4_row.appliesThruHoriz(o.s, x, w.q_a.w, w.kv_a.w)) {
        const odt: api.Dtype = if (t > 1) .bfloat16 else .float32;
        const pair = try hy4_row.rowsThruHoriz(o.s, try o.contiguous(x), w.q_a.w, w.kv_a.w, odt);
        const qa_raw = o.own(pair.a) catch |e| {
            api.free(pair.b);
            return e;
        };
        ckv = try o.own(pair.b);
        q_resid = try normAs(o, qa_raw, null, w.q_a_norm, g.eps, q_dt);
    } else {
        q_resid = try linearNormedAs(o, x, w.q_a, w.q_a_norm, g.eps, q_dt);
        ckv = if (t > 1 and use_front and api.streamIsGpu(o.s) and storedCheap(x, w.kv_a)) try linearStored(o, x, w.kv_a) else try linear(o, x, w.kv_a); // [T, latent + rope]
    }
    const qb_raw = if (t > 1 and api.streamIsGpu(o.s) and storedCheap(q_resid, w.q_b)) try linearStored(o, q_resid, w.q_b) else try linear(o, q_resid, w.q_b);
    const q = try o.transpose(try o.reshape(qb_raw, &.{ t, g.heads, qk }), &.{ 1, 0, 2 }); // [H, T, qk]
    // The latent's norm and its key's rotation in one launch, writing directly into the ring/store when provided.
    if (into) |dst| if (use_front and c_dt == .bfloat16 and hy4_front.intoApplies(o.s, ckv, w.kv_a_norm, g.latent, g.rope, dst)) {
        try hy4_front.runInto(o.s, try o.contiguous(ckv), w.kv_a_norm, g.latent, g.rope, g.theta, g.eps, pos0, dst, g.rotary);
        if (dst.isKv8() and t <= verify_rows_max and g.nope == 192 and g.rope == 64 and g.latent == 512 and absorbServes(o.s, w.kv_b, g, t)) {
            // Absorb reads f32. Widen stored verify rows before the transpose so the cast reads contiguous rows.
            const raw = if (api.dtype(q) == .float32) q else try o.transpose(try o.reshape(try o.cast(qb_raw, .float32), &.{ t, g.heads, qk }), &.{ 1, 0, 2 });
            return .{ .q = try soloRopeRows(o, q, g, pos0), .q_raw = raw, .c = undefined, .k_pe = undefined, .q_resid = q_resid, .stored_into = true };
        }
        return .{ .q = try ropeScaledAs(o, q, g.rope, g.theta, pos0, 1, .float32, g.rotary), .c = undefined, .k_pe = undefined, .q_resid = q_resid, .q_raw = if (t == 1 and hy4_rope.applies(o.s, q, g.rope)) q else null, .stored_into = true };
    };
    if (use_front and hy4_front.applies(o.s, ckv, w.kv_a_norm, g.latent, g.rope)) {
        const f = try hy4_front.run(o.s, try o.contiguous(ckv), w.kv_a_norm, g.latent, g.rope, g.theta, g.eps, pos0, c_dt, g.rotary);
        const c = o.own(f.c) catch |e| {
            api.free(f.k_pe);
            return e;
        };
        const k_pe = try o.own(f.k_pe);
        return .{ .q = try ropeScaledAs(o, q, g.rope, g.theta, pos0, 1, .float32, g.rotary), .c = c, .k_pe = k_pe, .q_resid = q_resid, .q_raw = if (t == 1 and hy4_rope.applies(o.s, q, g.rope)) q else null };
    }
    const c = try normAs(o, try o.slice(ckv, 1, 0, g.latent), null, w.kv_a_norm, g.eps, c_dt);
    const k_pe = try o.reshape(try o.slice(ckv, 1, g.latent, g.latent + g.rope), &.{ 1, t, g.rope });
    const k_rot = try o.reshape(try ropeScaledAs(o, k_pe, g.rope, g.theta, pos0, 1, k_dt, g.rotary), &.{ t, g.rope });
    return .{ .q = try ropeScaledAs(o, q, g.rope, g.theta, pos0, 1, .float32, g.rotary), .c = c, .k_pe = k_rot, .q_resid = q_resid };
}

/// Joined attention projections for `T` rows at distinct positions `positions[0..T]`:
/// on the GPU fast path (`q_pe_rows != null`), `q_raw` is the zero-copy `[H, T, qk]` view of `qb_raw` for
/// `hy4_absorb.queryLatentRows`, and `q_pe_rows` is the rotated rope tail `[T, H, rope]` contiguous f32 (skipping
/// any copy of the unrotated `nope` part). On the fallback path, `q_full` holds `[H, T, qk]` rotated.
pub const ProjectedJoined = types.ProjectedJoined;

pub fn projectRowsJoined(o: *Ops, x: Arr, w: Attn, g: AttnGeometry, positions: []const c_int, c_dt: api.Dtype, q_dt: api.Dtype) !ProjectedJoined {
    return projectRowsJoinedWith(o, x, w, g, positions, c_dt, q_dt, false);
}

/// `projectRowsJoined` always returning full rotated queries `q_full` `[H, T, qk]` (used by batched DFly2 drafting).
pub fn projectRowsJoinedFull(o: *Ops, x: Arr, w: Attn, g: AttnGeometry, positions: []const c_int, c_dt: api.Dtype, q_dt: api.Dtype) !ProjectedJoined {
    return projectRowsJoinedWith(o, x, w, g, positions, c_dt, q_dt, true);
}

fn projectRowsJoinedWith(o: *Ops, x: Arr, w: Attn, g: AttnGeometry, positions: []const c_int, c_dt: api.Dtype, q_dt: api.Dtype, want_full: bool) !ProjectedJoined {
    const t = api.getShape(x)[0];
    if (positions.len != @as(usize, @intCast(t))) return error.Hy4RowsPositionsLen;
    const qk = g.nope + g.rope;
    var q_resid: Arr = undefined;
    var ckv: Arr = undefined;
    if (w.q_a.stq == null and w.kv_a.stq == null and hy4_row.appliesThruHoriz(o.s, x, w.q_a.w, w.kv_a.w)) {
        const pair = try hy4_row.rowsThruHoriz(o.s, try o.contiguous(x), w.q_a.w, w.kv_a.w, .float32);
        const qa_raw = o.own(pair.a) catch |e| {
            api.free(pair.b);
            return e;
        };
        ckv = try o.own(pair.b);
        q_resid = try normAs(o, qa_raw, null, w.q_a_norm, g.eps, q_dt);
    } else {
        q_resid = try linearNormedAs(o, x, w.q_a, w.q_a_norm, g.eps, q_dt);
        ckv = try linear(o, x, w.kv_a);
    }
    const qb_raw = try linear(o, q_resid, w.q_b);
    const q_raw = try o.transpose(try o.reshape(qb_raw, &.{ t, g.heads, qk }), &.{ 1, 0, 2 });
    const use_front = hy4_front.applies(o.s, ckv, w.kv_a_norm, g.latent, g.rope);
    if (use_front and hy4_rope.applies(o.s, q_raw, g.rope)) {
        const f = try hy4_front.runPerRow(o.s, try o.contiguous(ckv), w.kv_a_norm, g.latent, g.rope, g.theta, g.eps, positions, c_dt);
        const c = o.own(f.c) catch |e| {
            api.free(f.k_pe);
            return e;
        };
        const k_pe = try o.own(f.k_pe);
        if (!want_full and hy4_absorb.appliesJoined(o.s, w.kv_b, absorbGeometry(g), t)) {
            const q_tail = try o.slice(q_raw, 2, g.nope, qk);
            const q_pe_rows = try o.own(try hy4_rope.tailRowsPerRow(o.s, q_tail, g.rope, g.theta, positions, 1, .float32));
            return .{ .q_raw = q_raw, .q_pe_rows = q_pe_rows, .q_full = null, .c = c, .k_pe = k_pe, .q_resid = q_resid };
        }
        const q_full = try o.own(try hy4_rope.tailPerRow(o.s, q_raw, g.rope, g.theta, positions, 1, .float32));
        return .{ .q_raw = q_raw, .q_pe_rows = null, .q_full = q_full, .c = c, .k_pe = k_pe, .q_resid = q_resid };
    }
    const tu: usize = @intCast(t);
    var qs: [64]Arr = undefined;
    var cs: [64]Arr = undefined;
    var kpes: [64]Arr = undefined;
    if (tu > qs.len) return error.Hy4RowsWidth;
    for (0..tu) |r| {
        const ri: c_int = @intCast(r);
        const qb_r = try o.contiguous(try o.slice(qb_raw, 0, ri, ri + 1));
        const q_r = try o.transpose(try o.reshape(qb_r, &.{ 1, g.heads, qk }), &.{ 1, 0, 2 });
        qs[r] = try rope(o, q_r, g.rope, g.theta, positions[r]);
        const ckv_r = try o.contiguous(try o.slice(ckv, 0, ri, ri + 1));
        cs[r] = try normAs(o, try o.slice(ckv_r, 1, 0, g.latent), null, w.kv_a_norm, g.eps, c_dt);
        const kpe = try o.reshape(try o.slice(ckv_r, 1, g.latent, g.latent + g.rope), &.{ 1, 1, g.rope });
        kpes[r] = try o.reshape(try ropeScaledAs(o, kpe, g.rope, g.theta, positions[r], 1, .bfloat16, .{}), &.{ 1, g.rope });
    }
    return .{
        .q_raw = q_raw,
        .q_pe_rows = null,
        .q_full = try o.concat(qs[0..tu], 1),
        .c = try o.concat(cs[0..tu], 0),
        .k_pe = try o.concat(kpes[0..tu], 0),
        .q_resid = q_resid,
    };
}

pub fn projectRows(gpa: std.mem.Allocator, o: *Ops, x: Arr, w: Attn, g: AttnGeometry, positions: []const c_int, c_dt: api.Dtype, q_dt: api.Dtype) ![]Projected {
    const t = api.getShape(x)[0];
    if (positions.len != t) return error.Hy4RowsPositionsLen;
    const qk = g.nope + g.rope;
    var q_resid: Arr = undefined;
    var ckv: Arr = undefined;
    if (w.q_a.stq == null and w.kv_a.stq == null and hy4_row.appliesThruHoriz(o.s, x, w.q_a.w, w.kv_a.w)) {
        const pair = try hy4_row.rowsThruHoriz(o.s, try o.contiguous(x), w.q_a.w, w.kv_a.w, .float32);
        const qa_raw = o.own(pair.a) catch |e| {
            api.free(pair.b);
            return e;
        };
        ckv = try o.own(pair.b);
        q_resid = try normAs(o, qa_raw, null, w.q_a_norm, g.eps, q_dt);
    } else {
        q_resid = try linearNormedAs(o, x, w.q_a, w.q_a_norm, g.eps, q_dt);
        ckv = try linear(o, x, w.kv_a);
    }
    const qb_raw = try linear(o, q_resid, w.q_b);
    const out = try gpa.alloc(Projected, @intCast(t));
    errdefer gpa.free(out);
    const q_all_raw = try o.transpose(try o.reshape(qb_raw, &.{ t, g.heads, qk }), &.{ 1, 0, 2 });
    const use_front = hy4_front.applies(o.s, ckv, w.kv_a_norm, g.latent, g.rope);
    if (use_front and hy4_rope.applies(o.s, q_all_raw, g.rope)) {
        const f = try hy4_front.runPerRow(o.s, try o.contiguous(ckv), w.kv_a_norm, g.latent, g.rope, g.theta, g.eps, positions, c_dt);
        const c_all = o.own(f.c) catch |e| {
            api.free(f.k_pe);
            return e;
        };
        const kpe_all = try o.own(f.k_pe);
        const q_all_rot = try o.own(try hy4_rope.tailPerRow(o.s, q_all_raw, g.rope, g.theta, positions, 1, .float32));
        for (0..@as(usize, @intCast(t))) |r| {
            const ri: c_int = @intCast(r);
            out[r] = .{
                .q = try o.slice(q_all_rot, 1, ri, ri + 1),
                .c = try o.slice(c_all, 0, ri, ri + 1),
                .k_pe = try o.slice(kpe_all, 0, ri, ri + 1),
                .q_resid = try o.slice(q_resid, 0, ri, ri + 1),
                .q_raw = try o.slice(q_all_raw, 1, ri, ri + 1),
            };
        }
        return out;
    }
    for (0..@as(usize, @intCast(t))) |r| {
        const ri: c_int = @intCast(r);
        const qb_r = try o.contiguous(try o.slice(qb_raw, 0, ri, ri + 1));
        const q_r = try o.transpose(try o.reshape(qb_r, &.{ 1, g.heads, qk }), &.{ 1, 0, 2 });
        const q_rot = try rope(o, q_r, g.rope, g.theta, positions[r]);
        const ckv_r = try o.contiguous(try o.slice(ckv, 0, ri, ri + 1));
        const c_r = try normAs(o, try o.slice(ckv_r, 1, 0, g.latent), null, w.kv_a_norm, g.eps, c_dt);
        const kpe = try o.reshape(try o.slice(ckv_r, 1, g.latent, g.latent + g.rope), &.{ 1, 1, g.rope });
        const kpe_r = try o.reshape(try ropeScaledAs(o, kpe, g.rope, g.theta, positions[r], 1, .bfloat16, .{}), &.{ 1, g.rope });
        const qr_r = try o.contiguous(try o.slice(q_resid, 0, ri, ri + 1));
        out[r] = .{ .q = q_rot, .c = c_r, .k_pe = kpe_r, .q_resid = qr_r, .q_raw = q_r };
    }
    return out;
}

/// The new rows' queries `q` [H, T, qk] over the key rows `c` [N, latent] and `k_pe` [N, rope] under `mask` [T, N]:
/// scores `q·k · qk^-½` with `k = [W_k·c | k_pe]`, a learned sink logit per head beside them in the softmax and dropped
/// after, values `W_v·c`; gated by `σ(W_gate·x)`, then `W_o` and `post_proj_norm`. Absorbed, as llama.cpp runs MLA
/// (the same sums as transformers' per-head expansion): the queries go into the latent through `W_k` and the attended
/// latent comes out through `W_v`, so no row of keys is expanded per head.
pub fn attend(o: *Ops, x: Arr, q: Arr, c: Arr, k_pe: Arr, w: Attn, g: AttnGeometry, mask: Arr, at: ?At) !Arr {
    return attendGated(o, .{ .gate = try linearStored(o, x, w.gate), .whole = true }, q, c, k_pe, w, g, mask, at);
}

// Equal-width requests share launches, never keys. The solo NAX score
// reduces two 256-channel partials before adding the separate RoPE score.
fn draftGroupedScore(o: *Ops, q: Arr, keys: Arr, start: c_int) !Arr {
    const a = try o.slice(q, 2, start, start + 256);
    const b = try o.slice(keys, 2, start, start + 256);
    return o.binary(.mm, a, try o.transpose(b, &.{ 0, 2, 1 }));
}

fn attendDrafterGrouped(o: *Ops, in: SpanIn, pe: Arr, c: Arr, k_pe: Arr, w: Attn, g: AttnGeometry, mask: Arr) !Arr {
    const groups = api.getShape(c)[0];
    const n = api.getShape(c)[1];
    const rows = api.getShape(pe)[0];
    const m = @divExact(rows, groups) * g.heads;
    const q = try o.reshape(in.q_raw.?, &.{ groups, m, g.latent });
    const lo = try draftGroupedScore(o, q, c, 0);
    const hi = try draftGroupedScore(o, q, c, 256);
    const shape = [_]c_int{ rows, g.heads, n };
    const s1 = try o.reshape(try o.binary(.add, lo, hi), &shape);
    const qp = try o.reshape(pe, &.{ groups, m, g.rope });
    const s2 = try o.reshape(try o.binary(.mm, qp, try o.transpose(k_pe, &.{ 0, 2, 1 })), &shape);
    const p = try o.own(try hy4_chain.sinkSoftmaxMask(o.s, s1, s2, mask, w.sinks, scaleOf(g), false));
    const dst = in.dst.?;
    const out = try o.slice(dst.block, 0, dst.row, dst.row + rows);
    try mmInto(try o.reshape(p, &.{ groups, m, n }), c, try o.reshape(out, &.{ groups, m, g.latent }));
    return api.none;
}

/// Drafter-block attention (`hy4_dfly`): runs scores and value sum as single batched GEMMs over the block `[H, T, N]`
/// instead of `T` serial 1-row `mmInto` calls, cutting DFly2 attention from 18+1 to 3+1 launches per layer.
pub fn attendDrafter(o: *Ops, in: SpanIn, q: Arr, c: Arr, k_pe: Arr, w: Attn, g: AttnGeometry, mask: Arr) !Arr {
    if (api.getShape(c).len == 3) return attendDrafterGrouped(o, in, q, c, k_pe, w, g, mask);
    // With a latent destination, q_raw and q are the preabsorbed and rotated
    // query parts in [T,H,D] order. Keep that order through the value GEMM.
    const heads_first = in.dst == null;
    const ab: Absorbed = if (heads_first)
        try absorb(o, q, w, g, in.kv_b32, in.rows_as, in.q_raw)
    else
        .{ .q_lat = in.q_raw.?, .q_pe = q, .w_v = null };
    const t = api.getShape(ab.q_lat)[@intFromBool(heads_first)];
    const n = api.getShape(c)[0];
    const c32 = try o.cast(c, .float32);
    const pe32 = try o.cast(k_pe, .float32);
    const s1 = try o.binary(.mm, ab.q_lat, try o.transpose(c32, &.{ 1, 0 }));
    const s2 = try o.binary(.mm, ab.q_pe, try o.transpose(pe32, &.{ 1, 0 }));
    const p = if (hy4_chain.sinkSoftmaxMaskApplies(o.s, s1, s2, mask, w.sinks, heads_first))
        try o.own(try hy4_chain.sinkSoftmaxMask(o.s, s1, s2, mask, w.sinks, scaleOf(g), heads_first))
    else blk: {
        const bias = if (api.dtype(mask) == .bool_) try additive(o, mask) else mask;
        const scaled = try o.binary(.mul, try o.binary(.add, s1, s2), try o.scalar(scaleOf(g), .float32));
        const logits = try o.binary(.add, scaled, if (heads_first) bias else try o.reshape(bias, &.{ t, 1, n }));
        break :blk try sinkSoftmax(o, logits, w.sinks, g.heads, t, n, heads_first);
    };
    if (in.dst) |dst| {
        try mmInto(p, c32, try o.slice(dst.block, 0, dst.row, dst.row + t));
        return api.none;
    }
    const u_lat = try o.binary(.mm, p, c32);
    return gatedOutWith(o, in.gate, u_lat, ab.w_v, w, g, null, in.whole, in.o_left, in.dst, in.rows_as, in.hold, false);
}

/// What an attention span reads beside its queries and keys: its rows' gate product as stored (`linearStored` of
/// `W_g`, [T, H·v]), and `kv_b` widened to f32 once for every span of a forward (null: the span widens it, or a
/// one-row span reads it as stored).
/// A span's shared inputs; `whole` when it is the chunk's only span, so `attendGated` runs `W_o` and its norm itself.
/// `o_left`: with `whole`, W_o's launch may leave its rows un-normed or its k-split partials for the iHC mix to finish:
/// the span's result is then what it left, and which one lands here.
/// A span's gated rows written in place: the chunk's block `W_o` reads, and the span's first row in it.
/// With `suh`, the block holds `W_o`'s prepared rows (`hy4_chain.gatedPreparedInto`).
pub const GatedDst = types.GatedDst;
/// A sparse layer's indexer inputs made once for the chunk's rows from `r0` (`indexPrepare`): the rotated queries, the
/// head weights and the rotated group keys, sliced per span.
pub const IndexIn = types.IndexIn;
pub const SpanIn = types.SpanIn;

/// What a whole span's W_o left for the iHC mix: its rows normed, its k-split partials (`osplit` a row) for
/// `expandMixNormParts`, or its finished rows for `expandMixNormRows`.
pub const OLeft = types.OLeft;

/// `attend` up to `W_o`: the gated attention [T, H·v] as `W_o` reads it (`linearInput`), or past `W_o` and its norm when
/// `in.whole`.
pub fn attendGated(o: *Ops, in: SpanIn, q: Arr, c: Arr, k_pe: Arr, w: Attn, g: AttnGeometry, mask: Arr, at: ?At) !Arr {
    return attendGatedMask(o, in, q, c, k_pe, w, g, .{ .array = mask }, at);
}

/// `attendGated` for a decode row over a full window of keys (the context past the window): every key visible, the
/// score and value products as steel launches.
pub fn attendGatedFull(o: *Ops, in: SpanIn, q: Arr, c: Arr, k_pe: Arr, w: Attn, g: AttnGeometry, p0: c_int, at: ?At) !Arr {
    return attendGatedMask(o, in, q, c, k_pe, w, g, .{ .causal = .{ .p0 = p0, .window = 0, .steel = true } }, at);
}

/// `attendGated` under the causal mask of rows at `p0..` (and only the `window` keys ending at each when `window` > 0),
/// the mask taken inside the softmax launch where it serves, so no mask array is made.
pub fn attendGatedCausal(o: *Ops, in: SpanIn, q: Arr, c: Arr, k_pe: Arr, w: Attn, g: AttnGeometry, p0: c_int, window: c_int, at: ?At) !Arr {
    return attendGatedMask(o, in, q, c, k_pe, w, g, .{ .causal = .{ .p0 = p0, .window = window } }, at);
}

pub fn attendGatedRing(o: *Ops, in: SpanIn, q: Arr, c: Arr, k_pe: Arr, w: Attn, g: AttnGeometry, p0: c_int, window: c_int, ring_p0: c_int, at: ?At) !Arr {
    return attendGatedMask(o, in, q, c, k_pe, w, g, .{ .causal = .{ .p0 = p0, .window = window, .ring_p0 = ring_p0 } }, at);
}

/// The mask an attention core reads: an additive or boolean array, or the causal mask by positions.
pub const MaskSpec = types.MaskSpec;

fn freshBuf(o: *Ops, shape: []const c_int, dtype: api.Dtype) !Arr {
    const out = try o.slot();
    try api.check(api.engine.freshArray(out, shape, dtype));
    return out.*;
}

fn mmInto(a: Arr, b: Arr, dst: Arr) !void {
    try api.check(api.engine.matmulInto(a, b, dst));
}

fn attendGatedMask(o: *Ops, in: SpanIn, q: Arr, c: Arr, k_pe: Arr, w: Attn, g: AttnGeometry, mask_spec: MaskSpec, at: ?At) !Arr {
    const ab = try absorb(o, q, w, g, in.kv_b32, in.rows_as, in.q_raw); // [H, T, latent], [H, T, rope]
    const u_lat = try causalLatent(o, ab.q_lat, ab.q_pe, c, k_pe, w, g, mask_spec);
    return gatedOut(o, in.gate, u_lat, ab.w_v, w, g, at, in.whole, in.o_left, in.dst, in.rows_as, in.hold);
}

/// Flatten [H,T,K] against shared keys, keeping the tile and split of each [H,K] decode product.
fn sharedProduct(o: *Ops, a: Arr, b: Arr) !Arr {
    const sh = api.getShape(a);
    if (!api.isStream(o.s) or sh[0] < 2 or api.getShape(b)[1] == 1) {
        var rows: [verify_rows_max]Arr = undefined;
        const t: usize = @intCast(sh[1]);
        for (rows[0..t], 0..) |*row, i| {
            const r: c_int = @intCast(i);
            row.* = try o.binary(.mm, try o.slice(a, 1, r, r + 1), b);
        }
        return o.concat(rows[0..t], 1);
    }
    const flat = try o.reshape(a, &.{ sh[0] * sh[1], sh[2] });
    const out = try mmAs(o, flat, b, sh[0]);
    return o.reshape(out, &.{ sh[0], sh[1], api.getShape(b)[1] });
}

fn directRange(o: *Ops, ql: Arr, qp: Arr, c: Arr, pe: Arr, w: Attn, g: AttnGeometry) ?hy4_chain.DirectKeys {
    const t = api.getShape(ql)[1];
    const n = api.getShape(c)[0];
    if (api.dtype(c) != .bfloat16 or api.dtype(ql) != .float32 or api.dtype(qp) != .float32 or
        !directAttnFits(o.s, w, g, n, t, true, 0, 0)) return null;
    const keys: hy4_chain.DirectKeys = .{ .mode = .range, .n = n, .c = c, .pe = pe };
    if (!hy4_chain.steelDirectKeysValid(o.s, keys, g.latent, g.rope, t)) return null;
    return keys;
}

/// Keep the same split-K count across the prefix, including the fused/split transition at K == N.
fn prefixFits(p0: c_int, n: c_int, g: AttnGeometry, sinks: Arr) bool {
    return g.heads >= 2 and p0 >= 1 and n < 4096 and
        (p0 >= @max(g.latent, g.rope) or @divTrunc(p0, 32) == @divTrunc(n - 1, 32)) and
        (n <= g.latent or p0 >= g.latent) and (n <= g.rope or p0 >= g.rope) and
        api.getShape(sinks).len == 1 and api.getShape(sinks)[0] == g.heads and
        (api.dtype(sinks) == .float32 or api.dtype(sinks) == .bfloat16);
}

fn prefixRow(o: *Ops, scores: Arr, row: c_int, end: c_int) !Arr {
    return o.slice(try o.slice(scores, 1, row, row + 1), 2, 0, end);
}

/// Batch the two scores but retain each row's sink lane and value reduction width.
fn prefixLatent(o: *Ops, ql: Arr, qp: Arr, c: Arr, pe: Arr, direct: ?hy4_chain.DirectKeys, w: Attn, g: AttnGeometry) !Arr {
    const t = api.getShape(ql)[1];
    const n = api.getShape(c)[0];
    const c32 = try o.cast(c, .float32);
    const combined = if (direct) |keys|
        try o.transpose(try o.own(try hy4_chain.steelDirectScores(o.s, ql, qp, keys, true)), &.{ 1, 0, 2 })
    else
        null;
    const products: ?hy4_chain.Scores = if (combined == null) .{
        .s1 = try sharedProduct(o, ql, try o.transpose(c32, &.{ 1, 0 })),
        .s2 = try sharedProduct(o, qp, try o.transpose(try o.cast(pe, .float32), &.{ 1, 0 })),
    } else null;
    const u = try freshBuf(o, &.{ t, g.heads, g.latent }, .float32);
    var r: c_int = 0;
    while (r < t) : (r += 1) {
        const end = n - t + r + 1;
        const scores = if (combined) |sum|
            try o.contiguous(try prefixRow(o, sum, r, end))
        else
            try o.binary(.add, try prefixRow(o, products.?.s1, r, end), try prefixRow(o, products.?.s2, r, end));
        const p = try o.own(try hy4_chain.sinkSoftmaxCausalSingle(o.s, scores, w.sinks, scaleOf(g), end - 1, 0, true));
        try mmInto(p, try o.slice(c32, 0, 0, end), try o.reshape(try o.slice(u, 0, r, r + 1), &.{ g.heads, 1, g.latent }));
    }
    return o.transpose(u, &.{ 1, 0, 2 });
}

pub fn causalLatent(o: *Ops, q_lat: Arr, q_pe: Arr, c: Arr, k_pe: Arr, w: Attn, g: AttnGeometry, mask_spec: MaskSpec) !Arr {
    const t = api.getShape(q_lat)[1];
    const n = api.getShape(c)[0];
    const own_stream = api.isStream(o.s);
    const direct = directRange(o, q_lat, q_pe, c, k_pe, w, g);
    if (direct) |keys| {
        // A growing prefix places its sink immediately after the last visible key, separately for each row.
        const eligible = switch (mask_spec) {
            .array => |m| hy4_chain.maskFits(m, t, n),
            .causal => |cm| (cm.ring_p0 == null or (n <= cm.window and cm.ring_p0.? + t <= cm.window)) and
                (!isVerifyBlock(t) or (cm.p0 >= n - 1 and cm.window == 0)),
        };
        if (eligible and (t <= verify_rows_max or hy4_chain.sameDirectPlan(g.heads, t, n, g.latent, g.rope))) {
            const scores = try o.own(try hy4_chain.steelDirectScores(o.s, q_lat, q_pe, keys, true));
            const probs = try o.own(switch (mask_spec) {
                .array => |m| try hy4_chain.sinkSoftmaxMaskSingle(o.s, scores, m, w.sinks, scaleOf(g), false),
                .causal => |cm| try hy4_chain.sinkSoftmaxCausalSingle(o.s, scores, w.sinks, scaleOf(g), cm.p0, cm.window, false),
            });
            return o.own(try hy4_chain.steelDirectValues(o.s, probs, keys, g.latent, true));
        }
    }
    // A verify block's rows each take the one-row shapes of the score and value products: their bytes are the
    // decode step's (MLX's GEMM picks its kernel by the row count).
    return if (isVerifyBlock(t)) blk: {
        const tu: usize = @intCast(t);
        var u_rows: [verify_rows_max]Arr = undefined;
        switch (mask_spec) {
            .causal => |cm| {
                const use_ring = cm.ring_p0 != null and hy4_chain.ringKeysApplies(o.s, c, k_pe, t, cm.p0, cm.window, cm.ring_p0.?);
                const use_ring_steel = use_ring and own_stream and api.dtype(k_pe) == .bfloat16 and
                    api.dtype(q_lat) == .float32 and api.dtype(q_pe) == .float32 and
                    hy4_chain.steelScoresGroupsFits(g.heads, cm.window, g.latent, g.rope);
                if (use_ring_steel) {
                    var work: Ops = .{ .s = o.s };
                    defer work.deinit();
                    const built = try hy4_chain.ringKeysAs(o.s, c, k_pe, t, cm.p0, cm.window, cm.ring_p0.?, .bfloat16);
                    const rc = work.own(built.c) catch |e| {
                        api.free(built.pe);
                        return e;
                    };
                    const rpe = try work.own(built.pe);
                    const ql4 = try work.reshape(try work.contiguous(try work.transpose(q_lat, &.{ 1, 0, 2 })), &.{ t, g.heads, 1, g.latent });
                    const qp4 = try work.reshape(try work.contiguous(try work.transpose(q_pe, &.{ 1, 0, 2 })), &.{ t, g.heads, 1, g.rope });
                    const sc = try hy4_chain.steelScoresGroups(o.s, t, ql4, qp4, rc, rpe);
                    const s1 = work.own(sc.s1) catch |e| {
                        api.free(sc.s2);
                        return e;
                    };
                    const s2 = try work.own(sc.s2);
                    const p = if (hy4_chain.sinkSoftmaxCausalApplies(o.s, s1, s2, w.sinks, false))
                        try work.own(try hy4_chain.sinkSoftmaxCausal(o.s, s1, s2, w.sinks, scaleOf(g), cm.window - 1, 0, false))
                    else
                        try sinkSoftmax(&work, try work.binary(.add, try work.binary(.mul, try work.binary(.add, s1, s2), try work.scalar(scaleOf(g), .float32)), try causalMask(&work, 1, cm.window, cm.window - 1, 0)), w.sinks, g.heads, t, cm.window, false);
                    const u = if (hy4_chain.steelValuesGroupsFits(g.heads, cm.window, g.latent))
                        try work.own(try hy4_chain.steelValuesGroups(o.s, t, try work.reshape(p, &.{ t, g.heads, 1, cm.window }), rc))
                    else
                        try mmGrouped(&work, p, rc, false);
                    const u_out = try o.own(try work.result(u));
                    break :blk try o.transpose(u_out, &.{ 1, 0, 2 });
                }
                const ring = if (use_ring) rk: {
                    const built = try hy4_chain.ringKeys(o.s, c, k_pe, t, cm.p0, cm.window, cm.ring_p0.?);
                    const rc = o.own(built.c) catch |e| {
                        api.free(built.pe);
                        return e;
                    };
                    break :rk .{ .c = rc, .pe = try o.own(built.pe) };
                } else null;
                if (!use_ring and own_stream and api.streamIsGpu(o.s) and cm.p0 + t == n and
                    (cm.window == 0 or (n <= cm.window and (cm.ring_p0 orelse cm.p0) + t <= cm.window)) and
                    prefixFits(cm.p0, n, g, w.sinks))
                    break :blk try prefixLatent(o, q_lat, q_pe, c, k_pe, direct, w, g);
                const c32 = if (use_ring) undefined else try o.cast(c, .float32);
                const pe32 = if (use_ring) undefined else try o.cast(k_pe, .float32);
                const u_buf: ?Arr = if (own_stream) try freshBuf(o, &.{ t, g.heads, g.latent }, .float32) else null;
                for (0..tu) |r| {
                    const ri: c_int = @intCast(r);
                    var c_r: Arr = undefined;
                    var pe_r: Arr = undefined;
                    var nr: c_int = undefined;
                    var p0_r: c_int = undefined;
                    if (ring) |rk| {
                        c_r = try o.reshape(try o.slice(rk.c, 0, ri, ri + 1), &.{ cm.window, g.latent });
                        pe_r = try o.reshape(try o.slice(rk.pe, 0, ri, ri + 1), &.{ cm.window, g.rope });
                        nr = cm.window;
                        p0_r = cm.window - 1;
                    } else {
                        const hi = @min(n, cm.p0 + ri + 1);
                        const lo: c_int = if (cm.window > 0) @max(0, cm.p0 + ri + 1 - cm.window) else 0;
                        c_r = try o.slice(c32, 0, lo, hi);
                        pe_r = try o.slice(pe32, 0, lo, hi);
                        if (cm.ring_p0) |rp0| if (cm.window > 0 and rp0 + ri + 1 > cm.window) {
                            const slot = @mod(rp0 + ri + 1 - cm.window, cm.window);
                            if (slot != 0) {
                                const cut = cm.window - slot;
                                c_r = try o.concat(&.{ try o.slice(c_r, 0, cut, cm.window), try o.slice(c_r, 0, 0, cut) }, 0);
                                pe_r = try o.concat(&.{ try o.slice(pe_r, 0, cut, cm.window), try o.slice(pe_r, 0, 0, cut) }, 0);
                            }
                        };
                        nr = hi - lo;
                        p0_r = if (cm.window > 0) nr - 1 else cm.p0 + ri;
                    }
                    const s1_r = try o.binary(.mm, try o.slice(q_lat, 1, ri, ri + 1), try o.transpose(c_r, &.{ 1, 0 }));
                    const s2_r = try o.binary(.mm, try o.slice(q_pe, 1, ri, ri + 1), try o.transpose(pe_r, &.{ 1, 0 }));
                    const p_r = if (hy4_chain.sinkSoftmaxCausalApplies(o.s, s1_r, s2_r, w.sinks, true))
                        try o.own(try hy4_chain.sinkSoftmaxCausal(o.s, s1_r, s2_r, w.sinks, scaleOf(g), p0_r, 0, true))
                    else
                        try sinkSoftmax(o, try o.binary(.add, try o.binary(.mul, try o.binary(.add, s1_r, s2_r), try o.scalar(scaleOf(g), .float32)), try causalMask(o, 1, nr, p0_r, 0)), w.sinks, g.heads, 1, nr, true);
                    if (u_buf) |ub| {
                        try mmInto(p_r, c_r, try o.reshape(try o.slice(ub, 0, ri, ri + 1), &.{ g.heads, 1, g.latent }));
                    } else {
                        u_rows[r] = try o.binary(.mm, p_r, c_r);
                    }
                }
                if (u_buf) |ub| break :blk try o.transpose(ub, &.{ 1, 0, 2 });
                break :blk try o.concat(u_rows[0..tu], 1);
            },
            .array => |m| {
                const c32 = try o.cast(c, .float32);
                const pe32 = try o.cast(k_pe, .float32);
                const c32_t = try o.transpose(c32, &.{ 1, 0 });
                const pe32_t = try o.transpose(pe32, &.{ 1, 0 });
                const s1 = try sharedProduct(o, q_lat, c32_t);
                const s2 = try sharedProduct(o, q_pe, pe32_t);
                const p = if (hy4_chain.sinkSoftmaxMaskApplies(o.s, s1, s2, m, w.sinks, true))
                    try o.own(try hy4_chain.sinkSoftmaxMask(o.s, s1, s2, m, w.sinks, scaleOf(g), true))
                else inner: {
                    const mask = if (own_stream and api.getShape(m).len == 3) try o.transpose(m, &.{ 1, 0, 2 }) else m;
                    break :inner try sinkSoftmax(o, try o.binary(.add, try o.binary(.mul, try o.binary(.add, s1, s2), try o.scalar(scaleOf(g), .float32)), mask), w.sinks, g.heads, t, n, true);
                };
                break :blk try sharedProduct(o, p, c32);
            },
        }
    } else blk: {
        const c32 = try o.cast(c, .float32);
        const steel = t == 1 and hy4_chain.steelScoresApplies(o.s, q_lat, q_pe, c32, k_pe);
        var s1: Arr = undefined;
        var s2: Arr = undefined;
        if (steel) {
            const sc = try hy4_chain.steelScores(o.s, q_lat, q_pe, c32, k_pe);
            try ownAll(o, &.{ sc.s1, sc.s2 });
            s1 = sc.s1;
            s2 = sc.s2;
        } else {
            const pe32 = try o.cast(k_pe, .float32);
            s1 = try o.binary(.mm, q_lat, try o.transpose(c32, &.{ 1, 0 }));
            s2 = try o.binary(.mm, q_pe, try o.transpose(pe32, &.{ 1, 0 }));
        }
        const p = switch (mask_spec) {
            .causal => |cm| if (hy4_chain.sinkSoftmaxCausalApplies(o.s, s1, s2, w.sinks, true))
                try o.own(try hy4_chain.sinkSoftmaxCausal(o.s, s1, s2, w.sinks, scaleOf(g), cm.p0, cm.window, true))
            else
                try sinkSoftmax(o, try o.binary(.add, try o.binary(.mul, try o.binary(.add, s1, s2), try o.scalar(scaleOf(g), .float32)), try causalMask(o, t, n, cm.p0, cm.window)), w.sinks, g.heads, t, n, true),
            .array => |m| if (hy4_chain.sinkSoftmaxMaskApplies(o.s, s1, s2, m, w.sinks, true))
                try o.own(try hy4_chain.sinkSoftmaxMask(o.s, s1, s2, m, w.sinks, scaleOf(g), true))
            else
                try sinkSoftmax(o, try o.binary(.add, try o.binary(.mul, try o.binary(.add, s1, s2), try o.scalar(scaleOf(g), .float32)), m), w.sinks, g.heads, t, n, true),
        };
        if (steel and hy4_chain.steelValuesApplies(o.s, p, c32)) break :blk try o.own(try hy4_chain.steelValues(o.s, p, c32));
        break :blk try o.binary(.mm, p, c32);
    };
}

/// `attendGated` over each row's own key rows: `c_g` [T·S, latent] and `pe_g` [T·S, rope], row-major by query row, and
/// `keep` [T, S] (whether each is one the row reads). A sparse layer past its selection threshold reads its recalled
/// groups' rows this way, so a row's cost does not grow with the context.
pub fn attendRowsGated(o: *Ops, in: SpanIn, q: Arr, c_g_flat: Arr, pe_g_flat: Arr, keep: Arr, w: Attn, g: AttnGeometry, at: ?At) !Arr {
    const ab = try absorb(o, q, w, g, in.kv_b32, in.rows_as, in.q_raw);
    const u_lat = try rowsLatent(o, ab.q_lat, ab.q_pe, c_g_flat, pe_g_flat, keep, w, g);
    return gatedOut(o, in.gate, u_lat, ab.w_v, w, g, at, in.whole, in.o_left, in.dst, in.rows_as, in.hold);
}

pub fn attendStraddleGated(o: *Ops, in: SpanIn, q: Arr, cut: c_int, c: Arr, k_pe: Arr, p0: c_int, c_g_flat: Arr, pe_g_flat: Arr, keep: Arr, w: Attn, g: AttnGeometry, at: ?At) !Arr {
    const t = api.getShape(q)[1];
    const ab = try absorb(o, q, w, g, in.kv_b32, in.rows_as, in.q_raw);
    const u_d = try causalLatent(o, try o.slice(ab.q_lat, 1, 0, cut), try o.slice(ab.q_pe, 1, 0, cut), c, k_pe, w, g, .{ .causal = .{ .p0 = p0, .window = 0 } });
    const u_g = try rowsLatent(o, try o.slice(ab.q_lat, 1, cut, t), try o.slice(ab.q_pe, 1, cut, t), c_g_flat, pe_g_flat, keep, w, g);
    return gatedOut(o, in.gate, try o.concat(&.{ u_d, u_g }, 1), ab.w_v, w, g, at, in.whole, in.o_left, in.dst, in.rows_as, in.hold);
}

pub fn rowsLatent(o: *Ops, q_lat_h: Arr, q_pe_h: Arr, c_g_flat: Arr, pe_g_flat: Arr, keep: Arr, w: Attn, g: AttnGeometry) !Arr {
    const t = api.getShape(q_lat_h)[1];
    const sel = selectedWidth(keep);
    if (isVerifyBlock(t) and api.isStream(o.s) and
        api.dtype(pe_g_flat) == .bfloat16 and
        api.dtype(q_lat_h) == .float32 and api.dtype(q_pe_h) == .float32 and
        hy4_chain.steelScoresGroupsFits(g.heads, sel, g.latent, g.rope) and
        hy4_chain.steelValuesGroupsFits(g.heads, sel, g.latent))
    {
        var work: Ops = .{ .s = o.s };
        defer work.deinit();
        const c_g = try work.reshape(try work.cast(c_g_flat, .float32), &.{ t, sel, g.latent });
        const pe_g_bf = try work.reshape(pe_g_flat, &.{ t, sel, g.rope });
        const ql4 = try work.reshape(try work.contiguous(try work.transpose(q_lat_h, &.{ 1, 0, 2 })), &.{ t, g.heads, 1, g.latent });
        const qp4 = try work.reshape(try work.contiguous(try work.transpose(q_pe_h, &.{ 1, 0, 2 })), &.{ t, g.heads, 1, g.rope });
        const sc = try hy4_chain.steelScoresGroups(o.s, t, ql4, qp4, c_g, pe_g_bf);
        const s1 = work.own(sc.s1) catch |e| {
            api.free(sc.s2);
            return e;
        };
        const s2 = try work.own(sc.s2);
        const p = if (hy4_chain.sinkSoftmaxMaskApplies(o.s, s1, s2, keep, w.sinks, false))
            try work.own(try hy4_chain.sinkSoftmaxMask(o.s, s1, s2, keep, w.sinks, scaleOf(g), false))
        else inner: {
            const scores = try work.binary(.add, s1, s2);
            const mask = try work.reshape(try additive(&work, keep), &.{ t, 1, sel });
            break :inner try sinkSoftmax(&work, try work.binary(.add, try work.binary(.mul, scores, try work.scalar(scaleOf(g), .float32)), mask), w.sinks, g.heads, t, sel, false);
        };
        const u = try work.own(try hy4_chain.steelValuesGroups(o.s, t, try work.reshape(p, &.{ t, g.heads, 1, sel }), c_g));
        const u_out = try o.own(try work.result(u));
        return o.transpose(u_out, &.{ 1, 0, 2 });
    }
    const c_g = try o.reshape(try o.cast(c_g_flat, .float32), &.{ t, sel, g.latent }); // [T, S, latent]
    const pe_g_bf = try o.reshape(pe_g_flat, &.{ t, sel, g.rope });
    const q_lat = try o.transpose(q_lat_h, &.{ 1, 0, 2 }); // [T, H, latent]
    const q_pe = try o.transpose(q_pe_h, &.{ 1, 0, 2 });
    const steel = t == 1 and hy4_chain.steelScoresApplies(o.s, q_lat, q_pe, c_g, pe_g_bf);
    const pe_g = if (steel) pe_g_bf else try o.reshape(try o.cast(pe_g_flat, .float32), &.{ t, sel, g.rope });
    const c_g_t = try o.transpose(c_g, &.{ 0, 2, 1 });
    const pe_g_t = try o.transpose(pe_g, &.{ 0, 2, 1 });
    // A verify block's rows each take the one-row shapes of the score and value products: their bytes are the
    // decode step's (MLX's GEMM picks its kernel by the row count).
    return if (isVerifyBlock(t)) blk: {
        const tu: usize = @intCast(t);
        const own_stream = api.isStream(o.s);
        var s1: Arr = undefined;
        var s2: Arr = undefined;
        if (own_stream) {
            s1 = try mmGrouped(o, try o.contiguous(q_lat), try o.contiguous(c_g), true);
            s2 = try mmGrouped(o, try o.contiguous(q_pe), try o.contiguous(pe_g), true);
        } else {
            var s1_rows: [verify_rows_max]Arr = undefined;
            var s2_rows: [verify_rows_max]Arr = undefined;
            for (0..tu) |r| {
                const ri: c_int = @intCast(r);
                s1_rows[r] = try o.binary(.mm, try o.slice(q_lat, 0, ri, ri + 1), try o.slice(c_g_t, 0, ri, ri + 1));
                s2_rows[r] = try o.binary(.mm, try o.slice(q_pe, 0, ri, ri + 1), try o.slice(pe_g_t, 0, ri, ri + 1));
            }
            s1 = try o.concat(s1_rows[0..tu], 0);
            s2 = try o.concat(s2_rows[0..tu], 0);
        }
        const p = if (hy4_chain.sinkSoftmaxMaskApplies(o.s, s1, s2, keep, w.sinks, false))
            try o.own(try hy4_chain.sinkSoftmaxMask(o.s, s1, s2, keep, w.sinks, scaleOf(g), false))
        else inner: {
            const scores = try o.binary(.add, s1, s2);
            const mask = try o.reshape(try additive(o, keep), &.{ t, 1, sel });
            break :inner try sinkSoftmax(o, try o.binary(.add, try o.binary(.mul, scores, try o.scalar(scaleOf(g), .float32)), mask), w.sinks, g.heads, t, sel, false);
        };
        if (own_stream) {
            const u = try mmGrouped(o, try o.contiguous(p), try o.contiguous(c_g), false);
            break :blk try o.transpose(u, &.{ 1, 0, 2 });
        }
        var u_rows: [verify_rows_max]Arr = undefined;
        for (0..tu) |r| {
            const ri: c_int = @intCast(r);
            u_rows[r] = try o.binary(.mm, try o.slice(p, 0, ri, ri + 1), try o.slice(c_g, 0, ri, ri + 1));
        }
        break :blk try o.transpose(try o.concat(u_rows[0..tu], 0), &.{ 1, 0, 2 });
    } else blk: {
        var s1: Arr = undefined;
        var s2: Arr = undefined;
        if (steel) {
            const sc = try hy4_chain.steelScores(o.s, q_lat, q_pe, c_g, pe_g_bf);
            try ownAll(o, &.{ sc.s1, sc.s2 });
            s1 = sc.s1;
            s2 = sc.s2;
        } else {
            s1 = try o.binary(.mm, q_lat, c_g_t);
            s2 = try o.binary(.mm, q_pe, pe_g_t);
        }
        const p = if (hy4_chain.sinkSoftmaxMaskApplies(o.s, s1, s2, keep, w.sinks, false))
            try o.own(try hy4_chain.sinkSoftmaxMask(o.s, s1, s2, keep, w.sinks, scaleOf(g), false))
        else inner: {
            const scores = try o.binary(.add, s1, s2);
            const mask = try o.reshape(try additive(o, keep), &.{ t, 1, sel });
            break :inner try sinkSoftmax(o, try o.binary(.add, try o.binary(.mul, scores, try o.scalar(scaleOf(g), .float32)), mask), w.sinks, g.heads, t, sel, false);
        };
        if (steel and hy4_chain.steelValuesApplies(o.s, p, c_g)) break :blk try o.transpose(try o.own(try hy4_chain.steelValues(o.s, p, c_g)), &.{ 1, 0, 2 });
        break :blk try o.transpose(try o.binary(.mm, p, c_g), &.{ 1, 0, 2 });
    };
}

fn mmGrouped(o: *Ops, a: Arr, b: Arr, transposed_b: bool) !Arr {
    var res = api.none;
    errdefer api.free(res);
    try api.check(api.engine.matmulGrouped(&res, try o.contiguous(a), try o.contiguous(b), transposed_b));
    return o.own(res);
}

// The stacks keep their per-row reshapes on a scratch `Ops`, so `o` is asked one array per stack, not three per row.
fn stackRows(gpa: std.mem.Allocator, o: *Ops, rows: []const Arr) !Arr {
    var scratch: Ops = .{ .s = o.s };
    defer scratch.deinit();
    const parts = try gpa.alloc(Arr, rows.len);
    defer gpa.free(parts);
    for (rows, 0..) |r, i| {
        const sh = api.getShape(r);
        const shape: [3]c_int = if (sh.len == 2) .{ 1, sh[0], sh[1] } else .{ 1, sh[0], sh[2] };
        parts[i] = try scratch.reshape(try scratch.contiguous(r), &shape);
    }
    return o.own(try Ops.share(try scratch.concat(parts, 0)));
}

/// Whether a joined decode tick runs its sliding layers' attention as one grouped chain over every row
/// (`attendJoinedGated`) rather than each row's own: read only by a test build, the bytes are the same either way.
/// Grouped chains run (`attendJoinedGated` calls): counted and read only by a test build.
pub var grouped_chains_for_test: u64 = 0;

/// Grouped sliding-layer attention core over `n` full rings: takes pre-absorbed `q_lat_rows` `[N, H, latent]` f32 and
/// `q_pe_rows` `[N, H, rope]` f32, returns attended latents `[N, H, latent]` f32. On the release geometry (steel), this
/// runs in 3 launches (`steelScoresGroups` + `sinkSoftmaxCausal(heads_first=false)` + `steelValuesGroups`) with zero
/// per-row slices or copies of scores/probabilities. All internal temporaries are freed before returning.
/// Runs batched sliding-window attention across `total` rows (1..16 across concurrent slots/groups) given pre-stacked
/// `[total, W, latent]` f32 keys `c_l` and `[total, W, rope]` bf16 keys `pe_l` in 3 launches (`steelScoresGroups` +
/// `sinkSoftmaxCausal(heads_first=false)` + `steelValuesGroups`).
pub fn attendJoinedLatentStacked(o: *Ops, q_lat_rows: Arr, q_pe_rows: Arr, c_l: Arr, pe_l: Arr, w: Attn, g: AttnGeometry) !Arr {
    const exact = api.engine.exactF32();
    defer exact.end();
    if (@import("builtin").is_test) grouped_chains_for_test += 1;
    const n_i = api.getShape(c_l)[0];
    const keys = api.getShape(c_l)[1];
    if (n_i < 2) return error.Hy4JoinedWidth;
    var work: Ops = .{ .s = o.s };
    defer work.deinit();
    const ql4 = try work.reshape(q_lat_rows, &.{ n_i, g.heads, 1, g.latent });
    const qp4 = try work.reshape(q_pe_rows, &.{ n_i, g.heads, 1, g.rope });
    if (hy4_chain.steelScoresGroupsApplies(o.s, n_i, ql4, qp4, c_l, pe_l)) {
        const sc = try hy4_chain.steelScoresGroups(o.s, n_i, ql4, qp4, c_l, pe_l);
        try ownAll(&work, &.{ sc.s1, sc.s2 });
        const p = if (hy4_chain.sinkSoftmaxCausalApplies(o.s, sc.s1, sc.s2, w.sinks, false))
            try work.own(try hy4_chain.sinkSoftmaxCausal(o.s, sc.s1, sc.s2, w.sinks, scaleOf(g), keys - 1, 0, false))
        else
            try sinkSoftmax(&work, try work.binary(.add, try work.binary(.mul, try work.binary(.add, sc.s1, sc.s2), try work.scalar(scaleOf(g), .float32)), try causalMask(&work, 1, keys, keys - 1, 0)), w.sinks, g.heads, n_i, keys, false);
        const p4 = try work.reshape(p, &.{ n_i, g.heads, 1, keys });
        const u = if (hy4_chain.steelValuesGroupsApplies(o.s, n_i, p4, c_l))
            try work.own(try hy4_chain.steelValuesGroups(o.s, n_i, p4, c_l))
        else
            try mmGrouped(&work, p, c_l, false);
        return o.own(try work.result(u));
    }
    const c32 = try work.cast(c_l, .float32);
    const s1 = try mmGrouped(&work, try work.cast(q_lat_rows, .float32), c32, true);
    const s2 = try mmGrouped(&work, try work.cast(q_pe_rows, .float32), try work.cast(pe_l, .float32), true);
    const p = if (hy4_chain.sinkSoftmaxCausalApplies(o.s, s1, s2, w.sinks, false))
        try work.own(try hy4_chain.sinkSoftmaxCausal(o.s, s1, s2, w.sinks, scaleOf(g), keys - 1, 0, false))
    else
        try sinkSoftmax(&work, try work.binary(.add, try work.binary(.mul, try work.binary(.add, s1, s2), try work.scalar(scaleOf(g), .float32)), try causalMask(&work, 1, keys, keys - 1, 0)), w.sinks, g.heads, n_i, keys, false);
    const u = try mmGrouped(&work, p, c32, false);
    return o.own(try work.result(u));
}

pub fn attendJoinedLatent(gpa: std.mem.Allocator, o: *Ops, q_lat_rows: Arr, q_pe_rows: Arr, cs: []const Arr, pes: []const Arr, w: Attn, g: AttnGeometry) !Arr {
    const n = cs.len;
    if (n < 2 or pes.len != n) return error.Hy4JoinedWidth;
    const keys: c_int = api.getShape(cs[0])[0];
    for (0..n) |i| {
        if (api.getShape(cs[i])[0] != keys or api.getShape(pes[i])[0] != keys) return error.Hy4JoinedWidth;
    }
    var work: Ops = .{ .s = o.s };
    defer work.deinit();
    const c_l = try stackRows(gpa, &work, cs);
    const pe_l = try stackRows(gpa, &work, pes);
    return o.own(try work.result(try attendJoinedLatentStacked(&work, q_lat_rows, q_pe_rows, c_l, pe_l, w, g)));
}

pub fn attendJoinedGated(gpa: std.mem.Allocator, o: *Ops, out: []Arr, qs: []const Arr, q_raws: []const ?Arr, gates: []const Arr, cs: []const Arr, pes: []const Arr, w: Attn, g: AttnGeometry) !void {
    const exact = api.engine.exactF32();
    defer exact.end();
    const n = qs.len;
    if (n < 2 or out.len != n or q_raws.len != n or gates.len != n or cs.len != n or pes.len != n) return error.Hy4JoinedWidth;
    const keys: c_int = api.getShape(cs[0])[0];
    for (0..n) |i| {
        if (api.getShape(cs[i])[0] != keys or api.getShape(pes[i])[0] != keys) return error.Hy4JoinedWidth;
        if (api.getShape(qs[i])[1] != 1) return error.Hy4JoinedWidth;
    }
    var work: Ops = .{ .s = o.s };
    defer work.deinit();
    var q_lat_rows: Arr = undefined;
    var q_pe_rows: Arr = undefined;
    const n_i: c_int = @intCast(n);
    if (hy4_absorb.appliesJoined(o.s, w.kv_b, absorbGeometry(g), n_i)) {
        const raw_parts = try gpa.alloc(Arr, n);
        defer gpa.free(raw_parts);
        const pe_parts = try gpa.alloc(Arr, n);
        defer gpa.free(pe_parts);
        for (0..n) |j| {
            const q32 = try work.cast(qs[j], .float32);
            raw_parts[j] = if (q_raws[j]) |r| try work.cast(r, .float32) else q32;
            pe_parts[j] = try work.transpose(try work.slice(q32, 2, g.nope, g.nope + g.rope), &.{ 1, 0, 2 });
        }
        const q_raw_all = try work.concat(raw_parts, 1);
        q_lat_rows = try work.own(try hy4_absorb.queryLatentRows(o.s, q_raw_all, w.kv_b, absorbGeometry(g)));
        q_pe_rows = try work.concat(pe_parts, 0);
    } else {
        const lat_parts = try gpa.alloc(Arr, n);
        defer gpa.free(lat_parts);
        const pe_parts = try gpa.alloc(Arr, n);
        defer gpa.free(pe_parts);
        for (0..n) |j| {
            const ab = try absorb(&work, qs[j], w, g, null, null, q_raws[j]);
            lat_parts[j] = try work.reshape(try work.contiguous(ab.q_lat), &.{ 1, g.heads, g.latent });
            pe_parts[j] = try work.reshape(try work.contiguous(ab.q_pe), &.{ 1, g.heads, g.rope });
        }
        q_lat_rows = try work.concat(lat_parts, 0);
        q_pe_rows = try work.concat(pe_parts, 0);
    }
    const u = try attendJoinedLatent(gpa, &work, q_lat_rows, q_pe_rows, cs, pes, w, g);
    const gate_all = try work.concat(gates, 0);
    const u_h = try work.transpose(u, &.{ 1, 0, 2 });
    if (hy4_absorb.valueOutGatedJoinedApplies(o.s, u_h, w.kv_b, absorbGeometry(g), gate_all)) {
        const gated_all = try work.own(try hy4_absorb.valueOutGated(o.s, u_h, w.kv_b, absorbGeometry(g), gate_all));
        for (0..n) |j| {
            const ji: c_int = @intCast(j);
            try api.set(&out[j], try work.contiguous(try work.slice(gated_all, 0, ji, ji + 1)));
        }
        return;
    }
    const uv_all = try valueOutChecked(&work, u_h, w, g);
    for (0..n) |j| {
        const ji: c_int = @intCast(j);
        const uv = try work.slice(uv_all, 1, ji, ji + 1);
        const gated_row = if (hy4_chain.gatedApplies(o.s, uv, gates[j]))
            try work.own(try hy4_chain.gated(o.s, uv, gates[j]))
        else blk: {
            const gate = try work.unary(.sigmoid, try work.transpose(try work.reshape(try work.cast(gates[j], .float32), &.{ 1, g.heads, g.v }), &.{ 1, 0, 2 }));
            break :blk try work.reshape(try work.transpose(try work.binary(.mul, uv, gate), &.{ 1, 0, 2 }), &.{ 1, g.heads * g.v });
        };
        try api.set(&out[j], try work.contiguous(gated_row));
    }
}

/// Whether a GPU stream runs a wide span's attention core (scores, sink softmax, value sum) as one launch on the matrix
/// units (`hy4_attn`) rather than as the op chain. A test seam: the two agree to f32 rounding, not byte for byte.
pub var core_kernel_on = true;

/// True when Hy4.1-Flash horizontal decode fronts (`sushi_hy4_gemv_horiz`, `sushi_hy4_row_horiz_wide`) are enabled.
pub fn horizFrontOn() bool {
    return hy4_row.horizFrontOn();
}

/// Maximum row count served by the direct BF16 / inline-KV8 steel decode & verify attention path.
pub const direct_rows_max: c_int = hy4_absorb.joined_max_rows;

/// Whether the direct BF16 / inline-KV8 steel attention kernels serve `rows` rows of layer `g` over `n` keys per row
/// at KV config `kv_off` / `(kv_bits, kv_group_size)`.
pub fn directAttnFits(s: api.Stream, w: Attn, g: AttnGeometry, n: c_int, rows: c_int, kv_off: bool, kv_bits: u8, kv_group_size: u32) bool {
    if (!api.streamIsGpu(s) or !api.isStream(s)) return false;
    if (rows < 1 or rows > direct_rows_max or n >= 4096) return false;
    if (!kv_off and (kv_bits != 8 or kv_group_size != 16)) return false;
    const sdt = api.dtype(w.sinks);
    if ((sdt != .float32 and sdt != .bfloat16) or api.getShape(w.sinks).len != 1 or api.getShape(w.sinks)[0] != g.heads) return false;
    return hy4_chain.steelDirectFits(g.heads, n, g.latent, g.rope);
}

const joined_msl = @import("hy4_joined_msl.zig");
var solo_kernels: [2]?api.Kernel = @splat(null);

fn soloKernel(comptime ring: bool) !api.Kernel {
    const slot = &solo_kernels[@intFromBool(ring)];
    const names = comptime joined_msl.inputs(ring, true);
    if (slot.* == null) slot.* = try api.createKernel(joined_msl.name(ring, true), names, &.{"out"}, comptime joined_msl.source(ring, true), "", true, false);
    return slot.*.?;
}

/// One slot, row-major queries, head-major output. A committed ring is a wrapped dense prefix
/// in the sparse kernel. Verify reads the old ring and the uncommitted suffix separately.
fn singleLatent(o: *Ops, ql: Arr, qp: Arr, keys: hy4_chain.DirectKeys, keep: ?Arr, sinks: Arr) !Arr {
    const shape = api.getShape(ql);
    const t = shape[0];
    const heads = shape[1];
    const p0 = keys.n - t;
    const ring = keys.window != 0 and t > 1;
    const cut = if (keys.rows) |r| t - api.getShape(r)[0] else t;
    const width = if (keys.rows) |r| selectedWidth(r) else 0;
    var meta: joined_msl.Meta = .{ .offset = 0, .total = t };
    for (meta.rows[0..@intCast(t)], 0..) |*row, j| {
        row.* = if (ring)
            joined_msl.Row.window(0, 0, p0, @intCast(j), keys.window)
        else if (keys.window != 0)
            joined_msl.Row.committed(0, p0, keys.window)
        else
            joined_msl.Row.sparse(0, p0, @intCast(j), cut, width, 0);
    }
    var ins: [30]Arr = undefined;
    ins[0] = ql;
    ins[1] = try o.own(try api.newData(&meta, &.{joined_msl.Meta.words(t)}, .int32));
    ins[2] = sinks;
    ins[3] = qp;
    var at: usize = 6;
    if (ring) {
        ins[4] = keys.c_fresh.?;
        ins[5] = keys.scales_fresh.?;
        ins[6] = keys.pe_fresh.?;
        at = 7;
    } else if (keys.rows) |rows| {
        const flat = [_]c_int{(t - cut) * width};
        ins[4] = try o.contiguous(try o.reshape(rows, &flat));
        ins[5] = try o.contiguous(try o.reshape(keep.?, &flat));
    } else {
        const empty: u32 = 0;
        ins[4] = try o.own(try api.newData(&empty, &.{1}, .uint32));
        ins[5] = try o.own(try api.newData(&empty, &.{1}, .bool_));
    }
    // Bind the same planes to unused slots, as in a partial joined wave.
    for (0..if (ring) joined_msl.ring_wave else joined_msl.wave) |_| {
        ins[at] = keys.c;
        ins[at + 1] = keys.pe;
        ins[at + 2] = keys.scales.?;
        at += 3;
    }
    var cfg: api.KernelConfig = .{ .grid = .{ heads * 256, t, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(&.{ heads, t, 512 }, .float32);
    try cfg.addTemplate("H", .{ .int = heads });
    if (ring) try cfg.addTemplate("W", .{ .int = keys.window });
    const kernel = if (ring) try soloKernel(true) else try soloKernel(false);
    return o.own(try api.launch1(kernel, ins[0..at], &cfg));
}

/// A logical range (p0_mod = -1) ends at the absolute position n. Physical ranges keep the steel chain.
pub fn attendDirectGated(o: *Ops, in: SpanIn, q: Arr, keys: hy4_chain.DirectKeys, keep_mask: ?Arr, w: Attn, g: AttnGeometry, at: ?At) !Arr {
    const split = in.q_raw != null and api.getShape(q)[2] == g.rope;
    if (keys.mode == .range and keys.p0_mod == -1) {
        const q32 = if (split) q else try o.contiguous(try o.cast(q, .float32));
        const ql = try absorbQueryRows(o, in.q_raw orelse q32, w, g);
        const qp = if (split) q else try o.contiguous(try o.transpose(try o.slice(q32, 2, g.nope, g.nope + g.rope), &.{ 1, 0, 2 }));
        const u = try singleLatent(o, ql, qp, keys, keep_mask, w.sinks);
        return gatedOut(o, in.gate, u, null, w, g, at, in.whole, in.o_left, in.dst, in.rows_as, in.hold);
    }
    var s: Arr = undefined;
    var w_v: ?Arr = null;
    if (split) {
        // Split KV8 queries already hold row-major rotated `q` [T, H, rope] and unrotated `q_raw` [H, T, qk].
        const ql = try absorbQueryRows(o, in.q_raw.?, w, g);
        s = try o.own(try hy4_chain.steelDirectScores(o.s, ql, q, keys, false));
    } else {
        const ab = try absorbWith(o, q, w, g, in.kv_b32, in.rows_as, in.q_raw, true, false);
        s = try o.own(try hy4_chain.steelDirectScores(o.s, ab.q_lat, ab.q_pe, keys, true));
        w_v = ab.w_v;
    }
    const p = if (keep_mask) |km|
        try o.own(try hy4_chain.sinkSoftmaxMaskSingle(o.s, s, km, w.sinks, scaleOf(g), false))
    else
        try o.own(try hy4_chain.sinkSoftmaxCausalSingle(o.s, s, w.sinks, scaleOf(g), keys.n - 1, 0, false));
    const u_lat = try o.own(try hy4_chain.steelDirectValues(o.s, p, keys, g.latent, true));
    return gatedOut(o, in.gate, u_lat, w_v, w, g, at, in.whole, in.o_left, in.dst, in.rows_as, in.hold);
}

/// Whether `hy4_attn` serves a span of `rows` rows of a layer with `w` and `g`: a wide span only, so a decode row and a
/// verify block (2..8 rows) never reach it and keep the chain's bytes.
pub fn coreServes(s: api.Stream, w: Attn, g: AttnGeometry, rows: c_int) bool {
    return core_kernel_on and rows > verify_rows_max and hy4_attn.fits(s, g.heads, g.latent, g.rope, w.sinks);
}

/// Where a wide span's keys are, as `hy4_attn` reads them: rows over a range of key rows, rows over their own picks of
/// the layer's rows, or a span that straddles the selection threshold: its first `cut` rows over a range, the rest over
/// their picks.
pub const CoreKeys = types.CoreKeys;

/// Row `i` of the span (position `p0 + i` among `keys`) reads `keys` from `max(0, pos - window + 1)` to `pos`, or from
/// the first when `window` is 0.
pub const CoreRange = types.CoreRange;

/// Row `i` reads `keys` at `rows[i, :]` where `keep[i, :]` (`recalledRows`' rows and keep mask).
pub const CorePicks = types.CorePicks;

/// Whether the FP32 `simdgroup_float8x8` wide-span absorb kernels serve a core span of `rows` rows
/// (reading BF16 `kv_b` directly without f32 widening and fusing output gating/Hadamard prep).
pub fn coreAbsorbServes(s: api.Stream, kv_b: Arr, g: AttnGeometry, rows: c_int) bool {
    return core_kernel_on and rows > verify_rows_max and hy4_absorb.wideSgApplies(s, kv_b, absorbGeometry(g), rows);
}

/// Warms the 4 NAX BF16 wide-range prefill kernels (`sushi_hy4_absorb_q_nax_bf16`,
/// `sushi_hy4_attn_range_bf16`, `sushi_hy4_absorb_v_nax_gated_bf16`, and
/// `sushi_hy4_absorb_v_nax_prepared_into_bf16`) ahead of Cooler `seal(true)`.
pub fn warmRangeBf16(s: api.Stream, kv_b: Arr, sinks: Arr, g: AttnGeometry, gate_dt: api.Dtype, o_in_dt: api.Dtype, suh: ?Arr) !void {
    const rows: c_int = 64;
    const ag = absorbGeometry(g);
    if (g.latent != 512 or g.rope != 64 or !hy4_absorb.wideSgApplies(s, kv_b, ag, rows) or !hy4_absorb.useWideNax(ag, rows)) return;
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const q_nope = try o.zeros(&.{ g.heads, rows, g.nope }, .float32);
    const q_lat = try o.own(try hy4_absorb.queryLatentWideSgBf16(s, q_nope, kv_b, ag));
    try api.eval(q_lat);
    const q_pe = try o.zeros(&.{ g.heads, rows, g.rope }, .float32);
    const keys: hy4_attn.Keys = .{
        .c = try o.zeros(&.{ 1, g.latent }, .bfloat16),
        .k_pe = try o.zeros(&.{ 1, g.rope }, .bfloat16),
    };
    const u_lat = if (hy4_attn.applies(s, .{ .lat = q_lat, .pe = q_pe }, keys, sinks)) blk: {
        const u = try o.own(try hy4_attn.range(s, .{ .lat = q_lat, .pe = q_pe }, keys, sinks, scaleOf(g), 0, 1, 0, rows));
        try api.eval(u);
        break :blk u;
    } else try o.zeros(&.{ g.heads, rows, g.latent }, .bfloat16);
    const gw = try o.zeros(&.{ rows, g.heads * g.v }, gate_dt);
    const dstw = try o.slot();
    try api.check(api.engine.freshArray(dstw, &.{ rows, g.heads * g.v }, o_in_dt));
    if (hy4_absorb.wideSgGatedApplies(s, u_lat, kv_b, ag, gw, dstw.*)) {
        try hy4_absorb.valueOutWideSgGatedInto(s, u_lat, kv_b, ag, gw, dstw.*, 0);
        try api.eval(dstw.*);
    }
    if (hy4_absorb.wideSgGatedApplies(s, u_lat, kv_b, ag, gw, null)) {
        const out = try o.own(try hy4_absorb.valueOutWideSgGated(s, u_lat, kv_b, ag, gw));
        try api.eval(out);
    }
    if (suh) |sh| if (@rem(g.heads * g.v, 128) == 0) {
        const dst_pw = try o.slot();
        try api.check(api.engine.freshArray(dst_pw, &.{ rows, g.heads * g.v }, .float16));
        if (hy4_absorb.wideSgPreparedIntoApplies(s, u_lat, kv_b, ag, gw, sh, dst_pw.*)) {
            try hy4_absorb.valueOutWideSgPreparedInto(s, u_lat, kv_b, ag, gw, sh, dst_pw.*, 0);
            try api.eval(dst_pw.*);
        }
    };
}

/// `attendGated` with the core as `hy4_attn`'s launch over `core`'s keys.
pub fn attendCoreGated(o: *Ops, in: SpanIn, q: Arr, core: CoreKeys, w: Attn, g: AttnGeometry, at: ?At) !Arr {
    const ab = try absorbWith(o, q, w, g, in.kv_b32, in.rows_as, in.q_raw, true, core == .range and at == null);
    const u_lat = try coreLatent(o, ab, core, w, g);
    return gatedOut(o, in.gate, u_lat, ab.w_v, w, g, at, in.whole, in.o_left, in.dst, in.rows_as, in.hold);
}

/// The attended latent [H, T, latent] of the absorbed query `ab` over `core`.
fn coreLatent(o: *Ops, ab: Absorbed, core: CoreKeys, w: Attn, g: AttnGeometry) !Arr {
    const q_lat = if (api.dtype(ab.q_lat) == .bfloat16 and core != .range) try o.cast(ab.q_lat, .float32) else ab.q_lat;
    const q: hy4_attn.Query = .{ .lat = q_lat, .pe = ab.q_pe };
    const t = api.getShape(q_lat)[1];
    const scale = scaleOf(g);
    switch (core) {
        inline .range, .picks => |c| if (!hy4_attn.applies(o.s, q, c.keys, w.sinks)) return error.Hy4CoreRefused,
        .straddle => |sg| if (!hy4_attn.applies(o.s, q, sg.range.keys, w.sinks) or !hy4_attn.applies(o.s, q, sg.picks.keys, w.sinks)) return error.Hy4CoreRefused,
    }
    switch (core) {
        .range => |r| return o.own(try hy4_attn.range(o.s, q, r.keys, w.sinks, scale, r.p0, r.window, 0, t)),
        .picks => |p| return o.own(try hy4_attn.picks(o.s, q, p.keys, p.rows, p.keep, w.sinks, scale, 0)),
        .straddle => |sg| {
            const dense = try o.own(try hy4_attn.range(o.s, q, sg.range.keys, w.sinks, scale, sg.range.p0, sg.range.window, 0, sg.cut));
            const picked = try o.own(try hy4_attn.picks(o.s, q, sg.picks.keys, sg.picks.rows, sg.picks.keep, w.sinks, scale, sg.cut));
            return o.concat(&.{ dense, picked }, 1);
        },
    }
}

/// The key rows a row reads past the selection threshold (`recalledRows`): the second axis of its rows or keep mask.
pub fn selectedWidth(rows: Arr) c_int {
    return api.getShape(rows)[1];
}

fn scaleOf(g: AttnGeometry) f32 {
    return std.math.pow(f32, @floatFromInt(g.nope + g.rope), -0.5);
}

/// `w_v` is null where a one-row forward reads `kv_b` as stored (`hy4_absorb`): `finish` then does too.
const Absorbed = struct { q_lat: Arr, q_pe: Arr, w_v: ?Arr };

/// `q` [H, T, qk] split: its nope part taken into the latent through `W_k` [H, nope, latent], its rope part kept; and
/// `W_v` [H, v, latent], both from `kv_b` [H·(nope+v), latent] widened to f32 (`kv_b32` when the caller widened it).
fn absorb(o: *Ops, q: Arr, w: Attn, g: AttnGeometry, kv_b32: ?Arr, rows_as: ?c_int, q_raw: ?Arr) !Absorbed {
    return absorbWith(o, q, w, g, kv_b32, rows_as, q_raw, false, false);
}

fn absorbWith(o: *Ops, q: Arr, w: Attn, g: AttnGeometry, kv_b32: ?Arr, rows_as: ?c_int, q_raw: ?Arr, allow_wide_sg: bool, range_bf16: bool) !Absorbed {
    const rows = api.getShape(q)[1];
    if (absorbServes(o.s, w.kv_b, g, rows)) {
        // The absorb kernel reads the query's nope part in place.
        const q32 = try o.contiguous(try o.cast(q, .float32));
        return .{ .q_lat = try o.own(try hy4_absorb.queryLatent(o.s, q_raw orelse q32, w.kv_b, absorbGeometry(g))), .q_pe = try o.slice(q32, 2, g.nope, g.nope + g.rope), .w_v = null };
    }
    if (allow_wide_sg and coreAbsorbServes(o.s, w.kv_b, g, rows)) {
        const q32 = try o.cast(q, .float32);
        const ag = absorbGeometry(g);
        const q_lat = if (range_bf16 and rows >= 64 and g.latent == 512 and g.rope == 64 and hy4_absorb.useWideNax(ag, rows))
            try o.own(try hy4_absorb.queryLatentWideSgBf16(o.s, q32, w.kv_b, ag))
        else
            try o.own(try hy4_absorb.queryLatentWideSg(o.s, q32, w.kv_b, ag));
        return .{ .q_lat = q_lat, .q_pe = try o.slice(q32, 2, g.nope, g.nope + g.rope), .w_v = null };
    }
    const kvb = try o.reshape(kv_b32 orelse try o.cast(w.kv_b, .float32), &.{ g.heads, g.nope + g.v, g.latent });
    const w_k = try o.slice(kvb, 1, 0, g.nope);
    const w_v = try o.slice(kvb, 1, g.nope, g.nope + g.v);
    const q32 = try o.cast(q, .float32);
    return .{ .q_lat = try mmHeadsAs(o, try o.slice(q32, 2, 0, g.nope), w_k, rows_as), .q_pe = try o.slice(q32, 2, g.nope, g.nope + g.rope), .w_v = w_v };
}

/// Softmax over the last axis (`n` keys) with each head's sink logit beside them, the sink's share dropped after.
/// `logits` is [H, T, n] when `heads_first`, else [T, H, n].
fn sinkSoftmax(o: *Ops, logits: Arr, sinks: Arr, heads: c_int, t: c_int, n: c_int, heads_first: bool) !Arr {
    const shape: [3]c_int = if (heads_first) .{ heads, 1, 1 } else .{ 1, heads, 1 };
    const full: [3]c_int = if (heads_first) .{ heads, t, 1 } else .{ t, heads, 1 };
    const sink = try o.broadcast(try o.reshape(try o.cast(sinks, .float32), &shape), &full);
    return o.slice(try o.softmax(try o.concat(&.{ logits, sink }, 2), 2), 2, 0, n);
}

fn absorbGeometry(g: AttnGeometry) hy4_absorb.Geometry {
    return .{ .heads = g.heads, .nope = g.nope, .v = g.v, .latent = g.latent };
}

pub fn absorbServes(s: api.Stream, kv_b: Arr, g: AttnGeometry, rows: c_int) bool {
    return hy4_absorb.applies(s, kv_b, absorbGeometry(g), rows);
}

pub fn absorbQueryRows(o: *Ops, q_raw: Arr, w: Attn, g: AttnGeometry) !Arr {
    const ag = absorbGeometry(g);
    const qf = try o.cast(q_raw, .float32);
    const rows = api.getShape(qf)[1];
    if (hy4_absorb.appliesJoined(o.s, w.kv_b, ag, rows))
        return o.own(try hy4_absorb.queryLatentRows(o.s, qf, w.kv_b, ag));
    const kvb = try o.reshape(try o.cast(w.kv_b, .float32), &.{ g.heads, g.nope + g.v, g.latent });
    const w_k = try o.slice(kvb, 1, 0, g.nope);
    return o.transpose(try mmHeadsAs(o, try o.slice(qf, 2, 0, g.nope), w_k, null), &.{ 1, 0, 2 });
}

fn valueOutChecked(o: *Ops, u_h: Arr, w: Attn, g: AttnGeometry) !Arr {
    const ag = absorbGeometry(g);
    const uf = try o.cast(u_h, .float32);
    const rows = api.getShape(uf)[1];
    if (hy4_absorb.appliesJoined(o.s, w.kv_b, ag, rows))
        return o.own(try hy4_absorb.valueOut(o.s, uf, w.kv_b, ag));
    if (hy4_absorb.wideSgApplies(o.s, w.kv_b, ag, rows))
        return o.own(try hy4_absorb.valueOutWideSg(o.s, uf, w.kv_b, ag));
    const kvb = try o.reshape(try o.cast(w.kv_b, .float32), &.{ g.heads, g.nope + g.v, g.latent });
    const w_v = try o.slice(kvb, 1, g.nope, g.nope + g.v);
    return mmHeadsAs(o, uf, try o.transpose(w_v, &.{ 0, 2, 1 }), null);
}

/// Attended latents `u_rows` `[T, H, latent]` f32 out through `W_v` and gated by `gate_rows` `[T, H·v]`: `[T, H·v]` f32.
pub fn absorbValueGatedRows(o: *Ops, u_rows: Arr, gate_rows: Arr, w: Attn, g: AttnGeometry) !Arr {
    const u_h = try o.transpose(try o.cast(u_rows, .float32), &.{ 1, 0, 2 });
    if (hy4_absorb.valueOutGatedJoinedApplies(o.s, u_h, w.kv_b, absorbGeometry(g), gate_rows)) {
        return o.own(try hy4_absorb.valueOutGated(o.s, u_h, w.kv_b, absorbGeometry(g), gate_rows));
    }
    const uv = try valueOutChecked(o, u_h, w, g);
    if (hy4_chain.gatedApplies(o.s, uv, gate_rows)) return o.own(try hy4_chain.gated(o.s, uv, gate_rows));
    const t = api.getShape(u_rows)[0];
    const gate = try o.unary(.sigmoid, try o.transpose(try o.reshape(try o.cast(gate_rows, .float32), &.{ t, g.heads, g.v }), &.{ 1, 0, 2 }));
    return o.reshape(try o.transpose(try o.binary(.mul, uv, gate), &.{ 1, 0, 2 }), &.{ t, g.heads * g.v });
}

/// The attended latent [H, T, latent] out through `W_v`, gated by `σ` of its rows' `gate` (as stored), as `W_o` reads it.
fn gatedOut(o: *Ops, gate_rows: Arr, u_lat: Arr, w_v: ?Arr, w: Attn, g: AttnGeometry, at: ?At, whole: bool, o_left: ?*OLeft, dst: ?GatedDst, rows_as: ?c_int, hold: ?*Arr) !Arr {
    return gatedOutWith(o, gate_rows, u_lat, w_v, w, g, at, whole, o_left, dst, rows_as, hold, true);
}

fn gatedOutWith(o: *Ops, gate_rows: Arr, u_lat: Arr, w_v: ?Arr, w: Attn, g: AttnGeometry, at: ?At, whole: bool, o_left: ?*OLeft, dst: ?GatedDst, rows_as: ?c_int, hold: ?*Arr, tp_reduce: bool) !Arr {
    const t = api.getShape(u_lat)[1];
    const ag = absorbGeometry(g);
    const wide_sg = w_v == null and !hy4_absorb.applies(o.s, w.kv_b, ag, t);
    if (wide_sg and at == null and !whole) if (dst) |d| {
        if (d.suh) |suh| if (hy4_absorb.wideSgPreparedIntoApplies(o.s, u_lat, w.kv_b, ag, gate_rows, suh, d.block)) {
            try hy4_absorb.valueOutWideSgPreparedInto(o.s, u_lat, w.kv_b, ag, gate_rows, suh, d.block, d.row);
            return api.none;
        };
        if (hy4_absorb.wideSgGatedApplies(o.s, u_lat, w.kv_b, ag, gate_rows, d.block)) {
            try hy4_absorb.valueOutWideSgGatedInto(o.s, u_lat, w.kv_b, ag, gate_rows, d.block, d.row);
            return api.none;
        }
    };
    const wide_joined = wide_sg and dst == null and at == null and hy4_absorb.wideSgGatedApplies(o.s, u_lat, w.kv_b, ag, gate_rows, null);
    // A span that writes into its chunk's block keeps that write; the joined launch returns rows only.
    const u_f32 = if (!wide_joined and api.dtype(u_lat) == .bfloat16) try o.cast(u_lat, .float32) else u_lat;
    const joined = dst == null and w_v == null and hy4_absorb.valueOutGatedApplies(o.s, u_f32, w.kv_b, ag, gate_rows);
    const u = if (joined or wide_joined) u_f32 else if (w_v) |wv| try mmHeadsAs(o, u_f32, try o.transpose(wv, &.{ 0, 2, 1 }), rows_as) else if (wide_sg) try o.own(try hy4_absorb.valueOutWideSg(o.s, u_f32, w.kv_b, ag)) else try o.own(try hy4_absorb.valueOut(o.s, u_f32, w.kv_b, ag)); // [H, T, v]
    if (!joined and !wide_joined and at == null and !whole) if (dst) |d| {
        if (d.suh) |suh| if (hy4_chain.gatedPreparedIntoApplies(o.s, u, gate_rows, suh, d.block)) {
            try hy4_chain.gatedPreparedInto(o.s, u, gate_rows, suh, d.block, d.row);
            return api.none;
        };
        if (hy4_chain.gatedIntoApplies(o.s, u, gate_rows, d.block)) {
            try hy4_chain.gatedInto(o.s, u, gate_rows, d.block, d.row);
            return api.none;
        }
    };
    const gated = if (wide_joined) try o.own(try hy4_absorb.valueOutWideSgGated(o.s, u_lat, w.kv_b, ag, gate_rows)) else if (joined) try o.own(try hy4_absorb.valueOutGated(o.s, u_f32, w.kv_b, ag, gate_rows)) else if (hy4_chain.gatedApplies(o.s, u, gate_rows)) try o.own(try hy4_chain.gated(o.s, u, gate_rows)) else blk: {
        const gate = try o.unary(.sigmoid, try o.transpose(try o.reshape(try o.cast(gate_rows, .float32), &.{ t, g.heads, g.v }), &.{ 1, 0, 2 }));
        break :blk try o.reshape(try o.transpose(try o.binary(.mul, u, gate), &.{ 1, 0, 2 }), &.{ t, g.heads * g.v });
    };
    try At.input(at, .o_in, gated);
    if (hold) |h| {
        try api.set(h, gated);
        return gated;
    }
    // The chunk's only span: W_o and its norm in one launch here, the bytes `output` gives its rows.
    if (whole) return outputWholeWith(o, gated, w, g, o_left, tp_reduce);
    return linearInput(o, gated, w.o);
}

pub fn outputWhole(o: *Ops, gated: Arr, w: Attn, g: AttnGeometry, o_left: ?*OLeft) !Arr {
    return outputWholeWith(o, gated, w, g, o_left, true);
}

fn outputWholeWith(o: *Ops, gated: Arr, w: Attn, g: AttnGeometry, o_left: ?*OLeft, tp_reduce: bool) !Arr {
    if (tp_reduce and tp.on()) {
        const y = try tpSumBf16(o, try linearStored(o, gated, w.o));
        if (o_left) |ol| {
            ol.* = .unnormed;
            return y;
        }
        return norm(o, y, w.post_norm, g.eps);
    }
    if (o_left) |ol| if (w.o.stq) |b| {
        if (api.getShape(gated)[0] <= o_rows_max) if (try hy4_stq.applyFinished(o, gated, b)) |y| {
            ol.* = .rows;
            return y;
        };
        if (try hy4_stq.applyParts(o, gated, b)) |p| {
            ol.* = .{ .parts = p.nsplit };
            return p.part;
        }
    };
    return linearNormed(o, gated, w.o, w.post_norm, g.eps);
}

/// The gated attention rows (`attendGated`, as `W_o` reads them) through `W_o` and `post_proj_norm`, in f32; with `span`
/// each row as its own attention span's launch would give it (`linearSpans`).
pub fn output(o: *Ops, gated: Arr, w: Attn, g: AttnGeometry, span: ?c_int) !Arr {
    return outputWith(o, gated, w, g, span, true);
}

/// Rank-local `output` without TP AllReduce (used by rank-0-local DFly2.1 drafter).
pub fn outputLocal(o: *Ops, gated: Arr, w: Attn, g: AttnGeometry, span: ?c_int) !Arr {
    return outputWith(o, gated, w, g, span, false);
}

fn outputWith(o: *Ops, gated: Arr, w: Attn, g: AttnGeometry, span: ?c_int, tp_reduce: bool) !Arr {
    var y = if (span) |r| blk: {
        const s = try linearSpans(o, gated, w.o, r);
        break :blk if (api.streamIsGpu(o.s)) s else try o.cast(s, .float32);
    } else try linear(o, gated, w.o);
    if (tp_reduce and tp.on()) y = try tpSumBf16(o, y);
    return norm(o, y, w.post_norm, g.eps);
}

/// The key rows each of rows `p0..p0+T` reads past the selection threshold: its recalled groups' `ratio` rows each
/// (`recalled` [T, k] group ids, the row's own group last), clamped into `0..N` for the gather, and whether each is one
/// the row reads: at or before its own position, and from an earlier group or the own group's own column. A row with
/// fewer earlier groups than picks picks later ones too, its own among them: read once, not twice.
pub fn recalledRows(o: *Ops, t: c_int, n: c_int, p0: c_int, recalled: Arr, ratio: c_int) !struct { rows: Arr, keep: Arr } {
    if (n <= 0 or ratio <= 0) return error.Hy4RowsWidth;
    if (api.streamIsGpu(o.s) and api.dtype(recalled) == .float32) {
        const r = try hy4_chain.recalledRows(o.s, recalled, p0, n, ratio);
        try ownAll(o, &.{ r.rows, r.keep });
        return .{ .rows = r.rows, .keep = r.keep };
    }
    const k = api.getShape(recalled)[1];
    const groups = try o.cast(recalled, .float32);
    const own_group = try o.slice(groups, 1, k - 1, k); // [T, 1]
    const is_own_col = try o.binary(.le, try o.scalar(@floatFromInt(k - 1), .float32), try o.reshape(try arange(o, k), &.{ 1, k }));
    const pick_ok = try o.binary(.lor, try o.binary(.less, groups, own_group), is_own_col); // [T, k]
    const base = try o.binary(.mul, try o.reshape(groups, &.{ t, k, 1 }), try o.scalar(@floatFromInt(ratio), .float32));
    const pos = try o.reshape(try o.binary(.add, base, try o.reshape(try arange(o, ratio), &.{ 1, 1, ratio })), &.{ t, k * ratio }); // [T, S]
    const own = try o.reshape(try arangeFrom(o, p0, t), &.{ t, 1 });
    const pick_rows = try o.reshape(try o.broadcast(try o.reshape(pick_ok, &.{ t, k, 1 }), &.{ t, k, ratio }), &.{ t, k * ratio });
    const keep = try o.binary(.land, try o.binary(.le, pos, own), pick_rows);
    const clamped = try o.binary(.min, pos, try o.scalar(@floatFromInt(n - 1), .float32));
    return .{ .rows = try o.cast(clamped, .uint32), .keep = keep };
}

/// The additive mask [T, N] (0 kept, -inf dropped) of rows at positions `p0..p0+T` over keys at `0..N`: causal, and when
/// `window` > 0 only the `window` keys ending at the query's own (`j > p - window`).
pub fn causalMask(o: *Ops, t: c_int, n: c_int, p0: c_int, window: c_int) !Arr {
    const rows = try o.reshape(try arangeFrom(o, p0, t), &.{ t, 1 });
    const cols = try o.reshape(try arange(o, n), &.{ 1, n });
    var keep = try o.binary(.le, cols, rows);
    if (window > 0) {
        const near = try o.own(try api.binary(.greater, cols, try o.binary(.sub, rows, try o.scalar(@floatFromInt(window), .float32))));
        keep = try o.binary(.land, keep, near);
    }
    return additive(o, keep);
}

fn arange(o: *Ops, n: c_int) !Arr {
    return arangeFrom(o, 0, n);
}

fn arangeFrom(o: *Ops, start: c_int, n: c_int) !Arr {
    return o.own(try api.arange(@floatFromInt(start), @floatFromInt(start + n), 1, .float32));
}

pub fn additive(o: *Ops, keep: Arr) !Arr {
    return o.own(try api.where(keep, try o.scalar(0, .float32), try o.scalar(-std.math.inf(f32), .float32)));
}

// ── the compressed indexer ──────────────────────────────────────────────────────────────────────────────────────────

/// The indexer's tensors (`self_attn.compressed_indexer.*`): `query_projection` [H·d, q_lora], `head_weight_projection`
/// [H, D], `token_key_projection` [d, D], `token_key_norm` [d], the f32 pooling `key_value_projection` and
/// `key_gate_projection` [d, d], `intra_group_ape` [ratio, d], `key_norm` [d].
pub const Indexer = types.Indexer;

pub const IndexerGeometry = types.IndexerGeometry;

// Share one rounded activation across Engram's value and key projections.
const PrefillInput = struct {
    x: Arr,
    bf: ?Arr = null,

    const min_rows = 64;

    fn project(self: *PrefillInput, o: *Ops, w: Arr, span: ?c_int) !Arr {
        const ws = api.getShape(w);
        if (router_pf_nax.layoutOk(@intCast(api.getShape(self.x)[0]), ws[1], ws[0], min_rows) and
            api.dtype(w) == .bfloat16 and api.streamIsGpu(o.s) and
            router_pf_nax.enabled() and router_pf_nax.naxHardwareAvailable())
        {
            if (self.bf == null) self.bf = try o.cast(self.x, .bfloat16);
            if (try router_pf_nax.matmulRowMajor(o.s, self.bf.?, w, min_rows)) |y| return o.own(y);
        }
        return if (span) |n| linearF32Spans(o, self.x, w, n) else linearF32(o, self.x, w);
    }
};

/// The token keys `RMS(W_k·x)` [T, d] of the rows `x`, which the layer keeps until their group closes.
pub fn tokenKeys(o: *Ops, x: Arr, w: Indexer, g: IndexerGeometry) !Arr {
    var input = PrefillInput{ .x = x };
    return norm(o, try input.project(o, w.token_key, null), w.token_key_norm, g.eps);
}

/// Computes `RMS(W_k·x)` [T, d] AND `W_hw·x` [T, H] f32 in one unioned-SRAM horizontal dispatch
/// (`sushi_hy4_row_horiz_wide`) when both shapes fit `hy4_row.appliesWideHoriz`, falling back cleanly
/// to separate projections otherwise.
pub fn tokenKeysAndHeadWeights(o: *Ops, x: Arr, w: Indexer, g: IndexerGeometry) !types.TokenKeysAndHw {
    if (hy4_row.appliesWideHoriz(o.s, x, w.token_key, w.head_weight)) {
        const pair = try hy4_row.rowF32WideHoriz(o.s, try o.contiguous(x), w.token_key, w.head_weight);
        const tk_raw = o.own(pair.a) catch |e| {
            api.free(pair.b);
            return e;
        };
        const hw = try o.own(pair.b);
        return .{ .keys = try norm(o, tk_raw, w.token_key_norm, g.eps), .hw = hw };
    }
    const keys = try tokenKeys(o, x, w, g);
    const hw = try o.cast(try linearF32(o, x, w.head_weight), .float32);
    return .{ .keys = keys, .hw = hw };
}

/// The pooled key of each complete group of `ratio` token keys (`pool_groups`): per group and channel
/// `K = Σ_slot softmax_slot(W_g·k + ape) ⊙ (W_v·k)`, then `RMS` with `key_norm`. [G, d] for the `G = N / ratio`
/// complete groups of `keys` [N, d].
pub fn pool(o: *Ops, keys: Arr, w: Indexer, g: IndexerGeometry) !Arr {
    const n = api.getShape(keys)[0];
    const groups = @divTrunc(n, g.ratio);
    const grouped = try o.reshape(try o.slice(keys, 0, 0, groups * g.ratio), &.{ groups, g.ratio, g.dim });
    const values = try mmByRow(o, grouped, try o.transpose(try o.cast(w.key_value, .float32), &.{ 1, 0 }), null);
    const gates = try o.binary(.add, try mmByRow(o, grouped, try o.transpose(try o.cast(w.key_gate, .float32), &.{ 1, 0 }), null), try o.cast(w.ape, .float32));
    const pooled = try o.reduce(try o.binary(.mul, values, try o.softmax(gates, 1)), 1, false, false);
    return norm(o, pooled, w.key_norm, g.eps);
}

/// What the indexer gives: `groups` [T, group_topk] (f32 ids) and the `logits` [T, G] they were picked by (-inf at and
/// past each row's own group). ReLU leaves exact-zero scores, so ties are common: a pick is held to the reference's
/// margins (equal logits), never to an index order.
pub const Recall = types.Recall;

pub fn recall(o: *Ops, x: Arr, q_resid: Arr, pooled: Arr, w: Indexer, g: IndexerGeometry) !Recall {
    return recallAt(o, x, q_resid, pooled, w, g, 0);
}

/// `recall` for rows at positions `p0..p0+T`.
pub fn recallAt(o: *Ops, x: Arr, q_resid: Arr, pooled: Arr, w: Indexer, g: IndexerGeometry, p0: c_int) !Recall {
    const t = api.getShape(x)[0];
    const groups = api.getShape(pooled)[0];
    const q_rows = try linearF32Prefill(o, q_resid, w.query);
    const scale = std.math.pow(f32, @floatFromInt(g.heads * g.dim), -0.5);
    const take = @min(g.group_topk - 1, groups);
    if (api.streamIsGpu(o.s) and take > 0) {
        const logits = try indexLogits(o, x, q_rows, pooled, w, g, p0);
        const order = try o.own(try sparse.topkIndices(o.s, logits, @intCast(take)));
        return .{ .groups = try o.own(try hy4_chain.recallGroups(o.s, order, p0, g.ratio)), .logits = logits };
    }
    const q = try ropeScaledAs(o, try o.transpose(try o.reshape(q_rows, &.{ t, g.heads, g.dim }), &.{ 1, 0, 2 }), g.rope, g.theta, p0, 1, .float32, g.rotary);
    const k = try rotateGroupKeys(o, pooled, g);
    const relu = try o.binary(.max, try o.binary(.mm, q, try o.transpose(try o.cast(k, .float32), &.{ 1, 0 })), try o.scalar(0, .float32)); // [H, T, G]
    const hw = try o.binary(.mul, try linearF32Prefill(o, x, w.head_weight), try o.scalar(scale, .float32)); // [T, H]
    const logits = try o.reduce(try o.binary(.mul, relu, try o.reshape(try o.transpose(hw, &.{ 1, 0 }), &.{ g.heads, t, 1 })), 0, false, false); // [T, G]
    const own = try o.reshape(try o.binary(.floor_div, try arangeFrom(o, p0, t), try o.scalar(@floatFromInt(g.ratio), .float32)), &.{ t, 1 });
    const later = try o.own(try api.binary(.greater_equal, try o.reshape(try arange(o, groups), &.{ 1, groups }), own));
    const masked = try o.own(try api.where(later, try o.scalar(-std.math.inf(f32), .float32), logits));
    if (take <= 0) return .{ .groups = own, .logits = masked };
    const order = try o.own(try api.argpartitionAxis(try o.unary(.negative, masked), take - 1, -1));
    return .{ .groups = try o.concat(&.{ try o.cast(try o.slice(order, 1, 0, take), .float32), own }, 1), .logits = masked };
}

fn indexQueryRows(o: *Ops, q_rows: Arr, g: IndexerGeometry, p0: c_int) !Arr {
    const t = api.getShape(q_rows)[0];
    const q = try o.transpose(try o.reshape(q_rows, &.{ t, g.heads, g.dim }), &.{ 1, 0, 2 });
    if (hy4_rope.applies(o.s, q, g.rope))
        return o.own(try hy4_rope.mapped(o.s, q, g.rope, g.theta, p0, 1, .float32, true, g.rotary));
    return o.contiguous(try o.transpose(try ropeScaledAs(o, q, g.rope, g.theta, p0, 1, .float32, g.rotary), &.{ 1, 0, 2 }));
}

/// `recallAt`'s scores on a GPU stream over pre-projected `q_rows` [T, H·d] f32 and `hw` [T, H] f32.
fn indexLogitsFrom(o: *Ops, q_rows: Arr, hw: Arr, pooled: Arr, g: IndexerGeometry, p0: c_int) !Arr {
    const t = api.getShape(q_rows)[0];
    const scale = std.math.pow(f32, @floatFromInt(g.heads * g.dim), -0.5);
    // The query's and the keys' rotations ride the score launch.
    if (hy4_index.scoresApply(o.s, q_rows, pooled, g.heads, g.rope))
        return o.own(try hy4_index.scores(o.s, try o.contiguous(q_rows), try o.contiguous(pooled), try o.contiguous(hw), g.heads, g.rope, g.theta, scale, p0, g.ratio, g.rotary));
    const qt = try indexQueryRows(o, q_rows, g, p0);
    // The kernel counts the groups row l sees as (meta0 + l + 1) / ratio: from p0 - 1 that is the row's own group,
    // which the indexer never scores (it is forced in below).
    const k_rot = try rotateGroupKeys(o, pooled, g);
    if (t > hy4_index.rows_max and hy4_index.wideScoresNaxApply(o.s, qt, k_rot, hw))
        return o.own(try hy4_index.wideScoresNax(o.s, qt, k_rot, hw, scale, p0 - 1, @intCast(g.ratio)));
    if (hy4_index.wideScoresSgApply(o.s, qt, k_rot, hw))
        return o.own(try hy4_index.wideScoresSg(o.s, qt, k_rot, hw, scale, p0 - 1, @intCast(g.ratio)));
    if (hy4_index.wideScoresApply(o.s, qt, k_rot, hw))
        return o.own(try hy4_index.wideScores(o.s, qt, k_rot, hw, scale, p0 - 1, @intCast(g.ratio)));
    return o.own(try sparse.indexScores(o.s, qt, k_rot, hw, scale, p0 - 1, @intCast(g.ratio)));
}

/// `recallAt`'s scores on a GPU stream over the query projection's rows `q_rows` [T, H·d] f32.
fn indexLogits(o: *Ops, x: Arr, q_rows: Arr, pooled: Arr, w: Indexer, g: IndexerGeometry, p0: c_int) !Arr {
    const hw = try o.cast(try linearF32Prefill(o, x, w.head_weight), .float32);
    return indexLogitsFrom(o, q_rows, hw, pooled, g, p0);
}

/// `recalledAt` using pre-projected `q_rows` [T, H·d] f32 and `hw` [T, H] f32 (hoisted across joined rows).
pub fn recalledFromProjected(o: *Ops, q_rows: Arr, hw: Arr, pooled: Arr, g: IndexerGeometry, p0: c_int, n: c_int) !Recalled {
    const t = api.getShape(q_rows)[0];
    const groups = api.getShape(pooled)[0];
    const take = @min(g.group_topk - 1, groups);
    if (api.streamIsGpu(o.s) and take > 0) {
        const logits = try indexLogitsFrom(o, q_rows, hw, pooled, g, p0);
        if (hy4_index.pickApplies(o.s, logits, take)) {
            const r = try hy4_index.pick(o.s, logits, take, p0, n, g.ratio);
            try ownAll(o, &.{ r.groups, r.rows, r.keep });
            return .{ .rows = r.rows, .keep = r.keep };
        }
        const order = try o.own(try sparse.topkIndices(o.s, logits, @intCast(take)));
        const sel = try recalledRows(o, t, n, p0, try o.own(try hy4_chain.recallGroups(o.s, order, p0, g.ratio)), g.ratio);
        return .{ .rows = sel.rows, .keep = sel.keep };
    }
    const scale = std.math.pow(f32, @floatFromInt(g.heads * g.dim), -0.5);
    const q = try ropeScaledAs(o, try o.transpose(try o.reshape(q_rows, &.{ t, g.heads, g.dim }), &.{ 1, 0, 2 }), g.rope, g.theta, p0, 1, .float32, g.rotary);
    const k = try rotateGroupKeys(o, pooled, g);
    const relu = try o.binary(.max, try o.binary(.mm, q, try o.transpose(try o.cast(k, .float32), &.{ 1, 0 })), try o.scalar(0, .float32));
    const hw_s = try o.binary(.mul, hw, try o.scalar(scale, .float32));
    const logits = try o.reduce(try o.binary(.mul, relu, try o.reshape(try o.transpose(hw_s, &.{ 1, 0 }), &.{ g.heads, t, 1 })), 0, false, false);
    const own = try o.reshape(try o.binary(.floor_div, try arangeFrom(o, p0, t), try o.scalar(@floatFromInt(g.ratio), .float32)), &.{ t, 1 });
    if (take <= 0) {
        const sel = try recalledRows(o, t, n, p0, own, g.ratio);
        return .{ .rows = sel.rows, .keep = sel.keep };
    }
    const later = try o.own(try api.binary(.greater_equal, try o.reshape(try arange(o, groups), &.{ 1, groups }), own));
    const masked = try o.own(try api.where(later, try o.scalar(-std.math.inf(f32), .float32), logits));
    const order = try o.own(try api.argpartitionAxis(try o.unary(.negative, masked), take - 1, -1));
    const rec_groups = try o.concat(&.{ try o.cast(try o.slice(order, 1, 0, take), .float32), own }, 1);
    const sel = try recalledRows(o, t, n, p0, rec_groups, g.ratio);
    return .{ .rows = sel.rows, .keep = sel.keep };
}

/// Whether the selection of the rows at `p0..p0+t` splits its top-k over the groups closed by then
/// (`sparse.topkSplits`), which takes passes and scratch of its own: a fact of a forward's structure.
pub fn selectionSplits(g: IndexerGeometry, p0: c_int, t: c_int) bool {
    const groups = @divFloor(p0 + t, g.ratio);
    const take = @min(g.group_topk - 1, groups);
    return take > 0 and sparse.topkSplits(@intCast(t), @intCast(groups), @intCast(take)) > 1;
}

/// The key rows [T, S] uint32 rows at positions `p0..` read past the selection over `n` keys, and their keep mask:
/// `recalledRows` of `recallAt`'s groups. On a GPU stream the top-k launch writes them (`hy4_index.pick`).
pub const Recalled = types.Recalled;

pub fn recalledAt(o: *Ops, x: Arr, q_resid: Arr, pooled: Arr, w: Indexer, g: IndexerGeometry, p0: c_int, n: c_int) !Recalled {
    const t = api.getShape(x)[0];
    const take = @min(g.group_topk - 1, api.getShape(pooled)[0]);
    if (api.streamIsGpu(o.s) and take > 0) {
        const logits = try indexLogits(o, x, try linearF32Prefill(o, q_resid, w.query), pooled, w, g, p0);
        if (hy4_index.pickApplies(o.s, logits, take)) {
            const r = try hy4_index.pick(o.s, logits, take, p0, n, g.ratio);
            try ownAll(o, &.{ r.groups, r.rows, r.keep });
            return .{ .rows = r.rows, .keep = r.keep };
        }
        const order = try o.own(try sparse.topkIndices(o.s, logits, @intCast(take)));
        const sel = try recalledRows(o, t, n, p0, try o.own(try hy4_chain.recallGroups(o.s, order, p0, g.ratio)), g.ratio);
        return .{ .rows = sel.rows, .keep = sel.keep };
    }
    const rec = try recallAt(o, x, q_resid, pooled, w, g, p0);
    const sel = try recalledRows(o, t, n, p0, rec.groups, g.ratio);
    return .{ .rows = sel.rows, .keep = sel.keep };
}

/// The indexer's query and head-weight projections, rope and group keys once for every span of a chunk from `r0`, or
/// null where the spans run their own (`recalledAt`).
pub fn indexPrepare(o: *Ops, x: Arr, q_resid: Arr, pooled: Arr, w: Indexer, g: IndexerGeometry, p0: c_int, r0: c_int, span: c_int) !?IndexIn {
    const t = api.getShape(x)[0];
    const take = @min(g.group_topk - 1, api.getShape(pooled)[0]);
    if (!api.streamIsGpu(o.s) or !api.isStream(o.s) or take <= 0 or span <= verify_rows_max or t - r0 <= span) return null;
    const xs = if (r0 == 0) x else try o.slice(x, 0, r0, t);
    const qs = if (r0 == 0) q_resid else try o.slice(q_resid, 0, r0, t);
    var query_input = PrefillInput{ .x = qs };
    var head_input = PrefillInput{ .x = xs };
    const q_rows = try query_input.project(o, w.query, span);
    const hw = try o.cast(try head_input.project(o, w.head_weight, span), .float32);
    const qt = try indexQueryRows(o, q_rows, g, p0 + r0);
    const k_rot = try rotateGroupKeys(o, pooled, g);
    return .{ .r0 = r0, .qt = qt, .hw = hw, .k_rot = k_rot };
}

fn recalledPreparedTile(
    o: *Ops,
    idx: IndexIn,
    s0: c_int,
    s1: c_int,
    take: c_int,
    scale: f32,
    g: IndexerGeometry,
    p0: c_int,
    n: c_int,
    use_nax_span: bool,
) !Recalled {
    const t = s1 - s0;
    const qt = try o.slice(idx.qt, 0, s0, s1);
    const hw = try o.slice(idx.hw, 0, s0, s1);
    const logits = if (use_nax_span and hy4_index.wideScoresNaxApply(o.s, qt, idx.k_rot, hw))
        try o.own(try hy4_index.wideScoresNax(o.s, qt, idx.k_rot, hw, scale, p0 - 1, @intCast(g.ratio)))
    else if (hy4_index.wideScoresSgApply(o.s, qt, idx.k_rot, hw))
        try o.own(try hy4_index.wideScoresSg(o.s, qt, idx.k_rot, hw, scale, p0 - 1, @intCast(g.ratio)))
    else if (hy4_index.wideScoresApply(o.s, qt, idx.k_rot, hw))
        try o.own(try hy4_index.wideScores(o.s, qt, idx.k_rot, hw, scale, p0 - 1, @intCast(g.ratio)))
    else
        try o.own(try sparse.indexScores(o.s, qt, idx.k_rot, hw, scale, p0 - 1, @intCast(g.ratio)));
    if (hy4_index.pickApplies(o.s, logits, take)) {
        const r = try hy4_index.pick(o.s, logits, take, p0, n, g.ratio);
        try ownAll(o, &.{ r.groups, r.rows, r.keep });
        return .{ .rows = r.rows, .keep = r.keep };
    }
    const order = try o.own(try sparse.topkIndices(o.s, logits, @intCast(take)));
    const sel = try recalledRows(o, t, n, p0, try o.own(try hy4_chain.recallGroups(o.s, order, p0, g.ratio)), g.ratio);
    return .{ .rows = sel.rows, .keep = sel.keep };
}

/// `recalledAt` for rows `r0..r1` over the inputs `indexPrepare` made: the same picks, read from the shared inputs.
/// Tiles query rows when `t * pooled_groups * 4 > index_score_sheet_bytes` (128 MiB), dropping each tile's score sheet
/// before the next tile runs so 1M-context spans stay bounded and bit-exact.
pub fn recalledPrepared(o: *Ops, idx: IndexIn, r0: c_int, r1: c_int, pooled_groups: c_int, g: IndexerGeometry, p0: c_int, n: c_int) !Recalled {
    const hy4_config = @import("hy4_config.zig");
    const t = r1 - r0;
    const s0 = r0 - idx.r0;
    const s1 = r1 - idx.r0;
    const take = @min(g.group_topk - 1, pooled_groups);
    if (take <= 0) {
        const own = try o.reshape(try o.binary(.floor_div, try arangeFrom(o, p0, t), try o.scalar(@floatFromInt(g.ratio), .float32)), &.{ t, 1 });
        const sel = try recalledRows(o, t, n, p0, own, g.ratio);
        return .{ .rows = sel.rows, .keep = sel.keep };
    }
    const scale = std.math.pow(f32, @floatFromInt(g.heads * g.dim), -0.5);
    const use_nax_span = t > hy4_index.rows_max;
    const tile_u64 = hy4_config.indexScoreRowsPerTile(@intCast(t), @intCast(pooled_groups));
    if (tile_u64 >= @as(u64, @intCast(t))) {
        return recalledPreparedTile(o, idx, s0, s1, take, scale, g, p0, n, use_nax_span);
    }
    const max_tiles: usize = 128;
    const raw_min: u64 = (@as(u64, @intCast(t)) + max_tiles - 1) / max_tiles;
    const min_step: c_int = @intCast(std.mem.alignForward(u64, raw_min, hy4_config.index_score_row_tile));
    const step: c_int = @max(@as(c_int, @intCast(tile_u64)), min_step);
    var rows_parts: [max_tiles]Arr = undefined;
    var keep_parts: [max_tiles]Arr = undefined;
    var n_tiles: usize = 0;
    var off: c_int = 0;
    while (off < t) : (off += step) {
        const sub_t = @min(step, t - off);
        var co: Ops = .{ .s = o.s };
        defer co.deinit();
        const sel = try recalledPreparedTile(&co, idx, s0 + off, s0 + off + sub_t, take, scale, g, p0 + off, n, use_nax_span);
        const rows_res = try co.result(sel.rows);
        const keep_res = co.result(sel.keep) catch |e| {
            api.free(rows_res);
            return e;
        };
        try ownAll(o, &.{ rows_res, keep_res });
        rows_parts[n_tiles] = rows_res;
        keep_parts[n_tiles] = keep_res;
        n_tiles += 1;
    }
    if (n_tiles == 1) return .{ .rows = rows_parts[0], .keep = keep_parts[0] };
    return .{
        .rows = try o.concat(rows_parts[0..n_tiles], 0),
        .keep = try o.concat(keep_parts[0..n_tiles], 0),
    };
}

/// Pooled keys [G, d] rotated at their groups' first positions (`g · ratio`), on the trailing `rope` dims.
fn rotateGroupKeys(o: *Ops, pooled: Arr, g: IndexerGeometry) !Arr {
    const groups = api.getShape(pooled)[0];
    return o.reshape(try ropeScaledAs(o, try o.reshape(pooled, &.{ 1, groups, g.dim }), g.rope, g.theta, 0, g.ratio, .float32, g.rotary), &.{ groups, g.dim });
}

// ── Engram ──────────────────────────────────────────────────────────────────────────────────────────────────────────

/// A module's tensors past its table and token map (`engram_layer.*`): the per-head norms (one weight a hash head),
/// and per hyper-connection stream a key projection with bias, key norm, query norm and mix scale; the value
/// projection with bias and `unified_pre_gamma`.
pub const Engram = types.Engram;

/// Own a [value, keys...] stack only for the ordinary rowF32 tile. Other layouts keep their original matrix.
pub fn packEngram(value: Arr, keys: []const Arr) !Arr {
    const sh = api.getShape(value);
    if (keys.len != 4 or sh.len != 2 or api.dtype(value) != .bfloat16 or
        sh[0] <= 0 or sh[0] >= 4096 or @rem(sh[0], 16) != 0 or
        sh[1] <= 64 or sh[1] >= 16 * sh[0] or @rem(sh[1], 128) != 0) return api.retain(value);
    var parts: [5]Arr = undefined;
    parts[0] = value;
    for (keys, parts[1..]) |key, *part| {
        if (api.dtype(key) != .bfloat16 or !std.mem.eql(c_int, sh, api.getShape(key))) return api.retain(value);
        part.* = key;
    }
    const flat = try api.concat(&parts, 0);
    defer api.free(flat);
    return api.reshape(flat, &.{ 5, sh[0], sh[1] });
}

fn engramValue(o: *Ops, value: Arr) !Arr {
    const sh = api.getShape(value);
    if (sh.len != 3) return value;
    return o.reshape(try o.slice(value, 0, 0, 1), sh[1..]);
}

fn engramDecode(o: *Ops, x: Arr, value: Arr, d: c_int) !?Arr {
    const sh = api.getShape(value);
    if (sh.len != 3 or api.getShape(x)[0] != 1 or sh[1] != d) return null;
    if (!hy4_row.applies(o.s, x, try engramValue(o, value))) return null;
    // The individual D selects the accumulation order. N only changes the grid and output stride.
    const flat = try o.reshape(value, &.{ sh[0] * d, sh[2] });
    const all = try o.own(try hy4_row.rowF32(o.s, x, flat));
    return try o.reshape(all, &.{ sh[0], d });
}

/// The f32 machine epsilon: Engram's norms (llama.cpp; transformers leaves them unset, which torch resolves from the
/// input dtype).
pub const engram_eps: f32 = std.math.floatEps(f32);

/// Engram's delta to the `n` streams `h` [T, n, D] from its `rows` [T, heads, hd] (the table rows of each position's
/// hash heads, as stored, widened), zero where `live` [T] (1 or 0) is 0, an image, video or pad id. Per head
/// `RMSNorm(r_j)`, concatenated to `u`; per stream `k_c = RMSNorm(W_c·u + b_c)`, `d_c = <k_c, RMSNorm(h_c)> / √D`, the
/// gate `σ(sign(d)·√max(|d|, 1e-6))`; `y = γ ⊙ RMS(W_v·u + b_v)`, and the delta `(gate_c + scale_c) ⊙ y`.
pub fn engram(o: *Ops, h: Arr, rows: Arr, live: Arr, w: Engram, at: ?At) !Arr {
    const hs = api.getShape(h);
    const rs = api.getShape(rows);
    if (hs.len != 3 or rs.len != 3) return error.InvalidShape;
    const t = hs[0];
    const d = hs[2];
    const n_heads = w.head_norms.len;
    const n_streams = w.key_w.len;
    var heads: [32]Arr = undefined;
    var streams: [16]Arr = undefined;
    if (n_heads == 0 or n_heads > heads.len or rs[1] != @as(c_int, @intCast(n_heads)) or
        n_streams == 0 or n_streams > streams.len or hs[1] != @as(c_int, @intCast(n_streams)) or
        w.key_b.len != n_streams or w.norm_key.len != n_streams or
        w.norm_query.len != n_streams or w.scales.len != n_streams) return error.InvalidShape;
    for (w.head_norms, 0..) |nw, j| {
        const r = try o.reshape(try o.slice(rows, 1, @intCast(j), @intCast(j + 1)), &.{ t, rs[2] });
        heads[j] = try norm(o, r, nw, engram_eps);
    }
    const u = try o.concat(heads[0..n_heads], 1);
    try At.input(at, .engram_in, u);
    var input = PrefillInput{ .x = u };
    const v = try o.binary(.add, try input.project(o, try engramValue(o, w.value_w), null), try o.cast(w.value_b, .float32));
    const y = try o.binary(.mul, try o.binary(.mul, v, try rowRsqrt(o, v, engram_eps)), try o.cast(w.gamma, .float32));
    const inv_sqrt_d = try o.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(d))), .float32);
    for (0..n_streams) |c| {
        const k = try norm(o, try o.binary(.add, try input.project(o, w.key_w[c], null), try o.cast(w.key_b[c], .float32)), w.norm_key[c], engram_eps);
        const hc = try o.reshape(try o.slice(h, 1, @intCast(c), @intCast(c + 1)), &.{ t, d });
        const q = try norm(o, hc, w.norm_query[c], engram_eps);
        const dot = try o.binary(.mul, try o.reduce(try o.binary(.mul, k, q), -1, false, true), inv_sqrt_d);
        const mag = try o.own(try api.unary(.sqrt, try o.binary(.max, try o.own(try api.unary(.abs, dot)), try o.scalar(1e-6, .float32))));
        const gate = try o.unary(.sigmoid, try o.binary(.mul, mag, try o.own(try api.unary(.sign, dot))));
        const delta = try o.binary(.mul, try o.binary(.add, gate, try o.cast(w.scales[c], .float32)), y);
        streams[c] = try o.reshape(delta, &.{ t, 1, d });
    }
    const all = try o.concat(streams[0..n_streams], 1);
    return o.binary(.mul, all, try o.reshape(try o.cast(live, .float32), &.{ t, 1, 1 }));
}

const PairedRmsKey = struct { d: c_int, bias: api.Dtype, query: api.Dtype };
var paired_rms_cfgs: hy4_row.Cache(PairedRmsKey) = .{};
var paired_rms_kernel: ?api.Kernel = null;

fn buildPairedRms(k: PairedRmsKey) !hy4_row.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ 1, k.d }, .float32);
    cfg.group = .{ 32 * @divFloor(k.d + 127, 128), 1, 1 };
    cfg.grid = cfg.group;
    try cfg.addTemplate("HC", .{ .int = -1 });
    try cfg.addTemplate("D", .{ .int = k.d });
    try cfg.addTemplate("EPS", .{ .int = hy4_row.bits(engram_eps) });
    try cfg.addTemplate("T", .{ .dtype = .float32 });
    try cfg.addTemplate("TY", .{ .dtype = k.bias });
    try cfg.addTemplate("TZ", .{ .dtype = k.query });
    try cfg.addTemplate("OT", .{ .dtype = .float32 });
    try cfg.addTemplate("ADD", .{ .boolean = true });
    try cfg.addTemplate("YROW", .{ .boolean = false });
    try cfg.addTemplate("MUL", .{ .boolean = true });
    return cfg;
}

// HC = -1 pairs the stacked f32 key with a stream in z. The two unused expansion slots share a dtype.
fn engramPairedRms(o: *Ops, key: Arr, bias: Arr, query: Arr, wk: Arr, wq: Arr) !Arr {
    if (paired_rms_kernel == null)
        paired_rms_kernel = try api.createKernel("sushi_hy4_rms", &.{ "x", "y", "z", "w", "hs", "post" }, &.{"out"}, hy4_norm.source, "", false, false);
    const cfg = try paired_rms_cfgs.get(.{ .d = api.getShape(key)[1], .bias = api.dtype(bias), .query = api.dtype(query) }, buildPairedRms);
    return o.own(try api.launch1(paired_rms_kernel.?, &.{ key, bias, query, wk, wq, wq }, cfg));
}

// One decode row per input keeps the same looped row reduction (Cooler switches at 32 rows).
fn engramDecodeSums(o: *Ops, rows: []Arr) !void {
    const sums = try o.reduce(try o.concat(rows, 0), -1, false, true);
    for (rows, 0..) |*row, i| row.* = try o.slice(sums, 0, @intCast(i), @intCast(i + 1));
}

fn engramGateReady(o: *Ops, h: Arr, rows: Arr, w: Engram) bool {
    const heads = w.head_norms.len;
    const streams = w.key_w.len;
    if (heads == 0 or streams == 0 or !hy4_engram_gate.applies(o.s, h, rows, heads, streams)) return false;
    if (w.key_b.len != streams or w.norm_key.len != streams or w.norm_query.len != streams or w.scales.len != streams) return false;
    const hdt = api.dtype(w.head_norms[0]);
    const sdt = api.dtype(w.scales[0]);
    if (!hy4_hc.f32OrBf16(w.head_norms[0]) or !hy4_hc.f32OrBf16(w.scales[0]) or
        !hy4_hc.f32OrBf16(w.value_b) or !hy4_hc.f32OrBf16(w.gamma)) return false;
    for (w.head_norms) |nw| if (api.dtype(nw) != hdt) return false;
    for (0..streams) |c| {
        if (api.dtype(w.scales[c]) != sdt or !hy4_hc.f32OrBf16(w.key_b[c]) or
            !hy4_hc.f32OrBf16(w.norm_key[c]) or !hy4_hc.f32OrBf16(w.norm_query[c])) return false;
    }
    return true;
}

/// The streams after Engram, `h` widened plus `engram(h, rows, live, w)`: on a GPU stream the head norms, the value's
/// bias and square, and the gates' write into the streams are a launch each (`hy4_engram_gate`), the key and query
/// norms `hy4_norm`'s, with the ops' bytes.
pub fn engramAdd(o: *Ops, h: Arr, rows: Arr, live: Arr, w: Engram, at: ?At) !Arr {
    if (!engramGateReady(o, h, rows, w))
        return o.binary(.add, try o.cast(h, .float32), try engram(o, h, rows, live, w, at));
    const t = api.getShape(h)[0];
    const d = api.getShape(h)[2];
    const u = try o.own(try hy4_engram_gate.headNorms(o.s, rows, w.head_norms, engram_eps));
    try At.input(at, .engram_in, u);
    var input = PrefillInput{ .x = u };
    const stacked = try engramDecode(o, u, w.value_w, d);
    const value = if (stacked) |a| try o.slice(a, 0, 0, 1) else try input.project(o, try engramValue(o, w.value_w), null);
    const vs = try hy4_engram_gate.valueSq(o.s, value, w.value_b);
    try ownAll(o, &.{ vs.v, vs.sq });
    var sums: [9]Arr = undefined;
    const dsums = sums[1..][0..w.key_w.len];
    sums[0] = if (stacked != null) vs.sq else try o.reduce(vs.sq, -1, false, true);
    for (0..w.key_w.len) |c| {
        const bias = try o.reshape(w.key_b[c], &.{ 1, d });
        const key = if (stacked) |a| try o.slice(a, 0, @intCast(c + 1), @intCast(c + 2)) else try input.project(o, w.key_w[c], null);
        const hc = try o.reshape(try o.slice(h, 1, @intCast(c), @intCast(c + 1)), &.{ t, d });
        if (stacked != null) {
            dsums[c] = try engramPairedRms(o, key, bias, hc, w.norm_key[c], w.norm_query[c]);
        } else {
            const k = try o.own(try hy4_norm.rows(o.s, key, bias, w.norm_key[c], engram_eps, .float32));
            const kq = try o.own(try hy4_norm.rowsTimes(o.s, hc, null, k, w.norm_query[c], engram_eps, .float32));
            dsums[c] = try o.reduce(kq, -1, false, true);
        }
    }
    if (stacked != null) try engramDecodeSums(o, sums[0 .. 1 + dsums.len]);
    return o.own(try hy4_engram_gate.delta(o.s, h, vs.v, sums[0], w.gamma, dsums, w.scales, try o.cast(live, .float32), engram_eps));
}

test "hy4 prefill projections dispatch NAX inside the layer exact scope at 64 rows" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    if (!router_pf_nax.naxHardwareAvailable()) return error.SkipZigTest;
    const prev = router_pf_nax.setOverride(true);
    defer _ = router_pf_nax.setOverride(prev);
    const exact = api.engine.exactF32();
    defer exact.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const w = try o.zeros(&.{ 64, 64 }, .bfloat16);
    const hw = try o.zeros(&.{ 16, 64 }, .bfloat16);
    const before = router_pf_nax.callCount();
    var short = PrefillInput{ .x = try o.zeros(&.{ 63, 64 }, .float32) };
    _ = try short.project(&o, w, null);
    try std.testing.expectEqual(before, router_pf_nax.callCount());
    var wide = PrefillInput{ .x = try o.zeros(&.{ 64, 64 }, .float32) };
    _ = try wide.project(&o, w, null);
    _ = try wide.project(&o, hw, 32);
    try std.testing.expectEqual(before + 2, router_pf_nax.callCount());
}

test "hy4 solo attention alternates committed, fresh ring and straddling sparse launches" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    var o: Ops = .{ .s = api.stream() };
    defer o.deinit();
    const scope = api.enter(o.s);
    defer scope.end();
    const sinks = try o.zeros(&.{1}, .float32);
    const ql = try o.zeros(&.{ 2, 1, 512 }, .float32);
    const qp = try o.zeros(&.{ 2, 1, 64 }, .float32);
    const pe = try o.zeros(&.{ 2, 64 }, .bfloat16);
    const picks = try o.zeros(&.{ 1, 1 }, .uint32);
    const keep = try o.ones(&.{ 1, 1 }, .bool_);
    var outputs: [3]Arr = undefined;
    const scales = try o.ones(&.{ 2, 32 }, .float16);
    var keys: hy4_chain.DirectKeys = .{
        .mode = .range,
        .n = 1,
        .window = 2,
        .c = try o.ones(&.{ 2, 512 }, .uint8),
        .pe = pe,
        .scales = scales,
    };
    outputs[0] = try singleLatent(&o, try o.slice(ql, 0, 0, 1), try o.slice(qp, 0, 0, 1), keys, null, sinks);
    keys.n = 3;
    keys.c_fresh = try o.zeros(&.{ 2, 512 }, .uint8);
    keys.pe_fresh = pe;
    keys.scales_fresh = scales;
    outputs[1] = try singleLatent(&o, ql, qp, keys, null, sinks);
    keys.window = 0;
    keys.rows = picks;
    outputs[2] = try singleLatent(&o, ql, qp, keys, keep, sinks);
    try api.evalAll(&outputs);
    // Zero scores give every visible key and the zero-valued sink equal weight.
    for (outputs, 0..) |out, i| {
        const values = try api.data(f32, out);
        const expected = [_]f32{ 0.5, 1.0 / 3.0, 2.0 / 3.0 };
        try std.testing.expectApproxEqAbs(expected[i], values[0], 1e-6);
        if (i != 0) try std.testing.expectEqual(@as(f32, if (i == 1) 0 else 0.5), values[512]);
    }
}

test "hy4 solo KV8 first decode after 146 tokens matches causal attention" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();
    var o: Ops = .{ .s = api.stream() };
    defer o.deinit();

    const n = 147;
    const g: AttnGeometry = .{ .heads = 32, .latent = 512, .rope = 64, .nope = 192, .v = 256, .theta = 10000, .eps = 1e-6 };
    var w: Attn = undefined;
    w.sinks = try arangeFrom(&o, -16, 32);
    var prng = std.Random.DefaultPrng.init(146);
    var bytes: [n * 512]u8 = undefined;
    prng.random().bytes(&bytes);
    const codes = try o.own(try api.newData(&bytes, &.{ n, 512 }, .uint8));
    const scales = try o.binary(.mul, try o.ones(&.{ n, 32 }, .float16), try o.scalar(1.0 / 128.0, .float16));
    const c = try o.own(try @import("hy4_latent.zig").range(o.s, codes, scales, 16));
    const pe = try o.cast(try o.slice(c, 1, 0, 64), .bfloat16);
    const ql = try o.reshape(try o.slice(c, 0, 0, 32), &.{ 1, 32, 512 });
    const qp = try o.reshape(try o.cast(try o.slice(pe, 0, 32, 64), .float32), &.{ 1, 32, 64 });
    const got = try singleLatent(&o, ql, qp, .{ .mode = .range, .n = n, .window = 512, .c = codes, .scales = scales, .pe = pe }, null, w.sinks);
    const want = try causalLatent(&o, try o.transpose(ql, &.{ 1, 0, 2 }), try o.transpose(qp, &.{ 1, 0, 2 }), c, pe, w, g, .{ .causal = .{ .p0 = n - 1, .window = 0 } });
    try api.evalAll(&.{ got, want });
    for (try api.data(f32, want), try api.data(f32, got)) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-4);
}

test "hy4 solo query packs strided rope tails with full rotation bytes" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const g: AttnGeometry = .{ .heads = 3, .latent = 512, .rope = 64, .nope = 192, .v = 256, .theta = 10000, .eps = 1e-6 };
    for ([_]c_int{ 1, 4 }) |t| {
        var o: Ops = .{ .s = api.stream() };
        defer o.deinit();
        const flat = try arangeFrom(&o, -512, t * g.heads * 256);
        const q = try o.transpose(try o.reshape(flat, &.{ t, g.heads, 256 }), &.{ 1, 0, 2 });
        const got = try soloRopeRows(&o, q, g, 4095);
        const full = try rope(&o, q, g.rope, g.theta, 4095);
        const want = try o.contiguous(try o.transpose(try o.slice(full, 2, g.nope, 256), &.{ 1, 0, 2 }));
        try api.evalAll(&.{ got, want });
        try std.testing.expectEqualSlices(c_int, &.{ t, g.heads, g.rope }, api.getShape(got));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, want)), std.mem.sliceAsBytes(try api.data(f32, got)));
    }
}

test "hy4 Engram stacked decode preserves all five independent f32 projection bytes past 4096 outputs" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    var o: Ops = .{ .s = api.stream() };
    defer o.deinit();
    const d = 832;
    const k = 256;
    const x = try o.reshape(try o.binary(.mul, try arangeFrom(&o, -101, k), try o.scalar(0.013, .float32)), &.{ 1, k });
    var weights: [5]Arr = undefined;
    for (&weights, 0..) |*w, i| {
        const start = @as(c_int, @intCast(i)) * 4096 - d * k / 2;
        w.* = try o.reshape(try o.cast(try arangeFrom(&o, start, d * k), .bfloat16), &.{ d, k });
    }
    const stacked = try o.own(try packEngram(weights[0], weights[1..]));
    const got = (try engramDecode(&o, x, stacked, d)).?;
    var parts: [5]Arr = undefined;
    for (weights, &parts) |w, *part| part.* = try linearF32(&o, x, w);
    const want = try o.concat(&parts, 0);
    try api.evalAll(&.{ got, want });
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, want)), std.mem.sliceAsBytes(try api.data(f32, got)));
}

test "hy4 Engram decode sums preserve independent row bytes in two dispatches" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    var o: Ops = .{ .s = api.stream() };
    defer o.deinit();
    var rows: [5]Arr = undefined;
    var want: [5]Arr = undefined;
    for (&rows, &want, 0..) |*row, *sum, i| {
        const x = try arangeFrom(&o, @as(c_int, @intCast(i)) * 127 - 1600, 3072);
        row.* = try o.reshape(try o.binary(.mul, x, try o.scalar(0.013, .float32)), &.{ 1, 3072 });
        sum.* = try o.reduce(row.*, -1, false, true);
    }
    const before = api.engine.stats().dispatches;
    try engramDecodeSums(&o, &rows);
    try std.testing.expectEqual(@as(u64, 2), api.engine.stats().dispatches - before);
    const got = try o.concat(&rows, 0);
    const ref = try o.concat(&want, 0);
    try api.evalAll(&.{ got, ref });
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, ref)), std.mem.sliceAsBytes(try api.data(f32, got)));
}

test "hy4 wide INT8 projection keeps short span tails separate" {
    const min = @max(joinedRowsMax() + 1, @import("sushi_trellis").kernels.DENSE_I8_FAST_MIN_ROWS);
    try std.testing.expect(!wideInt8Tail(min - 1));
    try std.testing.expect(wideInt8Tail(min));
}

test "hy4 SIMD span joins preserve GEMM windows and index query tiles" {
    try std.testing.expect(simdBankTail(256, 17, 16, 32));
    try std.testing.expect(!simdBankTail(256, 16, 16, 32));
    try std.testing.expect(!simdBankTail(255, 17, 16, 32));
    try std.testing.expect(indexQueryTail(32, 17, 2048, 1024));
    try std.testing.expect(!indexQueryTail(32, 16, 2048, 1024));
    try std.testing.expect(!indexQueryTail(32, 17, 16, 3072));
    try std.testing.expect(!indexQueryTail(32, 17, 2048, 2048));
    try std.testing.expect(!indexQueryTail(32, 17, 32768, 64));
}

test "hy4 index prefill preserves split projection and head-major rotation bytes" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    var o: Ops = .{ .s = api.stream() };
    defer o.deinit();
    const g: IndexerGeometry = .{ .heads = 2, .dim = 128, .rope = 64, .theta = 1e7, .ratio = 4, .group_topk = 2, .eps = 1e-6 };
    const x = try o.reshape(try arangeFrom(&o, -3000, 49 * 128), &.{ 49, 128 });
    const w = try o.cast(try o.reshape(try arangeFrom(&o, -12000, 256 * 128), &.{ 256, 128 }), .bfloat16);
    const got = try indexQueryRows(&o, try linearF32Spans(&o, x, w, 32), g, 2049);
    const first = try linearF32Prefill(&o, try o.slice(x, 0, 0, 32), w);
    const last = try linearF32Prefill(&o, try o.slice(x, 0, 32, 49), w);
    const q = try o.transpose(try o.reshape(try o.concat(&.{ first, last }, 0), &.{ 49, 2, 128 }), &.{ 1, 0, 2 });
    const want = try o.contiguous(try o.transpose(try rope(&o, q, g.rope, g.theta, 2049), &.{ 1, 0, 2 }));
    try api.evalAll(&.{ got, want });
    try std.testing.expectEqualSlices(c_int, &.{ 49, 2, 128 }, api.getShape(got));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, want)), std.mem.sliceAsBytes(try api.data(f32, got)));
}

test "hy4 Engram paired RMS preserves key times query bytes in one dispatch" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    var o: Ops = .{ .s = api.stream() };
    defer o.deinit();
    const d = 3072;
    const key = try o.reshape(try arangeFrom(&o, -1700, d), &.{ 1, d });
    const query = try o.reshape(try arangeFrom(&o, -510, d), &.{ 1, d });
    const bias = try o.cast(try o.binary(.mul, query, try o.scalar(0.013, .float32)), .bfloat16);
    const wk = try o.reshape(bias, &.{d});
    const wq = try o.cast(try arangeFrom(&o, -1111, d), .bfloat16);
    const k = try o.own(try hy4_norm.rows(o.s, key, bias, wk, engram_eps, .float32));
    const want = try o.own(try hy4_norm.rowsTimes(o.s, query, null, k, wq, engram_eps, .float32));
    const before = api.engine.stats().dispatches;
    const got = try engramPairedRms(&o, key, bias, query, wk, wq);
    try std.testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
    try api.evalAll(&.{ got, want });
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, want)), std.mem.sliceAsBytes(try api.data(f32, got)));
}

test "hy4_forward: ownAll frees remaining handles without double-free on GraphTooLarge" {
    try api.requireGpu();
    const testing = std.testing;
    const expectError = @import("../test_expect.zig").expectError;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();

    for ([_]usize{ 0, 1, 2 }) |free_slots| {
        const dr_before = api.core_mod.doubleReleases();
        var arrs: [3]Arr = undefined;
        {
            var o: Ops = .{ .s = es };
            defer o.deinit();
            const cap = o.values.len - free_slots;
            for (0..cap) |_| _ = try o.own(try api.newFloat(0.0));
            for (&arrs, 0..) |*a, idx| a.* = try api.newFloat(@floatFromInt(idx + 1));

            try expectError(error.GraphTooLarge, ownAll(&o, &arrs));
            try testing.expectEqual(dr_before, api.core_mod.doubleReleases());
            try testing.expectEqual(o.values.len, o.count);
            for (arrs[0..free_slots]) |a| try testing.expect(api.core_mod.of(a).live);
            for (arrs[free_slots..]) |a| try testing.expect(!api.core_mod.of(a).live);
        }
        try testing.expectEqual(dr_before, api.core_mod.doubleReleases());
        for (arrs) |a| try testing.expect(!api.core_mod.of(a).live);
    }
}

test "hy4 TP2 mathematical equivalence: rank0 + rank1 == full for STQ slice, MLA attention, and expert-ID MoE" {
    try api.requireGpu();
    const testing = std.testing;
    const model_weights = @import("../model_weights.zig");
    const owned_w = @import("../owned_weights.zig");
    const trunk_stq = @import("../trunk_stq.zig");
    const trellis = @import("sushi_trellis");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x4741_7032);
    const rnd = prng.random();
    const dec_trunk = trellis.format.Decode.tabled(.spec1, .w15);

    // 1. STQ trunk row-slice & col-slice equivalence:
    //    concat(row0(x), row1(x)) == full(x) and col0(x0) + col1(x1) == full(x).
    {
        const bank_raw = try trunk_stq.TestBank.init(alloc, rnd, 256, 256, 48);
        var w = model_weights.Weights.init(testing.allocator);
        defer w.deinit();
        const ts = try bank_raw.tensors();
        inline for (.{ "trellis", "suh", "svh" }, 0..) |suf, i| {
            try w.map.put(try std.fmt.allocPrint(w.allocator, "p." ++ suf, .{}), ts[i]);
        }
        var owned_arrs: std.ArrayList(Arr) = .empty;
        defer {
            for (owned_arrs.items) |a| api.free(a);
            owned_arrs.deinit(testing.allocator);
        }
        const b_full = (try hy4_stq.load(&w, "p", dec_trunk, &owned_arrs, testing.allocator, s)).?;
        const b_r0 = (try hy4_stq.loadSliced(&w, "p", dec_trunk, .rows, 0, 128, &owned_arrs, testing.allocator, s)).?;
        const b_r1 = (try hy4_stq.loadSliced(&w, "p", dec_trunk, .rows, 128, 256, &owned_arrs, testing.allocator, s)).?;
        const b_c0 = (try hy4_stq.loadSliced(&w, "p", dec_trunk, .cols, 0, 128, &owned_arrs, testing.allocator, s)).?;
        const b_c1 = (try hy4_stq.loadSliced(&w, "p", dec_trunk, .cols, 128, 256, &owned_arrs, testing.allocator, s)).?;

        var o: Ops = .{ .s = s };
        defer o.deinit();
        const x = try o.binary(.mul, try o.reshape(try arangeFrom(&o, -512, 4 * 256), &.{ 4, 256 }), try o.scalar(1e-3, .float32));
        const x0 = try o.slice(x, 1, 0, 128);
        const x1 = try o.slice(x, 1, 128, 256);

        const y_full = try hy4_stq.apply(&o, x, b_full);
        const y_row = try o.concat(&.{ try hy4_stq.apply(&o, x, b_r0), try hy4_stq.apply(&o, x, b_r1) }, 1);
        const y_col = try o.binary(.add, try hy4_stq.apply(&o, x0, b_c0), try hy4_stq.apply(&o, x1, b_c1));
        try api.evalAll(&.{ y_full, y_row, y_col });
        const f_dat = try api.data(f32, y_full);
        const r_dat = try api.data(f32, y_row);
        const c_dat = try api.data(f32, y_col);
        for (f_dat, r_dat, c_dat) |fv, rv, cv| {
            const scale = @max(@as(f32, 1.0), @abs(fv));
            try testing.expectApproxEqAbs(fv, rv, 1e-3 * scale);
            try testing.expectApproxEqAbs(fv, cv, 1e-2 * scale);
        }
    }

    // 2. MLA Attention head sharding (H=4 -> 2/rank) with replicated latent KV & post-norm after AllReduce sum.
    {
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const H: c_int = 4;
        const nope: c_int = 16;
        const rope_d: c_int = 16;
        const qk: c_int = nope + rope_d;
        const v_d: c_int = 16;
        const lat: c_int = 32;
        const dim: c_int = 64;
        const ql: c_int = 32;

        const q_a_w = try o.cast(try o.reshape(try arangeFrom(&o, -300, ql * dim), &.{ ql, dim }), .bfloat16);
        const one = try o.scalar(1.0, .float32);
        const q_a_n = try o.cast(try o.binary(.add, try o.zeros(&.{ql}, .float32), one), .bfloat16);
        const q_b_w = try o.cast(try o.reshape(try arangeFrom(&o, -400, H * qk * ql), &.{ H * qk, ql }), .bfloat16);
        const kv_a_w = try o.cast(try o.reshape(try arangeFrom(&o, -200, (lat + rope_d) * dim), &.{ lat + rope_d, dim }), .bfloat16);
        const kv_a_n = try o.cast(try o.binary(.add, try o.zeros(&.{lat}, .float32), one), .bfloat16);
        const kv_b_w = try o.cast(try o.reshape(try arangeFrom(&o, -500, H * (nope + v_d) * lat), &.{ H * (nope + v_d), lat }), .bfloat16);
        const gate_w = try o.cast(try o.reshape(try arangeFrom(&o, -250, H * v_d * dim), &.{ H * v_d, dim }), .bfloat16);
        const o_w = try o.cast(try o.reshape(try arangeFrom(&o, -350, dim * H * v_d), &.{ dim, H * v_d }), .bfloat16);
        const post_n = try o.cast(try o.binary(.add, try o.zeros(&.{dim}, .float32), one), .bfloat16);
        const sinks = try o.reshape(try arangeFrom(&o, -2, H), &.{H});
        try api.evalAll(&.{ q_a_w, q_a_n, q_b_w, kv_a_w, kv_a_n, kv_b_w, gate_w, o_w, post_n, sinks });

        const attn_full: Attn = .{
            .q_a = Lin.dense(q_a_w),
            .q_a_norm = q_a_n,
            .q_b = Lin.dense(q_b_w),
            .kv_a = Lin.dense(kv_a_w),
            .kv_a_norm = kv_a_n,
            .kv_b = kv_b_w,
            .gate = Lin.dense(gate_w),
            .o = Lin.dense(o_w),
            .post_norm = post_n,
            .sinks = sinks,
        };
        const g_full: AttnGeometry = .{ .heads = H, .nope = nope, .rope = rope_d, .v = v_d, .latent = lat, .theta = 1e4, .eps = 1e-6 };
        const g_half: AttnGeometry = .{ .heads = H / 2, .nope = nope, .rope = rope_d, .v = v_d, .latent = lat, .theta = 1e4, .eps = 1e-6 };

        var attn_ranks: [2]Attn = undefined;
        var owned_slices: [10]Arr = undefined;
        var sl_n: usize = 0;
        defer for (owned_slices[0..sl_n]) |a| api.free(a);
        for (0..2) |rk| {
            const h0: usize = rk * @as(usize, @intCast(H / 2));
            const h1: usize = h0 + @as(usize, @intCast(H / 2));
            const qb = try owned_w.sliceOwned(q_b_w, 0, h0 * @as(usize, @intCast(qk)), h1 * @as(usize, @intCast(qk)), s);
            owned_slices[sl_n] = qb;
            sl_n += 1;
            const kvb = try owned_w.sliceOwned(kv_b_w, 0, h0 * @as(usize, @intCast(nope + v_d)), h1 * @as(usize, @intCast(nope + v_d)), s);
            owned_slices[sl_n] = kvb;
            sl_n += 1;
            const gw = try owned_w.sliceOwned(gate_w, 0, h0 * @as(usize, @intCast(v_d)), h1 * @as(usize, @intCast(v_d)), s);
            owned_slices[sl_n] = gw;
            sl_n += 1;
            const ow = try owned_w.sliceOwned(o_w, 1, h0 * @as(usize, @intCast(v_d)), h1 * @as(usize, @intCast(v_d)), s);
            owned_slices[sl_n] = ow;
            sl_n += 1;
            const sk = try owned_w.sliceOwned(sinks, 0, h0, h1, s);
            owned_slices[sl_n] = sk;
            sl_n += 1;
            attn_ranks[rk] = .{
                .q_a = attn_full.q_a,
                .q_a_norm = attn_full.q_a_norm,
                .q_b = Lin.dense(qb),
                .kv_a = attn_full.kv_a,
                .kv_a_norm = attn_full.kv_a_norm,
                .kv_b = kvb,
                .gate = Lin.dense(gw),
                .o = Lin.dense(ow),
                .post_norm = attn_full.post_norm,
                .sinks = sk,
            };
        }

        for ([_]c_int{ 1, 4 }) |rows| {
            const x = try o.reshape(try arangeFrom(&o, -120, rows * dim), &.{ rows, dim });
            const p_f = try project(&o, x, attn_full, g_full, 0);
            const g_f = try linear(&o, x, attn_full.gate);
            const y_f = try attendGatedCausal(&o, .{ .gate = g_f, .whole = true }, p_f.q, p_f.c, p_f.k_pe, attn_full, g_full, 0, 0, null);

            var partials: [2]Arr = undefined;
            for (0..2) |rk| {
                const pr = try project(&o, x, attn_ranks[rk], g_half, 0);
                const gr = try linear(&o, x, attn_ranks[rk].gate);
                const gated_r = try attendGatedCausal(&o, .{ .gate = gr, .whole = false }, pr.q, pr.c, pr.k_pe, attn_ranks[rk], g_half, 0, 0, null);
                partials[rk] = try linear(&o, gated_r, attn_ranks[rk].o);
            }
            const summed = try o.binary(.add, partials[0], partials[1]);
            const y_tp = try norm(&o, summed, attn_full.post_norm, g_full.eps);
            try api.evalAll(&.{ y_f, y_tp });
            const fd = try api.data(f32, y_f);
            const td = try api.data(f32, y_tp);
            for (fd, td) |fv, tv| try testing.expectApproxEqAbs(fv, tv, 1e-2 * @max(@as(f32, 1.0), @abs(fv)));
        }
    }

    // 3. Expert-ID sharded multi-group PAIR1 STQ routed MoE (g0=3 @ 48, g1=3 @ 64, split [0..2) + [2..6))
    //    with sentinel skipping across BOTH decode (t=1, 4) and prefill (t=32).
    {
        const dec_exp = trellis.format.Decode.tabled(.pair1, .w16);
        const hidden_d: usize = 128;
        const inter_d: usize = 128;
        const n_exp: usize = 6;
        const top_k: c_int = 4;

        const makePmGroup = struct {
            fn build(r: std.Random, e: usize, n_pack: usize) !trellis.Bank {
                const it = hidden_d / 16;
                const ot = inter_d / 16;
                const mkProj = struct {
                    fn one(rng: std.Random, ex: usize, it_: usize, ot_: usize, n_: usize) !trellis.Proj {
                        const t_cnt = ex * (ot_ / 2) * it_ * 2 * n_;
                        const t_buf = try testing.allocator.alloc(u16, t_cnt);
                        defer testing.allocator.free(t_buf);
                        for (t_buf) |*v| v.* = rng.int(u16);
                        const su_buf = try testing.allocator.alloc(u16, ex * it_ * 16);
                        defer testing.allocator.free(su_buf);
                        const sv_buf = try testing.allocator.alloc(u16, ex * ot_ * 16);
                        defer testing.allocator.free(sv_buf);
                        const scale_bits: u16 = @bitCast(@as(f16, 0.25));
                        @memset(su_buf, scale_bits);
                        @memset(sv_buf, scale_bits);
                        const tr = try api.newData(t_buf.ptr, &.{ @intCast(ex), @intCast(ot_ / 2), @intCast(it_), 2, @intCast(n_) }, .uint16);
                        errdefer api.free(tr);
                        const su = try api.newData(su_buf.ptr, &.{ @intCast(ex), @intCast(it_ * 16) }, .float16);
                        errdefer api.free(su);
                        const sv = try api.newData(sv_buf.ptr, &.{ @intCast(ex), @intCast(ot_ * 16) }, .float16);
                        try api.evalAll(&.{ tr, su, sv });
                        return .{ .trellis = tr, .suh = su, .svh = sv };
                    }
                }.one;
                return .{
                    .gate = try mkProj(r, e, it, ot, n_pack),
                    .up = try mkProj(r, e, it, ot, n_pack),
                    .down = try mkProj(r, e, ot, it, n_pack),
                };
            }
        }.build;

        var banks = [_]trellis.Bank{
            try makePmGroup(rnd, 3, 48),
            try makePmGroup(rnd, 3, 64),
        };
        defer for (banks) |b| for ([_]Arr{ b.gate.trellis, b.gate.suh, b.gate.svh, b.up.trellis, b.up.suh, b.up.svh, b.down.trellis, b.down.suh, b.down.svh }) |a| api.free(a);

        var rb_full = try owned_w.raggedOwned(s, &banks, .pair_major, null);
        defer rb_full.deinit();
        // Split across the g0/g1 boundary ([0..2) inside g0; [2..6) spans 1 expert of g0 + all 3 of g1).
        var rb_r0 = try owned_w.raggedOwnedRange(s, &banks, .pair_major, null, .{ .lo = 0, .hi = 2 });
        defer rb_r0.deinit();
        var rb_r1 = try owned_w.raggedOwnedRange(s, &banks, .pair_major, null, .{ .lo = 2, .hi = 6 });
        defer rb_r1.deinit();
        try testing.expectEqual(@as(usize, 2), rb_r0.experts);
        try testing.expectEqual(@as(usize, 4), rb_r1.experts);
        try testing.expectEqual(@as(usize, 1), rb_r0.count);
        try testing.expectEqual(@as(usize, 2), rb_r1.count);

        for ([_]c_int{ 1, 4, 32 }) |rows| {
            var o: Ops = .{ .s = s };
            defer o.deinit();
            const lat = try o.binary(.mul, try o.reshape(try arangeFrom(&o, -200, rows * @as(c_int, @intCast(hidden_d))), &.{ rows, @intCast(hidden_d) }), try o.scalar(1e-3, .float32));
            const n_slots: usize = @intCast(rows * top_k);
            const p_full_h = try alloc.alloc(u32, n_slots);
            const p_r0_h = try alloc.alloc(u32, n_slots);
            const p_r1_h = try alloc.alloc(u32, n_slots);
            const w_h = try alloc.alloc(f32, n_slots);
            for (0..@as(usize, @intCast(rows))) |r_i| {
                for (0..@as(usize, @intCast(top_k))) |k_i| {
                    const idx = r_i * @as(usize, @intCast(top_k)) + k_i;
                    const eid: u32 = @intCast((r_i + k_i) % n_exp);
                    p_full_h[idx] = eid;
                    p_r0_h[idx] = if (eid < 2) eid else 2;
                    p_r1_h[idx] = if (eid >= 2) eid - 2 else 4;
                    w_h[idx] = 0.25;
                }
            }
            const p_full = try o.own(try api.newData(p_full_h.ptr, &.{ rows, top_k }, .uint32));
            const p_r0 = try o.own(try api.newData(p_r0_h.ptr, &.{ rows, top_k }, .uint32));
            const p_r1 = try o.own(try api.newData(p_r1_h.ptr, &.{ rows, top_k }, .uint32));
            const w_arr = try o.own(try api.newData(w_h.ptr, &.{ rows, top_k }, .float32));

            const out_full = try o.own(try hy4_stq.routed(s, dec_exp, 10.0, &rb_full, lat, p_full, w_arr));
            const out_r0 = try o.own(try hy4_stq.routed(s, dec_exp, 10.0, &rb_r0, lat, p_r0, w_arr));
            const out_r1 = try o.own(try hy4_stq.routed(s, dec_exp, 10.0, &rb_r1, lat, p_r1, w_arr));
            const out_sum = try o.binary(.add, out_r0, out_r1);
            try api.evalAll(&.{ out_full, out_sum });
            const fd = try api.data(f32, out_full);
            const sd = try api.data(f32, out_sum);
            for (fd, sd) |fv, sv| try testing.expectApproxEqAbs(fv, sv, 2e-2 * @max(@as(f32, 1.0), @abs(fv)));
        }
    }
}

test "hy4 TP2 OLeft.unnormed and microbatch split invariants (CPU)" {
    const testing = std.testing;
    const ol: OLeft = .unnormed;
    try testing.expect(ol == .unnormed);
    try testing.expectEqual(@as(usize, 2304), tp.flight.twoMicrobatchSplit(4616));
    try testing.expectEqual(@as(usize, 2048), tp.flight.twoMicrobatchSplit(4096));
    try testing.expect(tp.flight.shouldTwoMicrobatch(4616, tp.flight.default_two_microbatch_min_rows));
    try testing.expect(!tp.flight.shouldTwoMicrobatch(255, tp.flight.default_two_microbatch_min_rows));
}

test "hy4 TP2 fused sumPairBf16Local and finishSingleBack match reference with minimal dispatches" {
    try api.requireGpu();
    const testing = std.testing;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    for ([_]c_int{ 1, 6, 32 }) |t| {
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const d: c_int = 128;
        const a_f32 = try o.binary(.mul, try o.reshape(try arangeFrom(&o, -200, t * d), &.{ t, d }), try o.scalar(0.013, .float32));
        const b_f32 = try o.binary(.mul, try o.reshape(try arangeFrom(&o, -150, t * d), &.{ t, d }), try o.scalar(0.017, .float32));
        const a_bf = try o.cast(a_f32, .bfloat16);
        const b_bf = try o.cast(b_f32, .bfloat16);
        const ref_bf = try o.cast(try o.binary(.add, try o.cast(a_bf, .float32), try o.cast(b_bf, .float32)), .bfloat16);
        const ref_f32 = try o.cast(try o.binary(.add, a_f32, b_f32), .bfloat16);
        try api.evalAll(&.{ a_f32, b_f32, a_bf, b_bf, ref_bf, ref_f32 });

        // BF16 + BF16 must take exactly 1 dispatch (`bin_add_bf16`) and match f32 round-trip bits.
        const d0 = api.engine.stats().dispatches;
        const got_bf = try sumPairBf16Local(&o, a_bf, b_bf);
        try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - d0);
        try testing.expectEqual(api.Dtype.bfloat16, api.dtype(got_bf));

        // F32 + F32 must take 2 dispatches (`bin_add_f32` + `cast_bf16`) and preserve exact f32 sum bits.
        const d1 = api.engine.stats().dispatches;
        const got_f32 = try sumPairBf16Local(&o, a_f32, b_f32);
        try testing.expectEqual(@as(u64, 2), api.engine.stats().dispatches - d1);

        try api.evalAll(&.{ got_bf, got_f32 });
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(u16, ref_bf)), std.mem.sliceAsBytes(try api.data(u16, got_bf)));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(u16, ref_f32)), std.mem.sliceAsBytes(try api.data(u16, got_f32)));

        // `finishSingleBack` with `back.next` (expandNormMixNorm) and without `back.next` (rowsExpand)
        // must each execute in 1 fused dispatch and match reference `norm + expand + mixNorm`.
        const h = try o.binary(.mul, try o.reshape(try arangeFrom(&o, -500, t * 4 * d), &.{ t, 4, d }), try o.scalar(0.01, .float32));
        const post = try o.binary(.add, try o.zeros(&.{ t, 4 }, .float32), try o.scalar(0.5, .float32));
        const nw = try o.cast(try o.binary(.add, try o.zeros(&.{d}, .float32), try o.scalar(0.75, .float32)), .bfloat16);
        const next_mix: NextMix = .{
            .mix = .{
                .fn_ = try o.binary(.mul, try o.reshape(try arangeFrom(&o, -300, 8 * 4 * d), &.{ 8, 4 * d }), try o.scalar(0.002, .float32)),
                .base = try o.zeros(&.{8}, .float32),
                .scale = try o.ones(&.{2}, .float32),
            },
            .n = 4,
            .magnitude = 2.0,
            .eps = 1e-6,
            .norm_eps = 1e-6,
            .norm_w = nw,
        };
        const ref_y = try norm(&o, got_bf, nw, 1e-6);
        const ref_m = try expand(&o, h, post, ref_y);
        const ref_nx = try mixNorm(&o, ref_m, next_mix.mix, 4, 2.0, 1e-6, 1e-6, nw);
        try api.evalAll(&.{ h, post, nw, next_mix.mix.fn_, next_mix.mix.base, next_mix.mix.scale, ref_m, ref_nx.post, ref_nx.x });

        const d2 = api.engine.stats().dispatches;
        const fin_next = try finishSingleBack(&o, got_bf, nw, 1e-6, .{ .h = h, .post = post, .next = next_mix });
        try testing.expect(fin_next.expanded);
        try testing.expect(fin_next.next != null);
        try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - d2);

        const d3 = api.engine.stats().dispatches;
        const fin_last = try finishSingleBack(&o, got_bf, nw, 1e-6, .{ .h = h, .post = post, .next = null });
        try testing.expect(fin_last.expanded);
        try testing.expect(fin_last.next == null);
        try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - d3);

        try api.evalAll(&.{ fin_next.y, fin_next.next.?.post, fin_next.next.?.x, fin_last.y });
        for (try api.data(f32, ref_m), try api.data(f32, fin_next.y)) |a, b| try testing.expectApproxEqAbs(a, b, 1e-5);
        for (try api.data(f32, ref_m), try api.data(f32, fin_last.y)) |a, b| try testing.expectApproxEqAbs(a, b, 1e-5);
        for (try api.data(f32, ref_nx.post), try api.data(f32, fin_next.next.?.post)) |a, b| try testing.expectApproxEqAbs(a, b, 1e-5);
        for (try api.data(f32, ref_nx.x), try api.data(f32, fin_next.next.?.x)) |a, b| try testing.expectApproxEqAbs(a, b, 1e-5);
    }
}

test "hy4 TP2 wide census probes both .expand and .expand_norm so dry solo/joined recording never hits Hy4HcWideUnprobed" {
    try api.requireGpu();
    const testing = std.testing;
    const core = @import("../tensor/core.zig");
    const plan = @import("../tensor/plan/plan_api.zig");
    const expectError = @import("../test_expect.zig").expectError;
    const was_eng = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_eng);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const d: c_int = 128;
    const hc: c_int = 4;
    const saved_grants = try hy4_hc.encodeGrants(testing.allocator, hc, d);
    defer testing.allocator.free(saved_grants);
    defer {
        hy4_hc.forgetGrants();
        _ = hy4_hc.decodeGrants(saved_grants) catch {};
    }
    const planned_was = tp.shared().planned_size;
    tp.setPlannedSize(2);
    defer tp.setPlannedSize(planned_was);

    var w_ops: Ops = .{ .s = s };
    defer w_ops.deinit();
    const nw = try w_ops.zeros(&.{d}, .bfloat16);
    const w_mix: Mix = .{
        .fn_ = try w_ops.zeros(&.{ 2 * hc, hc * d }, .float32),
        .base = try w_ops.zeros(&.{2 * hc}, .float32),
        .scale = try w_ops.ones(&.{2}, .float32),
    };
    const attn: Attn = .{
        .q_a = Lin.dense(api.none),
        .q_a_norm = api.none,
        .q_b = Lin.dense(api.none),
        .kv_a = Lin.dense(api.none),
        .kv_a_norm = api.none,
        .kv_b = api.none,
        .gate = Lin.dense(api.none),
        .o = Lin.dense(try w_ops.zeros(&.{ d, d }, .bfloat16)),
        .post_norm = nw,
        .sinks = api.none,
    };
    const ag: AttnGeometry = .{
        .heads = 2,
        .nope = 32,
        .rope = 32,
        .latent = 32,
        .v = 64,
        .theta = 10000.0,
        .eps = 1e-6,
    };
    try api.evalAll(&.{ nw, w_mix.fn_, w_mix.base, w_mix.scale, attn.o.w });

    // 1. Reproduce the #604 failure mode: censusing only `.expand_norm` leaves `.expand` unprobed,
    //    so a subsequent dry recording of `expandWhole(.normed)` returns `Hy4HcWideUnprobed`.
    hy4_hc.forgetGrants();
    {
        hy4_hc.beginCensus();
        var done = false;
        defer if (!done) hy4_hc.abortCensus();
        {
            defer hy4_hc.stopCensus();
            var rec = plan.Recorder.begin(testing.allocator);
            defer rec.deinit();
            var driver: plan.Driver = .{ .gpa = testing.allocator };
            defer driver.deinit();
            try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
            defer core.endRecording() catch {};
            var o: Ops = .{ .s = s };
            defer o.deinit();
            const h = try o.zeros(&.{ 1, hc, d }, .float32);
            const post = try o.zeros(&.{ 1, hc }, .float32);
            const gated = try o.zeros(&.{ 1, d }, .bfloat16);
            var o_left: OLeft = .normed;
            const y = try outputWhole(&o, gated, attn, ag, &o_left);
            try testing.expect(o_left == .unnormed);
            _ = try expandWhole(&o, h, post, y, o_left, attn, ag.eps, w_mix, hc, 2.0, 1e-6, 1e-6, nw);
        }
        try hy4_hc.probeAndEndCensus(s);
        done = true;
    }
    {
        var rec = plan.Recorder.begin(testing.allocator);
        defer rec.deinit();
        var driver: plan.Driver = .{ .gpa = testing.allocator };
        defer driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
        defer core.endRecording() catch {};
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const h = try o.zeros(&.{ 2, hc, d }, .float32);
        const post = try o.zeros(&.{ 2, hc }, .float32);
        const y_f32 = try o.zeros(&.{ 2, d }, .float32);
        try expectError(error.Hy4HcWideUnprobed, expandWhole(&o, h, post, y_f32, .normed, attn, ag.eps, w_mix, hc, 2.0, 1e-6, 1e-6, nw));
    }

    // 2. Dual-form census (matching `Model.censusExpandWideForms`) latches `.plain`, `.expand` (f32),
    //    and `.expand_norm` (bf16 & f32) so dry solo & joined TP2 recordings never hit `Hy4HcWideUnprobed`.
    hy4_hc.forgetGrants();
    {
        hy4_hc.beginCensus();
        var done = false;
        defer if (!done) hy4_hc.abortCensus();
        {
            defer hy4_hc.stopCensus();
            var rec = plan.Recorder.begin(testing.allocator);
            defer rec.deinit();
            var driver: plan.Driver = .{ .gpa = testing.allocator };
            defer driver.deinit();
            try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
            defer core.endRecording() catch {};
            var o: Ops = .{ .s = s };
            defer o.deinit();
            const h = try o.zeros(&.{ 1, hc, d }, .float32);
            const post = try o.zeros(&.{ 1, hc }, .float32);
            const y_f32 = try o.zeros(&.{ 1, d }, .float32);
            const y_bf16 = try o.zeros(&.{ 1, d }, .bfloat16);
            _ = try mixNorm(&o, h, w_mix, hc, 2.0, 1e-6, 1e-6, nw);
            _ = try expandWhole(&o, h, post, y_f32, .normed, attn, ag.eps, w_mix, hc, 2.0, 1e-6, 1e-6, nw);
            _ = try expandNormMixNorm(&o, h, post, y_bf16, nw, ag.eps, w_mix, hc, 2.0, 1e-6, 1e-6, nw);
            _ = try expandNormMixNorm(&o, h, post, y_f32, nw, ag.eps, w_mix, hc, 2.0, 1e-6, 1e-6, nw);
        }
        try hy4_hc.probeAndEndCensus(s);
        done = true;
    }

    for ([_]c_int{ 1, 2, 4, 8 }) |rows| {
        var rec = plan.Recorder.begin(testing.allocator);
        defer rec.deinit();
        var driver: plan.Driver = .{ .gpa = testing.allocator };
        defer driver.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
        defer core.endRecording() catch {};
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const h = try o.zeros(&.{ rows, hc, d }, .float32);
        const post = try o.zeros(&.{ rows, hc }, .float32);
        const gated = try o.zeros(&.{ rows, d }, .bfloat16);
        const y_f32 = try o.zeros(&.{ rows, d }, .float32);
        const y_bf16 = try o.zeros(&.{ rows, d }, .bfloat16);
        _ = try mixNorm(&o, h, w_mix, hc, 2.0, 1e-6, 1e-6, nw);
        var o_left: OLeft = .normed;
        const y_tp = try outputWhole(&o, gated, attn, ag, &o_left);
        try testing.expect(o_left == .unnormed);
        _ = try expandWhole(&o, h, post, y_tp, o_left, attn, ag.eps, w_mix, hc, 2.0, 1e-6, 1e-6, nw);
        _ = try expandWhole(&o, h, post, y_f32, .normed, attn, ag.eps, w_mix, hc, 2.0, 1e-6, 1e-6, nw);
        _ = try expandNormMixNorm(&o, h, post, y_f32, nw, ag.eps, w_mix, hc, 2.0, 1e-6, 1e-6, nw);
        const fin = try finishSingleBack(&o, y_bf16, nw, ag.eps, .{
            .h = h,
            .post = post,
            .next = .{ .mix = w_mix, .n = hc, .magnitude = 2.0, .eps = 1e-6, .norm_eps = 1e-6, .norm_w = nw },
        });
        try testing.expect(fin.expanded and fin.next != null);
    }
}
