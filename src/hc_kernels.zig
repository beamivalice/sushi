//! The hyper-connection stage kernels (mix, collapse and norm, split, expand) Sushi Cooler's archs share. Each
//! launch takes a stream and returns arrays the caller frees.
const std = @import("std");
const shared_cell = @import("shared_cell.zig");
const shared_msl = @import("kernels/shared_msl.zig");
const mlx = @import("mlx.zig");
const metal_def = @import("metal_def.zig");
const nax_gate = @import("nax_gate.zig");

const A = mlx.mlx_array;
const Def = metal_def.Def;
const OutSpec = metal_def.OutSpec;
const Grid = metal_def.Grid;
const Tmpl = metal_def.Tmpl;
const TDtype = metal_def.TDtype;
const launch = metal_def.launch;

fn dim(x: A, axis: usize) usize {
    return @intCast(mlx.getShape(x)[axis]);
}

fn ci(v: usize) c_int {
    return @intCast(v);
}


/// A mix's index into the three scales (pre, post, comb) the checkpoint ships.
pub const HC_HEADER = shared_msl.hc.HC_HEADER;

/// `hcMixes`' projection: per row, the mixing logits of the flattened stream, rms-scaled, times scale plus base.
/// One threadgroup an R-row x M-mix tile, so each fn and stream load serves the tile; every (row, mix) dot keeps
/// `HC_STAGE_SOURCE`'s order (thread tid the terms k = tid + c * TG in c order, one simd sum, the simdgroups in
/// order), which is what makes the two agree to the bit.
pub const HC_MIX_SOURCE = shared_msl.hc.HC_MIX_SOURCE;

/// `HC_MIX_SOURCE` on the matrix units: a threadgroup takes 16 rows and every mix, its simdgroups a k range each of
/// 16 rows x 32 mix columns over 16-wide k steps, `fn` split into a high and a low half so the product keeps f32's
/// bits. The sums' order differs from the ALU kernel's.
pub const HC_MIX_NAX_SOURCE = shared_msl.hc.HC_MIX_NAX_SOURCE;

/// One hyper-connection stage as two kernels. The staggered collapse reads the PREVIOUS mix (`HC_PRE`), so in
/// `HC_STAGE_SOURCE` threadgroup 0 collapses and rms-norms the stream without waiting for this stage's mixes, while
/// threadgroups 1..MIX each take one mix's dot; the FFN side rebuilds the stream from the block output in every
/// threadgroup and threadgroup 0 stores it. The split (`HC_SPLIT_SOURCE`) is read only later, except where
/// `HC_STAGE_Z_SOURCE` derives the previous split itself.
const HC_STAGE_HEAD =
    \\#pragma clang fp contract(off)
    \\const uint role = threadgroup_position_in_grid.x;
    \\const int l = threadgroup_position_in_grid.y;
    \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int D = x_shape[2], N = fn_shape[1];
    \\#ifdef SUSHI_METALLIB
    \\constexpr int HC_CAP = 4;
    \\constexpr int ND_CAP = 32;
    \\#else
    \\constexpr int HC_CAP = HC;
    \\constexpr int ND_CAP = ND;
    \\#endif
    \\threadgroup float t_a[32], t_b[32];
    \\const device auto* xr = x + size_t(l) * HC * D;
    \\float v[HC_CAP][ND_CAP];
    \\
;

const HC_STAGE_LOOP =
    \\#pragma clang loop unroll(full)
    \\for (int c = 0; c < ND_CAP; ++c) {
    \\  if (c >= ND) break;
    \\  const int d = int(tid) + c * TG;
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < HC_CAP; ++i) { if (i >= HC) break; v[i][c] = 0.0f; }
;

/// The collapse weights are `cpre`.
const HC_COEF_PLAIN =
    \\#define HC_PRE(j) cpre[l * HC + (j)]
    \\
;

/// The previous split arrives as arrays.
const HC_COEF_ARRAYS = HC_COEF_PLAIN ++
    \\#define HC_POST(i) spost[l * HC + (i)]
    \\#define HC_COMB(j, i) scomb[l * HC * HC + (j) * HC + (i)]
    \\
;

/// The previous mixes `za` arrive unsplit: simdgroup 0 splits them into threadgroup memory.
const HC_COEF_Z =
    \\threadgroup float t_pre[HC_CAP], t_post[HC_CAP], t_comb[HC_CAP * HC_CAP];
    \\#define HC_PRE(j) t_pre[(j)]
    \\#define HC_POST(i) t_post[(i)]
    \\#define HC_COMB(j, i) t_comb[(j) * HC + (i)]
    \\#define HC_SPLIT_PRE(i, v) t_pre[(i)] = (v)
    \\#define HC_SPLIT_POST(i, v) t_post[(i)] = (v)
    \\#define HC_SPLIT_COMB(i, v) t_comb[(i)] = (v)
    \\if (sg == 0) {
    \\  const device float* zr = za + l * ((2 + HC) * HC);
++ "\n" ++ HC_SPLIT_BODY ++
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\
;

/// The stream is `x` itself.
const HC_STAGE_LOAD_PLAIN =
    \\  if (d < D) {
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < HC_CAP; ++i) { if (i >= HC) break; v[i][c] = float(xr[i * D + d]); }
    \\  }
    \\}
;

/// The stream is `hcExpand(x, y, previous split)`, rounded to T where the expand rounds it.
const HC_STAGE_LOAD_EXPAND =
    \\  if (d < D) {
    \\    float sv[HC_CAP];
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < HC_CAP; ++j) { if (j >= HC) break; sv[j] = float(xr[j * D + d]); }
    \\    const float yv = float(y[size_t(l) * D + d]);
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < HC_CAP; ++i) {
    \\      if (i >= HC) break;
    \\      float acc = 0.0f;
    \\      #pragma clang loop unroll(full)
    \\      for (int j = 0; j < HC_CAP; ++j) { if (j >= HC) break; acc = metal::fma(HC_COMB(j, i), sv[j], acc); }
    \\      const T o = T(metal::fma(HC_POST(i), yv, acc));
    \\      v[i][c] = float(o);
    \\      if (role == 0) x1[(size_t(l) * HC + i) * D + d] = o;
    \\    }
    \\  }
    \\}
;

const HC_STAGE_TAIL =
    \\if (role == 0) {
    \\  float cp[HC_CAP];
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < HC_CAP; ++j) { if (j >= HC) break; cp[j] = HC_PRE(j); }
    \\  float ss = 0.0f;
    \\  T hv[ND_CAP];
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < ND_CAP; ++c) {
    \\    if (c >= ND) break;
    \\    float h = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < HC_CAP; ++j) { if (j >= HC) break; h += cp[j] * v[j][c]; }
    \\    hv[c] = T(h);
    \\    ss += float(hv[c]) * float(hv[c]);
    \\  }
    \\  ss = metal::simd_sum(ss);
    \\  if (lane == 0) t_a[sg] = ss;
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float tot = 0.0f;
    \\  for (int g = 0; g < TG / 32; ++g) tot += t_a[g];
    \\  const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < ND_CAP; ++c) {
    \\    if (c >= ND) break;
    \\    const int d = int(tid) + c * TG;
    \\    if (d < D) h_out[size_t(l) * D + d] = w[d] * T(float(hv[c]) * inv);
    \\  }
    \\  return;
    \\}
    \\const int m = int(role) - 1;
    \\const device float* fr = fn + size_t(m) * N;
    \\float dd = 0.0f, sq = 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < HC_CAP; ++i) {
    \\  if (i >= HC) break;
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < ND_CAP; ++c) {
    \\    if (c >= ND) break;
    \\    const int d = int(tid) + c * TG;
    \\    const float u = v[i][c];
    \\    if (d < D) dd = metal::fma(u, fr[i * D + d], dd);
    \\    sq = metal::fma(u, u, sq);
    \\  }
    \\}
    \\dd = metal::simd_sum(dd); sq = metal::simd_sum(sq);
    \\if (lane == 0) { t_a[sg] = dd; t_b[sg] = sq; }
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (tid == 0) {
    \\  float a = 0.0f, b = 0.0f;
    \\  for (int g = 0; g < TG / 32; ++g) { a += t_a[g]; b += t_b[g]; }
    \\  z[l * ((2 + HC) * HC) + m] = a * metal::precise::rsqrt(b / float(N) + eps[0]) * scale[sushi_scale_at(m, HC)] + base[m];
    \\}
;

/// The hc split of the mixes `zr` (pre = sigmoid + eps, post = 2 sigmoid, Sinkhorn comb); one simdgroup a row, lane
/// a * HC + b holding comb[a][b] and each sum gathering its HC terms in the serial order. The includer declares
/// `lane` and `zr` and defines the stores `HC_SPLIT_PRE`, `HC_SPLIT_POST` and `HC_SPLIT_COMB`.
pub const HC_SPLIT_BODY = shared_msl.hc.HC_SPLIT_BODY;

/// The split of row `l` of `z` into the output arrays.
pub const HC_SPLIT_GLOBAL = shared_msl.hc.HC_SPLIT_GLOBAL;
pub const HC_SPLIT_SOURCE = shared_msl.hc.HC_SPLIT_SOURCE;

/// The hc split, then the stream collapsed with `cpre` (f32, rounded to T like `hcCollapse`) and rms-normed like
/// MLX's `rms_norm`. One threadgroup a row.
pub const HC_NORM_SOURCE =
    \\#pragma clang fp contract(off)
    \\const int l = threadgroup_position_in_grid.y;
    \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
    \\const int D = x_shape[2];
    \\if (sg == 0) {
++ "\n" ++ HC_SPLIT_GLOBAL ++ HC_SPLIT_BODY ++
    \\}
    \\float cp[8];
    \\for (int j = 0; j < HC; ++j) cp[j] = cpre[l * HC + j];
    \\float ss = 0.0f;
    \\for (int d = tid; d < D; d += TG) {
    \\  float h = 0.0f;
    \\  for (int j = 0; j < HC; ++j) h += cp[j] * float(x[(size_t(l) * HC + j) * D + d]);
    \\  const T hb = T(h);
    \\  h_out[size_t(l) * D + d] = hb;
    \\  ss += float(hb) * float(hb);
    \\}
    \\threadgroup float t_s[32];
    \\ss = metal::simd_sum(ss);
    \\if (thread_index_in_simdgroup == 0) t_s[sg] = ss;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\float tot = 0.0f;
    \\for (int g = 0; g < TG / 32; ++g) tot += t_s[g];
    \\const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
    \\for (int d = tid; d < D; d += TG) {
    \\  const size_t o = size_t(l) * D + d;
    \\  h_out[o] = w[d] * T(float(h_out[o]) * inv);
    \\}
;

pub const HC_STAGE_SOURCE = HC_STAGE_HEAD ++ HC_COEF_PLAIN ++ HC_STAGE_LOOP ++ HC_STAGE_LOAD_PLAIN ++ HC_STAGE_TAIL;
pub const HC_STAGE_X_SOURCE = HC_STAGE_HEAD ++ HC_COEF_ARRAYS ++ HC_STAGE_LOOP ++ HC_STAGE_LOAD_EXPAND ++ HC_STAGE_TAIL;
pub const HC_STAGE_Z_SOURCE = HC_STAGE_HEAD ++ HC_COEF_Z ++ HC_STAGE_LOOP ++ HC_STAGE_LOAD_EXPAND ++ HC_STAGE_TAIL;

var hc_mix_def = Def{ .name = "sushi_hc_mix", .ins = &.{ "x", "fn", "scale", "base", "eps" }, .outs = &.{"z"}, .source = HC_MIX_SOURCE, .header = HC_HEADER };
var hc_mix_nax_def = Def{ .name = "sushi_hc_mix_nax", .ins = &.{ "x", "fn", "scale", "base", "eps" }, .outs = &.{"z"}, .source = HC_MIX_NAX_SOURCE, .header = metal_def.NAX_HEADER ++ HC_HEADER };
var hc_stage_def = Def{ .name = "sushi_hc_stage", .ins = &.{ "x", "cpre", "w", "fn", "scale", "base", "eps" }, .outs = &.{ "h_out", "z" }, .source = HC_STAGE_SOURCE, .header = HC_HEADER };
var hc_stage_x_def = Def{ .name = "sushi_hc_stage_x", .ins = &.{ "x", "y", "spost", "scomb", "cpre", "w", "fn", "scale", "base", "eps" }, .outs = &.{ "h_out", "z", "x1" }, .source = HC_STAGE_X_SOURCE, .header = HC_HEADER };
var hc_stage_z_def = Def{ .name = "sushi_hc_stage_z", .ins = &.{ "x", "y", "za", "w", "fn", "scale", "base", "eps" }, .outs = &.{ "h_out", "z", "x1" }, .source = HC_STAGE_Z_SOURCE, .header = HC_HEADER };
var hc_split_def = Def{ .name = "sushi_hc_split", .ins = &.{ "z", "eps" }, .outs = &.{ "pre", "post", "comb" }, .source = HC_SPLIT_SOURCE };
var hc_norm_def = Def{ .name = "sushi_hc_norm", .ins = &.{ "z", "x", "cpre", "w", "eps" }, .outs = &.{ "pre", "post", "comb", "h_out" }, .source = HC_NORM_SOURCE };

/// `hcExpand`'s op chain as one pass: `out[k] = post[k] * y + sum_j comb[j, k] * x[j]`. The chain's f32 matmul is
/// TF32-class on a NAX GPU: both operands keep their top 10 mantissa bits (truncated), the four products are exact, and
/// the sum is `(p0 + p1) + (p2 + p3)`; a GPU whose matmul is true f32 fails the probe and keeps the chain. `COPY` sets
/// how a thread maps to output: one element (`k` from the grid's z), or all HC copies of one column.
pub const HC_EXPAND_SOURCE =
    \\#pragma clang fp contract(off)
    \\const int d = int(thread_position_in_grid.x), l = int(thread_position_in_grid.y);
    \\const int D = x_shape[2];
    \\if (d >= D) return;
    \\const size_t xo = size_t(l) * HC * D + d;
    \\float xv[HC];
    \\for (int j = 0; j < HC; ++j) xv[j] = as_type<float>(as_type<uint>(float(x[xo + size_t(j) * D])) & 0xFFFFE000u);
    \\const float yv = float(y[size_t(l) * D + d]);
    \\const int k0 = COPY ? int(thread_position_in_grid.z) : 0, k1 = COPY ? k0 + 1 : HC;
    \\for (int k = k0; k < k1; ++k) {
    \\  float p[HC];
    \\  for (int j = 0; j < HC; ++j) p[j] = as_type<float>(as_type<uint>(comb[l * HC * HC + j * HC + k]) & 0xFFFFE000u) * xv[j];
    \\  out[xo + size_t(k) * D] = T(post[l * HC + k] * yv + ((p[0] + p[1]) + (p[2] + p[3])));
    \\}
;

var hc_expand_def = Def{ .name = "sushi_hc_expand", .ins = &.{ "x", "y", "post", "comb" }, .outs = &.{"out"}, .source = HC_EXPAND_SOURCE };

/// Threads a hyper-connection threadgroup runs; an arch's probe halves it where the GPU caps register-heavy kernels lower.
pub const hc_tg_widest: usize = 1024;
pub const HcMixTile = struct { rows: usize, cols: usize };
pub const SharedState = struct {
    hc_tg: usize = hc_tg_widest,
    hc_mix_tile: HcMixTile = .{ .rows = 2, .cols = 12 },
};
pub const state_cell = shared_cell.Shared(SharedState, "hc_kernels_state", .{});
pub inline fn shared() *SharedState {
    return state_cell.get();
}

pub const HcWeights = struct { fn_w: A, scale: A, base: A };
pub const HcSplit = struct { pre: A, post: A, comb: A };
pub const HcStaged = struct { h: A, z: A, x1: A };
/// The previous mixes of a stage that expands: their split, or the mixes `z` it splits itself.
pub const HcPrev = union(enum) { split: HcSplit, z: struct { z: A, iters: usize } };
/// The stream `expand(x, y, previous post, previous comb)` that a stage rebuilds in place of `x` and collapses with the
/// previous pre; `y` in `x`'s dtype.
pub const HcExpand = struct { y: A, prev: HcPrev };

/// A decode-width stage: `h = rms(collapse(x, cpre))` and the mixes `z` `[L, mix]` of `x` (of the expanded stream
/// with `ex`, returned as `x1`). `dt` is `x`'s dtype, which the caller has read to cast `ex.y`: a dtype read is an FFI
/// call on the decode path. The caller frees `h`, `z`, and `x1` when `ex` is set (else `x1` is `x`).
pub fn stage(s: mlx.mlx_stream, dt: mlx.mlx_dtype, x: A, ex: ?HcExpand, cpre: A, norm_w: A, hw: HcWeights, eps: A) !HcStaged {
    const L = dim(x, 0);
    const hc = dim(x, 1);
    const D = dim(x, 2);
    const mix = dim(hw.fn_w, 0);
    const tg = shared().hc_tg;
    const nd = (D + tg - 1) / tg;
    if (hc == 0 or hc > 4 or nd == 0 or nd > 32 or tg < 32 or tg > 1024 or tg % 32 != 0) return error.UnsupportedHcGeometry;
    var o: [3]A = undefined;
    const outs3 = [_]OutSpec{
        .{ .shape = &.{ ci(L), ci(D) }, .dt = dt },
        .{ .shape = &.{ ci(L), ci(mix) }, .dt = .float32 },
        .{ .shape = mlx.getShape(x), .dt = dt },
    };
    const ints = [_]Tmpl{ .{ .name = "TG", .v = ci(tg) }, .{ .name = "HC", .v = ci(hc) }, .{ .name = "ND", .v = ci(nd) } };
    const dts = [_]TDtype{.{ .name = "T", .dt = dt }};
    if (ex) |e| {
        const grid: Grid = .{ (mix + 1) * tg, L, 1 };
        switch (e.prev) {
            .split => |sp| try launch(s, &hc_stage_x_def, &.{ x, e.y, sp.post, sp.comb, sp.pre, norm_w, hw.fn_w, hw.scale, hw.base, eps }, &outs3, grid, .{ tg, 1, 1 }, &ints, &dts, &o),
            .z => |p| {
                if (p.iters == 0) return error.UnsupportedHcGeometry;
                try launch(s, &hc_stage_z_def, &.{ x, e.y, p.z, norm_w, hw.fn_w, hw.scale, hw.base, eps }, &outs3, grid, .{ tg, 1, 1 }, &(ints ++ [_]Tmpl{.{ .name = "ITERS", .v = ci(p.iters) }}), &dts, &o);
            },
        }
        return .{ .h = o[0], .z = o[1], .x1 = o[2] };
    }
    try launch(s, &hc_stage_def, &.{ x, cpre, norm_w, hw.fn_w, hw.scale, hw.base, eps }, outs3[0..2], .{ (mix + 1) * tg, L, 1 }, .{ tg, 1, 1 }, &ints, &dts, o[0..2]);
    return .{ .h = o[0], .z = o[1], .x1 = x };
}

/// The split of mixes `z` `[L, (2 + hc) * hc]` (scale and base already applied).
pub fn splitZ(s: mlx.mlx_stream, z: A, hc: usize, iters: usize, eps: A) !HcSplit {
    const L = dim(z, 0);
    var o: [3]A = undefined;
    try launch(s, &hc_split_def, &.{ z, eps }, &.{
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc), ci(hc) }, .dt = .float32 },
    }, .{ 32, L, 1 }, .{ 32, 1, 1 }, &.{ .{ .name = "HC", .v = ci(hc) }, .{ .name = "ITERS", .v = ci(iters) } }, &.{}, &o);
    return .{ .pre = o[0], .post = o[1], .comb = o[2] };
}

/// The mixes `z` `[L, mix]` of the stream `x` `[L, hc, D]`, a tile of rows and mixes a threadgroup (wide blocks).
pub fn mixTiled(s: mlx.mlx_stream, x: A, hw: HcWeights, eps: A, tile: HcMixTile) !A {
    const L = dim(x, 0);
    const hc = dim(x, 1);
    const mix = dim(hw.fn_w, 0);
    const cols = if (tile.cols != 0 and mix % tile.cols == 0) tile.cols else 1;
    if (tile.rows == 0 or tile.rows > 4 or cols == 0 or cols > 12 or hc == 0 or hc > 8 or shared().hc_tg < 32 or shared().hc_tg % 32 != 0 or tile.rows * cols > shared().hc_tg) return error.UnsupportedHcGeometry;
    var o: [1]A = undefined;
    try launch(s, &hc_mix_def, &.{ x, hw.fn_w, hw.scale, hw.base, eps }, &.{.{ .shape = &.{ ci(L), ci(mix) }, .dt = .float32 }}, .{ mix / cols * shared().hc_tg, (L + tile.rows - 1) / tile.rows, 1 }, .{ shared().hc_tg, 1, 1 }, &.{
        .{ .name = "TG", .v = ci(shared().hc_tg) }, .{ .name = "R", .v = ci(tile.rows) }, .{ .name = "M", .v = ci(cols) }, .{ .name = "HC", .v = ci(hc) },
    }, &.{}, &o);
    return o[0];
}

/// Simdgroups a matrix-unit mix threadgroup splits the flattened stream over.
const hc_mix_nsg = 16;

/// Whether `mixNax` serves `hc` copies of `d` channels into `mix` mixes here: the stream splits into whole 16-wide k
/// steps a simdgroup, a tile's 32 columns hold every mix, and the GPU has the units.
pub fn mixNaxFits(hc: usize, d: usize, mix: usize) bool {
    return (hc * d) % (16 * hc_mix_nsg) == 0 and mix <= 32 and nax_gate.verifyQmmNaxAvailable();
}

/// The tiled mix on the matrix units for a bf16 stream (`mixNaxFits` must hold): the same mixes with the sums in
/// another order. A row's bytes do not depend on the block's width or on where the row sits in it.
pub fn mixNax(s: mlx.mlx_stream, x: A, hw: HcWeights, eps: A) !A {
    const L = dim(x, 0);
    const mix = dim(hw.fn_w, 0);
    const n = dim(hw.fn_w, 1);
    std.debug.assert(mlx.mlx_array_dtype(x) == .bfloat16 and n % (16 * hc_mix_nsg) == 0 and mix <= 32);
    var o: [1]A = undefined;
    try launch(s, &hc_mix_nax_def, &.{ x, hw.fn_w, hw.scale, hw.base, eps }, &.{.{ .shape = &.{ ci(L), ci(mix) }, .dt = .float32 }}, .{ (L + 15) / 16 * hc_mix_nsg * 32, 1, 1 }, .{ hc_mix_nsg * 32, 1, 1 }, &.{
        .{ .name = "NK", .v = ci(n) }, .{ .name = "NSG", .v = hc_mix_nsg }, .{ .name = "MIXN", .v = ci(mix) }, .{ .name = "HC", .v = ci(dim(x, 1)) },
    }, &.{.{ .name = "T", .dt = .bfloat16 }}, &o);
    return o[0];
}

/// The split of `z` and `h = rms(collapse(x, cpre))`, one threadgroup a row.
pub fn norm(s: mlx.mlx_stream, z: A, x: A, cpre: A, norm_w: A, iters: usize, eps: A) !struct { sp: HcSplit, h: A } {
    const L = dim(x, 0);
    const hc = dim(x, 1);
    const D = dim(x, 2);
    const dt = mlx.mlx_array_dtype(x);
    var o: [4]A = undefined;
    try launch(s, &hc_norm_def, &.{ z, x, cpre, norm_w, eps }, &.{
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(D) }, .dt = dt },
    }, .{ shared().hc_tg, L, 1 }, .{ shared().hc_tg, 1, 1 }, &.{ .{ .name = "TG", .v = ci(shared().hc_tg) }, .{ .name = "HC", .v = ci(hc) }, .{ .name = "ITERS", .v = ci(iters) } }, &.{.{ .name = "T", .dt = dt }}, &o);
    return .{ .sp = .{ .pre = o[0], .post = o[1], .comb = o[2] }, .h = o[3] };
}

/// The expand of four copies in one kernel, in `x`'s dtype: a thread an output element (`per_element`), or a column
/// writing all four copies.
pub fn expand(s: mlx.mlx_stream, x: A, y: A, post: A, comb: A, per_element: bool) !A {
    const L = dim(x, 0);
    const D = dim(x, 2);
    const dt = mlx.mlx_array_dtype(x);
    var o: [1]A = undefined;
    const grid: Grid = .{ (D + 255) / 256 * 256, L, if (per_element) 4 else 1 };
    try launch(s, &hc_expand_def, &.{ x, y, post, comb }, &.{.{ .shape = mlx.getShape(x), .dt = dt }}, grid, .{ 256, 1, 1 }, &.{ .{ .name = "HC", .v = 4 }, .{ .name = "COPY", .v = @intFromBool(per_element) } }, &.{.{ .name = "T", .dt = dt }}, &o);
    return o[0];
}

