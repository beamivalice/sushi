//! Fused Metal kernels of the deepseek_v41 decode and prefill path, each replacing a chain of MLX ops of
//! `dsv41_model.zig` (the composed path, which stays the reference of every test below).
//! Ported from mlx-serve's `deepseek_v41.zig` (MIT) and adapted to the original checkpoint layout: routed
//! experts are `mxfp4` banks with separate gate and up, the shared expert and the trunk are `mxfp8`.
const std = @import("std");
const builtin = @import("builtin");
const log = @import("../log.zig");
const mlx = @import("../mlx.zig");
const sc_mod = @import("dsv41_scope.zig");
const w_mod = @import("dsv41_weights.zig");
const qat_mod = @import("dsv41_qat.zig");
const nax_gate = @import("../nax_gate.zig");
const device = @import("sushi_device");
const metal_def = @import("../metal_def.zig");
pub const hck = @import("../hc_kernels.zig");
pub const sel = @import("../sparse_select.zig");

const A = sc_mod.A;
const Scope = sc_mod.Scope;
const dim = sc_mod.dim;
const ci = sc_mod.ci;

// ── launching ────────────────────────────────────────────────────────────

const Tmpl = metal_def.Tmpl;
const TDtype = metal_def.TDtype;
const OutSpec = metal_def.OutSpec;
const Def = metal_def.Def;
const Grid = metal_def.Grid;

fn launch(sc: *Scope, def: *Def, inputs: []const A, outs: []const OutSpec, grid: Grid, tg: Grid, ints: []const Tmpl, dts: []const TDtype, result: []A) !void {
    try metal_def.launch(sc.s, def, inputs, outs, grid, tg, ints, dts, result);
    try keepAll(sc, result);
}

fn launchCounted(sc: *Scope, def: *Def, inputs: []const A, outs: []const OutSpec, grid: Grid, tg: Grid, ints: []const Tmpl, dts: []const TDtype, result: []A) !void {
    try metal_def.launchCounted(sc.s, def, inputs, outs, grid, tg, ints, dts, result);
    try keepAll(sc, result);
}

fn f32Const(sc: *Scope, vals: []const f32) !A {
    return sc.floats(vals, &.{ci(vals.len)});
}

// ── routed and shared experts ────────────────────────────────────────────

/// Dot products of `R` rows of each of `NB` banks (`w0`/`s0`, then `w1`/`s1`) against `x` (K wide) on one
/// simdgroup, a lane taking packed words `lane, lane + 32, ...`. `FP4`: mxfp4 (e2m1 nibbles, eight a word, low
/// first); else mxfp8 (e4m3 bytes, four a word). One e8m0 scale per 32 columns; `rows` index every bank alike.
pub const EXPERT_HEADER =
    \\inline float dsv41_e2m1(uint n) {
    \\  const uint m = n & 7u, e = m >> 1, f = m & 1u;
    \\  const float v = e == 0u ? 0.5f * float(f) : (1.0f + 0.5f * float(f)) * float(1u << (e - 1u));
    \\  return (n & 8u) ? -v : v;
    \\}
    \\inline float dsv41_e4m3(uint b) {
    \\  const ushort v = ushort(b & 127u);
    \\  const ushort u = ushort((v << 7) | (((v + 1) >> 7) << 14) | ((b >> 7) << 15));
    \\  return float(as_type<half>(u)) * 256.0f;
    \\}
    \\inline float dsv41_e8m0(uint e) {
    \\  return as_type<float>(e == 0u ? 0x400000u : (e << 23));
    \\}
    \\template <int R, int NB, bool FP4, typename X>
    \\inline void dsv41_dots(const device uint32_t* w0, const device uint8_t* s0, const device uint32_t* w1, const device uint8_t* s1,
    \\                       thread const size_t* rows, const device X* x, int K, uint lane, thread float* acc) {
    \\  constexpr int VPW = FP4 ? 8 : 4;
    \\  const int KP = K / VPW, KG = K / 32, KW = K / VPW;
    \\  for (int i = 0; i < NB * R; ++i) acc[i] = 0.0f;
    \\  for (int pk = int(lane); pk < KP; pk += 32) {
    \\    const int kb = pk * VPW, gi = kb / 32;
    \\    float xp[VPW];
    \\    for (int i = 0; i < VPW; ++i) xp[i] = float(x[kb + i]);
    \\    for (int b = 0; b < NB; ++b) {
    \\      const device uint32_t* w = b == 0 ? w0 : w1;
    \\      const device uint8_t* sc = b == 0 ? s0 : s1;
    \\      for (int r = 0; r < R; ++r) {
    \\        const uint32_t q = w[rows[r] * KW + pk];
    \\        float d = 0.0f;
    \\        for (int i = 0; i < VPW; ++i) d += xp[i] * (FP4 ? dsv41_e2m1((q >> (4 * i)) & 15u) : dsv41_e4m3((q >> (8 * i)) & 255u));
    \\        acc[b * R + r] += dsv41_e8m0(uint(sc[rows[r] * KG + gi])) * d;
    \\      }
    \\    }
    \\  }
    \\  for (int i = 0; i < NB * R; ++i) acc[i] = metal::simd_sum(acc[i]);
    \\}
;

/// One token's routed gate and up (slots 0..TOPK-1, experts `inds`) and, as slot TOPK, the shared expert's; RPS
/// output rows a simdgroup. Each dot rounds to T where `gather_qmm` writes it, then the clamped SwiGLU times the
/// slot's routing weight (1 for the shared) in f32, rounded once to T.
pub const MOE_GU_SOURCE =
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = thread_position_in_grid.y * RPS, e = thread_position_in_grid.z;
    \\float a[2 * RPS];
    \\size_t rows[RPS];
    \\if (e < TOPK) {
    \\  for (int r = 0; r < RPS; ++r) rows[r] = size_t(inds[e]) * N + n0 + r;
    \\  dsv41_dots<RPS, 2, true>(gw, gs, uw, us, rows, x, K, lane, a);
    \\} else {
    \\  for (int r = 0; r < RPS; ++r) rows[r] = n0 + r;
    \\  dsv41_dots<RPS, 2, false>(sgw, sgs, suw, sus, rows, x, K, lane, a);
    \\}
    \\const float wt = e < TOPK ? wts[e] : 1.0f;
    \\if (lane == 0) for (int r = 0; r < RPS; ++r) {
    \\  float g = float(T(a[r])), u = float(T(a[RPS + r]));
    \\  if (lim[0] > 0.0f) { g = metal::min(g, lim[0]); u = metal::clamp(u, -lim[0], lim[0]); }
    \\  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
    \\  out[size_t(e) * N + n0 + r] = T((g * (g < 0.0f ? y : 1.0f - y)) * u * wt);
    \\}
;

/// One token's routed down projections summed in f32 in slot order, plus the shared expert's, rounded to T
/// where `moe` adds them, then the hyper-connection expand of the stream `res` into the new one; RPS rows a
/// simdgroup.
pub const MOE_DN_SOURCE =
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = thread_position_in_grid.y * RPS;
    \\float tot[RPS], a[RPS];
    \\size_t rows[RPS];
    \\for (int r = 0; r < RPS; ++r) tot[r] = 0.0f;
    \\for (int e = 0; e < TOPK; ++e) {
    \\  for (int r = 0; r < RPS; ++r) rows[r] = size_t(inds[e]) * N + n0 + r;
    \\  dsv41_dots<RPS, 1, true>(dw, ds, dw, ds, rows, x + size_t(e) * K, K, lane, a);
    \\  for (int r = 0; r < RPS; ++r) tot[r] += float(T(a[r]));
    \\}
    \\for (int r = 0; r < RPS; ++r) rows[r] = n0 + r;
    \\dsv41_dots<RPS, 1, false>(sdw, sds, sdw, sds, rows, x + size_t(TOPK) * K, K, lane, a);
    \\if (lane == 0) for (int r = 0; r < RPS; ++r) {
    \\  const uint d = n0 + r;
    \\  const float y = float(T(tot[r] + float(T(a[r]))));
    \\  for (int i = 0; i < HC; ++i) {
    \\    float acc = 0.0f;
    \\    for (int j = 0; j < HC; ++j) acc = metal::fma(comb[j * HC + i], float(res[j * N + d]), acc);
    \\    out[i * N + d] = T(metal::fma(post[i], y, acc));
    \\  }
    \\}
;

/// A prefill MoE call's SwiGLU, one element a thread: row `r` of the sorted gate and up gathers `g` and `u`
/// (`[n, N]`) times its routing weight, the f32 math of `clampedSwiglu` in its order, rounded once to T.
pub const MOE_ACT_SOURCE =
    \\const uint i = thread_position_in_grid.x;
    \\const uint row = i / N;
    \\if (row >= uint(g_shape[0])) return;
    \\float gv = float(g[i]), uv = float(u[i]);
    \\if (lim[0] > 0.0f) { gv = metal::min(gv, lim[0]); uv = metal::clamp(uv, -lim[0], lim[0]); }
    \\const float s = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
    \\out[i] = T(gv * (gv < 0.0f ? s : 1.0f - s) * uv * wts[row]);
;

/// A prefill MoE call's combine, one element a thread: the row's K sorted down rows (`inv` names them) summed in
/// f32 plus the shared expert, rounded once to T.
pub const MOE_COMBINE_SOURCE =
    \\const uint i = thread_position_in_grid.x;
    \\const uint row = i / D, c = i % D;
    \\if (row >= uint(sh_shape[0])) return;
    \\float acc = 0.0f;
    \\for (int j = 0; j < K; ++j) acc += float(dn[size_t(inv[row * K + j]) * D + c]);
    \\out[i] = T(acc + float(sh[i]));
;

var moe_gu_def = Def{ .name = "dsv41_moe_gu", .ins = &.{ "x", "gw", "gs", "uw", "us", "sgw", "sgs", "suw", "sus", "inds", "wts", "lim" }, .outs = &.{"out"}, .source = MOE_GU_SOURCE, .header = EXPERT_HEADER };
var moe_dn_def = Def{ .name = "dsv41_moe_dn", .ins = &.{ "x", "dw", "ds", "sdw", "sds", "inds", "res", "post", "comb" }, .outs = &.{"out"}, .source = MOE_DN_SOURCE, .header = EXPERT_HEADER };
var moe_act_def = Def{ .name = "dsv41_moe_act", .ins = &.{ "g", "u", "wts", "lim" }, .outs = &.{"out"}, .source = MOE_ACT_SOURCE };
var moe_combine_def = Def{ .name = "dsv41_moe_combine", .ins = &.{ "dn", "inv", "sh" }, .outs = &.{"out"}, .source = MOE_COMBINE_SOURCE };

/// Output rows a simdgroup in the decode MoE kernels.
const moe_rps = 2;

/// An mxfp4 bank (`w` u32 `[E, N, K / 8]`, `s` u8 `[E, N, K / 32]`) or an mxfp8 linear (`w` u32 `[N, K / 4]`).
pub const Quant = struct { w: A, s: A };

pub const Experts = struct { gate: Quant, up: Quant, down: Quant };
pub const SharedLins = struct { gate: Quant, up: Quant, down: Quant };

/// Whether the decode MoE kernels serve this geometry.
pub fn moeDecodeFits(k_in: usize, inter: usize) bool {
    return k_in > 0 and inter > 0 and k_in % 32 == 0 and inter % 32 == 0 and inter % moe_rps == 0 and k_in % moe_rps == 0;
}

/// The routed and shared SwiGLU activations of one token `x` `[1, K]`: `[topk + 1, inter]`, the last row the
/// shared expert's. `inds` `[topk]` int32 bank slots, `wts` `[topk]` f32.
pub fn moeGateUp(sc: *Scope, x: A, e: Experts, sh: SharedLins, inds: A, wts: A, limit: f32) !A {
    const K = dim(x, 1);
    const N = dim(e.gate.w, 1);
    const topk = dim(inds, 0);
    const dt = mlx.mlx_array_dtype(x);
    const lim = try f32Const(sc, &.{limit});
    var o: [1]A = undefined;
    try launch(sc, &moe_gu_def, &.{ x, e.gate.w, e.gate.s, e.up.w, e.up.s, sh.gate.w, sh.gate.s, sh.up.w, sh.up.s, inds, wts, lim }, &.{.{ .shape = &.{ ci(topk + 1), ci(N) }, .dt = dt }}, .{ 32, N / moe_rps, topk + 1 }, .{ 32, 1, 1 }, &.{
        .{ .name = "RPS", .v = moe_rps }, .{ .name = "K", .v = ci(K) }, .{ .name = "N", .v = ci(N) }, .{ .name = "TOPK", .v = ci(topk) },
    }, &.{.{ .name = "T", .dt = dt }}, &o);
    return o[0];
}

/// The new stream `[hc, D]` of one token: the routed down projections of `act` (from `moeGateUp`) and the
/// shared one summed, expanded into the stream `res` (`hc * D` values) by `post` `[hc]` and `comb` `[hc, hc]` (f32).
pub fn moeDownExpand(sc: *Scope, act: A, e: Experts, sh: SharedLins, inds: A, res: A, post: A, comb: A) !A {
    const K = dim(act, 1);
    const N = dim(e.down.w, 1);
    const topk = dim(inds, 0);
    const hc = mlx.mlx_array_size(res) / N;
    const dt = mlx.mlx_array_dtype(res);
    var o: [1]A = undefined;
    try launch(sc, &moe_dn_def, &.{ act, e.down.w, e.down.s, sh.down.w, sh.down.s, inds, res, post, comb }, &.{.{ .shape = &.{ ci(hc), ci(N) }, .dt = dt }}, .{ 32, N / moe_rps, 1 }, .{ 32, 1, 1 }, &.{
        .{ .name = "RPS", .v = moe_rps }, .{ .name = "K", .v = ci(K) }, .{ .name = "N", .v = ci(N) }, .{ .name = "TOPK", .v = ci(topk) }, .{ .name = "HC", .v = ci(hc) },
    }, &.{.{ .name = "T", .dt = dt }}, &o);
    return o[0];
}

/// One thread an output element, 256 a threadgroup.
fn flatLaunch(sc: *Scope, def: *Def, inputs: []const A, shape: []const c_int, dt: mlx.mlx_dtype, total: usize, ints: []const Tmpl) !A {
    var o: [1]A = undefined;
    try launch(sc, def, inputs, &.{.{ .shape = shape, .dt = dt }}, .{ (total + 255) / 256 * 256, 1, 1 }, .{ 256, 1, 1 }, ints, &.{.{ .name = "T", .dt = dt }}, &o);
    return o[0];
}

/// `silu(g) * u * w` of a sorted prefill gather: `g`, `u` `[n, 1, N]`, `wts` `[n]` f32.
pub fn moeAct(sc: *Scope, g: A, u: A, wts: A, limit: f32) !A {
    const n = dim(g, 0);
    const N = dim(g, 2);
    return flatLaunch(sc, &moe_act_def, &.{ g, u, wts, try f32Const(sc, &.{limit}) }, &.{ ci(n), 1, ci(N) }, mlx.mlx_array_dtype(g), n * N, &.{.{ .name = "N", .v = ci(N) }});
}

/// The rows' routed sums and shared expert: `dn` `[n, D]` sorted down rows, `inv` `[n]` the rank of each
/// (row, slot) pair in the sort, `sh` `[L, D]`.
pub fn moeCombine(sc: *Scope, dn: A, inv: A, sh: A, k: usize) !A {
    const L = dim(sh, 0);
    const D = dim(sh, 1);
    return flatLaunch(sc, &moe_combine_def, &.{ dn, inv, sh }, &.{ ci(L), ci(D) }, mlx.mlx_array_dtype(sh), L * D, &.{ .{ .name = "D", .v = ci(D) }, .{ .name = "K", .v = ci(k) } });
}

// ── router, top-k, dense f32 ─────────────────────────────────────────────

/// Router logits `[L, E]` in f32 from rows `x`: one threadgroup an expert; its `SGS` simdgroups split
/// the K range (`D=5120` needs 5 vector steps per lane at `SGS=4`, not 20), each simdgroup reduces its
/// partials with `simd_sum`, and one thread writes the 4-way threadgroup sum per row (up to 8 rows per
/// threadgroup, walked once per weight row). The threadgroup count is `E` (384 for the router), filling
/// a 64-core GPU at ~6 threadgroups per core with 128 B of threadgroup SRAM.
pub const GATE_SOURCE =
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const int e = int(threadgroup_position_in_grid.x);
    \\const int l0 = int(threadgroup_position_in_grid.y) * 8;
    \\const int L = x_shape[0], E = w_shape[0], D = w_shape[1];
    \\if (e >= E || l0 >= L) return;
    \\const int nr = metal::min(8, L - l0);
    \\using XElem = metal::remove_const_t<metal::remove_addrspace_t<metal::remove_reference_t<decltype(x[0])>>>;
    \\using WElem = metal::remove_const_t<metal::remove_addrspace_t<metal::remove_reference_t<decltype(w[0])>>>;
    \\const device WElem* wr = w + size_t(e) * D;
    \\const int k0 = int(sg) * 256;
    \\threadgroup float t_part[4][8];
    \\if (nr == 1) {
    \\  const device XElem* xr = x + size_t(l0) * D;
    \\  float acc = 0.0f;
    \\  for (int k = k0 + int(lane) * 8; k < D; k += SGS * 256) {
    \\    const metal::vec<XElem, 4> x0 = *(const device metal::vec<XElem, 4>*)(xr + k);
    \\    const metal::vec<XElem, 4> x1 = *(const device metal::vec<XElem, 4>*)(xr + k + 4);
    \\    const metal::vec<WElem, 4> w0 = *(const device metal::vec<WElem, 4>*)(wr + k);
    \\    const metal::vec<WElem, 4> w1 = *(const device metal::vec<WElem, 4>*)(wr + k + 4);
    \\    acc += float(x0.x) * float(w0.x);
    \\    acc += float(x0.y) * float(w0.y);
    \\    acc += float(x0.z) * float(w0.z);
    \\    acc += float(x0.w) * float(w0.w);
    \\    acc += float(x1.x) * float(w1.x);
    \\    acc += float(x1.y) * float(w1.y);
    \\    acc += float(x1.z) * float(w1.z);
    \\    acc += float(x1.w) * float(w1.w);
    \\  }
    \\  acc = metal::simd_sum(acc);
    \\  if (lane == 0u) t_part[sg][0] = acc;
    \\} else {
    \\  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    \\  for (int k = k0 + int(lane) * 8; k < D; k += SGS * 256) {
    \\    const metal::vec<WElem, 4> w0 = *(const device metal::vec<WElem, 4>*)(wr + k);
    \\    const metal::vec<WElem, 4> w1 = *(const device metal::vec<WElem, 4>*)(wr + k + 4);
    \\    const float fw0x = float(w0.x), fw0y = float(w0.y), fw0z = float(w0.z), fw0w = float(w0.w);
    \\    const float fw1x = float(w1.x), fw1y = float(w1.y), fw1z = float(w1.z), fw1w = float(w1.w);
    \\    if (nr > 0) {
    \\      const metal::vec<XElem, 4> x0 = *(const device metal::vec<XElem, 4>*)(x + size_t(l0) * D + k);
    \\      const metal::vec<XElem, 4> x1 = *(const device metal::vec<XElem, 4>*)(x + size_t(l0) * D + k + 4);
    \\      a0 += float(x0.x) * fw0x; a0 += float(x0.y) * fw0y; a0 += float(x0.z) * fw0z; a0 += float(x0.w) * fw0w;
    \\      a0 += float(x1.x) * fw1x; a0 += float(x1.y) * fw1y; a0 += float(x1.z) * fw1z; a0 += float(x1.w) * fw1w;
    \\    }
    \\    if (nr > 1) {
    \\      const metal::vec<XElem, 4> x0 = *(const device metal::vec<XElem, 4>*)(x + size_t(l0 + 1) * D + k);
    \\      const metal::vec<XElem, 4> x1 = *(const device metal::vec<XElem, 4>*)(x + size_t(l0 + 1) * D + k + 4);
    \\      a1 += float(x0.x) * fw0x; a1 += float(x0.y) * fw0y; a1 += float(x0.z) * fw0z; a1 += float(x0.w) * fw0w;
    \\      a1 += float(x1.x) * fw1x; a1 += float(x1.y) * fw1y; a1 += float(x1.z) * fw1z; a1 += float(x1.w) * fw1w;
    \\    }
    \\    if (nr > 2) {
    \\      const metal::vec<XElem, 4> x0 = *(const device metal::vec<XElem, 4>*)(x + size_t(l0 + 2) * D + k);
    \\      const metal::vec<XElem, 4> x1 = *(const device metal::vec<XElem, 4>*)(x + size_t(l0 + 2) * D + k + 4);
    \\      a2 += float(x0.x) * fw0x; a2 += float(x0.y) * fw0y; a2 += float(x0.z) * fw0z; a2 += float(x0.w) * fw0w;
    \\      a2 += float(x1.x) * fw1x; a2 += float(x1.y) * fw1y; a2 += float(x1.z) * fw1z; a2 += float(x1.w) * fw1w;
    \\    }
    \\    if (nr > 3) {
    \\      const metal::vec<XElem, 4> x0 = *(const device metal::vec<XElem, 4>*)(x + size_t(l0 + 3) * D + k);
    \\      const metal::vec<XElem, 4> x1 = *(const device metal::vec<XElem, 4>*)(x + size_t(l0 + 3) * D + k + 4);
    \\      a3 += float(x0.x) * fw0x; a3 += float(x0.y) * fw0y; a3 += float(x0.z) * fw0z; a3 += float(x0.w) * fw0w;
    \\      a3 += float(x1.x) * fw1x; a3 += float(x1.y) * fw1y; a3 += float(x1.z) * fw1z; a3 += float(x1.w) * fw1w;
    \\    }
    \\    if (nr > 4) {
    \\      const metal::vec<XElem, 4> x0 = *(const device metal::vec<XElem, 4>*)(x + size_t(l0 + 4) * D + k);
    \\      const metal::vec<XElem, 4> x1 = *(const device metal::vec<XElem, 4>*)(x + size_t(l0 + 4) * D + k + 4);
    \\      a4 += float(x0.x) * fw0x; a4 += float(x0.y) * fw0y; a4 += float(x0.z) * fw0z; a4 += float(x0.w) * fw0w;
    \\      a4 += float(x1.x) * fw1x; a4 += float(x1.y) * fw1y; a4 += float(x1.z) * fw1z; a4 += float(x1.w) * fw1w;
    \\    }
    \\    if (nr > 5) {
    \\      const metal::vec<XElem, 4> x0 = *(const device metal::vec<XElem, 4>*)(x + size_t(l0 + 5) * D + k);
    \\      const metal::vec<XElem, 4> x1 = *(const device metal::vec<XElem, 4>*)(x + size_t(l0 + 5) * D + k + 4);
    \\      a5 += float(x0.x) * fw0x; a5 += float(x0.y) * fw0y; a5 += float(x0.z) * fw0z; a5 += float(x0.w) * fw0w;
    \\      a5 += float(x1.x) * fw1x; a5 += float(x1.y) * fw1y; a5 += float(x1.z) * fw1z; a5 += float(x1.w) * fw1w;
    \\    }
    \\    if (nr > 6) {
    \\      const metal::vec<XElem, 4> x0 = *(const device metal::vec<XElem, 4>*)(x + size_t(l0 + 6) * D + k);
    \\      const metal::vec<XElem, 4> x1 = *(const device metal::vec<XElem, 4>*)(x + size_t(l0 + 6) * D + k + 4);
    \\      a6 += float(x0.x) * fw0x; a6 += float(x0.y) * fw0y; a6 += float(x0.z) * fw0z; a6 += float(x0.w) * fw0w;
    \\      a6 += float(x1.x) * fw1x; a6 += float(x1.y) * fw1y; a6 += float(x1.z) * fw1z; a6 += float(x1.w) * fw1w;
    \\    }
    \\    if (nr > 7) {
    \\      const metal::vec<XElem, 4> x0 = *(const device metal::vec<XElem, 4>*)(x + size_t(l0 + 7) * D + k);
    \\      const metal::vec<XElem, 4> x1 = *(const device metal::vec<XElem, 4>*)(x + size_t(l0 + 7) * D + k + 4);
    \\      a7 += float(x0.x) * fw0x; a7 += float(x0.y) * fw0y; a7 += float(x0.z) * fw0z; a7 += float(x0.w) * fw0w;
    \\      a7 += float(x1.x) * fw1x; a7 += float(x1.y) * fw1y; a7 += float(x1.z) * fw1z; a7 += float(x1.w) * fw1w;
    \\    }
    \\  }
    \\  if (nr > 0) { const float v = metal::simd_sum(a0); if (lane == 0u) t_part[sg][0] = v; }
    \\  if (nr > 1) { const float v = metal::simd_sum(a1); if (lane == 0u) t_part[sg][1] = v; }
    \\  if (nr > 2) { const float v = metal::simd_sum(a2); if (lane == 0u) t_part[sg][2] = v; }
    \\  if (nr > 3) { const float v = metal::simd_sum(a3); if (lane == 0u) t_part[sg][3] = v; }
    \\  if (nr > 4) { const float v = metal::simd_sum(a4); if (lane == 0u) t_part[sg][4] = v; }
    \\  if (nr > 5) { const float v = metal::simd_sum(a5); if (lane == 0u) t_part[sg][5] = v; }
    \\  if (nr > 6) { const float v = metal::simd_sum(a6); if (lane == 0u) t_part[sg][6] = v; }
    \\  if (nr > 7) { const float v = metal::simd_sum(a7); if (lane == 0u) t_part[sg][7] = v; }
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (sg == 0u && lane < uint(nr)) {
    \\  logits[size_t(l0 + int(lane)) * E + e] = t_part[0][lane] + t_part[1][lane] + t_part[2][lane] + t_part[3][lane];
    \\}
;

/// One row a threadgroup, one expert a thread: sqrt-softplus scores, the bias-picked top K (lowest index on ties),
/// their scores normalized (NORM) and scaled by scal[0].
pub const ROUTE_SOURCE = "\n#define ROUTE_SLOT(i, e)\n" ++ ROUTE_BODY;

/// `ROUTE_SOURCE` that also writes `local[i] = map[pick]` beside each pick: a resident layer's slot of the expert.
pub const ROUTE_SLOTS_SOURCE = "\n#define ROUTE_SLOT(i, e) local[i] = map[e]\n" ++ ROUTE_BODY;

const ROUTE_BODY =
    \\const int e = thread_position_in_threadgroup.x, l = threadgroup_position_in_grid.y;
    \\const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int E = logits_shape[1];
    \\#ifdef SUSHI_METALLIB
    \\threadgroup float t_s[1024], t_cv[32 * 32];
    \\threadgroup int t_pick[32], t_ci[32 * 32];
    \\#else
    \\threadgroup float t_s[1024], t_cv[32 * K];
    \\threadgroup int t_pick[K], t_ci[32 * K];
    \\#endif
    \\float s = 0.0f, v = -INFINITY;
    \\bool avail = (e < E);
    \\if (avail) {
    \\  const float z = logits[size_t(l) * E + e];
    \\  const float y = metal::exp(-metal::abs(z)), yp = 1.0f + y;
    \\  const float lp = yp == 1.0f ? y : y * (metal::log(yp) / (yp - 1.0f));
    \\  s = metal::sqrt(metal::max(z, 0.0f) + lp);
    \\  v = s + bias[(bias_shape[0] == 1 ? 0 : l) * E + e];
    \\  t_s[e] = s;
    \\}
    \\if (e < K) t_pick[e] = 0;
    \\// A simdgroup's K best, best first, need no barrier; a candidate's place among them all is its pick.
    \\for (int r = 0; r < K; ++r) {
    \\  const bool has_ord = avail && !metal::isnan(v);
    \\  float bv = -INFINITY;
    \\  int bi = 0x7fffffff;
    \\  if (metal::simd_any(has_ord)) {
    \\    bv = metal::simd_max(has_ord ? v : -INFINITY);
    \\    bi = metal::simd_min((has_ord && v == bv) ? e : 0x7fffffff);
    \\  } else if (metal::simd_any(avail)) {
    \\    bi = metal::simd_min(avail ? e : 0x7fffffff);
    \\    bv = NAN;
    \\  }
    \\  if (lane == 0u) { t_cv[sg * K + r] = bv; t_ci[sg * K + r] = bi; }
    \\  if (e == bi) avail = false;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const int nc = int((threads_per_threadgroup.x + 31) / 32) * K;
    \\if (nc <= 128) {
    \\  if (sg == 0u) {
    \\    float lv[4];
    \\    int li[4];
    \\    #pragma clang loop unroll(full)
    \\    for (int c = 0; c < 4; ++c) {
    \\      const int j = int(lane) + c * 32;
    \\      const bool ok = j < nc && t_ci[j] != 0x7fffffff;
    \\      lv[c] = ok ? t_cv[j] : -INFINITY;
    \\      li[c] = ok ? t_ci[j] : 0x7fffffff;
    \\    }
    \\    float sum = 0.0f;
    \\    for (int r = 0; r < K; ++r) {
    \\      float mv = -INFINITY;
    \\      int mi = 0x7fffffff;
    \\      bool m_ord = false;
    \\      #pragma clang loop unroll(full)
    \\      for (int c = 0; c < 4; ++c) {
    \\        const int ci = li[c];
    \\        if (ci == 0x7fffffff) continue;
    \\        const float cv = lv[c];
    \\        const bool c_ord = !metal::isnan(cv);
    \\        bool better = false;
    \\        if (mi == 0x7fffffff) {
    \\          better = true;
    \\        } else if (c_ord != m_ord) {
    \\          better = c_ord;
    \\        } else if (c_ord) {
    \\          better = (cv > mv) || (cv == mv && ci < mi);
    \\        } else {
    \\          better = (ci < mi);
    \\        }
    \\        if (better) { mv = cv; mi = ci; m_ord = c_ord; }
    \\      }
    \\      int bi = 0x7fffffff;
    \\      if (metal::simd_any(m_ord)) {
    \\        const float bv = metal::simd_max(m_ord ? mv : -INFINITY);
    \\        bi = metal::simd_min((m_ord && mv == bv) ? mi : 0x7fffffff);
    \\      } else if (metal::simd_any(mi != 0x7fffffff)) {
    \\        bi = metal::simd_min(mi);
    \\      }
    \\      if (lane == 0u) { t_pick[r] = bi; if (bi >= 0 && bi < E) sum += t_s[bi]; }
    \\      #pragma clang loop unroll(full)
    \\      for (int c = 0; c < 4; ++c) { if (li[c] == bi) { lv[c] = -INFINITY; li[c] = 0x7fffffff; } }
    \\    }
    \\    if (lane == 0u) {
    \\      const float div = NORM ? sum + 1e-20f : 1.0f;
    \\      for (int r = 0; r < K; ++r) {
    \\        const int p = t_pick[r];
    \\        const int ps = (p >= 0 && p < E) ? p : 0;
    \\        idx[l * K + r] = uint(ps);
    \\        ROUTE_SLOT(l * K + r, ps);
    \\        wts[l * K + r] = (p >= 0 && p < E ? t_s[p] : 0.0f) / div * scal[0];
    \\      }
    \\    }
    \\  }
    \\  return;
    \\}
    \\if (e < nc) {
    \\  const float cv = t_cv[e];
    \\  const int ci = t_ci[e];
    \\  if (ci != 0x7fffffff) {
    \\    const bool c_ord = !metal::isnan(cv);
    \\    int place = 0;
    \\    for (int j = 0; j < nc; ++j) {
    \\      const int ui = t_ci[j];
    \\      if (ui == 0x7fffffff) continue;
    \\      const float u = t_cv[j];
    \\      const bool u_ord = !metal::isnan(u);
    \\      bool u_better = false;
    \\      if (u_ord != c_ord) {
    \\        u_better = u_ord;
    \\      } else if (u_ord) {
    \\        u_better = (u > cv) || (u == cv && (ui < ci || (ui == ci && j < e)));
    \\      } else {
    \\        u_better = (ui < ci) || (ui == ci && j < e);
    \\      }
    \\      place += u_better ? 1 : 0;
    \\    }
    \\    if (place < K) t_pick[place] = ci;
    \\  }
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (e == 0) {
    \\  float sum = 0.0f;
    \\  for (int r = 0; r < K; ++r) { const int p = t_pick[r]; if (p >= 0 && p < E) sum += t_s[p]; }
    \\  const float div = NORM ? sum + 1e-20f : 1.0f;
    \\  for (int r = 0; r < K; ++r) {
    \\    const int p = t_pick[r];
    \\    const int ps = (p >= 0 && p < E) ? p : 0;
    \\    idx[l * K + r] = uint(ps);
    \\    ROUTE_SLOT(l * K + r, ps);
    \\    wts[l * K + r] = (p >= 0 && p < E ? t_s[p] : 0.0f) / div * scal[0];
    \\  }
    \\}
;

/// Address-space-agnostic vector loads (`device` on engine and large MLX buffers; `constant` on small MLX buffers).
pub const VEC_LOAD_HEADER: [:0]const u8 =
    \\template <typename V> inline metal::vec<V, 2> dsv41_ld2(const device V* p) { return *(const device metal::vec<V, 2>*)p; }
    \\template <typename V> inline metal::vec<V, 2> dsv41_ld2(const constant V* p) { return *(const constant metal::vec<V, 2>*)p; }
    \\template <typename V> inline metal::vec<V, 4> dsv41_ld4(const device V* p) { return *(const device metal::vec<V, 4>*)p; }
    \\template <typename V> inline metal::vec<V, 4> dsv41_ld4(const constant V* p) { return *(const constant metal::vec<V, 4>*)p; }
    \\template <typename V> inline metal::vec<V, 8> dsv41_ld8(const device V* p) { return *(const device metal::vec<V, 8>*)p; }
    \\template <typename V> inline metal::vec<V, 8> dsv41_ld8(const constant V* p) { return *(const constant metal::vec<V, 8>*)p; }
    \\template <typename V> inline uint4 dsv41_ld_u4(const device V* p) { return *(const device uint4*)p; }
    \\template <typename V> inline uint4 dsv41_ld_u4(const constant V* p) { return *(const constant uint4*)p; }
    \\template <typename V> inline ushort dsv41_ld_u16_at(const device V* p, size_t i) { return ((const device ushort*)p)[i]; }
    \\template <typename V> inline ushort dsv41_ld_u16_at(const constant V* p, size_t i) { return ((const constant ushort*)p)[i]; }
    \\inline ushort dsv41_ld_u16(const device uchar* p) { return *(const device ushort*)p; }
    \\inline ushort dsv41_ld_u16(const constant uchar* p) { return *(const constant ushort*)p; }
    \\inline uint dsv41_ld_u32(const device uchar* p) { return *(const device uint*)p; }
    \\inline uint dsv41_ld_u32(const constant uchar* p) { return *(const constant uint*)p; }
    \\
;

/// `x` [L, K] times dense rows `w` [N, K] (any float dtypes) in f32, RPS rows a simdgroup with vectorized `vec<4>`
/// loads: the product the reference computes after widening w, rounded once to OT. A row's sum never depends on L.
pub const DENSE_F32X_SOURCE =
    \\const uint lane = thread_index_in_simdgroup;
    \\const int n0 = int(threadgroup_position_in_grid.y) * RPS;
    \\const int l = int(threadgroup_position_in_grid.z);
    \\const int K = x_shape[1], N = w_shape[0];
    \\const size_t x_off = size_t(l) * K;
    \\if (RPS == 1) {
    \\  if (n0 >= N) return;
    \\  const size_t w_off = size_t(n0) * K;
    \\  float acc = 0.0f;
    \\  for (int k = int(lane) * 4; k < K; k += 128) {
    \\    const auto xv = dsv41_ld4(x + x_off + k);
    \\    const auto wv = dsv41_ld4(w + w_off + k);
    \\    acc += float(xv.x) * float(wv.x) + float(xv.y) * float(wv.y) + float(xv.z) * float(wv.z) + float(xv.w) * float(wv.w);
    \\  }
    \\  const float v = metal::simd_sum(acc);
    \\  if (lane == 0u) out[size_t(l) * N + n0] = OT(v);
    \\  return;
    \\}
    \\float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    \\for (int k = int(lane) * 4; k < K; k += 128) {
    \\  const auto xv = dsv41_ld4(x + x_off + k);
    \\  const float x0 = float(xv.x), x1 = float(xv.y), x2 = float(xv.z), x3 = float(xv.w);
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < 4; ++r) {
    \\    if (r < RPS && n0 + r < N) {
    \\      const auto wv = dsv41_ld4(w + size_t(n0 + r) * K + k);
    \\      acc[r] += x0 * float(wv.x) + x1 * float(wv.y) + x2 * float(wv.z) + x3 * float(wv.w);
    \\    }
    \\  }
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < 4; ++r) {
    \\  if (r < RPS) {
    \\    const float v = metal::simd_sum(acc[r]);
    \\    if (lane == 0u && n0 + r < N) out[size_t(l) * N + n0 + r] = OT(v);
    \\  }
    \\}
;

/// `ROUTE_SOURCE` beside the hc split of the row's mixes `z` (`HC_SPLIT_BODY`), which the router does not wait for or
/// feed: the grid's second threadgroup of a row is the split, so the two run on different cores as two launches did.
const ROUTE_SPLIT_PRE =
    \\if (threadgroup_position_in_grid.x == 1u) {
    \\#pragma clang fp contract(off)
    \\  if (simdgroup_index_in_threadgroup != 0u) return;
    \\  const int l = threadgroup_position_in_grid.y;
++ "\n" ++ HC_SPLIT_GLOBAL ++ HC_SPLIT_BODY ++
    \\  return;
    \\}
;

pub const ROUTE_SPLIT_SOURCE = ROUTE_SPLIT_PRE ++ ROUTE_SOURCE;
pub const ROUTE_SPLIT_SLOTS_SOURCE = ROUTE_SPLIT_PRE ++ ROUTE_SLOTS_SOURCE;

var gate_def = Def{ .name = "dsv41_gate", .ins = &.{ "x", "w" }, .outs = &.{"logits"}, .source = GATE_SOURCE };

/// Wide NAX router logits `[L, E]` f32 from `x` `[L, D]` bf16 and `w` `[E, D]` bf16:
/// 4 simdgroups (`128` threads) tile `BM=64 x BN=64` outputs (`32x32` per SG) over `BK=64` K-steps via
/// `matmul2d(32, 32, 64, false, true, false, multiply_accumulate)` (exact bf16*bf16 products accumulated in FP32).
/// Full tiles stream directly from device tensors (zero TG staging, zero K-loop barriers); a short last row tile
/// stages only zero-padded X in TG (8 KiB) and streams W, keeping the identical BK=64 K-reduction so every row is
/// width-invariant bit-for-bit. Expert or K tails (`E % 64`, `D % 64`, independent of `L`) take a KT=32 staged walk.
pub const GATE_LOGITS_NAX_SOURCE: [:0]const u8 =
    \\constexpr int BM = 64, BN = 64, BK = 64;
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const int e0 = int(threadgroup_position_in_grid.x) * BN;
    \\const int l0 = int(threadgroup_position_in_grid.y) * BM;
    \\const int L = x_shape[0], D = x_shape[1], E = w_shape[0];
    \\const int sg_m = int(sg >> 1), sg_n = int(sg & 1);
    \\constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    \\    32, 32, BK, false, true, false,
    \\    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    \\if (l0 + BM <= L && e0 + BN <= E && (D & (BK - 1)) == 0) {
    \\  auto dev_x = (device bfloat*)(x + size_t(l0 + sg_m * 32) * D);
    \\  auto dev_w = (device bfloat*)(w + size_t(e0 + sg_n * 32) * D);
    \\  using DT = metal::tensor<device bfloat, metal::extents<int, BK, 32>, metal::tensor_inline>;
    \\  auto acc = op.template get_destination_cooperative_tensor<DT, DT, float>();
    \\  #pragma clang loop unroll(full)
    \\  for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    \\  for (int k = 0; k < D; k += BK) {
    \\    auto sa = metal::tensor(dev_x + k, metal::extents<int, BK, 32>{}, metal::array<int, 2>{1, D});
    \\    auto sb = metal::tensor(dev_w + k, metal::extents<int, BK, 32>{}, metal::array<int, 2>{1, D});
    \\    op.run(sa, sb, acc);
    \\  }
    \\  auto dev_out = metal::tensor(logits + size_t(l0 + sg_m * 32) * E + e0 + sg_n * 32, metal::extents<int, 32, 32>{}, metal::array<int, 2>{1, E});
    \\  acc.store(dev_out);
    \\  return;
    \\}
    \\// The served expert and K dimensions are full tiles. Only pad X on
    \\// the final row tile, keeping the same K walk and streaming W directly.
    \\auto store_edge = [](thread auto& tile, device float* out, int row, int col, int rows, int cols) {
    \\  for (ushort i = 0; i < tile.get_capacity(); ++i) {
    \\    if (!tile.is_valid_element(i)) continue;
    \\    const auto c = tile.get_multidimensional_index(i);
    \\    const int r = row + c[1], e = col + c[0];
    \\    if (r < rows && e < cols) out[size_t(r) * cols + e] = tile[i];
    \\  }
    \\};
    \\alignas(16) threadgroup bfloat ta[BM * BK];
    \\if (e0 + BN <= E && (D & (BK - 1)) == 0) {
    \\  auto sa = metal::tensor(ta + sg_m * 32 * BK, metal::extents<int, BK, 32>{});
    \\  auto dev_w = (device bfloat*)(w + size_t(e0 + sg_n * 32) * D);
    \\  using DT = metal::tensor<device bfloat, metal::extents<int, BK, 32>, metal::tensor_inline>;
    \\  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(sa)>, DT, float>();
    \\  #pragma clang loop unroll(full)
    \\  for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    \\  const int col = int(tid & 7) * 8;
    \\  for (int k = 0; k < D; k += BK) {
    \\    #pragma clang loop unroll(full)
    \\    for (int rr = 0; rr < 4; ++rr) {
    \\      const int r = int(tid >> 3) + rr * 16;
    \\      *(threadgroup uint4*)(ta + r * BK + col) = l0 + r < L ? dsv41_ld_u4(x + size_t(l0 + r) * D + k + col) : uint4(0u);
    \\    }
    \\    auto sb = metal::tensor(dev_w + k, metal::extents<int, BK, 32>{}, metal::array<int, 2>{1, D});
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    op.run(sa, sb, acc);
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  }
    \\  store_edge(acc, logits, l0 + sg_m * 32, e0 + sg_n * 32, L, E);
    \\  return;
    \\}
    \\// Expert or K tails stage two 64x32 panels. D is a multiple of eight, so
    \\// every vector is entirely in bounds or entirely padding.
    \\constexpr int KT = 32;
    \\constexpr auto edge_desc = mpp::tensor_ops::matmul2d_descriptor(
    \\    32, 32, KT, false, true, false,
    \\    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<edge_desc, metal::execution_simdgroup> edge;
    \\threadgroup bfloat* tb = ta + BM * KT;
    \\auto sa = metal::tensor(ta + sg_m * 32 * KT, metal::extents<int, KT, 32>{});
    \\auto sb = metal::tensor(tb + sg_n * 32 * KT, metal::extents<int, KT, 32>{});
    \\auto acc = edge.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(sa)>, metal::remove_addrspace_t<decltype(sb)>, float>();
    \\#pragma clang loop unroll(full)
    \\for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    \\const int row_l = int(tid >> 2);
    \\const int col_v = int(tid & 3) * 8;
    \\for (int k = 0; k < D; k += KT) {
    \\  const int gc = k + col_v;
    \\  #pragma clang loop unroll(full)
    \\  for (int rr = 0; rr < 2; ++rr) {
    \\    const int r = row_l + rr * 32;
    \\    const int gr = l0 + r, ge = e0 + r;
    \\    *(threadgroup uint4*)(ta + r * KT + col_v) = gr < L && gc < D ? dsv41_ld_u4(x + size_t(gr) * D + gc) : uint4(0u);
    \\    *(threadgroup uint4*)(tb + r * KT + col_v) = ge < E && gc < D ? dsv41_ld_u4(w + size_t(ge) * D + gc) : uint4(0u);
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  edge.run(sa, sb, acc);
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
    \\store_edge(acc, logits, l0 + sg_m * 32, e0 + sg_n * 32, L, E);
;

var gate_logits_nax_def = Def{ .name = "dsv41_gate_logits_nax", .ins = &.{ "x", "w" }, .outs = &.{"logits"}, .source = GATE_LOGITS_NAX_SOURCE, .header = metal_def.NAX_HEADER ++ "\n" ++ VEC_LOAD_HEADER };

/// Test seam for the NAX wide router logits kernel (`null` = ON).
pub var gate_nax_override: ?bool = null;

pub fn gateNaxOn() bool {
    return gate_nax_override orelse true;
}

/// Whether `gateLogitsNax` serves `x` `[L, D]` and `w` `[E, D]` on NAX hardware with exact bf16*bf16->f32 precision.
pub fn gateLogitsNaxFits(x: A, w: A) bool {
    return nax_gate.verifyQmmNaxAvailable() and
        mlx.mlx_array_dtype(x) == .bfloat16 and mlx.mlx_array_dtype(w) == .bfloat16 and
        dim(x, 0) > 0 and dim(x, 1) > 0 and dim(w, 0) > 0 and dim(x, 1) % 8 == 0;
}

/// Wide NAX router logits `[L, E]` f32 from `x` `[L, D]` bf16 and `w` `[E, D]` bf16.
pub fn gateLogitsNax(sc: *Scope, x: A, w: A) !A {
    const L = dim(x, 0);
    const E = dim(w, 0);
    var o: [1]A = undefined;
    try launch(sc, &gate_logits_nax_def, &.{ x, w }, &.{.{ .shape = &.{ ci(L), ci(E) }, .dt = .float32 }}, .{ ((E + 63) / 64) * 128, (L + 63) / 64, 1 }, .{ 128, 1, 1 }, &.{}, &.{}, &o);
    return o[0];
}
var route_def = Def{ .name = "dsv41_route", .ins = &.{ "logits", "bias", "scal" }, .outs = &.{ "idx", "wts" }, .source = ROUTE_SOURCE };
var route_split_def = Def{ .name = "dsv41_route_split", .ins = &.{ "logits", "bias", "scal", "z", "eps" }, .outs = &.{ "idx", "wts", "pre", "post", "comb" }, .source = ROUTE_SPLIT_SOURCE };
var route_split_slots_def = Def{ .name = "dsv41_route_split_slots", .ins = &.{ "logits", "bias", "scal", "z", "eps", "map" }, .outs = &.{ "idx", "wts", "pre", "post", "comb", "local" }, .source = ROUTE_SPLIT_SLOTS_SOURCE };
var dense_f32x_def = Def{ .name = "dsv41_dense_f32x", .ins = &.{ "x", "w" }, .outs = &.{"out"}, .source = DENSE_F32X_SOURCE, .header = VEC_LOAD_HEADER };

/// Simdgroups per gate threadgroup: the K-split inside one expert's dot (`SGS` at launch). One expert
/// per threadgroup at `E` threadgroups keeps a 64-core GPU busy where 4 experts per threadgroup
/// (`E / 4` threadgroups) starved it.
const gate_sgs = 4;
const dense_f32x_rps = 4;

/// `x` `[L, D]` times the router rows `w` `[E, D]` in f32 (`D` a multiple of 8): one threadgroup per
/// expert, `gate_sgs` simdgroups splitting K, up to 8 rows per weight walk.
pub fn gateLogits(sc: *Scope, x: A, w: A) !A {
    const L = dim(x, 0);
    const E = dim(w, 0);
    var o: [1]A = undefined;
    try launch(sc, &gate_def, &.{ x, w }, &.{.{ .shape = &.{ ci(L), ci(E) }, .dt = .float32 }}, .{ E * 32, gate_sgs * ((L + 7) / 8), 1 }, .{ 32, gate_sgs, 1 }, &.{.{ .name = "SGS", .v = gate_sgs }}, &.{}, &o);
    return o[0];
}

/// `logits` (f32 `[L, E]`, the router's pre-score output) rides along for a streamed layer's lossy pick.
pub const Routes = struct {
    idx: A,
    wts: A,
    logits: A = .{ .ctx = null },
    /// The slots of a resident layer's bank for `idx` (int32 `[L, k]`), when the router made them.
    local: A = .{ .ctx = null },
};

/// The `k` experts of each row of `logits` `[L, E]` (E <= 1024, k <= `ROUTE_MAX_K`): picked by sqrt-softplus score
/// plus `bias` (`[1, E]` or `[L, E]`, f32), best first, an equal score to the lower expert; weighted by the unbiased
/// score, normalized when `norm`, times `scale`. A row holds at least `k` finite biased scores.
pub fn route(sc: *Scope, logits: A, bias: A, k: usize, norm: bool, scale: f32) !Routes {
    const L = dim(logits, 0);
    const E = dim(logits, 1);
    if (k == 0 or k > ROUTE_MAX_K or E == 0 or E > 1024 or k > E) return error.RouteTooWide;
    const tg = (E + 31) / 32 * 32;
    var o: [2]A = undefined;
    try launch(sc, &route_def, &.{ logits, bias, try f32Const(sc, &.{scale}) }, &.{
        .{ .shape = &.{ ci(L), ci(k) }, .dt = .uint32 },
        .{ .shape = &.{ ci(L), ci(k) }, .dt = .float32 },
    }, .{ tg, L, 1 }, .{ tg, 1, 1 }, &.{ .{ .name = "K", .v = ci(k) }, .{ .name = "NORM", .v = @intFromBool(norm) } }, &.{}, &o);
    return .{ .idx = o[0], .wts = o[1] };
}

/// A simdgroup hands its `k` best to the pick, so `k` is at most its lanes.
pub const ROUTE_MAX_K: usize = 32;

pub const RouteSplit = struct { routes: Routes, split: HcSplit, scores: A = .{ .ctx = null } };

/// `route` and `hcSplitZ(z)` in one launch.
pub fn routeSplit(sc: *Scope, logits: A, bias: A, k: usize, norm: bool, scale: f32, z: A, hc: usize, iters: usize, eps: A) !RouteSplit {
    const L = dim(logits, 0);
    const E = dim(logits, 1);
    if (k == 0 or k > ROUTE_MAX_K or E == 0 or E > 1024 or k > E) return error.RouteTooWide;
    const tg = (E + 31) / 32 * 32;
    var o: [5]A = undefined;
    try launch(sc, &route_split_def, &.{ logits, bias, try f32Const(sc, &.{scale}), z, eps }, &.{
        .{ .shape = &.{ ci(L), ci(k) }, .dt = .uint32 },
        .{ .shape = &.{ ci(L), ci(k) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc), ci(hc) }, .dt = .float32 },
    }, .{ 2 * tg, L, 1 }, .{ tg, 1, 1 }, &.{ .{ .name = "K", .v = ci(k) }, .{ .name = "NORM", .v = @intFromBool(norm) }, .{ .name = "HC", .v = ci(hc) }, .{ .name = "ITERS", .v = ci(iters) } }, &.{}, &o);
    return .{ .routes = .{ .idx = o[0], .wts = o[1] }, .split = .{ .pre = o[2], .post = o[3], .comb = o[4] } };
}

/// `routeSplit` that also gives each pick's slot in a resident layer's bank: `map` `[E]` int32, the slot of each expert.
pub fn routeSplitSlots(sc: *Scope, logits: A, bias: A, k: usize, norm: bool, scale: f32, z: A, hc: usize, iters: usize, eps: A, map: A) !RouteSplit {
    const L = dim(logits, 0);
    const E = dim(logits, 1);
    if (k == 0 or k > ROUTE_MAX_K or E == 0 or E > 1024 or k > E) return error.RouteTooWide;
    const tg = (E + 31) / 32 * 32;
    var o: [6]A = undefined;
    try launch(sc, &route_split_slots_def, &.{ logits, bias, try f32Const(sc, &.{scale}), z, eps, map }, &.{
        .{ .shape = &.{ ci(L), ci(k) }, .dt = .uint32 },
        .{ .shape = &.{ ci(L), ci(k) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(k) }, .dt = .int32 },
    }, .{ 2 * tg, L, 1 }, .{ tg, 1, 1 }, &.{ .{ .name = "K", .v = ci(k) }, .{ .name = "NORM", .v = @intFromBool(norm) }, .{ .name = "HC", .v = ci(hc) }, .{ .name = "ITERS", .v = ci(iters) } }, &.{}, &o);
    return .{ .routes = .{ .idx = o[0], .wts = o[1], .local = o[5] }, .split = .{ .pre = o[2], .post = o[3], .comb = o[4] } };
}

/// `sparse_select.topkSplits`.
pub const topkSplits = sel.topkSplits;
pub const topk_splits = sel.topk_splits;

/// The indices of the `k` largest of each row of `x` `[L, n]` (f32), ascending, ties to the lower index.
pub fn topkIndices(sc: *Scope, x: A, k: usize) !A {
    return sc.keep(try sel.topkIndices(sc.s, x, k));
}

/// `topkIndices` of `x` `[rows, n]` in one threadgroup a row, every pick not under its row's `lens[row]` given as -1.
pub fn topkIndicesBelow(sc: *Scope, x: A, rows: usize, k: usize, lens: A) !A {
    return sc.keep(try sel.topkIndicesBelow(sc.s, x, rows, k, lens));
}

/// `topkIndices` over `splits` chunks of each row (1: one threadgroup a row); each chunk holds at least `k` scores.
pub fn topkIndicesSplit(sc: *Scope, x: A, k: usize, splits: usize) !A {
    return sc.keep(try sel.topkIndicesSplit(sc.s, x, k, splits));
}

pub const BLOCK_MAX_PIN_SOURCE: [:0]const u8 =
    \\const int b = int(thread_position_in_grid.x), l = int(thread_position_in_grid.y);
    \\const int L = scores_shape[0], nb = scores_shape[1], bs = meta[0];
    \\const int n_blocks = (nb + bs - 1) / bs;
    \\if (l >= L || b >= n_blocks) return;
    \\const int lv = lens[l];
    \\const int last = lv > 0 ? ((lv - 1) / bs) : -1;
    \\float out_v;
    \\if (b == last) {
    \\  out_v = INFINITY;
    \\} else {
    \\  const int j0 = b * bs, j1 = metal::min(nb, j0 + bs);
    \\  const device float* row = scores + size_t(l) * nb;
    \\  float mx = -INFINITY;
    \\  for (int j = j0; j < j1; ++j) mx = metal::max(mx, row[j]);
    \\  out_v = mx;
    \\}
    \\blocks[size_t(l) * n_blocks + b] = out_v;
;

var block_max_pin_def = Def{ .name = "dsv41_block_max_pin", .ins = &.{ "scores", "lens", "meta" }, .outs = &.{"blocks"}, .source = BLOCK_MAX_PIN_SOURCE };

/// Per-block maximum of `scores` `[L, nb]` over blocks of `bs` keys, pinning each query's newest reachable block
/// (`(lens[l] - 1) / bs`) to `+inf`.
pub fn blockMaxPin(sc: *Scope, scores: A, lens: A, bs: usize) !A {
    const sf = try sc.astype(scores, .float32);
    const li = try sc.astype(lens, .int32);
    const L = dim(sf, 0);
    const nb = dim(sf, 1);
    const n_blocks = (nb + bs - 1) / bs;
    const meta = try sc.ints(&.{ci(bs)}, &.{1});
    var o: [1]A = undefined;
    try launch(sc, &block_max_pin_def, &.{ sf, li, meta }, &.{.{ .shape = &.{ ci(L), ci(n_blocks) }, .dt = .float32 }}, .{ (n_blocks + 255) / 256 * 256, L, 1 }, .{ 256, 1, 1 }, &.{}, &.{}, &o);
    return o[0];
}

/// Whether `denseF32x` serves a `[N, K]` weight.
pub fn denseF32xFits(n: usize, k: usize) bool {
    return k % 128 == 0 and n % dense_f32x_rps == 0;
}

/// `x` `[L, K]` times the rows of `w` `[N, K]`, both widened to f32 and summed in f32, in x's dtype.
pub fn denseF32x(sc: *Scope, x: A, w: A) !A {
    const xsh = mlx.getShape(x);
    if (xsh.len != 2 or xsh[0] <= 0 or xsh[1] <= 0 or @rem(xsh[1], 4) != 0) return error.TensorShape;
    const L: usize = @intCast(xsh[0]);
    const N = dim(w, 0);
    if (N == 0) return error.TensorShape;
    const dt = mlx.mlx_array_dtype(x);
    const rps: usize = if (N <= 64) 1 else dense_f32x_rps;
    var o: [1]A = undefined;
    try launch(sc, &dense_f32x_def, &.{ x, w }, &.{.{ .shape = &.{ ci(L), ci(N) }, .dt = dt }}, .{ 32, (N + rps - 1) / rps, L }, .{ 32, 1, 1 }, &.{
        .{ .name = "RPS", .v = ci(rps) },
    }, &.{.{ .name = "OT", .dt = dt }}, &o);
    return o[0];
}

// ── rotary, kv row ───────────────────────────────────────────────────────

/// One element a thread: the last RD channels of each D-wide vector rotated by `pos[row] * freqs` (adjacent pairs,
/// `rotate`'s math uncontracted, cos and sin as MLX's), rounded to T, then QK's activation round trip over blocks
/// inside one simdgroup (0 none, 1 fp8 / 32 / ue8m0, 2 fp4 / 32 / ue8m0, 3 fp4 / 16 / e4m3), written as OT.
/// INV turns the rotation back.
pub const ROPE_TAIL_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint i = thread_position_in_grid.x;
    \\if (QK == 0 && i >= threads_per_grid.x) return;
++ ROPE_TAIL_BODY;

const ROPE_TAIL_BODY =
    \\const int c = i % D, row = i / ROW;
    \\const int head = D - RD;
    \\float r = float(x[i]);
    \\if (c >= head) {
    \\  const int p = (c - head) / 2;
    \\  const size_t b = i - (c - head) % 2;
    \\  const float x1 = float(x[b]), x2 = float(x[b + 1]);
    \\  const float theta = float(pos[row]) * freqs[p];
    \\  const float cs = metal::precise::cos(theta), sn = (INV ? -1.0f : 1.0f) * metal::precise::sin(theta);
    \\  r = float(T((c - head) % 2 == 0 ? x1 * cs - x2 * sn : x1 * sn + x2 * cs));
    \\}
    \\if (QK != 0) {
    \\  float amax = metal::abs(r);
    \\  for (ushort m = (QK == 3 ? 8 : 16); m > 0; m >>= 1) amax = metal::max(amax, metal::simd_shuffle_xor(amax, m));
    \\  r = qat_round_m(r, qat_scale_m(amax, QK - 1), QK - 1);
    \\}
    \\out[i] = OT(T(r));
;

/// `kvRow` after its projection: MLX's rms_norm (four elements a thread, its accumulation order), the tail
/// rotation, then (QAT) the fp8 / 32 / ue8m0 round trip. One threadgroup a row.
pub const KV_ROW_SOURCE =
    \\#pragma clang fp contract(off)
    \\const int l = threadgroup_position_in_grid.y;
    \\threadgroup float local_sums[32], inv_s[1];
++ KV_ROW_BODY;

const KV_ROW_BODY =
    \\const uint t = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const size_t base = size_t(l) * D;
    \\float xs[4], acc = 0.0f;
    \\for (int i = 0; i < 4; ++i) {
    \\  const int idx = int(t) * 4 + i;
    \\  xs[i] = idx < D ? float(x[base + idx]) : 0.0f;
    \\  acc = metal::fma(xs[i], xs[i], acc);
    \\}
    \\acc = metal::simd_sum(acc);
    \\if (sg == 0) local_sums[lane] = 0.0f;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (lane == 0) local_sums[sg] = acc;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (sg == 0) {
    \\  acc = metal::simd_sum(local_sums[lane]);
    \\  if (lane == 0) inv_s[0] = metal::precise::rsqrt(acc / float(D) + eps[0]);
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const float inv = inv_s[0];
    \\float r[4];
    \\for (int i = 0; i < 4; ++i) {
    \\  const int idx = int(t) * 4 + i;
    \\  r[i] = idx < D ? float(w[idx] * T(xs[i] * inv)) : 0.0f;
    \\}
    \\const int head = D - RD;
    \\for (int i = 0; i < 4; i += 2) {
    \\  const int idx = int(t) * 4 + i;
    \\  if (idx >= head && idx < D) {
    \\    const float theta = float(pos[l]) * freqs[(idx - head) / 2];
    \\    const float cs = metal::precise::cos(theta), sn = metal::precise::sin(theta);
    \\    const float x1 = r[i], x2 = r[i + 1];
    \\    r[i] = float(T(x1 * cs - x2 * sn));
    \\    r[i + 1] = float(T(x1 * sn + x2 * cs));
    \\  }
    \\}
    \\if (QAT) {
    \\  float amax = 0.0f;
    \\  for (int i = 0; i < 4; ++i) amax = metal::max(amax, metal::abs(r[i]));
    \\  for (ushort m = 4; m > 0; m >>= 1) amax = metal::max(amax, metal::simd_shuffle_xor(amax, m));
    \\  const float s = qat_scale<0>(amax);
    \\  for (int i = 0; i < 4; ++i) r[i] = qat_round<0>(r[i], s);
    \\}
    \\for (int i = 0; i < 4; ++i) if (int(t) * 4 + i < D) out[base + int(t) * 4 + i] = T(r[i]);
;

/// `KV_ROW_BODY` over the window rows `kx` in the first threadgroups, one row a threadgroup, and `ROPE_TAIL_BODY` over the
/// queries `qx` in the rest (the row walk's barriers start first and overlap the rotation); the two read and write nothing
/// in common. QK is 0 and INV 0.
pub const ROPE_KV_SOURCE =
    \\#pragma clang fp contract(off)
    \\threadgroup float local_sums[32], inv_s[1];
    \\const uint tgid = threadgroup_position_in_grid.x, rows = kx_shape[0];
    \\if (tgid < rows) {
    \\  const int l = int(tgid);
    \\  const device T* x = kx;
    \\  device T* out = kout;
++ KV_ROW_BODY ++
    \\} else {
    \\  const uint i = (tgid - rows) * threads_per_threadgroup.x + thread_position_in_threadgroup.x;
    \\  if (i >= rows * ROW) return;
    \\  const device T* x = qx;
    \\  device T* out = qout;
++ ROPE_TAIL_BODY ++
    \\}
;

/// `ROPE_KV_SOURCE` that also gives the window ring after the row's write: the row lands in its slot, `pos[row]` modulo
/// the ring's rows, and threadgroups past the queries' copy the other rows 16 bytes a thread. QTG is the queries'
/// threadgroups.
pub const ROPE_KV_RING_SOURCE =
    \\#pragma clang fp contract(off)
    \\threadgroup float local_sums[32], inv_s[1];
    \\const uint tgid = threadgroup_position_in_grid.x, rows = kx_shape[0];
    \\const int cap = ring_shape[0];
    \\if (tgid < rows) {
    \\  const int l = int(tgid);
    \\  const device T* x = kx;
    \\  device T* out = rout + ptrdiff_t(int(pos[l]) % cap - l) * D;
++ KV_ROW_BODY ++
    \\} else if (tgid < rows + QTG) {
    \\  const uint i = (tgid - rows) * threads_per_threadgroup.x + thread_position_in_threadgroup.x;
    \\  if (i >= rows * ROW) return;
    \\  const device T* x = qx;
    \\  device T* out = qout;
++ ROPE_TAIL_BODY ++
    \\} else {
    \\  const int U = D * sizeof(T) / 16;
    \\  const uint u = (tgid - rows - QTG) * threads_per_threadgroup.x + thread_position_in_threadgroup.x;
    \\  if (u >= uint(cap * U)) return;
    \\  if ((int(u) / U + cap - int(pos[0]) % cap) % cap < int(rows)) return;
    \\  ((device uint4*)rout)[u] = ((const device uint4*)ring)[u];
    \\}
;

/// In-place tail rotation of `qout` (`[L, H, D]` or `[L, H*D]`, `RD` even, `RD > 0`): one thread per rotated pair
/// `(2p, 2p+1)`, leaving the leading `D - RD` untouched channels in place with zero copy. Bit-identical to
/// `ROPE_TAIL_BODY` with `QK == 0` and `INV == 0`.
const ROPE_TAIL_IP_BODY =
    \\const int HALF_RD = RD / 2;
    \\const int HEAD = D - RD;
    \\const uint total_p = uint(rows) * uint(H * HALF_RD);
    \\if (p_idx < total_p) {
    \\  const uint row = p_idx / uint(H * HALF_RD);
    \\  const uint rem = p_idx - row * uint(H * HALF_RD);
    \\  const uint h = rem / uint(HALF_RD);
    \\  const uint p = rem - h * uint(HALF_RD);
    \\  const size_t off = (size_t(row) * uint(H) + h) * uint(D) + uint(HEAD) + p * 2u;
    \\  const float x1 = float(qout[off]), x2 = float(qout[off + 1]);
    \\  const float theta = float(pos[row]) * freqs[p];
    \\  const float cs = metal::precise::cos(theta), sn = metal::precise::sin(theta);
    \\  qout[off]     = T(x1 * cs - x2 * sn);
    \\  qout[off + 1] = T(x1 * sn + x2 * cs);
    \\}
;

pub const ROPE_TAIL_IP_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint rows = uint(meta[0]);
    \\const int H = meta[1];
    \\const uint p_idx = thread_position_in_grid.x;
++ ROPE_TAIL_IP_BODY;

pub const KV_ROW_RING_IP_SOURCE =
    \\#pragma clang fp contract(off)
    \\const int l = int(threadgroup_position_in_grid.y);
    \\const int cap = meta[0];
    \\threadgroup float local_sums[32], inv_s[1];
    \\const device T* x = kx;
    \\device T* out = rout + ptrdiff_t(int(pos[l]) % cap - l) * D;
++ KV_ROW_BODY;

pub const ROPE_KV_RING_IP_SOURCE =
    \\#pragma clang fp contract(off)
    \\threadgroup float local_sums[32], inv_s[1];
    \\const uint tgid = threadgroup_position_in_grid.x, rows = kx_shape[0];
    \\const int cap = meta[0], H = meta[1];
    \\if (tgid < rows) {
    \\  const int l = int(tgid);
    \\  const device T* x = kx;
    \\  device T* out = rout + ptrdiff_t(int(pos[l]) % cap - l) * D;
++ KV_ROW_BODY ++
    \\} else {
    \\  const uint p_idx = (tgid - rows) * threads_per_threadgroup.x + thread_position_in_threadgroup.x;
++ ROPE_TAIL_IP_BODY ++
    \\}
;

var rope_kv_ring_def = Def{ .name = "dsv41_rope_kv_ring", .ins = &.{ "qx", "kx", "w", "freqs", "pos", "eps", "ring" }, .outs = &.{ "qout", "rout" }, .source = ROPE_KV_RING_SOURCE, .header = qat_mod.QAT_HEADER };
var rope_kv_ring_ip_def = Def{ .name = "dsv41_rope_kv_ring_ip", .ins = &.{ "kx", "w", "freqs", "pos", "eps", "meta" }, .outs = &.{ "qout", "rout" }, .source = ROPE_KV_RING_IP_SOURCE, .header = qat_mod.QAT_HEADER };
var rope_tail_ip_def = Def{ .name = "dsv41_rope_tail_ip", .ins = &.{ "freqs", "pos", "meta" }, .outs = &.{"qout"}, .source = ROPE_TAIL_IP_SOURCE };
var kv_row_ring_ip_def = Def{ .name = "dsv41_kv_row_ring_ip", .ins = &.{ "kx", "w", "freqs", "pos", "eps", "meta" }, .outs = &.{"rout"}, .source = KV_ROW_RING_IP_SOURCE, .header = qat_mod.QAT_HEADER };
var rope_kv_def = Def{ .name = "dsv41_rope_kv", .ins = &.{ "qx", "kx", "w", "freqs", "pos", "eps" }, .outs = &.{ "qout", "kout" }, .source = ROPE_KV_SOURCE, .header = qat_mod.QAT_HEADER };
var rope_tail_def = Def{ .name = "dsv41_rope_tail", .ins = &.{ "x", "freqs", "pos" }, .outs = &.{"out"}, .source = ROPE_TAIL_SOURCE, .header = qat_mod.QAT_HEADER };
var kv_row_def = Def{ .name = "dsv41_kv_row", .ins = &.{ "x", "w", "freqs", "pos", "eps" }, .outs = &.{"out"}, .source = KV_ROW_SOURCE, .header = qat_mod.QAT_HEADER };

var rope_tail_v4_def = Def{ .name = "dsv41_rope_tail_v4", .ins = &.{ "x", "freqs", "pos" }, .outs = &.{"out"}, .source = ROPE_TAIL_V4_SOURCE, .header = qat_mod.QAT_HEADER ++ "\n" ++ VEC_LOAD_HEADER };
var compress_pool_rms_def = Def{ .name = "dsv41_compress_pool_rms", .ins = &.{ "kv", "gate", "w", "eps" }, .outs = &.{"out"}, .source = COMPRESS_POOL_RMS_SOURCE, .header = VEC_LOAD_HEADER };

/// Vectorized 4-element-per-thread `ropeTail` (`D % 4 == 0`, `RD % 2 == 0`, `n % 4 == 0`).
pub const ROPE_TAIL_V4_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint g = thread_position_in_grid.x;
    \\const size_t N = size_t(x_shape[0]) * size_t(ROW);
    \\const size_t i = size_t(g) * 4;
    \\if (QK == 0 && i >= size_t(N)) return;
    \\if (i >= size_t(N)) {
    \\  if (QK != 0) {
    \\    float amax = 0.0f;
    \\    for (ushort m = (QK == 3 ? 2 : 4); m > 0; m >>= 1) amax = metal::max(amax, metal::simd_shuffle_xor(amax, m));
    \\  }
    \\  return;
    \\}
    \\const int c = int(i % size_t(D)), row = int(i / size_t(ROW));
    \\const int head = D - RD;
    \\const metal::vec<T, 4> xv = dsv41_ld4(x + i);
    \\float r[4] = { float(xv[0]), float(xv[1]), float(xv[2]), float(xv[3]) };
    \\if (c + 2 >= head) {
    \\  const float pos_r = float(pos[row]);
    \\  const float inv_s = INV ? -1.0f : 1.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < 2; ++j) {
    \\    const int cc = c + j * 2;
    \\    if (cc >= head) {
    \\      const float theta = pos_r * freqs[(cc - head) / 2];
    \\      const float cs = metal::precise::cos(theta), sn = inv_s * metal::precise::sin(theta);
    \\      const float x1 = r[j * 2], x2 = r[j * 2 + 1];
    \\      r[j * 2]     = float(T(x1 * cs - x2 * sn));
    \\      r[j * 2 + 1] = float(T(x1 * sn + x2 * cs));
    \\    }
    \\  }
    \\}
    \\if (QK != 0) {
    \\  float amax = metal::max(metal::max(metal::abs(r[0]), metal::abs(r[1])), metal::max(metal::abs(r[2]), metal::abs(r[3])));
    \\  for (ushort m = (QK == 3 ? 2 : 4); m > 0; m >>= 1) amax = metal::max(amax, metal::simd_shuffle_xor(amax, m));
    \\  const float sc = qat_scale_m(amax, QK - 1);
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < 4; ++j) r[j] = qat_round_m(r[j], sc, QK - 1);
    \\}
    \\*(device metal::vec<OT, 4>*)(out + i) = metal::vec<OT, 4>(OT(T(r[0])), OT(T(r[1])), OT(T(r[2])), OT(T(r[3])));
;

/// Single-pass fused compressor pool + RMSNorm (`D <= 512`, `D % 256 == 0`, 1 SG/group, 4 groups/TG):
/// `out[g, d] = rms(OT(sum_r kv[g,r,d] * softmax(gate[g,r,d])), w, eps)`.
pub const COMPRESS_POOL_RMS_SOURCE =
    \\#pragma clang fp contract(off)
    \\const int G = kv_shape[0] / R;
    \\const int g = int(threadgroup_position_in_grid.y) * 4 + int(simdgroup_index_in_threadgroup);
    \\if (g >= G) return;
    \\const uint lane = thread_index_in_simdgroup;
    \\constexpr int V_MAX = 16;
    \\const int V = D / 32;
    \\const int d_base = int(lane) * V;
    \\float pooled[V_MAX], acc = 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (int c = 0; c < 4; ++c) {
    \\  if (c * 4 >= V) break;
    \\  const int d = d_base + c * 4;
    \\  float4 mx = float4(-INFINITY);
    \\  for (int r = 0; r < R; ++r) {
    \\    const float4 gv = dsv41_ld4(gate + size_t(g * R + r) * D + d);
    \\    mx = metal::max(mx, gv);
    \\  }
    \\  float4 se = float4(0.0f), num = float4(0.0f);
    \\  for (int r = 0; r < R; ++r) {
    \\    const float4 gv = dsv41_ld4(gate + size_t(g * R + r) * D + d);
    \\    const float4 kvv = dsv41_ld4(kv + size_t(g * R + r) * D + d);
    \\    const float4 e = metal::exp(gv - mx);
    \\    se += e;
    \\    num += kvv * e;
    \\  }
    \\  const float4 p = num / se;
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < 4; ++j) {
    \\    const float pf = float(OT(p[j]));
    \\    pooled[c * 4 + j] = pf;
    \\    acc = metal::fma(pf, pf, acc);
    \\  }
    \\}
    \\acc = metal::simd_sum(acc);
    \\const float inv = metal::precise::rsqrt(acc / float(D) + eps[0]);
    \\#pragma clang loop unroll(full)
    \\for (int c = 0; c < 2; ++c) {
    \\  if (c * 8 >= V) break;
    \\  const int d = d_base + c * 8;
    \\  const metal::vec<OT, 8> wv = dsv41_ld8(w + d);
    \\  *(device metal::vec<OT, 8>*)(out + size_t(g) * D + d) = metal::vec<OT, 8>(
    \\    wv[0] * OT(pooled[c * 8 + 0] * inv), wv[1] * OT(pooled[c * 8 + 1] * inv),
    \\    wv[2] * OT(pooled[c * 8 + 2] * inv), wv[3] * OT(pooled[c * 8 + 3] * inv),
    \\    wv[4] * OT(pooled[c * 8 + 4] * inv), wv[5] * OT(pooled[c * 8 + 5] * inv),
    \\    wv[6] * OT(pooled[c * 8 + 6] * inv), wv[7] * OT(pooled[c * 8 + 7] * inv));
    \\}
;

fn catalogDtype(dt: mlx.mlx_dtype) ?@import("../metallib_catalog.zig").Dtype {
    return switch (dt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        .float32 => .float32,
        .int32 => .int32,
        .uint32 => .uint32,
        else => null,
    };
}

const catalog = @import("../metallib_catalog.zig");
var rope_tail_v4_cache: [5][5]std.atomic.Value(u8) = @splat(@splat(.init(0)));

fn catalogDtypeIdx(dt: catalog.Dtype) usize {
    return switch (dt) {
        .bfloat16 => 0,
        .float16 => 1,
        .float32 => 2,
        .int32 => 3,
        .uint32 => 4,
        else => unreachable,
    };
}

fn ropeTailV4Ready(dt: mlx.mlx_dtype, odt: mlx.mlx_dtype) bool {
    const c_dt = catalogDtype(dt) orelse return false;
    const c_odt = catalogDtype(odt) orelse return false;
    const slot = &rope_tail_v4_cache[catalogDtypeIdx(c_dt)][catalogDtypeIdx(c_odt)];
    const cached = slot.load(.acquire);
    if (cached != 0) return cached == 2;
    var r: catalog.Resolved = undefined;
    const ok = catalog.resolve(
        "dsv41_rope_tail_v4",
        &.{ .{ .name = "x", .dtype = c_dt }, .{ .name = "freqs", .dtype = .float32 }, .{ .name = "pos", .dtype = .int32 } },
        &.{c_odt},
        &.{ .{ .name = "T", .value = .{ .dtype = c_dt } }, .{ .name = "OT", .value = .{ .dtype = c_odt } } },
        &r,
    );
    slot.store(if (ok) 2 else 1, .release);
    return ok;
}

/// Which activation round trip follows a rotation (`Qat` of `dsv41_qat.zig`, or none).
pub const RopeQat = enum(c_int) { none = 0, fp8_ue8m0 = 1, fp4_ue8m0 = 2, fp4_e4m3 = 3 };

/// `x` `[L, D]` or `[L, H, D]` with its last `rd` channels rotated by `pos[row] * freqs` (`inverse` turns them
/// back), then `qat`'s round trip, in `x`'s dtype (`out_dt` if given).
pub fn ropeTail(sc: *Scope, x: A, freqs: A, pos: A, rd: usize, inverse: bool, qat: RopeQat, out_dt: ?mlx.mlx_dtype) !A {
    const n = mlx.mlx_array_size(x);
    const dt = mlx.mlx_array_dtype(x);
    const odt = out_dt orelse dt;
    const D = dim(x, -1);
    var o: [1]A = undefined;
    if (D % 4 == 0 and rd % 2 == 0 and n % 4 == 0 and (!mlx.engine.isStream(sc.s) or ropeTailV4Ready(dt, odt))) {
        const nv4 = n / 4;
        try launch(sc, &rope_tail_v4_def, &.{ x, freqs, pos }, &.{.{ .shape = mlx.getShape(x), .dt = odt }}, .{ ((nv4 + 31) / 32) * 32, 1, 1 }, .{ @min(((nv4 + 31) / 32) * 32, 256), 1, 1 }, &.{
            .{ .name = "RD", .v = ci(rd) },
            .{ .name = "D", .v = ci(D) },
            .{ .name = "ROW", .v = ci(n / dim(x, 0)) },
            .{ .name = "QK", .v = @backingInt(qat) },
            .{ .name = "INV", .v = @intFromBool(inverse) },
        }, &.{ .{ .name = "T", .dt = dt }, .{ .name = "OT", .dt = odt } }, &o);
        return o[0];
    }
    try launch(sc, &rope_tail_def, &.{ x, freqs, pos }, &.{.{ .shape = mlx.getShape(x), .dt = odt }}, .{ n, 1, 1 }, .{ @min(n, 256), 1, 1 }, &.{
        .{ .name = "RD", .v = ci(rd) },
        .{ .name = "D", .v = ci(D) },
        .{ .name = "ROW", .v = ci(n / dim(x, 0)) },
        .{ .name = "QK", .v = @backingInt(qat) },
        .{ .name = "INV", .v = @intFromBool(inverse) },
    }, &.{ .{ .name = "T", .dt = dt }, .{ .name = "OT", .dt = odt } }, &o);
    return o[0];
}

/// `ropeTail(q, .none)` of the queries `q` `[L, H, D]` and `kvRow(kv)` of the window rows `kv` `[L, D]`, in one launch; the
/// two share the dtype and `D`.
pub const QKv = struct { q: A, kv: A };

pub fn ropeKv(sc: *Scope, q: A, kv: A, w: A, freqs: A, pos: A, rd: usize, eps: f32, qat: bool) !QKv {
    const n = mlx.mlx_array_size(q);
    const L = dim(kv, 0);
    const D = dim(kv, 1);
    const dt = mlx.mlx_array_dtype(kv);
    const tg = ((D + 3) / 4 + 31) / 32 * 32;
    const qtgs = (n + tg - 1) / tg;
    var o: [2]A = undefined;
    try launch(sc, &rope_kv_def, &.{ q, kv, w, freqs, pos, try f32Const(sc, &.{eps}) }, &.{
        .{ .shape = mlx.getShape(q), .dt = dt },
        .{ .shape = &.{ ci(L), ci(D) }, .dt = dt },
    }, .{ (qtgs + L) * tg, 1, 1 }, .{ tg, 1, 1 }, &.{
        .{ .name = "RD", .v = ci(rd) },
        .{ .name = "D", .v = ci(D) },
        .{ .name = "ROW", .v = ci(n / dim(q, 0)) },
        .{ .name = "QK", .v = 0 },
        .{ .name = "INV", .v = 0 },
        .{ .name = "QAT", .v = @intFromBool(qat) },
    }, &.{ .{ .name = "T", .dt = dt }, .{ .name = "OT", .dt = dt } }, &o);
    return .{ .q = o[0], .kv = o[1] };
}

/// `ropeKv` whose window rows are written into `ring` `[cap, width = D]` at slot `pos[row]` modulo `cap` (rows are consecutive
/// positions, at most `cap` of them): the queries rotated, and the ring as `slice_update` would leave it. The ring
/// has `kv`'s dtype, and a row of it is a multiple of 16 bytes.
pub fn ropeKvRing(sc: *Scope, q: A, kv: A, w: A, freqs: A, pos: A, rd: usize, eps: f32, qat: bool, ring: A, cap: usize, width: usize) !struct { q: A, ring: A } {
    const n = mlx.mlx_array_size(q);
    const L = dim(kv, 0);
    const D = dim(kv, 1);
    if (cap == 0 or L > cap) return error.TensorShape;
    const dt = mlx.mlx_array_dtype(kv);
    const tg = ((D + 3) / 4 + 31) / 32 * 32;
    const qtgs = (n + tg - 1) / tg;
    const row_vecs = D * @as(usize, if (dt == .float32) 4 else 2) / 16;
    const ctgs = (cap * row_vecs + tg - 1) / tg;
    var o: [2]A = undefined;
    try launch(sc, &rope_kv_ring_def, &.{ q, kv, w, freqs, pos, try f32Const(sc, &.{eps}), ring }, &.{
        .{ .shape = mlx.getShape(q), .dt = dt },
        .{ .shape = &.{ ci(cap), ci(width) }, .dt = dt },
    }, .{ (L + qtgs + ctgs) * tg, 1, 1 }, .{ tg, 1, 1 }, &.{
        .{ .name = "RD", .v = ci(rd) },
        .{ .name = "D", .v = ci(D) },
        .{ .name = "ROW", .v = ci(n / dim(q, 0)) },
        .{ .name = "QK", .v = 0 },
        .{ .name = "INV", .v = 0 },
        .{ .name = "QAT", .v = @intFromBool(qat) },
        .{ .name = "QTG", .v = ci(qtgs) },
    }, &.{ .{ .name = "T", .dt = dt }, .{ .name = "OT", .dt = dt } }, &o);
    return .{ .q = o[0], .ring = o[1] };
}

/// In-place tail rotation of `q` (`[L, H, D]` or `[L, H*D]`, `rd > 0` even) at per-row `pos` `[L]`: leaves the
/// leading `D - rd` untouched channels in place with zero copy. Returns false off the engine stream.
pub fn ropeTailInPlace(sc: *Scope, q: A, freqs: A, pos: A, L: usize, H: usize, D: usize, rd: usize) !bool {
    if (!mlx.engine.isStream(sc.s)) return false;
    if (rd == 0 or rd % 2 != 0) return false;
    const dt = mlx.mlx_array_dtype(q);
    const total_p = L * H * (rd / 2);
    if (total_p == 0) return false;
    const meta_v = [_]i32{ ci(L), ci(H) };
    const meta = try sc.ints(&meta_v, &.{meta_v.len});
    return metal_def.launchInPlace(sc.s, &rope_tail_ip_def, &.{ freqs, pos, meta }, &.{
        .{ .shape = mlx.getShape(q), .dt = dt },
    }, .{ total_p, 1, 1 }, .{ @min(total_p, 256), 1, 1 }, &.{
        .{ .name = "RD", .v = ci(rd) },
        .{ .name = "D", .v = ci(D) },
    }, &.{.{ .name = "T", .dt = dt }}, &.{q});
}

/// Writes `kvRow(kv)` directly into `ring` `[cap, D]` at slot `pos[l] % cap` in place (automatic CoW if `ring` is
/// shared). Returns false off the engine stream.
pub fn kvRowRingInPlace(sc: *Scope, kv: A, w: A, freqs: A, pos: A, rd: usize, eps: f32, qat: bool, ring: A, cap: usize) !bool {
    if (!mlx.engine.isStream(sc.s)) return false;
    const L = dim(kv, 0);
    const D = dim(kv, 1);
    if (cap == 0 or L > cap) return false;
    const dt = mlx.mlx_array_dtype(kv);
    if (mlx.mlx_array_dtype(ring) != dt) return false;
    const meta_v = [_]i32{ci(cap)};
    const meta = try sc.ints(&meta_v, &.{meta_v.len});
    const tg = ((D + 3) / 4 + 31) / 32 * 32;
    return metal_def.launchInPlace(sc.s, &kv_row_ring_ip_def, &.{ kv, w, freqs, pos, try f32Const(sc, &.{eps}), meta }, &.{
        .{ .shape = &.{ ci(cap), ci(D) }, .dt = dt },
    }, .{ tg, L, 1 }, .{ tg, 1, 1 }, &.{
        .{ .name = "RD", .v = ci(rd) },
        .{ .name = "D", .v = ci(D) },
        .{ .name = "QAT", .v = @intFromBool(qat) },
    }, &.{.{ .name = "T", .dt = dt }}, &.{ring});
}

/// In-place `ropeKvRing` on the engine stream: rotates `q` (`[L, H, D]` or `[L, H*D]`) tail pairs in place and writes
/// the `L` KV rows directly into `ring` `[cap, D]` without copying the untouched ring rows. Returns false off the
/// engine stream or when `rd` is 0/odd.
pub fn ropeKvRingInPlace(sc: *Scope, q: A, kv: A, w: A, freqs: A, pos: A, H: usize, rd: usize, eps: f32, qat: bool, ring: A, cap: usize) !bool {
    if (!mlx.engine.isStream(sc.s)) return false;
    if (rd == 0 or rd % 2 != 0) return false;
    const L = dim(kv, 0);
    const D = dim(kv, 1);
    if (cap == 0 or L > cap) return false;
    const dt = mlx.mlx_array_dtype(kv);
    if (mlx.mlx_array_dtype(q) != dt or mlx.mlx_array_dtype(ring) != dt) return false;
    const tg = ((D + 3) / 4 + 31) / 32 * 32;
    const total_p = L * H * (rd / 2);
    const qtgs = (total_p + tg - 1) / tg;
    const meta_v = [_]i32{ ci(cap), ci(H) };
    const meta = try sc.ints(&meta_v, &.{meta_v.len});
    return metal_def.launchInPlace(sc.s, &rope_kv_ring_ip_def, &.{ kv, w, freqs, pos, try f32Const(sc, &.{eps}), meta }, &.{
        .{ .shape = mlx.getShape(q), .dt = dt },
        .{ .shape = &.{ ci(cap), ci(D) }, .dt = dt },
    }, .{ (L + qtgs) * tg, 1, 1 }, .{ tg, 1, 1 }, &.{
        .{ .name = "RD", .v = ci(rd) },
        .{ .name = "D", .v = ci(D) },
        .{ .name = "QAT", .v = @intFromBool(qat) },
    }, &.{.{ .name = "T", .dt = dt }}, &.{ q, ring });
}

/// Whether `kvRow` serves rows of `D` channels.
pub fn kvRowFits(d: usize) bool {
    return d % 32 == 0 and d <= 4096;
}

/// The projected window row `kv` `[L, D]`: rms-normed by `w`, its tail rotated at `pos[row]`, and (`qat`) the fp8
/// round trip.
pub fn kvRow(sc: *Scope, kv: A, w: A, freqs: A, pos: A, rd: usize, eps: f32, qat: bool) !A {
    const L = dim(kv, 0);
    const D = dim(kv, 1);
    const dt = mlx.mlx_array_dtype(kv);
    var o: [1]A = undefined;
    const tg = ((D + 3) / 4 + 31) / 32 * 32;
    try launch(sc, &kv_row_def, &.{ kv, w, freqs, pos, try f32Const(sc, &.{eps}) }, &.{.{ .shape = &.{ ci(L), ci(D) }, .dt = dt }}, .{ tg, L, 1 }, .{ tg, 1, 1 }, &.{
        .{ .name = "RD", .v = ci(rd) }, .{ .name = "D", .v = ci(D) }, .{ .name = "QAT", .v = @intFromBool(qat) },
    }, &.{.{ .name = "T", .dt = dt }}, &o);
    return o[0];
}

/// Whether `compressPoolRms` serves `(kv, w)` of `groups` and `ratio`.
pub fn compressPoolRmsFits(d: usize, groups: usize, ratio: usize, out_dt: mlx.mlx_dtype) bool {
    if (groups == 0 or ratio == 0 or d < 256 or d > 512 or d % 256 != 0) return false;
    return out_dt == .bfloat16 or out_dt == .float32;
}

/// Fused compressor pool + RMSNorm: `out[g, d] = rms(out_dt(sum_r kv[g,r,d] * softmax(gate[g,r,d])), w, eps)`.
pub fn compressPoolRms(sc: *Scope, kv: A, gate: A, w: A, groups: usize, ratio: usize, eps: f32, out_dt: mlx.mlx_dtype) !A {
    const D = dim(kv, 1);
    var o: [1]A = undefined;
    try launch(sc, &compress_pool_rms_def, &.{ kv, gate, w, try f32Const(sc, &.{eps}) }, &.{.{ .shape = &.{ ci(groups), ci(D) }, .dt = out_dt }}, .{ 128, (groups + 3) / 4, 1 }, .{ 128, 1, 1 }, &.{
        .{ .name = "D", .v = ci(D) },
        .{ .name = "R", .v = ci(ratio) },
    }, &.{.{ .name = "OT", .dt = out_dt }}, &o);
    return o[0];
}

// ── attention ────────────────────────────────────────────────────────────

/// Decode attention for one (row, head) per threadgroup: the window rows the query sees (read from the ring after
/// this step's write) then its selected compressed rows (either unpacked `comp` or packed FP4 `ccodes`/`cscales`
/// decoded in registers to `KT` bit-identically), f32 online softmax split over NSG simdgroups, the sink in the
/// denominator only. meta = {p0, L, K, window, cap, n_comp, ratio}; `topk` entries < 0 or >= n_comp are skipped,
/// and a row under a ratio splits only its own min(K, (pos + 1) / ratio) picks.
fn attnDecBody(comptime packed_comp: bool) [:0]const u8 {
    return
    \\const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int i = threadgroup_position_in_grid.y, h = threadgroup_position_in_grid.x;
    \\const int p0 = meta[0], K = meta[2], window = meta[3], cap = meta[4], nc = meta[5];
    \\const int H = q_shape[1];
    \\const int V = D / 32;
    \\#ifdef SUSHI_METALLIB
    \\constexpr int D_CAP = 512, V_CAP = D_CAP / 32;
    \\#else
    \\constexpr int D_CAP = D, V_CAP = V;
    \\#endif
    \\const int pos = p0 + i;
    \\const int lo = metal::max(0, pos - window + 1);
    \\const int nw = pos - lo + 1;
    \\float qv[V_CAP], acc[V_CAP];
    \\#pragma clang loop unroll(full)
    \\for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; qv[v] = float(q[(size_t(i) * H + h) * D + lane * V + v]); acc[v] = 0.0f; }
    \\float mx = -INFINITY, den = 0.0f;
    \\const float scale = scal[0];
    \\const int Ki = meta[6] > 0 ? metal::min(K, (pos + 1) / meta[6]) : K;
    \\const int S = int(threadgroups_per_grid.z), sp = threadgroup_position_in_grid.z, chunk = (nw + Ki + S - 1) / S;
    \\const int t_lo = sp * chunk, t_hi = metal::min(nw + Ki, t_lo + chunk);
    \\for (int t = t_lo + sg; t < t_hi; t += NSG) {
    \\  float kv[V_CAP], dot = 0.0f;
    ++ (if (packed_comp)
        \\  if (t < nw) {
        \\    const device KT* rp = ring + size_t((lo + t) % cap) * D + lane * V;
        \\    if (V % 4 == 0) {
        \\      #pragma clang loop unroll(full)
        \\      for (int v = 0; v + 4 <= V_CAP; v += 4) {
        \\        if (v + 4 > V) break;
        \\        const metal::vec<KT, 4> u = *(const device metal::vec<KT, 4>*)(rp + v);
        \\        kv[v] = float(u.x); kv[v + 1] = float(u.y); kv[v + 2] = float(u.z); kv[v + 3] = float(u.w);
        \\      }
        \\    } else {
        \\      #pragma clang loop unroll(full)
        \\      for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; kv[v] = float(rp[v]); }
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; dot += qv[v] * kv[v]; }
        \\  } else {
        \\    const int c = topk[i * K + t - nw];
        \\    if (c < 0 || c >= nc) continue;
        \\    const device uchar* cp = ccodes + size_t(c) * (D / 2) + lane * (V / 2);
        \\    const device uchar* sc_row = cscales + size_t(c) * (D / G);
        \\    const float sc0 = (G >= V) ? scale_of(uint(sc_row[(lane * V) / G]), MODE) : 0.0f;
        \\    if (V % 8 == 0) {
        \\      #pragma clang loop unroll(full)
        \\      for (int b = 0; b + 4 <= V_CAP / 2; b += 4) {
        \\        if (b + 4 > V / 2) break;
        \\        const uint word = *(const device uint*)(cp + b);
        \\        #pragma clang loop unroll(full)
        \\        for (int j = 0; j < 4; ++j) {
        \\          const int bi = b + j;
        \\          const float sv = (G >= V) ? sc0 : scale_of(uint(sc_row[(lane * V + bi * 2) / G]), MODE);
        \\          const uint byte = (word >> (j * 8)) & 0xffu;
        \\          const float lv = E2M1[byte & 7u] * sv;
        \\          const float hv = E2M1[(byte >> 4) & 7u] * sv;
        \\          kv[2 * bi] = float(KT((byte & 8u) ? -lv : lv));
        \\          kv[2 * bi + 1] = float(KT((byte & 128u) ? -hv : hv));
        \\        }
        \\      }
        \\    } else {
        \\      #pragma clang loop unroll(full)
        \\      for (int b = 0; b < V_CAP / 2; ++b) {
        \\        if (b >= V / 2) break;
        \\        const float sv = (G >= V) ? sc0 : scale_of(uint(sc_row[(lane * V + b * 2) / G]), MODE);
        \\        const uint byte = uint(cp[b]);
        \\        const float lv = E2M1[byte & 7u] * sv;
        \\        const float hv = E2M1[(byte >> 4) & 7u] * sv;
        \\        kv[2 * b] = float(KT((byte & 8u) ? -lv : lv));
        \\        kv[2 * b + 1] = float(KT((byte & 128u) ? -hv : hv));
        \\      }
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; dot += qv[v] * kv[v]; }
        \\  }
    else
        \\  const device KT* row;
        \\  if (t < nw) row = ring + size_t((lo + t) % cap) * D;
        \\  else {
        \\    const int c = topk[i * K + t - nw];
        \\    if (c < 0 || c >= nc) continue;
        \\    row = comp + size_t(c) * D;
        \\  }
        \\  const device KT* rp = row + lane * V;
        \\  if (V % 4 == 0) {
        \\    #pragma clang loop unroll(full)
        \\    for (int v = 0; v + 4 <= V_CAP; v += 4) {
        \\      if (v + 4 > V) break;
        \\      const metal::vec<KT, 4> u = *(const device metal::vec<KT, 4>*)(rp + v);
        \\      kv[v] = float(u.x); kv[v + 1] = float(u.y); kv[v + 2] = float(u.z); kv[v + 3] = float(u.w);
        \\    }
        \\  } else {
        \\    #pragma clang loop unroll(full)
        \\    for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; kv[v] = float(rp[v]); }
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; dot += qv[v] * kv[v]; }
    ) ++ "\n" ++
        \\  const float s = metal::simd_sum(dot) * scale;
        \\  if (!metal::isfinite(s)) continue;
        \\  const float nm = metal::max(mx, s);
        \\  const float corr = metal::precise::exp(mx - nm), p = metal::precise::exp(s - nm);
        \\  den = den * corr + p;
        \\  #pragma clang loop unroll(full)
        \\  for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; acc[v] = acc[v] * corr + p * kv[v]; }
        \\  mx = nm;
        \\}
        \\threadgroup float t_acc[NSG * D_CAP];
        \\threadgroup float t_mx[NSG], t_den[NSG];
        \\#pragma clang loop unroll(full)
        \\for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; t_acc[sg * D + lane * V + v] = acc[v]; }
        \\if (lane == 0) { t_mx[sg] = mx; t_den[sg] = den; }
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    ;
}

const ATTN_DEC_BODY = attnDecBody(false);
const ATTN_DEC_PACKED_BODY = attnDecBody(true);
const ATTN_DEC_TAIL =
    \\const float sk_raw = float(sink[h]);
    \\const bool sk_fin = metal::isfinite(sk_raw);
    \\float M = sk_fin ? sk_raw : -INFINITY;
    \\for (int g = 0; g < NSG; ++g) if (t_den[g] > 0.0f && metal::isfinite(t_mx[g])) M = metal::max(M, t_mx[g]);
    \\const bool m_fin = metal::isfinite(M);
    \\float total = (sk_fin && m_fin) ? metal::precise::exp(sk_raw - M) : 0.0f;
    \\float w[NSG];
    \\for (int g = 0; g < NSG; ++g) {
    \\  w[g] = (t_den[g] > 0.0f && m_fin && metal::isfinite(t_mx[g])) ? metal::precise::exp(t_mx[g] - M) : 0.0f;
    \\  if (w[g] > 0.0f) total += t_den[g] * w[g];
    \\}
    \\for (int d = sg * 32 + lane; d < D; d += NSG * 32) {
    \\  float o = 0.0f;
    \\  for (int g = 0; g < NSG; ++g) if (w[g] > 0.0f) o += t_acc[g * D + d] * w[g];
    \\  OT ov = dsv41_unrope<OT>(OT((total > 0.0f) ? (o / total) : 0.0f), d, p0 + i, freqs, RD, D);
    \\  if (QAT != 0) ov = dsv41_fp8_store<OT>(ov);
    \\  out[dsv41_head_at(i, h, H, meta[1], OG) * D + d] = ov;
    \\}
;
pub const ATTN_DEC_SOURCE = ATTN_DEC_BODY ++ ATTN_DEC_TAIL;
pub const ATTN_DEC_PACKED_SOURCE = ATTN_DEC_PACKED_BODY ++ ATTN_DEC_TAIL;

/// The inverse rotation of the tail channel `d` of a head row the attention just wrote (`v`, at position `pos`):
/// pairs are adjacent lanes, so every lane of the simdgroup must call it. `P`: MLX passes a small input as a
/// constant pointer, else a device one.
const UNROPE_HEADER =
    \\template <typename OT, typename P>
    \\inline OT dsv41_unrope(OT v, int d, int pos, P freqs, int RD, int D) {
    \\  #pragma clang fp contract(off)
    \\  const float pv = metal::simd_shuffle_xor(float(v), ushort(1));
    \\  if (RD == 0 || d < D - RD) return v;
    \\  const bool even = (d - (D - RD)) % 2 == 0;
    \\  const float x1 = even ? float(v) : pv, x2 = even ? pv : float(v);
    \\  const float theta = float(pos) * freqs[(d - (D - RD)) / 2];
    \\  const float cs = metal::precise::cos(theta), sn = -metal::precise::sin(theta);
    \\  return OT(even ? x1 * cs - x2 * sn : x1 * sn + x2 * cs);
    \\}
;

pub const HEAD_AT_HEADER =
    \\// Head h of row i among L rows: `[L, H]`, or grouped `[OG, L, H / OG]` as an output projection's banks read it.
    \\inline size_t dsv41_head_at(int i, int h, int H, int L, int OG) {
    \\  if (OG == 0) return size_t(i) * H + h;
    \\  const int per = H / metal::max(OG, 1);
    \\  return (size_t(h / per) * L + i) * per + h % per;
    \\}
;

/// UNROPE_HEADER and the fp8 activation round trip of a simdgroup's 32 channels (one dsv41_qat group), for the
/// kernels that write the heads attnOut rounds next.
pub const HEADS_HEADER = qat_mod.QAT_HEADER ++ UNROPE_HEADER ++ VEC_LOAD_HEADER ++
    \\template <typename OT>
    \\inline OT dsv41_fp8_store(OT v) {
    \\  #pragma clang fp contract(off)
    \\  #pragma clang fp reassociate(off)
    \\  const float s = qat_scale<0>(metal::simd_max(metal::fabs(float(v))));
    \\  return static_cast<OT>(qat_round<0>(float(v), s));
    \\}
++ "\n" ++ HEAD_AT_HEADER;

/// Before a decode attention's body: one more threadgroup a row, past the heads', splits the row's hyper-connection
/// mixes `z` (`HC_SPLIT_BODY`). The attention neither waits for it nor feeds it, and outlasts it.
pub const ATTN_RIDE_PRE =
    \\if (threadgroup_position_in_grid.x == uint(q_shape[1])) {
    \\#pragma clang fp contract(off)
    \\  if (simdgroup_index_in_threadgroup != 0u || threadgroup_position_in_grid.z != 0u) return;
    \\  const int l = threadgroup_position_in_grid.y;
++ "\n" ++ HC_SPLIT_GLOBAL ++ HC_SPLIT_BODY ++
    \\  return;
    \\}
    \\
;

/// `ATTN_DEC_SOURCE` over one of S splits of its rows: the split's max, sum and unnormalized output
/// (`ATTN_MERGE_SOURCE` finishes it).
const ATTN_SPLIT_TAIL =
    \\float M = -INFINITY, l = 0.0f, w[NSG];
    \\for (int g = 0; g < NSG; ++g) if (t_den[g] > 0.0f && metal::isfinite(t_mx[g])) M = metal::max(M, t_mx[g]);
    \\const bool m_fin = metal::isfinite(M);
    \\for (int g = 0; g < NSG; ++g) {
    \\  w[g] = (t_den[g] > 0.0f && m_fin && metal::isfinite(t_mx[g])) ? metal::precise::exp(t_mx[g] - M) : 0.0f;
    \\  if (w[g] > 0.0f) l += t_den[g] * w[g];
    \\}
    \\const size_t base = (size_t(i) * H + h) * S + sp;
    \\for (int d = sg * 32 + lane; d < D; d += NSG * 32) {
    \\  float o = 0.0f;
    \\  for (int g = 0; g < NSG; ++g) if (w[g] > 0.0f) o += t_acc[g * D + d] * w[g];
    \\  pacc[base * D + d] = o;
    \\}
    \\if (sg == 0 && lane == 0) { pm[base] = M; pl[base] = l; }
;
pub const ATTN_SPLIT_SOURCE = ATTN_DEC_BODY ++ ATTN_SPLIT_TAIL;
pub const ATTN_SPLIT_PACKED_SOURCE = ATTN_DEC_PACKED_BODY ++ ATTN_SPLIT_TAIL;

pub const ATTN_DEC_RIDE_SOURCE = ATTN_RIDE_PRE ++ ATTN_DEC_SOURCE;
pub const ATTN_DEC_PACKED_RIDE_SOURCE = ATTN_RIDE_PRE ++ ATTN_DEC_PACKED_SOURCE;
pub const ATTN_SPLIT_RIDE_SOURCE = ATTN_RIDE_PRE ++ ATTN_SPLIT_SOURCE;
pub const ATTN_SPLIT_PACKED_RIDE_SOURCE = ATTN_RIDE_PRE ++ ATTN_SPLIT_PACKED_SOURCE;

/// The S partials of one (row, head) `ATTN_SPLIT_SOURCE` wrote, merged with the sink in the denominator, then the
/// inverse rotation and optional FP8 QAT: zero-barrier per-simdgroup parallel split-weight softmax in registers, then
/// each thread processes 1 aligned pair (`float2` load, single cos/sin inverse RoPE, `vec<OT, 2>` store).
pub const ATTN_MERGE_SOURCE =
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint lane = thread_index_in_simdgroup;
    \\const int h = threadgroup_position_in_grid.y, i = threadgroup_position_in_grid.z;
    \\const int H = pm_shape[1], S = pm_shape[2];
    \\const size_t base = (size_t(i) * H + h) * S;
    \\const int c0 = int(tid) * 2;
    \\const float sk_raw = float(sink[h]);
    \\const bool sk_fin = metal::isfinite(sk_raw);
    \\const float sk = sk_fin ? sk_raw : -INFINITY;
    \\float total;
    \\float2 o2 = float2(0.0f);
    \\if (S <= 32) {
    \\  const float lj = int(lane) < S ? pl[base + lane] : 0.0f;
    \\  const float pmj = int(lane) < S ? pm[base + lane] : -INFINITY;
    \\  const bool live = int(lane) < S && (lj > 0.0f) && metal::isfinite(pmj);
    \\  const float pj = live ? pmj : -INFINITY;
    \\  const float M = metal::max(sk, metal::simd_max(pj));
    \\  const bool m_fin = metal::isfinite(M);
    \\  const float wj = (live && m_fin) ? metal::precise::exp(pj - M) : 0.0f;
    \\  const float ljwj = (wj > 0.0f) ? (lj * wj) : 0.0f;
    \\  total = (sk_fin && m_fin) ? metal::precise::exp(sk - M) : 0.0f;
    \\  auto add_split = [&](int j) {
    \\    const float w = metal::simd_shuffle(wj, ushort(j));
    \\    total += metal::simd_shuffle(ljwj, ushort(j));
    \\    if (w > 0.0f && ((D >= 64 && (D & 63) == 0) || c0 < D)) o2 += dsv41_ld2(pacc + (base + j) * D + c0) * w;
    \\  };
    \\  if (S == 16) {
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < 16; ++j) add_split(j);
    \\  } else {
    \\    for (int j = 0; j < S; ++j) add_split(j);
    \\  }
    \\} else {
    \\  float M = sk;
    \\  for (int j = 0; j < S; ++j) {
    \\    const float lj = pl[base + j];
    \\    const float pmj = pm[base + j];
    \\    if (lj > 0.0f && metal::isfinite(pmj)) M = metal::max(M, pmj);
    \\  }
    \\  const bool m_fin = metal::isfinite(M);
    \\  total = (sk_fin && m_fin) ? metal::precise::exp(sk - M) : 0.0f;
    \\  for (int j = 0; j < S; ++j) {
    \\    const float lj = pl[base + j];
    \\    const float pmj = pm[base + j];
    \\    if (!(lj > 0.0f) || !metal::isfinite(pmj)) continue;
    \\    const float w = m_fin ? metal::precise::exp(pmj - M) : 0.0f;
    \\    if (w > 0.0f) {
    \\      total += lj * w;
    \\      if (c0 < D) o2 += dsv41_ld2(pacc + (base + j) * D + c0) * w;
    \\    }
    \\  }
    \\}
    \\if (c0 >= D) return;
    \\float v0 = float(OT((total > 0.0f) ? (o2.x / total) : 0.0f));
    \\float v1 = float(OT((total > 0.0f) ? (o2.y / total) : 0.0f));
    \\if (RD > 0 && c0 >= D - RD) {
    \\  #pragma clang fp contract(off)
    \\  const float theta = float(meta[0] + i) * freqs[(c0 - (D - RD)) / 2];
    \\  const float cs = metal::precise::cos(theta), sn = -metal::precise::sin(theta);
    \\  const float x1 = v0, x2 = v1;
    \\  v0 = float(OT(x1 * cs - x2 * sn));
    \\  v1 = float(OT(x1 * sn + x2 * cs));
    \\}
    \\if (QAT != 0) {
    \\  #pragma clang fp contract(off)
    \\  #pragma clang fp reassociate(off)
    \\  float amax = metal::max(metal::fabs(v0), metal::fabs(v1));
    \\  amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
    \\  amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(2)));
    \\  amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(4)));
    \\  amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8)));
    \\  const float s = qat_scale<0>(amax);
    \\  v0 = float(static_cast<OT>(qat_round<0>(v0, s)));
    \\  v1 = float(static_cast<OT>(qat_round<0>(v1, s)));
    \\}
    \\*(device metal::vec<OT, 2>*)(out + dsv41_head_at(i, h, H, meta[1], OG) * D + c0) = metal::vec<OT, 2>(OT(v0), OT(v1));
;

/// A wide span's softmax, one simdgroup per (row, head): the raw window scores `lw` [L*H, Wk] under the band
/// (query l sees columns (wp + l - window, wp + l]), the raw selected scores `lc` [L, H, K] where the pick is >= 0,
/// scaled by `scal` here in f32, max and sum in f32 with the sink in the denominator only, the normalized
/// probabilities written in `OT`. NJ columns a lane. meta = {wp, window, Wk, K}.
pub const ATTN_SOFTMAX_SOURCE =
    \\const uint lane = thread_index_in_simdgroup;
    \\const int h = thread_position_in_grid.x / 32, l = thread_position_in_grid.y;
    \\const int H = sink_shape[1];
    \\const int wp = meta[0], window = meta[1], Wk = meta[2], K = meta[3];
    \\const int N = Wk + K;
    \\const float scale = scal[0];
    \\const size_t rw = size_t(l) * H + h;
    \\#ifdef SUSHI_METALLIB
    \\constexpr int NJ_CAP = 32;
    \\#else
    \\constexpr int NJ_CAP = NJ;
    \\#endif
    \\float s[NJ_CAP];
    \\float mx = -INFINITY;
    \\#pragma clang loop unroll(full)
    \\for (int j = 0; j < NJ_CAP; ++j) {
    \\  if (j >= NJ) break;
    \\  const int c = lane + 32 * j;
    \\  float v = -INFINITY;
    \\  if (c < Wk) { if (c <= wp + l && c + window > wp + l) v = scale * float(lw[rw * Wk + c]); }
    \\  else if (c < N) { if (topk[size_t(l) * K + c - Wk] >= 0) v = scale * float(lc[rw * K + c - Wk]); }
    \\  s[j] = v;
    \\  mx = metal::max(mx, v);
    \\}
    \\mx = metal::simd_max(mx);
    \\const float sk_raw = float(sink[h]);
    \\const bool sk_fin = metal::isfinite(sk_raw);
    \\const float sk = sk_fin ? sk_raw : -INFINITY;
    \\const float M = metal::max(mx, sk);
    \\const bool m_fin = metal::isfinite(M);
    \\float den = 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (int j = 0; j < NJ_CAP; ++j) {
    \\  if (j >= NJ) break;
    \\  const float p = (m_fin && metal::isfinite(s[j])) ? metal::precise::exp(s[j] - M) : 0.0f;
    \\  s[j] = p;
    \\  den += p;
    \\}
    \\den = metal::simd_sum(den) + ((sk_fin && m_fin) ? metal::precise::exp(sk - M) : 0.0f);
    \\const float inv = (den > 0.0f) ? (1.0f / den) : 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (int j = 0; j < NJ_CAP; ++j) {
    \\  if (j >= NJ) break;
    \\  const int c = lane + 32 * j;
    \\  if (c < Wk) pw[rw * Wk + c] = OT(s[j] * inv);
    \\  else if (c < N) pc[rw * K + c - Wk] = OT(s[j] * inv);
    \\}
;

var attn_dec_def = Def{ .name = "dsv41_attn_decode", .ins = &.{ "q", "ring", "comp", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_DEC_SOURCE, .header = HEADS_HEADER };
var attn_split_def = Def{ .name = "dsv41_attn_split", .ins = &.{ "q", "ring", "comp", "topk", "sink", "meta", "scal" }, .outs = &.{ "pacc", "pm", "pl" }, .source = ATTN_SPLIT_SOURCE };
var attn_dec_ride_def = Def{ .name = "dsv41_attn_decode_ride", .ins = &.{ "q", "ring", "comp", "topk", "sink", "meta", "scal", "freqs", "z", "eps" }, .outs = &.{ "out", "pre", "post", "comb" }, .source = ATTN_RIDE_PRE ++ ATTN_DEC_SOURCE, .header = HEADS_HEADER };
var attn_split_ride_def = Def{ .name = "dsv41_attn_split_ride", .ins = &.{ "q", "ring", "comp", "topk", "sink", "meta", "scal", "z", "eps" }, .outs = &.{ "pacc", "pm", "pl", "pre", "post", "comb" }, .source = ATTN_RIDE_PRE ++ ATTN_SPLIT_SOURCE };
var attn_dec_packed_def = Def{ .name = "dsv41_attn_decode_packed", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_DEC_PACKED_SOURCE, .header = HEADS_HEADER ++ "\n" ++ qat_mod.PACK_HEADER };
var attn_split_packed_def = Def{ .name = "dsv41_attn_split_packed", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "sink", "meta", "scal" }, .outs = &.{ "pacc", "pm", "pl" }, .source = ATTN_SPLIT_PACKED_SOURCE, .header = qat_mod.PACK_HEADER };
var attn_dec_packed_ride_def = Def{ .name = "dsv41_attn_decode_packed_ride", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "sink", "meta", "scal", "freqs", "z", "eps" }, .outs = &.{ "out", "pre", "post", "comb" }, .source = ATTN_RIDE_PRE ++ ATTN_DEC_PACKED_SOURCE, .header = HEADS_HEADER ++ "\n" ++ qat_mod.PACK_HEADER };
var attn_split_packed_ride_def = Def{ .name = "dsv41_attn_split_packed_ride", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "sink", "meta", "scal", "z", "eps" }, .outs = &.{ "pacc", "pm", "pl", "pre", "post", "comb" }, .source = ATTN_RIDE_PRE ++ ATTN_SPLIT_PACKED_SOURCE, .header = qat_mod.PACK_HEADER };
var attn_merge_def = Def{ .name = "dsv41_attn_merge", .ins = &.{ "pacc", "pm", "pl", "sink", "meta", "freqs" }, .outs = &.{"out"}, .source = ATTN_MERGE_SOURCE, .header = HEADS_HEADER };
var attn_softmax_def = Def{ .name = "dsv41_attn_softmax", .ins = &.{ "lw", "lc", "topk", "sink", "meta", "scal" }, .outs = &.{ "pw", "pc" }, .source = ATTN_SOFTMAX_SOURCE };

const attn_dec_nsg = 8;

/// Threadgroups a (row, head) splits its `rows` (window + selected) into: one per 160 rows.
pub fn attnSplits(rows: usize) usize {
    return @max(1, @min(8, rows / 160));
}

/// Threadgroups a (row, 16-head NAX block) splits its `rows` into: 10 full 16-row tiles per split at 640 rows
/// (4 splits → 16 TGs at L=1, 64 TGs at L=4, 128 TGs at L=8) and 1 split on 128-row window-only layers.
pub fn attnNaxSplits(rows: usize) usize {
    return @max(1, @min(16, (rows + 159) / 160));
}

pub const DecodeArgs = struct {
    /// `[L, H, D]` roped queries.
    q: A,
    /// The window ring `[cap, D]`, already holding this step's rows.
    ring: A,
    /// `[n_comp, D]` compressed rows (or packed codes `[cap_comp, D/2]` when `comp_scales` is set) with `topk` `[L, K]`
    /// int32 picks (-1 = none), or none.
    comp: A = sc_mod.none,
    /// When set, `comp` holds packed FP4 codes and `comp_scales` holds their `[cap_comp, D / pack_group]` u8 scales.
    comp_scales: A = sc_mod.none,
    comp_n: usize = 0,
    pack_mode: qat_mod.Qat = .fp4_e4m3,
    pack_group: usize = 0,
    topk: A = sc_mod.none,
    /// `[1, H, 1]` f32.
    sink: A,
    p0: usize,
    window: usize,
    scale: f32,
    /// The inverse rotation of the heads' tail (`rd` channels, `freqs`), or `rd` 0.
    freqs: A = sc_mod.none,
    rd: usize = 0,
    /// The heads leave through attnOut's fp8 round trip (groups of 32 channels).
    qat_fp8: bool = false,
    out_dt: mlx.mlx_dtype,
    /// The compression ratio the picks were made at: row i carries the min(K, (p0 + i + 1) / ratio) picks its one-row
    /// step would, and splits its columns as that step does. 0: every row carries K.
    ratio: usize = 0,
    /// Where one launch serves the block the heads leave as `[groups, L, H / groups * D]`, the banks a grouped output
    /// projection reads, and `grouped` is set; else they leave `[L, H, D]`.
    groups: usize = 0,
    grouped: ?*bool = null,
    /// A stage's mixes for the launch to split beside the heads (`hcSplitZ`), where one launch serves the block:
    /// `split` is then set.
    mixes: ?StageMixes = null,
    split: ?*?HcSplit = null,
    /// Where rows can take two split counts (`ratio`), launch row 0 apart from the rows after it as those are: how a
    /// load warms their launches at a context that holds one count.
    apart: bool = false,
    /// When true and `attnDecodeNaxFits` holds, run Q·K and P·V over the 16-head MQA tiles on the NAX matrix units.
    nax: bool = false,
};

/// The mixes `z` `[L, (2 + hc) * hc]` of a hyper-connection stage and what splits them; `eps` is `hcEps`.
pub const StageMixes = struct { z: A, hc: usize, iters: usize, eps: A };

/// Whether `attnDecode` serves head rows of `d` channels.
pub fn attnDecodeFits(d: usize) bool {
    return d > 0 and d % 32 == 0 and d <= 512;
}

pub var attn_smat_override: ?bool = null;
var attn_smat_cache: std.atomic.Value(u8) = .init(0);

/// Opt-in 16-head MQA `simdgroup_matrix` decode/verify attention on non-NAX GPUs (`SUSHI_DSV41_ATTN_SMAT=1` enables; default off).
pub fn attnSmatOn() bool {
    if (attn_smat_override) |v| return v;
    const cached = attn_smat_cache.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = blk: {
        const raw = std.c.getenv("SUSHI_DSV41_ATTN_SMAT") orelse break :blk false;
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "true");
    };
    attn_smat_cache.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Whether `attnDecode` can serve Q·K and P·V over 16-head MQA tiles on `simdgroup_matrix` (`HB = 16`, `NSG = 8`, `KT = 16`).
pub fn attnDecodeSmatFits(h: usize, d: usize, q_dt: mlx.mlx_dtype, ring_dt: mlx.mlx_dtype, packed_comp: bool, pack_group: usize) bool {
    if (nax_gate.verifyQmmNaxAvailable() or !attnSmatOn() or h == 0 or h % 16 != 0 or d == 0 or d % (8 * 32) != 0 or d > 512) return false;
    if (q_dt != .bfloat16 or q_dt != ring_dt) return false;
    if (packed_comp and (pack_group < 8 or pack_group % 8 != 0 or d % pack_group != 0)) return false;
    return true;
}

/// Whether `attnDecode` can serve Q·K and P·V on the NAX matrix units (`HB = 16`, `NSG = 8`, `KT = 16`).
pub fn attnDecodeNaxFits(h: usize, d: usize, q_dt: mlx.mlx_dtype, ring_dt: mlx.mlx_dtype, packed_comp: bool, pack_group: usize) bool {
    if (!nax_gate.verifyQmmNaxAvailable() or h == 0 or h % 16 != 0 or d == 0 or d % (8 * 32) != 0 or d > 512) return false;
    if (q_dt != .bfloat16 or q_dt != ring_dt) return false;
    if (packed_comp and (pack_group < 8 or pack_group % 8 != 0 or d % pack_group != 0)) return false;
    return true;
}

/// Whether `attnDecode` can unpack FP4 compressed rows in registers for head dim `d` and scale group `group`.
pub fn attnDecodePackedFits(d: usize, group: usize) bool {
    if (!attnDecodeFits(d) or group < 2 or group % 2 != 0) return false;
    const v = d / 32;
    return v % 2 == 0 and d % group == 0 and (group % v == 0 or v % group == 0);
}

/// The splits row `r` of the block takes: those of its one-row step.
fn rowSplits(a: DecodeArgs, K: usize, r: usize, use_nax: bool) usize {
    const rows = a.window + if (a.ratio > 0) @min(K, (a.p0 + r + 1) / a.ratio) else K;
    return if (use_nax) attnNaxSplits(rows) else attnSplits(rows);
}

/// The heads `[L, H, D]` of a decode block, softmax over window and selected rows with the sink, inverse-rotated.
/// With `ratio` a row splits its columns as its one-row step does, so rows that take different split counts run as
/// separate launches.
pub fn attnDecode(sc: *Scope, a: DecodeArgs) !A {
    const K = if (a.topk.ctx != null) dim(a.topk, 1) else 0;
    const L = dim(a.q, 0);
    const packed_comp = K > 0 and a.comp_scales.ctx != null;
    const use_nax = mlx.engine.isStream(sc.s) and ((a.nax and attnDecodeNaxFits(dim(a.q, 1), dim(a.q, 2), mlx.mlx_array_dtype(a.q), mlx.mlx_array_dtype(a.ring), packed_comp, a.pack_group)) or (!a.nax and attnDecodeSmatFits(dim(a.q, 1), dim(a.q, 2), mlx.mlx_array_dtype(a.q), mlx.mlx_array_dtype(a.ring), packed_comp, a.pack_group)));
    const parts = try sc.a.alloc(A, L);
    defer sc.a.free(parts);
    var np: usize = 0;
    var r0: usize = 0;
    while (r0 < L) {
        const s0 = rowSplits(a, K, r0, use_nax);
        var r1 = r0 + 1;
        while (r1 < L and rowSplits(a, K, r1, use_nax) == s0 and !(a.apart and a.ratio > 0 and K > 0 and r1 == 1)) r1 += 1;
        if (r0 == 0 and r1 == L) return attnDecodeSplit(sc, a, s0);
        var g = a;
        g.groups = 0;
        g.mixes = null;
        g.q = try sc.slice(a.q, 0, r0, r1);
        g.topk = try sc.slice(a.topk, 0, r0, r1);
        g.p0 = a.p0 + r0;
        parts[np] = try attnDecodeSplit(sc, g, s0);
        np += 1;
        r0 = r1;
    }
    return sc.concat(parts[0..np], 0);
}

pub fn attnDecodeSplit(sc: *Scope, a: DecodeArgs, splits: usize) !A {
    const L = dim(a.q, 0);
    const H = dim(a.q, 1);
    const D = dim(a.q, 2);
    const K = if (a.topk.ctx != null) dim(a.topk, 1) else 0;
    const kt = mlx.mlx_array_dtype(a.ring);
    const packed_comp = K > 0 and a.comp_scales.ctx != null;
    if (!attnDecodeFits(D)) return error.TensorShape;
    if (a.rd > D or a.rd % 2 != 0) return error.TensorShape;
    if (packed_comp and !attnDecodePackedFits(D, a.pack_group)) return error.TensorShape;
    if (a.mixes) |r| if (r.hc == 0 or r.hc > 5 or r.iters == 0) return error.TensorShape;
    const nc: usize = if (K == 0) 0 else if (packed_comp and a.comp_n > 0) a.comp_n else dim(a.comp, 0);
    const meta_v = [_]i32{ ci(a.p0), ci(L), ci(K), ci(a.window), ci(dim(a.ring, 0)), ci(nc), ci(a.ratio) };
    const meta = try sc.ints(&meta_v, &.{meta_v.len});
    const scal = try f32Const(sc, &.{a.scale});
    const comp = if (K > 0 and !packed_comp) try sc.astype(a.comp, kt) else a.ring;
    const ids = if (K > 0) try sc.astype(a.topk, .int32) else meta;
    const freqs = if (a.rd > 0) a.freqs else try sc.zeros(&.{1}, .float32);
    const og = a.groups;
    const out_shape: []const c_int = if (og > 0) &.{ ci(og), ci(L), ci(H / og * D) } else &.{ ci(L), ci(H), ci(D) };
    if (og > 0) if (a.grouped) |g| {
        g.* = true;
    };
    // A riding split takes one more threadgroup a row, past the heads'.
    const ride = a.mixes;
    if (a.nax and mlx.engine.isStream(sc.s) and attnDecodeNaxFits(H, D, mlx.mlx_array_dtype(a.q), kt, packed_comp, a.pack_group)) {
        return attnDecodeNaxSplit(sc, a, splits, L, H, D, kt, packed_comp, comp, ids, meta, scal, freqs, og, out_shape);
    }
    if (!a.nax and mlx.engine.isStream(sc.s) and attnDecodeSmatFits(H, D, mlx.mlx_array_dtype(a.q), kt, packed_comp, a.pack_group)) {
        return attnDecodeSmatSplit(sc, a, splits, L, H, D, kt, packed_comp, comp, ids, meta, scal, freqs, og, out_shape);
    }
    const grid: Grid = .{ (H + @intFromBool(ride != null)) * attn_dec_nsg * 32, L, splits };
    const tg: Grid = .{ attn_dec_nsg * 32, 1, 1 };
    // The split count is the grid's depth, read by the kernels, so a context crossing a split step compiles nothing.
    const common = [_]Tmpl{ .{ .name = "D", .v = ci(D) }, .{ .name = "NSG", .v = attn_dec_nsg } };
    const pack_tm = [_]Tmpl{ .{ .name = "G", .v = ci(a.pack_group) }, .{ .name = "MODE", .v = qat_mod.packMode(a.pack_mode) } };
    const hc = if (ride) |r| r.hc else 0;
    const rides = [_]Tmpl{ .{ .name = "HC", .v = ci(hc) }, .{ .name = "ITERS", .v = ci(if (ride) |r| r.iters else 0) } };
    const split_outs = [_]OutSpec{
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc), ci(hc) }, .dt = .float32 },
    };
    if (splits == 1) {
        const tm = common ++ [_]Tmpl{ .{ .name = "RD", .v = ci(a.rd) }, .{ .name = "QAT", .v = @intFromBool(a.qat_fp8) }, .{ .name = "OG", .v = ci(og) } };
        const dts: []const TDtype = &.{ .{ .name = "KT", .dt = kt }, .{ .name = "OT", .dt = a.out_dt } };
        const out = [_]OutSpec{.{ .shape = out_shape, .dt = a.out_dt }};
        var o: [4]A = undefined;
        if (packed_comp) {
            if (ride) |r| {
                try launch(sc, &attn_dec_packed_ride_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, a.sink, meta, scal, freqs, r.z, r.eps }, &(out ++ split_outs), grid, tg, &(tm ++ pack_tm ++ rides), dts, &o);
                if (a.split) |sp| sp.* = .{ .pre = o[1], .post = o[2], .comb = o[3] };
            } else try launch(sc, &attn_dec_packed_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, a.sink, meta, scal, freqs }, &out, grid, tg, &(tm ++ pack_tm), dts, o[0..1]);
        } else if (ride) |r| {
            try launch(sc, &attn_dec_ride_def, &.{ a.q, a.ring, comp, ids, a.sink, meta, scal, freqs, r.z, r.eps }, &(out ++ split_outs), grid, tg, &(tm ++ rides), dts, &o);
            if (a.split) |sp| sp.* = .{ .pre = o[1], .post = o[2], .comb = o[3] };
        } else try launch(sc, &attn_dec_def, &.{ a.q, a.ring, comp, ids, a.sink, meta, scal, freqs }, &out, grid, tg, &tm, dts, o[0..1]);
        return o[0];
    }
    const part_outs = [_]OutSpec{
        .{ .shape = &.{ ci(L), ci(H), ci(splits), ci(D) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(H), ci(splits) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(H), ci(splits) }, .dt = .float32 },
    };
    var parts: [6]A = undefined;
    if (packed_comp) {
        if (ride) |r| {
            try launch(sc, &attn_split_packed_ride_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, a.sink, meta, scal, r.z, r.eps }, &(part_outs ++ split_outs), grid, tg, &(common ++ pack_tm ++ rides), &.{.{ .name = "KT", .dt = kt }}, &parts);
            if (a.split) |sp| sp.* = .{ .pre = parts[3], .post = parts[4], .comb = parts[5] };
        } else try launch(sc, &attn_split_packed_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, a.sink, meta, scal }, &part_outs, grid, tg, &(common ++ pack_tm), &.{.{ .name = "KT", .dt = kt }}, parts[0..3]);
    } else if (ride) |r| {
        try launch(sc, &attn_split_ride_def, &.{ a.q, a.ring, comp, ids, a.sink, meta, scal, r.z, r.eps }, &(part_outs ++ split_outs), grid, tg, &(common ++ rides), &.{.{ .name = "KT", .dt = kt }}, &parts);
        if (a.split) |sp| sp.* = .{ .pre = parts[3], .post = parts[4], .comb = parts[5] };
    } else try launch(sc, &attn_split_def, &.{ a.q, a.ring, comp, ids, a.sink, meta, scal }, &part_outs, grid, tg, &common, &.{.{ .name = "KT", .dt = kt }}, parts[0..3]);
    var o: [1]A = undefined;
    const merge_tg = (D / 2 + 31) / 32 * 32;
    try launch(sc, &attn_merge_def, &.{ parts[0], parts[1], parts[2], a.sink, meta, freqs }, &.{.{ .shape = out_shape, .dt = a.out_dt }}, .{ merge_tg, H, L }, .{ merge_tg, 1, 1 }, &.{
        .{ .name = "D", .v = ci(D) }, .{ .name = "RD", .v = ci(a.rd) }, .{ .name = "QAT", .v = @intFromBool(a.qat_fp8) }, .{ .name = "OG", .v = ci(og) },
    }, &.{.{ .name = "OT", .dt = a.out_dt }}, &o);
    return o[0];
}

/// The most window + selected columns `attnWide` scores (NJ <= 32 floats a lane).
pub const attn_softmax_max_cols = 1024;

pub const Probs = struct { pw: A, pc: A };

/// Normalized f16 probabilities of a wide span: `lw` `[L * H, Wk]` raw window scores under the band that starts
/// at `wp`, `lc` `[L, H, K]` raw selected scores where `topk` `[L, K]` >= 0 (else `lw`, `topk` unread), `scale`
/// applied here in f32, the sink in the denominator only.
pub fn attnSoftmax(sc: *Scope, lw: A, lc: A, topk: A, sink: A, wp: usize, window: usize, scale: f32, L: usize, H: usize, K: usize) !Probs {
    const Wk = dim(lw, 1);
    const nj = (Wk + K + 127) / 128 * 4;
    if (nj == 0 or nj > 32) return error.TensorShape;
    const meta_v = [_]i32{ ci(wp), ci(window), ci(Wk), ci(K) };
    const meta = try sc.ints(&meta_v, &.{meta_v.len});
    const h16 = mlx.mlx_dtype.float16;
    var o: [2]A = undefined;
    try launch(sc, &attn_softmax_def, &.{ lw, lc, if (K > 0) topk else meta, sink, meta, try f32Const(sc, &.{scale}) }, &.{
        .{ .shape = &.{ ci(L * H), ci(Wk) }, .dt = h16 },
        .{ .shape = &.{ ci(if (K > 0) L else 1), ci(if (K > 0) H else 1), ci(@max(K, 1)) }, .dt = h16 },
    }, .{ H * 32, L, 1 }, .{ @min(H * 32, 128), 1, 1 }, &.{.{ .name = "NJ", .v = ci(nj) }}, &.{.{ .name = "OT", .dt = h16 }}, &o);
    return .{ .pw = o[0], .pc = o[1] };
}

/// A wide span's attention with f16 GEMMs and the softmax kernel: `attnCore` with the window band starting at `wp`
/// (query i sees window rows (wp + i - window, wp + i]). The operands convert to f16 exactly (fp8/fp4 codes times
/// powers of two) and the keys are rms-normed, so nothing nears f16's maximum; q carries the power of two under
/// `scale` so the raw scores sit within 2x of the logits, and the kernel applies the rest in f32. Result `[L, H, D]`.
pub fn attnWide(sc: *Scope, sink: A, q: A, keys_w: A, wp: usize, window: usize, comp_rows: A, topk: A, scale: f32, out_dt: mlx.mlx_dtype) !A {
    const L = dim(q, 0);
    const H = dim(q, 1);
    const D = dim(q, 2);
    const K = if (comp_rows.ctx != null) dim(topk, 1) else 0;
    const h16 = mlx.mlx_dtype.float16;
    const pow2 = @exp2(@floor(@log2(scale)));
    const qh = try sc.astype(try sc.mul(q, try sc.astype(try sc.f(pow2), mlx.mlx_array_dtype(q))), h16);
    const kw = try sc.astype(keys_w, h16);
    const lw = try sc.matmul(try sc.reshape(qh, &.{ ci(L * H), ci(D) }), try sc.t2(kw));
    var g = sc_mod.none;
    var lc = lw;
    var picks = sc_mod.none;
    if (K > 0) {
        picks = try sc.astype(topk, .int32);
        g = try sc.take(try sc.astype(comp_rows, h16), try sc.maximum(picks, try sc.i(0)), 0);
        lc = try sc.matmul(qh, try sc.transpose(g, &.{ 0, 2, 1 }));
    }
    const p = try attnSoftmax(sc, lw, lc, picks, sink, wp, window, scale / pow2, L, H, K);
    var o = try sc.reshape(try sc.matmul(p.pw, kw), &.{ ci(L), ci(H), ci(D) });
    if (K > 0) o = try sc.add(o, try sc.matmul(p.pc, g));
    return sc.astype(o, out_dt);
}

/// Wide-span attention in one pass per `(query row, HB heads)`: window rows from `wp` then `K` picked rows (`topk`
/// outside `[0, nc)` skipped) load straight into register fragments (<16 KB TG SRAM) with sink-seeded f32 softmax.
/// With EPI writes inverse-rotated QAT `[og, L, GIN]` at `meta[4] + l`; `meta = {wp, window, K, nc, pos0}`.
const ATTN_FUSED_HEAD =
    \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int l = threadgroup_position_in_grid.y, h0 = threadgroup_position_in_grid.x * HB;
    \\const int wp = meta[0], window = meta[1], K = meta[2], nc = meta[3];
    \\const int H = q_shape[1];
    \\const int c1 = wp + l, c0 = metal::max(0, c1 - window + 1), nw = c1 - c0 + 1, total = nw + K;
    \\constexpr int RT = HB / 8, KC = KT / 8, NT = NSG * 32, TPH = NT / HB, NJ = KT / TPH, SP_STRIDE = HB + 4;
    \\const int DS = D / NSG, DT = DS / 8;
    \\#ifdef SUSHI_METALLIB
    \\constexpr int D_CAP = 512, DT_CAP = D_CAP / (NSG * 8);
    \\#else
    \\constexpr int D_CAP = D, DT_CAP = DT;
    \\#endif
    \\const int d0 = int(sg) * DS;
    \\const short qid = short(lane) / 4;
    \\const short fm = (qid & 4) + ((short(lane) / 2) % 4), fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
    \\alignas(16) threadgroup float sp[NSG * KT * SP_STRIDE];
    \\alignas(16) threadgroup float pf[HB * KT];
    \\threadgroup float cr[HB], rl[HB];
    \\const int hh = int(tid) / TPH, sub = int(tid) % TPH;
    \\constexpr float LOG2E = 1.4426950408889634f;
    \\const float sink_val = float(sink[h0 + hh]) * LOG2E;
    \\const bool sink_fin = metal::isfinite(sink_val);
    \\float m = sink_fin ? sink_val : -INFINITY, lsum = sink_fin ? 1.0f : 0.0f;
    \\const float scale = scal[0] * LOG2E;
    \\metal::simdgroup_matrix<T, 8, 8> qt[RT][DT_CAP];
    \\metal::simdgroup_matrix<float, 8, 8> o[RT][DT_CAP];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < RT; ++r)
    \\  #pragma clang loop unroll(full)
    \\  for (int d = 0; d < DT_CAP; ++d) {
    \\    if (d >= DT) break;
    \\    metal::simdgroup_load(qt[r][d], q + (size_t(l) * H + h0 + r * 8) * D + d0 + d * 8, D, metal::ulong2(0, 0), true);
    \\    o[r][d] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\  }
;

/// Direct-to-register tile load + `K * Q^T` scoring: `comp` holds picked rows as T, `topk` indexing its first `nc`.
const ATTN_FUSED_LOAD_ROWS =
    \\  metal::simdgroup_matrix<T, 8, 8> kv[KC][DT_CAP];
    \\  metal::simdgroup_matrix<float, 8, 8> s[KC][RT];
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < KC; ++c) {
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < RT; ++r) s[c][r] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    const int src = source_row(c * 8 + fm);
    \\    const device T* rp = (src >= 0) ? (keys + size_t(src) * D + d0) : ((src < -1) ? (comp + size_t(-2 - src) * D + d0) : nullptr);
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT_CAP; ++d) {
    \\      if (d >= DT) break;
    \\      const metal::vec<T, 2> pair = rp ? *(const device metal::vec<T, 2>*)(rp + d * 8 + fn) : metal::vec<T, 2>(T(0));
    \\      kv[c][d].thread_elements()[0] = pair[0];
    \\      kv[c][d].thread_elements()[1] = pair[1];
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < RT; ++r) metal::simdgroup_multiply_accumulate(s[c][r], kv[c][d], qt[r][d], s[c][r]);
    \\    }
    \\  }
;

/// Direct-to-register tile load + `K * Q^T` scoring from the FP4 compressed store (`ccodes` `[rows, D / 2]`,
/// `cscales` `[rows, D / G]`): each picked row is decoded bit-exact with `qat_mod.unpackFp4` directly into `kv`.
const ATTN_FUSED_LOAD_FP4 =
    \\  metal::simdgroup_matrix<T, 8, 8> kv[KC][DT_CAP];
    \\  metal::simdgroup_matrix<float, 8, 8> s[KC][RT];
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < KC; ++c) {
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < RT; ++r) s[c][r] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    const int src = source_row(c * 8 + fm);
    \\    if (src < -1) {
    \\      const size_t row = size_t(-2 - src);
    \\      const device uint8_t* code_row = ccodes + row * (D / 2);
    \\      const device uint8_t* scale_row = cscales + row * (D / G);
    \\      #pragma clang loop unroll(full)
    \\      for (int d = 0; d < DT_CAP; ++d) {
    \\        if (d >= DT) break;
    \\        const int ch = d0 + d * 8 + fn;
    \\        const uint b = uint(code_row[ch / 2]);
    \\        const float sc = scale_of(uint(scale_row[ch / G]), MODE);
    \\        const uint c0n = b & 15u, c1n = b >> 4;
    \\        const float v0 = E2M1[c0n & 7u] * sc;
    \\        const float v1 = E2M1[c1n & 7u] * sc;
    \\        kv[c][d].thread_elements()[0] = static_cast<T>((c0n & 8u) ? -v0 : v0);
    \\        kv[c][d].thread_elements()[1] = static_cast<T>((c1n & 8u) ? -v1 : v1);
    \\      }
    \\    } else {
    \\      const device T* rp = (src >= 0) ? (keys + size_t(src) * D + d0) : nullptr;
    \\      #pragma clang loop unroll(full)
    \\      for (int d = 0; d < DT_CAP; ++d) {
    \\        if (d >= DT) break;
    \\        const metal::vec<T, 2> pair = rp ? *(const device metal::vec<T, 2>*)(rp + d * 8 + fn) : metal::vec<T, 2>(T(0));
    \\        kv[c][d].thread_elements()[0] = pair[0];
    \\        kv[c][d].thread_elements()[1] = pair[1];
    \\      }
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT_CAP; ++d) {
    \\      if (d >= DT) break;
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < RT; ++r) metal::simdgroup_multiply_accumulate(s[c][r], kv[c][d], qt[r][d], s[c][r]);
    \\    }
    \\  }
;

const ATTN_FUSED_TAIL =
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < KC; ++c)
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < RT; ++r) {
    \\      const auto e = s[c][r].thread_elements();
    \\      *(threadgroup float2*)(sp + (int(sg) * KT + c * 8 + fm) * SP_STRIDE + r * 8 + fn) = float2(e[0], e[1]);
    \\    }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float sv[NJ], tmax = -INFINITY;
    \\  #pragma clang loop unroll(full)
    \\  for (int jj = 0; jj < NJ; ++jj) {
    \\    const int j = sub + jj * TPH;
    \\    float v = -INFINITY;
    \\    if (source_row(j) != -1) {
    \\      float a = 0.0f;
    \\      #pragma clang loop unroll(full)
    \\      for (int g = 0; g < NSG; ++g) a += sp[(g * KT + j) * SP_STRIDE + hh];
    \\      v = a * scale;
    \\      if (!metal::isfinite(v)) v = -INFINITY;
    \\    }
    \\    sv[jj] = v;
    \\    tmax = metal::max(tmax, v);
    \\  }
    \\  for (int off = TPH / 2; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
    \\  const float mn = metal::max(m, tmax), corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
    \\  float psum = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int jj = 0; jj < NJ; ++jj) {
    \\    const int j = sub + jj * TPH;
    \\    const float p = (sv[jj] > -INFINITY) ? metal::exp2(sv[jj] - mn) : 0.0f;
    \\    psum += p;
    \\    pf[hh * KT + j] = p;
    \\  }
    \\  for (int off = TPH / 2; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
    \\  lsum = lsum * corr + psum;
    \\  m = mn;
    \\  if (sub == 0) cr[hh] = corr;
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < RT; ++r) {
    \\    const float c = cr[r * 8 + fm];
    \\    if (metal::simd_any(c != 1.0f)) {
    \\      #pragma clang loop unroll(full)
    \\      for (int d = 0; d < DT_CAP; ++d) {
    \\        if (d >= DT) break;
    \\        o[r][d].thread_elements()[0] *= c;
    \\        o[r][d].thread_elements()[1] *= c;
    \\      }
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < KC; ++c) {
    \\    metal::simdgroup_matrix<float, 8, 8> af[RT];
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < RT; ++r) metal::simdgroup_load(af[r], pf + r * 8 * KT + c * 8, KT);
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT_CAP; ++d) {
    \\      if (d >= DT) break;
    \\      metal::simdgroup_matrix<float, 8, 8> vf;
    \\      vf.thread_elements()[0] = float(kv[c][d].thread_elements()[0]);
    \\      vf.thread_elements()[1] = float(kv[c][d].thread_elements()[1]);
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < RT; ++r) metal::simdgroup_multiply_accumulate(o[r][d], af[r], vf, o[r][d]);
    \\    }
    \\  }
    \\}
    \\if (sub == 0) rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < RT; ++r) {
    \\  const float inv = rl[r * 8 + fm];
    \\  const int head = h0 + r * 8 + fm;
    \\  if (EPI) {
    \\    float v[DT_CAP][2];
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT_CAP; ++d) {
    \\      if (d >= DT) break;
    \\      const auto e = o[r][d].thread_elements();
    \\      v[d][0] = float(OT(e[0] * inv));
    \\      v[d][1] = float(OT(e[1] * inv));
    \\      const int c = d0 + d * 8 + fn;
    \\      if (RD > 0 && c >= D - RD) dsv41_rope_pair<OT>(v[d][0], v[d][1], meta[4] + l, freqs[(c - (D - RD)) / 2]);
    \\    }
    \\    if (QAT) {
    \\      #pragma clang loop unroll(full)
    \\      for (int g = 0; g < DT_CAP / 4; ++g) {
    \\        if (g >= DT / 4) break;
    \\        float amax = 0.0f;
    \\        #pragma clang loop unroll(full)
    \\        for (int d = g * 4; d < g * 4 + 4; ++d) amax = metal::max(amax, metal::max(metal::abs(v[d][0]), metal::abs(v[d][1])));
    \\        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
    \\        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8)));
    \\        float sc, inv_sc;
    \\        dsv41_qat_scale0_pair(amax, sc, inv_sc);
    \\        #pragma clang loop unroll(full)
    \\        for (int d = g * 4; d < g * 4 + 4; d += 2) {
    \\          const float4 q4 = dsv41_qat_round0_f4(float4(v[d][0], v[d][1], v[d + 1][0], v[d + 1][1]), sc, inv_sc);
    \\          v[d][0] = float(static_cast<OT>(q4[0]));
    \\          v[d][1] = float(static_cast<OT>(q4[1]));
    \\          v[d + 1][0] = float(static_cast<OT>(q4[2]));
    \\          v[d + 1][1] = float(static_cast<OT>(q4[3]));
    \\        }
    \\      }
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT_CAP; ++d) {
    \\      if (d >= DT) break;
    \\      const int flat = head * D + d0 + d * 8 + fn;
    \\      device OT* dst = out + (size_t(flat / GIN) * meta[5] + meta[6] + l) * GIN + flat % GIN;
    \\      dst[0] = OT(v[d][0]);
    \\      dst[1] = OT(v[d][1]);
    \\    }
    \\  } else {
    \\    device OT* dst = out + (size_t(l) * H + head) * D + d0 + fn;
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT_CAP; ++d) {
    \\      if (d >= DT) break;
    \\      const auto e = o[r][d].thread_elements();
    \\      dst[d * 8] = OT(e[0] * inv);
    \\      dst[d * 8 + 1] = OT(e[1] * inv);
    \\    }
    \\  }
    \\}
;

/// The epilogue's rotation of one channel pair: `ROPE_TAIL_SOURCE`'s inverse rotation, rounded to T, plus zero-div
/// vectorized FP8 E4M3 QAT helpers bit-exact with `qat_scale<0>` / `qat_round<0>`.
pub const ATTN_EPI_HEADER = qat_mod.QAT_HEADER ++
    \\template <typename T>
    \\inline void dsv41_rope_pair(thread float& a, thread float& b, int pos, float freq) {
    \\  #pragma clang fp contract(off)
    \\  const float theta = float(pos) * freq;
    \\  const float cs = metal::precise::cos(theta), sn = -metal::precise::sin(theta);
    \\  const float x1 = a, x2 = b;
    \\  a = float(T(x1 * cs - x2 * sn));
    \\  b = float(T(x1 * sn + x2 * cs));
    \\}
    \\inline void dsv41_qat_scale0_pair(float amax, thread float& sc, thread float& inv_sc) {
    \\  const float v = metal::max(amax, 1e-4f) * (1.0f / 448.0f);
    \\  const uint b = as_type<uint>(v);
    \\  const int e = metal::clamp(int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0) + 127, 1, 254);
    \\  sc = as_type<float>(uint(e) << 23);
    \\  inv_sc = (e < 254) ? as_type<float>(uint(254 - e) << 23) : (1.0f / sc);
    \\}
    \\inline float4 dsv41_qat_round0_f4(float4 v, float s, float inv_s) {
    \\  const float4 t = metal::clamp(v * inv_s, float4(-448.0f), float4(448.0f));
    \\  const float4 a = metal::fabs(t);
    \\  const int4 e = metal::max(int4((as_type<uint4>(a) >> uint4(23)) & uint4(0xFFu)) - int4(127), int4(-6));
    \\  const float4 step = as_type<float4>(uint4(e + int4(124)) << uint4(23));
    \\  const float4 inv_step = as_type<float4>(uint4(int4(130) - e) << uint4(23));
    \\  const float4 r = metal::select(metal::min(metal::rint(a * inv_step) * step, float4(448.0f)), float4(0.0f), a == float4(0.0f));
    \\  return metal::copysign(r, t) * s;
    \\}
    \\template <typename OT>
    \\inline metal::vec<OT, 4> dsv41_qat_round0_vec4(float4 v, float s, float inv_s) {
    \\  const float4 o = dsv41_qat_round0_f4(v, s, inv_s);
    \\  return metal::vec<OT, 4>(static_cast<OT>(o[0]), static_cast<OT>(o[1]), static_cast<OT>(o[2]), static_cast<OT>(o[3]));
    \\}
    \\
;

/// Fragments of the matrix units (MetalPerformancePrimitives `matmul2d`, as MLX's `steel/attn/nax.h`): a simdgroup
/// holds a 16 x 16 fragment as 8 elements, rows `sushi_nax_r` (lane, i) and columns `sushi_nax_c` (lane, i), four
/// contiguous columns a row. `sushi_nax_mma` runs one 16 x N x KK multiply-accumulate on register fragments (one of N and
/// KK is 32): `a` is 16 x KK, `b` KK x N, a dimension of 32 two consecutive 16-wide fragments.
pub const ATTN_NAX_HEADER = metal_def.NAX_HEADER ++ "\n" ++ VEC_LOAD_HEADER;

/// `ATTN_FUSED_HEAD` with both products on the matrix units: the scores as 16 keys x HB heads over 32-channel steps
/// (keys the left operand, so a tile's key fragments are read once and serve P x V as its right operand), P x V as
/// HB heads x 32 channels over the 16 keys with 2-pass `T` (`ph + pl`) probabilities.
const ATTN_NAX_HEAD =
    \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
    \\const ushort lane = thread_index_in_simdgroup;
    \\const int l = threadgroup_position_in_grid.y, h0 = threadgroup_position_in_grid.x * HB;
    \\const int wp = meta[0], window = meta[1], K = meta[2], nc = meta[3];
    \\const int H = q_shape[1];
    \\const int c1 = wp + l, c0 = metal::max(0, c1 - window + 1), nw = c1 - c0 + 1, total = nw + K;
    \\constexpr int HBLK = HB / 16, NT = NSG * 32, TPH = NT / HB, NJ = KT / TPH, SP_STRIDE = HB + 4;
    \\const int DS = D / NSG, QS = DS / 32, OF = DS / 16;
    \\#ifdef SUSHI_METALLIB
    \\constexpr int QS_CAP = 2, OF_CAP = 4;
    \\#else
    \\constexpr int QS_CAP = QS, OF_CAP = OF;
    \\#endif
    \\const int d0 = int(sg) * DS;
    \\threadgroup float sp[NSG * KT * SP_STRIDE];
    \\threadgroup T ph[HB * KT], pl[HB * KT];
    \\threadgroup float cr[HB], rl[HB];
    \\const int hh = int(tid) / TPH, sub = int(tid) % TPH;
    \\constexpr float LOG2E = 1.4426950408889634f;
    \\const float sink_val = float(sink[h0 + hh]) * LOG2E;
    \\const bool sink_fin = metal::isfinite(sink_val);
    \\float m = sink_fin ? sink_val : -INFINITY, lsum = sink_fin ? 1.0f : 0.0f;
    \\const float scale = scal[0] * LOG2E;
    \\T qt[HBLK][QS_CAP][16];
    \\float o[HBLK][OF_CAP * 8];
    \\#pragma clang loop unroll(full)
    \\for (int hb = 0; hb < HBLK; ++hb) {
    \\  #pragma clang loop unroll(full)
    \\  for (int ks = 0; ks < QS_CAP; ++ks) {
    \\    if (ks >= QS) break;
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 16; ++i) qt[hb][ks][i] = q[(size_t(l) * H + h0 + hb * 16 + sushi_nax_c(lane, i % 8)) * D + d0 + ks * 32 + (i / 8) * 16 + sushi_nax_r(lane, i % 8)];
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < OF_CAP * 8; ++i) { if (i >= OF * 8) break; o[hb][i] = 0.0f; }
    \\}
    \\const short nr0 = sushi_nax_r(lane, 0), nc0 = sushi_nax_c(lane, 0);
;

/// Direct-to-register key fragment load for NAX attention (unpacked `keys` + `comp`): each simdgroup loads only its
/// own `DS`-channel slice directly into `kf`, avoiding threadgroup staging (`kt`) and 2 threadgroup barriers per tile.
pub const ATTN_NAX_LOAD_ROWS =
    \\  auto kv_row = [&](int src) {
    \\    return src >= 0 ? keys + size_t(src) * D : (src < -1 ? comp + size_t(-2 - src) * D : nullptr);
    \\  };
    \\  const auto row0 = kv_row(source_row(int(nr0))), row1 = kv_row(source_row(int(nr0) + 8));
++ "\n" ++ ATTN_NAX_LOAD_FRAGMENT;

const ATTN_NAX_LOAD_FRAGMENT =
    \\  T kf[QS_CAP][16];
    \\  #pragma clang loop unroll(full)
    \\  for (int ks = 0; ks < QS_CAP; ++ks) {
    \\    if (ks >= QS) break;
    \\    const int kd = d0 + ks * 32 + int(nc0);
    \\    const auto zero = metal::vec<T, 4>(T(0));
    \\    const auto k0 = row0 ? dsv41_ld4(row0 + kd) : zero;
    \\    const auto k1 = row1 ? dsv41_ld4(row1 + kd) : zero;
    \\    const auto k2 = row0 ? dsv41_ld4(row0 + kd + 16) : zero;
    \\    const auto k3 = row1 ? dsv41_ld4(row1 + kd + 16) : zero;
    \\    kf[ks][0] = k0[0]; kf[ks][1] = k0[1]; kf[ks][2] = k0[2]; kf[ks][3] = k0[3];
    \\    kf[ks][4] = k1[0]; kf[ks][5] = k1[1]; kf[ks][6] = k1[2]; kf[ks][7] = k1[3];
    \\    kf[ks][8] = k2[0]; kf[ks][9] = k2[1]; kf[ks][10] = k2[2]; kf[ks][11] = k2[3];
    \\    kf[ks][12] = k3[0]; kf[ks][13] = k3[1]; kf[ks][14] = k3[2]; kf[ks][15] = k3[3];
    \\  }
;

/// Branchless register-only FP4 E2M1 x E4M3 decode into `half4`: every E2M1*E4M3 product has at most 5 mantissa bits
/// and magnitude in [2^-10, 2880], so fp16 holds it with zero rounding and casts bit-exactly to `bfloat` / `float`.
const ATTN_NAX_FP4_HELPER =
    \\inline half dsv41_e4m3_half(uint b) {
    \\  const uint e = (b >> 3) & 15u, m = b & 7u;
    \\  return e == 0u ? half(m) * half(0.001953125f) : as_type<half>(ushort(((e + 8u) << 10) | (m << 7)));
    \\}
    \\inline half4 dsv41_e2m1_half4(ushort p) {
    \\  const ushort4 nib = ushort4(p, p >> 4, p >> 8, p >> 12);
    \\  const ushort4 mag = nib & ushort4(7u);
    \\  const ushort4 lo = metal::select(ushort4(0x3800u) + (mag << ushort4(9u)), mag * ushort4(0x3800u), mag < ushort4(2u));
    \\  return as_type<half4>(lo | ((nib & ushort4(8u)) << ushort4(12u)));
    \\}
;

/// Direct-to-register key fragment load for NAX attention with FP4-packed compressed rows (`keys` + `ccodes`/`cscales`).
pub const ATTN_NAX_LOAD_FP4 =
    \\  const int src0 = source_row(int(nr0)), src1 = source_row(int(nr0) + 8);
    \\  T kf[QS_CAP][16];
    \\  #pragma clang loop unroll(full)
    \\  for (int ks = 0; ks < QS_CAP; ++ks) {
    \\    if (ks >= QS) break;
    \\    const int kd = d0 + ks * 32 + int(nc0);
    \\    metal::vec<T, 4> k0 = metal::vec<T, 4>(T(0)), k2 = metal::vec<T, 4>(T(0));
    \\    if (src0 < -1) {
    \\      const size_t r0 = size_t(-2 - src0);
    \\      const ushort p0 = dsv41_ld_u16(ccodes + r0 * (D / 2) + kd / 2);
    \\      const ushort p2 = dsv41_ld_u16(ccodes + r0 * (D / 2) + (kd + 16) / 2);
    \\      if (MODE == 2) {
    \\        half sc0, sc2;
    \\        if (G == 16) {
    \\          const ushort sp_b = dsv41_ld_u16(cscales + r0 * (D / 16) + (d0 + ks * 32) / 16);
    \\          sc0 = dsv41_e4m3_half(sp_b & 255u);
    \\          sc2 = dsv41_e4m3_half(sp_b >> 8);
    \\        } else {
    \\          sc0 = dsv41_e4m3_half(uint(cscales[r0 * (D / G) + kd / G]));
    \\          sc2 = (G >= 32) ? sc0 : dsv41_e4m3_half(uint(cscales[r0 * (D / G) + (kd + 16) / G]));
    \\        }
    \\        const half4 h0 = dsv41_e2m1_half4(p0) * sc0;
    \\        const half4 h2 = dsv41_e2m1_half4(p2) * sc2;
    \\        k0 = metal::vec<T, 4>(static_cast<T>(h0[0]), static_cast<T>(h0[1]), static_cast<T>(h0[2]), static_cast<T>(h0[3]));
    \\        k2 = metal::vec<T, 4>(static_cast<T>(h2[0]), static_cast<T>(h2[1]), static_cast<T>(h2[2]), static_cast<T>(h2[3]));
    \\      } else {
    \\        const float sc0 = scale_of(uint(cscales[r0 * (D / G) + kd / G]), MODE);
    \\        const float sc2 = (G >= 32) ? sc0 : scale_of(uint(cscales[r0 * (D / G) + (kd + 16) / G]), MODE);
    \\        const float4 f0 = float4(dsv41_e2m1_half4(p0)) * sc0;
    \\        const float4 f2 = float4(dsv41_e2m1_half4(p2)) * sc2;
    \\        k0 = metal::vec<T, 4>(static_cast<T>(f0[0]), static_cast<T>(f0[1]), static_cast<T>(f0[2]), static_cast<T>(f0[3]));
    \\        k2 = metal::vec<T, 4>(static_cast<T>(f2[0]), static_cast<T>(f2[1]), static_cast<T>(f2[2]), static_cast<T>(f2[3]));
    \\      }
    \\    } else if (src0 >= 0) {
    \\      const size_t k_off = size_t(src0) * D + kd;
    \\      k0 = dsv41_ld4(keys + k_off);
    \\      k2 = dsv41_ld4(keys + k_off + 16);
    \\    }
    \\    metal::vec<T, 4> k1 = metal::vec<T, 4>(T(0)), k3 = metal::vec<T, 4>(T(0));
    \\    if (src1 < -1) {
    \\      const size_t r1 = size_t(-2 - src1);
    \\      const ushort p1 = dsv41_ld_u16(ccodes + r1 * (D / 2) + kd / 2);
    \\      const ushort p3 = dsv41_ld_u16(ccodes + r1 * (D / 2) + (kd + 16) / 2);
    \\      if (MODE == 2) {
    \\        half sc1, sc3;
    \\        if (G == 16) {
    \\          const ushort sp_b = dsv41_ld_u16(cscales + r1 * (D / 16) + (d0 + ks * 32) / 16);
    \\          sc1 = dsv41_e4m3_half(sp_b & 255u);
    \\          sc3 = dsv41_e4m3_half(sp_b >> 8);
    \\        } else {
    \\          sc1 = dsv41_e4m3_half(uint(cscales[r1 * (D / G) + kd / G]));
    \\          sc3 = (G >= 32) ? sc1 : dsv41_e4m3_half(uint(cscales[r1 * (D / G) + (kd + 16) / G]));
    \\        }
    \\        const half4 h1 = dsv41_e2m1_half4(p1) * sc1;
    \\        const half4 h3 = dsv41_e2m1_half4(p3) * sc3;
    \\        k1 = metal::vec<T, 4>(static_cast<T>(h1[0]), static_cast<T>(h1[1]), static_cast<T>(h1[2]), static_cast<T>(h1[3]));
    \\        k3 = metal::vec<T, 4>(static_cast<T>(h3[0]), static_cast<T>(h3[1]), static_cast<T>(h3[2]), static_cast<T>(h3[3]));
    \\      } else {
    \\        const float sc1 = scale_of(uint(cscales[r1 * (D / G) + kd / G]), MODE);
    \\        const float sc3 = (G >= 32) ? sc1 : scale_of(uint(cscales[r1 * (D / G) + (kd + 16) / G]), MODE);
    \\        const float4 f1 = float4(dsv41_e2m1_half4(p1)) * sc1;
    \\        const float4 f3 = float4(dsv41_e2m1_half4(p3)) * sc3;
    \\        k1 = metal::vec<T, 4>(static_cast<T>(f1[0]), static_cast<T>(f1[1]), static_cast<T>(f1[2]), static_cast<T>(f1[3]));
    \\        k3 = metal::vec<T, 4>(static_cast<T>(f3[0]), static_cast<T>(f3[1]), static_cast<T>(f3[2]), static_cast<T>(f3[3]));
    \\      }
    \\    } else if (src1 >= 0) {
    \\      const size_t k_off = size_t(src1) * D + kd;
    \\      k1 = dsv41_ld4(keys + k_off);
    \\      k3 = dsv41_ld4(keys + k_off + 16);
    \\    }
    \\    kf[ks][0] = k0[0]; kf[ks][1] = k0[1]; kf[ks][2] = k0[2]; kf[ks][3] = k0[3];
    \\    kf[ks][4] = k1[0]; kf[ks][5] = k1[1]; kf[ks][6] = k1[2]; kf[ks][7] = k1[3];
    \\    kf[ks][8] = k2[0]; kf[ks][9] = k2[1]; kf[ks][10] = k2[2]; kf[ks][11] = k2[3];
    \\    kf[ks][12] = k3[0]; kf[ks][13] = k3[1]; kf[ks][14] = k3[2]; kf[ks][15] = k3[3];
    \\  }
;

const ATTN_NAX_TAIL =
    \\  float s[HBLK][8];
    \\  #pragma clang loop unroll(full)
    \\  for (int hb = 0; hb < HBLK; ++hb)
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 8; ++i) s[hb][i] = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int ks = 0; ks < QS_CAP; ++ks) {
    \\    if (ks >= QS) break;
    \\    #pragma clang loop unroll(full)
    \\    for (int hb = 0; hb < HBLK; ++hb) sushi_nax_mma<16, 32>(s[hb], kf[ks], qt[hb][ks]);
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int hb = 0; hb < HBLK; ++hb) {
    \\    *(threadgroup float4*)(sp + (int(sg) * KT + int(nr0)) * SP_STRIDE + hb * 16 + int(nc0)) = float4(s[hb][0], s[hb][1], s[hb][2], s[hb][3]);
    \\    *(threadgroup float4*)(sp + (int(sg) * KT + int(nr0) + 8) * SP_STRIDE + hb * 16 + int(nc0)) = float4(s[hb][4], s[hb][5], s[hb][6], s[hb][7]);
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float sv[NJ], tmax = -INFINITY;
    \\  #pragma clang loop unroll(full)
    \\  for (int jj = 0; jj < NJ; ++jj) {
    \\    const int j = sub + jj * TPH;
    \\    float v = -INFINITY;
    \\    if (source_row(j) != -1) {
    \\      float a = 0.0f;
    \\      #pragma clang loop unroll(full)
    \\      for (int g = 0; g < NSG; ++g) a += sp[(g * KT + j) * SP_STRIDE + hh];
    \\      v = a * scale;
    \\      if (!metal::isfinite(v)) v = -INFINITY;
    \\    }
    \\    sv[jj] = v;
    \\    tmax = metal::max(tmax, v);
    \\  }
    \\  for (int off = TPH / 2; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
    \\  const float mn = metal::max(m, tmax);
    \\  const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
    \\  float psum = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int jj = 0; jj < NJ; ++jj) {
    \\    const int j = sub + jj * TPH;
    \\    const float p = (sv[jj] > -INFINITY) ? metal::exp2(sv[jj] - mn) : 0.0f;
    \\    const T hi = T(p);
    \\    psum += p;
    \\    ph[hh * KT + j] = hi;
    \\    pl[hh * KT + j] = T(p - float(hi));
    \\  }
    \\  for (int off = TPH / 2; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
    \\  lsum = lsum * corr + psum;
    \\  m = mn;
    \\  if (sub == 0) cr[hh] = corr;
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  #pragma clang loop unroll(full)
    \\  for (int hb = 0; hb < HBLK; ++hb) {
    \\    const float cr0 = cr[hb * 16 + int(nr0)], cr1 = cr[hb * 16 + int(nr0) + 8];
    \\    if (metal::simd_any(cr0 != 1.0f || cr1 != 1.0f)) {
    \\      #pragma clang loop unroll(full)
    \\      for (int f = 0; f < OF_CAP; ++f) {
    \\        if (f >= OF) break;
    \\        o[hb][f * 8 + 0] *= cr0; o[hb][f * 8 + 1] *= cr0; o[hb][f * 8 + 2] *= cr0; o[hb][f * 8 + 3] *= cr0;
    \\        o[hb][f * 8 + 4] *= cr1; o[hb][f * 8 + 5] *= cr1; o[hb][f * 8 + 6] *= cr1; o[hb][f * 8 + 7] *= cr1;
    \\      }
    \\    }
    \\    const metal::vec<T, 4> ah0 = *(const threadgroup metal::vec<T, 4>*)(ph + (hb * 16 + int(nr0)) * KT + int(nc0));
    \\    const metal::vec<T, 4> ah1 = *(const threadgroup metal::vec<T, 4>*)(ph + (hb * 16 + int(nr0) + 8) * KT + int(nc0));
    \\    const metal::vec<T, 4> al0 = *(const threadgroup metal::vec<T, 4>*)(pl + (hb * 16 + int(nr0)) * KT + int(nc0));
    \\    const metal::vec<T, 4> al1 = *(const threadgroup metal::vec<T, 4>*)(pl + (hb * 16 + int(nr0) + 8) * KT + int(nc0));
    \\    const T ah[8] = { ah0[0], ah0[1], ah0[2], ah0[3], ah1[0], ah1[1], ah1[2], ah1[3] };
    \\    const T al[8] = { al0[0], al0[1], al0[2], al0[3], al1[0], al1[1], al1[2], al1[3] };
    \\    #pragma clang loop unroll(full)
    \\    for (int g = 0; g < QS_CAP; ++g) {
    \\      if (g >= QS) break;
    \\      sushi_nax_mma<32, 16>(o[hb] + g * 16, al, kf[g]);
    \\      sushi_nax_mma<32, 16>(o[hb] + g * 16, ah, kf[g]);
    \\    }
    \\  }
    \\}
    \\if (sub == 0) rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const int cc0 = sushi_nax_c(lane, 0);
    \\#pragma clang loop unroll(full)
    \\for (int hb = 0; hb < HBLK; ++hb) {
    \\  #pragma clang loop unroll(full)
    \\  for (int hs = 0; hs < 2; ++hs) {
    \\    const int row = hb * 16 + sushi_nax_r(lane, hs * 4);
    \\    const float inv = rl[row];
    \\    const int head = h0 + row;
    \\    if (EPI) {
    \\      float v[OF_CAP][4];
    \\      #pragma clang loop unroll(full)
    \\      for (int f = 0; f < OF_CAP; ++f) {
    \\        if (f >= OF) break;
    \\        #pragma clang loop unroll(full)
    \\        for (int j = 0; j < 4; ++j) v[f][j] = float(OT(o[hb][f * 8 + hs * 4 + j] * inv));
    \\        #pragma clang loop unroll(full)
    \\        for (int p = 0; p < 2; ++p) {
    \\          const int c = d0 + f * 16 + cc0 + p * 2;
    \\          if (RD > 0 && c >= D - RD) dsv41_rope_pair<OT>(v[f][p * 2], v[f][p * 2 + 1], meta[4] + l, freqs[(c - (D - RD)) / 2]);
    \\        }
    \\      }
    \\      if (QAT) {
    \\        #pragma clang loop unroll(full)
    \\        for (int g = 0; g < OF_CAP / 2; ++g) {
    \\          if (g >= OF / 2) break;
    \\          float amax = 0.0f;
    \\          #pragma clang loop unroll(full)
    \\          for (int f = g * 2; f < g * 2 + 2; ++f)
    \\            #pragma clang loop unroll(full)
    \\            for (int j = 0; j < 4; ++j) amax = metal::max(amax, metal::abs(v[f][j]));
    \\          amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
    \\          amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8)));
    \\          const float sc = qat_scale<0>(amax);
    \\          #pragma clang loop unroll(full)
    \\          for (int f = g * 2; f < g * 2 + 2; ++f)
    \\            #pragma clang loop unroll(full)
    \\            for (int j = 0; j < 4; ++j) v[f][j] = float(static_cast<OT>(qat_round<0>(v[f][j], sc)));
    \\        }
    \\      }
    \\      #pragma clang loop unroll(full)
    \\      for (int f = 0; f < OF_CAP; ++f) {
    \\        if (f >= OF) break;
    \\        const int flat = head * D + d0 + f * 16 + cc0;
    \\        device OT* dst = out + (size_t(flat / GIN) * meta[5] + meta[6] + l) * GIN + flat % GIN;
    \\        *(device metal::vec<OT, 4>*)dst = metal::vec<OT, 4>(OT(v[f][0]), OT(v[f][1]), OT(v[f][2]), OT(v[f][3]));
    \\      }
    \\    } else {
    \\      device OT* dst = out + (size_t(l) * H + head) * D + d0 + cc0;
    \\      #pragma clang loop unroll(full)
    \\      for (int f = 0; f < OF_CAP; ++f) {
    \\        if (f >= OF) break;
    \\        *(device metal::vec<OT, 4>*)(dst + f * 16) = metal::vec<OT, 4>(
    \\          OT(o[hb][f * 8 + hs * 4 + 0] * inv), OT(o[hb][f * 8 + hs * 4 + 1] * inv),
    \\          OT(o[hb][f * 8 + hs * 4 + 2] * inv), OT(o[hb][f * 8 + hs * 4 + 3] * inv));
    \\      }
    \\    }
    \\  }
    \\}
;

// Each lane holds one key row's source and the tile reads it by shuffle: no threadgroup store and barrier a tile.
// KT (16) rows fit one 32-lane simdgroup.
const ATTN_TILE_SHUFFLE =
    \\for (int t0 = 0; t0 < total; t0 += KT) {
    \\  const int t = t0 + int(lane % KT);
    \\  int row_source = -1;
    \\  if (t < nw) row_source = c0 + t;
    \\  else if (t < total) {
    \\    const int c = topk[size_t(l) * K + t - nw];
    \\    if (c >= 0 && c < nc) row_source = -2 - c;
    \\  }
    \\  if (!metal::simd_any(row_source != -1)) continue;
    \\  auto source_row = [&](int j) { return metal::simd_shuffle(row_source, ushort(j)); };
;

pub const ATTN_FUSED_SOURCE: [:0]const u8 = ATTN_FUSED_HEAD ++ "\n" ++ ATTN_TILE_SHUFFLE ++ "\n" ++ ATTN_FUSED_LOAD_ROWS ++ "\n" ++ ATTN_FUSED_TAIL;
pub const ATTN_FUSED_FP4_SOURCE: [:0]const u8 = ATTN_FUSED_HEAD ++ "\n" ++ ATTN_TILE_SHUFFLE ++ "\n" ++ ATTN_FUSED_LOAD_FP4 ++ "\n" ++ ATTN_FUSED_TAIL;
pub const ATTN_NAX_SOURCE: [:0]const u8 = ATTN_NAX_HEAD ++ "\n" ++ ATTN_TILE_SHUFFLE ++ "\n" ++ ATTN_NAX_LOAD_ROWS ++ "\n" ++ ATTN_NAX_TAIL;
pub const ATTN_NAX_FP4_SOURCE: [:0]const u8 = ATTN_NAX_HEAD ++ "\n" ++ ATTN_TILE_SHUFFLE ++ "\n" ++ ATTN_NAX_LOAD_FP4 ++ "\n" ++ ATTN_NAX_TAIL;

pub const ATTN_NAX_FP4_PACK_HEADER: [:0]const u8 = qat_mod.PACK_HEADER ++ "\n" ++ ATTN_NAX_FP4_HELPER;

var attn_fused_def = Def{ .name = "dsv41_attn_fused", .ins = &.{ "q", "keys", "comp", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_FUSED_SOURCE, .header = ATTN_EPI_HEADER };
var attn_fused_fp4_def = Def{ .name = "dsv41_attn_fused_fp4", .ins = &.{ "q", "keys", "ccodes", "cscales", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_FUSED_FP4_SOURCE, .header = ATTN_EPI_HEADER ++ qat_mod.PACK_HEADER };

var attn_nax_def = Def{ .name = "dsv41_attn_nax", .ins = &.{ "q", "keys", "comp", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_NAX_SOURCE, .header = ATTN_NAX_HEADER ++ ATTN_EPI_HEADER };
var attn_nax_fp4_def = Def{ .name = "dsv41_attn_nax_fp4", .ins = &.{ "q", "keys", "ccodes", "cscales", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_NAX_FP4_SOURCE, .header = ATTN_NAX_HEADER ++ ATTN_EPI_HEADER ++ ATTN_NAX_FP4_PACK_HEADER };

/// Coalesced bulk FP4->T dequantization of the compressed KV cache `[nc, D/2]` + `[nc, D/G]` -> `[nc, D]`.
/// Each thread unpacks 32 channels via one 16-byte `uint4` load and 4x 16-byte `vec<T, 8>` stores, bit-exact with
/// `qat_mod.unpackFp4` and `dsv41_attn_nax_fp4_kt32`.
pub const DEQUANT_COMP_FP4_SOURCE: [:0]const u8 =
    \\const uint gid = thread_position_in_grid.x;
    \\const uint nc = uint(ccodes_shape[0]);
    \\const uint chunks = uint(D / 32);
    \\const uint total = nc * chunks;
    \\if (gid >= total) return;
    \\const uint row = gid / chunks;
    \\const uint ch = gid % chunks;
    \\const uint4 pk = dsv41_ld_u4(ccodes + size_t(row) * (D / 2) + ch * 16);
    \\uint sb0, sb1, sb2, sb3;
    \\if (G >= 32) {
    \\  sb0 = uint(cscales[size_t(row) * (D / G) + (ch * 32) / G]);
    \\  sb1 = sb0; sb2 = sb0; sb3 = sb0;
    \\} else if (G == 16) {
    \\  const ushort sc2 = dsv41_ld_u16(cscales + size_t(row) * (D / 16) + ch * 2);
    \\  sb0 = sc2 & 255u; sb1 = sb0;
    \\  sb2 = sc2 >> 8; sb3 = sb2;
    \\} else {
    \\  const uint sc4 = dsv41_ld_u32(cscales + size_t(row) * (D / 8) + ch * 4);
    \\  sb0 = sc4 & 255u; sb1 = (sc4 >> 8) & 255u; sb2 = (sc4 >> 16) & 255u; sb3 = sc4 >> 24;
    \\}
    \\auto dec8 = [&](uint w, uint sb) -> metal::vec<T, 8> {
    \\  const half4 q0 = dsv41_e2m1_half4(ushort(w & 0xffffu));
    \\  const half4 q1 = dsv41_e2m1_half4(ushort(w >> 16));
    \\  if (MODE == 2) {
    \\    const half sc = dsv41_e4m3_half(sb);
    \\    const half4 h0 = q0 * sc, h1 = q1 * sc;
    \\    return metal::vec<T, 8>(
    \\      static_cast<T>(h0[0]), static_cast<T>(h0[1]), static_cast<T>(h0[2]), static_cast<T>(h0[3]),
    \\      static_cast<T>(h1[0]), static_cast<T>(h1[1]), static_cast<T>(h1[2]), static_cast<T>(h1[3]));
    \\  } else {
    \\    const float sc = scale_of(sb, MODE);
    \\    const float4 f0 = float4(q0) * sc, f1 = float4(q1) * sc;
    \\    return metal::vec<T, 8>(
    \\      static_cast<T>(f0[0]), static_cast<T>(f0[1]), static_cast<T>(f0[2]), static_cast<T>(f0[3]),
    \\      static_cast<T>(f1[0]), static_cast<T>(f1[1]), static_cast<T>(f1[2]), static_cast<T>(f1[3]));
    \\  }
    \\};
    \\device metal::vec<T, 8>* dst = (device metal::vec<T, 8>*)(out + size_t(row) * D + ch * 32);
    \\dst[0] = dec8(pk.x, sb0);
    \\dst[1] = dec8(pk.y, sb1);
    \\dst[2] = dec8(pk.z, sb2);
    \\dst[3] = dec8(pk.w, sb3);
;

var dequant_comp_fp4_def = Def{ .name = "dsv41_dequant_comp_fp4", .ins = &.{ "ccodes", "cscales" }, .outs = &.{"out"}, .source = DEQUANT_COMP_FP4_SOURCE, .header = ATTN_NAX_FP4_PACK_HEADER ++ "\n" ++ VEC_LOAD_HEADER };

/// Fast NAX prefill attention (`HB = 16`, `KT = 32`, `NSG = 8`, `grid.x = H / 16`):
/// - True `KT = 32` (`matmul2d(16, 32, 32)` QK) halves threadgroup barriers (40 vs 80 at `W=128, K=512`), holds
///   `Q` directly in `qk_a0`/`qk_a1` cooperative tensors (zero per-tile Q reloads) and `O` directly in `of0`/`of1`
///   cooperative tensors (zero register round-trip), uses tight `18,560 B` TG memory (`SP_STRIDE = 32` + interleaved
///   `vec<T, 2>` `phl`), and uses zero-div vectorized FP8 QAT + hoisted inverse RoPE in the epilogue.
/// - Channel permutation `fcol = 2 * nc0` makes every window/compressed BF16 load a 16-byte `vec<T, 8>`, every inline
///   FP4 load a 4-byte `u32` + 1 scale byte, and every aligned output store a 16-byte `vec<OT, 8>`.
/// - The `sp` and `phl` tiles swap their two 16-column halves on odd rows (`sw`), so a simdgroup's tile accesses
///   spread over all 32 banks; the reduction order is unchanged.
/// - Both `packed_comp = false` (used directly for BF16 and after `dsv41_dequant_comp_fp4` pre-dequant) and
///   `packed_comp = true` (inline FP4 fallback for small `L <= 16` or low reuse) execute the exact same `KT = 32`
///   reduction order, guaranteeing byte-exact `attnFusedPacked == unpackPicks + attnFused` across all shapes.
fn attnNaxKt32Source(comptime packed_comp: bool) [:0]const u8 {
    return
    \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
    \\const ushort lane = thread_index_in_simdgroup;
    \\const int l = int(threadgroup_position_in_grid.y), h0 = int(threadgroup_position_in_grid.x) * HB;
    \\const int wp = meta[0], window = meta[1], K = meta[2], nc = meta[3];
    \\const int H = q_shape[1];
    \\const int c1 = wp + l, c0 = metal::max(0, c1 - window + 1), nw = c1 - c0 + 1;
    \\constexpr int NT = NSG * 32, TPH = NT / HB, NJ = KT / TPH;
    \\const int DS = D / NSG, QS = DS / 32;
    \\const int d0 = int(sg) * DS;
    \\auto sw = [](int r) { return (r & 1) << 4; };
    \\threadgroup float sp[NSG * HB * KT];
    \\threadgroup metal::vec<T, 2> phl[HB * KT];
    \\threadgroup float cr[HB], rl[HB];
    \\const int hh = int(tid) / TPH, sub = int(tid) % TPH;
    \\constexpr float LOG2E = 1.4426950408889634f;
    \\const float sink_val = float(sink[h0 + hh]) * LOG2E;
    \\const bool sink_fin = metal::isfinite(sink_val);
    \\float m = sink_fin ? sink_val : -INFINITY, lsum = sink_fin ? 1.0f : 0.0f;
    \\const float scale = scal[0] * LOG2E;
    \\const short nr0 = sushi_nax_r(lane, 0), nc0 = sushi_nax_c(lane, 0);
    \\const short fcol = short(nc0 * 2);
    \\constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    \\constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
    \\auto qk_a0 = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
    \\auto qk_a1 = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
    \\auto qk_b = qk_op.template get_right_input_cooperative_tensor<T, T, float>();
    \\using qk_at = metal::remove_addrspace_t<decltype(qk_a0)>;
    \\using qk_bt = metal::remove_addrspace_t<decltype(qk_b)>;
    \\auto pv_a = pv_op.template get_left_input_cooperative_tensor<T, T, float>();
    \\auto pv_b = pv_op.template get_right_input_cooperative_tensor<T, T, float>();
    \\using pv_at = metal::remove_addrspace_t<decltype(pv_a)>;
    \\using pv_bt = metal::remove_addrspace_t<decltype(pv_b)>;
    \\auto of0 = pv_op.template get_destination_cooperative_tensor<pv_at, pv_bt, float>();
    \\auto of1 = pv_op.template get_destination_cooperative_tensor<pv_at, pv_bt, float>();
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < 16; ++i) {
    \\  of0[i] = 0.0f;
    \\  if (QS > 1) of1[i] = 0.0f;
    \\}
    \\{
    \\  const auto q_b0 = q + (size_t(l) * H + h0 + int(nr0)) * D + d0 + int(fcol);
    \\  const auto q_b1 = q + (size_t(l) * H + h0 + int(nr0) + 8) * D + d0 + int(fcol);
    \\  const auto qa0 = dsv41_ld8(q_b0), qb0 = dsv41_ld8(q_b1);
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < 4; ++j) {
    \\    qk_a0[j] = qa0[j]; qk_a0[4 + j] = qb0[j]; qk_a0[8 + j] = qa0[4 + j]; qk_a0[12 + j] = qb0[4 + j];
    \\  }
    \\  if (QS > 1) {
    \\    const auto qa1 = dsv41_ld8(q_b0 + 32), qb1 = dsv41_ld8(q_b1 + 32);
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < 4; ++j) {
    \\      qk_a1[j] = qa1[j]; qk_a1[4 + j] = qb1[j]; qk_a1[8 + j] = qa1[4 + j]; qk_a1[12 + j] = qb1[4 + j];
    \\    }
    \\  }
    \\}
    \\const auto z8 = metal::vec<T, 8>(T(0));
    \\const int kd0 = d0 + int(fcol), kd1 = d0 + 32 + int(fcol);
    \\
    \\auto do_qk_softmax = [&](metal::vec<T, 8> u00, metal::vec<T, 8> u01, metal::vec<T, 8> u02, metal::vec<T, 8> u03,
    \\                         metal::vec<T, 8> u10, metal::vec<T, 8> u11, metal::vec<T, 8> u12, metal::vec<T, 8> u13,
    \\                         uint valid_mask) {
    \\  auto s_ct = qk_op.template get_destination_cooperative_tensor<qk_at, qk_bt, float>();
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 16; ++i) s_ct[i] = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < 4; ++j) {
    \\    qk_b[j] = u00[j]; qk_b[4 + j] = u01[j]; qk_b[8 + j] = u02[j]; qk_b[12 + j] = u03[j];
    \\    qk_b[16 + j] = u00[4 + j]; qk_b[20 + j] = u01[4 + j]; qk_b[24 + j] = u02[4 + j]; qk_b[28 + j] = u03[4 + j];
    \\  }
    \\  qk_op.run(qk_a0, qk_b, s_ct);
    \\  if (QS > 1) {
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < 4; ++j) {
    \\      qk_b[j] = u10[j]; qk_b[4 + j] = u11[j]; qk_b[8 + j] = u12[j]; qk_b[12 + j] = u13[j];
    \\      qk_b[16 + j] = u10[4 + j]; qk_b[20 + j] = u11[4 + j]; qk_b[24 + j] = u12[4 + j]; qk_b[28 + j] = u13[4 + j];
    \\    }
    \\    qk_op.run(qk_a1, qk_b, s_ct);
    \\  }
    \\  *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0)) * KT + (int(nc0) ^ sw(int(nr0)))) = float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]);
    \\  *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0) + 8) * KT + (int(nc0) ^ sw(int(nr0)))) = float4(s_ct[4], s_ct[5], s_ct[6], s_ct[7]);
    \\  *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0)) * KT + ((16 + int(nc0)) ^ sw(int(nr0)))) = float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]);
    \\  *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0) + 8) * KT + ((16 + int(nc0)) ^ sw(int(nr0)))) = float4(s_ct[12], s_ct[13], s_ct[14], s_ct[15]);
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float sv[NJ], tmax = -INFINITY;
    \\  #pragma clang loop unroll(full)
    \\  for (int jj = 0; jj < NJ; ++jj) {
    \\    const int j = sub + jj * TPH;
    \\    float v = -INFINITY;
    \\    if (((valid_mask >> j) & 1u) != 0u) {
    \\      float a = 0.0f;
    \\      #pragma clang loop unroll(full)
    \\      for (int g = 0; g < NSG; ++g) a += sp[(g * HB + hh) * KT + (j ^ sw(hh))];
    \\      v = a * scale;
    \\      if (!metal::isfinite(v)) v = -INFINITY;
    \\    }
    \\    sv[jj] = v;
    \\    tmax = metal::max(tmax, v);
    \\  }
    \\  for (int off = TPH / 2; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
    \\  const float mn = metal::max(m, tmax);
    \\  const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
    \\  float psum = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int jj = 0; jj < NJ; ++jj) {
    \\    const int j = sub + jj * TPH;
    \\    const float p = (sv[jj] > -INFINITY) ? metal::exp2(sv[jj] - mn) : 0.0f;
    \\    psum += p;
    \\    const T hi = T(p);
    \\    phl[hh * KT + (j ^ sw(hh))] = metal::vec<T, 2>(T(p - float(hi)), hi);
    \\  }
    \\  for (int off = TPH / 2; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
    \\  lsum = lsum * corr + psum;
    \\  m = mn;
    \\  if (sub == 0) cr[hh] = corr;
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  const float cr0 = cr[int(nr0)], cr1 = cr[int(nr0) + 8];
    \\  if (metal::simd_any(cr0 != 1.0f || cr1 != 1.0f)) {
    \\    #pragma clang loop unroll(full)
    \\    for (int h = 0; h < 2; ++h) {
    \\      #pragma clang loop unroll(full)
    \\      for (int j = 0; j < 4; ++j) {
    \\        of0[8 * h + j] *= cr0; of0[8 * h + 4 + j] *= cr1;
    \\        if (QS > 1) { of1[8 * h + j] *= cr0; of1[8 * h + 4 + j] *= cr1; }
    \\      }
    \\    }
    \\  }
    \\};
    \\
    \\auto do_pv_half = [&](int f, metal::vec<T, 8> w0, metal::vec<T, 8> w1, metal::vec<T, 8> w2, metal::vec<T, 8> w3) {
    \\  const metal::vec<T, 8> r0 = *(const threadgroup metal::vec<T, 8>*)(phl + int(nr0) * KT + ((f * 16 + int(nc0)) ^ sw(int(nr0))));
    \\  const metal::vec<T, 8> r1 = *(const threadgroup metal::vec<T, 8>*)(phl + (int(nr0) + 8) * KT + ((f * 16 + int(nc0)) ^ sw(int(nr0))));
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < 4; ++j) {
    \\    pv_a[j] = r0[2 * j]; pv_a[4 + j] = r1[2 * j];
    \\    pv_a[8 + j] = r0[2 * j + 1]; pv_a[12 + j] = r1[2 * j + 1];
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < 4; ++j) {
    \\    pv_b[j] = w0[j]; pv_b[4 + j] = w1[j]; pv_b[8 + j] = w0[4 + j]; pv_b[12 + j] = w1[4 + j];
    \\    pv_b[16 + j] = w0[j]; pv_b[20 + j] = w1[j]; pv_b[24 + j] = w0[4 + j]; pv_b[28 + j] = w1[4 + j];
    \\  }
    \\  pv_op.run(pv_a, pv_b, of0);
    \\  if (QS > 1) {
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < 4; ++j) {
    \\      pv_b[j] = w2[j]; pv_b[4 + j] = w3[j]; pv_b[8 + j] = w2[4 + j]; pv_b[12 + j] = w3[4 + j];
    \\      pv_b[16 + j] = w2[j]; pv_b[20 + j] = w3[j]; pv_b[24 + j] = w2[4 + j]; pv_b[28 + j] = w3[4 + j];
    \\    }
    \\    pv_op.run(pv_a, pv_b, of1);
    \\  }
    \\};
    \\
    \\auto do_pv = [&](metal::vec<T, 8> u00, metal::vec<T, 8> u01, metal::vec<T, 8> u02, metal::vec<T, 8> u03,
    \\                 metal::vec<T, 8> u10, metal::vec<T, 8> u11, metal::vec<T, 8> u12, metal::vec<T, 8> u13) {
    \\  do_pv_half(0, u00, u01, u10, u11);
    \\  do_pv_half(1, u02, u03, u12, u13);
    \\};
    \\
    \\// Phase 1: contiguous sliding window [c0, c0 + nw)
    \\for (int t0 = 0; t0 < nw; t0 += KT) {
    \\  const int rem = nw - t0;
    \\  const uint valid_mask = rem >= KT ? 0xffffffffu : ((1u << uint(rem)) - 1u);
    \\  const int k0 = t0 + int(nr0), k1 = k0 + 8, k2 = k0 + 16, k3 = k0 + 24;
    \\  const auto u00 = k0 < nw ? dsv41_ld8(keys + size_t(c0 + k0) * D + kd0) : z8;
    \\  const auto u01 = k1 < nw ? dsv41_ld8(keys + size_t(c0 + k1) * D + kd0) : z8;
    \\  const auto u02 = k2 < nw ? dsv41_ld8(keys + size_t(c0 + k2) * D + kd0) : z8;
    \\  const auto u03 = k3 < nw ? dsv41_ld8(keys + size_t(c0 + k3) * D + kd0) : z8;
    \\  const auto u10 = (QS > 1 && k0 < nw) ? dsv41_ld8(keys + size_t(c0 + k0) * D + kd1) : z8;
    \\  const auto u11 = (QS > 1 && k1 < nw) ? dsv41_ld8(keys + size_t(c0 + k1) * D + kd1) : z8;
    \\  const auto u12 = (QS > 1 && k2 < nw) ? dsv41_ld8(keys + size_t(c0 + k2) * D + kd1) : z8;
    \\  const auto u13 = (QS > 1 && k3 < nw) ? dsv41_ld8(keys + size_t(c0 + k3) * D + kd1) : z8;
    \\  do_qk_softmax(u00, u01, u02, u03, u10, u11, u12, u13, valid_mask);
    \\  do_pv(u00, u01, u02, u03, u10, u11, u12, u13);
    \\}
    \\
    \\// Phase 2: selected compressed rows [0, K)
    \\for (int t0 = 0; t0 < K; t0 += KT) {
    \\  const int tk_idx = t0 + int(lane);
    \\  int cid = -1;
    \\  if (tk_idx < K) {
    \\    const int c = topk[size_t(l) * K + tk_idx];
    \\    if (c >= 0 && c < nc) cid = c;
    \\  }
    \\  const uint valid_mask = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(cid >= 0)));
    \\  if (valid_mask == 0u) continue;
    \\  const int r0 = metal::simd_shuffle(cid, ushort(nr0));
    \\  const int r1 = metal::simd_shuffle(cid, ushort(nr0 + 8));
    \\  const int r2 = metal::simd_shuffle(cid, ushort(nr0 + 16));
    \\  const int r3 = metal::simd_shuffle(cid, ushort(nr0 + 24));
    \\
    ++ (if (packed_comp)
        \\  auto ld_fp4 = [&](int r, int kd) -> metal::vec<T, 8> {
        \\    if (r < 0) return z8;
        \\    const size_t row = size_t(r);
        \\    const uint pk = dsv41_ld_u32(ccodes + row * (D / 2) + kd / 2);
        \\    const half4 q0 = dsv41_e2m1_half4(ushort(pk & 0xffffu));
        \\    const half4 q1 = dsv41_e2m1_half4(ushort(pk >> 16));
        \\    if (MODE == 2) {
        \\      const half sc = dsv41_e4m3_half(uint(cscales[row * (D / G) + kd / G]));
        \\      const half4 h0 = q0 * sc, h1 = q1 * sc;
        \\      return metal::vec<T, 8>(
        \\        static_cast<T>(h0[0]), static_cast<T>(h0[1]), static_cast<T>(h0[2]), static_cast<T>(h0[3]),
        \\        static_cast<T>(h1[0]), static_cast<T>(h1[1]), static_cast<T>(h1[2]), static_cast<T>(h1[3]));
        \\    } else {
        \\      const float sc = scale_of(uint(cscales[row * (D / G) + kd / G]), MODE);
        \\      const float4 f0 = float4(q0) * sc, f1 = float4(q1) * sc;
        \\      return metal::vec<T, 8>(
        \\        static_cast<T>(f0[0]), static_cast<T>(f0[1]), static_cast<T>(f0[2]), static_cast<T>(f0[3]),
        \\        static_cast<T>(f1[0]), static_cast<T>(f1[1]), static_cast<T>(f1[2]), static_cast<T>(f1[3]));
        \\    }
        \\  };
        \\  const auto u00 = ld_fp4(r0, kd0), u01 = ld_fp4(r1, kd0), u02 = ld_fp4(r2, kd0), u03 = ld_fp4(r3, kd0);
        \\  const auto u10 = (QS > 1) ? ld_fp4(r0, kd1) : z8;
        \\  const auto u11 = (QS > 1) ? ld_fp4(r1, kd1) : z8;
        \\  const auto u12 = (QS > 1) ? ld_fp4(r2, kd1) : z8;
        \\  const auto u13 = (QS > 1) ? ld_fp4(r3, kd1) : z8;
        \\
    else
        \\  const auto u00 = r0 >= 0 ? dsv41_ld8(comp + size_t(r0) * D + kd0) : z8;
        \\  const auto u01 = r1 >= 0 ? dsv41_ld8(comp + size_t(r1) * D + kd0) : z8;
        \\  const auto u02 = r2 >= 0 ? dsv41_ld8(comp + size_t(r2) * D + kd0) : z8;
        \\  const auto u03 = r3 >= 0 ? dsv41_ld8(comp + size_t(r3) * D + kd0) : z8;
        \\  const auto u10 = (QS > 1 && r0 >= 0) ? dsv41_ld8(comp + size_t(r0) * D + kd1) : z8;
        \\  const auto u11 = (QS > 1 && r1 >= 0) ? dsv41_ld8(comp + size_t(r1) * D + kd1) : z8;
        \\  const auto u12 = (QS > 1 && r2 >= 0) ? dsv41_ld8(comp + size_t(r2) * D + kd1) : z8;
        \\  const auto u13 = (QS > 1 && r3 >= 0) ? dsv41_ld8(comp + size_t(r3) * D + kd1) : z8;
        \\
    ) ++
        \\  do_qk_softmax(u00, u01, u02, u03, u10, u11, u12, u13, valid_mask);
        \\  do_pv(u00, u01, u02, u03, u10, u11, u12, u13);
        \\}
        \\
        \\if (sub == 0) rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        \\// Precompute inverse-RoPE (cos, -sin) once across the threadgroup into dead `sp`, bit-exact with per-SG trig
        \\// while dropping `cs_tbl`/`sn_tbl` register pressure (RD <= D <= 512, so RD/2 <= NT = 256 fits in 1 pass).
        \\if (EPI && RD > 0 && int(tid) < RD / 2) {
        \\  #pragma clang fp contract(off)
        \\  const float theta = float(meta[4] + l) * freqs[tid];
        \\  sp[tid] = metal::precise::cos(theta);
        \\  sp[256 + tid] = -metal::precise::sin(theta);
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (EPI) {
        \\  const bool sg_rope = (RD > 0) && (d0 + DS > D - RD);
        \\  const int out_stride = meta[5], out_off = meta[6] + l;
        \\  auto emit_epi = [&](int ks, const thread auto& acc) {
        \\    #pragma clang loop unroll(full)
        \\    for (int hs = 0; hs < 2; ++hs) {
        \\      const int row = int(nr0) + hs * 8;
        \\      const float inv = rl[row];
        \\      const int head = h0 + row;
        \\      float v[8];
        \\      #pragma clang loop unroll(full)
        \\      for (int j = 0; j < 4; ++j) {
        \\        v[j] = float(OT(acc[hs * 4 + j] * inv));
        \\        v[4 + j] = float(OT(acc[8 + hs * 4 + j] * inv));
        \\      }
        \\      if (sg_rope) {
        \\        #pragma clang fp contract(off)
        \\        #pragma clang loop unroll(full)
        \\        for (int p = 0; p < 4; ++p) {
        \\          const int c = d0 + ks * 32 + int(fcol) + p * 2;
        \\          if (c >= D - RD) {
        \\            const float x1 = v[p * 2], x2 = v[p * 2 + 1];
        \\            const int rp = (c - (D - RD)) / 2;
        \\            const float cs = sp[rp], sn = sp[256 + rp];
        \\            v[p * 2] = float(OT(x1 * cs - x2 * sn));
        \\            v[p * 2 + 1] = float(OT(x1 * sn + x2 * cs));
        \\          }
        \\        }
        \\      }
        \\      metal::vec<OT, 4> b0, b1;
        \\      if (QAT) {
        \\        float amax = 0.0f;
        \\        #pragma clang loop unroll(full)
        \\        for (int j = 0; j < 8; ++j) amax = metal::max(amax, metal::abs(v[j]));
        \\        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
        \\        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8)));
        \\        float sc, inv_sc;
        \\        dsv41_qat_scale0_pair(amax, sc, inv_sc);
        \\        b0 = dsv41_qat_round0_vec4<OT>(float4(v[0], v[1], v[2], v[3]), sc, inv_sc);
        \\        b1 = dsv41_qat_round0_vec4<OT>(float4(v[4], v[5], v[6], v[7]), sc, inv_sc);
        \\      } else {
        \\        b0 = metal::vec<OT, 4>(OT(v[0]), OT(v[1]), OT(v[2]), OT(v[3]));
        \\        b1 = metal::vec<OT, 4>(OT(v[4]), OT(v[5]), OT(v[6]), OT(v[7]));
        \\      }
        \\      const int flat = head * D + d0 + ks * 32 + int(fcol);
        \\      const int rem = flat % GIN;
        \\      if ((GIN & 7) == 0 && (rem & 7) == 0 && rem + 8 <= GIN) {
        \\        device OT* dst = out + (size_t(flat / GIN) * out_stride + out_off) * GIN + rem;
        \\        *(device metal::vec<OT, 8>*)dst = metal::vec<OT, 8>(b0[0], b0[1], b0[2], b0[3], b1[0], b1[1], b1[2], b1[3]);
        \\      } else {
        \\        const int flat1 = flat + 4;
        \\        device OT* dst0 = out + (size_t(flat / GIN) * out_stride + out_off) * GIN + rem;
        \\        device OT* dst1 = out + (size_t(flat1 / GIN) * out_stride + out_off) * GIN + flat1 % GIN;
        \\        *(device metal::vec<OT, 4>*)dst0 = b0;
        \\        *(device metal::vec<OT, 4>*)dst1 = b1;
        \\      }
        \\    }
        \\  };
        \\  emit_epi(0, of0);
        \\  if (QS > 1) emit_epi(1, of1);
        \\} else {
        \\  auto emit_plain = [&](int ks, const thread auto& acc) {
        \\    #pragma clang loop unroll(full)
        \\    for (int hs = 0; hs < 2; ++hs) {
        \\      const int row = int(nr0) + hs * 8;
        \\      const float inv = rl[row];
        \\      const int head = h0 + row;
        \\      device OT* dst = out + (size_t(l) * H + head) * D + d0 + ks * 32 + int(fcol);
        \\      *(device metal::vec<OT, 8>*)dst = metal::vec<OT, 8>(
        \\        OT(acc[hs * 4 + 0] * inv), OT(acc[hs * 4 + 1] * inv),
        \\        OT(acc[hs * 4 + 2] * inv), OT(acc[hs * 4 + 3] * inv),
        \\        OT(acc[8 + hs * 4 + 0] * inv), OT(acc[8 + hs * 4 + 1] * inv),
        \\        OT(acc[8 + hs * 4 + 2] * inv), OT(acc[8 + hs * 4 + 3] * inv));
        \\    }
        \\  };
        \\  emit_plain(0, of0);
        \\  if (QS > 1) emit_plain(1, of1);
        \\}
    ;
}

pub const ATTN_NAX_KT32_SOURCE: [:0]const u8 = attnNaxKt32Source(false);
pub const ATTN_NAX_FP4_KT32_SOURCE: [:0]const u8 = attnNaxKt32Source(true);
var attn_nax_kt32_def = Def{ .name = "dsv41_attn_nax_kt32", .ins = &.{ "q", "keys", "comp", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_NAX_KT32_SOURCE, .header = ATTN_NAX_HEADER ++ ATTN_EPI_HEADER };
var attn_nax_fp4_kt32_def = Def{ .name = "dsv41_attn_nax_fp4_kt32", .ins = &.{ "q", "keys", "ccodes", "cscales", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_NAX_FP4_KT32_SOURCE, .header = ATTN_NAX_HEADER ++ ATTN_EPI_HEADER ++ ATTN_NAX_FP4_PACK_HEADER };

/// Decode attention over `HB = 16` MQA heads per threadgroup on the NAX matrix units (`KT = 16`, `NSG = 8`),
/// either single-pass (`!split_k`, with inverse RoPE + optional FP8 QAT + grouped output) or split-K (`split_k`,
/// writing `pacc`/`pm`/`pl` for `dsv41_attn_merge`). `meta = {p0, L, K, window, cap, nc, ratio}`.
fn attnDecNaxSource(comptime packed_comp: bool, comptime split_k: bool, comptime ride: bool) [:0]const u8 {
    // HC runs in a separate threadgroup and returns before the attention path.
    return
    \\threadgroup float sp[(NSG - 1) * KT * HB];
    ++ "\n" ++ (if (ride)
        \\if (threadgroup_position_in_grid.x == uint(q_shape[1] / HB)) {
        \\#pragma clang fp contract(off)
        \\  if (simdgroup_index_in_threadgroup != 0u || threadgroup_position_in_grid.z != 0u) return;
        \\  const int l = threadgroup_position_in_grid.y;
        \\  threadgroup float* t_zr = sp;
    ++ "\n" ++ HC_SPLIT_LOAD ++ HC_SPLIT_BODY ++
        \\  return;
        \\}
    else
        "") ++ "\n" ++
        \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
        \\const ushort lane = thread_index_in_simdgroup;
        \\const int l = threadgroup_position_in_grid.y, h0 = threadgroup_position_in_grid.x * HB;
        \\const int p0 = meta[0], K = meta[2], window = meta[3], cap = meta[4], nc = meta[5];
        \\const int H = q_shape[1];
        \\const int pos = p0 + l;
        \\const int lo = metal::max(0, pos - window + 1);
        \\const int nw = pos - lo + 1;
        \\const int Ki = meta[6] > 0 ? metal::min(K, (pos + 1) / meta[6]) : K;
        \\const int S = int(threadgroups_per_grid.z), sp_idx = threadgroup_position_in_grid.z;
        \\const int chunk = (nw + Ki + S - 1) / S;
        \\const int t_lo = sp_idx * chunk, t_hi = metal::min(nw + Ki, t_lo + chunk);
        \\const auto keys = ring;
        // The two barriers separate producers from consumers, but neither protects an overlay
        // from late readers. Keep each group's own two heads in registers and exchange only
        // the seven remote pairs, leaving one independent word per probability.
        \\constexpr int NT = NSG * 32, TPH = NT / HB;
        \\static_assert(NSG == 8 && KT == 16 && HB == 16);
        \\const int DS = D / NSG, QS = DS / 32, OF = DS / 16;
        \\#ifdef SUSHI_METALLIB
        \\constexpr int QS_CAP = 2, OF_CAP = 4;
        \\#else
        \\constexpr int QS_CAP = QS, OF_CAP = OF;
        \\#endif
        \\const int d0 = int(sg) * DS;
        \\threadgroup uint probs[HB * KT];
        \\auto prob_index = [](int h, int k) { return (h * KT + k) ^ (h & 3) ^ ((h & 4) << 2); };
    ++ (if (split_k)
        ""
    else
        "\n" ++
            \\threadgroup float rl[HB];
    ) ++ "\n" ++
        \\const int hh = int(tid) / TPH, sub = int(tid) % TPH;
        \\constexpr float LOG2E = 1.4426950408889634f;
        \\constexpr float INV_LOG2E = 0.6931471805599453f;
    ++ (if (split_k)
        \\float m = -INFINITY, lsum = 0.0f;
    else
        \\const float sink_val = float(sink[h0 + hh]) * LOG2E;
        \\const bool sink_fin = metal::isfinite(sink_val);
        \\float m = sink_fin ? sink_val : -INFINITY, lsum = sink_fin ? 1.0f : 0.0f;
    ) ++ "\n" ++
        \\const float scale = scal[0] * LOG2E;
        \\T qt[QS_CAP][16];
        \\float o[OF_CAP * 8];
        \\#pragma clang loop unroll(full)
        \\for (int ks = 0; ks < QS_CAP; ++ks) {
        \\  if (ks >= QS) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < 16; ++i) qt[ks][i] = q[(size_t(l) * H + h0) * D + sushi_nax_c(lane, i % 8) * D + d0 + ks * 32 + (i / 8) * 16 + sushi_nax_r(lane, i % 8)];
        \\}
        \\#pragma clang loop unroll(full)
        \\for (int i = 0; i < OF_CAP * 8; ++i) { if (i >= OF * 8) break; o[i] = 0.0f; }
        \\const short nr0 = sushi_nax_r(lane, 0), nc0 = sushi_nax_c(lane, 0);
        // Flatten just the unpacked split tile loop to scalarize the MMA fragments.
        // MS4 wraps the same loop again, so both nested scopes use run_tiles.
    ++ "\n" ++ (if (split_k and !packed_comp and !ride)
        \\auto run_tiles = [&]() __attribute__((flatten, always_inline)) {
    else
        "") ++ "\n" ++
        \\for (int t0 = t_lo; t0 < t_hi; t0 += KT) {
        \\  const int t = t0 + int(lane % KT);
        \\  int row_source = -1;
        \\  if (t < t_hi) {
        \\    if (t < nw) row_source = (lo + t) % cap;
        \\    else {
        \\      const int c = topk[size_t(l) * K + t - nw];
        \\      if (c >= 0 && c < nc) row_source = -2 - c;
        \\    }
        \\  }
        \\  if (!metal::simd_any(row_source != -1)) continue;
        \\  auto source_row = [&](int j) { return metal::simd_shuffle(row_source, ushort(j)); };
    ++ "\n" ++ (if (packed_comp) ATTN_NAX_LOAD_FP4 else ATTN_NAX_LOAD_ROWS) ++ "\n" ++
        \\  float s[8];
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < 8; ++i) s[i] = 0.0f;
        \\  #pragma clang loop unroll(full)
        \\  for (int ks = 0; ks < QS_CAP; ++ks) { if (ks >= QS) break; sushi_nax_mma<16, 32>(s, kf[ks], qt[ks]); }
        \\  // XOR maps the local pair to slot zero (omitted). Rotate the banks by
        \\  // pair so both the NAX fragment stores and the transposed reads spread out.
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < 8; i += 2) {
        \\    const int pair = (int(nc0) + (i & 2)) / 2;
        \\    const int slot = pair ^ int(sg);
        \\    const int key = int(nr0) + (i >= 4 ? 8 : 0);
        \\    if (slot != 0) {
        \\      const int idx = ((slot - 1) * NSG + pair) * 32 + ((key * 2) ^ (pair * 4));
        \\      *(threadgroup float2*)(sp + idx) = float2(s[i], s[i+1]);
        \\    }
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  // Invert sushi_nax_r/c for the local pair, then select the key half and head.
        \\  const ushort src = ushort(((sub & 3) << 1) | ((sub & 4) << 2) | ((sg & 2) >> 1) | ((sg & 4) << 1));
        \\  const float4 local = metal::simd_shuffle((sg & 1) ? float4(s[2], s[3], s[6], s[7]) : float4(s[0], s[1], s[4], s[5]), src);
        \\  const float own = local[(sub >> 3) * 2 + (hh & 1)];
        \\  float v = -INFINITY;
        \\  // TPH == KT == 16, so both half-warps already hold their own key.
        \\  if (row_source != -1) {
        \\    const int idx = int(sg) * 32 + ((sub * 2 + (hh & 1)) ^ (int(sg) * 4));
        \\    float a = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int g = 0; g < NSG; ++g) {
        \\      const int slot = g ^ int(sg);
        \\      a += slot == 0 ? own : sp[(slot - 1) * NT + idx];
        \\    }
        \\    v = a * scale;
        \\    if (!metal::isfinite(v)) v = -INFINITY;
        \\  }
        \\  float tmax = v;
        \\  for (int off = TPH / 2; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
        \\  const float mn = metal::max(m, tmax);
        \\  const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
        \\  const float p = (v > -INFINITY) ? metal::exp2(v - mn) : 0.0f;
        \\  // FP32 p is in [0,1], so its top two bits are zero. Each key carries
        \\  // two bits of the head's FP32 rescale, preserving both values exactly.
        \\  probs[prob_index(hh, sub)] = as_type<uint>(p) | ((as_type<uint>(corr) >> (2 * sub)) << 30);
        \\  float psum = p;
        \\  for (int off = TPH / 2; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
        \\  lsum = lsum * corr + psum;
        \\  m = mn;
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  T ah[8], al[8];
        \\  float rescale[2];
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < 2; ++r) {
        \\    uint bits = 0;
        \\    #pragma clang loop unroll(full)
        \\    for (int j = 0; j < 4; ++j) {
        \\      const uint word = probs[prob_index(int(nr0) + 8 * r, int(nc0) + j)];
        \\      bits |= (word >> 30) << (2 * j);
        \\      const float prob = as_type<float>(word & 0x3fffffffu);
        \\      ah[4*r+j] = T(prob);
        \\      al[4*r+j] = T(prob - float(ah[4*r+j]));
        \\    }
        \\    // Lanes differing in bits 0 and 3 cover the four key quads of a head.
        \\    bits <<= 2 * int(nc0);
        \\    bits |= metal::simd_shuffle_xor(bits, 1);
        \\    bits |= metal::simd_shuffle_xor(bits, 8);
        \\    rescale[r] = as_type<float>(bits);
        \\  }
        \\  const float cr0 = rescale[0], cr1 = rescale[1];
        \\  #pragma clang loop unroll(full)
        \\  for (int f = 0; f < OF_CAP; ++f) {
        \\    if (f >= OF) break;
        \\    o[f * 8 + 0] *= cr0; o[f * 8 + 1] *= cr0; o[f * 8 + 2] *= cr0; o[f * 8 + 3] *= cr0;
        \\    o[f * 8 + 4] *= cr1; o[f * 8 + 5] *= cr1; o[f * 8 + 6] *= cr1; o[f * 8 + 7] *= cr1;
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int g = 0; g < QS_CAP; ++g) {
        \\    if (g >= QS) break;
        \\    sushi_nax_mma<32, 16>(o + g * 16, al, kf[g]);
        \\    sushi_nax_mma<32, 16>(o + g * 16, ah, kf[g]);
        \\  }
        \\}
    ++ "\n" ++ (if (split_k and !packed_comp and !ride)
        \\};
        \\run_tiles();
    else
        "") ++ "\n" ++ (if (split_k)
        \\if (sub == 0) {
        \\  const size_t base = (size_t(l) * H + h0 + hh) * S + sp_idx;
        \\  pm[base] = (m > -INFINITY) ? (m * INV_LOG2E) : -INFINITY;
        \\  pl[base] = lsum;
        \\}
        \\const int cc0 = sushi_nax_c(lane, 0);
        \\#pragma clang loop unroll(full)
        \\for (int hs = 0; hs < 2; ++hs) {
        \\  const int head = h0 + sushi_nax_r(lane, hs * 4);
        \\  const size_t base = (size_t(l) * H + head) * S + sp_idx;
        \\  device float* dst = pacc + base * D + d0 + cc0;
        \\  #pragma clang loop unroll(full)
        \\  for (int f = 0; f < OF_CAP; ++f) {
        \\    if (f >= OF) break;
        \\    *(device float4*)(dst + f * 16) = float4(
        \\      o[f * 8 + hs * 4 + 0], o[f * 8 + hs * 4 + 1],
        \\      o[f * 8 + hs * 4 + 2], o[f * 8 + hs * 4 + 3]);
        \\  }
        \\}
    else
        \\if (sub == 0) rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const int cc0 = sushi_nax_c(lane, 0);
        \\#pragma clang loop unroll(full)
        \\for (int hs = 0; hs < 2; ++hs) {
        \\  const int row = sushi_nax_r(lane, hs * 4);
        \\  const float inv = rl[row];
        \\  const int head = h0 + row;
        \\  float v[OF_CAP][4];
        \\  #pragma clang loop unroll(full)
        \\  for (int f = 0; f < OF_CAP; ++f) {
        \\    if (f >= OF) break;
        \\    #pragma clang loop unroll(full)
        \\    for (int j = 0; j < 4; ++j) v[f][j] = float(OT(o[f * 8 + hs * 4 + j] * inv));
        \\    #pragma clang loop unroll(full)
        \\    for (int p = 0; p < 2; ++p) {
        \\      const int c = d0 + f * 16 + cc0 + p * 2;
        \\      if (RD > 0 && c >= D - RD) dsv41_rope_pair<OT>(v[f][p * 2], v[f][p * 2 + 1], pos, freqs[(c - (D - RD)) / 2]);
        \\    }
        \\  }
        \\  if (QAT) {
        \\    #pragma clang loop unroll(full)
        \\    for (int g = 0; g < OF_CAP / 2; ++g) {
        \\      if (g >= OF / 2) break;
        \\      float amax = 0.0f;
        \\      #pragma clang loop unroll(full)
        \\      for (int f = g * 2; f < g * 2 + 2; ++f)
        \\        #pragma clang loop unroll(full)
        \\        for (int j = 0; j < 4; ++j) amax = metal::max(amax, metal::abs(v[f][j]));
        \\      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
        \\      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8)));
        \\      const float sc = qat_scale<0>(amax);
        \\      #pragma clang loop unroll(full)
        \\      for (int f = g * 2; f < g * 2 + 2; ++f)
        \\        #pragma clang loop unroll(full)
        \\        for (int j = 0; j < 4; ++j) v[f][j] = float(static_cast<OT>(qat_round<0>(v[f][j], sc)));
        \\    }
        \\  }
        \\  device OT* dst_head = out + dsv41_head_at(l, head, H, meta[1], OG) * D + d0 + cc0;
        \\  #pragma clang loop unroll(full)
        \\  for (int f = 0; f < OF_CAP; ++f) {
        \\    if (f >= OF) break;
        \\    *(device metal::vec<OT, 4>*)(dst_head + f * 16) = metal::vec<OT, 4>(OT(v[f][0]), OT(v[f][1]), OT(v[f][2]), OT(v[f][3]));
        \\  }
        \\}
    );
}

pub const ATTN_DEC_NAX_EPI_HEADER = ATTN_NAX_HEADER ++ ATTN_EPI_HEADER ++ "\n" ++ HEAD_AT_HEADER;
pub const ATTN_DEC_NAX_SOURCE = attnDecNaxSource(false, false, false);
pub const ATTN_SPLIT_NAX_SOURCE = attnDecNaxSource(false, true, false);
pub const ATTN_DEC_NAX_RIDE_SOURCE = attnDecNaxSource(false, false, true);
pub const ATTN_SPLIT_NAX_RIDE_SOURCE = attnDecNaxSource(false, true, true);
pub const ATTN_DEC_NAX_PACKED_SOURCE = attnDecNaxSource(true, false, false);
pub const ATTN_SPLIT_NAX_PACKED_SOURCE = attnDecNaxSource(true, true, false);
pub const ATTN_DEC_NAX_PACKED_RIDE_SOURCE = attnDecNaxSource(true, false, true);
pub const ATTN_SPLIT_NAX_PACKED_RIDE_SOURCE = attnDecNaxSource(true, true, true);

/// Non-causal DSpark draft attention over `HB = 16` MQA heads per threadgroup on the NAX matrix units (`KT = 16`,
/// `NSG = 8`): every row of `q` `[B, H, D]` attends to all `nw + B` keys (`win` `[nw, D]` followed by `blk` `[B, D]`)
/// with fused sink, inverse tail RoPE, optional FP8 QAT, and direct grouped output `[og, B, H/og * D]`.
/// `meta = {p0, B, nw}`.
fn attnDsparkNaxSource(comptime ride: bool) [:0]const u8 {
    return (if (ride)
        \\if (threadgroup_position_in_grid.x == uint(q_shape[1] / HB)) {
        \\#pragma clang fp contract(off)
        \\  if (simdgroup_index_in_threadgroup != 0u) return;
        \\  const int l = threadgroup_position_in_grid.y;
    ++ "\n" ++ HC_SPLIT_GLOBAL ++ HC_SPLIT_BODY ++
        \\  return;
        \\}
    else
        "") ++ "\n" ++
        \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
        \\const ushort lane = thread_index_in_simdgroup;
        \\const int l = threadgroup_position_in_grid.y, h0 = threadgroup_position_in_grid.x * HB;
        \\const int p0 = meta[0], B = meta[1], nw = meta[2], total = nw + B;
        \\const int H = q_shape[1];
        \\const int pos = p0 + l;
        \\constexpr int NT = NSG * 32, TPH = NT / HB, SP_STRIDE = HB + 4, PH_STRIDE = KT + 4;
        \\const int DS = D / NSG, QS = DS / 32, OF = DS / 16;
        \\#ifdef SUSHI_METALLIB
        \\constexpr int QS_CAP = 2, OF_CAP = 4;
        \\#else
        \\constexpr int QS_CAP = QS, OF_CAP = OF;
        \\#endif
        \\const int d0 = int(sg) * DS;
        \\threadgroup float sp[NSG * KT * SP_STRIDE];
        \\threadgroup T t_ph[HB * PH_STRIDE], t_pl[HB * PH_STRIDE];
        \\threadgroup float cr[HB], rl[HB];
        \\const int hh = int(tid) / TPH, sub = int(tid) % TPH;
        \\constexpr float LOG2E = 1.4426950408889634f;
        \\const float sink_val = float(sink[h0 + hh]) * LOG2E;
        \\const bool sink_fin = metal::isfinite(sink_val);
        \\float m = sink_fin ? sink_val : -INFINITY, lsum = sink_fin ? 1.0f : 0.0f;
        \\const float scale = scal[0] * LOG2E;
        \\T qt[QS_CAP][16];
        \\float o[OF_CAP * 8];
        \\#pragma clang loop unroll(full)
        \\for (int ks = 0; ks < QS_CAP; ++ks) {
        \\  if (ks >= QS) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < 16; ++i) qt[ks][i] = q[(size_t(l) * H + h0 + sushi_nax_c(lane, i % 8)) * D + d0 + ks * 32 + (i / 8) * 16 + sushi_nax_r(lane, i % 8)];
        \\}
        \\#pragma clang loop unroll(full)
        \\for (int i = 0; i < OF_CAP * 8; ++i) { if (i >= OF * 8) break; o[i] = 0.0f; }
        \\const short nr0 = sushi_nax_r(lane, 0), nc0 = sushi_nax_c(lane, 0);
        \\for (int t0 = 0; t0 < total; t0 += KT) {
        \\  const int t_r0 = t0 + int(nr0), t_r1 = t_r0 + 8;
        \\  auto kv_row = [&](int t) {
        \\    return t < nw ? win + size_t(t) * D : (t < total ? blk + size_t(t - nw) * D : nullptr);
        \\  };
        \\  const auto row0 = kv_row(t_r0), row1 = kv_row(t_r1);
    ++ "\n" ++ ATTN_NAX_LOAD_FRAGMENT ++ "\n" ++
        \\  float s[8];
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < 8; ++i) s[i] = 0.0f;
        \\  #pragma clang loop unroll(full)
        \\  for (int ks = 0; ks < QS_CAP; ++ks) { if (ks >= QS) break; sushi_nax_mma<16, 32>(s, kf[ks], qt[ks]); }
        \\  *(threadgroup float4*)(sp + (int(sg) * KT + int(nr0)) * SP_STRIDE + int(nc0)) = float4(s[0], s[1], s[2], s[3]);
        \\  *(threadgroup float4*)(sp + (int(sg) * KT + int(nr0) + 8) * SP_STRIDE + int(nc0)) = float4(s[4], s[5], s[6], s[7]);
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  float v = -INFINITY;
        \\  if (t0 + sub < total) {
        \\    float a = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int g = 0; g < NSG; ++g) a += sp[(g * KT + sub) * SP_STRIDE + hh];
        \\    v = a * scale;
        \\    if (!metal::isfinite(v)) v = -INFINITY;
        \\  }
        \\  float tmax = v;
        \\  for (int off = TPH / 2; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
        \\  const float mn = metal::max(m, tmax);
        \\  const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
        \\  const float p = (v > -INFINITY) ? metal::exp2(v - mn) : 0.0f;
        \\  const T hi = T(p);
        \\  float psum = p;
        \\  t_ph[hh * PH_STRIDE + sub] = hi;
        \\  t_pl[hh * PH_STRIDE + sub] = T(p - float(hi));
        \\  for (int off = TPH / 2; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
        \\  lsum = lsum * corr + psum;
        \\  m = mn;
        \\  if (sub == 0) cr[hh] = corr;
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  const float cr0 = cr[int(nr0)], cr1 = cr[int(nr0) + 8];
        \\  #pragma clang loop unroll(full)
        \\  for (int f = 0; f < OF_CAP; ++f) {
        \\    if (f >= OF) break;
        \\    o[f * 8 + 0] *= cr0; o[f * 8 + 1] *= cr0; o[f * 8 + 2] *= cr0; o[f * 8 + 3] *= cr0;
        \\    o[f * 8 + 4] *= cr1; o[f * 8 + 5] *= cr1; o[f * 8 + 6] *= cr1; o[f * 8 + 7] *= cr1;
        \\  }
        \\  const metal::vec<T, 2> ah0 = *(const threadgroup metal::vec<T, 2>*)(t_ph + int(nr0) * PH_STRIDE + int(nc0));
        \\  const metal::vec<T, 2> ah1 = *(const threadgroup metal::vec<T, 2>*)(t_ph + (int(nr0) + 8) * PH_STRIDE + int(nc0));
        \\  const metal::vec<T, 2> ah2 = *(const threadgroup metal::vec<T, 2>*)(t_ph + int(nr0) * PH_STRIDE + int(nc0) + 2);
        \\  const metal::vec<T, 2> ah3 = *(const threadgroup metal::vec<T, 2>*)(t_ph + (int(nr0) + 8) * PH_STRIDE + int(nc0) + 2);
        \\  const metal::vec<T, 2> al0 = *(const threadgroup metal::vec<T, 2>*)(t_pl + int(nr0) * PH_STRIDE + int(nc0));
        \\  const metal::vec<T, 2> al1 = *(const threadgroup metal::vec<T, 2>*)(t_pl + (int(nr0) + 8) * PH_STRIDE + int(nc0));
        \\  const metal::vec<T, 2> al2 = *(const threadgroup metal::vec<T, 2>*)(t_pl + int(nr0) * PH_STRIDE + int(nc0) + 2);
        \\  const metal::vec<T, 2> al3 = *(const threadgroup metal::vec<T, 2>*)(t_pl + (int(nr0) + 8) * PH_STRIDE + int(nc0) + 2);
        \\  const T ah[8] = { ah0[0], ah0[1], ah2[0], ah2[1], ah1[0], ah1[1], ah3[0], ah3[1] };
        \\  const T al[8] = { al0[0], al0[1], al2[0], al2[1], al1[0], al1[1], al3[0], al3[1] };
        \\  #pragma clang loop unroll(full)
        \\  for (int g = 0; g < QS_CAP; ++g) {
        \\    if (g >= QS) break;
        \\    sushi_nax_mma<32, 16>(o + g * 16, al, kf[g]);
        \\    sushi_nax_mma<32, 16>(o + g * 16, ah, kf[g]);
        \\  }
        \\}
        \\if (sub == 0) rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const int cc0 = sushi_nax_c(lane, 0);
        \\#pragma clang loop unroll(full)
        \\for (int hs = 0; hs < 2; ++hs) {
        \\  const int row = sushi_nax_r(lane, hs * 4);
        \\  const float inv = rl[row];
        \\  const int head = h0 + row;
        \\  float v[OF_CAP][4];
        \\  #pragma clang loop unroll(full)
        \\  for (int f = 0; f < OF_CAP; ++f) {
        \\    if (f >= OF) break;
        \\    #pragma clang loop unroll(full)
        \\    for (int j = 0; j < 4; ++j) v[f][j] = float(OT(o[f * 8 + hs * 4 + j] * inv));
        \\    #pragma clang loop unroll(full)
        \\    for (int p = 0; p < 2; ++p) {
        \\      const int c = d0 + f * 16 + cc0 + p * 2;
        \\      if (RD > 0 && c >= D - RD) dsv41_rope_pair<OT>(v[f][p * 2], v[f][p * 2 + 1], pos, freqs[(c - (D - RD)) / 2]);
        \\    }
        \\  }
        \\  if (QAT) {
        \\    #pragma clang loop unroll(full)
        \\    for (int g = 0; g < OF_CAP / 2; ++g) {
        \\      if (g >= OF / 2) break;
        \\      float amax = 0.0f;
        \\      #pragma clang loop unroll(full)
        \\      for (int f = g * 2; f < g * 2 + 2; ++f)
        \\        #pragma clang loop unroll(full)
        \\        for (int j = 0; j < 4; ++j) amax = metal::max(amax, metal::abs(v[f][j]));
        \\      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
        \\      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8)));
        \\      const float sc = qat_scale<0>(amax);
        \\      #pragma clang loop unroll(full)
        \\      for (int f = g * 2; f < g * 2 + 2; ++f)
        \\        #pragma clang loop unroll(full)
        \\        for (int j = 0; j < 4; ++j) v[f][j] = float(static_cast<OT>(qat_round<0>(v[f][j], sc)));
        \\    }
        \\  }
        \\  device OT* dst_head = out + dsv41_head_at(l, head, H, B, OG) * D + d0 + cc0;
        \\  #pragma clang loop unroll(full)
        \\  for (int f = 0; f < OF_CAP; ++f) {
        \\    if (f >= OF) break;
        \\    *(device metal::vec<OT, 4>*)(dst_head + f * 16) = metal::vec<OT, 4>(OT(v[f][0]), OT(v[f][1]), OT(v[f][2]), OT(v[f][3]));
        \\  }
        \\}
    ;
}

pub const ATTN_DSPARK_NAX_SOURCE = attnDsparkNaxSource(false);
pub const ATTN_DSPARK_NAX_RIDE_SOURCE = attnDsparkNaxSource(true);
var attn_dspark_nax_def = Def{ .name = "dsv41_attn_dspark_nax", .ins = &.{ "q", "win", "blk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_DSPARK_NAX_SOURCE, .header = ATTN_DEC_NAX_EPI_HEADER };
var attn_dspark_nax_ride_def = Def{ .name = "dsv41_attn_dspark_nax_ride", .ins = &.{ "q", "win", "blk", "sink", "meta", "scal", "freqs", "z", "eps" }, .outs = &.{ "out", "pre", "post", "comb" }, .source = ATTN_DSPARK_NAX_RIDE_SOURCE, .header = ATTN_DEC_NAX_EPI_HEADER };

/// Non-causal DSpark draft attention on the NAX matrix units: `q` `[B, H, D]`, `win` `[W, D]` (may have W=0), `blk` `[B, D]`,
/// returning grouped `[og, B, H / og * D]` (or `[B, H, D]` when `og == 0`) with fused inverse RoPE and optional FP8 QAT.
pub fn attnDsparkNax(
    sc: *Scope,
    q: A,
    win: A,
    blk: A,
    sink: A,
    p0: usize,
    scale: f32,
    freqs: A,
    rd: usize,
    qat_fp8: bool,
    og: usize,
    mixes: ?StageMixes,
    split_out: ?*?HcSplit,
) !A {
    const B = dim(q, 0);
    const H = dim(q, 1);
    const D = dim(q, 2);
    const nw = dim(win, 0);
    const dt = mlx.mlx_array_dtype(q);
    const hb: usize = 16;
    const nsg: usize = 8;
    const tile_k: usize = 16;
    if (D == 0 or D % (nsg * 32) != 0 or D > 512 or H == 0 or H % hb != 0) return error.TensorShape;
    if (rd > D or rd % 2 != 0) return error.TensorShape;
    if (mixes) |r| if (r.hc == 0 or r.hc > 5 or r.iters == 0) return error.TensorShape;
    const win_in = if (nw > 0) win else blk;
    const meta_v = [_]i32{ ci(p0), ci(B), ci(nw) };
    const meta = try sc.ints(&meta_v, &.{meta_v.len});
    const scal = try f32Const(sc, &.{scale});
    const fr = if (rd > 0) freqs else try sc.zeros(&.{1}, .float32);
    const out_shape: []const c_int = if (og > 0) &.{ ci(og), ci(B), ci(H / og * D) } else &.{ ci(B), ci(H), ci(D) };
    const grid: Grid = .{ (H / hb + @intFromBool(mixes != null)) * nsg * 32, B, 1 };
    const tg: Grid = .{ nsg * 32, 1, 1 };
    const tm = [_]Tmpl{
        .{ .name = "D", .v = ci(D) },
        .{ .name = "HB", .v = ci(hb) },
        .{ .name = "NSG", .v = ci(nsg) },
        .{ .name = "KT", .v = ci(tile_k) },
        .{ .name = "RD", .v = ci(rd) },
        .{ .name = "QAT", .v = @intFromBool(qat_fp8) },
        .{ .name = "OG", .v = ci(og) },
    };
    const dts: []const TDtype = &.{ .{ .name = "T", .dt = dt }, .{ .name = "OT", .dt = dt } };
    const out = [_]OutSpec{.{ .shape = out_shape, .dt = dt }};
    var o: [4]A = undefined;
    if (mixes) |r| {
        const rides = [_]Tmpl{ .{ .name = "HC", .v = ci(r.hc) }, .{ .name = "ITERS", .v = ci(r.iters) } };
        const split_outs = [_]OutSpec{
            .{ .shape = &.{ ci(B), ci(r.hc) }, .dt = .float32 },
            .{ .shape = &.{ ci(B), ci(r.hc) }, .dt = .float32 },
            .{ .shape = &.{ ci(B), ci(r.hc), ci(r.hc) }, .dt = .float32 },
        };
        try launch(sc, &attn_dspark_nax_ride_def, &.{ q, win_in, blk, sink, meta, scal, fr, r.z, r.eps }, &(out ++ split_outs), grid, tg, &(tm ++ rides), dts, &o);
        if (split_out) |sp| sp.* = .{ .pre = o[1], .post = o[2], .comb = o[3] };
    } else {
        try launch(sc, &attn_dspark_nax_def, &.{ q, win_in, blk, sink, meta, scal, fr }, &out, grid, tg, &tm, dts, o[0..1]);
    }
    return o[0];
}

var attn_dec_nax_def = Def{ .name = "dsv41_attn_dec_nax", .ins = &.{ "q", "ring", "comp", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_DEC_NAX_SOURCE, .header = ATTN_DEC_NAX_EPI_HEADER };
var attn_split_nax_def = Def{ .name = "dsv41_attn_split_nax", .ins = &.{ "q", "ring", "comp", "topk", "meta", "scal" }, .outs = &.{ "pacc", "pm", "pl" }, .source = ATTN_SPLIT_NAX_SOURCE, .header = ATTN_NAX_HEADER };
var attn_dec_nax_ride_def = Def{ .name = "dsv41_attn_dec_nax_ride", .ins = &.{ "q", "ring", "comp", "topk", "sink", "meta", "scal", "freqs", "z", "eps" }, .outs = &.{ "out", "pre", "post", "comb" }, .source = ATTN_DEC_NAX_RIDE_SOURCE, .header = ATTN_DEC_NAX_EPI_HEADER };
var attn_split_nax_ride_def = Def{ .name = "dsv41_attn_split_nax_ride", .ins = &.{ "q", "ring", "comp", "topk", "meta", "scal", "z", "eps" }, .outs = &.{ "pacc", "pm", "pl", "pre", "post", "comb" }, .source = ATTN_SPLIT_NAX_RIDE_SOURCE, .header = ATTN_NAX_HEADER };
var attn_dec_nax_packed_def = Def{ .name = "dsv41_attn_dec_nax_packed", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_DEC_NAX_PACKED_SOURCE, .header = ATTN_DEC_NAX_EPI_HEADER ++ "\n" ++ ATTN_NAX_FP4_PACK_HEADER };
var attn_split_nax_packed_def = Def{ .name = "dsv41_attn_split_nax_packed", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "meta", "scal" }, .outs = &.{ "pacc", "pm", "pl" }, .source = ATTN_SPLIT_NAX_PACKED_SOURCE, .header = ATTN_NAX_HEADER ++ "\n" ++ ATTN_NAX_FP4_PACK_HEADER };
var attn_dec_nax_packed_ride_def = Def{ .name = "dsv41_attn_dec_nax_packed_ride", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "sink", "meta", "scal", "freqs", "z", "eps" }, .outs = &.{ "out", "pre", "post", "comb" }, .source = ATTN_DEC_NAX_PACKED_RIDE_SOURCE, .header = ATTN_DEC_NAX_EPI_HEADER ++ "\n" ++ ATTN_NAX_FP4_PACK_HEADER };
var attn_split_nax_packed_ride_def = Def{ .name = "dsv41_attn_split_nax_packed_ride", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "meta", "scal", "z", "eps" }, .outs = &.{ "pacc", "pm", "pl", "pre", "post", "comb" }, .source = ATTN_SPLIT_NAX_PACKED_RIDE_SOURCE, .header = ATTN_NAX_HEADER ++ "\n" ++ ATTN_NAX_FP4_PACK_HEADER };

fn attnDecodeNaxSplit(sc: *Scope, a: DecodeArgs, splits: usize, L: usize, H: usize, D: usize, kt: mlx.mlx_dtype, packed_comp: bool, comp: A, ids: A, meta: A, scal: A, freqs: A, og: usize, out_shape: []const c_int) !A {
    const ride = a.mixes;
    const hb: usize = 16;
    const nsg: usize = 8;
    const tile_k: usize = 16;
    if (D == 0 or D % (nsg * 32) != 0 or D > 512 or H == 0 or H % hb != 0) return error.TensorShape;
    if (ride) |r| if (r.hc == 0 or r.hc > 5 or r.iters == 0) return error.TensorShape;
    const head_blocks = H / hb;
    // Keep at least 16 active NAX threadgroups when splitting narrow-head TP slices (`splits > 1`).
    const eff_splits: usize = if (splits > 1) @max(splits, @min(@as(usize, 16), (@as(usize, 16) + head_blocks - 1) / head_blocks)) else splits;
    const grid: Grid = .{ (head_blocks + @intFromBool(ride != null)) * nsg * 32, L, eff_splits };
    const tg: Grid = .{ nsg * 32, 1, 1 };
    const common = [_]Tmpl{ .{ .name = "D", .v = ci(D) }, .{ .name = "HB", .v = ci(hb) }, .{ .name = "NSG", .v = ci(nsg) }, .{ .name = "KT", .v = ci(tile_k) } };
    const pack_tm = [_]Tmpl{ .{ .name = "G", .v = ci(a.pack_group) }, .{ .name = "MODE", .v = qat_mod.packMode(a.pack_mode) } };
    const hc = if (ride) |r| r.hc else 0;
    const rides = [_]Tmpl{ .{ .name = "HC", .v = ci(hc) }, .{ .name = "ITERS", .v = ci(if (ride) |r| r.iters else 0) } };
    const split_outs = [_]OutSpec{
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc), ci(hc) }, .dt = .float32 },
    };
    if (eff_splits == 1) {
        const tm = common ++ [_]Tmpl{ .{ .name = "RD", .v = ci(a.rd) }, .{ .name = "QAT", .v = @intFromBool(a.qat_fp8) }, .{ .name = "OG", .v = ci(og) } };
        const dts: []const TDtype = &.{ .{ .name = "T", .dt = kt }, .{ .name = "OT", .dt = a.out_dt } };
        const out = [_]OutSpec{.{ .shape = out_shape, .dt = a.out_dt }};
        var o: [4]A = undefined;
        if (packed_comp) {
            if (ride) |r| {
                try launch(sc, &attn_dec_nax_packed_ride_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, a.sink, meta, scal, freqs, r.z, r.eps }, &(out ++ split_outs), grid, tg, &(tm ++ pack_tm ++ rides), dts, &o);
                if (a.split) |sp| sp.* = .{ .pre = o[1], .post = o[2], .comb = o[3] };
            } else try launch(sc, &attn_dec_nax_packed_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, a.sink, meta, scal, freqs }, &out, grid, tg, &(tm ++ pack_tm), dts, o[0..1]);
        } else if (ride) |r| {
            try launch(sc, &attn_dec_nax_ride_def, &.{ a.q, a.ring, comp, ids, a.sink, meta, scal, freqs, r.z, r.eps }, &(out ++ split_outs), grid, tg, &(tm ++ rides), dts, &o);
            if (a.split) |sp| sp.* = .{ .pre = o[1], .post = o[2], .comb = o[3] };
        } else try launch(sc, &attn_dec_nax_def, &.{ a.q, a.ring, comp, ids, a.sink, meta, scal, freqs }, &out, grid, tg, &tm, dts, o[0..1]);
        return o[0];
    }
    const part_outs = [_]OutSpec{
        .{ .shape = &.{ ci(L), ci(H), ci(eff_splits), ci(D) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(H), ci(eff_splits) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(H), ci(eff_splits) }, .dt = .float32 },
    };
    var parts: [6]A = undefined;
    if (packed_comp) {
        if (ride) |r| {
            try launch(sc, &attn_split_nax_packed_ride_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, meta, scal, r.z, r.eps }, &(part_outs ++ split_outs), grid, tg, &(common ++ pack_tm ++ rides), &.{.{ .name = "T", .dt = kt }}, &parts);
            if (a.split) |sp| sp.* = .{ .pre = parts[3], .post = parts[4], .comb = parts[5] };
        } else try launch(sc, &attn_split_nax_packed_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, meta, scal }, &part_outs, grid, tg, &(common ++ pack_tm), &.{.{ .name = "T", .dt = kt }}, parts[0..3]);
    } else if (ride) |r| {
        try launch(sc, &attn_split_nax_ride_def, &.{ a.q, a.ring, comp, ids, meta, scal, r.z, r.eps }, &(part_outs ++ split_outs), grid, tg, &(common ++ rides), &.{.{ .name = "T", .dt = kt }}, &parts);
        if (a.split) |sp| sp.* = .{ .pre = parts[3], .post = parts[4], .comb = parts[5] };
    } else try launch(sc, &attn_split_nax_def, &.{ a.q, a.ring, comp, ids, meta, scal }, &part_outs, grid, tg, &common, &.{.{ .name = "T", .dt = kt }}, parts[0..3]);
    var o: [1]A = undefined;
    const merge_tg = (D / 2 + 31) / 32 * 32;
    try launch(sc, &attn_merge_def, &.{ parts[0], parts[1], parts[2], a.sink, meta, freqs }, &.{.{ .shape = out_shape, .dt = a.out_dt }}, .{ merge_tg, H, L }, .{ merge_tg, 1, 1 }, &.{
        .{ .name = "D", .v = ci(D) }, .{ .name = "RD", .v = ci(a.rd) }, .{ .name = "QAT", .v = @intFromBool(a.qat_fp8) }, .{ .name = "OG", .v = ci(og) },
    }, &.{.{ .name = "OT", .dt = a.out_dt }}, &o);
    return o[0];
}

/// Non-NAX `simdgroup_matrix` MQA decode/verify attention (`HB = 16` heads/TG, `NSG = 8`, `KT = 16`), cutting M4 `G16S`
/// KV cache DRAM reads and TG count by 16x across `L = 1..16` while keeping FP32 `P * V` accumulation and `dsv41_attn_merge`.
fn attnDecSmatSource(comptime packed_comp: bool, comptime split_k: bool, comptime ride: bool) [:0]const u8 {
    return
    \\alignas(16) threadgroup float sp[NSG * KT * (HB + 4)];
    ++ "\n" ++ (if (ride)
        \\if (threadgroup_position_in_grid.x == uint(q_shape[1] / HB)) {
        \\#pragma clang fp contract(off)
        \\  if (simdgroup_index_in_threadgroup != 0u || threadgroup_position_in_grid.z != 0u) return;
        \\  const int l = threadgroup_position_in_grid.y;
        \\  threadgroup float* t_zr = sp;
    ++ "\n" ++ HC_SPLIT_LOAD ++ HC_SPLIT_BODY ++
        \\  return;
        \\}
    else
        "") ++ "\n" ++
        \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
        \\const ushort lane = thread_index_in_simdgroup;
        \\const int l = threadgroup_position_in_grid.y, h0 = threadgroup_position_in_grid.x * HB;
        \\const int p0 = meta[0], K = meta[2], window = meta[3], cap = meta[4], nc = meta[5];
        \\const int H = q_shape[1];
        \\const int pos = p0 + l;
        \\const int lo = metal::max(0, pos - window + 1);
        \\const int nw = pos - lo + 1;
        \\const int Ki = meta[6] > 0 ? metal::min(K, (pos + 1) / meta[6]) : K;
        \\const int S = int(threadgroups_per_grid.z), sp_idx = threadgroup_position_in_grid.z;
        \\const int chunk = (nw + Ki + S - 1) / S;
        \\const int t_lo = sp_idx * chunk, t_hi = metal::min(nw + Ki, t_lo + chunk);
        \\const auto keys = ring;
        \\constexpr int RT = HB / 8, KC = KT / 8, NT = NSG * 32, TPH = NT / HB, SP_STRIDE = HB + 4;
        \\static_assert(NSG == 8 && KT == 16 && HB == 16);
        \\const int DS = D / NSG, DT = DS / 8;
        \\#ifdef SUSHI_METALLIB
        \\constexpr int D_CAP = 512, DT_CAP = D_CAP / (NSG * 8);
        \\#else
        \\constexpr int D_CAP = D, DT_CAP = DT;
        \\#endif
        \\const int d0 = int(sg) * DS;
        \\const short qid = short(lane) / 4;
        \\const short fm = (qid & 4) + ((short(lane) / 2) % 4), fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
        \\alignas(16) threadgroup float pf[HB * KT];
        \\threadgroup float cr[HB];
    ++ (if (split_k)
        ""
    else
        "\n" ++
            \\threadgroup float rl[HB];
    ) ++ "\n" ++
        \\const int hh = int(tid) / TPH, sub = int(tid) % TPH;
        \\constexpr float LOG2E = 1.4426950408889634f;
    ++ "\n" ++ (if (split_k)
        \\constexpr float INV_LOG2E = 0.6931471805599453f;
        \\float m = -INFINITY, lsum = 0.0f;
    else
        \\#ifdef SUSHI_METALLIB
        \\const float sink_val = sushi_fc_ld(sink, h0 + hh, ST_DT) * LOG2E;
        \\#else
        \\const float sink_val = float(sink[h0 + hh]) * LOG2E;
        \\#endif
        \\const bool sink_fin = metal::isfinite(sink_val);
        \\float m = sink_fin ? sink_val : -INFINITY, lsum = sink_fin ? 1.0f : 0.0f;
    ) ++ "\n" ++
        \\const float scale = scal[0] * LOG2E;
        \\metal::simdgroup_matrix<T, 8, 8> qt[RT][DT_CAP];
        \\metal::simdgroup_matrix<float, 8, 8> o[RT][DT_CAP];
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < RT; ++r)
        \\  #pragma clang loop unroll(full)
        \\  for (int d = 0; d < DT_CAP; ++d) {
        \\    if (d >= DT) break;
        \\    metal::simdgroup_load(qt[r][d], q + (size_t(l) * H + h0 + r * 8) * D + d0 + d * 8, D, metal::ulong2(0, 0), true);
        \\    o[r][d] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        \\  }
        \\for (int t0 = t_lo; t0 < t_hi; t0 += KT) {
        \\  const int t = t0 + int(lane % KT);
        \\  int row_source = -1;
        \\  if (t < t_hi) {
        \\    if (t < nw) row_source = (lo + t) % cap;
        \\    else {
        \\      const int c = topk[size_t(l) * K + t - nw];
        \\      if (c >= 0 && c < nc) row_source = -2 - c;
        \\    }
        \\  }
        \\  if (!metal::simd_any(row_source != -1)) continue;
        \\  auto source_row = [&](int j) { return metal::simd_shuffle(row_source, ushort(j)); };
    ++ "\n" ++ (if (packed_comp) ATTN_FUSED_LOAD_FP4 else ATTN_FUSED_LOAD_ROWS) ++ "\n" ++
        \\  #pragma clang loop unroll(full)
        \\  for (int c = 0; c < KC; ++c)
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < RT; ++r) {
        \\      const auto e = s[c][r].thread_elements();
        \\      *(threadgroup float2*)(sp + (int(sg) * KT + c * 8 + fm) * SP_STRIDE + r * 8 + fn) = float2(e[0], e[1]);
        \\    }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  float v = -INFINITY;
        \\  if (row_source != -1) {
        \\    float a_sum = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int g = 0; g < NSG; ++g) a_sum += sp[(g * KT + sub) * SP_STRIDE + hh];
        \\    v = a_sum * scale;
        \\    if (!metal::isfinite(v)) v = -INFINITY;
        \\  }
        \\  float tmax = v;
        \\  for (int off = TPH / 2; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
        \\  const float mn = metal::max(m, tmax), corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
        \\  const float p = (v > -INFINITY) ? metal::exp2(v - mn) : 0.0f;
        \\  pf[hh * KT + sub] = p;
        \\  float psum = p;
        \\  for (int off = TPH / 2; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
        \\  lsum = lsum * corr + psum;
        \\  m = mn;
        \\  if (sub == 0) cr[hh] = corr;
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  #pragma clang loop unroll(full)
        \\  for (int r = 0; r < RT; ++r) {
        \\    const float c_scale = cr[r * 8 + fm];
        \\    if (metal::simd_any(c_scale != 1.0f)) {
        \\      #pragma clang loop unroll(full)
        \\      for (int d = 0; d < DT_CAP; ++d) {
        \\        if (d >= DT) break;
        \\        o[r][d].thread_elements()[0] *= c_scale;
        \\        o[r][d].thread_elements()[1] *= c_scale;
        \\      }
        \\    }
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int c = 0; c < KC; ++c) {
        \\    metal::simdgroup_matrix<float, 8, 8> af[RT];
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < RT; ++r) metal::simdgroup_load(af[r], pf + r * 8 * KT + c * 8, KT);
        \\    #pragma clang loop unroll(full)
        \\    for (int d = 0; d < DT_CAP; ++d) {
        \\      if (d >= DT) break;
        \\      metal::simdgroup_matrix<float, 8, 8> vf;
        \\      vf.thread_elements()[0] = float(kv[c][d].thread_elements()[0]);
        \\      vf.thread_elements()[1] = float(kv[c][d].thread_elements()[1]);
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < RT; ++r) metal::simdgroup_multiply_accumulate(o[r][d], af[r], vf, o[r][d]);
        \\    }
        \\  }
        \\}
    ++ "\n" ++ (if (split_k)
        \\if (sub == 0) {
        \\  const size_t base = (size_t(l) * H + h0 + hh) * S + sp_idx;
        \\  pm[base] = (m > -INFINITY) ? (m * INV_LOG2E) : -INFINITY;
        \\  pl[base] = lsum;
        \\}
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < RT; ++r) {
        \\  const int head = h0 + r * 8 + fm;
        \\  const size_t base = (size_t(l) * H + head) * S + sp_idx;
        \\  device float* dst = pacc + base * D + d0 + fn;
        \\  #pragma clang loop unroll(full)
        \\  for (int d = 0; d < DT_CAP; ++d) {
        \\    if (d >= DT) break;
        \\    const auto e = o[r][d].thread_elements();
        \\    *(device float2*)(dst + d * 8) = float2(e[0], e[1]);
        \\  }
        \\}
    else
        \\if (sub == 0) rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < RT; ++r) {
        \\  const float inv = rl[r * 8 + fm];
        \\  const int head = h0 + r * 8 + fm;
        \\  float v[DT_CAP][2];
        \\  #pragma clang loop unroll(full)
        \\  for (int d = 0; d < DT_CAP; ++d) {
        \\    if (d >= DT) break;
        \\    const auto e = o[r][d].thread_elements();
        \\#ifdef SUSHI_METALLIB
        \\    v[d][0] = sushi_fc_round(e[0] * inv, OT_DT);
        \\    v[d][1] = sushi_fc_round(e[1] * inv, OT_DT);
        \\    const int c = d0 + d * 8 + fn;
        \\    if (RD > 0 && c >= D - RD) dsv41_rope_pair_fc(v[d][0], v[d][1], pos, freqs[(c - (D - RD)) / 2], OT_DT);
        \\#else
        \\    v[d][0] = float(OT(e[0] * inv));
        \\    v[d][1] = float(OT(e[1] * inv));
        \\    const int c = d0 + d * 8 + fn;
        \\    if (RD > 0 && c >= D - RD) dsv41_rope_pair<OT>(v[d][0], v[d][1], pos, freqs[(c - (D - RD)) / 2]);
        \\#endif
        \\  }
        \\  if (QAT) {
        \\    #pragma clang loop unroll(full)
        \\    for (int g = 0; g < DT_CAP / 4; ++g) {
        \\      if (g >= DT / 4) break;
        \\      float amax = 0.0f;
        \\      #pragma clang loop unroll(full)
        \\      for (int d = g * 4; d < g * 4 + 4; ++d) amax = metal::max(amax, metal::max(metal::abs(v[d][0]), metal::abs(v[d][1])));
        \\      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
        \\      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8)));
        \\      float sc_q, inv_sc;
        \\      dsv41_qat_scale0_pair(amax, sc_q, inv_sc);
        \\      #pragma clang loop unroll(full)
        \\      for (int d = g * 4; d < g * 4 + 4; d += 2) {
        \\        const float4 q4 = dsv41_qat_round0_f4(float4(v[d][0], v[d][1], v[d + 1][0], v[d + 1][1]), sc_q, inv_sc);
        \\#ifdef SUSHI_METALLIB
        \\        v[d][0] = sushi_fc_round(q4[0], OT_DT);
        \\        v[d][1] = sushi_fc_round(q4[1], OT_DT);
        \\        v[d + 1][0] = sushi_fc_round(q4[2], OT_DT);
        \\        v[d + 1][1] = sushi_fc_round(q4[3], OT_DT);
        \\#else
        \\        v[d][0] = float(static_cast<OT>(q4[0]));
        \\        v[d][1] = float(static_cast<OT>(q4[1]));
        \\        v[d + 1][0] = float(static_cast<OT>(q4[2]));
        \\        v[d + 1][1] = float(static_cast<OT>(q4[3]));
        \\#endif
        \\      }
        \\    }
        \\  }
        \\  const size_t dst_off = dsv41_head_at(l, head, H, meta[1], OG) * D + d0 + fn;
        \\  #pragma clang loop unroll(full)
        \\  for (int d = 0; d < DT_CAP; ++d) {
        \\    if (d >= DT) break;
        \\#ifdef SUSHI_METALLIB
        \\    dsv41_fc_st2(out, dst_off + d * 8, v[d][0], v[d][1], OT_DT);
        \\#else
        \\    *(device metal::vec<OT, 2>*)(out + dst_off + d * 8) = metal::vec<OT, 2>(OT(v[d][0]), OT(v[d][1]));
        \\#endif
        \\  }
        \\}
    );
}

pub const ATTN_DEC_SMAT_HEADER: [:0]const u8 = VEC_LOAD_HEADER;
pub const ATTN_DEC_SMAT_EPI_HEADER: [:0]const u8 = VEC_LOAD_HEADER ++ "\n" ++ ATTN_EPI_HEADER ++ "\n" ++ HEAD_AT_HEADER;
pub const ATTN_DEC_SMAT_SOURCE: [:0]const u8 = attnDecSmatSource(false, false, false);
pub const ATTN_SPLIT_SMAT_SOURCE: [:0]const u8 = attnDecSmatSource(false, true, false);
pub const ATTN_DEC_SMAT_RIDE_SOURCE: [:0]const u8 = attnDecSmatSource(false, false, true);
pub const ATTN_SPLIT_SMAT_RIDE_SOURCE: [:0]const u8 = attnDecSmatSource(false, true, true);
pub const ATTN_DEC_SMAT_PACKED_SOURCE: [:0]const u8 = attnDecSmatSource(true, false, false);
pub const ATTN_SPLIT_SMAT_PACKED_SOURCE: [:0]const u8 = attnDecSmatSource(true, true, false);
pub const ATTN_DEC_SMAT_PACKED_RIDE_SOURCE: [:0]const u8 = attnDecSmatSource(true, false, true);
pub const ATTN_SPLIT_SMAT_PACKED_RIDE_SOURCE: [:0]const u8 = attnDecSmatSource(true, true, true);

var attn_dec_smat_def = Def{ .name = "dsv41_attn_dec_smat", .ins = &.{ "q", "ring", "comp", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_DEC_SMAT_SOURCE, .header = ATTN_DEC_SMAT_EPI_HEADER };
var attn_split_smat_def = Def{ .name = "dsv41_attn_split_smat", .ins = &.{ "q", "ring", "comp", "topk", "meta", "scal" }, .outs = &.{ "pacc", "pm", "pl" }, .source = ATTN_SPLIT_SMAT_SOURCE, .header = ATTN_DEC_SMAT_HEADER };
var attn_dec_smat_ride_def = Def{ .name = "dsv41_attn_dec_smat_ride", .ins = &.{ "q", "ring", "comp", "topk", "sink", "meta", "scal", "freqs", "z", "eps" }, .outs = &.{ "out", "pre", "post", "comb" }, .source = ATTN_DEC_SMAT_RIDE_SOURCE, .header = ATTN_DEC_SMAT_EPI_HEADER };
var attn_split_smat_ride_def = Def{ .name = "dsv41_attn_split_smat_ride", .ins = &.{ "q", "ring", "comp", "topk", "meta", "scal", "z", "eps" }, .outs = &.{ "pacc", "pm", "pl", "pre", "post", "comb" }, .source = ATTN_SPLIT_SMAT_RIDE_SOURCE, .header = ATTN_DEC_SMAT_HEADER };
var attn_dec_smat_packed_def = Def{ .name = "dsv41_attn_dec_smat_packed", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_DEC_SMAT_PACKED_SOURCE, .header = ATTN_DEC_SMAT_EPI_HEADER ++ "\n" ++ qat_mod.PACK_HEADER };
var attn_split_smat_packed_def = Def{ .name = "dsv41_attn_split_smat_packed", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "meta", "scal" }, .outs = &.{ "pacc", "pm", "pl" }, .source = ATTN_SPLIT_SMAT_PACKED_SOURCE, .header = ATTN_DEC_SMAT_HEADER ++ "\n" ++ qat_mod.PACK_HEADER };
var attn_dec_smat_packed_ride_def = Def{ .name = "dsv41_attn_dec_smat_packed_ride", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "sink", "meta", "scal", "freqs", "z", "eps" }, .outs = &.{ "out", "pre", "post", "comb" }, .source = ATTN_DEC_SMAT_PACKED_RIDE_SOURCE, .header = ATTN_DEC_SMAT_EPI_HEADER ++ "\n" ++ qat_mod.PACK_HEADER };
var attn_split_smat_packed_ride_def = Def{ .name = "dsv41_attn_split_smat_packed_ride", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "meta", "scal", "z", "eps" }, .outs = &.{ "pacc", "pm", "pl", "pre", "post", "comb" }, .source = ATTN_SPLIT_SMAT_PACKED_RIDE_SOURCE, .header = ATTN_DEC_SMAT_HEADER ++ "\n" ++ qat_mod.PACK_HEADER };

fn attnDecodeSmatSplit(sc: *Scope, a: DecodeArgs, splits: usize, L: usize, H: usize, D: usize, kt: mlx.mlx_dtype, packed_comp: bool, comp: A, ids: A, meta: A, scal: A, freqs: A, og: usize, out_shape: []const c_int) !A {
    const ride = a.mixes;
    const hb: usize = 16;
    const nsg: usize = 8;
    const tile_k: usize = 16;
    if (D == 0 or D % (nsg * 32) != 0 or D > 512 or H == 0 or H % hb != 0) return error.TensorShape;
    if (ride) |r| if (r.hc == 0 or r.hc > 5 or r.iters == 0) return error.TensorShape;
    const head_blocks = H / hb;
    const eff_splits: usize = if (splits > 1) @max(splits, @min(@as(usize, 16), (@as(usize, 16) + head_blocks - 1) / head_blocks)) else splits;
    const grid: Grid = .{ (head_blocks + @intFromBool(ride != null)) * nsg * 32, L, eff_splits };
    const tg: Grid = .{ nsg * 32, 1, 1 };
    const common = [_]Tmpl{ .{ .name = "D", .v = ci(D) }, .{ .name = "HB", .v = ci(hb) }, .{ .name = "NSG", .v = ci(nsg) }, .{ .name = "KT", .v = ci(tile_k) } };
    const pack_tm = [_]Tmpl{ .{ .name = "G", .v = ci(a.pack_group) }, .{ .name = "MODE", .v = qat_mod.packMode(a.pack_mode) } };
    const hc = if (ride) |r| r.hc else 0;
    const rides = [_]Tmpl{ .{ .name = "HC", .v = ci(hc) }, .{ .name = "ITERS", .v = ci(if (ride) |r| r.iters else 0) } };
    const split_outs = [_]OutSpec{
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc), ci(hc) }, .dt = .float32 },
    };
    if (eff_splits == 1) {
        const tm = common ++ [_]Tmpl{ .{ .name = "RD", .v = ci(a.rd) }, .{ .name = "QAT", .v = @intFromBool(a.qat_fp8) }, .{ .name = "OG", .v = ci(og) } };
        const dts: []const TDtype = &.{ .{ .name = "T", .dt = kt }, .{ .name = "OT", .dt = a.out_dt } };
        const out = [_]OutSpec{.{ .shape = out_shape, .dt = a.out_dt }};
        var o: [4]A = undefined;
        if (packed_comp) {
            if (ride) |r| {
                try launch(sc, &attn_dec_smat_packed_ride_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, a.sink, meta, scal, freqs, r.z, r.eps }, &(out ++ split_outs), grid, tg, &(tm ++ pack_tm ++ rides), dts, &o);
                if (a.split) |sp| sp.* = .{ .pre = o[1], .post = o[2], .comb = o[3] };
            } else try launch(sc, &attn_dec_smat_packed_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, a.sink, meta, scal, freqs }, &out, grid, tg, &(tm ++ pack_tm), dts, o[0..1]);
        } else if (ride) |r| {
            try launch(sc, &attn_dec_smat_ride_def, &.{ a.q, a.ring, comp, ids, a.sink, meta, scal, freqs, r.z, r.eps }, &(out ++ split_outs), grid, tg, &(tm ++ rides), dts, &o);
            if (a.split) |sp| sp.* = .{ .pre = o[1], .post = o[2], .comb = o[3] };
        } else try launch(sc, &attn_dec_smat_def, &.{ a.q, a.ring, comp, ids, a.sink, meta, scal, freqs }, &out, grid, tg, &tm, dts, o[0..1]);
        return o[0];
    }
    const part_outs = [_]OutSpec{
        .{ .shape = &.{ ci(L), ci(H), ci(eff_splits), ci(D) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(H), ci(eff_splits) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(H), ci(eff_splits) }, .dt = .float32 },
    };
    var parts: [6]A = undefined;
    if (packed_comp) {
        if (ride) |r| {
            try launch(sc, &attn_split_smat_packed_ride_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, meta, scal, r.z, r.eps }, &(part_outs ++ split_outs), grid, tg, &(common ++ pack_tm ++ rides), &.{.{ .name = "T", .dt = kt }}, &parts);
            if (a.split) |sp| sp.* = .{ .pre = parts[3], .post = parts[4], .comb = parts[5] };
        } else try launch(sc, &attn_split_smat_packed_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, meta, scal }, &part_outs, grid, tg, &(common ++ pack_tm), &.{.{ .name = "T", .dt = kt }}, parts[0..3]);
    } else if (ride) |r| {
        try launch(sc, &attn_split_smat_ride_def, &.{ a.q, a.ring, comp, ids, meta, scal, r.z, r.eps }, &(part_outs ++ split_outs), grid, tg, &(common ++ rides), &.{.{ .name = "T", .dt = kt }}, &parts);
        if (a.split) |sp| sp.* = .{ .pre = parts[3], .post = parts[4], .comb = parts[5] };
    } else try launch(sc, &attn_split_smat_def, &.{ a.q, a.ring, comp, ids, meta, scal }, &part_outs, grid, tg, &common, &.{.{ .name = "T", .dt = kt }}, parts[0..3]);
    var o: [1]A = undefined;
    const merge_tg = (D / 2 + 31) / 32 * 32;
    try launch(sc, &attn_merge_def, &.{ parts[0], parts[1], parts[2], a.sink, meta, freqs }, &.{.{ .shape = out_shape, .dt = a.out_dt }}, .{ merge_tg, H, L }, .{ merge_tg, 1, 1 }, &.{
        .{ .name = "D", .v = ci(D) }, .{ .name = "RD", .v = ci(a.rd) }, .{ .name = "QAT", .v = @intFromBool(a.qat_fp8) }, .{ .name = "OG", .v = ci(og) },
    }, &.{.{ .name = "OT", .dt = a.out_dt }}, &o);
    return o[0];
}

const fused_hb = 16;
const fused_nsg = 8;
const fused_kt = 16;

/// Whether `attnFused` serves `h` heads of `d` channels.
pub fn attnFusedFits(h: usize, d: usize) bool {
    return h > 0 and h % fused_hb == 0 and d > 0 and d % (fused_nsg * 8) == 0 and d <= 512;
}

/// Whether `attnFused`'s matrix-unit arm (`nax`) serves `h` heads of `d` channels here: the simdgroup slices are whole
/// 32-channel steps and the GPU has the units.
pub fn attnNaxFits(h: usize, d: usize) bool {
    return attnFusedFits(h, d) and d % (fused_nsg * 32) == 0 and nax_gate.verifyQmmNaxAvailable();
}

/// What attnOut does to the heads before `wo_a`, done by the kernel's store: the tail's inverse rotation at
/// `pos0 + row`, the fp8 round trip (`qat`), and the `[og, L, H * D / og]` layout.
pub const Epilogue = struct {
    freqs: A,
    rd: usize,
    pos0: usize,
    qat: bool,
    og: usize,
    span: ?struct { into: A, first: usize, rows: usize } = null,
};

/// Whether the store can hold an `Epilogue` for `h` heads of `d` channels: fp8 groups of 32 lie inside a simdgroup's slice.
pub fn attnEpilogueFits(h: usize, d: usize, og: usize) bool {
    if (og == 0 or !attnFusedFits(h, d) or d % (fused_nsg * 32) != 0) return false;
    const hd = std.math.mul(usize, h, d) catch return false;
    return hd % og == 0 and (hd / og) % 32 == 0;
}

/// Test seam for the KT=32 NAX prefill attention kernel (`null` = ON; `false` falls back to KT=16).
pub var attn_qtile_override: ?bool = null;

pub fn attnQtileOn() bool {
    return attn_qtile_override orelse true;
}

/// Maximum compressed-KV row count hoisted into one coalesced `dequantCompFp4` BF16 table per layer (`131072` rows =
/// 128 MiB at D=512). Tests override via `hoist_fp4_max_nc_override` (`0` forces inline FP4 decode).
pub const default_hoist_fp4_max_nc: usize = @intCast(@import("dsv41_config.zig").default_hoist_fp4_max_nc);
pub var hoist_fp4_max_nc_override: ?usize = null;

pub fn hoistFp4MaxNc() usize {
    return hoist_fp4_max_nc_override orelse default_hoist_fp4_max_nc;
}

/// `attnWide` without the intermediates or the f16: `attnCore`'s heads `[L, H, D]` for `q` `[L, H, D]` (bf16)
/// against the window rows `keys_w` (query i sees rows (wp + i - window, wp + i]) and the compressed rows
/// `comp_rows` it picked (`topk` `[L, K]`), f32 throughout past the bf16 operands. With `epi` they leave as attnOut
/// takes them. `nax` runs both products on the matrix units (`attnNaxFits` must hold): the sums' order changes.
pub fn attnFused(sc: *Scope, sink: A, q: A, keys_w: A, wp: usize, window: usize, comp_rows: A, topk: A, scale: f32, out_dt: mlx.mlx_dtype, epi: ?Epilogue, nax: bool) !A {
    const dt = mlx.mlx_array_dtype(q);
    const K = if (comp_rows.ctx != null) dim(topk, 1) else 0;
    const keys = try sc.astype(keys_w, dt);
    const comp = if (K > 0) try sc.astype(comp_rows, dt) else keys;
    const picks = if (K > 0) try sc.astype(topk, .int32) else sc_mod.none;
    const def: *Def = if (!nax) &attn_fused_def else if (attnQtileOn()) &attn_nax_kt32_def else &attn_nax_def;
    return attnFusedLaunch(sc, def, sink, q, keys, &.{comp}, wp, window, K, if (K > 0) dim(comp_rows, 0) else 0, picks, scale, out_dt, &.{}, epi);
}

/// Whether `dsv41_dequant_comp_fp4`'s 32-channel sweep supports `(d, group)` (`G` in `{8, 16}` or a multiple of `32`).
pub fn dequantCompFp4GroupFits(d: usize, group: usize) bool {
    return d > 0 and d % 32 == 0 and (group == 8 or group == 16 or (group >= 32 and group % 32 == 0)) and d % group == 0;
}

/// Unpacks a packed FP4 compressed KV table (`codes [nc, d/2]`, `scales [nc, d/group]`) into a BF16/F16 table
/// `[nc, d]` in one coalesced sweep, bit-exact with `dsv41_attn_nax_fp4_kt32`'s inline decode.
pub fn dequantCompFp4(sc: *Scope, codes: A, scales: A, d: usize, group: usize, mode: qat_mod.Qat, dt: mlx.mlx_dtype) !A {
    const nc = dim(codes, 0);
    if (nc == 0 or dim(codes, 1) * 2 != d or !dequantCompFp4GroupFits(d, group)) return error.TensorShape;
    const total = nc * (d / 32);
    var comp_bf: [1]A = undefined;
    try launch(sc, &dequant_comp_fp4_def, &.{ codes, scales }, &.{.{ .shape = &.{ ci(nc), ci(d) }, .dt = dt }}, .{ total, 1, 1 }, .{ @min(total, 256), 1, 1 }, &.{
        .{ .name = "D", .v = ci(d) },
        .{ .name = "G", .v = ci(group) },
        .{ .name = "MODE", .v = qat_mod.packMode(mode) },
    }, &.{.{ .name = "T", .dt = dt }}, &comp_bf);
    return comp_bf[0];
}

/// `attnFused` with the picked rows read where the compressed store keeps them: `codes` `[rows, D / 2]` and
/// `scales` `[rows, D / group]` (`qat_mod.packFp4`'s form), `topk` the ids into them. Each row is decoded as
/// `qat_mod.unpackFp4` does, so the heads are the bytes `attnFused` gives for the unpacked rows.
pub fn attnFusedPacked(sc: *Scope, sink: A, q: A, keys_w: A, wp: usize, window: usize, codes: A, scales: A, mode: qat_mod.Qat, group: usize, topk: A, scale: f32, out_dt: mlx.mlx_dtype, epi: ?Epilogue, nax: bool) !A {
    const L = dim(q, 0);
    const H = dim(q, 1);
    const d = dim(q, 2);
    if (group < 8 or group % 8 != 0 or dim(codes, 1) * 2 != d or d % group != 0 or dim(scales, 1) * group != d or dim(codes, 0) != dim(scales, 0)) return error.TensorShape;
    const dt = mlx.mlx_array_dtype(q);
    const keys = try sc.astype(keys_w, dt);
    const K = dim(topk, 1);
    const nc = dim(codes, 0);
    const picks = try sc.astype(topk, .int32);
    // When prefill queries reuse the compressed KV cache >= 4x (`L > 16` excludes decode), unpack `codes`/`scales`
    // once in a coalesced sweep (`dsv41_dequant_comp_fp4`, `D` in `{256, 512}`) and run the BF16 kernel.
    const hoist_ok = if (nax) (attnQtileOn() and attnNaxFits(H, d)) else (attnFusedFits(H, d) and (d == 256 or d == 512));
    if (hoist_ok and dt == .bfloat16 and dequantCompFp4GroupFits(d, group) and L > 16 and K > 0 and nc > 0 and nc <= hoistFp4MaxNc() and L * K >= 4 * nc) {
        const comp_bf = try dequantCompFp4(sc, codes, scales, d, group, mode, dt);
        const hoist_def: *Def = if (nax) &attn_nax_kt32_def else &attn_fused_def;
        return attnFusedLaunch(sc, hoist_def, sink, q, keys, &.{comp_bf}, wp, window, K, nc, picks, scale, out_dt, &.{}, epi);
    }
    const extra = [_]Tmpl{ .{ .name = "G", .v = ci(group) }, .{ .name = "MODE", .v = qat_mod.packMode(mode) } };
    const def: *Def = if (!nax) &attn_fused_fp4_def else if (attnQtileOn()) &attn_nax_fp4_kt32_def else &attn_nax_fp4_def;
    return attnFusedLaunch(sc, def, sink, q, keys, &.{ codes, scales }, wp, window, K, nc, picks, scale, out_dt, &extra, epi);
}

/// `comp`: the picked rows' arrays, as `def` takes them; `picks`: `topk` as int32, none without picks.
fn attnFusedLaunch(sc: *Scope, def: *Def, sink: A, q: A, keys: A, comp: []const A, wp: usize, window: usize, K: usize, nc: usize, picks: A, scale: f32, out_dt: mlx.mlx_dtype, extra: []const Tmpl, epi: ?Epilogue) !A {
    const L = dim(q, 0);
    const H = dim(q, 1);
    const D = dim(q, 2);
    const is_kt32 = def == &attn_nax_kt32_def or def == &attn_nax_fp4_kt32_def;
    const is_nax = def == &attn_nax_def or def == &attn_nax_fp4_def or is_kt32;
    if (!attnFusedFits(H, D)) return error.TensorShape;
    if (is_nax and D % (fused_nsg * 32) != 0) return error.TensorShape;
    if (epi) |e| if (e.rd > D or e.rd % 2 != 0 or e.og == 0 or (H * D) % e.og != 0 or (H * D / e.og) % 4 != 0 or (e.qat and D % 256 != 0)) return error.TensorShape;
    const span = if (epi) |e| e.span else null;
    const rows = if (span) |part| part.rows else L;
    const first = if (span) |part| part.first else 0;
    if (first > rows or L > rows - first) return error.TensorShape;
    const meta_v = [_]i32{ ci(wp), ci(window), ci(K), ci(nc), if (epi) |e| ci(e.pos0) else 0, ci(rows), ci(first) };
    const meta = try sc.ints(&meta_v, &.{meta_v.len});
    var ins: [9]A = undefined;
    ins[0] = q;
    ins[1] = keys;
    @memcpy(ins[2..][0..comp.len], comp);
    var n = 2 + comp.len;
    for ([_]A{ if (picks.ctx != null) picks else meta, sink, meta, try f32Const(sc, &.{scale}), if (epi) |e| e.freqs else try f32Const(sc, &.{0}) }) |a| {
        ins[n] = a;
        n += 1;
    }
    var tmpl: [10]Tmpl = undefined;
    const og = if (epi) |e| e.og else 1;
    const hb: usize = if (is_kt32) fused_hb else if (is_nax and H % 32 == 0) 32 else fused_hb;
    const kt: usize = if (is_kt32) 32 else fused_kt;
    const base = [_]Tmpl{
        .{ .name = "D", .v = ci(D) },
        .{ .name = "HB", .v = ci(hb) },
        .{ .name = "NSG", .v = fused_nsg },
        .{ .name = "KT", .v = ci(kt) },
        .{ .name = "EPI", .v = @intFromBool(epi != null) },
        .{ .name = "RD", .v = if (epi) |e| ci(e.rd) else 0 },
        .{ .name = "QAT", .v = if (epi) |e| @intFromBool(e.qat) else 0 },
        .{ .name = "GIN", .v = ci(H * D / og) },
    };
    @memcpy(tmpl[0..base.len], &base);
    @memcpy(tmpl[base.len..][0..extra.len], extra);
    const nt = base.len + extra.len;
    var o: [1]A = undefined;
    const out_shape: [3]c_int = if (epi != null) .{ ci(og), ci(rows), ci(H * D / og) } else .{ ci(L), ci(H), ci(D) };
    try launch(sc, def, ins[0..n], &.{.{ .shape = &out_shape, .dt = out_dt, .into = if (span) |part| part.into else null }}, .{ H / hb * fused_nsg * 32, L, 1 }, .{ fused_nsg * 32, 1, 1 }, tmpl[0..nt], &.{ .{ .name = "T", .dt = mlx.mlx_array_dtype(q) }, .{ .name = "OT", .dt = out_dt } }, &o);
    return o[0];
}

/// How far the matrix-unit arm's heads may sit from the SIMD arm's in the load's trial, as a fraction of the peak: both
/// are within 1.3e-5 of the f32 truth.
pub const attn_nax_bar: f64 = 3e-5;

fn maxRelDiff(got: []const f32, want: []const f32) f64 {
    var peak: f64 = 1e-30;
    var worst: f64 = 0;
    for (got, want) |g, w| {
        const e = @abs(@as(f64, g) - @as(f64, w));
        if (std.math.isNan(e)) return std.math.inf(f64);
        worst = @max(worst, e);
        peak = @max(peak, @abs(w));
    }
    return worst / peak;
}

/// A trial's normal inputs: MLX's own draw on MLX's stream, values made on the host on the engine's, where no key is
/// asked of MLX.
fn trialValues(sc: *Scope, shape: []const c_int, dt: mlx.mlx_dtype, seed: u64, std_dev: f32) !A {
    if (!mlx.engine.isStream(sc.s)) return randn(sc, shape, dt, seed, std_dev);
    return sc.astype(try probeValues(sc, shape, seed, std_dev), dt);
}

/// Whether the matrix-unit attention kernel stays within `bar` of the SIMD kernel on stream `s`, the one the forwards
/// run on. An error is a trial that could not run.
pub fn attnNaxTrial(a: std.mem.Allocator, s: mlx.mlx_stream, h: usize, d: usize, rd: usize, og: usize, bar: f64) !bool {
    if (!attnNaxFits(h, d)) return false;
    const L = 32;
    const wp = 40;
    const K = 48;
    const nc = 40;
    const window = 128;
    var sc = Scope.plain(a, s);
    defer sc.deinit();
    const bf16 = mlx.mlx_dtype.bfloat16;
    const q = try trialValues(&sc, &.{ L, ci(h), ci(d) }, bf16, 0x4a1, 1.5);
    const keys = try trialValues(&sc, &.{ wp + L, ci(d) }, bf16, 0x4a2, 1.5);
    const comp = try trialValues(&sc, &.{ nc, ci(d) }, bf16, 0x4a3, 1.5);
    const sink = try trialValues(&sc, &.{ ci(h), 1 }, bf16, 0x4a4, 1.0);
    var picks: [L * K]i32 = undefined;
    for (&picks, 0..) |*v, i| v.* = if (i % 5 == 3) -1 else @intCast((i * 7) % nc);
    const topk = try sc.ints(&picks, &.{ L, K });
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
    const plain = [2][]const f32{
        try sc_mod.hostF32(try attnFused(&sc, sink, q, keys, wp, window, comp, topk, scale, .float32, null, false)),
        try sc_mod.hostF32(try attnFused(&sc, sink, q, keys, wp, window, comp, topk, scale, .float32, null, true)),
    };
    if (!(maxRelDiff(plain[1], plain[0]) <= bar)) return false;
    if (rd == 0 or !attnEpilogueFits(h, d, og)) return true;
    const pk = try qat_mod.packFp4(&sc, comp, .fp4_e4m3, 16);
    var f: [64]f32 = undefined;
    if (rd > 2 * f.len) return false;
    qat_mod.invFreqs(f[0 .. rd / 2], rd, 65536, 160000, 16, 32, 1);
    const freqs = try sc.floats(f[0 .. rd / 2], &.{ci(rd / 2)});
    const epi: Epilogue = .{ .freqs = freqs, .rd = rd, .pos0 = 30720, .qat = true, .og = og };
    var packed_heads: [2][]const f32 = undefined;
    for (&packed_heads, [_]bool{ false, true }) |*out, nax| {
        const y = try attnFusedPacked(&sc, sink, q, keys, wp, window, pk.codes, pk.scales, .fp4_e4m3, 16, topk, scale, .bfloat16, epi, nax);
        out.* = try sc_mod.hostF32(try sc.astype(y, .float32));
    }
    return maxRelDiff(packed_heads[1], packed_heads[0]) <= bar * 5000;
}

// ── indexer ──────────────────────────────────────────────────────────────

/// The packed 4-wide second-order index score with function-constant `IH` and `IHD` (`IH <= 32, IHD <= 128`,
/// 16 KiB static threadgroup memory matching `32 * 128 * 4 B`). Keeps the exact 4-wide serial dot order.
const IDX_PACKED_SECOND4 =
    \\#ifdef SUSHI_METALLIB
    \\constexpr int IH_CAP = 32;
    \\threadgroup float4 qs[1024];
    \\#else
    \\constexpr int IH_CAP = IH;
    \\threadgroup float4 qs[IH * IHD / 4];
    \\#endif
    \\for (uint k = tid; k < uint(IH * IHD / 4); k += tgn) {
    \\  const device float* qp = q + size_t(l) * IH * IHD + 4 * k;
    \\  qs[k] = float4(qp[0], qp[1], qp[2], qp[3]);
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (n >= nb) return;
    \\float dots[IH_CAP];
    \\#pragma clang loop unroll(full)
    \\for (int h = 0; h < IH_CAP; ++h) { if (h >= IH) break; dots[h] = 0.0f; }
;

const IDX_PACKED_DOT4 =
    \\for (int j = 0; j < IHD; j += 4) {
    \\  const float k0 = KEY(j), k1 = KEY(j + 1), k2 = KEY(j + 2), k3 = KEY(j + 3);
    \\  #pragma clang loop unroll(full)
    \\  for (int h = 0; h < IH_CAP; ++h) {
    \\    if (h >= IH) break;
    \\    const float4 qv = qs[(h * IHD + j) / 4];
    \\    dots[h] += qv.x * k0;
    \\    dots[h] += qv.y * k1;
    \\    dots[h] += qv.z * k2;
    \\    dots[h] += qv.w * k3;
    \\  }
    \\}
    \\float s = 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (int h = 0; h < IH_CAP; ++h) { if (h >= IH) break; s += (float(w[l * IH + h]) * wsc[0]) * metal::max(dots[h], 0.0f); }
;

/// The same scores from packed index keys (`codes` `[nb, IHD / 2]`, `scales` `[nb, IHD / G]`, `qat_mod.packFp4`'s
/// form), each key value decoded as `qat_mod.unpackFp4` does, so no unpacked copy of the keys exists.
pub const IDX_SCORE_PACKED_SOURCE: [:0]const u8 = sel.IDX_SCORE_FIRST ++
    \\const int nb = codes_shape[0];
    \\
++ IDX_PACKED_SECOND4 ++
    \\const auto kc = codes + size_t(n) * (IHD / 2);
    \\const auto ks = scales + size_t(n) * (IHD / G);
    \\#define KEY(j) dsv41_fp4_at(kc, ks, j, G, MODE)
    \\
++ IDX_PACKED_DOT4 ++ sel.IDX_SCORE_TAIL;

/// The packed scores of candidate blocks only: score c of row l is key `blocks[l, c / BS] * BS + c % BS` (`blocks`
/// `[L, KB]` int32, ascending, < 0 = none), -inf for no block or a key the query cannot see. A key scores the bits it
/// does in `IDX_SCORE_PACKED_SOURCE`.
pub const IDX_GATHER_SOURCE: [:0]const u8 =
    \\const int n = thread_position_in_grid.x, l = thread_position_in_grid.y;
    \\const int nb = blocks_shape[1] * BS;
    \\// All lanes read the same float4. IHD is a multiple of four.
    \\const device float4* qs = (const device float4*)(q + size_t(l) * IH * IHD);
    \\constexpr int IH_CAP = 32;
    \\if (n >= nb) return;
    \\float dots[IH_CAP];
    \\#pragma clang loop unroll(full)
    \\for (int h = 0; h < IH_CAP; ++h) { if (h >= IH) break; dots[h] = 0.0f; }
    \\const int blk = blocks[l * blocks_shape[1] + n / BS];
    \\const int key = blk * BS + n % BS;
    \\if (blk < 0 || key >= (meta[0] + l + 1) / meta[1] || key >= codes_shape[0]) {
    \\  scores[size_t(l) * nb + n] = -INFINITY;
    \\  return;
    \\}
    \\const auto kc = codes + size_t(key) * (IHD / 2);
    \\const auto ks = scales + size_t(key) * (IHD / G);
    \\#define KEY(j) dsv41_fp4_at(kc, ks, j, G, MODE)
    \\
++ IDX_PACKED_DOT4 ++
    \\scores[size_t(l) * nb + n] = s;
;

/// Key ids of the picks `pos` (`[L, K]` positions into a gathered score row) of `blocks`; ids of no block are past any query.
pub const CAND_KEYS_SOURCE =
    \\const int j = thread_position_in_grid.x, l = thread_position_in_grid.y;
    \\const int k = pos_shape[1];
    \\if (j >= k) return;
    \\const int p = pos[l * k + j];
    \\const int blk = blocks[l * blocks_shape[1] + p / BS];
    \\out[l * k + j] = blk < 0 ? 0x7fffffff : blk * BS + p % BS;
;

pub const IDX_PACKED_HEADER: [:0]const u8 = qat_mod.PACK_HEADER ++
    \\template <typename C, typename S>
    \\inline float dsv41_fp4_at(C codes, S scales, int j, int G, int MODE) {
    \\  const uint byte = uint(codes[j / 2]);
    \\  const uint code = (j & 1) ? byte >> 4 : byte & 15u;
    \\  const float v = E2M1[code & 7u] * scale_of(uint(scales[j / G]), MODE);
    \\  return (code & 8u) ? -v : v;
    \\}
;

var idx_packed_def = Def{ .name = "dsv41_index_scores_fp4", .ins = &.{ "q", "codes", "scales", "w", "meta", "wsc" }, .outs = &.{"scores"}, .source = IDX_SCORE_PACKED_SOURCE, .header = IDX_PACKED_HEADER };
var idx_gather_def = Def{ .name = "dsv41_index_scores_gather", .ins = &.{ "q", "codes", "scales", "w", "meta", "wsc", "blocks" }, .outs = &.{"scores"}, .source = IDX_GATHER_SOURCE, .header = IDX_PACKED_HEADER };
var cand_keys_def = Def{ .name = "dsv41_cand_keys", .ins = &.{ "pos", "blocks" }, .outs = &.{"out"}, .source = CAND_KEYS_SOURCE };

pub const indexKeyTile = sel.indexKeyTile;
pub const indexTileFits = sel.indexTileFits;

/// Scores `[L, nb]` of `q` `[L, IH, IHD]` (f32) against `keys` `[nb, IHD]`, one thread a key: the decode arm.
pub fn indexScores(sc: *Scope, q: A, keys: A, w: A, wscale: f32, p0: usize, ratio: usize) !A {
    return sc.keep(try sel.indexScores(sc.s, q, keys, w, wscale, @intCast(p0), ratio));
}

/// `indexScores` over packed keys (`codes`, `scales`: `packFp4`'s form of `mode` and `group`), the bits of the unpacked
/// keys' scores.
pub fn indexScoresPacked(sc: *Scope, q: A, codes: A, scales: A, w: A, wscale: f32, p0: usize, ratio: usize, mode: qat_mod.Qat, group: usize) !A {
    const L = dim(q, 0);
    const ih = dim(q, 1);
    const ihd = dim(codes, 1) * 2;
    const nb = dim(codes, 0);
    if (ih == 0 or ih > 32 or ihd < 4 or ihd > 128 or ihd % 4 != 0 or group < 2 or group % 2 != 0 or ihd % group != 0) return error.TensorShape;
    const meta = try sc.ints(&.{ ci(p0), ci(ratio) }, &.{2});
    const tg: usize = 256;
    var o: [1]A = undefined;
    try launch(sc, &idx_packed_def, &.{ q, codes, scales, w, meta, try f32Const(sc, &.{wscale}) }, &.{.{ .shape = &.{ ci(L), ci(nb) }, .dt = .float32 }}, .{ (nb + tg - 1) / tg * tg, L, 1 }, .{ tg, 1, 1 }, &.{
        .{ .name = "IH", .v = ci(ih) }, .{ .name = "IHD", .v = ci(ihd) }, .{ .name = "G", .v = ci(group) }, .{ .name = "MODE", .v = qat_mod.packMode(mode) },
    }, &.{}, &o);
    return o[0];
}

/// `indexScoresPacked` over the keys of `blocks` (`[L, KB]` int32 block ids of `bs` keys, ascending, < 0 = none) only:
/// `[L, KB * bs]`, column c the key `blocks[l, c / bs] * bs + c % bs`, each the bits the whole scan gives that key.
pub fn indexScoresGather(sc: *Scope, q: A, codes: A, scales: A, w: A, wscale: f32, p0: usize, ratio: usize, mode: qat_mod.Qat, group: usize, blocks: A, bs: usize) !A {
    const L = dim(q, 0);
    const ih = dim(q, 1);
    const ihd = dim(codes, 1) * 2;
    if (ih == 0 or ih > 32 or ihd < 4 or ihd > 128 or ihd % 4 != 0 or group < 2 or group % 2 != 0 or ihd % group != 0 or bs == 0) return error.TensorShape;
    const nc = dim(blocks, 1) * bs;
    const meta = try sc.ints(&.{ ci(p0), ci(ratio) }, &.{2});
    const tg: usize = 256;
    var o: [1]A = undefined;
    try launch(sc, &idx_gather_def, &.{ q, codes, scales, w, meta, try f32Const(sc, &.{wscale}), blocks }, &.{.{ .shape = &.{ ci(L), ci(nc) }, .dt = .float32 }}, .{ (nc + tg - 1) / tg * tg, L, 1 }, .{ tg, 1, 1 }, &.{
        .{ .name = "IH", .v = ci(ih) }, .{ .name = "IHD", .v = ci(ihd) }, .{ .name = "G", .v = ci(group) }, .{ .name = "MODE", .v = qat_mod.packMode(mode) }, .{ .name = "BS", .v = ci(bs) },
    }, &.{}, &o);
    return o[0];
}

/// The key ids of `pos` (`[L, K]` int32 columns of `indexScoresGather`'s scores): a block id of none maps to past any query.
pub fn candidateKeys(sc: *Scope, pos: A, blocks: A, bs: usize) !A {
    var o: [1]A = undefined;
    try launch(sc, &cand_keys_def, &.{ pos, blocks }, &.{.{ .shape = mlx.getShape(pos), .dt = .int32 }}, .{ (dim(pos, 1) + 255) / 256 * 256, dim(pos, 0), 1 }, .{ 256, 1, 1 }, &.{.{ .name = "BS", .v = ci(bs) }}, &.{}, &o);
    return o[0];
}

/// The packed scan's `q` for the matrix units: per (row, head) the values are n * 2^(e - e0) with n an integer of at most
/// 16 (FP4 q: at most 12), e the exponent of the group of 32 channels and e0 the head's largest, written as half in the
/// order the key fragments pair them (`dsv41_index_scores_nax`); `pq` is 2^e0. `sqr[l]` is the widest spread of e across
/// a head's groups, or 1000 when a group is not of that form (no FP4 grid, a range the products cannot hold) or a head
/// weight is out of the range its products stay normal in: such a row scores on the scalar loop.
pub const IDX_NAX_PREP_SOURCE =
    \\const int l = threadgroup_position_in_grid.x;
    \\const uint t = thread_index_in_threadgroup;
    \\const int h = int(t) / 4, g = int(t) % 4;
    \\threadgroup int spread[4];
    \\const auto qp = q + (size_t(l) * 32 + h) * 128 + g * 32;
    \\float amax = 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (int j = 0; j < 32; j += 4) {
    \\  const float4 v = metal::abs(*(const device float4*)(qp + j));
    \\  for (int i = 0; i < 4; ++i) amax = metal::max(amax, v[i]);
    \\}
    \\int flag = (amax >= 0.0f && !metal::isinf(amax)) ? 0 : 1;
    \\const uint eb = (as_type<uint>(amax) >> 23) & 255u;
    \\const int ex = amax > 0.0f ? int(eb) - 127 : 0;
    \\const int eq = ex - 3;
    \\if (amax > 0.0f && (eb == 0u || eb == 255u || eq < -40 || eq > 40)) flag = 1;
    \\const float up = as_type<float>(uint(metal::clamp(130 - ex, 1, 254)) << 23);
    \\for (int j = 0; j < 32; ++j) {
    \\  const float v = qp[j] * up;
    \\  if (!(v == metal::rint(v)) || metal::abs(v) > 16.0f) flag = 1;
    \\}
    \\if (t < 32) {
    \\  const float aw = metal::abs(float(w[size_t(l) * 32 + t]) * wsc[0]);
    \\  flag |= (aw != 0.0f && !(aw >= as_type<float>(67u << 23) && aw <= as_type<float>(187u << 23))) ? 1 : 0;
    \\}
    \\// Four adjacent lanes cover one head. Ignore zero groups in both extrema.
    \\int mx = amax > 0.0f ? eq : -1000;
    \\int mn = amax > 0.0f ? eq : 1000;
    \\for (ushort mask = 1; mask <= 2; mask <<= 1) {
    \\  mx = metal::max(mx, metal::simd_shuffle_xor(mx, mask));
    \\  mn = metal::min(mn, metal::simd_shuffle_xor(mn, mask));
    \\}
    \\const int e0 = mx < mn ? 0 : mx;
    \\const float fold = amax > 0.0f ? as_type<float>(uint(metal::clamp(127 + eq - e0, 1, 254)) << 23) : 0.0f;
    \\for (int j = 0; j < 32; ++j)
    \\  qa[((size_t(l) * 32 + h) * 4 + g) * 32 + (j >> 2) + 8 * (j & 3)] = half(qp[j] * up * fold);
    \\if (g == 0) {
    \\  pq[size_t(l) * 32 + h] = as_type<float>(uint(e0 + 127) << 23);
    \\}
    \\const int worst = metal::simd_max(flag ? 1000 : (mx < mn ? 0 : mx - mn));
    \\if ((t & 31) == 0) spread[t >> 5] = worst;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (t == 0) sqr[l] = metal::max(metal::max(spread[0], spread[1]), metal::max(spread[2], spread[3]));
;

/// `dsv41_index_scores_fp4`'s loop for one key of one row, `q` read in place: the keys the matrix form cannot hold,
/// plus register-only branchless doubled E2M1 decode (`0,1,2,3,4,6,8,12` as `half4`, zero TG LUT / bank conflicts).
pub const IDX_NAX_HEADER = IDX_PACKED_HEADER ++
    \\inline uint dsv41_load_u32(const device uchar* p) { return *(const device uint*)p; }
    \\inline uint dsv41_load_u32(const constant uchar* p) { return *(const constant uint*)p; }
    \\inline ushort dsv41_load_u16(const device uchar* p) { return *(const device ushort*)p; }
    \\inline ushort dsv41_load_u16(const constant uchar* p) { return *(const constant ushort*)p; }
    \\inline half4 dsv41_e2m1x2_half4(ushort p) {
    \\  const ushort4 nib = ushort4(p, p >> 4, p >> 8, p >> 12);
    \\  const ushort4 mag = nib & ushort4(7u);
    \\  const ushort4 lo = metal::select(ushort4(0x3c00u) + (mag << ushort4(9u)), mag * ushort4(0x3c00u), mag < ushort4(2u));
    \\  return as_type<half4>(lo | ((nib & ushort4(8u)) << ushort4(12u)));
    \\}
    \\template <typename Q, typename C, typename S, typename W, typename WS>
    \\inline float dsv41_idx_scalar(Q qf, C codes, S scales, W w, WS wsc, int l, int key) {
    \\  const auto qr = qf + size_t(l) * 32 * 128;
    \\  const auto kc = codes + size_t(key) * 64;
    \\  const auto ks = scales + size_t(key) * 4;
    \\  float dots[32];
    \\  for (int h = 0; h < 32; ++h) dots[h] = 0.0f;
    \\  for (int j = 0; j < 128; j += 4) {
    \\    const float k0 = dsv41_fp4_at(kc, ks, j, 32, 1), k1 = dsv41_fp4_at(kc, ks, j + 1, 32, 1), k2 = dsv41_fp4_at(kc, ks, j + 2, 32, 1), k3 = dsv41_fp4_at(kc, ks, j + 3, 32, 1);
    \\    for (int h = 0; h < 32; ++h) {
    \\      const auto qp = qr + h * 128 + j;
    \\      const float4 qv = float4(qp[0], qp[1], qp[2], qp[3]);
    \\      dots[h] += qv.x * k0;
    \\      dots[h] += qv.y * k1;
    \\      dots[h] += qv.z * k2;
    \\      dots[h] += qv.w * k3;
    \\    }
    \\  }
    \\  float s = 0.0f;
    \\  for (int h = 0; h < 32; ++h) s += (float(w[l * 32 + h]) * wsc[0]) * metal::max(dots[h], 0.0f);
    \\  return s;
    \\}
    \\
;

/// The packed scan on the matrix units, byte-identical to `dsv41_index_scores_fp4`. q and a key are, per group of 32
/// channels, an integer n (|n| <= 16 for q, <= 12 for keys: the doubled E2M1 code) times a power of two. Scaling each
/// group to its head's (q) or key's (key) largest, a head's dot is the sum of 128 products n * n' * 2^-d of integers
/// and a shift d of at most `sq` + the key's span: exact in half operands with f32 accumulation (products of at most
/// 9 bits, 128 of them, in units of 2^-9: at most 128 * 192 * 2^9 < 2^24) whatever the order of summing, so it is the
/// scalar loop's dot, and 2^(e0 + ek0) times it is exact too. The head sum then runs in the scalar kernel's order, on
/// the same products: a power of two moved from the dot to the head's weight leaves each product's value alone.
/// A key outside the span of 9 (or a scale byte out of range) takes the scalar loop.
///
/// A simdgroup holds one row's q fragments (heads 0-15 and 16-31, 4 groups of 32 channels, K ordered so a lane's four
/// K are four adjacent channels) and scores 32 keys a step as two 16-key units: the lane decodes its B fragment straight
/// from the codes. RB rows a threadgroup, SPR simdgroups a row, each taking 32-key steps SPR apart, IT steps a group.
/// The result for a column n is `-inf` past what its row sees. GATHER: columns are the keys of `blocks` (BS a block).
const IDX_NAX_COMMON =
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const ushort lane = thread_index_in_simdgroup;
    \\const int l0 = threadgroup_position_in_grid.y * RB;
    \\const int L = qf_shape[0];
    \\#ifdef SUSHI_METALLIB
    \\constexpr int NSG_CAP = 6;
    \\#else
    \\constexpr int NSG_CAP = RB * SPR;
    \\#endif
    \\threadgroup float scr[NSG_CAP * 256];
    \\const int rs = int(sg) / SPR, ks = int(sg) % SPR, l = l0 + rs;
    \\if (l >= L) return;
    \\const short r0 = sushi_nax_r(lane, 0), cb = sushi_nax_c(lane, 0);
    \\half a[4][2][16];
    \\#pragma clang loop unroll(full)
    \\for (int g = 0; g < 4; ++g)
    \\  #pragma clang loop unroll(full)
    \\  for (int hh = 0; hh < 2; ++hh) {
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 16; i += 4) {
    \\      const auto src = qa + ((size_t(l) * 32 + hh * 16 + sushi_nax_r(lane, i % 8)) * 4 + g) * 32 + (i / 8) * 16 + cb;
    \\      const half4 v = *(const device half4*)src;
    \\      for (int j = 0; j < 4; ++j) a[g][hh][i + j] = v[j];
    \\    }
    \\  }
    \\#ifdef SUSHI_METALLIB
    \\const float weight = (sushi_fc_ld(w, size_t(l) * 32 + lane, W_DT) * wsc[0]) * pq[size_t(l) * 32 + lane];
    \\#else
    \\const float weight = (float(w[size_t(l) * 32 + lane]) * wsc[0]) * pq[size_t(l) * 32 + lane];
    \\#endif
    \\const int sq = sqr[l];
    \\const int seen = (meta[0] + l + 1) / meta[1];
    \\const int it_n = meta[2];
    \\threadgroup float* sc = scr + sg * 256;
    \\const int tile0 = threadgroup_position_in_grid.x * (SPR * it_n * 32);
    \\for (int it = 0; it < it_n; ++it) {
    \\  const int n0 = tile0 + (it * SPR + ks) * 32;
    \\  if (n0 >= NC) break;
    \\  const int n = n0 + int(lane);
    \\  int mykey;
    \\  bool myvis;
    \\  COLUMN(n, myvis, mykey)
    \\  if (!simd_any(myvis)) {
    \\    if (n < NC) scores[size_t(l) * NC + n] = -INFINITY;
    \\    continue;
    \\  }
    \\  const uint sc_word = dsv41_load_u32(scales + size_t(mykey) * 4);
    \\  const uint bg0 = sc_word & 255u, bg1 = (sc_word >> 8) & 255u, bg2 = (sc_word >> 16) & 255u, bg3 = sc_word >> 24;
    \\  const uint bmin = metal::min(metal::min(bg0, bg1), metal::min(bg2, bg3));
    \\  const uint bmax = metal::max(metal::max(bg0, bg1), metal::max(bg2, bg3));
    \\  const bool slow = sq + int(bmax - bmin) > 9 || bmin < 88u || bmax > 168u;
    \\  const float kscale = as_type<float>((bmax - 1u) << 23);
    \\  const uint ps0 = ((15u - metal::min(bmax - bg0, 14u)) << 10) | ((15u - metal::min(bmax - bg1, 14u)) << 26);
    \\  const uint ps1 = ((15u - metal::min(bmax - bg2, 14u)) << 10) | ((15u - metal::min(bmax - bg3, 14u)) << 26);
    \\  float4 dots[2][4];
    \\  #pragma clang loop unroll(full)
    \\  for (int u = 0; u < 2; ++u) {
    \\    int key[4];
    \\    float kj[4];
    \\    half sv[4][4];
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < 4; ++j) {
    \\      const ushort col = ushort(16 * u + cb + j);
    \\      key[j] = metal::simd_shuffle(mykey, col);
    \\      kj[j] = metal::simd_shuffle(kscale, col);
    \\      const uint s0 = metal::simd_shuffle(ps0, col), s1 = metal::simd_shuffle(ps1, col);
    \\      sv[j][0] = as_type<half>(ushort(s0 & 0xffffu));
    \\      sv[j][1] = as_type<half>(ushort(s0 >> 16));
    \\      sv[j][2] = as_type<half>(ushort(s1 & 0xffffu));
    \\      sv[j][3] = as_type<half>(ushort(s1 >> 16));
    \\    }
    \\    half b[4][16];
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < 4; ++j) {
    \\      const auto base_c = codes + size_t(key[j]) * 64 + 2 * r0;
    \\      #pragma clang loop unroll(full)
    \\      for (int g = 0; g < 4; ++g) {
    \\        const ushort pk = dsv41_load_u16(base_c + g * 16);
    \\        const half4 hv = dsv41_e2m1x2_half4(pk) * sv[j][g];
    \\        b[g][j] = hv.x;
    \\        b[g][j + 4] = hv.y;
    \\        b[g][j + 8] = hv.z;
    \\        b[g][j + 12] = hv.w;
    \\      }
    \\    }
    \\    float c[2][8];
    \\    #pragma clang loop unroll(full)
    \\    for (int hh = 0; hh < 2; ++hh) {
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < 8; ++i) c[hh][i] = 0.0f;
    \\      #pragma clang loop unroll(full)
    \\      for (int g = 0; g < 4; ++g) sushi_nax_mma<16, 32>(c[hh], a[g][hh], b[g]);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int rr = 0; rr < 4; ++rr)
    \\      dots[u][rr] = float4(
    \\        metal::max(c[rr >> 1][(rr & 1) * 4] * kj[0], 0.0f), metal::max(c[rr >> 1][(rr & 1) * 4 + 1] * kj[1], 0.0f),
    \\        metal::max(c[rr >> 1][(rr & 1) * 4 + 2] * kj[2], 0.0f), metal::max(c[rr >> 1][(rr & 1) * 4 + 3] * kj[3], 0.0f));
    \\  }
    \\  // Transpose eight heads at a time, keeping the scalar head order.
    \\  // cb occupies bits 2 and 3. XOR the head into bits 0, 1 and 4
    \\  // so both scalar stores and ordered head reads cover all 32 banks.
    \\  float s = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int rr = 0; rr < 4; ++rr) {
    \\    #pragma clang loop unroll(full)
    \\    for (int u = 0; u < 2; ++u) {
    \\      #pragma clang loop unroll(full)
    \\      for (int j = 0; j < 4; ++j)
    \\        sc[r0 * 32 + ((u * 16 + cb + j) ^ ((r0 & 3) | ((r0 & 4) << 2)))] = dots[u][rr][j];
    \\    }
    \\    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    #pragma clang loop unroll(full)
    \\    for (int h = 0; h < 8; ++h)
    \\      s += metal::simd_shuffle(weight, ushort(rr * 8 + h)) * sc[h * 32 + (lane ^ ((h & 3) | ((h & 4) << 2)))];
    \\    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  }
    \\  float res = -INFINITY;
    \\#ifdef SUSHI_METALLIB
    \\  if (myvis) res = slow ? dsv41_idx_scalar_fc(qf, codes, scales, w, wsc, l, mykey, W_DT) : s;
    \\#else
    \\  if (myvis) res = slow ? dsv41_idx_scalar(qf, codes, scales, w, wsc, l, mykey) : s;
    \\#endif
    \\  if (n < NC) scores[size_t(l) * NC + n] = res;
    \\}
;

pub const IDX_NAX_SOURCE: [:0]const u8 =
    \\const int NC = codes_shape[0];
    \\#define COLUMN(n, vis, key) { vis = (n) < NC && (n) < seen; key = metal::min((n), NC - 1); }
    \\
++ IDX_NAX_COMMON;

pub const IDX_NAX_GATHER_SOURCE: [:0]const u8 =
    \\const int NC = blocks_shape[1] * BS;
    \\#define COLUMN(n, vis, key) { const int blk = (n) < NC ? blocks[size_t(l) * blocks_shape[1] + (n) / BS] : -1; const int raw_k = blk >= 0 ? blk * BS + (n) % BS : 0; vis = blk >= 0 && raw_k < seen && raw_k < codes_shape[0]; key = vis ? raw_k : 0; }
    \\
++ IDX_NAX_COMMON;

/// Bit-exact `simdgroup_matrix<half, 8, 8>` dyadic integer-mantissa indexer for non-NAX Apple GPUs (`G16S` M4):
/// uses the exact `qa`/`pq`/`sqr` layout of `dsv41_index_qprep`, producing 0-ULP identical float32 bits to
/// `dsv41_index_scores_fp4` and `dsv41_index_scores_nax` (verified by `indexNaxTrials` at model load).
const IDX_SMAT_COMMON =
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const ushort lane = thread_index_in_simdgroup;
    \\const int l0 = threadgroup_position_in_grid.y * RB;
    \\const int L = qf_shape[0];
    \\#ifdef SUSHI_METALLIB
    \\constexpr int NSG_CAP = 6;
    \\#else
    \\constexpr int NSG_CAP = RB * SPR;
    \\#endif
    \\threadgroup float scr[NSG_CAP * 256];
    \\const int rs = int(sg) / SPR, ks = int(sg) % SPR, l = l0 + rs;
    \\if (l >= L) return;
    \\const short qid = short(lane >> 2);
    \\const short fm = (qid & 4) + ((short(lane) >> 1) & 3);
    \\const short fn = (qid & 2) * 2 + (short(lane) & 1) * 2;
    \\#ifdef SUSHI_METALLIB
    \\const float weight = (sushi_fc_ld(w, size_t(l) * 32 + lane, W_DT) * wsc[0]) * pq[size_t(l) * 32 + lane];
    \\#else
    \\const float weight = (float(w[size_t(l) * 32 + lane]) * wsc[0]) * pq[size_t(l) * 32 + lane];
    \\#endif
    \\const int sq = sqr[l];
    \\const int seen = (meta[0] + l + 1) / meta[1];
    \\const int it_n = meta[2];
    \\threadgroup float* sc = scr + sg * 256;
    \\const int tile0 = threadgroup_position_in_grid.x * (SPR * it_n * 32);
    \\for (int it = 0; it < it_n; ++it) {
    \\  const int n0 = tile0 + (it * SPR + ks) * 32;
    \\  if (n0 >= NC) break;
    \\  const int n = n0 + int(lane);
    \\  int mykey;
    \\  bool myvis;
    \\  COLUMN(n, myvis, mykey)
    \\  if (!metal::simd_any(myvis)) {
    \\    if (n < NC) scores[size_t(l) * NC + n] = -INFINITY;
    \\    continue;
    \\  }
    \\  const uint sc_word = dsv41_load_u32(scales + size_t(mykey) * 4);
    \\  const uint bg0 = sc_word & 255u, bg1 = (sc_word >> 8) & 255u, bg2 = (sc_word >> 16) & 255u, bg3 = sc_word >> 24;
    \\  const uint bmin = metal::min(metal::min(bg0, bg1), metal::min(bg2, bg3));
    \\  const uint bmax = metal::max(metal::max(bg0, bg1), metal::max(bg2, bg3));
    \\  const bool slow = sq + int(bmax - bmin) > 9 || bmin < 88u || bmax > 168u;
    \\  const float kscale = as_type<float>((bmax - 1u) << 23);
    \\  const uint ps0 = ((15u - metal::min(bmax - bg0, 14u)) << 10) | ((15u - metal::min(bmax - bg1, 14u)) << 26);
    \\  const uint ps1 = ((15u - metal::min(bmax - bg2, 14u)) << 10) | ((15u - metal::min(bmax - bg3, 14u)) << 26);
    \\  float2 dots[2][4][2];
    \\  #pragma clang loop unroll(full)
    \\  for (int u = 0; u < 2; ++u) {
    \\    int key_p[2][2];
    \\    float kj_p[2][2];
    \\    half sv_p[2][2][4];
    \\    #pragma clang loop unroll(full)
    \\    for (int kb = 0; kb < 2; ++kb) {
    \\      #pragma clang loop unroll(full)
    \\      for (int d = 0; d < 2; ++d) {
    \\        const ushort col = ushort(16 * u + 8 * kb + fn + d);
    \\        key_p[kb][d] = metal::simd_shuffle(mykey, col);
    \\        kj_p[kb][d] = metal::simd_shuffle(kscale, col);
    \\        const uint s0 = metal::simd_shuffle(ps0, col), s1 = metal::simd_shuffle(ps1, col);
    \\        sv_p[kb][d][0] = as_type<half>(ushort(s0 & 0xffffu));
    \\        sv_p[kb][d][1] = as_type<half>(ushort(s0 >> 16));
    \\        sv_p[kb][d][2] = as_type<half>(ushort(s1 & 0xffffu));
    \\        sv_p[kb][d][3] = as_type<half>(ushort(s1 >> 16));
    \\      }
    \\    }
    \\    metal::simdgroup_matrix<float, 8, 8> c[4][2];
    \\    #pragma clang loop unroll(full)
    \\    for (int hb = 0; hb < 4; ++hb)
    \\      #pragma clang loop unroll(full)
    \\      for (int kb = 0; kb < 2; ++kb)
    \\        c[hb][kb] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    #pragma clang loop unroll(full)
    \\    for (int g = 0; g < 4; ++g) {
    \\      metal::simdgroup_matrix<half, 8, 8> b[2][4];
    \\      #pragma clang loop unroll(full)
    \\      for (int kb = 0; kb < 2; ++kb) {
    \\        const ushort pk0 = dsv41_load_u16(codes + size_t(key_p[kb][0]) * 64 + g * 16 + 2 * fm);
    \\        const ushort pk1 = dsv41_load_u16(codes + size_t(key_p[kb][1]) * 64 + g * 16 + 2 * fm);
    \\        const half4 hv0 = dsv41_e2m1x2_half4(pk0) * sv_p[kb][0][g];
    \\        const half4 hv1 = dsv41_e2m1x2_half4(pk1) * sv_p[kb][1][g];
    \\        b[kb][0].thread_elements()[0] = hv0.x; b[kb][0].thread_elements()[1] = hv1.x;
    \\        b[kb][1].thread_elements()[0] = hv0.y; b[kb][1].thread_elements()[1] = hv1.y;
    \\        b[kb][2].thread_elements()[0] = hv0.z; b[kb][2].thread_elements()[1] = hv1.z;
    \\        b[kb][3].thread_elements()[0] = hv0.w; b[kb][3].thread_elements()[1] = hv1.w;
    \\      }
    \\      #pragma clang loop unroll(full)
    \\      for (int hb = 0; hb < 4; ++hb) {
    \\        const device half* qbase = qa + ((size_t(l) * 32 + hb * 8 + fm) * 4 + g) * 32 + fn;
    \\        #pragma clang loop unroll(full)
    \\        for (int kt = 0; kt < 4; ++kt) {
    \\          const half2 qpair = *(const device half2*)(qbase + kt * 8);
    \\          metal::simdgroup_matrix<half, 8, 8> a_mat;
    \\          a_mat.thread_elements()[0] = qpair.x;
    \\          a_mat.thread_elements()[1] = qpair.y;
    \\          metal::simdgroup_multiply_accumulate(c[hb][0], a_mat, b[0][kt], c[hb][0]);
    \\          metal::simdgroup_multiply_accumulate(c[hb][1], a_mat, b[1][kt], c[hb][1]);
    \\        }
    \\      }
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int hb = 0; hb < 4; ++hb)
    \\      #pragma clang loop unroll(full)
    \\      for (int kb = 0; kb < 2; ++kb) {
    \\        const auto e = c[hb][kb].thread_elements();
    \\        dots[u][hb][kb] = float2(metal::max(e[0] * kj_p[kb][0], 0.0f), metal::max(e[1] * kj_p[kb][1], 0.0f));
    \\      }
    \\  }
    \\  float s = 0.0f;
    \\  const int swz_fm = (fm & 3) | ((fm & 4) << 2);
    \\  #pragma clang loop unroll(full)
    \\  for (int hb = 0; hb < 4; ++hb) {
    \\    #pragma clang loop unroll(full)
    \\    for (int u = 0; u < 2; ++u)
    \\      #pragma clang loop unroll(full)
    \\      for (int kb = 0; kb < 2; ++kb) {
    \\        const int col0 = u * 16 + kb * 8 + fn;
    \\        sc[fm * 32 + (col0 ^ swz_fm)] = dots[u][hb][kb].x;
    \\        sc[fm * 32 + ((col0 + 1) ^ swz_fm)] = dots[u][hb][kb].y;
    \\      }
    \\    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    #pragma clang loop unroll(full)
    \\    for (int h = 0; h < 8; ++h)
    \\      s += metal::simd_shuffle(weight, ushort(hb * 8 + h)) * sc[h * 32 + (int(lane) ^ ((h & 3) | ((h & 4) << 2)))];
    \\    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  }
    \\  float res = -INFINITY;
    \\#ifdef SUSHI_METALLIB
    \\  if (myvis) res = slow ? dsv41_idx_scalar_fc(qf, codes, scales, w, wsc, l, mykey, W_DT) : s;
    \\#else
    \\  if (myvis) res = slow ? dsv41_idx_scalar(qf, codes, scales, w, wsc, l, mykey) : s;
    \\#endif
    \\  if (n < NC) scores[size_t(l) * NC + n] = res;
    \\}
;

pub const IDX_SMAT_SOURCE: [:0]const u8 =
    \\const int NC = codes_shape[0];
    \\#define COLUMN(n, vis, key) { vis = (n) < NC && (n) < seen; key = metal::min((n), NC - 1); }
    \\
++ IDX_SMAT_COMMON;

pub const IDX_SMAT_GATHER_SOURCE: [:0]const u8 =
    \\const int NC = blocks_shape[1] * BS;
    \\#define COLUMN(n, vis, key) { const int blk = (n) < NC ? blocks[size_t(l) * blocks_shape[1] + (n) / BS] : -1; const int raw_k = blk >= 0 ? blk * BS + (n) % BS : 0; vis = blk >= 0 && raw_k < seen && raw_k < codes_shape[0]; key = vis ? raw_k : 0; }
    \\
++ IDX_SMAT_COMMON;

pub const IDX_SMAT_HEADER: [:0]const u8 = VEC_LOAD_HEADER ++ "\n" ++ IDX_NAX_HEADER;

var idx_nax_prep_def = Def{ .name = "dsv41_index_qprep", .ins = &.{ "q", "w", "wsc" }, .outs = &.{ "qa", "pq", "sqr" }, .source = IDX_NAX_PREP_SOURCE };
var idx_nax_def = Def{ .name = "dsv41_index_scores_nax", .ins = &.{ "qa", "pq", "sqr", "qf", "codes", "scales", "w", "meta", "wsc" }, .outs = &.{"scores"}, .source = IDX_NAX_SOURCE, .header = ATTN_NAX_HEADER ++ IDX_NAX_HEADER };
var idx_nax_gather_def = Def{ .name = "dsv41_index_scores_nax_gather", .ins = &.{ "qa", "pq", "sqr", "qf", "codes", "scales", "w", "meta", "wsc", "blocks" }, .outs = &.{"scores"}, .source = IDX_NAX_GATHER_SOURCE, .header = ATTN_NAX_HEADER ++ IDX_NAX_HEADER };
var idx_smat_def = Def{ .name = "dsv41_index_scores_smat", .ins = &.{ "qa", "pq", "sqr", "qf", "codes", "scales", "w", "meta", "wsc" }, .outs = &.{"scores"}, .source = IDX_SMAT_SOURCE, .header = IDX_SMAT_HEADER };
var idx_smat_gather_def = Def{ .name = "dsv41_index_scores_smat_gather", .ins = &.{ "qa", "pq", "sqr", "qf", "codes", "scales", "w", "meta", "wsc", "blocks" }, .outs = &.{"scores"}, .source = IDX_SMAT_GATHER_SOURCE, .header = IDX_SMAT_HEADER };

pub var index_smat_override: ?bool = null;
var index_smat_cache: std.atomic.Value(u8) = .init(0);

/// Opt-in bit-exact `simdgroup_matrix` indexer on non-NAX GPUs (`SUSHI_DSV41_INDEX_SMAT=1` enables; default off).
pub fn indexSmatOn() bool {
    if (index_smat_override) |v| return v;
    const cached = index_smat_cache.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = blk: {
        const raw = std.c.getenv("SUSHI_DSV41_INDEX_SMAT") orelse break :blk false;
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "true");
    };
    index_smat_cache.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Whether `indexScoresPackedNax` and `indexScoresGatherNax` serve these packed keys: the release's 32 heads of 128
/// channels, UE8M0 scales over groups of 32, and either the NAX matrix units or `simdgroup_matrix<half, 8, 8>`.
pub fn indexNaxFits(mode: qat_mod.Qat, group: usize, ih: usize, ihd: usize) bool {
    return mode == .fp4_ue8m0 and group == 32 and ih == 32 and ihd == 128 and (nax_gate.verifyQmmNaxAvailable() or indexSmatOn());
}

const NaxTiling = struct { rb: usize, spr: usize };

/// Rows and simdgroups a threadgroup takes for `rows` query rows: every simdgroup scores one row, and a lone row is
/// shared among several.
fn naxTiling(rows: usize) NaxTiling {
    return switch (rows) {
        1 => .{ .rb = 1, .spr = 6 },
        2 => .{ .rb = 2, .spr = 3 },
        3, 5, 6 => .{ .rb = 3, .spr = 2 },
        else => .{ .rb = @min(rows, 4), .spr = 1 },
    };
}

const nax_steps = 8;

fn naxScores(sc: *Scope, def: *Def, q: A, codes: A, scales: A, w: A, wscale: f32, p0: usize, ratio: usize, blocks: ?A, bs: usize) !A {
    const L = dim(q, 0);
    const nc = if (blocks) |b| dim(b, 1) * bs else dim(codes, 0);
    var prep: [3]A = undefined;
    const wsc = try f32Const(sc, &.{wscale});
    try launch(sc, &idx_nax_prep_def, &.{ q, w, wsc }, &.{
        .{ .shape = &.{ ci(L), 32, 4, 32 }, .dt = .float16 }, .{ .shape = &.{ ci(L), 32 }, .dt = .float32 }, .{ .shape = &.{ci(L)}, .dt = .int32 },
    }, .{ L * 128, 1, 1 }, .{ 128, 1, 1 }, &.{}, &.{}, &prep);
    const t = naxTiling(L);
    const nsg = t.rb * t.spr;
    if (t.rb == 0 or t.rb > 4 or t.spr == 0 or nsg > 6 or (blocks != null and bs == 0)) return error.TensorShape;
    const row_blocks = (L + t.rb - 1) / t.rb;
    // Scale `it` down at shorter contexts so the grid keeps all GPU cores busy (passed via `meta[2]` so one PSO serves all contexts).
    const it: usize = blk: {
        var step: usize = nax_steps;
        while (step > 1) {
            const nt = (nc + t.spr * step * 32 - 1) / (t.spr * step * 32);
            if (nt * row_blocks >= 128) break;
            step /= 2;
        }
        break :blk step;
    };
    const meta = try sc.ints(&.{ ci(p0), ci(ratio), ci(it) }, &.{3});
    const tiles = (nc + t.spr * it * 32 - 1) / (t.spr * it * 32);
    var o: [1]A = undefined;
    const fixed = [_]A{ prep[0], prep[1], prep[2], q, codes, scales, w, meta, wsc };
    const ins: []const A = if (blocks) |b| &(fixed ++ [_]A{b}) else &fixed;
    try launch(sc, def, ins, &.{.{ .shape = &.{ ci(L), ci(nc) }, .dt = .float32 }}, .{ tiles * nsg * 32, row_blocks, 1 }, .{ nsg * 32, 1, 1 }, &.{
        .{ .name = "RB", .v = ci(t.rb) }, .{ .name = "SPR", .v = ci(t.spr) }, .{ .name = "BS", .v = ci(bs) },
    }, &.{}, &o);
    return o[0];
}

/// `indexScoresPacked` on the matrix units, the same bits; `indexNaxFits` must hold and `q` be f32 `[L, 32, 128]`.
pub fn indexScoresPackedNax(sc: *Scope, q: A, codes: A, scales: A, w: A, wscale: f32, p0: usize, ratio: usize, mode: qat_mod.Qat, group: usize) !A {
    std.debug.assert(indexNaxFits(mode, group, dim(q, 1), dim(q, 2)));
    const def: *Def = if (nax_gate.verifyQmmNaxAvailable()) &idx_nax_def else &idx_smat_def;
    return naxScores(sc, def, q, codes, scales, w, wscale, p0, ratio, null, 0);
}

/// `indexScoresGather` on the matrix units, the same bits.
pub fn indexScoresGatherNax(sc: *Scope, q: A, codes: A, scales: A, w: A, wscale: f32, p0: usize, ratio: usize, mode: qat_mod.Qat, group: usize, blocks: A, bs: usize) !A {
    std.debug.assert(indexNaxFits(mode, group, dim(q, 1), dim(q, 2)));
    const def: *Def = if (nax_gate.verifyQmmNaxAvailable()) &idx_nax_gather_def else &idx_smat_gather_def;
    return naxScores(sc, def, q, codes, scales, w, wscale, p0, ratio, blocks, bs);
}

/// Direct-FP4 wide NAX prefill indexer (`IH = 32, IHD = 128, fp4_ue8m0 G = 32`):
/// `8` SGs (`256` threads), `RB = 24` query rows per TG (`3` rows/SG = `192 KiB` Q, matching L1 size), double-buffered
/// `32`-key row-major TG tile (`kt[2][32 * 128]` = `16 KiB`, `1` barrier per 32 keys, prefetch overlapped),
/// running hardware `matmul2d(32, 32, 128)` directly from L1 `q` (`bfloat16`) and TG `kt`.
pub const IDX_NAX_WIDE_SOURCE: [:0]const u8 =
    \\using B4 = metal::vec<bfloat, 4>;
    \\constexpr int KN = 32, KSTR = 128, R_PER_SG = 3, RB = 8 * R_PER_SG;
    \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
    \\const ushort lane = thread_index_in_simdgroup;
    \\const int L = q_shape[0], nb = codes_shape[0];
    \\const int l0 = int(threadgroup_position_in_grid.y) * RB;
    \\const int l_max = metal::min(l0 + RB - 1, L - 1);
    \\const int it_n = meta[3];
    \\const int tile0 = int(threadgroup_position_in_grid.x) * (it_n * KN);
    \\const int max_seen = (meta[0] + l_max + 1) / meta[1] - meta[2];
    \\if (tile0 >= max_seen) {
    \\  const int end = metal::min(nb, tile0 + it_n * KN);
    \\  for (int rr = l0; rr <= l_max; ++rr)
    \\    for (int n = tile0 + int(tid); n < end; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
    \\  return;
    \\}
    \\const short fm = sushi_nax_r(lane, 0), fn = sushi_nax_c(lane, 0);
    \\const float sc = wsc[0];
    \\int lr[R_PER_SG], seen[R_PER_SG];
    \\float w0[R_PER_SG], w1[R_PER_SG], w2[R_PER_SG], w3[R_PER_SG];
    \\#pragma clang loop unroll(full)
    \\for (int rr = 0; rr < R_PER_SG; ++rr) {
    \\  lr[rr] = l0 + int(sg) + rr * 8;
    \\  if (lr[rr] < L) {
    \\    seen[rr] = (meta[0] + lr[rr] + 1) / meta[1] - meta[2];
    \\    const size_t wb = size_t(lr[rr]) * 32;
    \\    w0[rr] = float(w[wb + fm]) * sc;
    \\    w1[rr] = float(w[wb + fm + 8]) * sc;
    \\    w2[rr] = float(w[wb + fm + 16]) * sc;
    \\    w3[rr] = float(w[wb + fm + 24]) * sc;
    \\  } else {
    \\    seen[rr] = 0;
    \\    w0[rr] = 0.0f; w1[rr] = 0.0f; w2[rr] = 0.0f; w3[rr] = 0.0f;
    \\  }
    \\}
    \\constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    \\mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    \\alignas(16) threadgroup bfloat kt[2][KN * KSTR];
    \\const int k_local = int(tid) >> 3;
    \\const int c_sub = int(tid) & 7;
    \\const int g_sc = c_sub >> 1;
    \\auto load_raw = [&](int n0, thread uint& pk0, thread uint& pk1, thread uint& sb) {
    \\  const int kn = n0 + k_local;
    \\  if (kn < nb) {
    \\    const auto cp = codes + size_t(kn) * 64 + c_sub * 8;
    \\    pk0 = dsv41_ld_u32(cp);
    \\    pk1 = dsv41_ld_u32(cp + 4);
    \\    sb = uint(scales[size_t(kn) * 4 + g_sc]);
    \\  } else {
    \\    pk0 = 0u; pk1 = 0u; sb = 127u;
    \\  }
    \\};
    \\auto store_kt = [&](int buf, uint pk0, uint pk1, uint sb) {
    \\  threadgroup B4* dst = (threadgroup B4*)(kt[buf] + k_local * KSTR + c_sub * 16);
    \\  const float kf = sb == 0u ? 0.0f : as_type<float>(sb << 23);
    \\  dst[0] = B4(float4(dsv41_e2m1_half4(ushort(pk0 & 0xffffu))) * kf);
    \\  dst[1] = B4(float4(dsv41_e2m1_half4(ushort(pk0 >> 16))) * kf);
    \\  dst[2] = B4(float4(dsv41_e2m1_half4(ushort(pk1 & 0xffffu))) * kf);
    \\  dst[3] = B4(float4(dsv41_e2m1_half4(ushort(pk1 >> 16))) * kf);
    \\};
    \\uint npk0 = 0u, npk1 = 0u, nsb = 127u;
    \\if (tile0 < nb) {
    \\  load_raw(tile0, npk0, npk1, nsb);
    \\  store_kt(0, npk0, npk1, nsb);
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\for (int it = 0; it < it_n; ++it) {
    \\  const int n0 = tile0 + it * KN;
    \\  if (n0 >= nb) break;
    \\  if (n0 >= max_seen) {
    \\    const int end = metal::min(nb, tile0 + it_n * KN);
    \\    for (int rr = l0; rr <= l_max; ++rr)
    \\      for (int n = n0 + int(tid); n < end; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
    \\    break;
    \\  }
    \\  const int buf = it & 1;
    \\  const bool has_next = (it + 1 < it_n) && (n0 + KN < nb) && (n0 + KN < max_seen);
    \\  if (has_next) load_raw(n0 + KN, npk0, npk1, nsb);
    \\  auto kt_t = metal::tensor(kt[buf], metal::dextents<int, 2>{128, 32}, metal::array<int, 2>{1, KSTR});
    \\  auto k0 = kt_t.template slice<128, 32>(0, 0);
    \\  #pragma clang loop unroll(full)
    \\  for (int rr = 0; rr < R_PER_SG; ++rr) {
    \\    const int l = lr[rr];
    \\    if (l < L) {
    \\      if (n0 >= seen[rr]) {
    \\        const int n = n0 + int(lane);
    \\        if (n < nb) scores[size_t(l) * nb + n] = -INFINITY;
    \\      } else {
    \\        auto qt_t = metal::tensor((device bfloat*)(q + size_t(l) * 32 * 128), metal::dextents<int, 2>{128, 32}, metal::array<int, 2>{1, 128});
    \\        auto q0 = qt_t.template slice<128, 32>(0, 0);
    \\        auto c = qk_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(q0)>, metal::remove_addrspace_t<decltype(k0)>, float>();
    \\        qk_op.run(q0, k0, c);
    \\        #pragma clang loop unroll(full)
    \\        for (int u = 0; u < 2; ++u) {
    \\          float4 sv;
    \\          #pragma clang loop unroll(full)
    \\          for (int j = 0; j < 4; ++j) {
    \\            float acc = metal::max(c[u * 8 + j], 0.0f) * w0[rr]
    \\                      + metal::max(c[u * 8 + 4 + j], 0.0f) * w1[rr]
    \\                      + metal::max(c[16 + u * 8 + j], 0.0f) * w2[rr]
    \\                      + metal::max(c[16 + u * 8 + 4 + j], 0.0f) * w3[rr];
    \\            acc += metal::simd_shuffle_xor(acc, ushort(2));
    \\            acc += metal::simd_shuffle_xor(acc, ushort(4));
    \\            acc += metal::simd_shuffle_xor(acc, ushort(16));
    \\            sv[j] = acc;
    \\          }
    \\          if (fm == 0) {
    \\            const int base_n = n0 + u * 16 + int(fn);
    \\            const size_t out_off = size_t(l) * nb + base_n;
    \\            if (base_n + 4 <= seen[rr] && base_n + 4 <= nb && (out_off & 3u) == 0u) {
    \\              *(device float4*)(scores + out_off) = sv;
    \\            } else {
    \\              #pragma clang loop unroll(full)
    \\              for (int j = 0; j < 4; ++j) {
    \\                const int n = base_n + j;
    \\                if (n < nb) scores[size_t(l) * nb + n] = n < seen[rr] ? sv[j] : -INFINITY;
    \\              }
    \\            }
    \\          }
    \\        }
    \\      }
    \\    }
    \\  }
    \\  if (has_next) store_kt(buf ^ 1, npk0, npk1, nsb);
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
;

/// Direct-FP4 wide NAX gather indexer (`IH = 32, IHD = 128, fp4_ue8m0 G = 32`):
/// Zero threadgroup memory, zero barriers! `8` independent SGs (`256` threads, `1` query row/SG, `64 KiB` Q in L1)
/// stream `Q` from L1 via `B8` loads (no `a[4][2][16]` spill -> ~68 regs total) and decode `4` gathered keys/lane
/// branchlessly into `kb_ct[32]` via `fcol = fn * 2` for full-width `16x32x32` `matmul2d`, reducing 32 heads in 3 shuffles.
pub const IDX_NAX_WIDE_GATHER_SOURCE: [:0]const u8 =
    \\using B4 = metal::vec<bfloat, 4>;
    \\using B8 = metal::vec<bfloat, 8>;
    \\constexpr int KN = 32;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const ushort lane = thread_index_in_simdgroup;
    \\const int L = q_shape[0], nb = codes_shape[0], KB = blocks_shape[1], NC = KB * BS;
    \\const int l = int(threadgroup_position_in_grid.y) * 8 + int(sg);
    \\if (l >= L) return;
    \\const int seen = (meta[0] + l + 1) / meta[1];
    \\const int it_n = meta[2];
    \\const int tile0 = int(threadgroup_position_in_grid.x) * (it_n * KN);
    \\const short fm = sushi_nax_r(lane, 0), fn = sushi_nax_c(lane, 0);
    \\const short fcol = short(fn * 2);
    \\const float sc_w = wsc[0];
    \\const size_t wb = size_t(l) * 32;
    \\const float w0 = float(w[wb + fm]) * sc_w;
    \\const float w1 = float(w[wb + fm + 8]) * sc_w;
    \\const float w2 = float(w[wb + fm + 16]) * sc_w;
    \\const float w3 = float(w[wb + fm + 24]) * sc_w;
    \\const device bfloat* qr = q + size_t(l) * 32 * 128 + int(fcol);
    \\const device bfloat* qh0 = qr + size_t(fm) * 128;
    \\const device bfloat* qh1 = qr + size_t(fm + 8) * 128;
    \\const device bfloat* qh2 = qr + size_t(fm + 16) * 128;
    \\const device bfloat* qh3 = qr + size_t(fm + 24) * 128;
    \\constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    \\auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    \\auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    \\using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    \\using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    \\const int byte_off = int(fcol) >> 1;
    \\for (int it = 0; it < it_n; ++it) {
    \\  const int n0 = tile0 + it * KN;
    \\  if (n0 >= NC) break;
    \\  const int n_lane = n0 + int(lane);
    \\  int mykey = 0;
    \\  bool vis = false;
    \\  if (n_lane < NC) {
    \\    const int blk = blocks[size_t(l) * KB + n_lane / BS];
    \\    const int raw_k = blk >= 0 ? blk * BS + n_lane % BS : 0;
    \\    vis = blk >= 0 && raw_k < seen && raw_k < nb;
    \\    mykey = vis ? raw_k : 0;
    \\  }
    \\  const uint vis_mask = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(vis)));
    \\  if (vis_mask == 0u) {
    \\    if (n_lane < NC) scores[size_t(l) * NC + n_lane] = -INFINITY;
    \\    continue;
    \\  }
    \\  const int k0 = metal::simd_shuffle(mykey, ushort(fm));
    \\  const int k1 = metal::simd_shuffle(mykey, ushort(fm + 8));
    \\  const int k2 = metal::simd_shuffle(mykey, ushort(fm + 16));
    \\  const int k3 = metal::simd_shuffle(mykey, ushort(fm + 24));
    \\  const uint sc_w0 = dsv41_ld_u32(scales + size_t(k0) * 4);
    \\  const uint sc_w1 = dsv41_ld_u32(scales + size_t(k1) * 4);
    \\  const uint sc_w2 = dsv41_ld_u32(scales + size_t(k2) * 4);
    \\  const uint sc_w3 = dsv41_ld_u32(scales + size_t(k3) * 4);
    \\  auto c0 = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
    \\  auto c1 = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 16; ++i) { c0[i] = 0.0f; c1[i] = 0.0f; }
    \\  #pragma clang loop unroll(full)
    \\  for (int g = 0; g < 4; ++g) {
    \\    const int goff = byte_off + g * 16;
    \\    {
    \\      const uint pk0 = dsv41_ld_u32(codes + size_t(k0) * 64 + goff);
    \\      const uint pk1 = dsv41_ld_u32(codes + size_t(k1) * 64 + goff);
    \\      const uint sb0 = (sc_w0 >> uint(g * 8)) & 255u;
    \\      const uint sb1 = (sc_w1 >> uint(g * 8)) & 255u;
    \\      const float kf0 = sb0 == 0u ? 0.0f : as_type<float>(sb0 << 23);
    \\      const float kf1 = sb1 == 0u ? 0.0f : as_type<float>(sb1 << 23);
    \\      const B4 r0a = B4(float4(dsv41_e2m1_half4(ushort(pk0 & 0xffffu))) * kf0);
    \\      const B4 r0b = B4(float4(dsv41_e2m1_half4(ushort(pk0 >> 16))) * kf0);
    \\      const B4 r1a = B4(float4(dsv41_e2m1_half4(ushort(pk1 & 0xffffu))) * kf1);
    \\      const B4 r1b = B4(float4(dsv41_e2m1_half4(ushort(pk1 >> 16))) * kf1);
    \\      #pragma clang loop unroll(full)
    \\      for (int j = 0; j < 4; ++j) {
    \\        kb_ct[j] = r0a[j];      kb_ct[4 + j] = r1a[j];
    \\        kb_ct[16 + j] = r0b[j]; kb_ct[20 + j] = r1b[j];
    \\      }
    \\    }
    \\    {
    \\      const uint pk2 = dsv41_ld_u32(codes + size_t(k2) * 64 + goff);
    \\      const uint pk3 = dsv41_ld_u32(codes + size_t(k3) * 64 + goff);
    \\      const uint sb2 = (sc_w2 >> uint(g * 8)) & 255u;
    \\      const uint sb3 = (sc_w3 >> uint(g * 8)) & 255u;
    \\      const float kf2 = sb2 == 0u ? 0.0f : as_type<float>(sb2 << 23);
    \\      const float kf3 = sb3 == 0u ? 0.0f : as_type<float>(sb3 << 23);
    \\      const B4 r2a = B4(float4(dsv41_e2m1_half4(ushort(pk2 & 0xffffu))) * kf2);
    \\      const B4 r2b = B4(float4(dsv41_e2m1_half4(ushort(pk2 >> 16))) * kf2);
    \\      const B4 r3a = B4(float4(dsv41_e2m1_half4(ushort(pk3 & 0xffffu))) * kf3);
    \\      const B4 r3b = B4(float4(dsv41_e2m1_half4(ushort(pk3 >> 16))) * kf3);
    \\      #pragma clang loop unroll(full)
    \\      for (int j = 0; j < 4; ++j) {
    \\        kb_ct[8 + j] = r2a[j];  kb_ct[12 + j] = r3a[j];
    \\        kb_ct[24 + j] = r2b[j]; kb_ct[28 + j] = r3b[j];
    \\      }
    \\    }
    \\    {
    \\      const B8 v0 = *(const device B8*)(qh0 + g * 32);
    \\      const B8 v1 = *(const device B8*)(qh1 + g * 32);
    \\      qa_ct[0] = v0[0]; qa_ct[1] = v0[1]; qa_ct[2] = v0[2]; qa_ct[3] = v0[3];
    \\      qa_ct[4] = v1[0]; qa_ct[5] = v1[1]; qa_ct[6] = v1[2]; qa_ct[7] = v1[3];
    \\      qa_ct[8] = v0[4]; qa_ct[9] = v0[5]; qa_ct[10] = v0[6]; qa_ct[11] = v0[7];
    \\      qa_ct[12] = v1[4]; qa_ct[13] = v1[5]; qa_ct[14] = v1[6]; qa_ct[15] = v1[7];
    \\      qk_op.run(qa_ct, kb_ct, c0);
    \\    }
    \\    {
    \\      const B8 v0 = *(const device B8*)(qh2 + g * 32);
    \\      const B8 v1 = *(const device B8*)(qh3 + g * 32);
    \\      qa_ct[0] = v0[0]; qa_ct[1] = v0[1]; qa_ct[2] = v0[2]; qa_ct[3] = v0[3];
    \\      qa_ct[4] = v1[0]; qa_ct[5] = v1[1]; qa_ct[6] = v1[2]; qa_ct[7] = v1[3];
    \\      qa_ct[8] = v0[4]; qa_ct[9] = v0[5]; qa_ct[10] = v0[6]; qa_ct[11] = v0[7];
    \\      qa_ct[12] = v1[4]; qa_ct[13] = v1[5]; qa_ct[14] = v1[6]; qa_ct[15] = v1[7];
    \\      qk_op.run(qa_ct, kb_ct, c1);
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int u = 0; u < 2; ++u) {
    \\    float4 sv;
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < 4; ++j) {
    \\      float acc = metal::max(c0[u * 8 + j], 0.0f) * w0
    \\                + metal::max(c0[u * 8 + 4 + j], 0.0f) * w1
    \\                + metal::max(c1[u * 8 + j], 0.0f) * w2
    \\                + metal::max(c1[u * 8 + 4 + j], 0.0f) * w3;
    \\      acc += metal::simd_shuffle_xor(acc, ushort(2));
    \\      acc += metal::simd_shuffle_xor(acc, ushort(4));
    \\      acc += metal::simd_shuffle_xor(acc, ushort(16));
    \\      sv[j] = acc;
    \\    }
    \\    if (fm == 0) {
    \\      const int base_n = n0 + u * 16 + int(fn);
    \\      const uint nib = (vis_mask >> (u * 16 + int(fn))) & 15u;
    \\      const size_t out_off = size_t(l) * NC + base_n;
    \\      if (nib == 15u && base_n + 4 <= NC && (out_off & 3u) == 0u) {
    \\        *(device float4*)(scores + out_off) = sv;
    \\      } else {
    \\        #pragma clang loop unroll(full)
    \\        for (int j = 0; j < 4; ++j) {
    \\          const int n = base_n + j;
    \\          if (n < NC) scores[size_t(l) * NC + n] = ((nib >> j) & 1u) ? sv[j] : -INFINITY;
    \\        }
    \\      }
    \\    }
    \\  }
    \\}
;

pub const IDX_NAX_WIDE_HEADER: [:0]const u8 = ATTN_NAX_HEADER ++ ATTN_NAX_FP4_HELPER;
var idx_nax_wide_def = Def{ .name = "dsv41_index_nax_wide", .ins = &.{ "q", "codes", "scales", "w", "meta", "wsc" }, .outs = &.{"scores"}, .source = IDX_NAX_WIDE_SOURCE, .header = IDX_NAX_WIDE_HEADER };
var idx_nax_wide_gather_def = Def{ .name = "dsv41_index_nax_wide_gather", .ins = &.{ "q", "codes", "scales", "w", "meta", "wsc", "blocks" }, .outs = &.{"scores"}, .source = IDX_NAX_WIDE_GATHER_SOURCE, .header = IDX_NAX_WIDE_HEADER };

pub var index_wide_override: ?bool = null;

pub fn indexWideOn() bool {
    return (index_wide_override orelse true) and nax_gate.verifyQmmNaxAvailable();
}

/// Direct-FP4 wide NAX prefill indexer (`IH = 32, IHD = 128, fp4_ue8m0 G = 32`), scoring `codes`/`scales` starting
/// at `key0` directly with `8` SGs (`RB = 24` rows/TG), double-buffered `16 KiB` TG `kt`, and `matmul2d(32, 32, 128)`.
pub fn indexScoresWideNax(sc: *Scope, q: A, codes: A, scales: A, w: A, wscale: f32, p0: usize, ratio: usize, key0: usize) !A {
    const L = dim(q, 0);
    const nb = dim(codes, 0);
    if (L == 0 or nb == 0 or dim(q, 1) != 32 or dim(q, 2) != 128) return error.TensorShape;
    const q_bf = if (mlx.mlx_array_dtype(q) == .bfloat16) q else try sc.astype(q, .bfloat16);
    const row_blocks = (L + 23) / 24;
    const it: usize = blk: {
        var step: usize = 8;
        while (step > 1) {
            const nt = (nb + step * 32 - 1) / (step * 32);
            if (nt * row_blocks >= 160) break;
            step /= 2;
        }
        break :blk step;
    };
    const meta = try sc.ints(&.{ ci(p0), ci(ratio), ci(key0), ci(it) }, &.{4});
    const wsc = try f32Const(sc, &.{wscale});
    const tiles = (nb + it * 32 - 1) / (it * 32);
    var o: [1]A = undefined;
    try launch(sc, &idx_nax_wide_def, &.{ q_bf, codes, scales, w, meta, wsc }, &.{.{ .shape = &.{ ci(L), ci(nb) }, .dt = .float32 }}, .{ tiles * 256, row_blocks, 1 }, .{ 256, 1, 1 }, &.{}, &.{}, &o);
    return o[0];
}

/// Direct-FP4 wide NAX prefill gather indexer over candidate `blocks` `[L, KB]` (`bs` keys per block).
pub fn indexScoresWideGatherNax(sc: *Scope, q: A, codes: A, scales: A, w: A, wscale: f32, p0: usize, ratio: usize, blocks: A, bs: usize) !A {
    const L = dim(q, 0);
    const nc = dim(blocks, 1) * bs;
    if (L == 0 or nc == 0 or bs == 0 or dim(q, 1) != 32 or dim(q, 2) != 128) return error.TensorShape;
    const q_bf = if (mlx.mlx_array_dtype(q) == .bfloat16) q else try sc.astype(q, .bfloat16);
    const row_blocks = (L + 7) / 8;
    const it: usize = blk: {
        var step: usize = 16;
        while (step > 1) {
            const nt = (nc + step * 32 - 1) / (step * 32);
            if (nt * row_blocks >= 320) break;
            step /= 2;
        }
        break :blk step;
    };
    const meta = try sc.ints(&.{ ci(p0), ci(ratio), ci(it) }, &.{3});
    const wsc = try f32Const(sc, &.{wscale});
    const tiles = (nc + it * 32 - 1) / (it * 32);
    var o: [1]A = undefined;
    try launch(sc, &idx_nax_wide_gather_def, &.{ q_bf, codes, scales, w, meta, wsc, blocks }, &.{.{ .shape = &.{ ci(L), ci(nc) }, .dt = .float32 }}, .{ tiles * 256, row_blocks, 1 }, .{ 256, 1, 1 }, &.{.{ .name = "BS", .v = ci(bs) }}, &.{}, &o);
    return o[0];
}

const E2M1_MAG = [8]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };

/// What a trial of the integer matrix arm scores against the scalar kernel: `rows` query rows over `nb` keys; row r of
/// the keys spans `key_cycle` group-exponent spreads (r % cycle binades between its groups) and a head of q spans
/// `q_cycle`; `q_cycle` 0 gives q no FP4 grid at all, `wide_row` makes the last query row span 15 binades, and every
/// `extreme_every`-th key is all +-6 so the integer partials reach their bound.
pub const IndexNaxSpec = struct { rows: usize, nb: usize, ratio: usize, key_cycle: usize, q_cycle: usize, extreme_every: usize = 0, wide_row: bool = false };

/// `n` rows of 128 channels: each group of 32 an FP4 grid times a power of two, the four groups' exponents spanning
/// `row % cycle` binades from `base`.
fn fp4GridRows(a: std.mem.Allocator, seed: u64, n: usize, base: i32, cycle: usize, extreme_every: usize) ![]f32 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const out = try a.alloc(f32, n * 128);
    for (0..n) |r| {
        const spread: u32 = @intCast(r % cycle);
        var e: [4]i32 = undefined;
        for (&e, 0..) |*x, g| x.* = base + @as(i32, @intCast(switch (g) {
            0 => 0,
            1 => spread,
            else => rnd.uintLessThan(u32, spread + 1),
        }));
        const extreme = extreme_every != 0 and r % extreme_every == 0;
        for (0..128) |c| {
            const mag = if (extreme) 7 else rnd.uintLessThan(usize, 8);
            const sign: f32 = if (!extreme and rnd.boolean()) -1 else 1;
            out[r * 128 + c] = sign * E2M1_MAG[mag] * std.math.pow(f32, 2, @floatFromInt(e[c / 32]));
        }
    }
    return out;
}

fn bitsEqual(a: []const f32, b: []const f32) bool {
    return std.mem.eql(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b));
}

/// Whether the integer matrix arm scores `spec`'s packed keys with the bits of the scalar kernel, over the whole scan
/// and over a gather of candidate blocks.
pub fn indexNaxTrial(a: std.mem.Allocator, s: mlx.mlx_stream, spec: IndexNaxSpec) !bool {
    var sc = Scope.plain(a, s);
    defer sc.deinit();
    const L = spec.rows;
    const nb = spec.nb;
    const keys_h = try fp4GridRows(a, 0x4e1, nb, -2, spec.key_cycle, spec.extreme_every);
    defer a.free(keys_h);
    const keys = try qat_mod.packFp4(&sc, try sc.floats(keys_h, &.{ ci(nb), 128 }), .fp4_ue8m0, 32);
    const q = if (spec.q_cycle > 0) blk: {
        const q_h = try fp4GridRows(a, 0x4e2, L * 32, -1, spec.q_cycle, spec.extreme_every);
        defer a.free(q_h);
        if (spec.wide_row) {
            const wide = try fp4GridRows(a, 0x4e3, 32, -1, 16, 0);
            defer a.free(wide);
            @memcpy(q_h[(L - 1) * 32 * 128 ..], wide);
        }
        break :blk try sc.floats(q_h, &.{ ci(L), 32, 128 });
    } else try sc.astype(try sc.astype(try trialValues(&sc, &.{ ci(L), 32, 128 }, .float32, 0x4e4, 1.5), .bfloat16), .float32);
    const w = try sc.astype(try trialValues(&sc, &.{ ci(L), 32 }, .float32, 0x4e5, 1.0), .bfloat16);
    const wscale: f32 = 1.0 / @sqrt(128.0) / @sqrt(32.0);
    const p0 = spec.ratio * (nb -| 20) -| 1;
    const want = try sc_mod.hostF32(try indexScoresPacked(&sc, q, keys.codes, keys.scales, w, wscale, p0, spec.ratio, .fp4_ue8m0, 32));
    const got = try sc_mod.hostF32(try indexScoresPackedNax(&sc, q, keys.codes, keys.scales, w, wscale, p0, spec.ratio, .fp4_ue8m0, 32));
    if (!bitsEqual(want, got)) return false;

    const bs = 8;
    const kb = @min(40, nb / bs);
    if (kb == 0) return true;
    const ids = try a.alloc(i32, L * kb);
    defer a.free(ids);
    for (0..L) |l| for (0..kb) |j| {
        ids[l * kb + j] = if (j + 5 >= kb) -1 else @intCast(j * (nb / bs / kb) + l % 3);
    };
    const blocks = try sc.ints(ids, &.{ ci(L), ci(kb) });
    const want_g = try sc_mod.hostF32(try indexScoresGather(&sc, q, keys.codes, keys.scales, w, wscale, p0, spec.ratio, .fp4_ue8m0, 32, blocks, bs));
    const got_g = try sc_mod.hostF32(try indexScoresGatherNax(&sc, q, keys.codes, keys.scales, w, wscale, p0, spec.ratio, .fp4_ue8m0, 32, blocks, bs));
    return bitsEqual(want_g, got_g);
}

/// Whether the integer matrix arm scores packed keys of every kind a trial can hold (spans inside and outside its
/// bound, partials at the integer bound, a q off the FP4 grid) with the scalar kernel's bits on this GPU, over the whole
/// scan and a gather, on stream `s`; an error is a trial that could not run (`arm_trial.run`). Its row counts take every
/// tiling, so every kernel variant compiles at the load, not inside a request.
pub fn indexNaxTrials(a: std.mem.Allocator, s: mlx.mlx_stream) !bool {
    if (!indexNaxFits(.fp4_ue8m0, 32, 32, 128)) return false;
    const specs = [_]IndexNaxSpec{
        .{ .rows = 1, .nb = 1537, .ratio = 1, .key_cycle = 7, .q_cycle = 4, .extreme_every = 13 },
        .{ .rows = 7, .nb = 1537, .ratio = 2, .key_cycle = 12, .q_cycle = 4, .extreme_every = 13 },
        .{ .rows = 2, .nb = 700, .ratio = 1, .key_cycle = 12, .q_cycle = 4, .wide_row = true },
        .{ .rows = 5, .nb = 700, .ratio = 1, .key_cycle = 9, .q_cycle = 4 },
    };
    for (specs) |spec| if (!try indexNaxTrial(a, s, spec)) return false;
    return true;
}

/// `indexScores` for a wide block on 8x8 matrix ops; `q` is cast to the keys' dtype. `keys` are the list's rows from
/// `key0` on, a multiple of the kernel's key tile, so a slice scores the bits the whole list's columns would.
pub fn indexScoresTile(sc: *Scope, q: A, keys: A, w: A, wscale: f32, p0: usize, ratio: usize, key0: usize) !A {
    return sc.keep(try sel.indexScoresTile(sc.s, try sc.astype(q, mlx.mlx_array_dtype(keys)), keys, w, wscale, @intCast(p0), ratio, key0));
}

// ── DSpark draft ─────────────────────────────────────────────────────────

/// One token of the draft's Markov chain, a thread a vocabulary row: row `step` of `logits` plus the bigram bias (the
/// bias row of `prev` in `embed` against the row of `head`), the threadgroup's first maximum via SIMD reduction, and
/// from threadgroup 0 the confidence logit of the block row and the bias row against `cw`. Writes `row` only when
/// `WRITE_ROW != 0`.
pub const MARKOV_ROW_SOURCE =
    \\const uint tid = thread_index_in_threadgroup, tgx = threadgroup_position_in_grid.x;
    \\const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int V = logits_shape[1], D = hout_shape[1], k = step[0];
    \\const device T* me = embed + size_t(prev[0]) * R;
    \\threadgroup float t_me[512];
    \\if (R <= 512) {
    \\  for (int j = int(tid); j < R; j += TG) t_me[j] = float(me[j]);
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
    \\const int v = int(tgx) * TG + int(tid);
    \\float val = -INFINITY;
    \\if (v < V) {
    \\  const device T* w = head + size_t(v) * R;
    \\  float4 s = 0.0f;
    \\  int j = 0;
    \\  if (R <= 512) {
    \\    if ((R & 3) == 0) {
    \\      for (; j + 4 <= R; j += 4) {
    \\        const metal::vec<T, 4> wv = *(const device metal::vec<T, 4>*)(w + j);
    \\        const float4 mv = *(const threadgroup float4*)(t_me + j);
    \\        s = metal::fma(float4(float(wv.x), float(wv.y), float(wv.z), float(wv.w)), mv, s);
    \\      }
    \\    } else {
    \\      for (; j + 4 <= R; j += 4) s = metal::fma(float4(float(w[j]), float(w[j + 1]), float(w[j + 2]), float(w[j + 3])), *(const threadgroup float4*)(t_me + j), s);
    \\      for (; j < R; ++j) s.x = metal::fma(float(w[j]), t_me[j], s.x);
    \\    }
    \\  } else {
    \\    if ((R & 3) == 0) {
    \\      for (; j + 4 <= R; j += 4) {
    \\        const metal::vec<T, 4> wv = *(const device metal::vec<T, 4>*)(w + j);
    \\        const metal::vec<T, 4> mv = *(const device metal::vec<T, 4>*)(me + j);
    \\        s = metal::fma(float4(float(wv.x), float(wv.y), float(wv.z), float(wv.w)), float4(float(mv.x), float(mv.y), float(mv.z), float(mv.w)), s);
    \\      }
    \\    } else {
    \\      for (; j + 4 <= R; j += 4) s = metal::fma(float4(float(w[j]), float(w[j + 1]), float(w[j + 2]), float(w[j + 3])), float4(float(me[j]), float(me[j + 1]), float(me[j + 2]), float(me[j + 3])), s);
    \\      for (; j < R; ++j) s.x = metal::fma(float(w[j]), float(me[j]), s.x);
    \\    }
    \\  }
    \\  val = logits[size_t(k) * V + v] + ((s.x + s.y) + (s.z + s.w));
    \\  if (WRITE_ROW) row[v] = val;
    \\}
    \\threadgroup float sg_val[TG / 32], sg_c[TG / 32];
    \\threadgroup int sg_idx[TG / 32];
    \\const float smx = metal::simd_max(val);
    \\const int sbi = metal::simd_min((val == smx && v < V) ? int(tid) : 0x7fffffff);
    \\if (lane == 0u) { sg_val[sg] = smx; sg_idx[sg] = sbi; }
    \\if (tgx == 0u) {
    \\  float c = 0.0f;
    \\  for (int i = int(tid); i < D + R; i += TG) {
    \\    const float xv = i < D ? float(hout[size_t(k) * D + i]) : (R <= 512 ? t_me[i - D] : float(me[i - D]));
    \\    c = metal::fma(xv, cw[i], c);
    \\  }
    \\  c = metal::simd_sum(c);
    \\  if (lane == 0u) sg_c[sg] = c;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  const float lv = lane < (TG / 32u) ? sg_val[lane] : -INFINITY;
    \\  const int li = lane < (TG / 32u) ? sg_idx[lane] : 0x7fffffff;
    \\  const float bmx = metal::simd_max(lv);
    \\  const int bbi = metal::simd_min(lv == bmx ? li : 0x7fffffff);
    \\  if (lane == 0u) {
    \\    part_val[tgx] = bmx;
    \\    part_idx[tgx] = (bbi < TG) ? (int(tgx) * TG + bbi) : 0x7fffffff;
    \\  }
    \\  if (tgx == 0u) {
    \\    const float cs = metal::simd_sum(lane < (TG / 32u) ? sg_c[lane] : 0.0f);
    \\    if (lane == 0u) conf[0] = cs;
    \\  }
    \\}
;

/// The first maximum over the threadgroups' maxima, which arrive in vocabulary order, reduced across 256 threads.
pub const MARKOV_PICK_SOURCE =
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int n = part_val_shape[0];
    \\float bv = -INFINITY;
    \\int bi = 0x7fffffff;
    \\for (int i = int(tid); i < n; i += 256) {
    \\  const float v = part_val[i];
    \\  const int idx = part_idx[i];
    \\  if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    \\}
    \\const float smx = metal::simd_max(bv);
    \\const int sbi = metal::simd_min(bv == smx ? bi : 0x7fffffff);
    \\threadgroup float sg_val[8];
    \\threadgroup int sg_idx[8];
    \\if (lane == 0u) { sg_val[sg] = smx; sg_idx[sg] = sbi; }
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  const float lv = lane < 8u ? sg_val[lane] : -INFINITY;
    \\  const int li = lane < 8u ? sg_idx[lane] : 0x7fffffff;
    \\  const float bmx = metal::simd_max(lv);
    \\  const int bbi = metal::simd_min(lv == bmx ? li : 0x7fffffff);
    \\  if (lane == 0u) pick[0] = (bbi < 0x7fffffff) ? bbi : 0;
    \\}
;

/// Row-only Markov step (`row` `[1, vocab]` f32 and `conf` `[1]` f32), skipping `part_val`/`part_idx` reductions and
/// barriers on `tgx > 0`. When `has_mask` is true, fused `mask[v]` skips reading `head[v, :]` for suppressed tokens and
/// writes `-INFINITY` directly into `row[v]`.
fn markovRowOnlySource(comptime has_mask: bool) [:0]const u8 {
    return (
        \\const uint tid = thread_index_in_threadgroup, tgx = threadgroup_position_in_grid.x;
        \\const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        \\const int V = logits_shape[1], D = hout_shape[1], k = step[0];
        \\const device T* me = embed + size_t(prev[0]) * R;
        \\alignas(16) threadgroup float t_me[512];
        \\if (R <= 512) {
        \\  for (int j = int(tid); j < R; j += TG) t_me[j] = float(me[j]);
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\}
        \\const int v = int(tgx) * TG + int(tid);
        \\if (v < V) {
        \\
    ) ++ (if (has_mask) (
        \\  if (mask[v]) {
        \\    row[v] = -INFINITY;
        \\  } else {
        \\
    ) else "") ++ (
        \\  const device T* w = head + size_t(v) * R;
        \\  float4 s = 0.0f;
        \\  int j = 0;
        \\  if (R <= 512) {
        \\    if ((R & 3) == 0) {
        \\      for (; j + 4 <= R; j += 4) {
        \\        const metal::vec<T, 4> wv = *(const device metal::vec<T, 4>*)(w + j);
        \\        const float4 mv = *(const threadgroup float4*)(t_me + j);
        \\        s = metal::fma(float4(float(wv.x), float(wv.y), float(wv.z), float(wv.w)), mv, s);
        \\      }
        \\    } else {
        \\      for (; j + 4 <= R; j += 4) s = metal::fma(float4(float(w[j]), float(w[j + 1]), float(w[j + 2]), float(w[j + 3])), *(const threadgroup float4*)(t_me + j), s);
        \\      for (; j < R; ++j) s.x = metal::fma(float(w[j]), t_me[j], s.x);
        \\    }
        \\  } else {
        \\    if ((R & 3) == 0) {
        \\      for (; j + 4 <= R; j += 4) {
        \\        const metal::vec<T, 4> wv = *(const device metal::vec<T, 4>*)(w + j);
        \\        const metal::vec<T, 4> mv = *(const device metal::vec<T, 4>*)(me + j);
        \\        s = metal::fma(float4(float(wv.x), float(wv.y), float(wv.z), float(wv.w)), float4(float(mv.x), float(mv.y), float(mv.z), float(mv.w)), s);
        \\      }
        \\    } else {
        \\      for (; j + 4 <= R; j += 4) s = metal::fma(float4(float(w[j]), float(w[j + 1]), float(w[j + 2]), float(w[j + 3])), float4(float(me[j]), float(me[j + 1]), float(me[j + 2]), float(me[j + 3])), s);
        \\      for (; j < R; ++j) s.x = metal::fma(float(w[j]), float(me[j]), s.x);
        \\    }
        \\  }
        \\  row[v] = logits[size_t(k) * V + v] + ((s.x + s.y) + (s.z + s.w));
        \\
    ) ++ (if (has_mask) (
        \\  }
        \\
    ) else "") ++ (
        \\}
        \\if (tgx == 0u) {
        \\  threadgroup float sg_c[TG / 32];
        \\  float c = 0.0f;
        \\  for (int i = int(tid); i < D + R; i += TG) {
        \\    const float xv = i < D ? float(hout[size_t(k) * D + i]) : (R <= 512 ? t_me[i - D] : float(me[i - D]));
        \\    c = metal::fma(xv, cw[i], c);
        \\  }
        \\  c = metal::simd_sum(c);
        \\  if (lane == 0u) sg_c[sg] = c;
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (sg == 0u) {
        \\    const float cs = metal::simd_sum(lane < (TG / 32u) ? sg_c[lane] : 0.0f);
        \\    if (lane == 0u) conf[0] = cs;
        \\  }
        \\}
    );
}

var markov_row_def = Def{ .name = "dsv41_markov_row", .ins = &.{ "logits", "head", "embed", "prev", "hout", "cw", "step" }, .outs = &.{ "row", "part_val", "part_idx", "conf" }, .source = MARKOV_ROW_SOURCE };
var markov_row_only_def = Def{ .name = "dsv41_markov_row_only", .ins = &.{ "logits", "head", "embed", "prev", "hout", "cw", "step" }, .outs = &.{ "row", "conf" }, .source = markovRowOnlySource(false) };
var markov_row_masked_def = Def{ .name = "dsv41_markov_row_masked", .ins = &.{ "logits", "head", "embed", "prev", "hout", "cw", "step", "mask" }, .outs = &.{ "row", "conf" }, .source = markovRowOnlySource(true) };
var markov_pick_def = Def{ .name = "dsv41_markov_pick", .ins = &.{ "part_val", "part_idx" }, .outs = &.{"pick"}, .source = MARKOV_PICK_SOURCE };

/// A draft token's scores `[1, vocab]` (f32), its pick (int32 `[1]`, the first maximum) and its confidence logit (f32 `[1]`).
pub const MarkovStep = struct { row: A, pick: A, conf: A };

/// Token `k` of a draft block's Markov chain: row `k` of `logits` (`[B, vocab]` f32) plus the bigram bias of the token
/// before it (`prev`, int32 `[1]`: row `prev` of `embed` against `head`, both `[vocab, rank]` in their stored dtype),
/// and the confidence of row `k` of `hout` (`[B, dim]`) and that bias row against `cw` (`[1, dim + rank]` f32). `head` is
/// read as stored: half the bytes of the f32 copy a matmul would take, and the chain is those bytes five times a draft.
pub fn markovStep(sc: *Scope, logits: A, head: A, embed: A, prev: A, hout: A, cw: A, k: usize) !MarkovStep {
    return markovStepWith(sc, logits, head, embed, prev, hout, cw, k, true);
}

/// `markovStep`, skipping the `[1, vocab]` score buffer write when `write_row` is false.
pub fn markovStepWith(sc: *Scope, logits: A, head: A, embed: A, prev: A, hout: A, cw: A, k: usize, write_row: bool) !MarkovStep {
    const r = try markovRowWith(sc, logits, head, embed, prev, hout, cw, k, write_row);
    var pick: [1]A = undefined;
    try launch(sc, &markov_pick_def, &.{ r.part_val, r.part_idx }, &.{.{ .shape = &.{1}, .dt = .int32 }}, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &.{}, &.{}, &pick);
    return .{ .row = r.row, .pick = pick[0], .conf = r.conf };
}

const MarkovRowOut = struct { row: A, conf: A };

fn markovRowImpl(sc: *Scope, logits: A, head: A, embed: A, prev: A, hout: A, cw: A, k: usize, mask: ?A) !MarkovRowOut {
    const tg: usize = 256;
    const v = dim(logits, 1);
    const groups = (v + tg - 1) / tg;
    const step_arr = try sc.ints(&.{ci(k)}, &.{1});
    var o: [2]A = undefined;
    const outs = [_]OutSpec{ .{ .shape = &.{ 1, ci(v) }, .dt = .float32 }, .{ .shape = &.{1}, .dt = .float32 } };
    const tmpls = [_]Tmpl{ .{ .name = "R", .v = ci(dim(head, 1)) }, .{ .name = "TG", .v = ci(tg) } };
    const dts = [_]TDtype{ .{ .name = "T", .dt = mlx.mlx_array_dtype(head) }, .{ .name = "HT", .dt = mlx.mlx_array_dtype(hout) } };
    if (mask) |mk| {
        if (mk.ctx == null or mlx.mlx_array_dtype(mk) != .bool_ or mlx.mlx_array_size(mk) < v) return error.TensorShape;
        try launch(sc, &markov_row_masked_def, &.{ logits, head, embed, prev, hout, cw, step_arr, mk }, &outs, .{ groups * tg, 1, 1 }, .{ tg, 1, 1 }, &tmpls, &dts, &o);
    } else {
        try launch(sc, &markov_row_only_def, &.{ logits, head, embed, prev, hout, cw, step_arr }, &outs, .{ groups * tg, 1, 1 }, .{ tg, 1, 1 }, &tmpls, &dts, &o);
    }
    return .{ .row = o[0], .conf = o[1] };
}

/// Token `k` of a draft block's Markov chain without launching `markov_pick` or allocating `part_val`/`part_idx`
/// (for callers that sample from `row`).
pub fn markovRow(sc: *Scope, logits: A, head: A, embed: A, prev: A, hout: A, cw: A, k: usize) !MarkovRowOut {
    return markovRowImpl(sc, logits, head, embed, prev, hout, cw, k, null);
}

/// Like `markovRow`, fusing a bool `mask` (`size >= vocab`) directly into the kernel so suppressed tokens skip reading
/// `head[v, :]` and write `-INFINITY` into `row[v]`.
pub fn markovRowMasked(sc: *Scope, logits: A, head: A, embed: A, prev: A, hout: A, cw: A, k: usize, mask: A) !MarkovRowOut {
    return markovRowImpl(sc, logits, head, embed, prev, hout, cw, k, mask);
}

fn markovRowWith(sc: *Scope, logits: A, head: A, embed: A, prev: A, hout: A, cw: A, k: usize, write_row: bool) !struct { row: A, part_val: A, part_idx: A, conf: A } {
    const tg: usize = 256;
    const v = dim(logits, 1);
    const groups = (v + tg - 1) / tg;
    var o: [4]A = undefined;
    try launch(sc, &markov_row_def, &.{ logits, head, embed, prev, hout, cw, try sc.ints(&.{ci(k)}, &.{1}) }, &.{
        .{ .shape = &.{ 1, if (write_row) ci(v) else 1 }, .dt = .float32 }, .{ .shape = &.{ci(groups)}, .dt = .float32 }, .{ .shape = &.{ci(groups)}, .dt = .int32 }, .{ .shape = &.{1}, .dt = .float32 },
    }, .{ groups * tg, 1, 1 }, .{ tg, 1, 1 }, &.{ .{ .name = "R", .v = ci(dim(head, 1)) }, .{ .name = "TG", .v = ci(tg) }, .{ .name = "WRITE_ROW", .v = @intFromBool(write_row) } }, &.{ .{ .name = "T", .dt = mlx.mlx_array_dtype(head) }, .{ .name = "HT", .dt = mlx.mlx_array_dtype(hout) } }, &o);
    return .{ .row = o[0], .part_val = o[1], .part_idx = o[2], .conf = o[3] };
}

/// Batched Markov step for `M` (2..8) active requests in `draftBatch`: streams `head` `[V, R]` once across all `M`
/// requests instead of `M` separate passes, preserving bit-exact `fma` and tie-breaking.
pub const MARKOV_ROW_BATCH_SOURCE =
    \\const uint tid = thread_index_in_threadgroup, tgx = threadgroup_position_in_grid.x;
    \\const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int V = logits_shape[1], D = hout_shape[1];
    \\const int G = (V + TG - 1) / TG;
    \\alignas(16) threadgroup float t_me[M * 256];
    \\for (int r = 0; r < M; ++r) {
    \\  const device T* me = embed + size_t(prevs[r]) * R;
    \\  for (int j = int(tid); j < R; j += TG) t_me[r * 256 + j] = float(me[j]);
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const int v = int(tgx) * TG + int(tid);
    \\float val[M];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < M; ++r) val[r] = -INFINITY;
    \\if (v < V) {
    \\  const device T* w = head + size_t(v) * R;
    \\  float4 s[M];
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < M; ++r) s[r] = float4(0.0f);
    \\  int j = 0;
    \\  if ((R & 3) == 0) {
    \\    for (; j + 4 <= R; j += 4) {
    \\      const metal::vec<T, 4> wv = *(const device metal::vec<T, 4>*)(w + j);
    \\      const float4 wf = float4(float(wv.x), float(wv.y), float(wv.z), float(wv.w));
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < M; ++r) {
    \\        const float4 mv = *(const threadgroup float4*)(t_me + r * 256 + j);
    \\        s[r] = metal::fma(wf, mv, s[r]);
    \\      }
    \\    }
    \\  } else {
    \\    for (; j + 4 <= R; j += 4) {
    \\      const float4 wf = float4(float(w[j]), float(w[j + 1]), float(w[j + 2]), float(w[j + 3]));
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < M; ++r) s[r] = metal::fma(wf, *(const threadgroup float4*)(t_me + r * 256 + j), s[r]);
    \\    }
    \\    for (; j < R; ++j) {
    \\      const float wf = float(w[j]);
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < M; ++r) s[r].x = metal::fma(wf, t_me[r * 256 + j], s[r].x);
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < M; ++r) {
    \\    val[r] = logits[size_t(rows[r]) * V + v] + ((s[r].x + s[r].y) + (s[r].z + s[r].w));
    \\    if (WRITE_ROW) row[size_t(r) * V + v] = val[r];
    \\  }
    \\}
    \\threadgroup float sg_val[M * (TG / 32)], sg_c[M * (TG / 32)];
    \\threadgroup int sg_idx[M * (TG / 32)];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < M; ++r) {
    \\  const float smx = metal::simd_max(val[r]);
    \\  const int sbi = metal::simd_min((val[r] == smx && v < V) ? int(tid) : 0x7fffffff);
    \\  if (lane == 0u) { sg_val[r * (TG / 32) + sg] = smx; sg_idx[r * (TG / 32) + sg] = sbi; }
    \\}
    \\if (tgx == 0u) {
    \\  for (int r = 0; r < M; ++r) {
    \\    const int rk = rows[r];
    \\    float c = 0.0f;
    \\    for (int i = int(tid); i < D + R; i += TG) {
    \\      const float xv = i < D ? float(hout[size_t(rk) * D + i]) : t_me[r * 256 + (i - D)];
    \\      c = metal::fma(xv, cw[i], c);
    \\    }
    \\    c = metal::simd_sum(c);
    \\    if (lane == 0u) sg_c[r * (TG / 32) + sg] = c;
    \\  }
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  for (int r = 0; r < M; ++r) {
    \\    const float lv = lane < (TG / 32u) ? sg_val[r * (TG / 32) + lane] : -INFINITY;
    \\    const int li = lane < (TG / 32u) ? sg_idx[r * (TG / 32) + lane] : 0x7fffffff;
    \\    const float bmx = metal::simd_max(lv);
    \\    const int bbi = metal::simd_min(lv == bmx ? li : 0x7fffffff);
    \\    if (lane == 0u) {
    \\      part_val[size_t(r) * G + tgx] = bmx;
    \\      part_idx[size_t(r) * G + tgx] = (bbi < TG) ? (int(tgx) * TG + bbi) : 0x7fffffff;
    \\    }
    \\    if (tgx == 0u) {
    \\      const float cs = metal::simd_sum(lane < (TG / 32u) ? sg_c[r * (TG / 32) + lane] : 0.0f);
    \\      if (lane == 0u) conf[r] = cs;
    \\    }
    \\  }
    \\}
;

pub const MARKOV_PICK_BATCH_SOURCE =
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int r = int(threadgroup_position_in_grid.y);
    \\const int n = part_val_shape[1];
    \\const size_t base = size_t(r) * size_t(n);
    \\float bv = -INFINITY;
    \\int bi = 0x7fffffff;
    \\for (int i = int(tid); i < n; i += 256) {
    \\  const float v = part_val[base + i];
    \\  const int idx = part_idx[base + i];
    \\  if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    \\}
    \\const float smx = metal::simd_max(bv);
    \\const int sbi = metal::simd_min(bv == smx ? bi : 0x7fffffff);
    \\threadgroup float sg_val[8];
    \\threadgroup int sg_idx[8];
    \\if (lane == 0u) { sg_val[sg] = smx; sg_idx[sg] = sbi; }
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  const float lv = lane < 8u ? sg_val[lane] : -INFINITY;
    \\  const int li = lane < 8u ? sg_idx[lane] : 0x7fffffff;
    \\  const float bmx = metal::simd_max(lv);
    \\  const int bbi = metal::simd_min(lv == bmx ? li : 0x7fffffff);
    \\  if (lane == 0u) pick[r] = (bbi < 0x7fffffff) ? bbi : 0;
    \\}
;

var markov_row_batch_def = Def{ .name = "dsv41_markov_row_batch", .ins = &.{ "logits", "head", "embed", "prevs", "hout", "cw", "rows" }, .outs = &.{ "row", "part_val", "part_idx", "conf" }, .source = MARKOV_ROW_BATCH_SOURCE };
var markov_pick_batch_def = Def{ .name = "dsv41_markov_pick_batch", .ins = &.{ "part_val", "part_idx" }, .outs = &.{"pick"}, .source = MARKOV_PICK_BATCH_SOURCE };

/// Batched Markov step across `m` (2..8) requests sharing one pass over `head` `[V, R]` (`R <= 256`).
pub fn markovStepBatch(sc: *Scope, logits: A, head: A, embed: A, prevs: A, hout: A, cw: A, row_idxs: []const i32, write_row: bool) !MarkovStep {
    const m = row_idxs.len;
    const r = dim(head, 1);
    const total_rows = dim(logits, 0);
    if (m < 2 or m > 8 or r == 0 or r > 256 or dim(embed, 1) != r or dim(prevs, 0) != m or dim(hout, 0) < total_rows) return error.TensorShape;
    for (row_idxs) |ri| {
        if (ri < 0 or @as(usize, @intCast(ri)) >= total_rows) return error.TensorShape;
    }
    const tg: usize = 256;
    const v = dim(logits, 1);
    const groups = (v + tg - 1) / tg;
    var o: [4]A = undefined;
    try launch(sc, &markov_row_batch_def, &.{ logits, head, embed, prevs, hout, cw, try sc.ints(row_idxs, &.{ci(m)}) }, &.{
        .{ .shape = &.{ ci(m), if (write_row) ci(v) else 1 }, .dt = .float32 },
        .{ .shape = &.{ ci(m), ci(groups) }, .dt = .float32 },
        .{ .shape = &.{ ci(m), ci(groups) }, .dt = .int32 },
        .{ .shape = &.{ci(m)}, .dt = .float32 },
    }, .{ groups * tg, 1, 1 }, .{ tg, 1, 1 }, &.{
        .{ .name = "R", .v = ci(r) },
        .{ .name = "TG", .v = ci(tg) },
        .{ .name = "M", .v = ci(m) },
        .{ .name = "WRITE_ROW", .v = @intFromBool(write_row) },
    }, &.{
        .{ .name = "T", .dt = mlx.mlx_array_dtype(head) },
        .{ .name = "HT", .dt = mlx.mlx_array_dtype(hout) },
    }, &o);
    var pick: [1]A = undefined;
    try launch(sc, &markov_pick_batch_def, &.{ o[1], o[2] }, &.{.{ .shape = &.{ci(m)}, .dt = .int32 }}, .{ 256, m, 1 }, .{ 256, 1, 1 }, &.{}, &.{}, &pick);
    return .{ .row = o[0], .pick = pick[0], .conf = o[3] };
}

pub const LOCAL_ARGMAX_FAST_SOURCE =
    \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    \\const int bk = int(threadgroup_position_in_grid.x), l = int(threadgroup_position_in_grid.y);
    \\const int V = logits_shape[1];
    \\const device float* xr = logits + size_t(l) * size_t(V);
    \\float bv = -INFINITY; int bi = 0x7fffffff;
    \\for (int i = bk * TG + int(tid); i < V; i += BK * TG) {
    \\  const float v = xr[i];
    \\  if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    \\}
    \\for (ushort off = 16; off > 0; off >>= 1) {
    \\  const float ov = metal::simd_shuffle_down(bv, off);
    \\  const int oi = metal::simd_shuffle_down(bi, off);
    \\  if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    \\}
    \\threadgroup float tv[TG / 32];
    \\threadgroup int ti[TG / 32];
    \\if (lane == 0u) { tv[sg] = bv; ti[sg] = bi; }
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (sg == 0u && lane == 0u) {
    \\  float fv = tv[0]; int fi = ti[0];
    \\  for (int g = 1; g < TG / 32; ++g) if (tv[g] > fv || (tv[g] == fv && ti[g] < fi)) { fv = tv[g]; fi = ti[g]; }
    \\  const int o = (l * BK + bk) * 2;
    \\  out[o + 0] = as_type<uint>(fv);
    \\  out[o + 1] = fi == 0x7fffffff ? 0xffffffffu : uint(fi) + v_off[0];
    \\}
;

pub const LOCAL_ARGMAX_MASK_SOURCE =
    \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    \\const int bk = int(threadgroup_position_in_grid.x), l = int(threadgroup_position_in_grid.y);
    \\const int V = logits_shape[1];
    \\const device float* xr = logits + size_t(l) * size_t(V);
    \\float bv = -INFINITY; int bi = 0x7fffffff;
    \\for (int i = bk * TG + int(tid); i < V; i += BK * TG) {
    \\  if (mask[i] != 0) continue;
    \\  const float v = xr[i];
    \\  if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    \\}
    \\for (ushort off = 16; off > 0; off >>= 1) {
    \\  const float ov = metal::simd_shuffle_down(bv, off);
    \\  const int oi = metal::simd_shuffle_down(bi, off);
    \\  if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    \\}
    \\threadgroup float tv[TG / 32];
    \\threadgroup int ti[TG / 32];
    \\if (lane == 0u) { tv[sg] = bv; ti[sg] = bi; }
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (sg == 0u && lane == 0u) {
    \\  float fv = tv[0]; int fi = ti[0];
    \\  for (int g = 1; g < TG / 32; ++g) if (tv[g] > fv || (tv[g] == fv && ti[g] < fi)) { fv = tv[g]; fi = ti[g]; }
    \\  const int o = (l * BK + bk) * 2;
    \\  out[o + 0] = as_type<uint>(fv);
    \\  out[o + 1] = fi == 0x7fffffff ? 0xffffffffu : uint(fi) + v_off[0];
    \\}
;

pub const MARKOV_PACK_SOURCE =
    \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    \\const int n = part_val_shape[0];
    \\float bv = -INFINITY; int bi = 0x7fffffff;
    \\for (int i = int(tid); i < n; i += 256) {
    \\  const float v = part_val[i];
    \\  const int idx = part_idx[i];
    \\  if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    \\}
    \\for (ushort off = 16; off > 0; off >>= 1) {
    \\  const float ov = metal::simd_shuffle_down(bv, off);
    \\  const int oi = metal::simd_shuffle_down(bi, off);
    \\  if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    \\}
    \\threadgroup float sv[8]; threadgroup int si[8];
    \\if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (sg == 0u && lane == 0u) {
    \\  float fv = sv[0]; int fi = si[0];
    \\  for (int g = 1; g < 8; ++g) if (sv[g] > fv || (sv[g] == fv && si[g] < fi)) { fv = sv[g]; fi = si[g]; }
    \\  out[0] = as_type<uint>(fv);
    \\  out[1] = fi == 0x7fffffff ? 0xffffffffu : uint(fi) + v_off[0];
    \\}
;

pub const MARKOV_GLOBAL_PICK_SOURCE =
    \\const int n = gathered_shape[0];
    \\float fv = -INFINITY; uint fi = 0xffffffffu;
    \\for (int r = 0; r < n; ++r) {
    \\  const float v = as_type<float>(gathered[r * 2 + 0]);
    \\  const uint idx = gathered[r * 2 + 1];
    \\  if (v > fv || (v == fv && idx < fi)) { fv = v; fi = idx; }
    \\}
    \\pick[0] = (fi == 0xffffffffu) ? 0 : int(fi);
;

pub const GLOBAL_PICK_U32_SOURCE =
    \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    \\const int l = int(threadgroup_position_in_grid.y);
    \\const int L = int(threadgroups_per_grid.y);
    \\const int n = gathered_shape[0];
    \\float fv = -INFINITY; uint fi = 0xffffffffu;
    \\if (L <= 1) {
    \\  for (int r = int(tid); r < n; r += 256) {
    \\    const float v = as_type<float>(gathered[r * 2 + 0]);
    \\    const uint idx = gathered[r * 2 + 1];
    \\    if (v > fv || (v == fv && idx < fi)) { fv = v; fi = idx; }
    \\  }
    \\} else {
    \\  const int bk = 32;
    \\  const int stride = L * bk;
    \\  const int sz = n / stride;
    \\  const int total = sz * bk;
    \\  for (int k = int(tid); k < total; k += 256) {
    \\    const int rk = k / bk;
    \\    const int b = k - rk * bk;
    \\    const int r = (rk * L + l) * bk + b;
    \\    const float v = as_type<float>(gathered[r * 2 + 0]);
    \\    const uint idx = gathered[r * 2 + 1];
    \\    if (v > fv || (v == fv && idx < fi)) { fv = v; fi = idx; }
    \\  }
    \\}
    \\for (ushort off = 16; off > 0; off >>= 1) {
    \\  const float ov = metal::simd_shuffle_down(fv, off);
    \\  const uint oi = metal::simd_shuffle_down(fi, off);
    \\  if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
    \\}
    \\threadgroup float tv[8];
    \\threadgroup uint ti[8];
    \\if (lane == 0u) { tv[sg] = fv; ti[sg] = fi; }
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (sg == 0u && lane == 0u) {
    \\  float bv = tv[0]; uint bi = ti[0];
    \\  for (int g = 1; g < 8; ++g) if (tv[g] > bv || (tv[g] == bv && ti[g] < bi)) { bv = tv[g]; bi = ti[g]; }
    \\  pick[l] = (bi == 0xffffffffu) ? 0u : bi;
    \\}
;

pub const STITCH_VOCAB_SOURCE =
    \\const int idx = int(thread_position_in_grid.x), l = int(thread_position_in_grid.y);
    \\const int total_u4 = HG * U4G;
    \\if (idx >= total_u4) return;
    \\const int L = gathered_shape[0] / SZ;
    \\const int base_g = HG / SZ, extra = HG % SZ;
    \\const int pad_g = base_g + (extra > 0 ? 1 : 0);
    \\const int split_g = extra * (base_g + 1);
    \\const int g = idx / U4G, u = idx % U4G;
    \\const int rk = g < split_g ? g / (base_g + 1) : extra + (g - split_g) / base_g;
    \\const int g_in_rk = g < split_g ? g % (base_g + 1) : (g - split_g) % base_g;
    \\const device metal::uint4* src = (const device metal::uint4*)gathered;
    \\device metal::uint4* dst = (device metal::uint4*)out;
    \\dst[size_t(l) * total_u4 + idx] = src[(size_t(rk) * L + l) * (pad_g * U4G) + g_in_rk * U4G + u];
;

var local_argmax_fast_def = Def{ .name = "dsv41_local_argmax_fast", .ins = &.{ "logits", "v_off" }, .outs = &.{"out"}, .source = LOCAL_ARGMAX_FAST_SOURCE };
var local_argmax_masked_def = Def{ .name = "dsv41_local_argmax_masked", .ins = &.{ "logits", "v_off", "mask" }, .outs = &.{"out"}, .source = LOCAL_ARGMAX_MASK_SOURCE };
var stitch_vocab_def = Def{ .name = "dsv41_stitch_vocab", .ins = &.{"gathered"}, .outs = &.{"out"}, .source = STITCH_VOCAB_SOURCE };
var markov_pack_def = Def{ .name = "dsv41_markov_pack", .ins = &.{ "part_val", "part_idx", "v_off" }, .outs = &.{"out"}, .source = MARKOV_PACK_SOURCE };
var markov_global_pick_def = Def{ .name = "dsv41_markov_global_pick", .ins = &.{"gathered"}, .outs = &.{"pick"}, .source = MARKOV_GLOBAL_PICK_SOURCE };
var global_pick_u32_def = Def{ .name = "dsv41_global_pick_u32", .ins = &.{"gathered"}, .outs = &.{"pick"}, .source = GLOBAL_PICK_U32_SOURCE };

/// Single-dispatch 128-bit `uint4` stitch of `[size * L, pad_vocab]` `all_gather` shards into `[L, head_grains * 128]`.
pub fn stitchVocab(sc: *Scope, gathered: A, L: usize, head_grains: u32, size: u32) !A {
    const dt = mlx.mlx_array_dtype(gathered);
    const u4_per_grain: usize = switch (dt) {
        .float32 => 32,
        .bfloat16, .float16 => 16,
        else => return error.Dsv41StitchDtype,
    };
    const total_u4 = @as(usize, head_grains) * u4_per_grain;
    const tg: usize = 256;
    const grid_x = (total_u4 + tg - 1) / tg * tg;
    const src = try sc.contiguous(gathered);
    var out: [1]A = undefined;
    try launch(
        sc,
        &stitch_vocab_def,
        &.{src},
        &.{.{ .shape = &.{ ci(L), ci(@as(usize, head_grains) * 128) }, .dt = dt }},
        .{ grid_x, L, 1 },
        .{ tg, 1, 1 },
        &.{ .{ .name = "HG", .v = ci(head_grains) }, .{ .name = "SZ", .v = ci(size) }, .{ .name = "U4G", .v = ci(u4_per_grain) } },
        &.{.{ .name = "T", .dt = dt }},
        &out,
    );
    return out[0];
}

/// Local `(max_val_f32_bits, global_idx)` packed as `[L, 2]` uint32 (`8 B/row`) over a vocab-sharded logits slice,
/// skipping any local vocab slot where `mask[i] != 0` (`.uint8` slice of `[vocab_lo..vocab_hi]`),
/// spread across `BK = 32` threadgroups (`256` threads each) outputting `[L * 32, 2]` uint32.
pub fn localMaxIdxMasked(sc: *Scope, logits: A, vocab_lo: u32, mask: ?A) !A {
    const L = dim(logits, 0);
    const tg: usize = 256;
    const bk: usize = 32;
    const off_i: i32 = @bitCast(vocab_lo);
    const v_off = try sc.astype(try sc.ints(&.{off_i}, &.{1}), .uint32);
    var out: [1]A = undefined;
    if (mask) |mk| {
        try launch(sc, &local_argmax_masked_def, &.{ logits, v_off, mk }, &.{.{ .shape = &.{ ci(L * bk), 2 }, .dt = .uint32 }}, .{ bk * tg, L, 1 }, .{ tg, 1, 1 }, &.{ .{ .name = "TG", .v = ci(tg) }, .{ .name = "BK", .v = ci(bk) } }, &.{}, &out);
    } else {
        try launch(sc, &local_argmax_fast_def, &.{ logits, v_off }, &.{.{ .shape = &.{ ci(L * bk), 2 }, .dt = .uint32 }}, .{ bk * tg, L, 1 }, .{ tg, 1, 1 }, &.{ .{ .name = "TG", .v = ci(tg) }, .{ .name = "BK", .v = ci(bk) } }, &.{}, &out);
    }
    return out[0];
}

/// Reduces `all_gather`'d `[size * rows, 2]` uint32 pairs `(f32_bits, global_idx)` into `out_tokens[0..rows]`.
pub fn reduceGatheredMax(gathered: []const u32, size: usize, rows: usize, out_tokens: []u32) void {
    for (0..rows) |r| {
        var best_v: f32 = -std.math.inf(f32);
        var best_i: u32 = std.math.maxInt(u32);
        for (0..size) |rk| {
            const off = (rk * rows + r) * 2;
            const v: f32 = @bitCast(gathered[off]);
            const idx = gathered[off + 1];
            if (v > best_v or (v == best_v and idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
        if (best_i == std.math.maxInt(u32)) best_i = 0;
        out_tokens[r] = best_i;
    }
}

pub const MarkovPacked = struct { packed_pair: A, conf: A };

/// Sharded Markov step: computes local `(max_val_f32_bits, global_idx)` `[1, 2]` uint32 and `conf` `[1]` f32 without
/// materializing `[1, local_vocab]`. Caller gathers `packed_pair` across ranks and calls `markovPickGlobal`.
pub fn markovStepPack(sc: *Scope, logits: A, head: A, embed: A, prev: A, hout: A, cw: A, k: usize, vocab_lo: u32) !MarkovPacked {
    const tg: usize = 256;
    const v = dim(logits, 1);
    const groups = (v + tg - 1) / tg;
    var o: [4]A = undefined;
    try launch(sc, &markov_row_def, &.{ logits, head, embed, prev, hout, cw, try sc.ints(&.{ci(k)}, &.{1}) }, &.{
        .{ .shape = &.{ 1, 1 }, .dt = .float32 }, .{ .shape = &.{ci(groups)}, .dt = .float32 }, .{ .shape = &.{ci(groups)}, .dt = .int32 }, .{ .shape = &.{1}, .dt = .float32 },
    }, .{ groups * tg, 1, 1 }, .{ tg, 1, 1 }, &.{ .{ .name = "R", .v = ci(dim(head, 1)) }, .{ .name = "TG", .v = ci(tg) }, .{ .name = "WRITE_ROW", .v = 0 } }, &.{ .{ .name = "T", .dt = mlx.mlx_array_dtype(head) }, .{ .name = "HT", .dt = mlx.mlx_array_dtype(hout) } }, &o);
    const off_i: i32 = @bitCast(vocab_lo);
    var packed_out: [1]A = undefined;
    try launch(sc, &markov_pack_def, &.{ o[1], o[2], try sc.astype(try sc.ints(&.{off_i}, &.{1}), .uint32) }, &.{.{ .shape = &.{ 1, 2 }, .dt = .uint32 }}, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &.{}, &.{}, &packed_out);
    return .{ .packed_pair = packed_out[0], .conf = o[3] };
}

/// Reduces `[size, 2]` uint32 `(f32_bits, global_idx)` gathered across ranks to the winning `[1]` int32 token id.
pub fn markovPickGlobal(sc: *Scope, gathered: A) !A {
    var pick: [1]A = undefined;
    try launch(sc, &markov_global_pick_def, &.{gathered}, &.{.{ .shape = &.{1}, .dt = .int32 }}, .{ 1, 1, 1 }, .{ 1, 1, 1 }, &.{}, &.{}, &pick);
    return pick[0];
}

/// Reduces `[size, 2]` uint32 `(f32_bits, global_idx)` gathered across ranks to the winning `[1]` uint32 token id.
pub fn globalPickU32(sc: *Scope, gathered: A) !A {
    return globalPickU32Rows(sc, gathered, 1);
}

pub fn globalPickU32Rows(sc: *Scope, gathered: A, rows: usize) !A {
    if (rows == 0 or mlx.mlx_array_ndim(gathered) != 2 or dim(gathered, 1) != 2) return error.TensorShape;
    if (rows > 1) {
        const g0 = dim(gathered, 0);
        const stride = std.math.mul(usize, rows, 32) catch return error.TensorShape;
        if (g0 == 0 or g0 % stride != 0) return error.TensorShape;
    }
    var pick: [1]A = undefined;
    try launch(sc, &global_pick_u32_def, &.{gathered}, &.{.{ .shape = &.{ci(rows)}, .dt = .uint32 }}, .{ 256, rows, 1 }, .{ 256, 1, 1 }, &.{}, &.{}, &pick);
    return pick[0];
}

// ── hyper-connections ────────────────────────────────────────────────────

/// The split of row `l` of `z` into the output arrays. Accepts either materialized mixes `[L, (2+HC)*HC]` or
/// stream-split partials `[L, ((2+HC)*HC + 1) * (HC + 1)]` produced by `HC_STAGE_FAST_SOURCE` (reducing the
/// `HC` stream partials + `rsqrt` + `base` in simdgroup 0 with zero extra dispatch).
const HC_SPLIT_GLOBAL = "threadgroup float t_zr[64];\n" ++ HC_SPLIT_LOAD;
const HC_SPLIT_LOAD =
    \\const int lane = int(thread_index_in_simdgroup);
    \\const int hc_mix = (2 + HC) * HC;
    \\if (z_shape[1] == (hc_mix + 1) * (HC + 1)) {
    \\  const device float* zp = z + size_t(l) * size_t(z_shape[1]);
    \\  const device float* sp_row = zp + hc_mix * (HC + 1);
    \\  float sq = 0.0f;
    \\  for (int i = 0; i < HC; ++i) sq += sp_row[i];
    \\  const float inv_rms = metal::precise::rsqrt(sq * sp_row[HC] + eps[0]);
    \\  for (int m = int(lane); m < hc_mix; m += 32) {
    \\    const device float* mp = zp + m * (HC + 1);
    \\    float a = 0.0f;
    \\    for (int i = 0; i < HC; ++i) a += mp[i];
    \\    t_zr[m] = a * inv_rms + mp[HC];
    \\  }
    \\} else {
    \\  const device float* zp = z + size_t(l) * hc_mix;
    \\  for (int m = int(lane); m < hc_mix; m += 32) t_zr[m] = zp[m];
    \\}
    \\metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const threadgroup float* zr = t_zr;
    \\#define HC_SPLIT_PRE(i, v) pre[l * HC + (i)] = (v)
    \\#define HC_SPLIT_POST(i, v) post[l * HC + (i)] = (v)
    \\#define HC_SPLIT_COMB(i, v) comb[l * HC * HC + (i)] = (v)
    \\
;
const HC_SPLIT_BODY = hck.HC_SPLIT_BODY;
pub const HC_SPLIT_PART_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const int l = threadgroup_position_in_grid.y;
    \\if (HC == 4) {
    \\  // Assign the first 16 lanes directly to Sinkhorn, then pre and post.
    \\  // Five-float records and 125-float rows only guarantee scalar alignment.
    \\  const uint lane = thread_index_in_simdgroup;
    \\  const device float* zp = z + size_t(l) * 125;
    \\  const float4 sq = *(const device metal::packed_float4*)(zp + 120);
    \\  const float inv = metal::precise::rsqrt((((0.0f + sq.x) + sq.y) + sq.z + sq.w) * zp[124] + eps[0]);
    \\  float v = 0.0f;
    \\  if (lane < 24) {
    \\    const uint m = lane < 16 ? lane + 8 : lane - 16;
    \\    const device float* mp = zp + m * 5;
    \\    const float4 p = *(const device metal::packed_float4*)mp;
    \\    v = (((0.0f + p.x) + p.y) + p.z + p.w) * inv + mp[4];
    \\  }
    \\  const float e = eps[1];
    \\  if (lane >= 16 && lane < 20) pre[l * 4 + lane - 16] = 1.0f / (1.0f + metal::precise::exp(-v)) + e;
    \\  if (lane >= 20 && lane < 24) post[l * 4 + lane - 20] = 2.0f / (1.0f + metal::precise::exp(-v));
    \\  const ushort a = (lane & 15) / 4, b = lane % 4;
    \\  float mx = metal::simd_shuffle(v, a * HC);
    \\  for (ushort k = 1; k < HC; ++k) mx = metal::max(mx, metal::simd_shuffle(v, a * HC + k));
    \\  v = metal::precise::exp(v - mx);
    \\  float sm = 0.0f;
    \\  for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, a * HC + k);
    \\  v = v / sm + e;
    \\  for (int t = 0; t < 2 * ITERS - 1; ++t) {
    \\    const bool rows = t % 2 == 1;
    \\    sm = 0.0f;
    \\    for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, rows ? a * HC + k : k * HC + b);
    \\    v = v / (sm + e);
    \\  }
    \\  if (lane < 16) comb[l * 16 + lane] = v;
    \\  return;
    \\}
++ "\n" ++ HC_SPLIT_GLOBAL ++ HC_SPLIT_BODY;

/// Fast decode-width plain hyper-connection stage (`HC = 4, MIX = 24, D <= 8192, D % 4 == 0`):
/// splits the 24 mixes across the 4 streams (`96` TGs, 1 mix x 1 stream per TG + `RBLK` norm TGs, `256` threads/TG)
/// with coalesced `float4` loads and multi-row `fn` weight reuse (`RBLK <= 8`), writing compact stream partials
/// `[L, 125]` reduced inside the downstream riding HC split (`HC_SPLIT_GLOBAL`) with zero extra dispatch.
pub const HC_STAGE_FAST_SOURCE: [:0]const u8 =
    \\threadgroup float t_m[8][8];
    \\// Inline both widths so the compiler sees constant chunk counts and can promote hv.
    \\auto stage = [&](int L, int D, int chunks) __attribute__((always_inline)) {
++ "\n" ++ HC_STAGE_FAST_BODY ++ "\n" ++
    \\};
    \\if (x_shape[2] == 5120) stage(x_shape[0], 5120, 5);
    \\else stage(x_shape[0], x_shape[2], 8);
;

const HC_STAGE_FAST_BODY: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint role = threadgroup_position_in_grid.x;
    \\const int l0 = int(threadgroup_position_in_grid.y) * RBLK;
    \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int nr = metal::min(RBLK, L - l0);
    \\if (int(role) < RBLK) {
    \\  const int l = l0 + int(role);
    \\  if (l >= L) return;
    \\  const device T* xr = x + size_t(l) * 4 * D;
    \\  const float4 cp = dsv41_ld4(cpre + l * 4);
    \\  float ss = 0.0f, sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
    \\  T hv[8][4];
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < chunks; ++c) {
    \\    const int d = int(tid) * 4 + c * 1024;
    \\    if (d < D) {
    \\      const metal::vec<T, 4> x0 = *(const device metal::vec<T, 4>*)(xr + d);
    \\      const metal::vec<T, 4> x1 = *(const device metal::vec<T, 4>*)(xr + D + d);
    \\      const metal::vec<T, 4> x2 = *(const device metal::vec<T, 4>*)(xr + 2 * D + d);
    \\      const metal::vec<T, 4> x3 = *(const device metal::vec<T, 4>*)(xr + 3 * D + d);
    \\      #pragma clang loop unroll(full)
    \\      for (int k = 0; k < 4; ++k) {
    \\        const float v0 = float(x0[k]), v1 = float(x1[k]), v2 = float(x2[k]), v3 = float(x3[k]);
    \\        if (RBLK != 1) {
    \\          sq0 = metal::fma(v0, v0, sq0);
    \\          sq1 = metal::fma(v1, v1, sq1);
    \\          sq2 = metal::fma(v2, v2, sq2);
    \\          sq3 = metal::fma(v3, v3, sq3);
    \\        }
    \\        const T h = T(cp[0] * v0 + cp[1] * v1 + cp[2] * v2 + cp[3] * v3);
    \\        hv[c][k] = h;
    \\        ss += float(h) * float(h);
    \\      }
    \\    }
    \\  }
    \\  ss = metal::simd_sum(ss);
    \\  if (RBLK != 1) {
    \\    sq0 = metal::simd_sum(sq0); sq1 = metal::simd_sum(sq1); sq2 = metal::simd_sum(sq2); sq3 = metal::simd_sum(sq3);
    \\    if (lane == 0u) { t_m[1][sg] = sq0; t_m[2][sg] = sq1; t_m[3][sg] = sq2; t_m[4][sg] = sq3; }
    \\  }
    \\  if (lane == 0u) t_m[0][sg] = ss;
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float tot = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int g = 0; g < 8; ++g) tot += t_m[0][g];
    \\  const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < chunks; ++c) {
    \\    const int d = int(tid) * 4 + c * 1024;
    \\    if (d < D) {
    \\      const metal::vec<T, 4> wv = *(const device metal::vec<T, 4>*)(w + d);
    \\      metal::vec<T, 4> ov;
    \\      #pragma clang loop unroll(full)
    \\      for (int k = 0; k < 4; ++k) ov[k] = wv[k] * T(float(hv[c][k]) * inv);
    \\      *(device metal::vec<T, 4>*)(h_out + size_t(l) * D + d) = ov;
    \\    }
    \\  }
    \\  if (RBLK != 1 && tid < 4u) {
    \\    float s = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int g = 0; g < 8; ++g) s += t_m[1 + tid][g];
    \\    z_part[size_t(l) * 125 + 24 * 5 + int(tid)] = s;
    \\  } else if (tid == 4u) {
    \\    z_part[size_t(l) * 125 + 24 * 5 + 4] = 1.0f / float(4 * D);
    \\  }
    \\  return;
    \\}
    \\const int idx = int(role) - RBLK;
    \\const int m = idx >> 2, i = idx & 3;
    \\const device float* fr = fn + (size_t(m) * 4 + i) * D;
    \\if (RBLK == 1) {
    \\  const device T* xr = x + (size_t(l0) * 4 + i) * D;
    \\  float dd = 0.0f, sq = 0.0f;
    \\  for (int d = int(tid) * 4; d < D; d += 1024) {
    \\    const float4 fv = *(const device float4*)(fr + d);
    \\    const metal::vec<T, 4> xv = *(const device metal::vec<T, 4>*)(xr + d);
    \\    const float x0 = float(xv[0]), x1 = float(xv[1]), x2 = float(xv[2]), x3 = float(xv[3]);
    \\    if (m == 0) {
    \\      sq = metal::fma(x0, x0, sq); sq = metal::fma(x1, x1, sq);
    \\      sq = metal::fma(x2, x2, sq); sq = metal::fma(x3, x3, sq);
    \\    }
    \\    dd = metal::fma(x0, fv[0], dd);
    \\    dd = metal::fma(x1, fv[1], dd);
    \\    dd = metal::fma(x2, fv[2], dd);
    \\    dd = metal::fma(x3, fv[3], dd);
    \\  }
    \\  if (m == 0) {
    \\    sq = metal::simd_sum(sq);
    \\    if (lane == 0u) t_m[1][sg] = sq;
    \\  }
    \\  dd = metal::simd_sum(dd);
    \\  if (lane == 0u) t_m[0][sg] = dd;
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (m == 0 && tid == 0) {
    \\    float a = 0.0f;
    \\    for (int g = 0; g < 8; ++g) a += t_m[1][g];
    \\    z_part[size_t(l0) * 125 + 24 * 5 + i] = a;
    \\  }
    \\  if (tid == 0u) {
    \\    float a = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int g = 0; g < 8; ++g) a += t_m[0][g];
    \\    const float sc = scale[m < 4 ? 0 : (m < 8 ? 1 : 2)];
    \\    z_part[size_t(l0) * 125 + m * 5 + i] = a * sc;
    \\    if (i == 0) z_part[size_t(l0) * 125 + m * 5 + 4] = base[m];
    \\  }
    \\  return;
    \\}
    \\float dd[8];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < 8; ++r) dd[r] = 0.0f;
    \\for (int d = int(tid) * 4; d < D; d += 1024) {
    \\  const float4 fv = *(const device float4*)(fr + d);
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < 8; ++r) {
    \\    if (r < RBLK && l0 + r < L) {
    \\      const metal::vec<T, 4> xv = *(const device metal::vec<T, 4>*)(x + (size_t(l0 + r) * 4 + i) * D + d);
    \\      const float x0 = float(xv[0]), x1 = float(xv[1]), x2 = float(xv[2]), x3 = float(xv[3]);
    \\      dd[r] = metal::fma(x0, fv[0], dd[r]);
    \\      dd[r] = metal::fma(x1, fv[1], dd[r]);
    \\      dd[r] = metal::fma(x2, fv[2], dd[r]);
    \\      dd[r] = metal::fma(x3, fv[3], dd[r]);
    \\    }
    \\  }
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < 8; ++r) {
    \\  if (r < RBLK && l0 + r < L) {
    \\    const float v = metal::simd_sum(dd[r]);
    \\    if (lane == 0u) t_m[r][sg] = v;
    \\  }
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (int(tid) < nr) {
    \\  const int r = int(tid);
    \\  float a = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int g = 0; g < 8; ++g) a += t_m[r][g];
    \\  const float sc = scale[m < 4 ? 0 : (m < 8 ? 1 : 2)];
    \\  z_part[size_t(l0 + r) * 125 + m * 5 + i] = a * sc;
    \\  if (i == 0) z_part[size_t(l0 + r) * 125 + m * 5 + 4] = base[m];
    \\}
;

var hc_stage_fast_def = Def{ .name = "dsv41_hc_stage_fast", .ins = &.{ "x", "fn", "w", "cpre", "scale", "base", "eps" }, .outs = &.{ "h_out", "z_part" }, .source = HC_STAGE_FAST_SOURCE, .header = VEC_LOAD_HEADER };

/// Fast decode-width expanded hyper-connection stage (`HC = 4, MIX = 24, D <= 8192, D % 4 == 0`):
/// fuses `hcExpand(x, y, post, comb) -> x1_out` with `hcStageFast(x1_out, cpre, norm_w, hw, eps)`, eliminating the
/// separate `hc_expand_v4_fp32` dispatch and `[L, 4, D]` DRAM roundtrip.
/// Splits the 24 mixes across 4 D-quarters (`96` TGs) so each TG reads `(x0..x3, y)` once for all 4 streams (4x less
/// L2 input traffic) and writes the 4 quarter partials into `z_part[m*5 + 0..3]` for `HC_SPLIT_GLOBAL` to sum.
pub const HC_STAGE_FAST_EX_SOURCE: [:0]const u8 =
    \\threadgroup float t_m[8][8];
    \\auto stage = [&](int L, int D, int chunks) __attribute__((always_inline)) {
++ "\n" ++ HC_STAGE_FAST_EX_BODY ++ "\n" ++
    \\};
    \\if (x_shape[2] == 5120) stage(x_shape[0], 5120, 5);
    \\else stage(x_shape[0], x_shape[2], 8);
;

const HC_STAGE_FAST_EX_BODY: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint role = threadgroup_position_in_grid.x;
    \\const int l0 = int(threadgroup_position_in_grid.y) * RBLK;
    \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int nr = metal::min(RBLK, L - l0);
    \\if (int(role) < RBLK) {
    \\  const int l = l0 + int(role);
    \\  if (l >= L) return;
    \\  const device T* xr = x + size_t(l) * 4 * D;
    \\  const device T* yr = y + size_t(l) * D;
    \\  device T* x1r = x1_out + size_t(l) * 4 * D;
    \\  const float4 cp = dsv41_ld4(cpre + l * 4);
    \\  const float4 po = dsv41_ld4(post + l * 4);
    \\  const float4 cb0 = *(const device float4*)(comb + l * 16 + 0);
    \\  const float4 cb1 = *(const device float4*)(comb + l * 16 + 4);
    \\  const float4 cb2 = *(const device float4*)(comb + l * 16 + 8);
    \\  const float4 cb3 = *(const device float4*)(comb + l * 16 + 12);
    \\  float ss = 0.0f, sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
    \\  T hv[8][4];
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < chunks; ++c) {
    \\    const int d = int(tid) * 4 + c * 1024;
    \\    if (d < D) {
    \\      const metal::vec<T, 4> x0 = *(const device metal::vec<T, 4>*)(xr + d);
    \\      const metal::vec<T, 4> x1 = *(const device metal::vec<T, 4>*)(xr + D + d);
    \\      const metal::vec<T, 4> x2 = *(const device metal::vec<T, 4>*)(xr + 2 * D + d);
    \\      const metal::vec<T, 4> x3 = *(const device metal::vec<T, 4>*)(xr + 3 * D + d);
    \\      const metal::vec<T, 4> yv = *(const device metal::vec<T, 4>*)(yr + d);
    \\      metal::vec<T, 4> n0, n1, n2, n3;
    \\      #pragma clang loop unroll(full)
    \\      for (int k = 0; k < 4; ++k) {
    \\        const float u0 = float(x0[k]), u1 = float(x1[k]), u2 = float(x2[k]), u3 = float(x3[k]), yf = float(yv[k]);
    \\        const T e0 = T(po[0] * yf + ((cb0[0] * u0 + cb1[0] * u1) + (cb2[0] * u2 + cb3[0] * u3)));
    \\        const T e1 = T(po[1] * yf + ((cb0[1] * u0 + cb1[1] * u1) + (cb2[1] * u2 + cb3[1] * u3)));
    \\        const T e2 = T(po[2] * yf + ((cb0[2] * u0 + cb1[2] * u1) + (cb2[2] * u2 + cb3[2] * u3)));
    \\        const T e3 = T(po[3] * yf + ((cb0[3] * u0 + cb1[3] * u1) + (cb2[3] * u2 + cb3[3] * u3)));
    \\        n0[k] = e0; n1[k] = e1; n2[k] = e2; n3[k] = e3;
    \\        const float v0 = float(e0), v1 = float(e1), v2 = float(e2), v3 = float(e3);
    \\        sq0 = metal::fma(v0, v0, sq0);
    \\        sq1 = metal::fma(v1, v1, sq1);
    \\        sq2 = metal::fma(v2, v2, sq2);
    \\        sq3 = metal::fma(v3, v3, sq3);
    \\        const T h = T(cp[0] * v0 + cp[1] * v1 + cp[2] * v2 + cp[3] * v3);
    \\        hv[c][k] = h;
    \\        ss += float(h) * float(h);
    \\      }
    \\      *(device metal::vec<T, 4>*)(x1r + d) = n0;
    \\      *(device metal::vec<T, 4>*)(x1r + D + d) = n1;
    \\      *(device metal::vec<T, 4>*)(x1r + 2 * D + d) = n2;
    \\      *(device metal::vec<T, 4>*)(x1r + 3 * D + d) = n3;
    \\    }
    \\  }
    \\  ss = metal::simd_sum(ss);
    \\  sq0 = metal::simd_sum(sq0); sq1 = metal::simd_sum(sq1); sq2 = metal::simd_sum(sq2); sq3 = metal::simd_sum(sq3);
    \\  if (lane == 0u) { t_m[0][sg] = ss; t_m[1][sg] = sq0; t_m[2][sg] = sq1; t_m[3][sg] = sq2; t_m[4][sg] = sq3; }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float tot = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int g = 0; g < 8; ++g) tot += t_m[0][g];
    \\  const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < chunks; ++c) {
    \\    const int d = int(tid) * 4 + c * 1024;
    \\    if (d < D) {
    \\      const metal::vec<T, 4> wv = *(const device metal::vec<T, 4>*)(w + d);
    \\      metal::vec<T, 4> ov;
    \\      #pragma clang loop unroll(full)
    \\      for (int k = 0; k < 4; ++k) ov[k] = wv[k] * T(float(hv[c][k]) * inv);
    \\      *(device metal::vec<T, 4>*)(h_out + size_t(l) * D + d) = ov;
    \\    }
    \\  }
    \\  if (tid < 4u) {
    \\    float s = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int g = 0; g < 8; ++g) s += t_m[1 + tid][g];
    \\    z_part[size_t(l) * 125 + 24 * 5 + int(tid)] = s;
    \\  } else if (tid == 4u) {
    \\    z_part[size_t(l) * 125 + 24 * 5 + 4] = 1.0f / float(4 * D);
    \\  }
    \\  return;
    \\}
    \\const int idx = int(role) - RBLK;
    \\const int m = idx >> 2, q = idx & 3;
    \\const int q_vecs = (D / 4 + 3) / 4;
    \\const int d_lo = q * q_vecs * 4;
    \\const int d_hi = metal::min(D, (q + 1) * q_vecs * 4);
    \\const device float* fr = fn + size_t(m) * 4 * D;
    \\if (RBLK == 1) {
    \\  const device T* xr = x + size_t(l0) * 4 * D;
    \\  const device T* yr = y + size_t(l0) * D;
    \\  const float4 po = dsv41_ld4(post + l0 * 4);
    \\  const float4 cb0 = *(const device float4*)(comb + l0 * 16 + 0);
    \\  const float4 cb1 = *(const device float4*)(comb + l0 * 16 + 4);
    \\  const float4 cb2 = *(const device float4*)(comb + l0 * 16 + 8);
    \\  const float4 cb3 = *(const device float4*)(comb + l0 * 16 + 12);
    \\  float dd = 0.0f;
    \\  for (int d = d_lo + int(tid) * 4; d < d_hi; d += 1024) {
    \\    const float4 fv0 = *(const device float4*)(fr + d);
    \\    const float4 fv1 = *(const device float4*)(fr + D + d);
    \\    const float4 fv2 = *(const device float4*)(fr + 2 * D + d);
    \\    const float4 fv3 = *(const device float4*)(fr + 3 * D + d);
    \\    const metal::vec<T, 4> x0 = *(const device metal::vec<T, 4>*)(xr + d);
    \\    const metal::vec<T, 4> x1 = *(const device metal::vec<T, 4>*)(xr + D + d);
    \\    const metal::vec<T, 4> x2 = *(const device metal::vec<T, 4>*)(xr + 2 * D + d);
    \\    const metal::vec<T, 4> x3 = *(const device metal::vec<T, 4>*)(xr + 3 * D + d);
    \\    const metal::vec<T, 4> yv = *(const device metal::vec<T, 4>*)(yr + d);
    \\    #pragma clang loop unroll(full)
    \\    for (int k = 0; k < 4; ++k) {
    \\      const float u0 = float(x0[k]), u1 = float(x1[k]), u2 = float(x2[k]), u3 = float(x3[k]), yf = float(yv[k]);
    \\      const float e0 = float(T(po.x * yf + ((cb0.x * u0 + cb1.x * u1) + (cb2.x * u2 + cb3.x * u3))));
    \\      const float e1 = float(T(po.y * yf + ((cb0.y * u0 + cb1.y * u1) + (cb2.y * u2 + cb3.y * u3))));
    \\      const float e2 = float(T(po.z * yf + ((cb0.z * u0 + cb1.z * u1) + (cb2.z * u2 + cb3.z * u3))));
    \\      const float e3 = float(T(po.w * yf + ((cb0.w * u0 + cb1.w * u1) + (cb2.w * u2 + cb3.w * u3))));
    \\      dd = metal::fma(e0, fv0[k], metal::fma(e1, fv1[k], metal::fma(e2, fv2[k], metal::fma(e3, fv3[k], dd))));
    \\    }
    \\  }
    \\  dd = metal::simd_sum(dd);
    \\  if (lane == 0u) t_m[0][sg] = dd;
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (tid == 0u) {
    \\    float a = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int g = 0; g < 8; ++g) a += t_m[0][g];
    \\    const float sc = scale[m < 4 ? 0 : (m < 8 ? 1 : 2)];
    \\    z_part[size_t(l0) * 125 + m * 5 + q] = a * sc;
    \\    if (q == 0) z_part[size_t(l0) * 125 + m * 5 + 4] = base[m];
    \\  }
    \\  return;
    \\}
    \\float dd[8];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < 8; ++r) dd[r] = 0.0f;
    \\for (int d = d_lo + int(tid) * 4; d < d_hi; d += 1024) {
    \\  const float4 fv0 = *(const device float4*)(fr + d);
    \\  const float4 fv1 = *(const device float4*)(fr + D + d);
    \\  const float4 fv2 = *(const device float4*)(fr + 2 * D + d);
    \\  const float4 fv3 = *(const device float4*)(fr + 3 * D + d);
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < 8; ++r) {
    \\    if (r < RBLK && l0 + r < L) {
    \\      // Uniform coefficient loads avoid a separate threadgroup staging barrier.
    \\      const float4 po = dsv41_ld4(post + (l0 + r) * 4);
    \\      const float4 cb0 = *(const device float4*)(comb + (l0 + r) * 16 + 0);
    \\      const float4 cb1 = *(const device float4*)(comb + (l0 + r) * 16 + 4);
    \\      const float4 cb2 = *(const device float4*)(comb + (l0 + r) * 16 + 8);
    \\      const float4 cb3 = *(const device float4*)(comb + (l0 + r) * 16 + 12);
    \\      const device T* xr = x + size_t(l0 + r) * 4 * D + d;
    \\      const metal::vec<T, 4> x0 = *(const device metal::vec<T, 4>*)(xr);
    \\      const metal::vec<T, 4> x1 = *(const device metal::vec<T, 4>*)(xr + D);
    \\      const metal::vec<T, 4> x2 = *(const device metal::vec<T, 4>*)(xr + 2 * D);
    \\      const metal::vec<T, 4> x3 = *(const device metal::vec<T, 4>*)(xr + 3 * D);
    \\      const metal::vec<T, 4> yv = *(const device metal::vec<T, 4>*)(y + size_t(l0 + r) * D + d);
    \\      #pragma clang loop unroll(full)
    \\      for (int k = 0; k < 4; ++k) {
    \\        const float u0 = float(x0[k]), u1 = float(x1[k]), u2 = float(x2[k]), u3 = float(x3[k]), yf = float(yv[k]);
    \\        const float e0 = float(T(po.x * yf + ((cb0.x * u0 + cb1.x * u1) + (cb2.x * u2 + cb3.x * u3))));
    \\        const float e1 = float(T(po.y * yf + ((cb0.y * u0 + cb1.y * u1) + (cb2.y * u2 + cb3.y * u3))));
    \\        const float e2 = float(T(po.z * yf + ((cb0.z * u0 + cb1.z * u1) + (cb2.z * u2 + cb3.z * u3))));
    \\        const float e3 = float(T(po.w * yf + ((cb0.w * u0 + cb1.w * u1) + (cb2.w * u2 + cb3.w * u3))));
    \\        dd[r] = metal::fma(e0, fv0[k], metal::fma(e1, fv1[k], metal::fma(e2, fv2[k], metal::fma(e3, fv3[k], dd[r]))));
    \\      }
    \\    }
    \\  }
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < 8; ++r) {
    \\  if (r < RBLK && l0 + r < L) {
    \\    const float v = metal::simd_sum(dd[r]);
    \\    if (lane == 0u) t_m[r][sg] = v;
    \\  }
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (int(tid) < nr) {
    \\  const int r = int(tid);
    \\  float a = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int g = 0; g < 8; ++g) a += t_m[r][g];
    \\  const float sc = scale[m < 4 ? 0 : (m < 8 ? 1 : 2)];
    \\  z_part[size_t(l0 + r) * 125 + m * 5 + q] = a * sc;
    \\  if (q == 0) z_part[size_t(l0 + r) * 125 + m * 5 + 4] = base[m];
    \\}
;

var hc_stage_fast_ex_def = Def{ .name = "dsv41_hc_stage_fast_ex", .ins = &.{ "x", "y", "post", "comb", "cpre", "w", "fn", "scale", "base", "eps" }, .outs = &.{ "h_out", "z_part", "x1_out" }, .source = HC_STAGE_FAST_EX_SOURCE, .header = VEC_LOAD_HEADER };
var hc_split_part_def = Def{ .name = "dsv41_hc_split_part", .ins = &.{ "z", "eps" }, .outs = &.{ "pre", "post", "comb" }, .source = HC_SPLIT_PART_SOURCE };

pub fn hcStageFastFits(x: A, hw: HcWeights) bool {
    const D = dim(x, 2);
    const dt = mlx.mlx_array_dtype(x);
    return (dt == .bfloat16 or dt == .float32) and dim(x, 1) == 4 and dim(hw.fn_w, 0) == 24 and D > 0 and D % 4 == 0 and D <= 8192;
}

/// Fast plain decode hyper-connection stage (`ex == null`): returns `h` `[L, D]` and stream partials `z` `[L, 125]`.
pub fn hcStageFast(sc: *Scope, x: A, cpre: A, norm_w: A, hw: HcWeights, eps: A) !HcStaged {
    const L = dim(x, 0);
    const D = dim(x, 2);
    const dt = mlx.mlx_array_dtype(x);
    const rblk: usize = @min(L, 8);
    const l_tgs = (L + rblk - 1) / rblk;
    const tgs_x = rblk + 96;
    var o: [2]A = undefined;
    try launch(sc, &hc_stage_fast_def, &.{ x, hw.fn_w, norm_w, cpre, hw.scale, hw.base, eps }, &.{
        .{ .shape = &.{ ci(L), ci(D) }, .dt = dt },
        .{ .shape = &.{ ci(L), 125 }, .dt = .float32 },
    }, .{ tgs_x * 256, l_tgs, 1 }, .{ 256, 1, 1 }, &.{.{ .name = "RBLK", .v = ci(rblk) }}, &.{.{ .name = "T", .dt = dt }}, &o);
    return .{ .h = o[0], .z = o[1], .x1 = x };
}

/// Fast decode-width expanded hyper-connection stage (`ex != null`): fuses `hcExpand(x, y, post, comb) -> x1` with
/// `hcStageFast(x1, cpre, norm_w, hw, eps)`, returning `h` `[L, D]`, stream partials `z` `[L, 125]`, and `x1` `[L, 4, D]`.
pub fn hcStageFastEx(sc: *Scope, x: A, y_in: A, post: A, comb: A, cpre: A, norm_w: A, hw: HcWeights, eps: A) !HcStaged {
    const L = dim(x, 0);
    const D = dim(x, 2);
    const dt = mlx.mlx_array_dtype(x);
    const y = try sc.astype(y_in, dt);
    const rblk: usize = @min(L, 8);
    const l_tgs = (L + rblk - 1) / rblk;
    const tgs_x = rblk + 96;
    var o: [3]A = undefined;
    try launch(sc, &hc_stage_fast_ex_def, &.{ x, y, post, comb, cpre, norm_w, hw.fn_w, hw.scale, hw.base, eps }, &.{
        .{ .shape = &.{ ci(L), ci(D) }, .dt = dt },
        .{ .shape = &.{ ci(L), 125 }, .dt = .float32 },
        .{ .shape = &.{ ci(L), 4, ci(D) }, .dt = dt },
    }, .{ tgs_x * 256, l_tgs, 1 }, .{ 256, 1, 1 }, &.{.{ .name = "RBLK", .v = ci(rblk) }}, &.{.{ .name = "T", .dt = dt }}, &o);
    return .{ .h = o[0], .z = o[1], .x1 = o[2] };
}

pub const hc_tg_widest = hck.hc_tg_widest;
pub const HcMixTile = hck.HcMixTile;
pub const HcWeights = hck.HcWeights;
pub const HcSplit = hck.HcSplit;
pub const HcStaged = hck.HcStaged;
pub const HcPrev = hck.HcPrev;
pub const HcExpand = hck.HcExpand;

pub fn hcEps(sc: *Scope, rms_eps: f32, hc_eps: f32) !A {
    return f32Const(sc, &.{ rms_eps, hc_eps });
}

/// The arrays `xs` a shared kernel launch made, kept by the scope; a failed keep frees the rest.
fn keepAll(sc: *Scope, xs: []const A) !void {
    for (xs, 0..) |x, i| {
        _ = sc.keep(x) catch |e| {
            for (xs[i + 1 ..]) |rest| _ = mlx.mlx_array_free(rest);
            return e;
        };
    }
}

/// A decode-width stage: `h = rms(collapse(x, cpre))` and the mixes `z` `[L, mix]` of `x` (of the expanded stream
/// with `ex`, returned as `x1`).
pub fn hcStage(sc: *Scope, x: A, ex: ?HcExpand, cpre: A, norm_w: A, hw: HcWeights, eps: A) !HcStaged {
    const dt = mlx.mlx_array_dtype(x);
    var e = ex;
    if (e) |*v| v.y = try sc.astype(v.y, dt);
    const r = try hck.stage(sc.s, dt, x, e, cpre, norm_w, hw, eps);
    try keepAll(sc, if (ex != null) &.{ r.h, r.z, r.x1 } else &.{ r.h, r.z });
    return r;
}

/// The split of mixes `z` `[L, (2 + hc) * hc]` (scale and base already applied), or stream partials `[L, ((2+hc)*hc+1)*(hc+1)]`.
pub fn hcSplitZ(sc: *Scope, z: A, hc: usize, iters: usize, eps: A) !HcSplit {
    const mix = (2 + hc) * hc;
    if (dim(z, 1) == (mix + 1) * (hc + 1)) {
        const L = dim(z, 0);
        var o: [3]A = undefined;
        try launch(sc, &hc_split_part_def, &.{ z, eps }, &.{
            .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
            .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
            .{ .shape = &.{ ci(L), ci(hc), ci(hc) }, .dt = .float32 },
        }, .{ 32, L, 1 }, .{ 32, 1, 1 }, &.{ .{ .name = "HC", .v = ci(hc) }, .{ .name = "ITERS", .v = ci(iters) } }, &.{}, &o);
        return .{ .pre = o[0], .post = o[1], .comb = o[2] };
    }
    const r = try hck.splitZ(sc.s, z, hc, iters, eps);
    try keepAll(sc, &.{ r.pre, r.post, r.comb });
    return r;
}

pub const SEG_FFN_IN_HEADER: [:0]const u8 =
    \\inline void dsv41_seg_release() {
    \\  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\  threadgroup_barrier(metal::mem_flags::mem_device);
    \\}
    \\inline void dsv41_seg_acquire() {
    \\  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\}
    \\#if __METAL_VERSION__ >= 320
    \\inline uint dsv41_seg_read_u32(const device uint* p, uint i) {
    \\  return ((const device coherent(device) uint*)p)[i];
    \\}
    \\inline void dsv41_seg_write_u32(device uint* p, uint i, uint v) {
    \\  ((device coherent(device) uint*)p)[i] = v;
    \\}
    \\#else
    \\inline uint dsv41_seg_read_u32(const device uint* p, uint i) {
    \\  return atomic_load_explicit((device atomic_uint*)(p + i), metal::memory_order_relaxed);
    \\}
    \\inline void dsv41_seg_write_u32(device uint* p, uint i, uint v) {
    \\  atomic_store_explicit((device atomic_uint*)(p + i), v, metal::memory_order_relaxed);
    \\}
    \\#endif
    \\inline float dsv41_seg_read_f32(const device float* p, uint i) {
    \\  return as_type<float>(dsv41_seg_read_u32((const device uint*)p, i));
    \\}
    \\inline void dsv41_seg_write_f32(device float* p, uint i, float v) {
    \\  dsv41_seg_write_u32((device uint*)p, i, as_type<uint>(v));
    \\}
;

const SEG_FFN_IN_BODY: [:0]const u8 =
    \\const int MIX = (2 + HC) * HC;
    \\const int PL = MIX + 1;
    \\const int NCH = D / 8;
    \\const int NC = D / 512;
    \\const int W = D / P;
    \\const int tg = int(threadgroup_position_in_grid.x);
    \\#if defined(SEG_RG_CAP)
    \\const int NRT = (E + 7) / 8;
    \\if (tg >= P + NRT) return;
    \\#else
    \\const int NRT = G * ((R + RG - 1) / RG);
    \\#endif
    \\const int TH = RG * NCH * 4;
    \\const int tid = int(thread_index_in_threadgroup);
    \\const uint lane = thread_index_in_simdgroup;
    \\const int sg = int(simdgroup_index_in_threadgroup);
    \\#ifdef SEG_TGM4_CAP
    \\threadgroup float4 tgm4[SEG_TGM4_CAP];
    \\#elif defined(SUSHI_METALLIB)
    \\threadgroup float4 tgm4[2040];
    \\#else
    \\const int T0 = TH + 16 * RG;
    \\const int T1 = R * PL;
    \\const int T2 = 2 * R * E;
    \\const int TGM = (T0 > T1 ? (T0 > T2 ? T0 : T2) : (T1 > T2 ? T1 : T2));
    \\threadgroup float4 tgm4[(TGM + 3) / 4];
    \\#endif
    \\threadgroup float* tgm = (threadgroup float*)tgm4;
    \\threadgroup uint last;
    \\const bool is_mix = tg < P;
    \\
    \\if (is_mix) {
    \\  const int d = tg * W + 4 * int(lane);
    \\  const int m0 = sg * (MIX / 8);
    \\#if defined(SEG_RG_CAP)
    \\#if SEG_EXPAND
    \\  if (sg == 0) {
    \\    const auto po = spost;
    \\    const auto cb = scomb;
    \\    float sv[4][4];
    \\    for (int j = 0; j < 4; ++j) {
    \\      const uint2 v = *(const device uint2*)(x + (size_t)j * D + d);
    \\      sv[j][0] = as_type<float>(v.x << 16);
    \\      sv[j][1] = as_type<float>(v.x & 0xffff0000u);
    \\      sv[j][2] = as_type<float>(v.y << 16);
    \\      sv[j][3] = as_type<float>(v.y & 0xffff0000u);
    \\    }
    \\    const uint2 yw = *(const device uint2*)(y + d);
    \\    const float yv[4] = {as_type<float>(yw.x << 16), as_type<float>(yw.x & 0xffff0000u), as_type<float>(yw.y << 16), as_type<float>(yw.y & 0xffff0000u)};
    \\    uint2 packed[4];
    \\    for (int i = 0; i < 4; ++i) {
    \\      uint bits[4];
    \\      for (int c = 0; c < 4; ++c) {
    \\        float a = 0.0f;
    \\        for (int j = 0; j < 4; ++j) a = metal::fma(cb[j * 4 + i], sv[j][c], a);
    \\        const T o = T(metal::fma(po[i], yv[c], a));
    \\        tgm[(4 * i + c) * 32 + lane] = float(o);
    \\        bits[c] = uint(as_type<ushort>(o));
    \\      }
    \\      packed[i] = uint2(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16));
    \\    }
    \\    for (int i = 0; i < 4; ++i) *(device uint2*)(x1 + (size_t)i * D + d) = packed[i];
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\#endif
    \\  float dd[3] = {0.0f, 0.0f, 0.0f};
    \\  float s2 = 0.0f;
    \\  for (int i = 0; i < 4; ++i) {
    \\#if SEG_EXPAND
    \\    const float x0 = tgm[(4 * i + 0) * 32 + lane];
    \\    const float x1v = tgm[(4 * i + 1) * 32 + lane];
    \\    const float x2 = tgm[(4 * i + 2) * 32 + lane];
    \\    const float x3 = tgm[(4 * i + 3) * 32 + lane];
    \\#else
    \\    const uint2 xv = *(const device uint2*)(x + (size_t)i * D + d);
    \\    const float x0 = as_type<float>(xv.x << 16);
    \\    const float x1v = as_type<float>(xv.x & 0xffff0000u);
    \\    const float x2 = as_type<float>(xv.y << 16);
    \\    const float x3 = as_type<float>(xv.y & 0xffff0000u);
    \\#endif
    \\    if (sg == 0) {
    \\      s2 = metal::fma(x0, x0, s2);
    \\      s2 = metal::fma(x1v, x1v, s2);
    \\      s2 = metal::fma(x2, x2, s2);
    \\      s2 = metal::fma(x3, x3, s2);
    \\    }
    \\    for (int a = 0; a < 3; ++a) {
    \\      const float4 fv = *(const device float4*)(fn + (size_t)(m0 + a) * (4 * D) + i * D + d);
    \\      dd[a] = metal::fma(x0, fv.x, dd[a]);
    \\      dd[a] = metal::fma(x1v, fv.y, dd[a]);
    \\      dd[a] = metal::fma(x2, fv.z, dd[a]);
    \\      dd[a] = metal::fma(x3, fv.w, dd[a]);
    \\    }
    \\  }
    \\  for (int a = 0; a < 3; ++a) {
    \\    const float t = metal::simd_sum(dd[a]);
    \\    if (lane == 0) dsv41_seg_write_f32(parts, uint((size_t)tg * PL + m0 + a), t);
    \\  }
    \\  if (sg == 0) {
    \\    const float t = metal::simd_sum(s2);
    \\    if (lane == 0) dsv41_seg_write_f32(parts, uint((size_t)tg * PL + MIX), t);
    \\  }
    \\#else
    \\#ifdef SUSHI_METALLIB
    \\  float4 f[3][4];
    \\#else
    \\  float4 f[MIX / 8][HC];
    \\#endif
    \\  for (int a = 0; a < MIX / 8; ++a) for (int i = 0; i < HC; ++i)
    \\    f[a][i] = *(const device float4*)(fn + (size_t)(m0 + a) * (HC * D) + i * D + d);
    \\  #pragma clang loop unroll(disable)
    \\  for (int r = 0; r < R; ++r) {
    \\#ifdef SUSHI_METALLIB
    \\    float xs[16];
    \\#else
    \\    float xs[HC * 4];
    \\#endif
    \\#if SEG_EXPAND
    \\    const auto po = spost + r * HC;
    \\    const auto cb = scomb + r * HC * HC;
    \\#ifdef SUSHI_METALLIB
    \\    float sv[4][4];
    \\#else
    \\    float sv[HC][4];
    \\#endif
    \\    for (int j = 0; j < HC; ++j) {
    \\      const uint2 v = *(const device uint2*)(x + ((size_t)r * HC + j) * D + d);
    \\      sv[j][0] = as_type<float>(v.x << 16);
    \\      sv[j][1] = as_type<float>(v.x & 0xffff0000u);
    \\      sv[j][2] = as_type<float>(v.y << 16);
    \\      sv[j][3] = as_type<float>(v.y & 0xffff0000u);
    \\    }
    \\    const uint2 yw = *(const device uint2*)(y + (size_t)r * D + d);
    \\    const float yv[4] = {as_type<float>(yw.x << 16), as_type<float>(yw.x & 0xffff0000u), as_type<float>(yw.y << 16), as_type<float>(yw.y & 0xffff0000u)};
    \\#ifdef SUSHI_METALLIB
    \\    uint2 packed[4];
    \\#else
    \\    uint2 packed[HC];
    \\#endif
    \\    for (int i = 0; i < HC; ++i) {
    \\      uint bits[4];
    \\      for (int c = 0; c < 4; ++c) {
    \\        float a = 0.0f;
    \\        for (int j = 0; j < HC; ++j) a = metal::fma(cb[j * HC + i], sv[j][c], a);
    \\        const T o = T(metal::fma(po[i], yv[c], a));
    \\        xs[4 * i + c] = float(o);
    \\        bits[c] = uint(as_type<ushort>(o));
    \\      }
    \\      packed[i] = uint2(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16));
    \\    }
    \\    if (sg == 0) for (int i = 0; i < HC; ++i) *(device uint2*)(x1 + ((size_t)r * HC + i) * D + d) = packed[i];
    \\#else
    \\    for (int i = 0; i < HC; ++i) {
    \\      const uint2 v = *(const device uint2*)(x + ((size_t)r * HC + i) * D + d);
    \\      xs[4 * i + 0] = as_type<float>(v.x << 16);
    \\      xs[4 * i + 1] = as_type<float>(v.x & 0xffff0000u);
    \\      xs[4 * i + 2] = as_type<float>(v.y << 16);
    \\      xs[4 * i + 3] = as_type<float>(v.y & 0xffff0000u);
    \\    }
    \\#endif
    \\#ifdef SUSHI_METALLIB
    \\    float dd[3] = {0.0f, 0.0f, 0.0f};
    \\#else
    \\    float dd[MIX / 8] = {0.0f, 0.0f, 0.0f};
    \\#endif
    \\    float s2 = 0.0f;
    \\    for (int k = 0; k < HC * 4; ++k) {
    \\      const float v = xs[k];
    \\      s2 = metal::fma(v, v, s2);
    \\      for (int a = 0; a < MIX / 8; ++a) dd[a] = metal::fma(v, f[a][k / 4][k % 4], dd[a]);
    \\    }
    \\    for (int a = 0; a < MIX / 8; ++a) {
    \\      const float t = metal::simd_sum(dd[a]);
    \\      if (lane == 0) dsv41_seg_write_f32(parts, uint(((size_t)r * P + tg) * PL + m0 + a), t);
    \\    }
    \\    if (sg == 0) {
    \\      const float t = metal::simd_sum(s2);
    \\      if (lane == 0) dsv41_seg_write_f32(parts, uint(((size_t)r * P + tg) * PL + MIX), t);
    \\    }
    \\  }
    \\#endif
    \\} else {
    \\  threadgroup uint4* h2s = (threadgroup uint4*)tgm4;
    \\  threadgroup float* red = tgm + TH;
    \\  const int rt = tg - P;
    \\#if defined(SEG_RG_CAP)
    \\  const int gi = rt;
    \\  const int e = gi * 8 + sg;
    \\  float ss0 = 0.0f;
    \\  const float4 pr = *(const device float4*)spre;
    \\#if SEG_EXPAND
    \\  const float4 po = *(const device float4*)spost;
    \\  const float4 cb0 = *(const device float4*)(scomb + 0);
    \\  const float4 cb1 = *(const device float4*)(scomb + 4);
    \\  const float4 cb2 = *(const device float4*)(scomb + 8);
    \\  const float4 cb3 = *(const device float4*)(scomb + 12);
    \\#endif
    \\  for (int j = 0; j < 3; ++j) {
    \\    const int q = tid + 256 * j;
    \\    if (q < NCH) {
    \\      const uint4 x0 = *(const device uint4*)(x + 0 * D + 8 * q);
    \\      const uint4 x1q = *(const device uint4*)(x + 1 * D + 8 * q);
    \\      const uint4 x2q = *(const device uint4*)(x + 2 * D + 8 * q);
    \\      const uint4 x3q = *(const device uint4*)(x + 3 * D + 8 * q);
    \\#if SEG_EXPAND
    \\      const uint4 yq = *(const device uint4*)(y + 8 * q);
    \\      const uint yd[4] = {yq.x, yq.y, yq.z, yq.w};
    \\#endif
    \\      const uint x0w[4] = {x0.x, x0.y, x0.z, x0.w};
    \\      const uint x1w[4] = {x1q.x, x1q.y, x1q.z, x1q.w};
    \\      const uint x2w[4] = {x2q.x, x2q.y, x2q.z, x2q.w};
    \\      const uint x3w[4] = {x3q.x, x3q.y, x3q.z, x3q.w};
    \\      uint hw[4];
    \\      for (int i = 0; i < 4; ++i) {
    \\        const float4 c0 = float4(as_type<float>(x0w[i] << 16), as_type<float>(x1w[i] << 16), as_type<float>(x2w[i] << 16), as_type<float>(x3w[i] << 16));
    \\        const float4 c1 = float4(as_type<float>(x0w[i] & 0xffff0000u), as_type<float>(x1w[i] & 0xffff0000u), as_type<float>(x2w[i] & 0xffff0000u), as_type<float>(x3w[i] & 0xffff0000u));
    \\#if SEG_EXPAND
    \\        const float y0 = as_type<float>(yd[i] << 16), y1 = as_type<float>(yd[i] & 0xffff0000u);
    \\        const float4 o0v = float4(
    \\          float(T(metal::fma(po.x, y0, metal::fma(cb3.x, c0.w, metal::fma(cb2.x, c0.z, metal::fma(cb1.x, c0.y, cb0.x * c0.x)))))),
    \\          float(T(metal::fma(po.y, y0, metal::fma(cb3.y, c0.w, metal::fma(cb2.y, c0.z, metal::fma(cb1.y, c0.y, cb0.y * c0.x)))))),
    \\          float(T(metal::fma(po.z, y0, metal::fma(cb3.z, c0.w, metal::fma(cb2.z, c0.z, metal::fma(cb1.z, c0.y, cb0.z * c0.x)))))),
    \\          float(T(metal::fma(po.w, y0, metal::fma(cb3.w, c0.w, metal::fma(cb2.w, c0.z, metal::fma(cb1.w, c0.y, cb0.w * c0.x))))))
    \\        );
    \\        const float4 o1v = float4(
    \\          float(T(metal::fma(po.x, y1, metal::fma(cb3.x, c1.w, metal::fma(cb2.x, c1.z, metal::fma(cb1.x, c1.y, cb0.x * c1.x)))))),
    \\          float(T(metal::fma(po.y, y1, metal::fma(cb3.y, c1.w, metal::fma(cb2.y, c1.z, metal::fma(cb1.y, c1.y, cb0.y * c1.x)))))),
    \\          float(T(metal::fma(po.z, y1, metal::fma(cb3.z, c1.w, metal::fma(cb2.z, c1.z, metal::fma(cb1.z, c1.y, cb0.z * c1.x)))))),
    \\          float(T(metal::fma(po.w, y1, metal::fma(cb3.w, c1.w, metal::fma(cb2.w, c1.z, metal::fma(cb1.w, c1.y, cb0.w * c1.x))))))
    \\        );
    \\        const T hv0 = T(metal::dot(pr, o0v));
    \\        const T hv1 = T(metal::dot(pr, o1v));
    \\#else
    \\        const T hv0 = T(metal::dot(pr, c0));
    \\        const T hv1 = T(metal::dot(pr, c1));
    \\#endif
    \\        const float hf0 = float(hv0), hf1 = float(hv1);
    \\        ss0 = metal::fma(hf0, hf0, ss0);
    \\        ss0 = metal::fma(hf1, hf1, ss0);
    \\        hw[i] = uint(as_type<ushort>(hv0)) | (uint(as_type<ushort>(hv1)) << 16);
    \\      }
    \\      h2s[q] = uint4(hw[0], hw[1], hw[2], hw[3]);
    \\    }
    \\  }
    \\  {
    \\    const float t = metal::simd_sum(ss0);
    \\    if (lane == 0) red[sg] = t;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float inv0;
    \\  {
    \\    float tot = 0.0f;
    \\    for (int g = 0; g < 8; ++g) tot += red[g];
    \\    inv0 = metal::precise::rsqrt(tot / float(D) + eps[0]);
    \\  }
    \\  for (int j = 0; j < 3; ++j) {
    \\    const int q = tid + 256 * j;
    \\    if (q < NCH) {
    \\      const uint4 wq = ((const device uint4*)w)[q];
    \\      const uint wn[4] = {wq.x, wq.y, wq.z, wq.w};
    \\      const uint4 h = h2s[q];
    \\      const uint wd[4] = {h.x, h.y, h.z, h.w};
    \\      uint o[4];
    \\      for (int i = 0; i < 4; ++i) {
    \\        const float a = as_type<float>(wd[i] << 16), b = as_type<float>(wd[i] & 0xffff0000u);
    \\        const float wa = as_type<float>(wn[i] << 16), wb = as_type<float>(wn[i] & 0xffff0000u);
    \\        const T ha = T(wa) * T(a * inv0), hb = T(wb) * T(b * inv0);
    \\        o[i] = (uint(as_type<ushort>(hb)) << 16) | uint(as_type<ushort>(ha));
    \\      }
    \\      const uint4 ov = uint4(o[0], o[1], o[2], o[3]);
    \\      h2s[q] = ov;
    \\      if (q % NRT == gi) ((device uint4*)h2)[q] = ov;
    \\    }
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float acc[2] = {};
    \\  for (int c = 0; c < NC; ++c) {
    \\    #pragma clang loop unroll(full)
    \\    for (int side = 0; side < 2; ++side) {
    \\      const int q = (side * NC + c) * 32 + lane;
    \\      const uint4 gwc = e < E ? ((const device uint4*)(gate_w + (size_t)e * D))[q] : uint4(0u);
    \\      const uint4 hx = h2s[q];
    \\      const uint gv[4] = {gwc.x, gwc.y, gwc.z, gwc.w};
    \\      const uint hw[4] = {hx.x, hx.y, hx.z, hx.w};
    \\      for (int i = 0; i < 4; ++i) {
    \\        acc[side] = metal::fma(as_type<float>(hw[i] << 16), as_type<float>(gv[i] << 16), acc[side]);
    \\        acc[side] = metal::fma(as_type<float>(hw[i] & 0xffff0000u), as_type<float>(gv[i] & 0xffff0000u), acc[side]);
    \\      }
    \\    }
    \\  }
    \\  const float low = metal::simd_sum(acc[0]), high = metal::simd_sum(acc[1]);
    \\  if (lane == 0 && e < E) {
    \\    const float z = low + high;
    \\    const float ey = metal::exp(-metal::abs(z)), yp = 1.0f + ey;
    \\    const float lp = yp == 1.0f ? ey : ey * (metal::log(yp) / (yp - 1.0f));
    \\    dsv41_seg_write_f32(scores, uint(e), metal::sqrt(metal::max(z, 0.0f) + lp));
    \\  }
    \\#else
    \\  const int gi = rt % G;
    \\  const int r0 = (rt / G) * RG;
    \\  const int e = gi * 4 + sg / 2;
    \\  const int half_c = (sg & 1) * NC;
    \\#ifdef SUSHI_METALLIB
    \\  uint4 gw[12];
    \\  float ss[3];
    \\#else
    \\  uint4 gw[NC];
    \\  float ss[RG];
    \\#endif
    \\  for (int c = 0; c < NC; ++c) gw[c] = e < E ? ((const device uint4*)(gate_w + (size_t)e * D))[(half_c + c) * 32 + lane] : uint4(0u);
    \\  for (int rr = 0; rr < RG; ++rr) ss[rr] = 0.0f;
    \\  for (int j = 0; j < 3; ++j) {
    \\    const int q = tid + 256 * j;
    \\    if (q < NCH) for (int rr = 0; rr < RG; ++rr) if (r0 + rr < R) {
    \\      const int r = r0 + rr;
    \\      const auto pr = spre + r * HC;
    \\#ifdef SUSHI_METALLIB
    \\      float sv[4][8];
    \\#else
    \\      float sv[HC][8];
    \\#endif
    \\      for (int s = 0; s < HC; ++s) {
    \\        const uint4 v = *(const device uint4*)(x + ((size_t)r * HC + s) * D + 8 * q);
    \\        const uint wd[4] = {v.x, v.y, v.z, v.w};
    \\        for (int i = 0; i < 4; ++i) {
    \\          sv[s][2 * i] = as_type<float>(wd[i] << 16);
    \\          sv[s][2 * i + 1] = as_type<float>(wd[i] & 0xffff0000u);
    \\        }
    \\      }
    \\#if SEG_EXPAND
    \\      const auto po = spost + r * HC;
    \\      const auto cb = scomb + r * HC * HC;
    \\      const uint4 yq = *(const device uint4*)(y + (size_t)r * D + 8 * q);
    \\      const uint yd[4] = {yq.x, yq.y, yq.z, yq.w};
    \\#endif
    \\      uint hw[4];
    \\      for (int i = 0; i < 4; ++i) {
    \\        uint hb[2];
    \\        for (int c = 0; c < 2; ++c) {
    \\          const int col = 2 * i + c;
    \\          float h = 0.0f;
    \\#if SEG_EXPAND
    \\          const float yv = c == 0 ? as_type<float>(yd[i] << 16) : as_type<float>(yd[i] & 0xffff0000u);
    \\          for (int s = 0; s < HC; ++s) {
    \\            float a = 0.0f;
    \\            for (int k = 0; k < HC; ++k) a = metal::fma(cb[k * HC + s], sv[k][col], a);
    \\            const T o = T(metal::fma(po[s], yv, a));
    \\            h = metal::fma(pr[s], float(o), h);
    \\          }
    \\#else
    \\          for (int s = 0; s < HC; ++s) h = metal::fma(pr[s], sv[s][col], h);
    \\#endif
    \\          const T hv = T(h);
    \\          const float hf = float(hv);
    \\          ss[rr] = metal::fma(hf, hf, ss[rr]);
    \\          hb[c] = uint(as_type<ushort>(hv));
    \\        }
    \\        hw[i] = hb[0] | (hb[1] << 16);
    \\      }
    \\      h2s[rr * NCH + q] = uint4(hw[0], hw[1], hw[2], hw[3]);
    \\    }
    \\  }
    \\  for (int rr = 0; rr < RG; ++rr) {
    \\    const float t = metal::simd_sum(ss[rr]);
    \\    if (lane == 0) red[sg * RG + rr] = t;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\#ifdef SEG_RG_CAP
    \\  float inv[SEG_RG_CAP];
    \\#elif defined(SUSHI_METALLIB)
    \\  float inv[3];
    \\#else
    \\  float inv[RG];
    \\#endif
    \\  for (int rr = 0; rr < RG; ++rr) {
    \\    float tot = 0.0f;
    \\    for (int g = 0; g < 8; ++g) tot += red[g * RG + rr];
    \\    inv[rr] = metal::precise::rsqrt(tot / float(D) + eps[0]);
    \\  }
    \\  for (int j = 0; j < 3; ++j) {
    \\    const int q = tid + 256 * j;
    \\    if (q < NCH) {
    \\      const uint4 wq = ((const device uint4*)w)[q];
    \\      const uint wn[4] = {wq.x, wq.y, wq.z, wq.w};
    \\      for (int rr = 0; rr < RG; ++rr) if (r0 + rr < R) {
    \\        const uint4 h = h2s[rr * NCH + q];
    \\        const uint wd[4] = {h.x, h.y, h.z, h.w};
    \\        uint o[4];
    \\        for (int i = 0; i < 4; ++i) {
    \\          const float a = as_type<float>(wd[i] << 16), b = as_type<float>(wd[i] & 0xffff0000u);
    \\          const float wa = as_type<float>(wn[i] << 16), wb = as_type<float>(wn[i] & 0xffff0000u);
    \\          const T ha = T(wa) * T(a * inv[rr]), hb = T(wb) * T(b * inv[rr]);
    \\          o[i] = (uint(as_type<ushort>(hb)) << 16) | uint(as_type<ushort>(ha));
    \\        }
    \\        const uint4 ov = uint4(o[0], o[1], o[2], o[3]);
    \\        h2s[rr * NCH + q] = ov;
    \\        if (q % G == gi) ((device uint4*)(h2 + (size_t)(r0 + rr) * D))[q] = ov;
    \\      }
    \\    }
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\#ifdef SEG_RG_CAP
    \\  float acc[SEG_RG_CAP];
    \\#elif defined(SUSHI_METALLIB)
    \\  float acc[3];
    \\#else
    \\  float acc[RG];
    \\#endif
    \\  for (int rr = 0; rr < RG; ++rr) acc[rr] = 0.0f;
    \\  for (int c = 0; c < NC; ++c) {
    \\    const uint gv[4] = {gw[c].x, gw[c].y, gw[c].z, gw[c].w};
    \\    for (int rr = 0; rr < RG; ++rr) {
    \\      const uint4 hx = h2s[rr * NCH + (half_c + c) * 32 + lane];
    \\      const uint hw[4] = {hx.x, hx.y, hx.z, hx.w};
    \\      for (int i = 0; i < 4; ++i) {
    \\        acc[rr] = metal::fma(as_type<float>(hw[i] << 16), as_type<float>(gv[i] << 16), acc[rr]);
    \\        acc[rr] = metal::fma(as_type<float>(hw[i] & 0xffff0000u), as_type<float>(gv[i] & 0xffff0000u), acc[rr]);
    \\      }
    \\    }
    \\  }
    \\  for (int rr = 0; rr < RG; ++rr) {
    \\    const float t = metal::simd_sum(acc[rr]);
    \\    if (lane == 0) red[8 * RG + sg * RG + rr] = t;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (lane == 0 && (sg & 1) == 0 && e < E) for (int rr = 0; rr < RG; ++rr) if (r0 + rr < R) {
    \\    const float z = red[8 * RG + sg * RG + rr] + red[8 * RG + (sg + 1) * RG + rr];
    \\    const float ey = metal::exp(-metal::abs(z)), yp = 1.0f + ey;
    \\    const float lp = yp == 1.0f ? ey : ey * (metal::log(yp) / (yp - 1.0f));
    \\    dsv41_seg_write_f32(scores, uint((size_t)(r0 + rr) * E + e), metal::sqrt(metal::max(z, 0.0f) + lp));
    \\  }
    \\#endif
    \\}
    \\
    \\dsv41_seg_release();
    \\if (tid == 0) {
    \\  device atomic_uint* c = (device atomic_uint*)ctr + (is_mix ? 0 : 1);
    \\  const uint prev = atomic_fetch_add_explicit(c, 1u, metal::memory_order_relaxed);
    \\  const uint need = is_mix ? uint(P) : uint(NRT);
    \\  last = (prev + 1u == need) ? 1u : 0u;
    \\  if (last != 0u) atomic_store_explicit(c, 0u, metal::memory_order_relaxed);
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (last == 0u) return;
    \\dsv41_seg_acquire();
    \\
    \\if (is_mix) {
    \\  threadgroup float* zr = tgm;
    \\  #pragma clang loop unroll(disable)
    \\  for (int pair = sg; pair < R * PL; pair += 8) {
    \\    const int r = pair / PL, m = pair % PL;
    \\    float v = 0.0f;
    \\    for (int p = int(lane); p < P; p += 32) v += dsv41_seg_read_f32(parts, uint(((size_t)r * P + p) * PL + m));
    \\    v = metal::simd_sum(v);
    \\    if (lane == 0) zr[pair] = v;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (sg == 0 && int(lane) < 4 * R) {
    \\    const int r = int(lane) / 4, i = int(lane) % 4;
    \\    const threadgroup float* zz = zr + r * PL;
    \\    const float inv = metal::precise::rsqrt(zz[MIX] / float(HC * D) + eps[0]);
    \\    const float e1 = eps[1];
    \\    pre[r * HC + i] = 1.0f / (1.0f + metal::precise::exp(-(zz[i] * inv * scale[0] + base[i]))) + e1;
    \\    post[r * HC + i] = 2.0f / (1.0f + metal::precise::exp(-(zz[HC + i] * inv * scale[1] + base[HC + i])));
    \\#ifdef SUSHI_METALLIB
    \\    float v[4];
    \\#else
    \\    float v[HC];
    \\#endif
    \\    float mx = -INFINITY;
    \\    for (int j = 0; j < HC; ++j) {
    \\      const int m = 2 * HC + i * HC + j;
    \\      v[j] = zz[m] * inv * scale[2] + base[m];
    \\      mx = metal::max(mx, v[j]);
    \\    }
    \\    float sm = 0.0f;
    \\    for (int j = 0; j < HC; ++j) {
    \\      v[j] = metal::precise::exp(v[j] - mx);
    \\      sm += v[j];
    \\    }
    \\    for (int j = 0; j < HC; ++j) v[j] = v[j] / sm + e1;
    \\    #pragma clang loop unroll(disable)
    \\    for (int t = 0; t < 2 * ITERS - 1; ++t) {
    \\      if (t % 2 == 0) {
    \\        for (int j = 0; j < HC; ++j) v[j] = v[j] / (metal::quad_sum(v[j]) + e1);
    \\      } else {
    \\        const float rs = v[0] + v[1] + v[2] + v[3];
    \\        for (int j = 0; j < HC; ++j) v[j] = v[j] / (rs + e1);
    \\      }
    \\    }
    \\    *(device float4*)(comb + (r * HC + i) * HC) = float4(v[0], v[1], v[2], v[3]);
    \\  }
    \\} else {
    \\  for (int i = tid; i < R * E; i += 256) {
    \\    const float s = dsv41_seg_read_f32(scores, uint(i));
    \\    const int rr = i / E, ee = i % E;
    \\    const float b = s + bias[(bias_ndim == 1 || bias_shape[0] == 1 ? 0 : rr) * E + ee];
    \\    tgm[i] = s;
    \\    tgm[R * E + i] = b;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (sg < R) {
    \\    const int r = sg;
    \\    threadgroup float* vt = tgm + R * E + r * E;
    \\    float sum = 0.0f, mine_s = 0.0f;
    \\    int mine_e = 0;
    \\    ulong picked0 = 0ul, picked1 = 0ul;
    \\    #pragma clang loop unroll(disable)
    \\    for (int t = 0; t < TOPK; ++t) {
    \\      float bv = -INFINITY;
    \\      int be = 0x7fffffff;
    \\      bool b_ord = false;
    \\      for (int ex = int(lane), slot = 0; ex < E; ex += 32, ++slot) {
    \\        const bool is_picked = slot < 64 ? (((picked0 >> uint(slot)) & 1ul) != 0ul) : (((picked1 >> uint(slot - 64)) & 1ul) != 0ul);
    \\        if (is_picked) continue;
    \\        const float xv = vt[ex];
    \\        const bool x_ord = !metal::isnan(xv);
    \\        bool better = false;
    \\        if (be == 0x7fffffff) {
    \\          better = true;
    \\        } else if (x_ord != b_ord) {
    \\          better = x_ord;
    \\        } else if (x_ord) {
    \\          better = (xv > bv) || (xv == bv && ex < be);
    \\        } else {
    \\          better = (ex < be);
    \\        }
    \\        if (better) { bv = xv; be = ex; b_ord = x_ord; }
    \\      }
    \\      int pick = 0x7fffffff;
    \\      if (metal::simd_any(b_ord)) {
    \\        const float gv = metal::simd_max(b_ord ? bv : -INFINITY);
    \\        pick = metal::simd_min((b_ord && bv == gv) ? be : 0x7fffffff);
    \\      } else if (metal::simd_any(be != 0x7fffffff)) {
    \\        pick = metal::simd_min(be);
    \\      }
    \\      const int pick_s = (pick >= 0 && pick < E) ? pick : 0;
    \\      const float s = (pick >= 0 && pick < E) ? tgm[r * E + pick] : 0.0f;
    \\      if (int(lane) == t) { mine_s = s; mine_e = pick_s; }
    \\      if (pick >= 0 && (pick & 31) == int(lane)) {
    \\        const uint slot = uint(pick >> 5);
    \\        if (slot < 64u) picked0 |= (1ul << slot);
    \\        else picked1 |= (1ul << (slot - 64u));
    \\      }
    \\      sum += s;
    \\    }
    \\    if (int(lane) < TOPK) {
    \\      const float div = NORM ? sum + 1e-20f : 1.0f;
    \\      idx[r * TOPK + lane] = uint(mine_e);
    \\      wts[r * TOPK + lane] = mine_s / div * scal[0];
    \\      local[r * TOPK + lane] = HAS_MAP ? map[mine_e] : mine_e;
    \\    }
    \\  }
    \\}
;

pub const SEG_FFN_IN_EXP_SOURCE: [:0]const u8 = "#define SEG_EXPAND 1\n" ++ SEG_FFN_IN_BODY;
pub const SEG_FFN_IN_EXP_R1_SOURCE: [:0]const u8 = "#define SEG_EXPAND 1\n#define SEG_TGM4_CAP 644\n#define SEG_RG_CAP 1\n" ++ SEG_FFN_IN_BODY;
pub const SEG_FFN_IN_PLAIN_SOURCE: [:0]const u8 = "#define SEG_EXPAND 0\n" ++ SEG_FFN_IN_BODY;
pub const SEG_FFN_IN_PLAIN_R1_SOURCE: [:0]const u8 = "#define SEG_EXPAND 0\n#define SEG_TGM4_CAP 644\n#define SEG_RG_CAP 1\n" ++ SEG_FFN_IN_BODY;

var seg_ffn_in_exp_def = Def{
    .name = "dsv41_seg_ffn_in_exp",
    .ins = &.{ "x", "y", "spre", "spost", "scomb", "fn", "scale", "base", "w", "gate_w", "bias", "scal", "eps", "map" },
    .outs = &.{ "x1", "h2", "pre", "post", "comb", "idx", "wts", "local", "parts", "scores", "ctr" },
    .source = SEG_FFN_IN_EXP_SOURCE,
    .header = SEG_FFN_IN_HEADER,
};
var seg_ffn_in_exp_r1_def = Def{
    .name = "dsv41_seg_ffn_in_exp_r1",
    .ins = &.{ "x", "y", "spre", "spost", "scomb", "fn", "scale", "base", "w", "gate_w", "bias", "scal", "eps", "map" },
    .outs = &.{ "x1", "h2", "pre", "post", "comb", "idx", "wts", "local", "parts", "scores", "ctr" },
    .source = SEG_FFN_IN_EXP_R1_SOURCE,
    .header = SEG_FFN_IN_HEADER,
};
var seg_ffn_in_plain_def = Def{
    .name = "dsv41_seg_ffn_in_plain",
    .ins = &.{ "x", "spre", "fn", "scale", "base", "w", "gate_w", "bias", "scal", "eps", "map" },
    .outs = &.{ "h2", "pre", "post", "comb", "idx", "wts", "local", "parts", "scores", "ctr" },
    .source = SEG_FFN_IN_PLAIN_SOURCE,
    .header = SEG_FFN_IN_HEADER,
};
var seg_ffn_in_plain_r1_def = Def{
    .name = "dsv41_seg_ffn_in_plain_r1",
    .ins = &.{ "x", "spre", "fn", "scale", "base", "w", "gate_w", "bias", "scal", "eps", "map" },
    .outs = &.{ "h2", "pre", "post", "comb", "idx", "wts", "local", "parts", "scores", "ctr" },
    .source = SEG_FFN_IN_PLAIN_R1_SOURCE,
    .header = SEG_FFN_IN_HEADER,
};

pub var seg_ffn_in_off: bool = false;
pub var seg_ffn_rg_max: usize = 3;

pub const SegFfnOut = struct {
    x1: A,
    h2: A,
    split: HcSplit,
    routes: Routes,
    /// Post-nonlinearity router scores (`sqrt(softplus(z))`, `[R, E]` f32) written by the fused `seg_ffn_in`
    /// kernels; null on the two-stage `segGateRouteSplit` path. Kept separate from `routes.logits` (raw logits).
    scores: A = .{ .ctx = null },
};

fn segFfnRg(rows: usize, d: usize) usize {
    const rg_cap = @as(usize, 8160) / (d / 2 + 16);
    return @min(rows, @max(@as(usize, 1), @min(seg_ffn_rg_max, rg_cap)));
}

/// Whether `segFfnIn` serves this bf16 decode FFN entry on Cooler's engine stream (`R <= 8`, `HC == 4`, `D % 512 == 0`, TG mem <= 32 KB).
pub fn segFfnInServes(s: mlx.mlx_stream, rows: usize, d: usize, e: usize, top_k: usize, hc: usize, mix: usize, x: A, norm_w: A, gate_w: A) bool {
    if (seg_ffn_in_off or !mlx.engine.enabled or !mlx.engine.isStream(s)) return false;
    if (rows < 1 or rows > 8 or hc != 4 or mix != 24) return false;
    if (d < 512 or d > 6144 or d % 512 != 0) return false;
    if (top_k < 1 or top_k > 32 or e < top_k or e > 1024) return false;
    if (mlx.mlx_array_ndim(x) != 3 or dim(x, 0) != rows or dim(x, 1) != hc or dim(x, 2) != d) return false;
    if (mlx.mlx_array_ndim(norm_w) != 1 or dim(norm_w, 0) != d) return false;
    if (mlx.mlx_array_ndim(gate_w) != 2 or dim(gate_w, 0) != e or dim(gate_w, 1) != d) return false;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(norm_w) != .bfloat16 or mlx.mlx_array_dtype(gate_w) != .bfloat16) return false;
    const rg = segFfnRg(rows, d);
    const t0 = rg * (d / 2 + 16);
    const t1 = rows * (mix + 1);
    const t2 = 2 * rows * e;
    return 4 * @max(@max(t0, t1), t2) <= 2040 * 16;
}

/// Fused FFN entry in one counted launch (`hcStage` + `gateLogits` + `routeSplitSlots`) on Cooler's engine stream:
/// when `y` is non-null, expands `(x, y, sa.post, sa.comb)` into `x1`; when `y` is null, reads `x` as `x1` directly.
pub fn segFfnIn(
    sc: *Scope,
    x: A,
    y: ?A,
    sa: HcSplit,
    hw: HcWeights,
    norm_w: A,
    gate_w: A,
    bias: A,
    top_k: usize,
    norm: bool,
    route_scale: f32,
    iters: usize,
    eps: A,
    map: A,
) !SegFfnOut {
    const R = dim(x, 0);
    const HC = dim(x, 1);
    const D = dim(x, 2);
    const E = dim(gate_w, 0);
    std.debug.assert(segFfnInServes(sc.s, R, D, E, top_k, HC, (2 + HC) * HC, x, norm_w, gate_w));
    const b_ndim = mlx.mlx_array_ndim(bias);
    const b_ok = mlx.mlx_array_dtype(bias) == .float32 and switch (b_ndim) {
        1 => dim(bias, 0) == E,
        2 => (dim(bias, 0) == 1 or dim(bias, 0) == R) and dim(bias, 1) == E,
        else => false,
    };
    if (!b_ok) return error.TensorShape;
    if (R >= 2 and hcStageFastFits(x, hw) and R * E <= 992 * 4) {
        const st = if (y) |yv|
            try hcStageFastEx(sc, x, yv, sa.post, sa.comb, sa.pre, norm_w, hw, eps)
        else
            try hcStageFast(sc, x, sa.pre, norm_w, hw, eps);
        const rs = try segGateRouteSplit(sc, st.h, gate_w, bias, top_k, norm, route_scale, st.z, HC, iters, eps, map);
        return .{ .x1 = st.x1, .h2 = st.h, .split = rs.split, .routes = rs.routes, .scores = rs.scores };
    }
    const P = D / 128;
    const G = (E + 3) / 4;
    const RG = segFfnRg(R, D);
    const NRT = G * ((R + RG - 1) / RG);
    const has_map = map.ctx != null;
    const map_in = if (has_map) map else try sc.ints(&.{0}, &.{1});
    const scal = try f32Const(sc, &.{route_scale});
    const grid: Grid = .{ (P + NRT) * 256, 1, 1 };
    const tg: Grid = .{ 256, 1, 1 };
    const ints = [_]Tmpl{
        .{ .name = "R", .v = ci(R) },
        .{ .name = "D", .v = ci(D) },
        .{ .name = "HC", .v = ci(HC) },
        .{ .name = "E", .v = ci(E) },
        .{ .name = "TOPK", .v = ci(top_k) },
        .{ .name = "ITERS", .v = ci(iters) },
        .{ .name = "NORM", .v = @intFromBool(norm) },
        .{ .name = "P", .v = ci(P) },
        .{ .name = "G", .v = ci(G) },
        .{ .name = "RG", .v = ci(RG) },
        .{ .name = "HAS_MAP", .v = @intFromBool(has_map) },
    };
    const dts = [_]TDtype{.{ .name = "T", .dt = .bfloat16 }};
    const parts_len = R * P * ((2 + HC) * HC + 1);
    const ctr_words = mlx.engine.counter_page_words;
    const r1_fast = R == 1 and RG == 1 and D <= 5120 and E <= 512;
    const eff_grid: Grid = if (r1_fast) .{ (P + (E + 7) / 8) * 256, 1, 1 } else grid;
    if (y) |yv| {
        const y_bf = if (mlx.mlx_array_dtype(yv) == .bfloat16) yv else try sc.astype(yv, .bfloat16);
        const exp_def = if (r1_fast) &seg_ffn_in_exp_r1_def else &seg_ffn_in_exp_def;
        var o: [11]A = undefined;
        try launchCounted(sc, exp_def, &.{ x, y_bf, sa.pre, sa.post, sa.comb, hw.fn_w, hw.scale, hw.base, norm_w, gate_w, bias, scal, eps, map_in }, &.{
            .{ .shape = &.{ ci(R), ci(HC), ci(D) }, .dt = .bfloat16 },
            .{ .shape = &.{ ci(R), ci(D) }, .dt = .bfloat16 },
            .{ .shape = &.{ ci(R), ci(HC) }, .dt = .float32 },
            .{ .shape = &.{ ci(R), ci(HC) }, .dt = .float32 },
            .{ .shape = &.{ ci(R), ci(HC), ci(HC) }, .dt = .float32 },
            .{ .shape = &.{ ci(R), ci(top_k) }, .dt = .uint32 },
            .{ .shape = &.{ ci(R), ci(top_k) }, .dt = .float32 },
            .{ .shape = &.{ ci(R), ci(top_k) }, .dt = .int32 },
            .{ .shape = &.{ci(parts_len)}, .dt = .float32 },
            .{ .shape = &.{ ci(R), ci(E) }, .dt = .float32 },
            .{ .shape = &.{ctr_words}, .dt = .uint32 },
        }, eff_grid, tg, &ints, &dts, &o);
        return .{
            .x1 = o[0],
            .h2 = o[1],
            .split = .{ .pre = o[2], .post = o[3], .comb = o[4] },
            .routes = .{ .idx = o[5], .wts = o[6], .local = if (has_map) o[7] else .{ .ctx = null } },
            .scores = o[9],
        };
    }
    const plain_def = if (r1_fast) &seg_ffn_in_plain_r1_def else &seg_ffn_in_plain_def;
    var o: [10]A = undefined;
    try launchCounted(sc, plain_def, &.{ x, sa.pre, hw.fn_w, hw.scale, hw.base, norm_w, gate_w, bias, scal, eps, map_in }, &.{
        .{ .shape = &.{ ci(R), ci(D) }, .dt = .bfloat16 },
        .{ .shape = &.{ ci(R), ci(HC) }, .dt = .float32 },
        .{ .shape = &.{ ci(R), ci(HC) }, .dt = .float32 },
        .{ .shape = &.{ ci(R), ci(HC), ci(HC) }, .dt = .float32 },
        .{ .shape = &.{ ci(R), ci(top_k) }, .dt = .uint32 },
        .{ .shape = &.{ ci(R), ci(top_k) }, .dt = .float32 },
        .{ .shape = &.{ ci(R), ci(top_k) }, .dt = .int32 },
        .{ .shape = &.{ci(parts_len)}, .dt = .float32 },
        .{ .shape = &.{ ci(R), ci(E) }, .dt = .float32 },
        .{ .shape = &.{ctr_words}, .dt = .uint32 },
    }, eff_grid, tg, &ints, &dts, &o);
    return .{
        .x1 = x,
        .h2 = o[0],
        .split = .{ .pre = o[1], .post = o[2], .comb = o[3] },
        .routes = .{ .idx = o[4], .wts = o[5], .local = if (has_map) o[6] else .{ .ctx = null } },
        .scores = o[8],
    };
}

/// Fused router GEMV + Top-K + riding HC split in one counted launch (`gateLogits` + `routeSplitSlots`),
/// reading pre-normed `h2` `[R, D]` directly (zero redundant `hcExpand`/`RMSNorm`) while `R` parallel TGs
/// finish `hcSplitZ(z)` concurrently with the router TGs.
const SEG_GATE_ROUTE_SPLIT_BODY: [:0]const u8 =
    \\const int tg = int(threadgroup_position_in_grid.x);
    \\if (tg < R) {
    \\#pragma clang fp contract(off)
    \\  if (simdgroup_index_in_threadgroup != 0u) return;
    \\  const int l = tg;
++ "\n" ++ HC_SPLIT_GLOBAL ++ HC_SPLIT_BODY ++
    \\  return;
    \\}
    \\const int K_SG = (D % 1024 == 0) ? 4 : 2;
    \\const int NC = D / (256 * K_SG);
    \\const int tid = int(thread_index_in_threadgroup);
    \\const uint lane = thread_index_in_simdgroup;
    \\const int sg = int(simdgroup_index_in_threadgroup);
    \\#ifdef SEG_GRS_TGM4_CAP
    \\threadgroup float4 tgm4[SEG_GRS_TGM4_CAP];
    \\#elif defined(SUSHI_METALLIB)
    \\threadgroup float4 tgm4[992];
    \\#else
    \\const int T0 = R * E;
    \\const int TGM = T0 > 64 ? T0 : 64;
    \\threadgroup float4 tgm4[(TGM + 3) / 4];
    \\#endif
    \\threadgroup float* tgm = (threadgroup float*)tgm4;
    \\threadgroup uint last;
    \\const int gi = tg - R;
    \\const int e = gi * (8 / K_SG) + sg / K_SG;
    \\const int part_c = (sg % K_SG) * NC;
    \\float acc[8];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < 8; ++r) { if (r >= R) break; acc[r] = 0.0f; }
    \\if (e < E) {
    \\  const device uint4* gwp = (const device uint4*)(gate_w + (size_t)e * D);
    \\  for (int c = 0; c < NC; ++c) {
    \\    const int q = (part_c + c) * 32 + int(lane);
    \\    const uint4 gwc = gwp[q];
    \\    const uint gv[4] = {gwc.x, gwc.y, gwc.z, gwc.w};
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < 8; ++r) {
    \\      if (r >= R) break;
    \\      const uint4 hx = ((const device uint4*)(h2 + (size_t)r * D))[q];
    \\      const uint hw[4] = {hx.x, hx.y, hx.z, hx.w};
    \\      for (int i = 0; i < 4; ++i) {
    \\        acc[r] = metal::fma(as_type<float>(hw[i] << 16), as_type<float>(gv[i] << 16), acc[r]);
    \\        acc[r] = metal::fma(as_type<float>(hw[i] & 0xffff0000u), as_type<float>(gv[i] & 0xffff0000u), acc[r]);
    \\      }
    \\    }
    \\  }
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < 8; ++r) {
    \\  if (r >= R) break;
    \\  const float t = metal::simd_sum(acc[r]);
    \\  if (lane == 0u) tgm[sg * R + r] = t;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (lane == 0u && (sg % K_SG) == 0 && e < E) {
    \\  for (int r = 0; r < R; ++r) {
    \\    float z = tgm[sg * R + r] + tgm[(sg + 1) * R + r];
    \\    if (K_SG == 4) z += tgm[(sg + 2) * R + r] + tgm[(sg + 3) * R + r];
    \\    const float ey = metal::exp(-metal::abs(z)), yp = 1.0f + ey;
    \\    const float lp = yp == 1.0f ? ey : ey * (metal::log(yp) / (yp - 1.0f));
    \\    dsv41_seg_write_f32(scores, uint((size_t)r * E + e), metal::sqrt(metal::max(z, 0.0f) + lp));
    \\  }
    \\}
    \\dsv41_seg_release();
    \\if (tid == 0) {
    \\  device atomic_uint* c = (device atomic_uint*)ctr;
    \\  const uint prev = atomic_fetch_add_explicit(c, 1u, metal::memory_order_relaxed);
    \\  last = (prev + 1u == uint(G)) ? 1u : 0u;
    \\  if (last != 0u) atomic_store_explicit(c, 0u, metal::memory_order_relaxed);
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (last == 0u) return;
    \\dsv41_seg_acquire();
    \\for (int i = tid; i < R * E; i += 256) {
    \\  const float s = dsv41_seg_read_f32(scores, uint(i));
    \\  const int rr = i / E, ee = i % E;
    \\  const float b = s + bias[(bias_ndim == 1 || bias_shape[0] == 1 ? 0 : rr) * E + ee];
    \\  tgm[i] = b;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (sg < R) {
    \\  const int r = sg;
    \\  threadgroup float* vt = tgm + r * E;
    \\  float sum = 0.0f, mine_s = 0.0f;
    \\  int mine_e = 0;
    \\  ulong picked0 = 0ul, picked1 = 0ul;
    \\  #pragma clang loop unroll(disable)
    \\  for (int t = 0; t < TOPK; ++t) {
    \\    float bv = -INFINITY;
    \\    int be = 0x7fffffff;
    \\    bool b_ord = false;
    \\    for (int ex = int(lane), slot = 0; ex < E; ex += 32, ++slot) {
    \\      const bool is_picked = slot < 64 ? (((picked0 >> uint(slot)) & 1ul) != 0ul) : (((picked1 >> uint(slot - 64)) & 1ul) != 0ul);
    \\      if (is_picked) continue;
    \\      const float xv = vt[ex];
    \\      const bool x_ord = !metal::isnan(xv);
    \\      bool better = false;
    \\      if (be == 0x7fffffff) {
    \\        better = true;
    \\      } else if (x_ord != b_ord) {
    \\        better = x_ord;
    \\      } else if (x_ord) {
    \\        better = (xv > bv) || (xv == bv && ex < be);
    \\      } else {
    \\        better = (ex < be);
    \\      }
    \\      if (better) { bv = xv; be = ex; b_ord = x_ord; }
    \\    }
    \\    int pick = 0x7fffffff;
    \\    if (metal::simd_any(b_ord)) {
    \\      const float gv = metal::simd_max(b_ord ? bv : -INFINITY);
    \\      pick = metal::simd_min((b_ord && bv == gv) ? be : 0x7fffffff);
    \\    } else if (metal::simd_any(be != 0x7fffffff)) {
    \\      pick = metal::simd_min(be);
    \\    }
    \\    const int pick_s = (pick >= 0 && pick < E) ? pick : 0;
    \\    const float s = (pick >= 0 && pick < E) ? dsv41_seg_read_f32(scores, uint(r * E + pick)) : 0.0f;
    \\    if (int(lane) == t) { mine_s = s; mine_e = pick_s; }
    \\    if (pick >= 0 && (pick & 31) == int(lane)) {
    \\      const uint slot = uint(pick >> 5);
    \\      if (slot < 64u) picked0 |= (1ul << slot);
    \\      else picked1 |= (1ul << (slot - 64u));
    \\    }
    \\    sum += s;
    \\  }
    \\  if (int(lane) < TOPK) {
    \\    const float div = NORM ? sum + 1e-20f : 1.0f;
    \\    idx[r * TOPK + lane] = uint(mine_e);
    \\    wts[r * TOPK + lane] = mine_s / div * scal[0];
    \\    local[r * TOPK + lane] = HAS_MAP ? map[mine_e] : mine_e;
    \\  }
    \\}
;

pub const SEG_GATE_ROUTE_SPLIT_SOURCE: [:0]const u8 = SEG_GATE_ROUTE_SPLIT_BODY;
pub const SEG_GATE_ROUTE_SPLIT_R4_SOURCE: [:0]const u8 = "#define SEG_GRS_TGM4_CAP 384\n" ++ SEG_GATE_ROUTE_SPLIT_BODY;

var seg_gate_route_split_def = Def{
    .name = "dsv41_seg_gate_route_split",
    .ins = &.{ "h2", "gate_w", "bias", "scal", "z", "eps", "map" },
    .outs = &.{ "pre", "post", "comb", "idx", "wts", "local", "scores", "ctr" },
    .source = SEG_GATE_ROUTE_SPLIT_SOURCE,
    .header = SEG_FFN_IN_HEADER,
};
var seg_gate_route_split_r4_def = Def{
    .name = "dsv41_seg_gate_route_split_r4",
    .ins = &.{ "h2", "gate_w", "bias", "scal", "z", "eps", "map" },
    .outs = &.{ "pre", "post", "comb", "idx", "wts", "local", "scores", "ctr" },
    .source = SEG_GATE_ROUTE_SPLIT_R4_SOURCE,
    .header = SEG_FFN_IN_HEADER,
};

pub fn segGateRouteSplitServes(s: mlx.mlx_stream, rows: usize, d: usize, e: usize, top_k: usize, hc: usize, h2: A, gate_w: A) bool {
    if (seg_ffn_in_off or !mlx.engine.enabled or !mlx.engine.isStream(s)) return false;
    if (rows < 1 or rows > 8 or hc != 4) return false;
    if (d < 512 or d > 6144 or d % 512 != 0) return false;
    if (top_k < 1 or top_k > 32 or e < top_k or e > 1024) return false;
    if (mlx.mlx_array_ndim(h2) != 2 or dim(h2, 0) != rows or dim(h2, 1) != d) return false;
    if (mlx.mlx_array_ndim(gate_w) != 2 or dim(gate_w, 0) != e or dim(gate_w, 1) != d) return false;
    if (mlx.mlx_array_dtype(h2) != .bfloat16 or mlx.mlx_array_dtype(gate_w) != .bfloat16) return false;
    return rows * e <= 992 * 4;
}

pub fn segGateRouteSplit(
    sc: *Scope,
    h2: A,
    gate_w: A,
    bias: A,
    top_k: usize,
    norm: bool,
    route_scale: f32,
    z: A,
    hc: usize,
    iters: usize,
    eps: A,
    map: A,
) !RouteSplit {
    const R = dim(h2, 0);
    const D = dim(h2, 1);
    const E = dim(gate_w, 0);
    std.debug.assert(segGateRouteSplitServes(sc.s, R, D, E, top_k, hc, h2, gate_w));
    const b_ndim = mlx.mlx_array_ndim(bias);
    const b_ok = mlx.mlx_array_dtype(bias) == .float32 and switch (b_ndim) {
        1 => dim(bias, 0) == E,
        2 => (dim(bias, 0) == 1 or dim(bias, 0) == R) and dim(bias, 1) == E,
        else => false,
    };
    if (!b_ok) return error.TensorShape;
    const G = if (D % 1024 == 0) (E + 1) / 2 else (E + 3) / 4;
    const has_map = map.ctx != null;
    const map_in = if (has_map) map else try sc.ints(&.{0}, &.{1});
    const scal = try f32Const(sc, &.{route_scale});
    const grid: Grid = .{ (R + G) * 256, 1, 1 };
    const tg: Grid = .{ 256, 1, 1 };
    const ints = [_]Tmpl{
        .{ .name = "R", .v = ci(R) },
        .{ .name = "D", .v = ci(D) },
        .{ .name = "HC", .v = ci(hc) },
        .{ .name = "E", .v = ci(E) },
        .{ .name = "TOPK", .v = ci(top_k) },
        .{ .name = "ITERS", .v = ci(iters) },
        .{ .name = "NORM", .v = @intFromBool(norm) },
        .{ .name = "G", .v = ci(G) },
        .{ .name = "HAS_MAP", .v = @intFromBool(has_map) },
    };
    const dts = [_]TDtype{.{ .name = "T", .dt = .bfloat16 }};
    const ctr_words = mlx.engine.counter_page_words;
    const def = if (R * E <= 384 * 4) &seg_gate_route_split_r4_def else &seg_gate_route_split_def;
    var o: [8]A = undefined;
    try launchCounted(sc, def, &.{ h2, gate_w, bias, scal, z, eps, map_in }, &.{
        .{ .shape = &.{ ci(R), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(R), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(R), ci(hc), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(R), ci(top_k) }, .dt = .uint32 },
        .{ .shape = &.{ ci(R), ci(top_k) }, .dt = .float32 },
        .{ .shape = &.{ ci(R), ci(top_k) }, .dt = .int32 },
        .{ .shape = &.{ ci(R), ci(E) }, .dt = .float32 },
        .{ .shape = &.{ctr_words}, .dt = .uint32 },
    }, grid, tg, &ints, &dts, &o);
    return .{
        .split = .{ .pre = o[0], .post = o[1], .comb = o[2] },
        .routes = .{ .idx = o[3], .wts = o[4], .local = if (has_map) o[5] else .{ .ctx = null } },
        .scores = o[6],
    };
}

/// The mixes `z` `[L, mix]` of the stream `x` `[L, hc, D]`, a tile of rows and mixes a threadgroup (wide blocks).
pub fn hcMix(sc: *Scope, x: A, hw: HcWeights, eps: A) !A {
    return hcMixTiled(sc, x, hw, eps, hck.hc_mix_tile);
}

pub const hcMixNaxFits = hck.mixNaxFits;

/// `hcMix` on the matrix units for a bf16 stream (`hcMixNaxFits` must hold): the same mixes with the sums in another
/// order.
pub fn hcMixNax(sc: *Scope, x: A, hw: HcWeights, eps: A) !A {
    return sc.keep(try hck.mixNax(sc.s, x, hw, eps));
}

/// How far the matrix-unit mixes may sit from the ALU kernel's in the load's trial, as a fraction of the peak: both are
/// within 1e-6 of the f64 truth.
pub const hc_mix_nax_bar: f64 = 5e-6;

/// Whether the matrix-unit mix stays within `bar` of the ALU kernel on stream `s`, the one the forwards run on. An
/// error is a trial that could not run.
pub fn hcMixNaxTrial(a: std.mem.Allocator, s: mlx.mlx_stream, hc: usize, d: usize, bar: f64) !bool {
    const mix = (2 + hc) * hc;
    if (!hcMixNaxFits(hc, d, mix)) return false;
    const L = 40;
    var sc = Scope.plain(a, s);
    defer sc.deinit();
    const x = try trialValues(&sc, &.{ L, ci(hc), ci(d) }, .bfloat16, 0x4c1, 1.5);
    const hw = HcWeights{
        .fn_w = try trialValues(&sc, &.{ ci(mix), ci(hc * d) }, .float32, 0x4c2, 0.02),
        .scale = try f32Const(&sc, &.{ 0.3, 0.5, 0.7 }),
        .base = try trialValues(&sc, &.{ci(mix)}, .float32, 0x4c3, 0.5),
    };
    const eps = try hcEps(&sc, 1e-6, 1e-6);
    const want = try sc_mod.hostF32(try hcMix(&sc, x, hw, eps));
    const got = try sc_mod.hostF32(try hcMixNax(&sc, x, hw, eps));
    return maxRelDiff(got, want) <= bar;
}

pub fn hcMixTiled(sc: *Scope, x: A, hw: HcWeights, eps: A, tile: HcMixTile) !A {
    return sc.keep(try hck.mixTiled(sc.s, x, hw, eps, tile));
}

/// The split of `z` and `h = rms(collapse(x, cpre))`, one threadgroup a row.
pub fn hcNorm(sc: *Scope, z: A, x: A, cpre: A, norm_w: A, iters: usize, eps: A) !struct { sp: HcSplit, h: A } {
    const r = try hck.norm(sc.s, z, x, cpre, norm_w, iters, eps);
    try keepAll(sc, &.{ r.sp.pre, r.sp.post, r.sp.comb, r.h });
    return .{ .sp = r.sp, .h = r.h };
}

/// Test seam for fast wide hyper-connection kernels (`null` = ON; `false` falls back to legacy path).
pub var hc_fast_override: ?bool = null;

pub fn hcFastOn() bool {
    return hc_fast_override orelse true;
}

pub const HC_PRE_NAX_HEADER: [:0]const u8 = metal_def.NAX_HEADER ++ "\n" ++ hck.HC_HEADER ++ "\n" ++ VEC_LOAD_HEADER;

/// Pre-packs `[MIX, NK]` f32 `fn` into `[NK / 16, 1024]` half `fnp` in the exact `sushi_nax_mma<32, 16>` lane layout
/// (`fn * 1024 = hi + lo`, 4 coalesced 512B chunks of 32×`uint4` per 16-K step) once per layer (~12 us).
pub const HC_FN_SPLIT_SOURCE: [:0]const u8 =
    \\const ushort lane = ushort(thread_position_in_grid.x);
    \\const int step = int(thread_position_in_grid.y);
    \\const int MIX = fn_shape[0], NK = fn_shape[1];
    \\if (step >= NK / 16) return;
    \\const short qid = short(lane) >> 2;
    \\const short r_base = (qid & 4) | ((short(lane) >> 1) & 3);
    \\const short c_base = ((qid & 2) | (short(lane) & 1)) * 4;
    \\half bl[16], bh[16];
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < 16; ++i) {
    \\  const int mix = (i / 8) * 16 + c_base + (i & 3);
    \\  const int k = step * 16 + r_base + ((i & 4) << 1);
    \\  const float f = mix < MIX ? fn[size_t(mix) * NK + k] * 1024.0f : 0.0f;
    \\  const half hi = half(f);
    \\  bh[i] = hi;
    \\  bl[i] = half(f - float(hi));
    \\}
    \\device uint4* dst = (device uint4*)fnp + size_t(step) * 128 + lane;
    \\dst[0]  = uint4(as_type<uint2>(half4(bl[0], bl[1], bl[2], bl[3])),   as_type<uint2>(half4(bl[4], bl[5], bl[6], bl[7])));
    \\dst[32] = uint4(as_type<uint2>(half4(bl[8], bl[9], bl[10], bl[11])), as_type<uint2>(half4(bl[12], bl[13], bl[14], bl[15])));
    \\dst[64] = uint4(as_type<uint2>(half4(bh[0], bh[1], bh[2], bh[3])),   as_type<uint2>(half4(bh[4], bh[5], bh[6], bh[7])));
    \\dst[96] = uint4(as_type<uint2>(half4(bh[8], bh[9], bh[10], bh[11])), as_type<uint2>(half4(bh[12], bh[13], bh[14], bh[15])));
;

/// Fused single-pass wide `hcMixNax + hcCollapse` (and `hcExpand` when `expand == true`):
/// The fused expand and pre-all launches use four SIMD groups (4 * 16 * 26 floats = 6656 B).
/// The standalone mix retains eight groups. Each variant reads `x` (`[L, 4, D]`) once.
/// Writes `z` (`[L, 24]`), unnormalized collapsed `h_tmp` (`[L, D]`), `inv_h` (`[L]`), and (`expand`) `x1_out`.
fn hcMixCollapseNaxSource(comptime expand: bool, comptime compact: bool) [:0]const u8 {
    return
    \\#pragma clang fp contract(off)
    ++ "\n" ++ (if (compact) "constexpr int NSG = 4, MIX = 24;" else "constexpr int NSG = 8, MIX = 24;") ++ "\n" ++
        \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
        \\const ushort lane = thread_index_in_simdgroup;
        \\const int L = x_shape[0], D = x_shape[2], d_steps = D / 16, NK = 4 * D;
        \\const int l0 = int(threadgroup_position_in_grid.x) * 16;
        \\const int s0 = (d_steps * int(sg)) / NSG;
        \\const int s1 = (d_steps * (int(sg) + 1)) / NSG;
        \\const int col0 = int(sushi_nax_c(lane, 0));
        \\const int rl_a = l0 + int(sushi_nax_r(lane, 0));
        \\const int rl_b = l0 + int(sushi_nax_r(lane, 4));
        \\const bool va = rl_a < L, vb = rl_b < L;
        \\const int ra = metal::min(rl_a, L - 1);
        \\const int rb = metal::min(rl_b, L - 1);
        \\const float4 pra = dsv41_ld4(cpre + size_t(ra) * 4);
        \\const float4 prb = dsv41_ld4(cpre + size_t(rb) * 4);
    ++ "\n" ++ (if (expand)
        \\const float4 poa = dsv41_ld4(spost + size_t(ra) * 4);
        \\const float4 pob = dsv41_ld4(spost + size_t(rb) * 4);
        \\const float4 c0a = dsv41_ld4(scomb + size_t(ra) * 16 + 0);
        \\const float4 c1a = dsv41_ld4(scomb + size_t(ra) * 16 + 4);
        \\const float4 c2a = dsv41_ld4(scomb + size_t(ra) * 16 + 8);
        \\const float4 c3a = dsv41_ld4(scomb + size_t(ra) * 16 + 12);
        \\const float4 c0b = dsv41_ld4(scomb + size_t(rb) * 16 + 0);
        \\const float4 c1b = dsv41_ld4(scomb + size_t(rb) * 16 + 4);
        \\const float4 c2b = dsv41_ld4(scomb + size_t(rb) * 16 + 8);
        \\const float4 c3b = dsv41_ld4(scomb + size_t(rb) * 16 + 12);
    else
        "") ++ "\n" ++
        \\float d[16];
        \\#pragma clang loop unroll(full)
        \\for (int i = 0; i < 16; ++i) d[i] = 0.0f;
        \\float ssa = 0.0f, ssb = 0.0f, sha = 0.0f, shb = 0.0f;
        \\const size_t x_ra = size_t(ra) * 4 * D + col0, x_rb = size_t(rb) * 4 * D + col0;
    ++ "\n" ++ (if (compact) "auto accumulate = [&]() __attribute__((flatten, always_inline)) {\n" else "") ++
        \\for (int ds = s0; ds < s1; ++ds) {
        \\  const int d_off = ds * 16;
        \\  metal::vec<bfloat, 4> x1a[4], x1b[4];
        \\  #pragma clang loop unroll(full)
        \\  for (int k = 0; k < 4; ++k) {
        \\    x1a[k] = dsv41_ld4(x + x_ra + size_t(k) * D + d_off);
        \\    x1b[k] = dsv41_ld4(x + x_rb + size_t(k) * D + d_off);
        \\  }
    ++ "\n" ++ (if (expand)
        \\  const metal::vec<bfloat, 4> ya = dsv41_ld4(y + size_t(ra) * D + d_off + col0);
        \\  const metal::vec<bfloat, 4> yb = dsv41_ld4(y + size_t(rb) * D + d_off + col0);
        \\  const float4 fya = float4(float(ya[0]), float(ya[1]), float(ya[2]), float(ya[3]));
        \\  const float4 fyb = float4(float(yb[0]), float(yb[1]), float(yb[2]), float(yb[3]));
        \\  const float4 fxa0 = float4(float(x1a[0][0]), float(x1a[0][1]), float(x1a[0][2]), float(x1a[0][3]));
        \\  const float4 fxa1 = float4(float(x1a[1][0]), float(x1a[1][1]), float(x1a[1][2]), float(x1a[1][3]));
        \\  const float4 fxa2 = float4(float(x1a[2][0]), float(x1a[2][1]), float(x1a[2][2]), float(x1a[2][3]));
        \\  const float4 fxa3 = float4(float(x1a[3][0]), float(x1a[3][1]), float(x1a[3][2]), float(x1a[3][3]));
        \\  const float4 fxb0 = float4(float(x1b[0][0]), float(x1b[0][1]), float(x1b[0][2]), float(x1b[0][3]));
        \\  const float4 fxb1 = float4(float(x1b[1][0]), float(x1b[1][1]), float(x1b[1][2]), float(x1b[1][3]));
        \\  const float4 fxb2 = float4(float(x1b[2][0]), float(x1b[2][1]), float(x1b[2][2]), float(x1b[2][3]));
        \\  const float4 fxb3 = float4(float(x1b[3][0]), float(x1b[3][1]), float(x1b[3][2]), float(x1b[3][3]));
        \\  #pragma clang loop unroll(full)
        \\  for (int k = 0; k < 4; ++k) {
        \\    const float4 ra_f = poa[k] * fya + ((c0a[k] * fxa0 + c1a[k] * fxa1) + (c2a[k] * fxa2 + c3a[k] * fxa3));
        \\    const float4 rb_f = pob[k] * fyb + ((c0b[k] * fxb0 + c1b[k] * fxb1) + (c2b[k] * fxb2 + c3b[k] * fxb3));
        \\    x1a[k] = metal::vec<bfloat, 4>(bfloat(ra_f.x), bfloat(ra_f.y), bfloat(ra_f.z), bfloat(ra_f.w));
        \\    x1b[k] = metal::vec<bfloat, 4>(bfloat(rb_f.x), bfloat(rb_f.y), bfloat(rb_f.z), bfloat(rb_f.w));
        \\    if (va) *(device metal::vec<bfloat, 4>*)(x1_out + x_ra + size_t(k) * D + d_off) = x1a[k];
        \\    if (vb) *(device metal::vec<bfloat, 4>*)(x1_out + x_rb + size_t(k) * D + d_off) = x1b[k];
        \\  }
    else
        "") ++ "\n" ++
        \\  {
        \\    const float4 fha = (pra.x * float4(float(x1a[0][0]), float(x1a[0][1]), float(x1a[0][2]), float(x1a[0][3])) +
        \\                        pra.y * float4(float(x1a[1][0]), float(x1a[1][1]), float(x1a[1][2]), float(x1a[1][3]))) +
        \\                       (pra.z * float4(float(x1a[2][0]), float(x1a[2][1]), float(x1a[2][2]), float(x1a[2][3])) +
        \\                        pra.w * float4(float(x1a[3][0]), float(x1a[3][1]), float(x1a[3][2]), float(x1a[3][3])));
        \\    const float4 fhb = (prb.x * float4(float(x1b[0][0]), float(x1b[0][1]), float(x1b[0][2]), float(x1b[0][3])) +
        \\                        prb.y * float4(float(x1b[1][0]), float(x1b[1][1]), float(x1b[1][2]), float(x1b[1][3]))) +
        \\                       (prb.z * float4(float(x1b[2][0]), float(x1b[2][1]), float(x1b[2][2]), float(x1b[2][3])) +
        \\                        prb.w * float4(float(x1b[3][0]), float(x1b[3][1]), float(x1b[3][2]), float(x1b[3][3])));
        \\    const metal::vec<bfloat, 4> ha_b = metal::vec<bfloat, 4>(bfloat(fha.x), bfloat(fha.y), bfloat(fha.z), bfloat(fha.w));
        \\    const metal::vec<bfloat, 4> hb_b = metal::vec<bfloat, 4>(bfloat(fhb.x), bfloat(fhb.y), bfloat(fhb.z), bfloat(fhb.w));
        \\    if (va) *(device metal::vec<bfloat, 4>*)(h_tmp + size_t(ra) * D + d_off + col0) = ha_b;
        \\    if (vb) *(device metal::vec<bfloat, 4>*)(h_tmp + size_t(rb) * D + d_off + col0) = hb_b;
        \\    #pragma clang loop unroll(full)
        \\    for (int j = 0; j < 4; ++j) {
        \\      const float fa = float(ha_b[j]), fb = float(hb_b[j]);
        \\      sha = metal::fma(fa, fa, sha);
        \\      shb = metal::fma(fb, fb, shb);
        \\    }
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int k = 0; k < 4; ++k) {
        \\    const bfloat a[8] = { x1a[k][0], x1a[k][1], x1a[k][2], x1a[k][3], x1b[k][0], x1b[k][1], x1b[k][2], x1b[k][3] };
        \\    const size_t fbase = ((size_t(k) * d_steps + ds) * 128 + lane) * 8;
        \\    const uint4 u0 = dsv41_ld_u4(fnp + fbase), u1 = dsv41_ld_u4(fnp + fbase + 32 * 8), u2 = dsv41_ld_u4(fnp + fbase + 64 * 8), u3 = dsv41_ld_u4(fnp + fbase + 96 * 8);
        \\    const half4 l0v = as_type<half4>(u0.xy), l1v = as_type<half4>(u0.zw);
        \\    const half4 l2v = as_type<half4>(u1.xy), l3v = as_type<half4>(u1.zw);
        \\    const half4 h0v = as_type<half4>(u2.xy), h1v = as_type<half4>(u2.zw);
        \\    const half4 h2v = as_type<half4>(u3.xy), h3v = as_type<half4>(u3.zw);
        \\    const half bl[16] = { l0v[0], l0v[1], l0v[2], l0v[3], l1v[0], l1v[1], l1v[2], l1v[3], l2v[0], l2v[1], l2v[2], l2v[3], l3v[0], l3v[1], l3v[2], l3v[3] };
        \\    const half bh[16] = { h0v[0], h0v[1], h0v[2], h0v[3], h1v[0], h1v[1], h1v[2], h1v[3], h2v[0], h2v[1], h2v[2], h2v[3], h3v[0], h3v[1], h3v[2], h3v[3] };
        \\    sushi_nax_mma<32, 16>(d, a, bl);
        \\    sushi_nax_mma<32, 16>(d, a, bh);
        \\    #pragma clang loop unroll(full)
        \\    for (int j = 0; j < 4; ++j) {
        \\      const float fa = float(a[j]), fb = float(a[4 + j]);
        \\      ssa = metal::fma(fa, fa, ssa);
        \\      ssb = metal::fma(fb, fb, ssb);
        \\    }
        \\  }
        \\}
    ++ "\n" ++ (if (compact) "};\naccumulate();\n" else "") ++
        \\ssa += metal::simd_shuffle_xor(ssa, ushort(1)); ssa += metal::simd_shuffle_xor(ssa, ushort(8));
        \\ssb += metal::simd_shuffle_xor(ssb, ushort(1)); ssb += metal::simd_shuffle_xor(ssb, ushort(8));
        \\sha += metal::simd_shuffle_xor(sha, ushort(1)); sha += metal::simd_shuffle_xor(sha, ushort(8));
        \\shb += metal::simd_shuffle_xor(shb, ushort(1)); shb += metal::simd_shuffle_xor(shb, ushort(8));
        \\// Each NAX store spans eight rows and four columns spaced by four. At stride 24,
        \\// row bit 1 separates opposite bank halves. XOR bits 0 and 2 into the low
        \\// column bits to separate the other rows and keep each read quartet together.
        \\threadgroup float t_d[NSG][16][MIX], t_s[NSG][16], t_h[NSG][16];
        \\#pragma clang loop unroll(full)
        \\for (int i = 0; i < 16; ++i) {
        \\  const int col = (i / 8) * 16 + int(sushi_nax_c(lane, i % 8));
        \\  const int r = int(sushi_nax_r(lane, i % 8));
        \\  if (col < MIX) t_d[sg][r][col ^ ((r & 1) | ((r >> 1) & 2))] = d[i];
        \\}
        \\if ((lane & 9) == 0) {
        \\  const int r0 = int(sushi_nax_r(lane, 0)), r1 = int(sushi_nax_r(lane, 4));
        \\  t_s[sg][r0] = ssa; t_s[sg][r1] = ssb;
        \\  t_h[sg][r0] = sha; t_h[sg][r1] = shb;
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\for (int idx = int(tid); idx < 16 * MIX; idx += NSG * 32) {
        \\  const int r = idx / MIX, j = idx % MIX;
        \\  const int l = l0 + r;
        \\  if (l < L) {
        \\    float a = 0.0f, b = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int g = 0; g < NSG; ++g) { a += t_d[g][r][j ^ ((r & 1) | ((r >> 1) & 2))]; b += t_s[g][r]; }
        \\    z[size_t(l) * MIX + j] = (a * (1.0f / 1024.0f)) * metal::precise::rsqrt(b / float(NK) + eps[0]) * scale[sushi_scale_at(j, 4)] + base[j];
        \\  }
        \\}
        \\if (tid < 16 && l0 + int(tid) < L) {
        \\  float th = 0.0f;
        \\  #pragma clang loop unroll(full)
        \\  for (int g = 0; g < NSG; ++g) th += t_h[g][tid];
        \\  inv_h[l0 + int(tid)] = metal::precise::rsqrt(th / float(D) + eps[0]);
        \\}
    ;
}

/// Zero-barrier 128-bit RMS scale + `HC_SPLIT_BODY`: applies `h_tmp * inv_h * w -> h_out` while `sg == 0` splits `z`.
pub const HC_RMS_SPLIT_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\constexpr int TG = 128, HC = 4;
    \\const int l = int(threadgroup_position_in_grid.y);
    \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
    \\const int D = h_tmp_shape[1];
    \\const float inv = inv_h[l];
    \\const size_t h_off = size_t(l) * D;
    \\device bfloat* ho = h_out + h_off;
    \\for (int d = int(tid) * 8; d < D; d += TG * 8) {
    \\  const uint4 hq = dsv41_ld_u4(h_tmp + h_off + d);
    \\  const uint4 wq = dsv41_ld_u4(w + d);
    \\  const uint hw[4] = { hq.x, hq.y, hq.z, hq.w };
    \\  const uint ww[4] = { wq.x, wq.y, wq.z, wq.w };
    \\  uint ow[4];
    \\  #pragma clang loop unroll(full)
    \\  for (int p = 0; p < 4; ++p) {
    \\    const float a = as_type<float>(hw[p] << 16), bv = as_type<float>(hw[p] & 0xffff0000u);
    \\    const float wa = as_type<float>(ww[p] << 16), wb = as_type<float>(ww[p] & 0xffff0000u);
    \\    const bfloat oa = bfloat(wa) * bfloat(a * inv);
    \\    const bfloat ob = bfloat(wb) * bfloat(bv * inv);
    \\    ow[p] = uint(as_type<ushort>(oa)) | (uint(as_type<ushort>(ob)) << 16);
    \\  }
    \\  *(device uint4*)(ho + d) = uint4(ow[0], ow[1], ow[2], ow[3]);
    \\}
    \\if (sg == 0u) {
++ "\n" ++ hck.HC_SPLIT_GLOBAL ++ hck.HC_SPLIT_BODY ++ "\n" ++
    \\}
;

pub const HC_MIX_COLLAPSE_NAX_SOURCE: [:0]const u8 = hcMixCollapseNaxSource(false, false);
pub const HC_EXPAND_MIX_COLLAPSE_NAX_SOURCE: [:0]const u8 = hcMixCollapseNaxSource(true, true);

/// Port of the Qwen4 `#854` fused up+mix prefill epilogue to the dsv41 mHC pre-stage: the wide NAX
/// `hcMix + hcCollapse` kernel with `hcRmsSplit` fused into its epilogue in one launch — the mix/collapse
/// threadgroup already holds every row it touches, so after its barrier the same threads rms-scale
/// `h_tmp -> h_out` and the simdgroups split `z` into `pre/post/comb` (Sinkhorn `HC_SPLIT_BODY`), never
/// bouncing `z`, `h_tmp`, `inv_h` through DRAM. Plain arm only (`ex == null`, the per-layer attention
/// pre-stage every prefill block runs at `hc_mult = 4, D = 5120`).
const HC_PRE_ALL_EPILOGUE: [:0]const u8 =
    \\{
    \\#pragma clang fp contract(off)
    \\threadgroup_barrier(metal::mem_flags::mem_device);
    \\constexpr int HC = 4;
    \\for (int idx = int(tid); idx < 16 * (D / 8); idx += NSG * 32) {
    \\  const int r = idx / (D / 8);
    \\  const int l = l0 + r;
    \\  if (l >= L) break;
    \\  const int d = (idx % (D / 8)) * 8;
    \\  const float inv = inv_h[l];
    \\  const size_t h_off = size_t(l) * D + d;
    \\  const uint4 hq = dsv41_ld_u4(h_tmp + h_off);
    \\  const uint4 wq = dsv41_ld_u4(w + d);
    \\  const uint hw[4] = { hq.x, hq.y, hq.z, hq.w };
    \\  const uint ww[4] = { wq.x, wq.y, wq.z, wq.w };
    \\  uint ow[4];
    \\  #pragma clang loop unroll(full)
    \\  for (int p = 0; p < 4; ++p) {
    \\    const float a = as_type<float>(hw[p] << 16), bv = as_type<float>(hw[p] & 0xffff0000u);
    \\    const float wa = as_type<float>(ww[p] << 16), wb = as_type<float>(ww[p] & 0xffff0000u);
    \\    const bfloat oa = bfloat(wa) * bfloat(a * inv);
    \\    const bfloat ob = bfloat(wb) * bfloat(bv * inv);
    \\    ow[p] = uint(as_type<ushort>(oa)) | (uint(as_type<ushort>(ob)) << 16);
    \\  }
    \\  *(device uint4*)(h_out + h_off) = uint4(ow[0], ow[1], ow[2], ow[3]);
    \\}
    \\for (int rr = int(sg); rr < 16; rr += NSG) {
    \\  const int l = l0 + rr;
    \\  if (l >= L) break;
    \\  const device float* zr = z + size_t(l) * MIX;
    \\  #define HC_SPLIT_PRE(i, v) pre[size_t(l) * 4 + (i)] = (v)
    \\  #define HC_SPLIT_POST(i, v) post[size_t(l) * 4 + (i)] = (v)
    \\  #define HC_SPLIT_COMB(i, v) comb[size_t(l) * 16 + (i)] = (v)
++ "\n" ++ hck.HC_SPLIT_BODY ++ "\n" ++
    \\  #undef HC_SPLIT_PRE
    \\  #undef HC_SPLIT_POST
    \\  #undef HC_SPLIT_COMB
    \\}
    \\}
;

/// `hcMixCollapseNaxSource(false, true)` plus the rms/split epilogue: one launch for the whole plain pre-stage.
pub const HC_PRE_ALL_NAX_SOURCE: [:0]const u8 = hcMixCollapseNaxSource(false, true) ++ "\n" ++ HC_PRE_ALL_EPILOGUE;

var hc_fn_split_def = Def{
    .name = "dsv41_hc_fn_split",
    .ins = &.{"fn"},
    .outs = &.{"fnp"},
    .source = HC_FN_SPLIT_SOURCE,
};

/// Whether the fast wide NAX hyper-connection pre-stage serves `(x, norm_w, hw)`.
pub fn hcPreNaxFits(x: A, norm_w: A, hw: HcWeights) bool {
    const D = dim(x, 2);
    return nax_gate.verifyQmmNaxAvailable() and
        mlx.mlx_array_dtype(x) == .bfloat16 and mlx.mlx_array_dtype(norm_w) == .bfloat16 and
        dim(x, 0) > 0 and dim(x, 1) == 4 and dim(hw.fn_w, 0) == 24 and D > 0 and D <= 8192 and D % 8 == 0 and (4 * D) % 64 == 0;
}

pub const HcPreWideOut = struct { sp: HcSplit, h: A, x1: A };

var hc_mix_collapse_nax_def = Def{
    .name = "dsv41_hc_mix_collapse_nax",
    .ins = &.{ "x", "fnp", "scale", "base", "eps", "cpre" },
    .outs = &.{ "z", "h_tmp", "inv_h" },
    .source = HC_MIX_COLLAPSE_NAX_SOURCE,
    .header = HC_PRE_NAX_HEADER,
};

var hc_expand_mix_collapse_nax_def = Def{
    .name = "dsv41_hc_expand_mix_collapse_nax",
    .ins = &.{ "x", "y", "spost", "scomb", "fnp", "scale", "base", "eps", "cpre" },
    .outs = &.{ "z", "h_tmp", "inv_h", "x1_out" },
    .source = HC_EXPAND_MIX_COLLAPSE_NAX_SOURCE,
    .header = HC_PRE_NAX_HEADER,
};

var hc_pre_all_nax_def = Def{
    .name = "dsv41_hc_pre_all_nax",
    .ins = &.{ "x", "fnp", "scale", "base", "eps", "cpre", "w" },
    .outs = &.{ "z", "h_tmp", "inv_h", "pre", "post", "comb", "h_out" },
    .source = HC_PRE_ALL_NAX_SOURCE,
    .header = HC_PRE_NAX_HEADER,
};

var hc_rms_split_def = Def{
    .name = "dsv41_hc_rms_split",
    .ins = &.{ "z", "h_tmp", "inv_h", "w", "eps" },
    .outs = &.{ "pre", "post", "comb", "h_out" },
    .source = HC_RMS_SPLIT_SOURCE,
    .header = VEC_LOAD_HEADER,
};

var hc_pre_nax_cache: [2][65]std.atomic.Value(u8) = @splat(@splat(.init(0)));
var hc_pre_all_nax_cache: [65]std.atomic.Value(u8) = @splat(.init(0));

/// Whether the active metallib provides the fused wide NAX hyper-connection kernels.
pub fn hcPreNaxReady(expand: bool, iters: usize) bool {
    if (iters < 65) {
        const slot = &hc_pre_nax_cache[@intFromBool(expand)][iters];
        const cached = slot.load(.acquire);
        if (cached != 0) return cached == 2;
        const ok = hcPreNaxReadyUncached(expand, iters);
        slot.store(if (ok) 2 else 1, .release);
        return ok;
    }
    return hcPreNaxReadyUncached(expand, iters);
}

fn hcPreNaxReadyUncached(expand: bool, iters: usize) bool {
    var r: catalog.Resolved = undefined;
    if (!catalog.resolve("dsv41_hc_fn_split", &.{.{ .name = "fn", .dtype = .float32 }}, &.{.float16}, &.{}, &r)) return false;
    const rms_ok = catalog.resolve(
        "dsv41_hc_rms_split",
        &.{
            .{ .name = "z", .dtype = .float32 },
            .{ .name = "h_tmp", .dtype = .bfloat16 },
            .{ .name = "inv_h", .dtype = .float32 },
            .{ .name = "w", .dtype = .bfloat16 },
            .{ .name = "eps", .dtype = .float32 },
        },
        &.{ .float32, .float32, .float32, .bfloat16 },
        &.{.{ .name = "ITERS", .value = .{ .int = @intCast(iters) } }},
        &r,
    );
    if (!rms_ok) return false;
    if (expand) {
        return catalog.resolve(
            "dsv41_hc_expand_mix_collapse_nax",
            &.{
                .{ .name = "x", .dtype = .bfloat16 },
                .{ .name = "y", .dtype = .bfloat16 },
                .{ .name = "spost", .dtype = .float32 },
                .{ .name = "scomb", .dtype = .float32 },
                .{ .name = "fnp", .dtype = .float16 },
                .{ .name = "scale", .dtype = .float32 },
                .{ .name = "base", .dtype = .float32 },
                .{ .name = "eps", .dtype = .float32 },
                .{ .name = "cpre", .dtype = .float32 },
            },
            &.{ .float32, .bfloat16, .float32, .bfloat16 },
            &.{},
            &r,
        );
    }
    return catalog.resolve(
        "dsv41_hc_mix_collapse_nax",
        &.{
            .{ .name = "x", .dtype = .bfloat16 },
            .{ .name = "fnp", .dtype = .float16 },
            .{ .name = "scale", .dtype = .float32 },
            .{ .name = "base", .dtype = .float32 },
            .{ .name = "eps", .dtype = .float32 },
            .{ .name = "cpre", .dtype = .float32 },
        },
        &.{ .float32, .bfloat16, .float32 },
        &.{},
        &r,
    );
}

fn hcFnSplit(sc: *Scope, fn_w: A) !A {
    const steps = dim(fn_w, 1) / 16;
    var fns: [1]A = undefined;
    try launch(sc, &hc_fn_split_def, &.{fn_w}, &.{
        .{ .shape = &.{ ci(steps), 1024 }, .dt = .float16 },
    }, .{ 32, ((steps + 3) / 4) * 4, 1 }, .{ 32, 4, 1 }, &.{}, &.{}, &fns);
    return fns[0];
}

fn hcRmsSplit(sc: *Scope, mix: A, col: A, rss: A, norm_w: A, eps: A, L: usize, D: usize, iters: usize) ![4]A {
    var rso: [4]A = undefined;
    try launch(sc, &hc_rms_split_def, &.{ mix, col, rss, norm_w, eps }, &.{
        .{ .shape = &.{ ci(L), 4 }, .dt = .float32 },
        .{ .shape = &.{ ci(L), 4 }, .dt = .float32 },
        .{ .shape = &.{ ci(L), 4, 4 }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(D) }, .dt = .bfloat16 },
    }, .{ 128, L, 1 }, .{ 128, 1, 1 }, &.{.{ .name = "ITERS", .v = ci(iters) }}, &.{}, &rso);
    return rso;
}

/// Whether the fused one-launch pre-stage (`dsv41_hc_pre_all_nax`: mix+collapse+rms+split in one kernel, the
/// `#854` up+mix epilogue port) serves: the NAX OS gate, the runtime catalog (metallib or JIT), and `hcFastOn`.
pub fn hcPreAllNaxReady(iters: usize) bool {
    if (!hcFastOn() or !nax_gate.verifyQmmNaxAvailable() or !nax_gate.qsaNaxOsOk()) return false;
    if (iters < 65) {
        const slot = &hc_pre_all_nax_cache[iters];
        const cached = slot.load(.acquire);
        if (cached != 0) return cached == 2;
        const ok = hcPreAllNaxReadyUncached(iters);
        slot.store(if (ok) 2 else 1, .release);
        return ok;
    }
    return hcPreAllNaxReadyUncached(iters);
}

fn hcPreAllNaxReadyUncached(iters: usize) bool {
    var r: catalog.Resolved = undefined;
    if (!catalog.resolve("dsv41_hc_fn_split", &.{.{ .name = "fn", .dtype = .float32 }}, &.{.float16}, &.{}, &r)) return false;
    return catalog.resolve(
        "dsv41_hc_pre_all_nax",
        &.{
            .{ .name = "x", .dtype = .bfloat16 },
            .{ .name = "fnp", .dtype = .float16 },
            .{ .name = "scale", .dtype = .float32 },
            .{ .name = "base", .dtype = .float32 },
            .{ .name = "eps", .dtype = .float32 },
            .{ .name = "cpre", .dtype = .float32 },
            .{ .name = "w", .dtype = .bfloat16 },
        },
        &.{ .float32, .bfloat16, .float32, .float32, .float32, .float32, .bfloat16 },
        &.{.{ .name = "ITERS", .value = .{ .int = @intCast(iters) } }},
        &r,
    );
}

/// Fused wide NAX `hcMix + hcCollapse + rms + hcSplit` in ONE launch (plain arm, `ex == null`).
pub fn hcPreAllNax(sc: *Scope, x: A, cpre: A, norm_w: A, hw: HcWeights, iters: usize, eps: A) !HcPreWideOut {
    const L = dim(x, 0);
    const D = dim(x, 2);
    var sub = sc.child();
    defer sub.deinit();
    const fns = try hcFnSplit(&sub, hw.fn_w);
    var o: [7]A = undefined;
    try launch(&sub, &hc_pre_all_nax_def, &.{ x, fns, hw.scale, hw.base, eps, cpre, norm_w }, &.{
        .{ .shape = &.{ ci(L), 24 }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(D) }, .dt = .bfloat16 },
        .{ .shape = &.{ci(L)}, .dt = .float32 },
        .{ .shape = &.{ ci(L), 4 }, .dt = .float32 },
        .{ .shape = &.{ ci(L), 4 }, .dt = .float32 },
        .{ .shape = &.{ ci(L), 4, 4 }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(D) }, .dt = .bfloat16 },
    }, .{ ((L + 15) / 16) * 128, 1, 1 }, .{ 128, 1, 1 }, &.{.{ .name = "ITERS", .v = ci(iters) }}, &.{}, &o);
    return .{ .h = try sc.share(o[6]), .sp = .{ .pre = try sc.share(o[3]), .post = try sc.share(o[4]), .comb = try sc.share(o[5]) }, .x1 = x };
}

/// Fused wide NAX `hcMix + hcCollapse + rmsSplit` (no expand, `ex == null`).
/// Runs `hcFnSplit` and the pre-RMS mix/collapse in a child scope so `fns`, `mix`, `col`, and `rss`
/// are released immediately after `hcRmsSplit` instead of staying pinned across attention and MoE.
/// Where the fused one-launch pre-stage (`hcPreAllNaxReady`) serves — the prefill widths — it runs instead,
/// so `z`, `h_tmp` and `inv_h` never round-trip through DRAM.
pub fn hcPreNax(sc: *Scope, x: A, cpre: A, norm_w: A, hw: HcWeights, iters: usize, eps: A) !HcPreWideOut {
    const L = dim(x, 0);
    const D = dim(x, 2);
    if (iters >= 1 and hcPreAllNaxReady(iters)) return hcPreAllNax(sc, x, cpre, norm_w, hw, iters, eps);
    var sub = sc.child();
    defer sub.deinit();
    const fns = try hcFnSplit(&sub, hw.fn_w);
    var mco: [3]A = undefined;
    try launch(&sub, &hc_mix_collapse_nax_def, &.{ x, fns, hw.scale, hw.base, eps, cpre }, &.{
        .{ .shape = &.{ ci(L), 24 }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(D) }, .dt = .bfloat16 },
        .{ .shape = &.{ci(L)}, .dt = .float32 },
    }, .{ ((L + 15) / 16) * 256, 1, 1 }, .{ 256, 1, 1 }, &.{}, &.{}, &mco);
    const rso = try hcRmsSplit(sc, mco[0], mco[1], mco[2], norm_w, eps, L, D, iters);
    return .{ .h = rso[3], .sp = .{ .pre = rso[0], .post = rso[1], .comb = rso[2] }, .x1 = x };
}

/// Fused wide NAX `hcExpand + hcMix + hcCollapse + rmsSplit` (`ex != null`).
/// Runs `hcFnSplit` and the pre-RMS expand/mix/collapse in a child scope so only `x1` and `rso`
/// outlive this call into the layer scope.
pub fn hcPreExNax(sc: *Scope, x: A, y_in: A, spost: A, scomb: A, cpre: A, norm_w: A, hw: HcWeights, iters: usize, eps: A) !HcPreWideOut {
    const L = dim(x, 0);
    const D = dim(x, 2);
    var sub = sc.child();
    defer sub.deinit();
    const y = if (mlx.mlx_array_dtype(y_in) == .bfloat16) y_in else try sub.astype(y_in, .bfloat16);
    const fns = try hcFnSplit(&sub, hw.fn_w);
    var mco: [4]A = undefined;
    try launch(&sub, &hc_expand_mix_collapse_nax_def, &.{ x, y, spost, scomb, fns, hw.scale, hw.base, eps, cpre }, &.{
        .{ .shape = &.{ ci(L), 24 }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(D) }, .dt = .bfloat16 },
        .{ .shape = &.{ci(L)}, .dt = .float32 },
        .{ .shape = &.{ ci(L), 4, ci(D) }, .dt = .bfloat16 },
    }, .{ ((L + 15) / 16) * 128, 1, 1 }, .{ 128, 1, 1 }, &.{}, &.{}, &mco);
    const x1 = try sc.share(mco[3]);
    const rso = try hcRmsSplit(sc, mco[0], mco[1], mco[2], norm_w, eps, L, D, iters);
    return .{ .h = rso[3], .x1 = x1, .sp = .{ .pre = rso[0], .post = rso[1], .comb = rso[2] } };
}

/// Whether `hcExpandFused` reproduces this GPU's `hcExpandOps` byte for byte; set by `probeHc`.
var hc_expand_tf32 = false;
var hc_expand_fp32 = false;

/// Tests only: the probe's verdict, so a test that counts work pins both expand arms on any GPU.
pub var hc_expand_probe_override: ?bool = null;

/// Outside TP, the FP32 probe can enable wide expansion even when hcExpandProbed is false.
pub fn hcExpandMode() enum { chain, tf32, fp32 } {
    return if (hc_expand_tf32) .tf32 else if (hc_expand_fp32) .fp32 else .chain;
}

pub fn hcExpandProbed() bool {
    return hc_expand_tf32 or (hc_expand_fp32 and (@import("../tp.zig").on() or hcExpandFp32NarrowOn()));
}

pub fn hcExpandIsFp32() bool {
    return !hc_expand_tf32 and hc_expand_fp32;
}

fn hcExpandFp32NarrowOn() bool {
    const v = std.c.getenv("SUSHI_DSV41_HC_EXPAND_FP32_NARROW") orelse return true;
    const sl = std.mem.span(v);
    return !std.mem.eql(u8, sl, "0") and !std.mem.eql(u8, sl, "false") and !std.mem.eql(u8, sl, "off");
}

pub fn hcExpandServes(x: A) bool {
    const fp32_ok = hc_expand_fp32 and (@import("../tp.zig").on() or hcExpandFp32NarrowOn() or (hcFastOn() and dim(x, 0) > w_mod.NARROW_ROWS));
    return (hc_expand_tf32 or fp32_ok) and dim(x, 1) == 4;
}

/// Vectorized 4-copy hyper-connection expand (`D % 4 == 0`, `HC == 4`): reads each `vec<T, 4>` of `x[0..3]` and `y`
/// ONCE per thread and writes all 4 output copies with coalesced `vec<T, 4>` stores, preserving exact TF32 truncation
/// and pairwise summation order (`(p0 + p1) + (p2 + p3)`).
pub const HC_EXPAND_V4_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const int d0 = int(thread_position_in_grid.x) * 4, l = int(thread_position_in_grid.y);
    \\const int D = x_shape[2];
    \\if (d0 >= D) return;
    \\const size_t xo = size_t(l) * 4 * D + d0;
    \\const auto x0 = dsv41_ld4(x + xo);
    \\const auto x1 = dsv41_ld4(x + xo + D);
    \\const auto x2 = dsv41_ld4(x + xo + 2 * D);
    \\const auto x3 = dsv41_ld4(x + xo + 3 * D);
    \\const auto yv = dsv41_ld4(y + size_t(l) * D + d0);
    \\const float4 fx0 = as_type<float4>(as_type<uint4>(float4(float(x0[0]), float(x0[1]), float(x0[2]), float(x0[3]))) & uint4(0xFFFFE000u));
    \\const float4 fx1 = as_type<float4>(as_type<uint4>(float4(float(x1[0]), float(x1[1]), float(x1[2]), float(x1[3]))) & uint4(0xFFFFE000u));
    \\const float4 fx2 = as_type<float4>(as_type<uint4>(float4(float(x2[0]), float(x2[1]), float(x2[2]), float(x2[3]))) & uint4(0xFFFFE000u));
    \\const float4 fx3 = as_type<float4>(as_type<uint4>(float4(float(x3[0]), float(x3[1]), float(x3[2]), float(x3[3]))) & uint4(0xFFFFE000u));
    \\const float4 fy  = float4(float(yv[0]), float(yv[1]), float(yv[2]), float(yv[3]));
    \\const float4 pv  = dsv41_ld4(post + size_t(l) * 4);
    \\const float4 c0  = as_type<float4>(as_type<uint4>(dsv41_ld4(comb + size_t(l) * 16 + 0)) & uint4(0xFFFFE000u));
    \\const float4 c1  = as_type<float4>(as_type<uint4>(dsv41_ld4(comb + size_t(l) * 16 + 4)) & uint4(0xFFFFE000u));
    \\const float4 c2  = as_type<float4>(as_type<uint4>(dsv41_ld4(comb + size_t(l) * 16 + 8)) & uint4(0xFFFFE000u));
    \\const float4 c3  = as_type<float4>(as_type<uint4>(dsv41_ld4(comb + size_t(l) * 16 + 12)) & uint4(0xFFFFE000u));
    \\#pragma clang loop unroll(full)
    \\for (int k = 0; k < 4; ++k) {
    \\  const float4 p0 = c0[k] * fx0;
    \\  const float4 p1 = c1[k] * fx1;
    \\  const float4 p2 = c2[k] * fx2;
    \\  const float4 p3 = c3[k] * fx3;
    \\  const float4 res = pv[k] * fy + ((p0 + p1) + (p2 + p3));
    \\  *(device metal::vec<T, 4>*)(out + xo + size_t(k) * D) = metal::vec<T, 4>(T(res.x), T(res.y), T(res.z), T(res.w));
    \\}
;

var hc_expand_v4_def = Def{ .name = "dsv41_hc_expand_v4", .ins = &.{ "x", "y", "post", "comb" }, .outs = &.{"out"}, .source = HC_EXPAND_V4_SOURCE, .header = VEC_LOAD_HEADER };

pub const HC_EXPAND_V4_FP32_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const int d0 = int(thread_position_in_grid.x) * 8, l = int(thread_position_in_grid.y);
    \\const int D = x_shape[2];
    \\if (d0 >= D) return;
    \\const float4 pv = dsv41_ld4(post + size_t(l) * 4);
    \\const float4 c0 = dsv41_ld4(comb + size_t(l) * 16 + 0);
    \\const float4 c1 = dsv41_ld4(comb + size_t(l) * 16 + 4);
    \\const float4 c2 = dsv41_ld4(comb + size_t(l) * 16 + 8);
    \\const float4 c3 = dsv41_ld4(comb + size_t(l) * 16 + 12);
    \\if (sizeof(T) == 2 && (D & 7) == 0 && d0 + 8 <= D) {
    \\  const size_t xo = size_t(l) * 4 * D + d0;
    \\  const uint4 r0 = *(const device uint4*)(x + xo);
    \\  const uint4 r1 = *(const device uint4*)(x + xo + D);
    \\  const uint4 r2 = *(const device uint4*)(x + xo + 2 * D);
    \\  const uint4 r3 = *(const device uint4*)(x + xo + 3 * D);
    \\  const uint4 ry = *(const device uint4*)(y + size_t(l) * D + d0);
    \\  const uint w0[4] = { r0.x, r0.y, r0.z, r0.w };
    \\  const uint w1[4] = { r1.x, r1.y, r1.z, r1.w };
    \\  const uint w2[4] = { r2.x, r2.y, r2.z, r2.w };
    \\  const uint w3[4] = { r3.x, r3.y, r3.z, r3.w };
    \\  const uint wy[4] = { ry.x, ry.y, ry.z, ry.w };
    \\  uint oq[4][4];
    \\  #pragma clang loop unroll(full)
    \\  for (int p = 0; p < 4; ++p) {
    \\    const float2 fx0 = float2(as_type<float>(w0[p] << 16), as_type<float>(w0[p] & 0xffff0000u));
    \\    const float2 fx1 = float2(as_type<float>(w1[p] << 16), as_type<float>(w1[p] & 0xffff0000u));
    \\    const float2 fx2 = float2(as_type<float>(w2[p] << 16), as_type<float>(w2[p] & 0xffff0000u));
    \\    const float2 fx3 = float2(as_type<float>(w3[p] << 16), as_type<float>(w3[p] & 0xffff0000u));
    \\    const float2 fy  = float2(as_type<float>(wy[p] << 16), as_type<float>(wy[p] & 0xffff0000u));
    \\    #pragma clang loop unroll(full)
    \\    for (int k = 0; k < 4; ++k) {
    \\      const float2 p0 = c0[k] * fx0;
    \\      const float2 p1 = c1[k] * fx1;
    \\      const float2 p2 = c2[k] * fx2;
    \\      const float2 p3 = c3[k] * fx3;
    \\      const float2 res = pv[k] * fy + ((p0 + p1) + (p2 + p3));
    \\      const bfloat b0 = bfloat(res.x), b1 = bfloat(res.y);
    \\      oq[k][p] = uint(as_type<ushort>(b0)) | (uint(as_type<ushort>(b1)) << 16);
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int k = 0; k < 4; ++k) {
    \\    *(device uint4*)(out + xo + size_t(k) * D) = uint4(oq[k][0], oq[k][1], oq[k][2], oq[k][3]);
    \\  }
    \\  return;
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int half_i = 0; half_i < 2; ++half_i) {
    \\  const int dc = d0 + half_i * 4;
    \\  if (dc < D) {
    \\    const size_t xo = size_t(l) * 4 * D + dc;
    \\    const auto x0 = dsv41_ld4(x + xo);
    \\    const auto x1 = dsv41_ld4(x + xo + D);
    \\    const auto x2 = dsv41_ld4(x + xo + 2 * D);
    \\    const auto x3 = dsv41_ld4(x + xo + 3 * D);
    \\    const auto yv = dsv41_ld4(y + size_t(l) * D + dc);
    \\    const float4 fx0 = float4(float(x0[0]), float(x0[1]), float(x0[2]), float(x0[3]));
    \\    const float4 fx1 = float4(float(x1[0]), float(x1[1]), float(x1[2]), float(x1[3]));
    \\    const float4 fx2 = float4(float(x2[0]), float(x2[1]), float(x2[2]), float(x2[3]));
    \\    const float4 fx3 = float4(float(x3[0]), float(x3[1]), float(x3[2]), float(x3[3]));
    \\    const float4 fy  = float4(float(yv[0]), float(yv[1]), float(yv[2]), float(yv[3]));
    \\    #pragma clang loop unroll(full)
    \\    for (int k = 0; k < 4; ++k) {
    \\      const float4 p0 = c0[k] * fx0;
    \\      const float4 p1 = c1[k] * fx1;
    \\      const float4 p2 = c2[k] * fx2;
    \\      const float4 p3 = c3[k] * fx3;
    \\      const float4 res = pv[k] * fy + ((p0 + p1) + (p2 + p3));
    \\      *(device metal::vec<T, 4>*)(out + xo + size_t(k) * D) = metal::vec<T, 4>(T(res.x), T(res.y), T(res.z), T(res.w));
    \\    }
    \\  }
    \\}
;

var hc_expand_v4_fp32_def = Def{ .name = "dsv41_hc_expand_v4_fp32", .ins = &.{ "x", "y", "post", "comb" }, .outs = &.{"out"}, .source = HC_EXPAND_V4_FP32_SOURCE, .header = VEC_LOAD_HEADER };

/// `hcExpand` of four copies in one kernel, in `x`'s dtype; valid only where `hcExpandServes`.
pub fn hcExpandFused(sc: *Scope, x: A, y: A, post: A, comb: A) !A {
    return hcExpandFusedDef(sc, x, y, post, comb, !hc_expand_tf32 and hc_expand_fp32);
}

/// Writes `hcExpandFused` directly into pre-allocated sole Cooler buffer `dst` (`[>= L*4*D, 1]` of `x`'s dtype)
/// via `metal_def.launchInPlace` (zero intermediate allocation, zero `storeFixed` copy, bit-exact to `hcExpandFused`).
/// Returns `false` without mutating `dst` when `sc.s` is not Cooler, `dst` is not sole/eligible, or `x` falls back.
pub fn hcExpandFusedInto(sc: *Scope, dst: A, x: A, y: A, post: A, comb: A) !bool {
    return hcExpandFusedDefInto(sc, dst, x, y, post, comb, !hc_expand_tf32 and hc_expand_fp32);
}

fn hcExpandFusedDefInto(sc: *Scope, dst: A, x: A, y: A, post: A, comb: A, fp32: bool) !bool {
    if (!mlx.engine.isStream(sc.s) or dst.ctx == null or !mlx.engine.isOurs(dst)) return false;
    const sh = mlx.getShape(x);
    if (sh.len != 3 or sh[1] != 4 or sh[0] <= 0 or sh[2] <= 0 or @rem(sh[2], 4) != 0) return false;
    const ysh = mlx.getShape(y);
    if (ysh.len != 2 or ysh[0] != sh[0] or ysh[1] != sh[2]) return false;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float32) return false;
    if (mlx.mlx_array_dtype(y) != dt or mlx.mlx_array_dtype(dst) != dt) return false;
    const L: usize = @intCast(sh[0]);
    const D: usize = @intCast(sh[2]);
    const dsh = mlx.getShape(dst);
    if (dsh.len != 2 or dsh[1] != 1 or dsh[0] < 0 or mlx.mlx_array_size(x) > @as(usize, @intCast(dsh[0]))) return false;
    if (!(mlx.engine.sole(dst) catch false)) return false;
    const def = if (fp32) &hc_expand_v4_fp32_def else &hc_expand_v4_def;
    const chunks: usize = if (fp32) (D + 7) / 8 else D / 4;
    const tg: usize = if (fp32 and L <= w_mod.NARROW_ROWS) 32 else 256;
    return metal_def.launchInPlace(sc.s, def, &.{ x, y, post, comb }, &.{.{ .shape = sh, .dt = dt }}, .{ (chunks + tg - 1) / tg * tg, L, 1 }, .{ tg, 1, 1 }, &.{}, &.{.{ .name = "T", .dt = dt }}, &.{dst});
}

fn hcExpandFusedDef(sc: *Scope, x: A, y: A, post: A, comb: A, fp32: bool) !A {
    const sh = mlx.getShape(x);
    if (sh.len == 3 and sh[1] == 4 and sh[0] > 0 and sh[2] > 0 and @rem(sh[2], 4) == 0) {
        const dt = mlx.mlx_array_dtype(x);
        if (dt == .bfloat16 or dt == .float32) {
            const L: usize = @intCast(sh[0]);
            const D: usize = @intCast(sh[2]);
            var o: [1]A = undefined;
            const def = if (fp32) &hc_expand_v4_fp32_def else &hc_expand_v4_def;
            const chunks: usize = if (fp32) (D + 7) / 8 else D / 4;
            const tg: usize = if (fp32 and L <= w_mod.NARROW_ROWS) 32 else 256;
            try launch(sc, def, &.{ x, y, post, comb }, &.{.{ .shape = sh, .dt = dt }}, .{ (chunks + tg - 1) / tg * tg, L, 1 }, .{ tg, 1, 1 }, &.{}, &.{.{ .name = "T", .dt = dt }}, &o);
            return o[0];
        }
    }
    return sc.keep(try hck.expand(sc.s, x, y, post, comb, true));
}

/// The same bytes with a thread a column writing all four copies: the previous grid, kept for the microbench.
pub fn hcExpandPerColumn(sc: *Scope, x: A, y: A, post: A, comb: A) !A {
    return sc.keep(try hck.expand(sc.s, x, y, post, comb, false));
}

/// The top-k kernels at a width this GPU grants (`sparse_select.probeTopk`): the load runs it.
pub const probeTopk = sel.probeTopk;

/// Metal caps a register-heavy kernel's threadgroup below 1024 on some GPUs (M1, M2): launches every hyper-connection
/// kernel once at `hc_tg` threads and halves it until they run, then checks `hcExpandFused` against the chain.
pub fn probeHc(gpa: std.mem.Allocator, s: mlx.mlx_stream, hc: usize, D: usize, iters: usize) !void {
    defer mlx.expected_refusal = null;
    while (true) {
        // The floor's refusal is the load's error, logged as one.
        mlx.expected_refusal = if (hck.hc_tg > 32) "Thread group size" else null;
        probeHcOnce(gpa, s, hc, D, iters) catch |e| {
            if (e != error.MlxError or hck.hc_tg <= 32 or !mlx.takeErrorIf("Thread group size")) return e;
            hck.hc_tg /= 2;
            continue;
        };
        break;
    }
    mlx.expected_refusal = null;
    // The wide mix and norm and the narrow stage sum a row's terms in one order only where the thread count suits D: a
    // GPU that granted fewer than the widest group is held to it (the widest is the bytes every pack was made on).
    while (hck.hc_tg < hc_tg_widest and hck.hc_tg > 32 and !try hcStageAgrees(gpa, s, hc, D, iters)) hck.hc_tg /= 2;
    if (hck.hc_tg < hc_tg_widest) log.info("[dsv41] hyper-connection kernels run {d} threads a group on this GPU (widest {d})\n", .{ hck.hc_tg, hc_tg_widest });
    if (hc_expand_probe_override) |ov| {
        hc_expand_tf32 = ov;
        hc_expand_fp32 = false;
    } else if (hc == 4) {
        hc_expand_tf32 = probeHcExpand(gpa, s, D, false);
        hc_expand_fp32 = !hc_expand_tf32 and probeHcExpand(gpa, s, D, true);
        log.info("[dsv41] hc expand probe: tf32={} fp32={}\n", .{ hc_expand_tf32, hc_expand_fp32 });
    } else {
        hc_expand_tf32 = false;
        hc_expand_fp32 = false;
    }
}

/// An f32 array of the shape, uniform in [-scale, scale] (or [0, scale]) from a fixed generator.
fn hostNoise(sc: *Scope, shape: []const c_int, seed: u64, scale: f32, positive: bool) !A {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const vals = try sc.a.alloc(f32, n);
    defer sc.a.free(vals);
    var prng = std.Random.DefaultPrng.init(seed);
    for (vals) |*v| {
        const u = prng.random().float(f32);
        v.* = if (positive) u * scale else (2 * u - 1) * scale;
    }
    return sc.floats(vals, shape);
}

/// Whether a row's mixes and normed input are the same bits through the narrow stage and through the wide pair, in both
/// dtypes, at the current `hc_tg`: a prompt's cut must not change a byte.
fn hcStageAgrees(gpa: std.mem.Allocator, s: mlx.mlx_stream, hc: usize, D: usize, iters: usize) !bool {
    const mix = (2 + hc) * hc;
    const rows = 3;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        var sc = Scope.plain(gpa, s);
        defer sc.deinit();
        const l: c_int = rows;
        // Host-made values: the load may run in the engine's scope, which has no random ops.
        const cpre = try hostNoise(&sc, &.{ l, ci(hc) }, 133, 0.6, true);
        const x = try sc.astype(try hostNoise(&sc, &.{ l, ci(hc), ci(D) }, 131, 1.5, false), dt);
        const w = try sc.astype(try hostNoise(&sc, &.{ci(D)}, 134, 0.2, false), dt);
        const hw = HcWeights{ .fn_w = try hostNoise(&sc, &.{ ci(mix), ci(hc * D) }, 135, 0.02, false), .scale = try f32Const(&sc, &.{ 0.3, 0.5, 0.7 }), .base = try hostNoise(&sc, &.{ci(mix)}, 136, 0.5, false) };
        const eps = try hcEps(&sc, 1e-6, 1e-6);
        const wide_z = try hcMix(&sc, x, hw, eps);
        const wide = try hcNorm(&sc, wide_z, x, cpre, w, iters, eps);
        const wz = try sc_mod.hostF32(wide_z);
        const wh = try hostOf(&sc, wide.h);
        for (0..rows) |r| {
            const st = try hcStage(&sc, try sc.slice(x, 0, @intCast(r), @intCast(r + 1)), null, try sc.slice(cpre, 0, @intCast(r), @intCast(r + 1)), w, hw, eps);
            if (!bitsEqual(try sc_mod.hostF32(st.z), wz[r * mix ..][0..mix]) or !bitsEqual(try hostOf(&sc, st.h), wh[r * D ..][0..D])) return false;
        }
    }
    return true;
}

/// The fused expand against the chain on random streams of both dtypes at a wide and a narrow row count.
fn probeHcExpand(gpa: std.mem.Allocator, s: mlx.mlx_stream, D: usize, fp32: bool) bool {
    var sc = Scope.plain(gpa, s);
    defer sc.deinit();
    return probeHcExpandIn(&sc, D, fp32) catch |e| blk: {
        // A probe that could not run is not a GPU whose matmul differs: the reason is said, never swallowed.
        var buf: [512]u8 = undefined;
        @import("../log.zig").warn("[dsv41] the hc expand probe did not run ({s}: {s}); the op chain serves\n", .{ @errorName(e), mlx.takeError(&buf) orelse "no reason given" });
        break :blk false;
    };
}

/// Normal values made on the host, so the probe runs on whichever stream the forwards do and asks MLX for no key.
fn probeValues(sc: *Scope, shape: []const c_int, seed: u64, std_dev: f32) !A {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const values = try sc.a.alloc(f32, n);
    defer sc.a.free(values);
    var prng = std.Random.DefaultPrng.init(seed);
    for (values) |*v| v.* = prng.random().floatNorm(f32) * std_dev;
    return sc.floats(values, shape);
}

fn probeHcExpandIn(sc: *Scope, D: usize, fp32: bool) !bool {
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]c_int{ 5, 48 }) |L| {
        const d: c_int = ci(D);
        const x = try sc.astype(try probeValues(sc, &.{ L, 4, d }, 171, 1.5), dt);
        const y = try sc.astype(try probeValues(sc, &.{ L, d }, 172, 1.0), dt);
        const post = try probeValues(sc, &.{ L, 4 }, 173, 0.7);
        const comb = try probeValues(sc, &.{ L, 4, 4 }, 174, 0.5);
        const want = try sc_mod.hostF32(try sc.astype(try w_mod.hcExpandOps(sc, x, y, post, comb), .float32));
        const got = try sc_mod.hostF32(try sc.astype(try hcExpandFusedDef(sc, x, y, post, comb, fp32), .float32));
        if (fp32) {
            const rel = maxRelDiff(got, want);
            const lim: f64 = if (dt == .bfloat16) 1e-2 else 1e-5;
            if (rel > lim) {
                log.info("[dsv41] hc expand fp32 probe mismatch dt={s} L={d} rel={e:.3}\n", .{ @tagName(dt), L, rel });
                return false;
            }
        } else {
            if (!std.mem.eql(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got))) return false;
        }
    };
    return true;
}

fn probeHcOnce(gpa: std.mem.Allocator, s: mlx.mlx_stream, hc: usize, D: usize, iters: usize) !void {
    var sc = Scope.plain(gpa, s);
    defer sc.deinit();
    const dt = mlx.mlx_dtype.bfloat16;
    const mix = (2 + hc) * hc;
    const x = try sc.zeros(&.{ 1, ci(hc), ci(D) }, dt);
    const hw = HcWeights{ .fn_w = try sc.zeros(&.{ ci(mix), ci(hc * D) }, .float32), .scale = try sc.zeros(&.{3}, .float32), .base = try sc.zeros(&.{ci(mix)}, .float32) };
    const cpre = try sc.zeros(&.{ 1, ci(hc) }, .float32);
    const w = try sc.zeros(&.{ci(D)}, dt);
    const eps = try hcEps(&sc, 1e-6, 1e-6);
    const plain = try hcStage(&sc, x, null, cpre, w, hw, eps);
    const y = try sc.zeros(&.{ 1, ci(D) }, dt);
    const prev = HcSplit{ .pre = cpre, .post = try sc.zeros(&.{ 1, ci(hc) }, .float32), .comb = try sc.zeros(&.{ 1, ci(hc), ci(hc) }, .float32) };
    const expanded = try hcStage(&sc, x, .{ .y = y, .prev = .{ .split = prev } }, sc_mod.none, w, hw, eps);
    const expanded_z = try hcStage(&sc, x, .{ .y = y, .prev = .{ .z = .{ .z = plain.z, .iters = iters } } }, sc_mod.none, w, hw, eps);
    const wide_z = try hcMix(&sc, x, hw, eps);
    const wide = try hcNorm(&sc, wide_z, x, cpre, w, iters, eps);
    const sp = try hcSplitZ(&sc, plain.z, hc, iters, eps);
    try sc_mod.evalAll(&.{ plain.h, expanded.h, expanded.x1, expanded_z.h, expanded_z.x1, wide.h, wide.sp.comb, sp.comb });
}

// ── Engram ───────────────────────────────────────────────────────────────

/// The threads MLX's sum gives a contiguous row of `n` floats (`threadgroup_size_from_row_size`); at 64 or fewer one
/// thread adds the row in order (`row_reduce_small`).
fn mlxRowReduceThreads(n: usize) usize {
    if (n <= 64) return 1;
    if (n <= 512) return 32;
    if (n <= 1024) return 128;
    return @min(1024, ((n + 3) / 4 + 31) / 32 * 32);
}

/// Threadgroup width for ablated Engram kernels: caps at 512 on M1/M2 (generation <= 14) where
/// `dsv41_engram_abl`'s pipeline limit is 640; M3+ keeps MLX's full row-reduce width.
pub fn engramAblReduceThreads(n: usize) usize {
    const tg = mlxRowReduceThreads(n);
    const gen = device.current().generation;
    return if (gen > 0 and gen <= 14) @min(tg, 512) else tg;
}

/// `engramGateOps` for one (row l, copy j) of the stream `x` [L, hc, D], `kv` the `wkv` rows [L, (hc + 1) * D]: the
/// three row sums in MLX's order (`mlxRowReduceThreads`: each thread its 4-wide blocks then its tail, simd sums, then
/// the simdgroup partials), then every op of the chain in its order, uncontracted, so the bits are the chain's.
/// cst = {1 / D, eps, 1 / sqrt(D)}.
pub const ENGRAM_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint t = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int TG = threads_per_threadgroup.x, j = threadgroup_position_in_grid.y, l = threadgroup_position_in_grid.z;
    \\const int HC = qk_shape[0], D = qk_shape[1];
    \\const size_t xo = (size_t(l) * HC + j) * D, ko = size_t(l) * (HC + 1) * D + size_t(j) * D, vo = size_t(l) * (HC + 1) * D + size_t(HC) * D;
    \\using KElem = metal::remove_const_t<metal::remove_addrspace_t<metal::remove_reference_t<decltype(kv[0])>>>;
    \\threadgroup float part[3][32];
    \\threadgroup float gate_s;
    \\float sh = 0.0f, sk = 0.0f, sd = 0.0f;
    \\const int blocks = D / (TG * 4), extra = D - blocks * TG * 4;
    \\const bool cached = (D <= TG * 8);
    \\float h_buf[8];
    \\for (int b = 0; b <= blocks; ++b) {
    \\  const int c0 = b * TG * 4 + int(t) * 4;
    \\  const int n = b < blocks ? 4 : metal::clamp(extra - int(t) * 4, 0, 4);
    \\  if (n == 4 && (D & 3) == 0) {
    \\    const metal::vec<OT, 4> xv = dsv41_ld4(x + xo + c0);
    \\    const metal::vec<KElem, 4> kv4 = dsv41_ld4(kv + ko + c0);
    \\    const float4 qv = dsv41_ld4(qk + size_t(j) * D + c0);
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 4; ++i) {
    \\      const float hv = float(xv[i]), kk = float(kv4[i]);
    \\      if (cached) h_buf[b * 4 + i] = hv;
    \\      const float h2 = hv * hv, k2 = kk * kk, hq = hv * qv[i];
    \\      const float p = hq * kk;
    \\      sh = h2 + sh;
    \\      sk = k2 + sk;
    \\      sd = p + sd;
    \\    }
    \\  } else {
    \\    for (int i = 0; i < n; ++i) {
    \\      const float hv = float(x[xo + c0 + i]), kk = float(kv[ko + c0 + i]);
    \\      if (cached) h_buf[b * 4 + i] = hv;
    \\      const float h2 = hv * hv, k2 = kk * kk, hq = hv * qk[size_t(j) * D + c0 + i];
    \\      const float p = hq * kk;
    \\      sh = h2 + sh;
    \\      sk = k2 + sk;
    \\      sd = p + sd;
    \\    }
    \\  }
    \\}
    \\if (TG > 1) {
    \\  sh = metal::simd_sum(sh);
    \\  sk = metal::simd_sum(sk);
    \\  sd = metal::simd_sum(sd);
    \\}
    \\if (TG > 32) {
    \\  if (lane == 0) { part[0][sg] = sh; part[1][sg] = sk; part[2][sg] = sd; }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  const bool own = int(t) < TG / 32;
    \\  sh = metal::simd_sum(own ? part[0][t] : 0.0f);
    \\  sk = metal::simd_sum(own ? part[1][t] : 0.0f);
    \\  sd = metal::simd_sum(own ? part[2][t] : 0.0f);
    \\}
    \\if (t == 0) {
    \\  const float mh = sh * cst[0], mk = sk * cst[0];
    \\  const float eh = mh + cst[1], ek = mk + cst[1];
    \\  const float rh = metal::precise::rsqrt(eh), rk = metal::precise::rsqrt(ek);
    \\  const float rr = rh * rk;
    \\  const float d1 = sd * rr;
    \\  const float dot = d1 * cst[2];
    \\  const float ad = metal::abs(dot);
    \\  const float mg = metal::precise::sqrt(metal::isnan(ad) || ad > 1e-6f ? ad : 1e-6f);
    \\  const float s = dot < 0.0f ? -mg : mg;
    \\  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(s)));
    \\  gate_s = s < 0.0f ? y : 1.0f - y;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const float g = gate_s;
    \\if (cached) {
    \\  for (int b = 0; b <= blocks; ++b) {
    \\    const int c0 = b * TG * 4 + int(t) * 4;
    \\    const int n = b < blocks ? 4 : metal::clamp(extra - int(t) * 4, 0, 4);
    \\    if (n == 4 && (D & 3) == 0) {
    \\      const metal::vec<KElem, 4> vv = dsv41_ld4(kv + vo + c0);
    \\      metal::vec<OT, 4> ov;
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < 4; ++i) ov[i] = OT(h_buf[b * 4 + i] + g * float(vv[i]));
    \\      *(device metal::vec<OT, 4>*)(out + xo + c0) = ov;
    \\    } else {
    \\      for (int i = 0; i < n; ++i) {
    \\        const float gv = g * float(kv[vo + c0 + i]);
    \\        out[xo + c0 + i] = OT(h_buf[b * 4 + i] + gv);
    \\      }
    \\    }
    \\  }
    \\} else {
    \\  for (int c = t; c < D; c += TG) {
    \\    const float gv = g * float(kv[vo + c]);
    \\    out[xo + c] = OT(float(x[xo + c]) + gv);
    \\  }
    \\}
;

/// Fused ablated Engram gate (`ENGRAM_SOURCE` + value projection `v - (dot(v, dir) * strength) * dir` in f32):
/// eliminates the ~670 MB f32 op-chain intermediates when `--ablation` is active. `cst = {1/D, eps, 1/sqrt(D), strength}`.
pub const ENGRAM_ABL_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint t = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int TG = threads_per_threadgroup.x, j = threadgroup_position_in_grid.y, l = threadgroup_position_in_grid.z;
    \\const int HC = qk_shape[0], D = qk_shape[1];
    \\const size_t xo = (size_t(l) * HC + j) * D, ko = size_t(l) * (HC + 1) * D + size_t(j) * D, vo = size_t(l) * (HC + 1) * D + size_t(HC) * D;
    \\using KElem = metal::remove_const_t<metal::remove_addrspace_t<metal::remove_reference_t<decltype(kv[0])>>>;
    \\threadgroup float part[4][32];
    \\threadgroup float gate_s, dot_s;
    \\float sh = 0.0f, sk = 0.0f, sd = 0.0f, sv = 0.0f;
    \\const int blocks = D / (TG * 4), extra = D - blocks * TG * 4;
    \\const bool cached = (D <= TG * 8);
    \\metal::vec<OT, 4> h_buf[2];
    \\metal::vec<KElem, 4> v_buf[2];
    \\float4 d_buf[2];
    \\for (int b = 0; b <= blocks; ++b) {
    \\  const int c0 = b * TG * 4 + int(t) * 4;
    \\  const int n = b < blocks ? 4 : metal::clamp(extra - int(t) * 4, 0, 4);
    \\  if (n == 4 && (D & 3) == 0) {
    \\    const metal::vec<OT, 4> xv = dsv41_ld4(x + xo + c0);
    \\    const metal::vec<KElem, 4> kv4 = dsv41_ld4(kv + ko + c0);
    \\    const metal::vec<KElem, 4> vv4 = dsv41_ld4(kv + vo + c0);
    \\    const float4 qv = dsv41_ld4(qk + size_t(j) * D + c0);
    \\    const float4 dv4 = dsv41_ld4(dir + c0);
    \\    if (cached) { h_buf[b] = xv; v_buf[b] = vv4; d_buf[b] = dv4; }
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 4; ++i) {
    \\      const float hv = float(xv[i]), kk = float(kv4[i]), vv = float(vv4[i]);
    \\      sh = hv * hv + sh;
    \\      sk = kk * kk + sk;
    \\      sd = (hv * qv[i]) * kk + sd;
    \\      sv = vv * dv4[i] + sv;
    \\    }
    \\  } else {
    \\    for (int i = 0; i < n; ++i) {
    \\      const float hv = float(x[xo + c0 + i]), kk = float(kv[ko + c0 + i]);
    \\      const float vv = float(kv[vo + c0 + i]), dv = dir[c0 + i];
    \\      sh = hv * hv + sh;
    \\      sk = kk * kk + sk;
    \\      sd = (hv * qk[size_t(j) * D + c0 + i]) * kk + sd;
    \\      sv = vv * dv + sv;
    \\    }
    \\  }
    \\}
    \\if (TG > 1) {
    \\  sh = metal::simd_sum(sh);
    \\  sk = metal::simd_sum(sk);
    \\  sd = metal::simd_sum(sd);
    \\  sv = metal::simd_sum(sv);
    \\}
    \\if (TG > 32) {
    \\  if (lane == 0) { part[0][sg] = sh; part[1][sg] = sk; part[2][sg] = sd; part[3][sg] = sv; }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  const bool own = int(t) < TG / 32;
    \\  sh = metal::simd_sum(own ? part[0][t] : 0.0f);
    \\  sk = metal::simd_sum(own ? part[1][t] : 0.0f);
    \\  sd = metal::simd_sum(own ? part[2][t] : 0.0f);
    \\  sv = metal::simd_sum(own ? part[3][t] : 0.0f);
    \\}
    \\if (t == 0) {
    \\  const float mh = sh * cst[0], mk = sk * cst[0];
    \\  const float eh = mh + cst[1], ek = mk + cst[1];
    \\  const float rh = metal::precise::rsqrt(eh), rk = metal::precise::rsqrt(ek);
    \\  const float rr = rh * rk;
    \\  const float d1 = sd * rr;
    \\  const float dot = d1 * cst[2];
    \\  const float ad = metal::abs(dot);
    \\  const float mg = metal::precise::sqrt(metal::isnan(ad) || ad > 1e-6f ? ad : 1e-6f);
    \\  const float s = dot < 0.0f ? -mg : mg;
    \\  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(s)));
    \\  gate_s = s < 0.0f ? y : 1.0f - y;
    \\  dot_s = sv * cst[3];
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const float g = gate_s, ds = dot_s;
    \\if (cached && (D & 3) == 0) {
    \\  for (int b = 0; b <= blocks; ++b) {
    \\    const int c0 = b * TG * 4 + int(t) * 4;
    \\    const int n = b < blocks ? 4 : metal::clamp(extra - int(t) * 4, 0, 4);
    \\    if (n == 4) {
    \\      metal::vec<OT, 4> ov;
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < 4; ++i) {
    \\        const float v_proj = float(v_buf[b][i]) - ds * d_buf[b][i];
    \\        ov[i] = OT(float(h_buf[b][i]) + g * v_proj);
    \\      }
    \\      *(device metal::vec<OT, 4>*)(out + xo + c0) = ov;
    \\    }
    \\  }
    \\} else {
    \\  for (int c = t; c < D; c += TG) {
    \\    const float v_proj = float(kv[vo + c]) - ds * dir[c];
    \\    out[xo + c] = OT(float(x[xo + c]) + g * v_proj);
    \\  }
    \\}
;

var engram_def = Def{ .name = "dsv41_engram", .ins = &.{ "x", "kv", "qk", "cst" }, .outs = &.{"out"}, .source = ENGRAM_SOURCE, .header = VEC_LOAD_HEADER };
var engram_abl_def = Def{ .name = "dsv41_engram_abl", .ins = &.{ "x", "kv", "qk", "cst", "dir" }, .outs = &.{"out"}, .source = ENGRAM_ABL_SOURCE, .header = VEC_LOAD_HEADER };

/// Fused directional ablation projection: `out = OT(float(x) - (dot(float(x), dir) * strength) * dir)`,
/// one threadgroup per row with register-cached vec4 loads for `D <= TG * 32` (`D = 5120`, `TG = 256` -> 5 vec4s/thread).
/// `cst = {strength}`. Eliminates the 6-op f32 MLX chain and intermediate allocations at every residual write.
pub const ABL_PROJ_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint t = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int TG = threads_per_threadgroup.x, row = threadgroup_position_in_grid.y;
    \\const int D = dir_shape[0];
    \\const size_t base = size_t(row) * size_t(D);
    \\const int blocks = D / (TG * 4);
    \\const int extra = D - blocks * TG * 4;
    \\const int n_iters = blocks + (extra > 0 ? 1 : 0);
    \\const bool cached = n_iters <= 8 && (D & 3) == 0;
    \\float x_buf[8][4];
    \\float d_buf[8][4];
    \\float acc = 0.0f;
    \\if (cached) {
    \\  for (int b = 0; b < n_iters; ++b) {
    \\    const int c0 = b * TG * 4 + int(t) * 4;
    \\    const bool ok = b < blocks || (int(t) * 4 < extra);
    \\    if (ok) {
    \\      const metal::vec<OT, 4> xv = dsv41_ld4(x + base + c0);
    \\      const float4 dv = dsv41_ld4(dir + c0);
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < 4; ++i) {
    \\        x_buf[b][i] = float(xv[i]);
    \\        d_buf[b][i] = dv[i];
    \\        acc += x_buf[b][i] * d_buf[b][i];
    \\      }
    \\    }
    \\  }
    \\} else {
    \\  for (int c = int(t); c < D; c += TG) acc += float(x[base + c]) * dir[c];
    \\}
    \\acc = metal::simd_sum(acc);
    \\threadgroup float part[32];
    \\threadgroup float coeff_s;
    \\if (TG > 32) {
    \\  if (lane == 0) part[sg] = acc;
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  const bool own = int(t) < TG / 32;
    \\  acc = metal::simd_sum(own ? part[t] : 0.0f);
    \\}
    \\if (t == 0) coeff_s = acc * cst[0];
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const float coeff = coeff_s;
    \\if (cached) {
    \\  for (int b = 0; b < n_iters; ++b) {
    \\    const int c0 = b * TG * 4 + int(t) * 4;
    \\    const bool ok = b < blocks || (int(t) * 4 < extra);
    \\    if (ok) {
    \\      metal::vec<OT, 4> ov;
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < 4; ++i) ov[i] = OT(x_buf[b][i] - coeff * d_buf[b][i]);
    \\      *(device metal::vec<OT, 4>*)(out + base + c0) = ov;
    \\    }
    \\  }
    \\} else {
    \\  for (int c = int(t); c < D; c += TG) out[base + c] = OT(float(x[base + c]) - coeff * dir[c]);
    \\}
;

var abl_proj_def = Def{ .name = "dsv41_abl_proj", .ins = &.{ "x", "dir", "cst" }, .outs = &.{"out"}, .source = ABL_PROJ_SOURCE, .header = VEC_LOAD_HEADER };

/// Fused directional ablation projection on `x` `[..., D]` with unit `dir` `[D]` (f32) and scalar `strength`.
pub fn ablProject(sc: *Scope, x: A, dir: A, strength: f32) !A {
    const sh = mlx.getShape(x);
    const D = dim(dir, 0);
    if (D == 0 or sh.len == 0 or dim(x, -1) != D) return error.Dsv41ProjectionShape;
    var rows: usize = 1;
    for (sh[0 .. sh.len - 1]) |v| {
        if (v < 0) return error.Dsv41ProjectionShape;
        rows = try std.math.mul(usize, rows, @intCast(v));
    }
    if (rows == 0) return sc.share(x);
    const dt = mlx.mlx_array_dtype(x);
    const tg: usize = if (D <= 64) 32 else if (D <= 512) 64 else if (D <= 2048) 128 else 256;
    const cst = try f32Const(sc, &.{strength});
    var o: [1]A = undefined;
    try launch(sc, &abl_proj_def, &.{ x, dir, cst }, &.{.{ .shape = sh, .dt = dt }}, .{ tg, rows, 1 }, .{ tg, 1, 1 }, &.{}, &.{.{ .name = "OT", .dt = dt }}, &o);
    return o[0];
}

/// The Engram gate on the stream `x` `[L, hc, D]` from the `wkv` rows `kv` and `qk` `[hc, D]` (f32): the stream plus
/// the gated shared value, in `x`'s dtype.
pub fn engramGate(sc: *Scope, x: A, kv: A, qk: A, eps: f32) !A {
    const D = dim(x, 2);
    const tg = mlxRowReduceThreads(D);
    const dt = mlx.mlx_array_dtype(x);
    const cst = try f32Const(sc, &.{ @floatCast(1.0 / @as(f64, @floatFromInt(D))), eps, 1.0 / @sqrt(@as(f32, @floatFromInt(D))) });
    var o: [1]A = undefined;
    try launch(sc, &engram_def, &.{ x, kv, qk, cst }, &.{.{ .shape = mlx.getShape(x), .dt = dt }}, .{ tg, dim(x, 1), dim(x, 0) }, .{ tg, 1, 1 }, &.{}, &.{.{ .name = "OT", .dt = dt }}, &o);
    return o[0];
}

/// Fused ablated Engram gate on `x` `[L, hc, D]` with projection direction `dir` `[D]` (f32) and scalar `strength`.
pub fn engramGateAbl(sc: *Scope, x: A, kv: A, qk: A, eps: f32, dir: A, strength: f32) !A {
    const D = dim(x, 2);
    const tg = engramAblReduceThreads(D);
    const dt = mlx.mlx_array_dtype(x);
    const cst = try f32Const(sc, &.{ @floatCast(1.0 / @as(f64, @floatFromInt(D))), eps, 1.0 / @sqrt(@as(f32, @floatFromInt(D))), strength });
    var o: [1]A = undefined;
    try launch(sc, &engram_abl_def, &.{ x, kv, qk, cst, dir }, &.{.{ .shape = mlx.getShape(x), .dt = dt }}, .{ tg, dim(x, 1), dim(x, 0) }, .{ tg, 1, 1 }, &.{}, &.{.{ .name = "OT", .dt = dt }}, &o);
    return o[0];
}

pub fn randn(sc: *Scope, shape: []const c_int, dt: mlx.mlx_dtype, seed: u64, std_dev: f32) !A {
    var key = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_key(&key, seed));
    _ = try sc.keep(key);
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_random_normal(&o, shape.ptr, shape.len, dt, 0, std_dev, key, sc.s), &o);
}

fn hostOf(sc: *Scope, a: A) ![]const f32 {
    return sc_mod.hostF32(try sc.astype(a, .float32));
}

const self_mod = @This();

pub const test_hooks = if (builtin.is_test) struct {
    pub const f32Const = self_mod.f32Const;
    pub const fused_nsg = self_mod.fused_nsg;
    pub const maxRelDiff = self_mod.maxRelDiff;
    pub const trialValues = self_mod.trialValues;
    pub const fp4GridRows = self_mod.fp4GridRows;
    pub const bitsEqual = self_mod.bitsEqual;
    pub const hcExpandFusedDef = self_mod.hcExpandFusedDef;
    pub const hcStageAgrees = self_mod.hcStageAgrees;
    pub const hostOf = self_mod.hostOf;
    pub fn setHcExpand(tf32: bool, fp32: bool) void {
        self_mod.hc_expand_tf32 = tf32;
        self_mod.hc_expand_fp32 = fp32;
    }
    pub fn hcExpandTf32() bool {
        return self_mod.hc_expand_tf32;
    }
    pub fn hcExpandFp32() bool {
        return self_mod.hc_expand_fp32;
    }
} else struct {};
