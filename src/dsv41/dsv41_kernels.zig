//! Fused Metal kernels of the deepseek_v41 decode and prefill path, each replacing a chain of MLX ops of
//! `dsv41_model.zig` (the composed path, which stays the reference of every test below).
//! Ported from mlx-serve's `deepseek_v41.zig` (MIT) and adapted to the original checkpoint layout: routed
//! experts are `mxfp4` banks with separate gate and up, the shared expert and the trunk are `mxfp8`.
const std = @import("std");
const log = @import("../log.zig");
const mlx = @import("../mlx.zig");
const safetensors = @import("../safetensors.zig");
const arm_trial = @import("../arm_trial.zig");
const sc_mod = @import("dsv41_scope.zig");
const qat_mod = @import("dsv41_qat.zig");
const nax_gate = @import("../nax_gate.zig");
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
    return k_in % 32 == 0 and inter % 32 == 0 and inter % moe_rps == 0 and k_in % moe_rps == 0;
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

/// Router logits `[L, E]` in f32 from rows `x`: one simdgroup an expert, 8 inputs a lane per step.
pub const GATE_SOURCE =
    \\const uint lane = thread_index_in_simdgroup;
    \\const int e = threadgroup_position_in_grid.x * SGS + simdgroup_index_in_threadgroup;
    \\const int l = threadgroup_position_in_grid.y;
    \\const int E = w_shape[0], D = w_shape[1];
    \\if (e >= E) return;
    \\using XElem = metal::remove_const_t<metal::remove_addrspace_t<metal::remove_reference_t<decltype(x[0])>>>;
    \\using WElem = metal::remove_const_t<metal::remove_addrspace_t<metal::remove_reference_t<decltype(w[0])>>>;
    \\const device WElem* wr = w + size_t(e) * D;
    \\const device XElem* xr = x + size_t(l) * D;
    \\float acc = 0.0f;
    \\for (int k = int(lane) * 8; k < D; k += 256) {
    \\  const metal::vec<XElem, 4> x0 = *(const device metal::vec<XElem, 4>*)(xr + k);
    \\  const metal::vec<XElem, 4> x1 = *(const device metal::vec<XElem, 4>*)(xr + k + 4);
    \\  const metal::vec<WElem, 4> w0 = *(const device metal::vec<WElem, 4>*)(wr + k);
    \\  const metal::vec<WElem, 4> w1 = *(const device metal::vec<WElem, 4>*)(wr + k + 4);
    \\  acc += float(x0.x) * float(w0.x);
    \\  acc += float(x0.y) * float(w0.y);
    \\  acc += float(x0.z) * float(w0.z);
    \\  acc += float(x0.w) * float(w0.w);
    \\  acc += float(x1.x) * float(w1.x);
    \\  acc += float(x1.y) * float(w1.y);
    \\  acc += float(x1.z) * float(w1.z);
    \\  acc += float(x1.w) * float(w1.w);
    \\}
    \\acc = metal::simd_sum(acc);
    \\if (lane == 0u) logits[size_t(l) * E + e] = acc;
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
    \\if (e < E) {
    \\  const float z = logits[size_t(l) * E + e];
    \\  const float y = metal::exp(-metal::abs(z)), yp = 1.0f + y;
    \\  const float lp = yp == 1.0f ? y : y * (metal::log(yp) / (yp - 1.0f));
    \\  s = metal::sqrt(metal::max(z, 0.0f) + lp);
    \\  v = s + bias[(bias_shape[0] == 1 ? 0 : l) * E + e];
    \\  t_s[e] = s;
    \\}
    \\// A simdgroup's K best, best first, need no barrier; a candidate's place among them all is its pick.
    \\for (int r = 0; r < K; ++r) {
    \\  const float bv = metal::simd_max(v);
    \\  const int bi = metal::simd_min(v == bv && e < E ? e : 0x7fffffff);
    \\  if (lane == 0) { t_cv[sg * K + r] = bv; t_ci[sg * K + r] = bi; }
    \\  if (e == bi) v = -INFINITY;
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
    \\      lv[c] = j < nc ? t_cv[j] : -INFINITY;
    \\      li[c] = j < nc ? t_ci[j] : 0x7fffffff;
    \\    }
    \\    float sum = 0.0f;
    \\    for (int r = 0; r < K; ++r) {
    \\      float mv = lv[0];
    \\      int mi = li[0];
    \\      #pragma clang loop unroll(full)
    \\      for (int c = 1; c < 4; ++c) {
    \\        if (lv[c] > mv || (lv[c] == mv && li[c] < mi)) { mv = lv[c]; mi = li[c]; }
    \\      }
    \\      const float bv = metal::simd_max(mv);
    \\      const int bi = metal::simd_min(mv == bv ? mi : 0x7fffffff);
    \\      if (lane == 0u) { t_pick[r] = bi; sum += t_s[bi]; }
    \\      #pragma clang loop unroll(full)
    \\      for (int c = 0; c < 4; ++c) { if (li[c] == bi) { lv[c] = -INFINITY; li[c] = 0x7fffffff; } }
    \\    }
    \\    if (lane == 0u) {
    \\      const float div = NORM ? sum + 1e-20f : 1.0f;
    \\      for (int r = 0; r < K; ++r) {
    \\        idx[l * K + r] = uint(t_pick[r]);
    \\        ROUTE_SLOT(l * K + r, t_pick[r]);
    \\        wts[l * K + r] = t_s[t_pick[r]] / div * scal[0];
    \\      }
    \\    }
    \\  }
    \\  return;
    \\}
    \\if (e < nc) {
    \\  const float cv = t_cv[e];
    \\  const int ci = t_ci[e];
    \\  int place = 0;
    \\  for (int j = 0; j < nc; ++j) {
    \\    const float u = t_cv[j];
    \\    const int ui = t_ci[j];
    \\    place += (u > cv || (u == cv && (ui < ci || (ui == ci && j < e)))) ? 1 : 0;
    \\  }
    \\  if (place < K) t_pick[place] = ci;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (e == 0) {
    \\  float sum = 0.0f;
    \\  for (int r = 0; r < K; ++r) sum += t_s[t_pick[r]];
    \\  const float div = NORM ? sum + 1e-20f : 1.0f;
    \\  for (int r = 0; r < K; ++r) {
    \\    idx[l * K + r] = uint(t_pick[r]);
    \\    ROUTE_SLOT(l * K + r, t_pick[r]);
    \\    wts[l * K + r] = t_s[t_pick[r]] / div * scal[0];
    \\  }
    \\}
;

/// Address-space-agnostic vector loads (`device` on engine and large MLX buffers; `constant` on small MLX buffers).
pub const VEC_LOAD_HEADER: [:0]const u8 =
    \\template <typename V> inline metal::vec<V, 2> dsv41_ld2(const device V* p) { return *(const device metal::vec<V, 2>*)p; }
    \\template <typename V> inline metal::vec<V, 2> dsv41_ld2(const constant V* p) { return *(const constant metal::vec<V, 2>*)p; }
    \\template <typename V> inline metal::vec<V, 4> dsv41_ld4(const device V* p) { return *(const device metal::vec<V, 4>*)p; }
    \\template <typename V> inline metal::vec<V, 4> dsv41_ld4(const constant V* p) { return *(const constant metal::vec<V, 4>*)p; }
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
var route_def = Def{ .name = "dsv41_route", .ins = &.{ "logits", "bias", "scal" }, .outs = &.{ "idx", "wts" }, .source = ROUTE_SOURCE };
var route_split_def = Def{ .name = "dsv41_route_split", .ins = &.{ "logits", "bias", "scal", "z", "eps" }, .outs = &.{ "idx", "wts", "pre", "post", "comb" }, .source = ROUTE_SPLIT_SOURCE };
var route_split_slots_def = Def{ .name = "dsv41_route_split_slots", .ins = &.{ "logits", "bias", "scal", "z", "eps", "map" }, .outs = &.{ "idx", "wts", "pre", "post", "comb", "local" }, .source = ROUTE_SPLIT_SLOTS_SOURCE };
var dense_f32x_def = Def{ .name = "dsv41_dense_f32x", .ins = &.{ "x", "w" }, .outs = &.{"out"}, .source = DENSE_F32X_SOURCE, .header = VEC_LOAD_HEADER };

const gate_sgs = 8;
const dense_f32x_rps = 4;

/// `x` `[L, D]` times the router rows `w` `[E, D]` in f32 (`D` a multiple of 8).
pub fn gateLogits(sc: *Scope, x: A, w: A) !A {
    const L = dim(x, 0);
    const E = dim(w, 0);
    var o: [1]A = undefined;
    try launch(sc, &gate_def, &.{ x, w }, &.{.{ .shape = &.{ ci(L), ci(E) }, .dt = .float32 }}, .{ (E + gate_sgs - 1) / gate_sgs * 32, gate_sgs * L, 1 }, .{ 32, gate_sgs, 1 }, &.{.{ .name = "SGS", .v = gate_sgs }}, &.{}, &o);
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

pub const RouteSplit = struct { routes: Routes, split: HcSplit };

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
    const tg = ((D + 3) / 4 + 31) / 32 * 32;
    const meta_v = [_]i32{ci(cap)};
    const meta = try sc.ints(&meta_v, &.{meta_v.len});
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
    const tg = ((D + 3) / 4 + 31) / 32 * 32;
    var o: [1]A = undefined;
    try launch(sc, &kv_row_def, &.{ kv, w, freqs, pos, try f32Const(sc, &.{eps}) }, &.{.{ .shape = &.{ ci(L), ci(D) }, .dt = dt }}, .{ tg, L, 1 }, .{ tg, 1, 1 }, &.{
        .{ .name = "RD", .v = ci(rd) }, .{ .name = "D", .v = ci(D) }, .{ .name = "QAT", .v = @intFromBool(qat) },
    }, &.{.{ .name = "T", .dt = dt }}, &o);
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
    \\float M = sink[h];
    \\for (int g = 0; g < NSG; ++g) M = metal::max(M, t_mx[g]);
    \\float total = metal::precise::exp(sink[h] - M);
    \\float w[NSG];
    \\for (int g = 0; g < NSG; ++g) { w[g] = t_den[g] > 0.0f ? metal::precise::exp(t_mx[g] - M) : 0.0f; total += t_den[g] * w[g]; }
    \\for (int d = sg * 32 + lane; d < D; d += NSG * 32) {
    \\  float o = 0.0f;
    \\  for (int g = 0; g < NSG; ++g) o += t_acc[g * D + d] * w[g];
    \\  OT ov = dsv41_unrope<OT>(OT(o / total), d, p0 + i, freqs, RD, D);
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
    \\for (int g = 0; g < NSG; ++g) M = metal::max(M, t_mx[g]);
    \\for (int g = 0; g < NSG; ++g) { w[g] = t_den[g] > 0.0f ? metal::precise::exp(t_mx[g] - M) : 0.0f; l += t_den[g] * w[g]; }
    \\const size_t base = (size_t(i) * H + h) * S + sp;
    \\for (int d = sg * 32 + lane; d < D; d += NSG * 32) {
    \\  float o = 0.0f;
    \\  for (int g = 0; g < NSG; ++g) o += t_acc[g * D + d] * w[g];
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
    \\const float sk = float(sink[h]);
    \\float total;
    \\float2 o2 = float2(0.0f);
    \\if (S <= 32) {
    \\  const float pj = int(lane) < S ? pm[base + lane] : -INFINITY;
    \\  const float lj = int(lane) < S ? pl[base + lane] : 0.0f;
    \\  const float M = metal::max(sk, metal::simd_max(pj));
    \\  const float wj = (int(lane) < S && lj > 0.0f) ? metal::precise::exp(pj - M) : 0.0f;
    \\  const float ljwj = (int(lane) < S) ? (lj * wj) : 0.0f;
    \\  total = metal::precise::exp(sk - M);
    \\  for (int j = 0; j < S; ++j) {
    \\    const float w = metal::simd_shuffle(wj, ushort(j));
    \\    total += metal::simd_shuffle(ljwj, ushort(j));
    \\    if ((D >= 64 && (D & 63) == 0) || c0 < D) o2 += dsv41_ld2(pacc + (base + j) * D + c0) * w;
    \\  }
    \\} else {
    \\  float M = sk;
    \\  for (int j = 0; j < S; ++j) M = metal::max(M, pm[base + j]);
    \\  total = metal::precise::exp(sk - M);
    \\  for (int j = 0; j < S; ++j) {
    \\    const float w = pl[base + j] > 0.0f ? metal::precise::exp(pm[base + j] - M) : 0.0f;
    \\    total += pl[base + j] * w;
    \\    if (c0 < D) o2 += dsv41_ld2(pacc + (base + j) * D + c0) * w;
    \\  }
    \\}
    \\if (c0 >= D) return;
    \\float v0 = float(OT(o2.x / total));
    \\float v1 = float(OT(o2.y / total));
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
    \\const float sk = sink[h];
    \\const float M = metal::max(mx, sk);
    \\float den = 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (int j = 0; j < NJ_CAP; ++j) { if (j >= NJ) break; const float p = metal::precise::exp(s[j] - M); s[j] = p; den += p; }
    \\den = metal::simd_sum(den) + metal::precise::exp(sk - M);
    \\const float inv = 1.0f / den;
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

/// Threadgroups a (row, 16-head NAX block) splits its `rows` into: 5 full 16-row tiles per split at 640 rows
/// (8 splits → 32 TGs at L=1, 192 TGs at L=6) and 2 splits on 128-row window-only layers.
pub fn attnNaxSplits(rows: usize) usize {
    return @max(1, @min(16, (rows + 79) / 80));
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
    const use_nax = a.nax and mlx.engine.isStream(sc.s) and attnDecodeNaxFits(dim(a.q, 1), dim(a.q, 2), mlx.mlx_array_dtype(a.q), mlx.mlx_array_dtype(a.ring), packed_comp, a.pack_group);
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

/// A wide span's attention in one pass, one threadgroup a (query row, HB heads): the keys of row l (its band of
/// window rows from `wp`, then its K picked compressed rows by index, `topk` < 0 or >= nc skipped) stream through
/// threadgroup memory KT at a time, shared by the HB heads. Each of NSG simdgroups owns D / NSG channels of both
/// matrix products: it scores its channels (`S` partials, summed in simdgroup order) and accumulates its slice of
/// the output. The softmax is online in f32, seeded by the sink (max = sink, sum = 1, zero value), so rows with
/// no key leave 0. P reaches the bf16 matrix unit as a high and a low part, which keeps ~16 bits of it.
/// With EPI the heads leave as attnOut takes them: inverse-rotated at `meta[4] + l`, fp8-rounded (QAT) and written
/// `[og, L, GIN]`. meta = {wp, window, K, nc, pos0}.
const ATTN_FUSED_HEAD =
    \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int l = threadgroup_position_in_grid.y, h0 = threadgroup_position_in_grid.x * HB;
    \\const int wp = meta[0], window = meta[1], K = meta[2], nc = meta[3];
    \\const int H = q_shape[1];
    \\const int c1 = wp + l, c0 = metal::max(0, c1 - window + 1), nw = c1 - c0 + 1, total = nw + K;
    \\constexpr int RT = HB / 8, KC = KT / 8, NT = NSG * 32, TPH = NT / HB, NJ = KT / TPH;
    \\const int DS = D / NSG, DT = DS / 8, KT_STRIDE = D;
    \\#ifdef SUSHI_METALLIB
    \\constexpr int D_CAP = 512, DT_CAP = D_CAP / (NSG * 8);
    \\#else
    \\constexpr int D_CAP = D, DT_CAP = DT;
    \\#endif
    \\const int d0 = int(sg) * DS;
    \\const short qid = short(lane) / 4;
    \\const short fm = (qid & 4) + ((short(lane) / 2) % 4), fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
    \\threadgroup T kt[KT * D_CAP];
    \\threadgroup float sp[NSG * HB * KT];
    \\threadgroup T ph[HB * KT], pl[HB * KT];
    \\threadgroup float cr[HB], rl[HB];
    \\const int hh = int(tid) / TPH, sub = int(tid) % TPH;
    \\float m = sink[h0 + hh], lsum = 1.0f;
    \\const float scale = scal[0];
    \\metal::simdgroup_matrix<T, 8, 8> qf[RT][DT_CAP];
    \\metal::simdgroup_matrix<float, 8, 8> o[RT][DT_CAP];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < RT; ++r)
    \\  #pragma clang loop unroll(full)
    \\  for (int d = 0; d < DT_CAP; ++d) {
    \\    if (d >= DT) break;
    \\    metal::simdgroup_load(qf[r][d], q + (size_t(l) * H + h0 + r * 8) * D + d0 + d * 8, D);
    \\    o[r][d] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\  }
;

/// The picked rows' tile load: `comp` holds them as bf16 rows, `topk` indexing its first `nc`.
const ATTN_FUSED_LOAD_ROWS =
    \\  for (int i = int(tid); i < KT * (D / 8); i += NT) {
    \\    const int j = i / (D / 8), cc = i % (D / 8), src = source_row(j);
    \\    metal::uint4 v = metal::uint4(0);
    \\    if (src >= 0) v = ((const device metal::uint4*)(keys + size_t(src) * D))[cc];
    \\    else if (src != -1) v = ((const device metal::uint4*)(comp + size_t(-2 - src) * D))[cc];
    \\    ((threadgroup metal::uint4*)(kt + j * KT_STRIDE))[cc] = v;
    \\  }
;

/// The same tile load from the compressed store as it is kept (`ccodes` `[rows, D / 2]`, `cscales` `[rows, D / G]`,
/// `qat_mod.packFp4`'s form): a picked row is decoded as `qat_mod.unpackFp4` does and lands in the tile as T.
const ATTN_FUSED_LOAD_FP4 =
    \\  for (int i = int(tid); i < KT * (D / 8); i += NT) {
    \\    const int j = i / (D / 8), cc = i % (D / 8), src = source_row(j);
    \\    if (src < -1) {
    \\      const size_t row = size_t(-2 - src);
    \\      const uint packed = ((const device uint*)(ccodes + row * (D / 2)))[cc];
    \\      const float s = scale_of(uint(cscales[row * (D / G) + cc * 8 / G]), MODE);
    \\      metal::vec<T, 4> lo, hi;
    \\      #pragma clang loop unroll(full)
    \\      for (int e = 0; e < 4; ++e) {
    \\        const uint c0 = (packed >> (e * 4)) & 15u;
    \\        const float v0 = E2M1[c0 & 7u] * s;
    \\        lo[e] = static_cast<T>((c0 & 8u) ? -v0 : v0);
    \\        const uint c1 = (packed >> ((e + 4) * 4)) & 15u;
    \\        const float v1 = E2M1[c1 & 7u] * s;
    \\        hi[e] = static_cast<T>((c1 & 8u) ? -v1 : v1);
    \\      }
    \\      threadgroup metal::vec<T, 4>* dst4 = (threadgroup metal::vec<T, 4>*)(kt + j * KT_STRIDE + cc * 8);
    \\      dst4[0] = lo;
    \\      dst4[1] = hi;
    \\    } else {
    \\      metal::uint4 v = metal::uint4(0);
    \\      if (src >= 0) v = ((const device metal::uint4*)(keys + size_t(src) * D))[cc];
    \\      ((threadgroup metal::uint4*)(kt + j * KT_STRIDE))[cc] = v;
    \\    }
    \\  }
;

const ATTN_FUSED_TAIL =
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  metal::simdgroup_matrix<float, 8, 8> s[RT][KC];
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < RT; ++r)
    \\    #pragma clang loop unroll(full)
    \\    for (int c = 0; c < KC; ++c) s[r][c] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\  #pragma clang loop unroll(full)
    \\  for (int d = 0; d < DT_CAP; ++d) {
    \\    if (d >= DT) break;
    \\    metal::simdgroup_matrix<T, 8, 8> b[KC];
    \\    #pragma clang loop unroll(full)
    \\    for (int c = 0; c < KC; ++c) metal::simdgroup_load(b[c], kt + c * 8 * D + d0 + d * 8, D, metal::ulong2(0, 0), true);
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < RT; ++r)
    \\      #pragma clang loop unroll(full)
    \\      for (int c = 0; c < KC; ++c) metal::simdgroup_multiply_accumulate(s[r][c], qf[r][d], b[c], s[r][c]);
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < RT; ++r)
    \\    #pragma clang loop unroll(full)
    \\    for (int c = 0; c < KC; ++c) metal::simdgroup_store(s[r][c], sp + (int(sg) * HB + r * 8) * KT + c * 8, KT);
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float sv[NJ], tmax = -INFINITY;
    \\  for (int jj = 0; jj < NJ; ++jj) {
    \\    const int j = sub + jj * TPH;
    \\    float v = -INFINITY;
    \\    if (source_row(j) != -1) {
    \\      float a = 0.0f;
    \\      for (int g = 0; g < NSG; ++g) a += sp[(g * HB + hh) * KT + j];
    \\      v = a * scale;
    \\    }
    \\    sv[jj] = v;
    \\    tmax = metal::max(tmax, v);
    \\  }
    \\  for (int off = TPH / 2; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
    \\  const float mn = metal::max(m, tmax), corr = (m > -INFINITY) ? metal::precise::exp(m - mn) : 0.0f;
    \\  float psum = 0.0f;
    \\  for (int jj = 0; jj < NJ; ++jj) {
    \\    const int j = sub + jj * TPH;
    \\    const float p = (sv[jj] > -INFINITY) ? metal::precise::exp(sv[jj] - mn) : 0.0f;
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
    \\  for (int r = 0; r < RT; ++r) {
    \\    const float c = cr[r * 8 + fm];
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT_CAP; ++d) {
    \\      if (d >= DT) break;
    \\      o[r][d].thread_elements()[0] *= c;
    \\      o[r][d].thread_elements()[1] *= c;
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < KC; ++c) {
    \\    metal::simdgroup_matrix<T, 8, 8> a_hi[RT], a_lo[RT];
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < RT; ++r) {
    \\      metal::simdgroup_load(a_hi[r], ph + r * 8 * KT + c * 8, KT);
    \\      metal::simdgroup_load(a_lo[r], pl + r * 8 * KT + c * 8, KT);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT_CAP; ++d) {
    \\      if (d >= DT) break;
    \\      metal::simdgroup_matrix<T, 8, 8> v;
    \\      metal::simdgroup_load(v, kt + c * 8 * D + d0 + d * 8, D);
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < RT; ++r) {
    \\        metal::simdgroup_multiply_accumulate(o[r][d], a_lo[r], v, o[r][d]);
    \\        metal::simdgroup_multiply_accumulate(o[r][d], a_hi[r], v, o[r][d]);
    \\      }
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
    \\        const float sc = qat_scale<0>(amax);
    \\        #pragma clang loop unroll(full)
    \\        for (int d = g * 4; d < g * 4 + 4; ++d) {
    \\          v[d][0] = float(static_cast<OT>(qat_round<0>(v[d][0], sc)));
    \\          v[d][1] = float(static_cast<OT>(qat_round<0>(v[d][1], sc)));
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

/// The epilogue's rotation of one channel pair: `ROPE_TAIL_SOURCE`'s inverse rotation, rounded to T.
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
    \\
;

/// Fragments of the matrix units (MetalPerformancePrimitives `matmul2d`, as MLX's `steel/attn/nax.h`): a simdgroup
/// holds a 16 x 16 fragment as 8 elements, rows `dsv41_nax_r` (lane, i) and columns `dsv41_nax_c` (lane, i), four
/// contiguous columns a row. `dsv41_nax_mma` runs one 16 x N x KK multiply-accumulate on register fragments (one of N and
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
    \\float m = float(sink[h0 + hh]) * LOG2E, lsum = 1.0f;
    \\const float scale = scal[0] * LOG2E;
    \\T qt[HBLK][QS_CAP][16];
    \\float o[HBLK][OF_CAP * 8];
    \\#pragma clang loop unroll(full)
    \\for (int hb = 0; hb < HBLK; ++hb) {
    \\  #pragma clang loop unroll(full)
    \\  for (int ks = 0; ks < QS_CAP; ++ks) {
    \\    if (ks >= QS) break;
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 16; ++i) qt[hb][ks][i] = q[(size_t(l) * H + h0 + hb * 16 + dsv41_nax_c(lane, i % 8)) * D + d0 + ks * 32 + (i / 8) * 16 + dsv41_nax_r(lane, i % 8)];
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < OF_CAP * 8; ++i) { if (i >= OF * 8) break; o[hb][i] = 0.0f; }
    \\}
    \\const short nr0 = dsv41_nax_r(lane, 0), nc0 = dsv41_nax_c(lane, 0);
;

/// Direct-to-register key fragment load for NAX attention (unpacked `keys` + `comp`): each simdgroup loads only its
/// own `DS`-channel slice directly into `kf`, avoiding threadgroup staging (`kt`) and 2 threadgroup barriers per tile.
const ATTN_NAX_LOAD_ROWS =
    \\  const int src0 = source_row(int(nr0)), src1 = source_row(int(nr0) + 8);
    \\  T kf[QS_CAP][16];
    \\  #pragma clang loop unroll(full)
    \\  for (int ks = 0; ks < QS_CAP; ++ks) {
    \\    if (ks >= QS) break;
    \\    const int kd = d0 + ks * 32 + int(nc0);
    \\    const metal::vec<T, 4> k0 = (src0 >= 0) ? dsv41_ld4(keys + size_t(src0) * D + kd) : ((src0 != -1) ? dsv41_ld4(comp + size_t(-2 - src0) * D + kd) : metal::vec<T, 4>(T(0)));
    \\    const metal::vec<T, 4> k1 = (src1 >= 0) ? dsv41_ld4(keys + size_t(src1) * D + kd) : ((src1 != -1) ? dsv41_ld4(comp + size_t(-2 - src1) * D + kd) : metal::vec<T, 4>(T(0)));
    \\    const metal::vec<T, 4> k2 = (src0 >= 0) ? dsv41_ld4(keys + size_t(src0) * D + kd + 16) : ((src0 != -1) ? dsv41_ld4(comp + size_t(-2 - src0) * D + kd + 16) : metal::vec<T, 4>(T(0)));
    \\    const metal::vec<T, 4> k3 = (src1 >= 0) ? dsv41_ld4(keys + size_t(src1) * D + kd + 16) : ((src1 != -1) ? dsv41_ld4(comp + size_t(-2 - src1) * D + kd + 16) : metal::vec<T, 4>(T(0)));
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
const ATTN_NAX_LOAD_FP4 =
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
    \\    for (int hb = 0; hb < HBLK; ++hb) dsv41_nax_mma<16, 32>(s[hb], kf[ks], qt[hb][ks]);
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
    \\      dsv41_nax_mma<32, 16>(o[hb] + g * 16, al, kf[g]);
    \\      dsv41_nax_mma<32, 16>(o[hb] + g * 16, ah, kf[g]);
    \\    }
    \\  }
    \\}
    \\if (sub == 0) rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const int cc0 = dsv41_nax_c(lane, 0);
    \\#pragma clang loop unroll(full)
    \\for (int hb = 0; hb < HBLK; ++hb) {
    \\  #pragma clang loop unroll(full)
    \\  for (int hs = 0; hs < 2; ++hs) {
    \\    const int row = hb * 16 + dsv41_nax_r(lane, hs * 4);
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

const ATTN_TILE_SOURCES =
    \\threadgroup int rsrc[KT];
    \\for (int t0 = 0; t0 < total; t0 += KT) {
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (tid < KT) {
    \\    const int t = t0 + int(tid);
    \\    int src = -1;
    \\    if (t < nw) src = c0 + t;
    \\    else if (t < total) { const int c = topk[size_t(l) * K + t - nw]; if (c >= 0 && c < nc) src = -2 - c; }
    \\    rsrc[tid] = src;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  bool any = false;
    \\  for (int j = 0; j < KT; ++j) any = any || rsrc[j] != -1;
    \\  if (!any) continue;
    \\  auto source_row = [&](int j) { return rsrc[j]; };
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

pub const ATTN_FUSED_SOURCE: [:0]const u8 = ATTN_FUSED_HEAD ++ ATTN_TILE_SOURCES ++ ATTN_FUSED_LOAD_ROWS ++ ATTN_FUSED_TAIL;
pub const ATTN_FUSED_FP4_SOURCE: [:0]const u8 = ATTN_FUSED_HEAD ++ ATTN_TILE_SOURCES ++ ATTN_FUSED_LOAD_FP4 ++ ATTN_FUSED_TAIL;
pub const ATTN_NAX_SOURCE: [:0]const u8 = ATTN_NAX_HEAD ++ "\n" ++ ATTN_TILE_SHUFFLE ++ "\n" ++ ATTN_NAX_LOAD_ROWS ++ "\n" ++ ATTN_NAX_TAIL;
pub const ATTN_NAX_FP4_SOURCE: [:0]const u8 = ATTN_NAX_HEAD ++ "\n" ++ ATTN_TILE_SHUFFLE ++ "\n" ++ ATTN_NAX_LOAD_FP4 ++ "\n" ++ ATTN_NAX_TAIL;

pub const ATTN_NAX_FP4_PACK_HEADER: [:0]const u8 = qat_mod.PACK_HEADER ++ "\n" ++ ATTN_NAX_FP4_HELPER;

var attn_fused_def = Def{ .name = "dsv41_attn_fused", .ins = &.{ "q", "keys", "comp", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_FUSED_SOURCE, .header = ATTN_EPI_HEADER };
var attn_fused_fp4_def = Def{ .name = "dsv41_attn_fused_fp4", .ins = &.{ "q", "keys", "ccodes", "cscales", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_FUSED_FP4_SOURCE, .header = ATTN_EPI_HEADER ++ qat_mod.PACK_HEADER };

var attn_nax_def = Def{ .name = "dsv41_attn_nax", .ins = &.{ "q", "keys", "comp", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_NAX_SOURCE, .header = ATTN_NAX_HEADER ++ ATTN_EPI_HEADER };
var attn_nax_fp4_def = Def{ .name = "dsv41_attn_nax_fp4", .ins = &.{ "q", "keys", "ccodes", "cscales", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_NAX_FP4_SOURCE, .header = ATTN_NAX_HEADER ++ ATTN_EPI_HEADER ++ ATTN_NAX_FP4_PACK_HEADER };

/// Decode attention over `HB = 16` MQA heads per threadgroup on the NAX matrix units (`KT = 16`, `NSG = 8`),
/// either single-pass (`!split_k`, with inverse RoPE + optional FP8 QAT + grouped output) or split-K (`split_k`,
/// writing `pacc`/`pm`/`pl` for `dsv41_attn_merge`). `meta = {p0, L, K, window, cap, nc, ratio}`.
fn attnDecNaxSource(comptime packed_comp: bool, comptime split_k: bool, comptime ride: bool) [:0]const u8 {
    return (if (ride)
        \\if (threadgroup_position_in_grid.x == uint(q_shape[1] / HB)) {
        \\#pragma clang fp contract(off)
        \\  if (simdgroup_index_in_threadgroup != 0u || threadgroup_position_in_grid.z != 0u) return;
        \\  const int l = threadgroup_position_in_grid.y;
    ++ "\n" ++ HC_SPLIT_GLOBAL ++ HC_SPLIT_BODY ++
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
        \\threadgroup float cr[HB];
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
        \\float m = float(sink[h0 + hh]) * LOG2E, lsum = 1.0f;
    ) ++ "\n" ++
        \\const float scale = scal[0] * LOG2E;
        \\T qt[QS_CAP][16];
        \\float o[OF_CAP * 8];
        \\#pragma clang loop unroll(full)
        \\for (int ks = 0; ks < QS_CAP; ++ks) {
        \\  if (ks >= QS) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < 16; ++i) qt[ks][i] = q[(size_t(l) * H + h0 + dsv41_nax_c(lane, i % 8)) * D + d0 + ks * 32 + (i / 8) * 16 + dsv41_nax_r(lane, i % 8)];
        \\}
        \\#pragma clang loop unroll(full)
        \\for (int i = 0; i < OF_CAP * 8; ++i) { if (i >= OF * 8) break; o[i] = 0.0f; }
        \\const short nr0 = dsv41_nax_r(lane, 0), nc0 = dsv41_nax_c(lane, 0);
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
        \\  for (int ks = 0; ks < QS_CAP; ++ks) { if (ks >= QS) break; dsv41_nax_mma<16, 32>(s, kf[ks], qt[ks]); }
        \\  *(threadgroup float4*)(sp + (int(sg) * KT + int(nr0)) * SP_STRIDE + int(nc0)) = float4(s[0], s[1], s[2], s[3]);
        \\  *(threadgroup float4*)(sp + (int(sg) * KT + int(nr0) + 8) * SP_STRIDE + int(nc0)) = float4(s[4], s[5], s[6], s[7]);
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  float v = -INFINITY;
        \\  if (source_row(sub) != -1) {
        \\    float a = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int g = 0; g < NSG; ++g) a += sp[(g * KT + sub) * SP_STRIDE + hh];
        \\    v = a * scale;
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
        \\  if (metal::simd_any(cr0 != 1.0f || cr1 != 1.0f)) {
        \\    #pragma clang loop unroll(full)
        \\    for (int f = 0; f < OF_CAP; ++f) {
        \\      if (f >= OF) break;
        \\      o[f * 8 + 0] *= cr0; o[f * 8 + 1] *= cr0; o[f * 8 + 2] *= cr0; o[f * 8 + 3] *= cr0;
        \\      o[f * 8 + 4] *= cr1; o[f * 8 + 5] *= cr1; o[f * 8 + 6] *= cr1; o[f * 8 + 7] *= cr1;
        \\    }
        \\  }
        \\  const metal::vec<T, 4> ah0 = *(const threadgroup metal::vec<T, 4>*)(t_ph + int(nr0) * PH_STRIDE + int(nc0));
        \\  const metal::vec<T, 4> ah1 = *(const threadgroup metal::vec<T, 4>*)(t_ph + (int(nr0) + 8) * PH_STRIDE + int(nc0));
        \\  const metal::vec<T, 4> al0 = *(const threadgroup metal::vec<T, 4>*)(t_pl + int(nr0) * PH_STRIDE + int(nc0));
        \\  const metal::vec<T, 4> al1 = *(const threadgroup metal::vec<T, 4>*)(t_pl + (int(nr0) + 8) * PH_STRIDE + int(nc0));
        \\  const T ah[8] = { ah0[0], ah0[1], ah0[2], ah0[3], ah1[0], ah1[1], ah1[2], ah1[3] };
        \\  const T al[8] = { al0[0], al0[1], al0[2], al0[3], al1[0], al1[1], al1[2], al1[3] };
        \\  #pragma clang loop unroll(full)
        \\  for (int g = 0; g < QS_CAP; ++g) {
        \\    if (g >= QS) break;
        \\    dsv41_nax_mma<32, 16>(o + g * 16, al, kf[g]);
        \\    dsv41_nax_mma<32, 16>(o + g * 16, ah, kf[g]);
        \\  }
        \\}
    ++ "\n" ++ (if (split_k)
        \\if (sub == 0) {
        \\  const size_t base = (size_t(l) * H + h0 + hh) * S + sp_idx;
        \\  pm[base] = (m > -INFINITY) ? (m * INV_LOG2E) : -INFINITY;
        \\  pl[base] = lsum;
        \\}
        \\const int cc0 = dsv41_nax_c(lane, 0);
        \\#pragma clang loop unroll(full)
        \\for (int hs = 0; hs < 2; ++hs) {
        \\  const int head = h0 + dsv41_nax_r(lane, hs * 4);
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
        \\const int cc0 = dsv41_nax_c(lane, 0);
        \\#pragma clang loop unroll(full)
        \\for (int hs = 0; hs < 2; ++hs) {
        \\  const int row = dsv41_nax_r(lane, hs * 4);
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
        \\float m = float(sink[h0 + hh]) * LOG2E, lsum = 1.0f;
        \\const float scale = scal[0] * LOG2E;
        \\T qt[QS_CAP][16];
        \\float o[OF_CAP * 8];
        \\#pragma clang loop unroll(full)
        \\for (int ks = 0; ks < QS_CAP; ++ks) {
        \\  if (ks >= QS) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < 16; ++i) qt[ks][i] = q[(size_t(l) * H + h0 + dsv41_nax_c(lane, i % 8)) * D + d0 + ks * 32 + (i / 8) * 16 + dsv41_nax_r(lane, i % 8)];
        \\}
        \\#pragma clang loop unroll(full)
        \\for (int i = 0; i < OF_CAP * 8; ++i) { if (i >= OF * 8) break; o[i] = 0.0f; }
        \\const short nr0 = dsv41_nax_r(lane, 0), nc0 = dsv41_nax_c(lane, 0);
        \\for (int t0 = 0; t0 < total; t0 += KT) {
        \\  const int t_r0 = t0 + int(nr0), t_r1 = t_r0 + 8;
        \\  T kf[QS_CAP][16];
        \\  #pragma clang loop unroll(full)
        \\  for (int ks = 0; ks < QS_CAP; ++ks) {
        \\    if (ks >= QS) break;
        \\    const int kd = d0 + ks * 32 + int(nc0);
        \\    const metal::vec<T, 4> k0 = (t_r0 < total) ? ((t_r0 < nw) ? dsv41_ld4(win + size_t(t_r0) * D + kd) : dsv41_ld4(blk + size_t(t_r0 - nw) * D + kd)) : metal::vec<T, 4>(T(0));
        \\    const metal::vec<T, 4> k1 = (t_r1 < total) ? ((t_r1 < nw) ? dsv41_ld4(win + size_t(t_r1) * D + kd) : dsv41_ld4(blk + size_t(t_r1 - nw) * D + kd)) : metal::vec<T, 4>(T(0));
        \\    const metal::vec<T, 4> k2 = (t_r0 < total) ? ((t_r0 < nw) ? dsv41_ld4(win + size_t(t_r0) * D + kd + 16) : dsv41_ld4(blk + size_t(t_r0 - nw) * D + kd + 16)) : metal::vec<T, 4>(T(0));
        \\    const metal::vec<T, 4> k3 = (t_r1 < total) ? ((t_r1 < nw) ? dsv41_ld4(win + size_t(t_r1) * D + kd + 16) : dsv41_ld4(blk + size_t(t_r1 - nw) * D + kd + 16)) : metal::vec<T, 4>(T(0));
        \\    kf[ks][0] = k0[0]; kf[ks][1] = k0[1]; kf[ks][2] = k0[2]; kf[ks][3] = k0[3];
        \\    kf[ks][4] = k1[0]; kf[ks][5] = k1[1]; kf[ks][6] = k1[2]; kf[ks][7] = k1[3];
        \\    kf[ks][8] = k2[0]; kf[ks][9] = k2[1]; kf[ks][10] = k2[2]; kf[ks][11] = k2[3];
        \\    kf[ks][12] = k3[0]; kf[ks][13] = k3[1]; kf[ks][14] = k3[2]; kf[ks][15] = k3[3];
        \\  }
        \\  float s[8];
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < 8; ++i) s[i] = 0.0f;
        \\  #pragma clang loop unroll(full)
        \\  for (int ks = 0; ks < QS_CAP; ++ks) { if (ks >= QS) break; dsv41_nax_mma<16, 32>(s, kf[ks], qt[ks]); }
        \\  *(threadgroup float4*)(sp + (int(sg) * KT + int(nr0)) * SP_STRIDE + int(nc0)) = float4(s[0], s[1], s[2], s[3]);
        \\  *(threadgroup float4*)(sp + (int(sg) * KT + int(nr0) + 8) * SP_STRIDE + int(nc0)) = float4(s[4], s[5], s[6], s[7]);
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  float v = -INFINITY;
        \\  if (t0 + sub < total) {
        \\    float a = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int g = 0; g < NSG; ++g) a += sp[(g * KT + sub) * SP_STRIDE + hh];
        \\    v = a * scale;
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
        \\  if (metal::simd_any(cr0 != 1.0f || cr1 != 1.0f)) {
        \\    #pragma clang loop unroll(full)
        \\    for (int f = 0; f < OF_CAP; ++f) {
        \\      if (f >= OF) break;
        \\      o[f * 8 + 0] *= cr0; o[f * 8 + 1] *= cr0; o[f * 8 + 2] *= cr0; o[f * 8 + 3] *= cr0;
        \\      o[f * 8 + 4] *= cr1; o[f * 8 + 5] *= cr1; o[f * 8 + 6] *= cr1; o[f * 8 + 7] *= cr1;
        \\    }
        \\  }
        \\  const metal::vec<T, 4> ah0 = *(const threadgroup metal::vec<T, 4>*)(t_ph + int(nr0) * PH_STRIDE + int(nc0));
        \\  const metal::vec<T, 4> ah1 = *(const threadgroup metal::vec<T, 4>*)(t_ph + (int(nr0) + 8) * PH_STRIDE + int(nc0));
        \\  const metal::vec<T, 4> al0 = *(const threadgroup metal::vec<T, 4>*)(t_pl + int(nr0) * PH_STRIDE + int(nc0));
        \\  const metal::vec<T, 4> al1 = *(const threadgroup metal::vec<T, 4>*)(t_pl + (int(nr0) + 8) * PH_STRIDE + int(nc0));
        \\  const T ah[8] = { ah0[0], ah0[1], ah0[2], ah0[3], ah1[0], ah1[1], ah1[2], ah1[3] };
        \\  const T al[8] = { al0[0], al0[1], al0[2], al0[3], al1[0], al1[1], al1[2], al1[3] };
        \\  #pragma clang loop unroll(full)
        \\  for (int g = 0; g < QS_CAP; ++g) {
        \\    if (g >= QS) break;
        \\    dsv41_nax_mma<32, 16>(o + g * 16, al, kf[g]);
        \\    dsv41_nax_mma<32, 16>(o + g * 16, ah, kf[g]);
        \\  }
        \\}
        \\if (sub == 0) rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const int cc0 = dsv41_nax_c(lane, 0);
        \\#pragma clang loop unroll(full)
        \\for (int hs = 0; hs < 2; ++hs) {
        \\  const int row = dsv41_nax_r(lane, hs * 4);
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
    // Keep at least ~32 active NAX threadgroups when splitting narrow-head TP slices (`splits > 1`).
    const eff_splits: usize = if (splits > 1) @max(splits, @min(@as(usize, 16), (@as(usize, 32) + head_blocks - 1) / head_blocks)) else splits;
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
    return attnFusedFits(h, d) and d % (fused_nsg * 32) == 0 and (h * d) % og == 0 and (h * d / og) % 32 == 0;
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
    return attnFusedLaunch(sc, if (nax) &attn_nax_def else &attn_fused_def, sink, q, keys, &.{comp}, wp, window, K, if (K > 0) dim(comp_rows, 0) else 0, picks, scale, out_dt, &.{}, epi);
}

/// `attnFused` with the picked rows read where the compressed store keeps them: `codes` `[rows, D / 2]` and
/// `scales` `[rows, D / group]` (`qat_mod.packFp4`'s form), `topk` the ids into them. Each row is decoded as
/// `qat_mod.unpackFp4` does, so the heads are the bytes `attnFused` gives for the unpacked rows.
pub fn attnFusedPacked(sc: *Scope, sink: A, q: A, keys_w: A, wp: usize, window: usize, codes: A, scales: A, mode: qat_mod.Qat, group: usize, topk: A, scale: f32, out_dt: mlx.mlx_dtype, epi: ?Epilogue, nax: bool) !A {
    const d = dim(q, 2);
    if (group < 8 or group % 8 != 0 or dim(codes, 1) * 2 != d or d % group != 0) return error.TensorShape;
    const keys = try sc.astype(keys_w, mlx.mlx_array_dtype(q));
    const extra = [_]Tmpl{ .{ .name = "G", .v = ci(group) }, .{ .name = "MODE", .v = qat_mod.packMode(mode) } };
    return attnFusedLaunch(sc, if (nax) &attn_nax_fp4_def else &attn_fused_fp4_def, sink, q, keys, &.{ codes, scales }, wp, window, dim(topk, 1), dim(codes, 0), try sc.astype(topk, .int32), scale, out_dt, &extra, epi);
}

/// `comp`: the picked rows' arrays, as `def` takes them; `picks`: `topk` as int32, none without picks.
fn attnFusedLaunch(sc: *Scope, def: *Def, sink: A, q: A, keys: A, comp: []const A, wp: usize, window: usize, K: usize, nc: usize, picks: A, scale: f32, out_dt: mlx.mlx_dtype, extra: []const Tmpl, epi: ?Epilogue) !A {
    const L = dim(q, 0);
    const H = dim(q, 1);
    const D = dim(q, 2);
    if (!attnFusedFits(H, D)) return error.TensorShape;
    if ((def == &attn_nax_def or def == &attn_nax_fp4_def) and D % (fused_nsg * 32) != 0) return error.TensorShape;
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
    const hb: usize = if ((def == &attn_nax_def or def == &attn_nax_fp4_def) and H % 32 == 0) 32 else fused_hb;
    const base = [_]Tmpl{
        .{ .name = "D", .v = ci(D) },
        .{ .name = "HB", .v = ci(hb) },
        .{ .name = "NSG", .v = fused_nsg },
        .{ .name = "KT", .v = fused_kt },
        .{ .name = "EPI", .v = @intFromBool(epi != null) },
        .{ .name = "RD", .v = if (epi) |e| ci(e.rd) else 0 },
        .{ .name = "QAT", .v = if (epi) |e| @intFromBool(e.qat) else 0 },
        .{ .name = "GIN", .v = ci(H * D / og) },
    };
    @memcpy(tmpl[0..base.len], &base);
    @memcpy(tmpl[base.len..][0..extra.len], extra);
    var o: [1]A = undefined;
    const out_shape: [3]c_int = if (epi != null) .{ ci(og), ci(rows), ci(H * D / og) } else .{ ci(L), ci(H), ci(D) };
    try launch(sc, def, ins[0..n], &.{.{ .shape = &out_shape, .dt = out_dt, .into = if (span) |part| part.into else null }}, .{ H / hb * fused_nsg * 32, L, 1 }, .{ fused_nsg * 32, 1, 1 }, tmpl[0 .. base.len + extra.len], &.{ .{ .name = "T", .dt = mlx.mlx_array_dtype(q) }, .{ .name = "OT", .dt = out_dt } }, &o);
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

/// `sel.IDX_SCORE_SECOND4` / `IDX_SCORE_DOT4` with function-constant `IH` and `IHD` (`IH <= 32, IHD <= 128`,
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
pub const IDX_GATHER_SOURCE: [:0]const u8 = sel.IDX_SCORE_FIRST ++
    \\const int nb = blocks_shape[1] * BS;
    \\
++ IDX_PACKED_SECOND4 ++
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
    \\threadgroup int emax[128], emin[128], bad[128], wbad[32], hs[32];
    \\const auto qp = q + (size_t(l) * 32 + h) * 128 + g * 32;
    \\float amax = 0.0f;
    \\for (int j = 0; j < 32; ++j) amax = metal::max(amax, metal::abs(qp[j]));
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
    \\emax[t] = amax > 0.0f ? eq : -1000;
    \\emin[t] = amax > 0.0f ? eq : 1000;
    \\bad[t] = flag;
    \\if (t < 32) {
    \\  const float aw = metal::abs(float(w[size_t(l) * 32 + t]) * wsc[0]);
    \\  wbad[t] = (aw != 0.0f && !(aw >= as_type<float>(67u << 23) && aw <= as_type<float>(187u << 23))) ? 1 : 0;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\int mx = -1000, mn = 1000;
    \\for (int k = 0; k < 4; ++k) { mx = metal::max(mx, emax[h * 4 + k]); mn = metal::min(mn, emin[h * 4 + k]); }
    \\const int e0 = mx < mn ? 0 : mx;
    \\const float fold = amax > 0.0f ? as_type<float>(uint(metal::clamp(127 + eq - e0, 1, 254)) << 23) : 0.0f;
    \\for (int j = 0; j < 32; ++j)
    \\  qa[((size_t(l) * 32 + h) * 4 + g) * 32 + (j >> 2) + 8 * (j & 3)] = half(qp[j] * up * fold);
    \\if (g == 0) {
    \\  pq[size_t(l) * 32 + h] = as_type<float>(uint(e0 + 127) << 23);
    \\  hs[h] = mx < mn ? 0 : mx - mn;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (t == 0) {
    \\  int s = 0, b = 0;
    \\  for (int k = 0; k < 32; ++k) { s = metal::max(s, hs[k]); b |= wbad[k]; }
    \\  for (int k = 0; k < 128; ++k) b |= bad[k];
    \\  sqr[l] = b ? 1000 : s;
    \\}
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
    \\threadgroup float wtp[NSG_CAP * 32];
    \\threadgroup float4 scr[NSG_CAP * 256];
    \\const int rs = int(sg) / SPR, ks = int(sg) % SPR, l = l0 + rs;
    \\if (l >= L) return;
    \\const short r0 = dsv41_nax_r(lane, 0), cb = dsv41_nax_c(lane, 0);
    \\half a[4][2][16];
    \\#pragma clang loop unroll(full)
    \\for (int g = 0; g < 4; ++g)
    \\  #pragma clang loop unroll(full)
    \\  for (int hh = 0; hh < 2; ++hh)
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 16; ++i) a[g][hh][i] = qa[((size_t(l) * 32 + hh * 16 + dsv41_nax_r(lane, i % 8)) * 4 + g) * 32 + (i / 8) * 16 + dsv41_nax_c(lane, i % 8)];
    \\wtp[sg * 32 + lane] = (float(w[size_t(l) * 32 + lane]) * wsc[0]) * pq[size_t(l) * 32 + lane];
    \\metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const int sq = sqr[l];
    \\const int seen = (meta[0] + l + 1) / meta[1];
    \\const int it_n = meta[2];
    \\threadgroup float4* sc4 = scr + sg * 256;
    \\threadgroup float* sc = (threadgroup float*)sc4;
    \\const threadgroup float* wr = wtp + sg * 32;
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
    \\      for (int g = 0; g < 4; ++g) dsv41_nax_mma<16, 32>(c[hh], a[g][hh], b[g]);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int rr = 0; rr < 4; ++rr)
    \\      sc4[(r0 + 8 * rr) * 8 + u * 4 + (cb >> 2)] = float4(
    \\        metal::max(c[rr >> 1][(rr & 1) * 4] * kj[0], 0.0f), metal::max(c[rr >> 1][(rr & 1) * 4 + 1] * kj[1], 0.0f),
    \\        metal::max(c[rr >> 1][(rr & 1) * 4 + 2] * kj[2], 0.0f), metal::max(c[rr >> 1][(rr & 1) * 4 + 3] * kj[3], 0.0f));
    \\  }
    \\  metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float s = 0.0f;
    \\  for (int h = 0; h < 32; ++h) s += wr[h] * sc[h * 32 + lane];
    \\  float res = -INFINITY;
    \\  if (myvis) res = slow ? dsv41_idx_scalar(qf, codes, scales, w, wsc, l, mykey) : s;
    \\  if (n < NC) scores[size_t(l) * NC + n] = res;
    \\  metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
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

var idx_nax_prep_def = Def{ .name = "dsv41_index_qprep", .ins = &.{ "q", "w", "wsc" }, .outs = &.{ "qa", "pq", "sqr" }, .source = IDX_NAX_PREP_SOURCE };
var idx_nax_def = Def{ .name = "dsv41_index_scores_nax", .ins = &.{ "qa", "pq", "sqr", "qf", "codes", "scales", "w", "meta", "wsc" }, .outs = &.{"scores"}, .source = IDX_NAX_SOURCE, .header = ATTN_NAX_HEADER ++ IDX_NAX_HEADER };
var idx_nax_gather_def = Def{ .name = "dsv41_index_scores_nax_gather", .ins = &.{ "qa", "pq", "sqr", "qf", "codes", "scales", "w", "meta", "wsc", "blocks" }, .outs = &.{"scores"}, .source = IDX_NAX_GATHER_SOURCE, .header = ATTN_NAX_HEADER ++ IDX_NAX_HEADER };

/// Whether `indexScoresPackedNax` and `indexScoresGatherNax` serve these packed keys: the release's 32 heads of 128
/// channels, UE8M0 scales over groups of 32, and the matrix units.
pub fn indexNaxFits(mode: qat_mod.Qat, group: usize, ih: usize, ihd: usize) bool {
    return mode == .fp4_ue8m0 and group == 32 and ih == 32 and ihd == 128 and nax_gate.verifyQmmNaxAvailable();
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
    return naxScores(sc, &idx_nax_def, q, codes, scales, w, wscale, p0, ratio, null, 0);
}

/// `indexScoresGather` on the matrix units, the same bits.
pub fn indexScoresGatherNax(sc: *Scope, q: A, codes: A, scales: A, w: A, wscale: f32, p0: usize, ratio: usize, mode: qat_mod.Qat, group: usize, blocks: A, bs: usize) !A {
    std.debug.assert(indexNaxFits(mode, group, dim(q, 1), dim(q, 2)));
    return naxScores(sc, &idx_nax_gather_def, q, codes, scales, w, wscale, p0, ratio, blocks, bs);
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

var markov_row_def = Def{ .name = "dsv41_markov_row", .ins = &.{ "logits", "head", "embed", "prev", "hout", "cw", "step" }, .outs = &.{ "row", "part_val", "part_idx", "conf" }, .source = MARKOV_ROW_SOURCE };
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
    const tg: usize = 256;
    const v = dim(logits, 1);
    const groups = (v + tg - 1) / tg;
    var o: [4]A = undefined;
    try launch(sc, &markov_row_def, &.{ logits, head, embed, prev, hout, cw, try sc.ints(&.{ci(k)}, &.{1}) }, &.{
        .{ .shape = &.{ 1, if (write_row) ci(v) else 1 }, .dt = .float32 }, .{ .shape = &.{ci(groups)}, .dt = .float32 }, .{ .shape = &.{ci(groups)}, .dt = .int32 }, .{ .shape = &.{1}, .dt = .float32 },
    }, .{ groups * tg, 1, 1 }, .{ tg, 1, 1 }, &.{ .{ .name = "R", .v = ci(dim(head, 1)) }, .{ .name = "TG", .v = ci(tg) }, .{ .name = "WRITE_ROW", .v = @intFromBool(write_row) } }, &.{ .{ .name = "T", .dt = mlx.mlx_array_dtype(head) }, .{ .name = "HT", .dt = mlx.mlx_array_dtype(hout) } }, &o);
    var pick: [1]A = undefined;
    try launch(sc, &markov_pick_def, &.{ o[1], o[2] }, &.{.{ .shape = &.{1}, .dt = .int32 }}, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &.{}, &.{}, &pick);
    return .{ .row = o[0], .pick = pick[0], .conf = o[3] };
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

/// Local `(max_val_f32_bits, global_idx)` packed as `[L, 2]` uint32 (`8 B/row`) over a vocab-sharded logits slice.
pub const LOCAL_ARGMAX_SOURCE =
    \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    \\const int l = threadgroup_position_in_grid.y;
    \\const int V = logits_shape[1];
    \\const device float* xr = logits + size_t(l) * size_t(V);
    \\float bv = -INFINITY; int bi = 0x7fffffff;
    \\for (int i = int(tid); i < V; i += TG) {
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
    \\  out[l * 2 + 0] = as_type<uint>(fv);
    \\  out[l * 2 + 1] = uint(fi) + v_off[0];
    \\}
;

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
    \\  out[1] = uint(fi) + v_off[0];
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
    \\pick[0] = int(fi);
;

pub const GLOBAL_PICK_U32_SOURCE =
    \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    \\const int n = gathered_shape[0];
    \\float fv = -INFINITY; uint fi = 0xffffffffu;
    \\for (int r = int(tid); r < n; r += 256) {
    \\  const float v = as_type<float>(gathered[r * 2 + 0]);
    \\  const uint idx = gathered[r * 2 + 1];
    \\  if (v > fv || (v == fv && idx < fi)) { fv = v; fi = idx; }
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
    \\  pick[0] = (bi == 0xffffffffu) ? 0u : bi;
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

var local_argmax_def = Def{ .name = "dsv41_local_argmax", .ins = &.{ "logits", "v_off" }, .outs = &.{"out"}, .source = LOCAL_ARGMAX_SOURCE };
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

/// Local `(max_val_f32_bits, global_idx)` packed as `[L, 2]` uint32 (`8 B/row`) over a vocab-sharded logits slice.
pub fn localMaxIdx(sc: *Scope, logits: A, vocab_lo: u32) !A {
    return localMaxIdxMasked(sc, logits, vocab_lo, null);
}

/// Like `localMaxIdx`, skipping any local vocab slot where `mask[i] != 0` (`.uint8` slice of `[vocab_lo..vocab_hi]`),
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
    var pick: [1]A = undefined;
    try launch(sc, &global_pick_u32_def, &.{gathered}, &.{.{ .shape = &.{1}, .dt = .uint32 }}, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &.{}, &.{}, &pick);
    return pick[0];
}

// ── hyper-connections ────────────────────────────────────────────────────

/// The split of row `l` of `z` into the output arrays. Accepts either materialized mixes `[L, (2+HC)*HC]` or
/// stream-split partials `[L, ((2+HC)*HC + 1) * (HC + 1)]` produced by `HC_STAGE_FAST_SOURCE` (reducing the
/// `HC` stream partials + `rsqrt` + `base` in simdgroup 0 with zero extra dispatch).
const HC_SPLIT_GLOBAL =
    \\const uint lane = thread_index_in_simdgroup;
    \\const int hc_mix = (2 + HC) * HC;
    \\threadgroup float t_zr[64];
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
++ "\n" ++ HC_SPLIT_GLOBAL ++ HC_SPLIT_BODY;

/// Fast decode-width plain hyper-connection stage (`HC = 4, MIX = 24, D <= 8192, D % 4 == 0`):
/// splits the 24 mixes across the 4 streams (`48` TGs, 2 mixes x 1 stream per TG + `RBLK` norm TGs, `256` threads/TG)
/// with coalesced `float4` loads and multi-row `fn` weight reuse (`RBLK <= 8`), writing compact stream partials
/// `[L, 125]` reduced inside the downstream riding HC split (`HC_SPLIT_GLOBAL`) with zero extra dispatch.
pub const HC_STAGE_FAST_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint role = threadgroup_position_in_grid.x;
    \\const int l0 = int(threadgroup_position_in_grid.y) * RBLK;
    \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int L = x_shape[0], D = x_shape[2];
    \\const int nr = metal::min(RBLK, L - l0);
    \\threadgroup float t_m[16][8];
    \\if (int(role) < RBLK) {
    \\  const int l = l0 + int(role);
    \\  if (l >= L) return;
    \\  const device T* xr = x + size_t(l) * 4 * D;
    \\  float cp[4];
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < 4; ++j) cp[j] = cpre[l * 4 + j];
    \\  float ss = 0.0f, sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
    \\  T hv[8][4];
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < 8; ++c) {
    \\    const int d = int(tid) * 4 + c * 1024;
    \\    if (d < D) {
    \\      const metal::vec<T, 4> x0 = *(const device metal::vec<T, 4>*)(xr + d);
    \\      const metal::vec<T, 4> x1 = *(const device metal::vec<T, 4>*)(xr + D + d);
    \\      const metal::vec<T, 4> x2 = *(const device metal::vec<T, 4>*)(xr + 2 * D + d);
    \\      const metal::vec<T, 4> x3 = *(const device metal::vec<T, 4>*)(xr + 3 * D + d);
    \\      #pragma clang loop unroll(full)
    \\      for (int k = 0; k < 4; ++k) {
    \\        const float v0 = float(x0[k]), v1 = float(x1[k]), v2 = float(x2[k]), v3 = float(x3[k]);
    \\        sq0 = metal::fma(v0, v0, sq0);
    \\        sq1 = metal::fma(v1, v1, sq1);
    \\        sq2 = metal::fma(v2, v2, sq2);
    \\        sq3 = metal::fma(v3, v3, sq3);
    \\        const T h = T(cp[0] * v0 + cp[1] * v1 + cp[2] * v2 + cp[3] * v3);
    \\        hv[c][k] = h;
    \\        ss += float(h) * float(h);
    \\      }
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
    \\  for (int c = 0; c < 8; ++c) {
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
    \\const int m0 = (idx >> 2) * 2, i = idx & 3;
    \\const device float* fr0 = fn + (size_t(m0) * 4 + i) * D;
    \\const device float* fr1 = fn + (size_t(m0 + 1) * 4 + i) * D;
    \\if (RBLK == 1) {
    \\  const device T* xr = x + (size_t(l0) * 4 + i) * D;
    \\  float dd0 = 0.0f, dd1 = 0.0f;
    \\  for (int d = int(tid) * 4; d < D; d += 1024) {
    \\    const float4 fv0 = *(const device float4*)(fr0 + d);
    \\    const float4 fv1 = *(const device float4*)(fr1 + d);
    \\    const metal::vec<T, 4> xv = *(const device metal::vec<T, 4>*)(xr + d);
    \\    const float x0 = float(xv[0]), x1 = float(xv[1]), x2 = float(xv[2]), x3 = float(xv[3]);
    \\    dd0 = metal::fma(x0, fv0[0], dd0); dd1 = metal::fma(x0, fv1[0], dd1);
    \\    dd0 = metal::fma(x1, fv0[1], dd0); dd1 = metal::fma(x1, fv1[1], dd1);
    \\    dd0 = metal::fma(x2, fv0[2], dd0); dd1 = metal::fma(x2, fv1[2], dd1);
    \\    dd0 = metal::fma(x3, fv0[3], dd0); dd1 = metal::fma(x3, fv1[3], dd1);
    \\  }
    \\  dd0 = metal::simd_sum(dd0);
    \\  dd1 = metal::simd_sum(dd1);
    \\  if (lane == 0u) { t_m[0][sg] = dd0; t_m[1][sg] = dd1; }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (tid < 2u) {
    \\    const int m = m0 + int(tid);
    \\    float a = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int g = 0; g < 8; ++g) a += t_m[tid][g];
    \\    const float sc = scale[m < 4 ? 0 : (m < 8 ? 1 : 2)];
    \\    z_part[size_t(l0) * 125 + m * 5 + i] = a * sc;
    \\    if (i == 0) z_part[size_t(l0) * 125 + m * 5 + 4] = base[m];
    \\  }
    \\  return;
    \\}
    \\float dd0[8], dd1[8];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < 8; ++r) { dd0[r] = 0.0f; dd1[r] = 0.0f; }
    \\for (int d = int(tid) * 4; d < D; d += 1024) {
    \\  const float4 fv0 = *(const device float4*)(fr0 + d);
    \\  const float4 fv1 = *(const device float4*)(fr1 + d);
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < 8; ++r) {
    \\    if (r < RBLK && l0 + r < L) {
    \\      const metal::vec<T, 4> xv = *(const device metal::vec<T, 4>*)(x + (size_t(l0 + r) * 4 + i) * D + d);
    \\      const float x0 = float(xv[0]), x1 = float(xv[1]), x2 = float(xv[2]), x3 = float(xv[3]);
    \\      dd0[r] = metal::fma(x0, fv0[0], dd0[r]); dd1[r] = metal::fma(x0, fv1[0], dd1[r]);
    \\      dd0[r] = metal::fma(x1, fv0[1], dd0[r]); dd1[r] = metal::fma(x1, fv1[1], dd1[r]);
    \\      dd0[r] = metal::fma(x2, fv0[2], dd0[r]); dd1[r] = metal::fma(x2, fv1[2], dd1[r]);
    \\      dd0[r] = metal::fma(x3, fv0[3], dd0[r]); dd1[r] = metal::fma(x3, fv1[3], dd1[r]);
    \\    }
    \\  }
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < 8; ++r) {
    \\  if (r < RBLK && l0 + r < L) {
    \\    const float v0 = metal::simd_sum(dd0[r]);
    \\    const float v1 = metal::simd_sum(dd1[r]);
    \\    if (lane == 0u) { t_m[r][sg] = v0; t_m[8 + r][sg] = v1; }
    \\  }
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (int(tid) < nr * 2) {
    \\  const int r = int(tid) % nr;
    \\  const int k = int(tid) / nr;
    \\  const int m = m0 + k;
    \\  float a = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int g = 0; g < 8; ++g) a += t_m[k * 8 + r][g];
    \\  const float sc = scale[m < 4 ? 0 : (m < 8 ? 1 : 2)];
    \\  z_part[size_t(l0 + r) * 125 + m * 5 + i] = a * sc;
    \\  if (i == 0) z_part[size_t(l0 + r) * 125 + m * 5 + 4] = base[m];
    \\}
;

var hc_stage_fast_def = Def{ .name = "dsv41_hc_stage_fast", .ins = &.{ "x", "fn", "w", "cpre", "scale", "base", "eps" }, .outs = &.{ "h_out", "z_part" }, .source = HC_STAGE_FAST_SOURCE };

/// Fast decode-width expanded hyper-connection stage (`HC = 4, MIX = 24, D <= 8192, D % 4 == 0`):
/// fuses `hcExpand(x, y, post, comb) -> x1_out` with `hcStageFast(x1_out, cpre, norm_w, hw, eps)`, eliminating the
/// separate `hc_expand_v4_fp32` dispatch and `[L, 4, D]` DRAM roundtrip.
pub const HC_STAGE_FAST_EX_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint role = threadgroup_position_in_grid.x;
    \\const int l0 = int(threadgroup_position_in_grid.y) * RBLK;
    \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int L = x_shape[0], D = x_shape[2];
    \\const int nr = metal::min(RBLK, L - l0);
    \\threadgroup float t_m[16][8];
    \\if (int(role) < RBLK) {
    \\  const int l = l0 + int(role);
    \\  if (l >= L) return;
    \\  const device T* xr = x + size_t(l) * 4 * D;
    \\  const device T* yr = y + size_t(l) * D;
    \\  device T* x1r = x1_out + size_t(l) * 4 * D;
    \\  float cp[4], po[4], cb[4][4];
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < 4; ++j) {
    \\    cp[j] = cpre[l * 4 + j];
    \\    po[j] = post[l * 4 + j];
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 4; ++i) cb[j][i] = comb[l * 16 + j * 4 + i];
    \\  }
    \\  float ss = 0.0f, sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
    \\  T hv[8][4];
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < 8; ++c) {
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
    \\        const T e0 = T(po[0] * yf + ((cb[0][0] * u0 + cb[1][0] * u1) + (cb[2][0] * u2 + cb[3][0] * u3)));
    \\        const T e1 = T(po[1] * yf + ((cb[0][1] * u0 + cb[1][1] * u1) + (cb[2][1] * u2 + cb[3][1] * u3)));
    \\        const T e2 = T(po[2] * yf + ((cb[0][2] * u0 + cb[1][2] * u1) + (cb[2][2] * u2 + cb[3][2] * u3)));
    \\        const T e3 = T(po[3] * yf + ((cb[0][3] * u0 + cb[1][3] * u1) + (cb[2][3] * u2 + cb[3][3] * u3)));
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
    \\  for (int c = 0; c < 8; ++c) {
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
    \\const int m0 = (idx >> 2) * 2, i = idx & 3;
    \\const device float* fr0 = fn + (size_t(m0) * 4 + i) * D;
    \\const device float* fr1 = fn + (size_t(m0 + 1) * 4 + i) * D;
    \\if (RBLK == 1) {
    \\  const device T* xr = x + size_t(l0) * 4 * D;
    \\  const device T* yr = y + size_t(l0) * D;
    \\  const float po_i = post[l0 * 4 + i];
    \\  const float cb0 = comb[l0 * 16 + 0 * 4 + i], cb1 = comb[l0 * 16 + 1 * 4 + i], cb2 = comb[l0 * 16 + 2 * 4 + i], cb3 = comb[l0 * 16 + 3 * 4 + i];
    \\  float dd0 = 0.0f, dd1 = 0.0f;
    \\  for (int d = int(tid) * 4; d < D; d += 1024) {
    \\    const float4 fv0 = *(const device float4*)(fr0 + d);
    \\    const float4 fv1 = *(const device float4*)(fr1 + d);
    \\    const metal::vec<T, 4> x0 = *(const device metal::vec<T, 4>*)(xr + d);
    \\    const metal::vec<T, 4> x1 = *(const device metal::vec<T, 4>*)(xr + D + d);
    \\    const metal::vec<T, 4> x2 = *(const device metal::vec<T, 4>*)(xr + 2 * D + d);
    \\    const metal::vec<T, 4> x3 = *(const device metal::vec<T, 4>*)(xr + 3 * D + d);
    \\    const metal::vec<T, 4> yv = *(const device metal::vec<T, 4>*)(yr + d);
    \\    #pragma clang loop unroll(full)
    \\    for (int k = 0; k < 4; ++k) {
    \\      const float nx = float(T(po_i * float(yv[k]) + ((cb0 * float(x0[k]) + cb1 * float(x1[k])) + (cb2 * float(x2[k]) + cb3 * float(x3[k])))));
    \\      dd0 = metal::fma(nx, fv0[k], dd0); dd1 = metal::fma(nx, fv1[k], dd1);
    \\    }
    \\  }
    \\  dd0 = metal::simd_sum(dd0);
    \\  dd1 = metal::simd_sum(dd1);
    \\  if (lane == 0u) { t_m[0][sg] = dd0; t_m[1][sg] = dd1; }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (tid < 2u) {
    \\    const int m = m0 + int(tid);
    \\    float a = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int g = 0; g < 8; ++g) a += t_m[tid][g];
    \\    const float sc = scale[m < 4 ? 0 : (m < 8 ? 1 : 2)];
    \\    z_part[size_t(l0) * 125 + m * 5 + i] = a * sc;
    \\    if (i == 0) z_part[size_t(l0) * 125 + m * 5 + 4] = base[m];
    \\  }
    \\  return;
    \\}
    \\float dd0[8], dd1[8], po_r[8], cb0_r[8], cb1_r[8], cb2_r[8], cb3_r[8];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < 8; ++r) {
    \\  dd0[r] = 0.0f; dd1[r] = 0.0f;
    \\  if (r < RBLK && l0 + r < L) {
    \\    const int lr = l0 + r;
    \\    po_r[r] = post[lr * 4 + i];
    \\    cb0_r[r] = comb[lr * 16 + 0 * 4 + i];
    \\    cb1_r[r] = comb[lr * 16 + 1 * 4 + i];
    \\    cb2_r[r] = comb[lr * 16 + 2 * 4 + i];
    \\    cb3_r[r] = comb[lr * 16 + 3 * 4 + i];
    \\  }
    \\}
    \\for (int d = int(tid) * 4; d < D; d += 1024) {
    \\  const float4 fv0 = *(const device float4*)(fr0 + d);
    \\  const float4 fv1 = *(const device float4*)(fr1 + d);
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < 8; ++r) {
    \\    if (r < RBLK && l0 + r < L) {
    \\      const device T* xr = x + size_t(l0 + r) * 4 * D + d;
    \\      const metal::vec<T, 4> x0 = *(const device metal::vec<T, 4>*)(xr);
    \\      const metal::vec<T, 4> x1 = *(const device metal::vec<T, 4>*)(xr + D);
    \\      const metal::vec<T, 4> x2 = *(const device metal::vec<T, 4>*)(xr + 2 * D);
    \\      const metal::vec<T, 4> x3 = *(const device metal::vec<T, 4>*)(xr + 3 * D);
    \\      const metal::vec<T, 4> yv = *(const device metal::vec<T, 4>*)(y + size_t(l0 + r) * D + d);
    \\      #pragma clang loop unroll(full)
    \\      for (int k = 0; k < 4; ++k) {
    \\        const float nx = float(T(po_r[r] * float(yv[k]) + ((cb0_r[r] * float(x0[k]) + cb1_r[r] * float(x1[k])) + (cb2_r[r] * float(x2[k]) + cb3_r[r] * float(x3[k])))));
    \\        dd0[r] = metal::fma(nx, fv0[k], dd0[r]); dd1[r] = metal::fma(nx, fv1[k], dd1[r]);
    \\      }
    \\    }
    \\  }
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < 8; ++r) {
    \\  if (r < RBLK && l0 + r < L) {
    \\    const float v0 = metal::simd_sum(dd0[r]);
    \\    const float v1 = metal::simd_sum(dd1[r]);
    \\    if (lane == 0u) { t_m[r][sg] = v0; t_m[8 + r][sg] = v1; }
    \\  }
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (int(tid) < nr * 2) {
    \\  const int r = int(tid) % nr;
    \\  const int k = int(tid) / nr;
    \\  const int m = m0 + k;
    \\  float a = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int g = 0; g < 8; ++g) a += t_m[k * 8 + r][g];
    \\  const float sc = scale[m < 4 ? 0 : (m < 8 ? 1 : 2)];
    \\  z_part[size_t(l0 + r) * 125 + m * 5 + i] = a * sc;
    \\  if (i == 0) z_part[size_t(l0 + r) * 125 + m * 5 + 4] = base[m];
    \\}
;

var hc_stage_fast_ex_def = Def{ .name = "dsv41_hc_stage_fast_ex", .ins = &.{ "x", "y", "post", "comb", "cpre", "w", "fn", "scale", "base", "eps" }, .outs = &.{ "h_out", "z_part", "x1_out" }, .source = HC_STAGE_FAST_EX_SOURCE };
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
    const tgs_x = rblk + 48;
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
    const tgs_x = rblk + 48;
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
    \\const int NRT = G * ((R + RG - 1) / RG);
    \\const int TH = RG * NCH * 4;
    \\const int tg = int(threadgroup_position_in_grid.x);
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
    \\#if SEG_EXPAND && defined(SEG_RG_CAP)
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
    \\  float dd[3] = {0.0f, 0.0f, 0.0f};
    \\  float s2 = 0.0f;
    \\  for (int i = 0; i < 4; ++i) {
    \\    const float x0 = tgm[(4 * i + 0) * 32 + lane];
    \\    const float x1v = tgm[(4 * i + 1) * 32 + lane];
    \\    const float x2 = tgm[(4 * i + 2) * 32 + lane];
    \\    const float x3 = tgm[(4 * i + 3) * 32 + lane];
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
    \\  const int gi = rt % G;
    \\  const int r0 = (rt / G) * RG;
    \\  const int e = gi * 4 + sg / 2;
    \\  const int half_c = (sg & 1) * NC;
    \\#if SEG_EXPAND && defined(SEG_RG_CAP)
    \\  float ss0 = 0.0f;
    \\  const float4 pr = *(const device float4*)spre;
    \\  const float4 po = *(const device float4*)spost;
    \\  const float4 cb0 = *(const device float4*)(scomb + 0);
    \\  const float4 cb1 = *(const device float4*)(scomb + 4);
    \\  const float4 cb2 = *(const device float4*)(scomb + 8);
    \\  const float4 cb3 = *(const device float4*)(scomb + 12);
    \\  for (int j = 0; j < 3; ++j) {
    \\    const int q = tid + 256 * j;
    \\    if (q < NCH) {
    \\      const uint4 x0 = *(const device uint4*)(x + 0 * D + 8 * q);
    \\      const uint4 x1q = *(const device uint4*)(x + 1 * D + 8 * q);
    \\      const uint4 x2q = *(const device uint4*)(x + 2 * D + 8 * q);
    \\      const uint4 x3q = *(const device uint4*)(x + 3 * D + 8 * q);
    \\      const uint4 yq = *(const device uint4*)(y + 8 * q);
    \\      const uint x0w[4] = {x0.x, x0.y, x0.z, x0.w};
    \\      const uint x1w[4] = {x1q.x, x1q.y, x1q.z, x1q.w};
    \\      const uint x2w[4] = {x2q.x, x2q.y, x2q.z, x2q.w};
    \\      const uint x3w[4] = {x3q.x, x3q.y, x3q.z, x3q.w};
    \\      const uint yd[4] = {yq.x, yq.y, yq.z, yq.w};
    \\      uint hw[4];
    \\      for (int i = 0; i < 4; ++i) {
    \\        const float4 c0 = float4(as_type<float>(x0w[i] << 16), as_type<float>(x1w[i] << 16), as_type<float>(x2w[i] << 16), as_type<float>(x3w[i] << 16));
    \\        const float4 c1 = float4(as_type<float>(x0w[i] & 0xffff0000u), as_type<float>(x1w[i] & 0xffff0000u), as_type<float>(x2w[i] & 0xffff0000u), as_type<float>(x3w[i] & 0xffff0000u));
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
    \\      if (q % G == gi) ((device uint4*)h2)[q] = ov;
    \\    }
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float acc0 = 0.0f;
    \\  for (int c = 0; c < NC; ++c) {
    \\    const uint4 gwc = e < E ? ((const device uint4*)(gate_w + (size_t)e * D))[(half_c + c) * 32 + lane] : uint4(0u);
    \\    const uint4 hx = h2s[(half_c + c) * 32 + lane];
    \\    const uint gv[4] = {gwc.x, gwc.y, gwc.z, gwc.w};
    \\    const uint hw[4] = {hx.x, hx.y, hx.z, hx.w};
    \\    for (int i = 0; i < 4; ++i) {
    \\      acc0 = metal::fma(as_type<float>(hw[i] << 16), as_type<float>(gv[i] << 16), acc0);
    \\      acc0 = metal::fma(as_type<float>(hw[i] & 0xffff0000u), as_type<float>(gv[i] & 0xffff0000u), acc0);
    \\    }
    \\  }
    \\  {
    \\    const float t = metal::simd_sum(acc0);
    \\    if (lane == 0) red[8 + sg] = t;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (lane == 0 && (sg & 1) == 0 && e < E) {
    \\    const float z = red[8 + sg] + red[8 + sg + 1];
    \\    const float ey = metal::exp(-metal::abs(z)), yp = 1.0f + ey;
    \\    const float lp = yp == 1.0f ? ey : ey * (metal::log(yp) / (yp - 1.0f));
    \\    dsv41_seg_write_f32(scores, uint(e), metal::sqrt(metal::max(z, 0.0f) + lp));
    \\  }
    \\#else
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
    \\    tgm[R * E + i] = b > -3.4e38f ? b : -3.4e38f;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (sg < R) {
    \\    const int r = sg;
    \\    threadgroup float* vt = tgm + R * E + r * E;
    \\    float sum = 0.0f, mine_s = 0.0f;
    \\    int mine_e = 0;
    \\    #pragma clang loop unroll(disable)
    \\    for (int t = 0; t < TOPK; ++t) {
    \\      float bv = -INFINITY;
    \\      int be = 0x7fffffff;
    \\      for (int ex = int(lane); ex < E; ex += 32) {
    \\        const float xv = vt[ex];
    \\        if (xv > bv || (xv == bv && ex < be)) { bv = xv; be = ex; }
    \\      }
    \\      const float gv = metal::simd_max(bv);
    \\      const int pick = metal::simd_min(bv == gv ? be : 0x7fffffff);
    \\      const float s = tgm[r * E + pick];
    \\      if (int(lane) == t) { mine_s = s; mine_e = pick; }
    \\      if (lane == 0) vt[pick] = -INFINITY;
    \\      sum += s;
    \\      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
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

pub var seg_ffn_in_off: bool = false;
pub var seg_ffn_rg_max: usize = 3;

pub const SegFfnOut = struct {
    x1: A,
    h2: A,
    split: HcSplit,
    routes: Routes,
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
    if (y) |yv| {
        const y_bf = if (mlx.mlx_array_dtype(yv) == .bfloat16) yv else try sc.astype(yv, .bfloat16);
        const exp_def = if (R == 1 and RG == 1 and D <= 5120 and E <= 512) &seg_ffn_in_exp_r1_def else &seg_ffn_in_exp_def;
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
        }, grid, tg, &ints, &dts, &o);
        return .{
            .x1 = o[0],
            .h2 = o[1],
            .split = .{ .pre = o[2], .post = o[3], .comb = o[4] },
            .routes = .{ .idx = o[5], .wts = o[6], .local = if (has_map) o[7] else .{ .ctx = null } },
        };
    }
    var o: [10]A = undefined;
    try launchCounted(sc, &seg_ffn_in_plain_def, &.{ x, sa.pre, hw.fn_w, hw.scale, hw.base, norm_w, gate_w, bias, scal, eps, map_in }, &.{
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
    }, grid, tg, &ints, &dts, &o);
    return .{
        .x1 = x,
        .h2 = o[0],
        .split = .{ .pre = o[1], .post = o[2], .comb = o[3] },
        .routes = .{ .idx = o[4], .wts = o[5], .local = if (has_map) o[6] else .{ .ctx = null } },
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

/// Whether `hcExpandFused` reproduces this GPU's `hcExpandOps` byte for byte; set by `probeHc`.
var hc_expand_tf32 = false;
var hc_expand_fp32 = false;

/// Tests only: the probe's verdict, so a test that counts work pins both expand arms on any GPU.
pub var hc_expand_probe_override: ?bool = null;

pub fn hcExpandProbed() bool {
    return hc_expand_tf32 or (@import("../tp.zig").on() and hc_expand_fp32);
}

pub fn hcExpandServes(x: A) bool {
    return (hc_expand_tf32 or (@import("../tp.zig").on() and hc_expand_fp32)) and dim(x, 1) == 4;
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
    \\const int d0 = int(thread_position_in_grid.x) * 4, l = int(thread_position_in_grid.y);
    \\const int D = x_shape[2];
    \\if (d0 >= D) return;
    \\const size_t xo = size_t(l) * 4 * D + d0;
    \\const auto x0 = dsv41_ld4(x + xo);
    \\const auto x1 = dsv41_ld4(x + xo + D);
    \\const auto x2 = dsv41_ld4(x + xo + 2 * D);
    \\const auto x3 = dsv41_ld4(x + xo + 3 * D);
    \\const auto yv = dsv41_ld4(y + size_t(l) * D + d0);
    \\const float4 fx0 = float4(float(x0[0]), float(x0[1]), float(x0[2]), float(x0[3]));
    \\const float4 fx1 = float4(float(x1[0]), float(x1[1]), float(x1[2]), float(x1[3]));
    \\const float4 fx2 = float4(float(x2[0]), float(x2[1]), float(x2[2]), float(x2[3]));
    \\const float4 fx3 = float4(float(x3[0]), float(x3[1]), float(x3[2]), float(x3[3]));
    \\const float4 fy  = float4(float(yv[0]), float(yv[1]), float(yv[2]), float(yv[3]));
    \\const float4 pv  = dsv41_ld4(post + size_t(l) * 4);
    \\const float4 c0  = dsv41_ld4(comb + size_t(l) * 16 + 0);
    \\const float4 c1  = dsv41_ld4(comb + size_t(l) * 16 + 4);
    \\const float4 c2  = dsv41_ld4(comb + size_t(l) * 16 + 8);
    \\const float4 c3  = dsv41_ld4(comb + size_t(l) * 16 + 12);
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

var hc_expand_v4_fp32_def = Def{ .name = "dsv41_hc_expand_v4_fp32", .ins = &.{ "x", "y", "post", "comb" }, .outs = &.{"out"}, .source = HC_EXPAND_V4_FP32_SOURCE, .header = VEC_LOAD_HEADER };

/// `hcExpand` of four copies in one kernel, in `x`'s dtype; valid only where `hcExpandServes`.
pub fn hcExpandFused(sc: *Scope, x: A, y: A, post: A, comb: A) !A {
    return hcExpandFusedDef(sc, x, y, post, comb, !hc_expand_tf32 and hc_expand_fp32);
}

fn hcExpandFusedDef(sc: *Scope, x: A, y: A, post: A, comb: A, fp32: bool) !A {
    const sh = mlx.getShape(x);
    if (sh.len == 3 and sh[1] == 4 and sh[0] > 0 and sh[2] > 0 and @rem(sh[2], 4) == 0) {
        const dt = mlx.mlx_array_dtype(x);
        if (dt == .bfloat16 or dt == .float32) {
            const L: usize = @intCast(sh[0]);
            const d4: usize = @intCast(@divExact(sh[2], 4));
            var o: [1]A = undefined;
            const def = if (fp32) &hc_expand_v4_fp32_def else &hc_expand_v4_def;
            const tg: usize = if (fp32) 32 else 256;
            try launch(sc, def, &.{ x, y, post, comb }, &.{.{ .shape = sh, .dt = dt }}, .{ (d4 + tg - 1) / tg * tg, L, 1 }, .{ tg, 1, 1 }, &.{}, &.{.{ .name = "T", .dt = dt }}, &o);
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
    \\threadgroup float part[3][32];
    \\threadgroup float gate_s;
    \\float sh = 0.0f, sk = 0.0f, sd = 0.0f;
    \\const int blocks = D / (TG * 4), extra = D - blocks * TG * 4;
    \\for (int b = 0; b <= blocks; ++b) {
    \\  const int c0 = b * TG * 4 + int(t) * 4;
    \\  const int n = b < blocks ? 4 : metal::clamp(extra - int(t) * 4, 0, 4);
    \\  for (int i = 0; i < n; ++i) {
    \\    const float hv = float(x[xo + c0 + i]), kk = float(kv[ko + c0 + i]);
    \\    const float h2 = hv * hv, k2 = kk * kk, hq = hv * qk[size_t(j) * D + c0 + i];
    \\    const float p = hq * kk;
    \\    sh = h2 + sh;
    \\    sk = k2 + sk;
    \\    sd = p + sd;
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
    \\for (int c = t; c < D; c += TG) {
    \\  const float gv = g * float(kv[vo + c]);
    \\  out[xo + c] = OT(float(x[xo + c]) + gv);
    \\}
;

var engram_def = Def{ .name = "dsv41_engram", .ins = &.{ "x", "kv", "qk", "cst" }, .outs = &.{"out"}, .source = ENGRAM_SOURCE };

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

// ── tests ────────────────────────────────────────────────────────────────

const testing = std.testing;
const w_mod = @import("dsv41_weights.zig");
const mla_mod = @import("dsv41_mla.zig");
const moe_mod = @import("dsv41_moe.zig");
const Config = @import("dsv41_config.zig").Config;

pub fn randn(sc: *Scope, shape: []const c_int, dt: mlx.mlx_dtype, seed: u64, std_dev: f32) !A {
    var key = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_key(&key, seed));
    _ = try sc.keep(key);
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_random_normal(&o, shape.ptr, shape.len, dt, 0, std_dev, key, sc.s), &o);
}

fn quantize(sc: *Scope, w: A, bits: c_int, mode: [*:0]const u8) !Quant {
    var vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_quantize(&vec, w, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(bits), mode, sc_mod.none, sc.s));
    var q = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&q, vec, 0));
    _ = try sc.keep(q);
    var s = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&s, vec, 1));
    _ = try sc.keep(s);
    return .{ .w = q, .s = s };
}

/// The f32 values a quantized array stands for, exactly (e2m1/e4m3 times a power of two).
fn dequantHost(sc: *Scope, q: Quant, bits: c_int, mode: [*:0]const u8) ![]const f32 {
    var o = mlx.mlx_array_new();
    const d = try sc.res(mlx.mlx_dequantize(&o, q.w, q.s, sc_mod.none, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(bits), mode, sc_mod.none, .{ .value = .float32, .has_value = true }, sc.s), &o);
    return sc_mod.hostF32(d);
}

fn hostOf(sc: *Scope, a: A) ![]const f32 {
    return sc_mod.hostF32(try sc.astype(a, .float32));
}

/// Max |got - want| / peak(|want|), the error measure of every kernel test below.
fn relErr(got: []const f32, want: []const f64) f64 {
    var peak: f64 = 1e-30;
    for (want) |v| peak = @max(peak, @abs(v));
    var worst: f64 = 0;
    for (got, want) |g, w| {
        const e = @abs(@as(f64, g) - w);
        if (std.math.isNan(e)) return std.math.inf(f64);
        worst = @max(worst, e);
    }
    return worst / peak;
}

fn expectLe(label: []const u8, got: f64, bound: f64) !void {
    if (got <= bound) return;
    std.debug.print("{s}: {e} > {e}\n", .{ label, got, bound });
    return error.KernelOutsideBar;
}

const F32_ULP: f64 = 0x1p-23;
const NO_WORSE_ULPS = 16;

/// `got` is no worse than `reference` plus the rounding noise of two f32 results, both relative to the peak.
fn expectNoWorse(label: []const u8, got: f64, reference: f64) !void {
    return expectLe(label, got, reference + NO_WORSE_ULPS * F32_ULP);
}

fn relErrF(got: []const f32, want: []const f32) f64 {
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

const FfnCase = struct {
    d: usize = 5120,
    inter: usize = 2304,
    experts: usize = 12,
    topk: usize = 6,
    hc: usize = 4,
    limit: f32 = 10,
};

const FfnData = struct {
    x: A,
    res: A,
    post: A,
    comb: A,
    idx: A,
    wts: A,
    e: Experts,
    sh: SharedLins,
    c: FfnCase,
};

fn ffnData(sc: *Scope, c: FfnCase, dt: mlx.mlx_dtype) !FfnData {
    const d: c_int = ci(c.d);
    const n: c_int = ci(c.inter);
    const E: c_int = ci(c.experts);
    const wstd: f32 = 0.05;
    const f32t = mlx.mlx_dtype.float32;
    const e = Experts{
        .gate = try quantize(sc, try randn(sc, &.{ E, n, d }, f32t, 11, wstd), 4, "mxfp4"),
        .up = try quantize(sc, try randn(sc, &.{ E, n, d }, f32t, 12, wstd), 4, "mxfp4"),
        .down = try quantize(sc, try randn(sc, &.{ E, d, n }, f32t, 13, wstd), 4, "mxfp4"),
    };
    const sh = SharedLins{
        .gate = try quantize(sc, try randn(sc, &.{ n, d }, f32t, 14, wstd), 8, "mxfp8"),
        .up = try quantize(sc, try randn(sc, &.{ n, d }, f32t, 15, wstd), 8, "mxfp8"),
        .down = try quantize(sc, try randn(sc, &.{ d, n }, f32t, 16, wstd), 8, "mxfp8"),
    };
    var picks: [8]i32 = undefined;
    var wv: [8]f32 = undefined;
    for (0..c.topk) |i| {
        picks[i] = @intCast((i * 5 + 3) % c.experts);
        wv[i] = 0.4 + 0.15 * @as(f32, @floatFromInt(i));
    }
    const hc: c_int = ci(c.hc);
    return .{
        .x = try sc.astype(try randn(sc, &.{ 1, d }, f32t, 17, 2.0), dt),
        .res = try sc.astype(try randn(sc, &.{ 1, hc, d }, f32t, 18, 1.5), dt),
        .post = try randn(sc, &.{ 1, hc }, f32t, 19, 0.7),
        .comb = try randn(sc, &.{ 1, hc, hc }, f32t, 20, 0.5),
        .idx = try sc.ints(picks[0..c.topk], &.{ 1, ci(c.topk) }),
        .wts = try sc.floats(wv[0..c.topk], &.{ 1, ci(c.topk) }),
        .e = e,
        .sh = sh,
        .c = c,
    };
}

/// The composed chain `dsv41_model.moe` and `block` run around one token's FFN: `routedSum`, the shared
/// expert, and the hyper-connection expand.
fn composedFfn(sc: *Scope, f: *const FfnData, dt: mlx.mlx_dtype) !A {
    var cfg = Config{};
    cfg.swiglu_limit = f.c.limit;
    const banks = w_mod.BankSet{
        .gate = .{ .w = f.e.gate.w, .s = f.e.gate.s },
        .up = .{ .w = f.e.up.w, .s = f.e.up.s },
        .down = .{ .w = f.e.down.w, .s = f.e.down.s },
    };
    const routed = try w_mod.routedSum(sc, &cfg, dt, f.x, banks, f.idx, f.wts);
    const g = try (w_mod.Lin{ .w = f.sh.gate.w, .s = f.sh.gate.s }).apply(sc, f.x);
    const u = try (w_mod.Lin{ .w = f.sh.up.w, .s = f.sh.up.s }).apply(sc, f.x);
    const sy = try (w_mod.Lin{ .w = f.sh.down.w, .s = f.sh.down.s }).apply(sc, try sc.astype(try w_mod.clampedSwiglu(sc, g, u, f.c.limit), dt));
    const y = try sc.astype(try sc.add(routed, try sc.astype(sy, .float32)), dt);
    return w_mod.hcExpandOps(sc, f.res, y, f.post, f.comb);
}

/// The FFN in f64 from the exact dequantized weights and the same inputs, no rounding between stages.
fn truthFfn(sc: *Scope, f: *const FfnData, out: []f64) !void {
    const gpa = testing.allocator;
    const d = f.c.d;
    const n = f.c.inter;
    const hc = f.c.hc;
    const gw = try dequantHost(sc, f.e.gate, 4, "mxfp4");
    const uw = try dequantHost(sc, f.e.up, 4, "mxfp4");
    const dw = try dequantHost(sc, f.e.down, 4, "mxfp4");
    const sg = try dequantHost(sc, f.sh.gate, 8, "mxfp8");
    const su = try dequantHost(sc, f.sh.up, 8, "mxfp8");
    const sd = try dequantHost(sc, f.sh.down, 8, "mxfp8");
    const x = try hostOf(sc, f.x);
    const picks = try sc_mod.hostI32(f.idx);
    const wts = try sc_mod.hostF32(f.wts);
    const post = try sc_mod.hostF32(f.post);
    const comb = try sc_mod.hostF32(f.comb);
    const res = try hostOf(sc, f.res);
    const acts = try gpa.alloc(f64, (f.c.topk + 1) * n);
    defer gpa.free(acts);
    const swiglu = struct {
        fn at(g_: f64, u_: f64, lim: f64) f64 {
            const g = @min(g_, lim);
            const u = std.math.clamp(u_, -lim, lim);
            return g / (1.0 + @exp(-g)) * u;
        }
    }.at;
    for (0..f.c.topk + 1) |e| {
        const routed = e < f.c.topk;
        for (0..n) |r| {
            var g: f64 = 0;
            var u: f64 = 0;
            const base = if (routed) (@as(usize, @intCast(picks[e])) * n + r) * d else r * d;
            const gp = if (routed) gw else sg;
            const up = if (routed) uw else su;
            for (0..d) |k| {
                g += @as(f64, x[k]) * gp[base + k];
                u += @as(f64, x[k]) * up[base + k];
            }
            acts[e * n + r] = swiglu(g, u, f.c.limit) * (if (routed) @as(f64, wts[e]) else 1.0);
        }
    }
    const y = try gpa.alloc(f64, d);
    defer gpa.free(y);
    for (0..d) |r| {
        var s: f64 = 0;
        for (0..f.c.topk + 1) |e| {
            const routed = e < f.c.topk;
            const base = if (routed) (@as(usize, @intCast(picks[e])) * d + r) * n else r * n;
            const wp = if (routed) dw else sd;
            for (0..n) |k| s += acts[e * n + k] * wp[base + k];
        }
        y[r] = s;
    }
    for (0..hc) |i| for (0..d) |c| {
        var acc: f64 = @as(f64, post[i]) * y[c];
        for (0..hc) |j| acc += @as(f64, comb[j * hc + i]) * res[j * d + c];
        out[i * d + c] = acc;
    };
}

fn kernelFfn(sc: *Scope, f: *const FfnData) !A {
    const inds = try sc.reshape(f.idx, &.{ci(f.c.topk)});
    const wts = try sc.reshape(f.wts, &.{ci(f.c.topk)});
    const act = try moeGateUp(sc, f.x, f.e, f.sh, inds, wts, f.c.limit);
    return moeDownExpand(sc, act, f.e, f.sh, inds, f.res, try sc.reshape(f.post, &.{ci(f.c.hc)}), try sc.reshape(f.comb, &.{ ci(f.c.hc), ci(f.c.hc) }));
}

test "dsv41 moe decode: the gate-up and down-expand kernels are no further from the f64 truth than the composed chain, f32 sums in another order" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const f = try ffnData(&sc, .{}, .float32);
    const truth = try testing.allocator.alloc(f64, f.c.hc * f.c.d);
    defer testing.allocator.free(truth);
    try truthFfn(&sc, &f, truth);
    const want = try composedFfn(&sc, &f, .float32);
    const got = try kernelFfn(&sc, &f);
    const err_kernel = relErr(try hostOf(&sc, got), truth);
    const err_composed = relErr(try hostOf(&sc, want), truth);
    try expectLe("kernel vs truth", err_kernel, 1e-5);
    try expectNoWorse("kernel vs composed's error", err_kernel, err_composed);
}

test "dsv41 gate: the router logits are no further from the f64 truth than the f32 matmul" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const E = 384;
    const D = 5120;
    const w = try randn(&sc, &.{ E, D }, .float32, 31, 0.05);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        const x = try sc.astype(try randn(&sc, &.{ 3, D }, .float32, 32, 3.0), dt);
        const got = try hostOf(&sc, try gateLogits(&sc, x, w));
        const comp = try hostOf(&sc, try sc.matmul(try sc.astype(x, .float32), try sc.t2(w)));
        const xh = try hostOf(&sc, x);
        const wh = try sc_mod.hostF32(w);
        const truth = try testing.allocator.alloc(f64, 3 * E);
        defer testing.allocator.free(truth);
        for (0..3) |l| for (0..E) |e| {
            var s: f64 = 0;
            for (0..D) |k| s += @as(f64, xh[l * D + k]) * wh[e * D + k];
            truth[l * E + e] = s;
        };
        try expectNoWorse("kernel vs truth", relErr(got, truth), relErr(comp, truth));
    }
}

fn composedRoute(sc: *Scope, logits: A, bias: A, k: usize, norm: bool, scale: f32) !Routes {
    const scores = try sc.op1(mlx.mlx_sqrt, try sc.op2(mlx.mlx_logaddexp, logits, try sc.f(0)));
    const idx = try sc.astype(try sc.topkIdx(try sc.add(scores, bias), k), .int32);
    var wts = try sc.takeAlong(scores, idx, -1);
    if (norm and k > 1) wts = try sc.div(wts, try sc.add(try sc.sum(wts, -1, true), try sc.f(1e-20)));
    return .{ .idx = idx, .wts = try sc.mul(wts, try sc.f(scale)) };
}

test "dsv41 route: the experts are the composed chain's, their weights its scores to f32 rounding, with and without normalizing" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const E = 384;
    const K = 6;
    const L = 5;
    const logits = try randn(&sc, &.{ L, E }, .float32, 41, 2.5);
    const bias = try randn(&sc, &.{ 1, E }, .float32, 42, 0.3);
    for ([_]bool{ true, false }) |norm| {
        const want = try composedRoute(&sc, logits, bias, K, norm, 1.5);
        const got = try route(&sc, logits, bias, K, norm, 1.5);
        const gi = try sc_mod.hostI32(try sc.astype(got.idx, .int32));
        const wi = try sc_mod.hostI32(want.idx);
        const gw = try sc_mod.hostF32(got.wts);
        const ww = try sc_mod.hostF32(want.wts);
        for (0..L) |l| for (0..K) |r| {
            const e = gi[l * K + r];
            const at = for (0..K) |q| {
                if (wi[l * K + q] == e) break q;
            } else return error.RouteExpertMissing;
            try testing.expectApproxEqRel(ww[l * K + at], gw[l * K + r], 2e-6);
        };
    }
}

test "dsv41 route: the picks leave best first and equal scores go to the lower expert, at every expert and row count" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const levels = [_]f32{ -2.0, -0.5, 0.75, 2.0, 3.5 };
    for ([_]usize{ 384, 256, 40, 33 }) |E| for ([_]usize{ 1, 3, 16 }) |L| for ([_]usize{ 6, 4 }) |K| {
        const z = try testing.allocator.alloc(f32, L * E);
        defer testing.allocator.free(z);
        const bias = try testing.allocator.alloc(f32, E);
        defer testing.allocator.free(bias);
        @memset(bias, 0);
        // One expert a low level's score alone would never pick.
        const lifted = (E * 5) / 7;
        bias[lifted] = 10.0;
        for (0..L) |l| {
            for (0..E) |e| z[l * E + e] = levels[(e * 7 + l * 3) % levels.len];
            z[l * E + (l * 11) % E] = 6.0;
            z[l * E + lifted] = -2.0;
        }
        const got = try sc_mod.hostI32(try sc.astype((try route(&sc, try sc.floats(z, &.{ ci(L), ci(E) }), try sc.floats(bias, &.{ 1, ci(E) }), K, true, 1.5)).idx, .int32));
        for (0..L) |l| {
            var taken: [1024]bool = @splat(false);
            for (0..K) |r| {
                var best: usize = E;
                for (0..E) |e| {
                    if (taken[e]) continue;
                    const v = z[l * E + e] + bias[e] * 100.0;
                    if (best == E or v > z[l * E + best] + bias[best] * 100.0) best = e;
                }
                taken[best] = true;
                try testing.expectEqual(@as(i32, @intCast(best)), got[l * K + r]);
            }
        }
    };
}

test "dsv41 route split: the router and the hc split in one launch give the two kernels' bytes" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const eps = try hcEps(&sc, 1e-6, 1e-6);
    for ([_]usize{ 384, 256, 40 }) |E| for ([_]usize{ 1, 2, 5, 16 }) |L| for ([_]f32{ 0.3, 4.0 }) |mag| {
        const logits = try randn(&sc, &.{ ci(L), ci(E) }, .float32, 41, 2.5);
        const bias = try randn(&sc, &.{ 1, ci(E) }, .float32, 42, 0.3);
        const z = try randn(&sc, &.{ ci(L), 24 }, .float32, 43, mag);
        const k: usize = if (E == 40) 4 else 6;
        const want_r = try route(&sc, logits, bias, k, true, 1.5);
        const want_s = try hcSplitZ(&sc, z, 4, 20, eps);
        const got = try routeSplit(&sc, logits, bias, k, true, 1.5, z, 4, 20, eps);
        try testing.expectEqualSlices(i32, try sc_mod.hostI32(try sc.astype(want_r.idx, .int32)), try sc_mod.hostI32(try sc.astype(got.routes.idx, .int32)));
        try expectBitEqual("route wts", try sc_mod.hostF32(got.routes.wts), try sc_mod.hostF32(want_r.wts));
        try expectBitEqual("split pre", try sc_mod.hostF32(got.split.pre), try sc_mod.hostF32(want_s.pre));
        try expectBitEqual("split post", try sc_mod.hostF32(got.split.post), try sc_mod.hostF32(want_s.post));
        try expectBitEqual("split comb", try sc_mod.hostF32(got.split.comb), try sc_mod.hostF32(want_s.comb));
    };
}

test "dsv41 route split: with a slot map the launch also gives the map's slot for each pick, as a take of it" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const eps = try hcEps(&sc, 1e-6, 1e-6);
    for ([_]usize{ 384, 256 }) |E| for ([_]usize{ 1, 3, 16 }) |L| {
        const logits = try randn(&sc, &.{ ci(L), ci(E) }, .float32, 61, 2.5);
        const bias = try randn(&sc, &.{ 1, ci(E) }, .float32, 62, 0.3);
        const z = try randn(&sc, &.{ ci(L), 24 }, .float32, 63, 1.0);
        var slots: [384]i32 = undefined;
        for (slots[0..E], 0..) |*o, i| o.* = @intCast((i * 7 + 3) % 389);
        const map = try sc.ints(slots[0..E], &.{ci(E)});
        const want = try routeSplit(&sc, logits, bias, 6, true, 1.5, z, 4, 20, eps);
        const want_local = try sc.take(map, try sc.astype(want.routes.idx, .int32), 0);
        const got = try routeSplitSlots(&sc, logits, bias, 6, true, 1.5, z, 4, 20, eps, map);
        try testing.expectEqualSlices(i32, try sc_mod.hostI32(try sc.astype(want.routes.idx, .int32)), try sc_mod.hostI32(try sc.astype(got.routes.idx, .int32)));
        try testing.expectEqualSlices(i32, try sc_mod.hostI32(want_local), try sc_mod.hostI32(got.routes.local));
        try expectBitEqual("route wts", try sc_mod.hostF32(got.routes.wts), try sc_mod.hostF32(want.routes.wts));
        try expectBitEqual("split comb", try sc_mod.hostF32(got.split.comb), try sc_mod.hostF32(want.split.comb));
    };
}

test "dsv41 topk: the picks are the k largest in index order, ties to the lower index" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    // The width this GPU grants, as a load finds it: no load ran in a process that runs this alone.
    try probeTopk(sc.s);
    const n = 1500;
    const k = 512;
    const x = try randn(&sc, &.{ 3, n }, .float32, 51, 1.0);
    const got = try sc_mod.hostI32(try topkIndices(&sc, x, k));
    const want = try sc_mod.hostI32(try sc.astype(try sc.topkIdx(x, k), .int32));
    for (0..3) |l| {
        const w = try testing.allocator.dupe(i32, want[l * k ..][0..k]);
        defer testing.allocator.free(w);
        std.mem.sort(i32, w, {}, std.sort.asc(i32));
        try testing.expectEqualSlices(i32, w, got[l * k ..][0..k]);
    }
    // Every score equal but four large ones and a -inf: the large ones, then the lowest indices.
    var tie: [n]f32 = @splat(1.0);
    for (n - 4..n) |i| tie[i] = 9.0;
    tie[7] = -std.math.inf(f32);
    const t = try sc_mod.hostI32(try topkIndices(&sc, try sc.floats(&tie, &.{ 1, n }), 10));
    try testing.expectEqualSlices(i32, &.{ 0, 1, 2, 3, 4, 5, n - 4, n - 3, n - 2, n - 1 }, t[0..10]);
}

test "dsv41 topk below: the picks under each row's length, -1 elsewhere, are the top-k and the compare-and-where chain's bytes" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    // The width this GPU grants, as a load finds it: no load ran in a process that runs this alone.
    try probeTopk(sc.s);
    for ([_]struct { n: usize, k: usize }{ .{ .n = 1500, .k = 512 }, .{ .n = 300, .k = 64 }, .{ .n = 40, .k = 40 } }) |case| for ([_]usize{ 1, 3 }) |L| {
        const x = try randn(&sc, &.{ ci(L), ci(case.n) }, .float32, 71, 1.0);
        var lens: [3]i32 = .{ ci(case.n), ci(case.n / 2), 7 };
        const lens_a = try sc.ints(lens[0..L], &.{ ci(L), 1 });
        const idx = try topkIndices(&sc, x, case.k);
        const want = try sc.where(try sc.lt(idx, lens_a), idx, try sc.i(-1));
        const got = try topkIndicesBelow(&sc, x, dim(x, 0), case.k, lens_a);
        try testing.expectEqualSlices(i32, try sc_mod.hostI32(want), try sc_mod.hostI32(got));
    };
}

test "dsv41 topk: the picks do not depend on the threadgroup width" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    try probeTopk(sc.s);
    const widest = sel.topk_tg;
    defer sel.topk_tg = widest;
    const k = 100;
    const x = try randn(&sc, &.{ 3, 5000 }, .float32, 52, 1.0);
    const want = try testing.allocator.dupe(i32, try sc_mod.hostI32(try topkIndicesSplit(&sc, x, k, 1)));
    defer testing.allocator.free(want);
    for ([_]usize{ 256, 512, 1024 }) |w| {
        if (w > widest) continue;
        sel.topk_tg = w;
        try testing.expectEqualSlices(i32, want, try sc_mod.hostI32(try topkIndicesSplit(&sc, x, k, 1)));
        try testing.expectEqualSlices(i32, want, try sc_mod.hostI32(try topkIndicesSplit(&sc, x, k, 4)));
    }
}

test "dsv41 topk split: the chunked picks are the one-threadgroup picks on long rows, ties and -inf included" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    // The width this GPU grants, as a load finds it: no load ran in a process that runs this alone.
    try probeTopk(sc.s);
    const k = 512;
    var prng = std.Random.DefaultPrng.init(0x70b1);
    const rnd = prng.random();
    for ([_]usize{ 4099, 20000, 100003, 262144 }) |n| {
        const L = 3;
        const h = try testing.allocator.alloc(f32, L * n);
        defer testing.allocator.free(h);
        for (h[0..n]) |*v| v.* = rnd.floatNorm(f32);
        // Row 1: eight score levels, so ties run across every chunk edge and the pick cut falls inside one level.
        for (h[n .. 2 * n]) |*v| v.* = @floatFromInt(rnd.uintLessThan(u32, 8));
        // Row 2: all equal but a -inf run and a few large scores in the last chunk.
        @memset(h[2 * n ..][0..n], 1.0);
        @memset(h[2 * n ..][0 .. n / 3], -std.math.inf(f32));
        for (h[3 * n - 5 ..][0..5], 0..) |*v, i| v.* = 9.0 + @as(f32, @floatFromInt(i));
        const x = try sc.floats(h, &.{ L, @intCast(n) });
        const want = try testing.allocator.dupe(i32, try sc_mod.hostI32(try topkIndicesSplit(&sc, x, k, 1)));
        defer testing.allocator.free(want);
        for ([_]usize{ 2, 3, 8, 32 }) |g| {
            if (n / g < k) continue;
            try testing.expectEqualSlices(i32, want, try sc_mod.hostI32(try topkIndicesSplit(&sc, x, k, g)));
        }
        try testing.expectEqualSlices(i32, want, try sc_mod.hostI32(try topkIndices(&sc, x, k)));
    }
    // Wide decode k=2048 at 32K width splits across 4 chunks and matches single-TG top-k bit-for-bit.
    try testing.expectEqual(@as(usize, 4), topkSplits(1, 42925, 2048));
    {
        const n = 42925;
        const k2 = 2048;
        const h2 = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(h2);
        for (h2, 0..) |*v, i| v.* = if (i % 7 == 0) @floatFromInt(rnd.uintLessThan(u32, 16)) else rnd.floatNorm(f32);
        const x2 = try sc.floats(h2, &.{ 1, n });
        const want2 = try testing.allocator.dupe(i32, try sc_mod.hostI32(try topkIndicesSplit(&sc, x2, k2, 1)));
        defer testing.allocator.free(want2);
        try testing.expectEqualSlices(i32, want2, try sc_mod.hostI32(try topkIndices(&sc, x2, k2)));
    }
    try testing.expectEqual(@as(usize, 1), topkSplits(1, 4904, 512));
    try testing.expectEqual(@as(usize, 1), topkSplits(1, 16384, 512));
    try testing.expectEqual(@as(usize, 1), topkSplits(1, 21462, 512));
    try testing.expectEqual(@as(usize, 8), topkSplits(1, 42925, 512));
    {
        const n3 = 42925;
        const k3 = 512;
        const h3 = try testing.allocator.alloc(f32, n3);
        defer testing.allocator.free(h3);
        for (h3, 0..) |*v, i| v.* = if (i % 5 == 0) @floatFromInt(rnd.uintLessThan(u32, 16)) else rnd.floatNorm(f32);
        const x3 = try sc.floats(h3, &.{ 1, n3 });
        const want3 = try testing.allocator.dupe(i32, try sc_mod.hostI32(try topkIndicesSplit(&sc, x3, k3, 1)));
        defer testing.allocator.free(want3);
        try testing.expectEqualSlices(i32, want3, try sc_mod.hostI32(try topkIndices(&sc, x3, k3)));
    }
    // blockMaxPin matches op-chain blockMax + last-block +inf pin bit-for-bit (including edge lens <= 0 and tail blocks).
    for ([_]usize{ 1, 3 }) |L| {
        const nb: usize = 53;
        const bs: usize = 8;
        const n_blocks = (nb + bs - 1) / bs;
        const s_h = try testing.allocator.alloc(f32, L * nb);
        defer testing.allocator.free(s_h);
        for (s_h, 0..) |*v, i| v.* = if (i % 9 == 0) -std.math.inf(f32) else rnd.floatNorm(f32);
        const l_h = try testing.allocator.alloc(i32, L);
        defer testing.allocator.free(l_h);
        for (l_h, 0..) |*v, r| v.* = switch (r) {
            0 => 0,
            1 => 17,
            else => 53,
        };
        const sc_a = try sc.floats(s_h, &.{ ci(L), ci(nb) });
        const ln_a = try sc.ints(l_h, &.{ ci(L), 1 });
        const got = try sc_mod.hostF32(try blockMaxPin(&sc, sc_a, ln_a, bs));
        for (0..L) |r| {
            const last: isize = if (l_h[r] > 0) @intCast(@divTrunc(@as(usize, @intCast(l_h[r])) - 1, bs)) else -1;
            for (0..n_blocks) |b| {
                const want: f32 = if (@as(isize, @intCast(b)) == last) std.math.inf(f32) else blk: {
                    var mx = -std.math.inf(f32);
                    for (b * bs..@min(nb, (b + 1) * bs)) |j| mx = @max(mx, s_h[r * nb + j]);
                    break :blk mx;
                };
                try testing.expectEqual(want, got[r * n_blocks + b]);
            }
        }
    }
}

test "dsv41 dense f32x: the product is no further from the f64 truth than the widened f32 matmul" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const N = 1024;
    const K = 5120;
    const x = try randn(&sc, &.{ 2, K }, .float32, 61, 2.0);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |wdt| {
        const w = try sc.astype(try randn(&sc, &.{ N, K }, .float32, 62, 0.04), wdt);
        const got = try hostOf(&sc, try denseF32x(&sc, x, w));
        const comp = try hostOf(&sc, try sc.matmul(x, try sc.t2(w)));
        const xh = try sc_mod.hostF32(x);
        const wh = try hostOf(&sc, w);
        const truth = try testing.allocator.alloc(f64, 2 * N);
        defer testing.allocator.free(truth);
        for (0..2) |l| for (0..N) |n| {
            var s: f64 = 0;
            for (0..K) |k| s += @as(f64, xh[l * K + k]) * wh[n * K + k];
            truth[l * N + n] = s;
        };
        try expectNoWorse("kernel vs truth", relErr(got, truth), relErr(comp, truth));
    }
}

fn expectBitEqual(label: []const u8, got: []const f32, want: []const f32) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |w, g, i| {
        if (@as(u32, @bitCast(w)) != @as(u32, @bitCast(g))) {
            std.debug.print("{s}[{d}]: want {e} got {e}\n", .{ label, i, w, g });
            return error.NotBitIdentical;
        }
    }
}

test "dsv41 moe act: the clamped SwiGLU times the routing weight is the composed chain's, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const n = 61;
    const N = 2304;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        const g = try sc.astype(try randn(&sc, &.{ n, 1, N }, .float32, 71, 6.0), dt);
        const u = try sc.astype(try randn(&sc, &.{ n, 1, N }, .float32, 72, 6.0), dt);
        const w = try randn(&sc, &.{n}, .float32, 73, 0.5);
        const want = try sc.astype(try sc.mul(try w_mod.clampedSwiglu(&sc, g, u, 10), try sc.reshape(w, &.{ n, 1, 1 })), dt);
        const got = try moeAct(&sc, g, u, w, 10);
        try expectBitEqual("moe act", try hostOf(&sc, got), try hostOf(&sc, want));
    }
}

test "dsv41 moe combine: unsort, the f32 sum over the slots and the shared add are the composed chain's, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const L = 37;
    const k = 6;
    const D = 5120;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        var key = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_key(&key, 81));
        _ = try sc.keep(key);
        var picks = mlx.mlx_array_new();
        const lo = try sc.i(0);
        const hi = try sc.i(40);
        const flat = try sc.res(mlx.mlx_random_randint(&picks, lo, hi, &[_]c_int{L * k}, 1, .uint32, key, sc.s), &picks);
        var oo = mlx.mlx_array_new();
        const order = try sc.res(mlx.mlx_argsort_axis(&oo, flat, 0, sc.s), &oo);
        var oi = mlx.mlx_array_new();
        const inv = try sc.res(mlx.mlx_argsort_axis(&oi, order, 0, sc.s), &oi);
        const dn = try sc.astype(try randn(&sc, &.{ L * k, D }, .float32, 82, 1.0), dt);
        const sh = try sc.astype(try randn(&sc, &.{ L, D }, .float32, 83, 1.0), dt);
        const rows = try sc.reshape(try sc.take(dn, inv, 0), &.{ L, k, D });
        const want = try sc.astype(try sc.add(try sc.sum(try sc.astype(rows, .float32), 1, false), try sc.astype(sh, .float32)), dt);
        const got = try moeCombine(&sc, dn, inv, sh, k);
        try expectBitEqual("moe combine", try hostOf(&sc, got), try hostOf(&sc, want));
    }
}

fn ropeFreqs(sc: *Scope) !A {
    var f: [32]f32 = undefined;
    qat_mod.invFreqs(&f, 64, 65536, 160000, 16, 32, 1);
    return sc.floats(&f, &.{32});
}

fn positions(sc: *Scope, first: i32, n: usize, step: i32) !A {
    var p: [64]i32 = undefined;
    for (0..n) |i| p[i] = first + @as(i32, @intCast(i)) * step;
    return sc.ints(p[0..n], &.{ci(n)});
}

test "dsv41 rope tail: the rotation and the activation round trip are the composed chain's, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    const cases = [_]struct { shape: []const c_int, qat: RopeQat, inverse: bool }{
        .{ .shape = &.{ 5, 64, 512 }, .qat = .none, .inverse = false },
        .{ .shape = &.{ 5, 64, 512 }, .qat = .none, .inverse = true },
        .{ .shape = &.{ 7, 512 }, .qat = .fp8_ue8m0, .inverse = false },
        .{ .shape = &.{ 7, 512 }, .qat = .fp4_e4m3, .inverse = false },
        .{ .shape = &.{ 3, 64, 128 }, .qat = .fp4_ue8m0, .inverse = false },
    };
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for (cases) |c| {
        const rows: usize = @intCast(c.shape[0]);
        const x = try sc.astype(try randn(&sc, c.shape, .float32, 91, 3.0), dt);
        const pos = try positions(&sc, 1000, rows, 7);
        const rotated = try qat_mod.rotate(&sc, x, freqs, pos, 64, c.inverse);
        const want = switch (c.qat) {
            .none => rotated,
            .fp8_ue8m0 => try qat_mod.qat(&sc, rotated, .fp8_ue8m0, 32),
            .fp4_ue8m0 => try qat_mod.qat(&sc, rotated, .fp4_ue8m0, 32),
            .fp4_e4m3 => try qat_mod.qat(&sc, rotated, .fp4_e4m3, 16),
        };
        const got = try ropeTail(&sc, x, freqs, pos, 64, c.inverse, c.qat, null);
        try expectBitEqual("rope tail", try hostOf(&sc, got), try hostOf(&sc, want));
    };
}

test "dsv41 kv row: the rms norm, rotation and fp8 round trip are the composed chain's, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]bool{ true, false }) |qat| {
        const kv = try sc.astype(try randn(&sc, &.{ 9, 512 }, .float32, 92, 5.0), dt);
        const w = try sc.astype(try sc.add(try randn(&sc, &.{512}, .float32, 93, 0.3), try sc.f(1.0)), dt);
        const pos = try positions(&sc, 4000, 9, 1);
        const normed = try qat_mod.rotate(&sc, try sc.rms(kv, w, 1e-6), freqs, pos, 64, false);
        const want = if (qat) try qat_mod.qat(&sc, normed, .fp8_ue8m0, 32) else normed;
        const got = try kvRow(&sc, kv, w, freqs, pos, 64, 1e-6, qat);
        try expectBitEqual("kv row", try hostOf(&sc, got), try hostOf(&sc, want));
    };
}

test "dsv41 rope kv: the query rotation and the window row in one launch give the two kernels' bytes" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]bool{ true, false }) |qat| for ([_]usize{ 1, 2, 9, 47 }) |L| for ([_]c_int{ 64, 8 }) |H| {
        const li = ci(L);
        const q = try sc.astype(try randn(&sc, &.{ li, H, 512 }, .float32, 191, 3.0), dt);
        const kv = try sc.astype(try randn(&sc, &.{ li, 512 }, .float32, 192, 5.0), dt);
        const w = try sc.astype(try sc.add(try randn(&sc, &.{512}, .float32, 193, 0.3), try sc.f(1.0)), dt);
        const pos = try positions(&sc, 4000, L, 1);
        const want_q = try ropeTail(&sc, q, freqs, pos, 64, false, .none, null);
        const want_kv = try kvRow(&sc, kv, w, freqs, pos, 64, 1e-6, qat);
        const got = try ropeKv(&sc, q, kv, w, freqs, pos, 64, 1e-6, qat);
        try expectBitEqual("rope kv q", try hostOf(&sc, got.q), try hostOf(&sc, want_q));
        try expectBitEqual("rope kv row", try hostOf(&sc, got.kv), try hostOf(&sc, want_kv));
    };
}

test "dsv41 rope kv ring: the window row lands in the ring as a slice update of it, wrapped, and the queries are the other launch's" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    const cap: c_int = 144;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]bool{ true, false }) |qat| for ([_]usize{ 1, 2, 9, 16 }) |L| for ([_]i32{ 4000, 137, 143 }) |p0| {
        const li = ci(L);
        const q = try sc.astype(try randn(&sc, &.{ li, 64, 512 }, .float32, 201, 3.0), dt);
        const kv = try sc.astype(try randn(&sc, &.{ li, 512 }, .float32, 202, 5.0), dt);
        const w = try sc.astype(try sc.add(try randn(&sc, &.{512}, .float32, 203, 0.3), try sc.f(1.0)), dt);
        const ring = try sc.astype(try randn(&sc, &.{ cap, 512 }, .float32, 204, 2.0), dt);
        const pos = try positions(&sc, p0, L, 1);
        const want_q = try ropeTail(&sc, q, freqs, pos, 64, false, .none, null);
        const row = try kvRow(&sc, kv, w, freqs, pos, 64, 1e-6, qat);
        var want_ring = ring;
        for (0..L) |r| {
            const slot: c_int = @intCast(@mod(p0 + @as(i32, @intCast(r)), cap));
            var up = mlx.mlx_array_new();
            want_ring = try sc.res(mlx.mlx_slice_update(&up, want_ring, try sc.slice(row, 0, @intCast(r), @intCast(r + 1)), &[_]c_int{ slot, 0 }, 2, &[_]c_int{ slot + 1, 512 }, 2, &[_]c_int{ 1, 1 }, 2, sc.s), &up);
        }
        const got = try ropeKvRing(&sc, q, kv, w, freqs, pos, 64, 1e-6, qat, ring, dim(ring, 0), 512);
        try expectBitEqual("rope kv ring q", try hostOf(&sc, got.q), try hostOf(&sc, want_q));
        try expectBitEqual("rope kv ring", try hostOf(&sc, got.ring), try hostOf(&sc, want_ring));
    };
}

const AttnCase = struct {
    heads: usize = 64,
    d: usize = 512,
    window: usize = 128,
    p0: usize = 300,
    n_comp: usize = 100,
    k: usize = 64,
};

const AttnData = struct { q: A, ring: A, comp: A, topk: A, sink: A, c: AttnCase };

fn attnData(sc: *Scope, c: AttnCase, dt: mlx.mlx_dtype) !AttnData {
    var picks: [512]i32 = undefined;
    for (0..c.k) |i| picks[i] = if (i % 11 == 5) -1 else @intCast((i * 7 + 3) % c.n_comp);
    return .{
        .q = try sc.astype(try randn(sc, &.{ 1, ci(c.heads), ci(c.d) }, .float32, 101, 1.5), dt),
        .ring = try sc.astype(try randn(sc, &.{ ci(c.window), ci(c.d) }, .float32, 102, 1.5), dt),
        .comp = try sc.astype(try randn(sc, &.{ ci(c.n_comp), ci(c.d) }, .float32, 103, 1.5), dt),
        .topk = try sc.ints(picks[0..c.k], &.{ 1, ci(c.k) }),
        .sink = try randn(sc, &.{ 1, ci(c.heads), 1 }, .float32, 104, 1.0),
        .c = c,
    };
}

fn decodeArgs(a: *const AttnData, dt: mlx.mlx_dtype, freqs: ?A) DecodeArgs {
    return .{
        .q = a.q,
        .ring = a.ring,
        .comp = a.comp,
        .topk = a.topk,
        .sink = a.sink,
        .p0 = a.c.p0,
        .window = a.c.window,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(a.c.d))),
        .freqs = freqs orelse sc_mod.none,
        .rd = if (freqs != null) 64 else 0,
        .out_dt = dt,
    };
}

/// The decode heads in f64 from the same f32/bf16 values, no rounding between stages.
fn truthAttn(sc: *Scope, a: *const AttnData, out: []f64) !void {
    const gpa = testing.allocator;
    const c = a.c;
    const q = try hostOf(sc, a.q);
    const ring = try hostOf(sc, a.ring);
    const comp = try hostOf(sc, a.comp);
    const picks = try sc_mod.hostI32(a.topk);
    const sink = try sc_mod.hostF32(a.sink);
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(c.d)));
    const lo = if (c.p0 + 1 > c.window) c.p0 + 1 - c.window else 0;
    const rows = try gpa.alloc([]const f32, c.window + c.k);
    defer gpa.free(rows);
    var n: usize = 0;
    for (lo..c.p0 + 1) |p| {
        rows[n] = ring[(p % c.window) * c.d ..][0..c.d];
        n += 1;
    }
    for (picks[0..c.k]) |pk| if (pk >= 0) {
        rows[n] = comp[@as(usize, @intCast(pk)) * c.d ..][0..c.d];
        n += 1;
    };
    const w = try gpa.alloc(f64, n);
    defer gpa.free(w);
    for (0..c.heads) |h| {
        var mx: f64 = sink[h];
        for (rows[0..n], 0..) |r, i| {
            var s: f64 = 0;
            for (0..c.d) |d| s += @as(f64, q[h * c.d + d]) * r[d];
            w[i] = s * scale;
            mx = @max(mx, w[i]);
        }
        var den: f64 = @exp(@as(f64, sink[h]) - mx);
        for (w[0..n]) |*x| {
            x.* = @exp(x.* - mx);
            den += x.*;
        }
        for (0..c.d) |d| {
            var o: f64 = 0;
            for (rows[0..n], 0..) |r, i| o += w[i] * r[d];
            out[h * c.d + d] = o / den;
        }
    }
}

test "dsv41 decode attention: every split count is no further from the f64 truth than the composed core" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const a = try attnData(&sc, .{}, .float32);
    const truth = try testing.allocator.alloc(f64, a.c.heads * a.c.d);
    defer testing.allocator.free(truth);
    try truthAttn(&sc, &a, truth);
    // the composed core over the window rows in position order and the picked compressed rows
    const lo = a.c.p0 + 1 - a.c.window;
    var slots: [128]i32 = undefined;
    for (lo..a.c.p0 + 1, 0..) |p, i| slots[i] = @intCast(p % a.c.window);
    const keys_w = try sc.take(a.ring, try sc.ints(slots[0..a.c.window], &.{ci(a.c.window)}), 0);
    const band = try sc.broadcast(try sc.keep(mlx.mlx_array_new_bool(true)), &.{ 1, ci(a.c.window) });
    const comp = try hostOf(&sc, try mla_mod.attnCore(&sc, a.sink, a.q, keys_w, band, a.comp, a.topk, 1.0 / @sqrt(@as(f32, 512)), .float32));
    const err_comp = relErr(comp, truth);
    for ([_]usize{ 1, 2, 4, 5 }) |splits| {
        const got = try hostOf(&sc, try attnDecodeSplit(&sc, decodeArgs(&a, .float32, null), splits));
        try expectNoWorse("attn decode vs truth", relErr(got, truth), err_comp);
    }
}

test "dsv41 decode attention: the folded inverse rotation is the rotation of the heads, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]usize{ 1, 4 }) |splits| {
        const a = try attnData(&sc, .{}, dt);
        const plain = try attnDecodeSplit(&sc, decodeArgs(&a, dt, null), splits);
        const want = try qat_mod.rotate(&sc, plain, freqs, try positions(&sc, @intCast(a.c.p0), 1, 1), 64, true);
        const got = try attnDecodeSplit(&sc, decodeArgs(&a, dt, freqs), splits);
        try expectBitEqual("attn unrope", try hostOf(&sc, got), try hostOf(&sc, want));
    };
}

test "dsv41 decode attention: the folded fp8 round trip is the round trip of the heads, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]usize{ 1, 2, 4, 5 }) |splits| {
        const a = try attnData(&sc, .{}, dt);
        var args = decodeArgs(&a, dt, freqs);
        const plain = try attnDecodeSplit(&sc, args, splits);
        const want = try qat_mod.qat(&sc, plain, .fp8_ue8m0, 32);
        args.qat_fp8 = true;
        const got = try attnDecodeSplit(&sc, args, splits);
        try expectBitEqual("attn fp8", try hostOf(&sc, got), try hostOf(&sc, want));
    };
}

test "dsv41 decode attention: a block of rows is the rows of single-row blocks, bit for bit, over a ring with slack" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    const rows = 6;
    const c: AttnCase = .{ .p0 = 300 };
    var a = try attnData(&sc, c, .bfloat16);
    a.q = try sc.astype(try randn(&sc, &.{ rows, ci(c.heads), ci(c.d) }, .float32, 111, 1.5), .bfloat16);
    a.ring = try sc.astype(try randn(&sc, &.{ ci(c.window + 16), ci(c.d) }, .float32, 112, 1.5), .bfloat16);
    var picks: [rows * 64]i32 = undefined;
    for (0..rows) |r| for (0..c.k) |i| {
        picks[r * c.k + i] = if ((i + r) % 11 == 5) -1 else @intCast((i * 7 + r * 5 + 3) % c.n_comp);
    };
    a.topk = try sc.ints(&picks, &.{ rows, ci(c.k) });
    var args = decodeArgs(&a, .bfloat16, freqs);
    const got = try hostOf(&sc, try attnDecode(&sc, args));
    const row = c.heads * c.d;
    for (0..rows) |r| {
        args.q = try sc.slice(a.q, 0, r, r + 1);
        args.topk = try sc.slice(a.topk, 0, r, r + 1);
        args.p0 = c.p0 + r;
        try expectBitEqual("attn rows", got[r * row ..][0..row], try hostOf(&sc, try attnDecode(&sc, args)));
    }
}

test "dsv41 decode attention: heads asked for in groups leave as the transposed heads, one split and several, 1 to 16 rows" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    const og = 8;
    // 64 picks beside the window take one split, 256 take two.
    for ([_]usize{ 64, 256 }) |k| for ([_]usize{ 1, 3, 16 }) |rows| {
        const c: AttnCase = .{ .n_comp = 300, .k = k };
        var a = try attnData(&sc, c, .bfloat16);
        a.q = try sc.astype(try randn(&sc, &.{ ci(rows), ci(c.heads), ci(c.d) }, .float32, 131, 1.5), .bfloat16);
        a.ring = try sc.astype(try randn(&sc, &.{ ci(c.window + 16), ci(c.d) }, .float32, 132, 1.5), .bfloat16);
        const picks = try testing.allocator.alloc(i32, rows * k);
        defer testing.allocator.free(picks);
        for (0..rows) |r| for (0..k) |i| {
            picks[r * k + i] = if ((i + r) % 11 == 5) -1 else @intCast((i * 7 + r * 13 + 3) % c.n_comp);
        };
        a.topk = try sc.ints(picks, &.{ ci(rows), ci(k) });
        var args = decodeArgs(&a, .bfloat16, freqs);
        const plain = try attnDecode(&sc, args);
        const want = try sc.transpose(try sc.reshape(plain, &.{ ci(rows), og, ci(c.heads / og * c.d) }), &.{ 1, 0, 2 });
        var grouped = false;
        args.groups = og;
        args.grouped = &grouped;
        const got = try attnDecode(&sc, args);
        try testing.expect(grouped);
        try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
        // The reshape makes the transposed view a copy in its own order.
        try expectBitEqual("grouped heads", try hostOf(&sc, got), try hostOf(&sc, try sc.reshape(want, &.{-1})));
    };
}

test "dsv41 decode attention: the launch that also splits a stage's mixes gives its own heads and the split kernel's bytes, one split and several, 1 to 16 rows" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    const iters = 20;
    const eps = try hcEps(&sc, 1e-6, 1e-6);
    for ([_]usize{ 64, 256 }) |k| for ([_]usize{ 1, 3, 16 }) |rows| for ([_]usize{ 0, 8 }) |og| {
        const c: AttnCase = .{ .n_comp = 300, .k = k };
        var a = try attnData(&sc, c, .bfloat16);
        a.q = try sc.astype(try randn(&sc, &.{ ci(rows), ci(c.heads), ci(c.d) }, .float32, 141, 1.5), .bfloat16);
        a.ring = try sc.astype(try randn(&sc, &.{ ci(c.window + 16), ci(c.d) }, .float32, 142, 1.5), .bfloat16);
        const picks = try testing.allocator.alloc(i32, rows * k);
        defer testing.allocator.free(picks);
        for (0..rows) |r| for (0..k) |i| {
            picks[r * k + i] = if ((i + r) % 11 == 5) -1 else @intCast((i * 7 + r * 13 + 3) % c.n_comp);
        };
        a.topk = try sc.ints(picks, &.{ ci(rows), ci(k) });
        const za = try randn(&sc, &.{ ci(rows), 24 }, .float32, 143, 2.0);
        var args = decodeArgs(&a, .bfloat16, freqs);
        args.groups = og;
        const want = try attnDecode(&sc, args);
        const want_sp = try hcSplitZ(&sc, za, 4, iters, eps);
        var sp: ?HcSplit = null;
        args.mixes = .{ .z = za, .hc = 4, .iters = iters, .eps = eps };
        args.split = &sp;
        const got = try attnDecode(&sc, args);
        try expectBitEqual("riding heads", try hostOf(&sc, got), try hostOf(&sc, want));
        const s = sp orelse return error.SplitDidNotRide;
        try expectBitEqual("riding pre", try sc_mod.hostF32(s.pre), try sc_mod.hostF32(want_sp.pre));
        try expectBitEqual("riding post", try sc_mod.hostF32(s.post), try sc_mod.hostF32(want_sp.post));
        try expectBitEqual("riding comb", try sc_mod.hostF32(s.comb), try sc_mod.hostF32(want_sp.comb));
    };
}

test "dsv41 decode attention: a verify block's row is its one-row step's bits when the block carries more compressed picks (release shape, two splits)" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    const rows = 6;
    const ratio = 1;
    // Rows at 188 cross from one split to two inside the block; at 200 every row takes two, split where its own picks end.
    for ([_]usize{ 188, 200 }) |p0| {
        const c: AttnCase = .{ .p0 = p0, .n_comp = (p0 + rows) / ratio };
        var a = try attnData(&sc, c, .bfloat16);
        a.q = try sc.astype(try randn(&sc, &.{ rows, ci(c.heads), ci(c.d) }, .float32, 121, 1.5), .bfloat16);
        a.ring = try sc.astype(try randn(&sc, &.{ ci(c.window + 16), ci(c.d) }, .float32, 122, 1.5), .bfloat16);
        // As the indexer hands them over below its cap: every reachable group in ascending order, -1 past the row's own.
        const kw = c.n_comp;
        var picks: [rows * 256]i32 = undefined;
        for (0..rows) |r| for (0..kw) |i| {
            picks[r * kw + i] = if (i < (p0 + r + 1) / ratio) @intCast(i) else -1;
        };
        a.topk = try sc.ints(picks[0 .. rows * kw], &.{ rows, ci(kw) });
        var args = decodeArgs(&a, .bfloat16, freqs);
        args.ratio = ratio;
        const got = try hostOf(&sc, try attnDecode(&sc, args));
        const row = c.heads * c.d;
        for (0..rows) |r| {
            const k = (p0 + r + 1) / ratio;
            args.q = try sc.slice(a.q, 0, r, r + 1);
            args.topk = try sc.slice(try sc.slice(a.topk, 0, r, r + 1), 1, 0, k);
            args.p0 = p0 + r;
            try expectBitEqual("attn verify row", got[r * row ..][0..row], try hostOf(&sc, try attnDecode(&sc, args)));
        }
    }
}

test "dsv41 wide attention: the f16 core gives the f32 chain's heads at the release's span shape" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const L = 256;
    const H = 64;
    const D = 512;
    const window = 128;
    const wp = 127;
    const K = 512;
    const n_comp = 700;
    const q = try sc.astype(try randn(&sc, &.{ L, H, D }, .float32, 111, 1.5), .bfloat16);
    const keys = try sc.astype(try randn(&sc, &.{ wp + L, D }, .float32, 112, 1.5), .bfloat16);
    const comp = try sc.astype(try randn(&sc, &.{ n_comp, D }, .float32, 113, 1.5), .bfloat16);
    const sink = try randn(&sc, &.{ 1, H, 1 }, .float32, 114, 1.0);
    var picks: [L * K]i32 = undefined;
    for (0..L) |l| for (0..K) |i| {
        picks[l * K + i] = if ((l + i) % 9 == 4) -1 else @intCast((i * 3 + l) % n_comp);
    };
    const topk = try sc.ints(&picks, &.{ L, K });
    const scale: f32 = 1.0 / @sqrt(@as(f32, D));
    const qpos = try sc.add(try sc.reshape(try sc.arange(0, L), &.{ L, 1 }), try sc.i(wp));
    const kpos = try sc.reshape(try sc.arange(0, wp + L), &.{ 1, wp + L });
    const band = try sc.op2(mlx.mlx_logical_and, try sc.op2(mlx.mlx_less_equal, kpos, qpos), try sc.op2(mlx.mlx_greater, kpos, try sc.sub(qpos, try sc.i(window))));
    const want = try hostOf(&sc, try mla_mod.attnCore(&sc, sink, q, keys, band, comp, topk, scale, .bfloat16));
    const got = try hostOf(&sc, try attnWide(&sc, sink, q, keys, wp, window, comp, topk, scale, .bfloat16));
    try expectLe("f16 core vs f32 chain", relErrF(got, want), 1.0 / 64.0);
}

fn composedIndexScores(sc: *Scope, q: A, keys: A, w: A, wscale: f32, p0: usize, ratio: usize) !A {
    const L = dim(q, 0);
    const ih = dim(q, 1);
    const nb = dim(keys, 0);
    const weights = try sc.mul(try sc.astype(w, .float32), try sc.f(wscale));
    const dots = try sc.reshape(try sc.matmul(try sc.reshape(q, &.{ ci(L * ih), ci(dim(q, 2)) }), try sc.t2(try sc.astype(keys, .float32))), &.{ ci(L), ci(ih), ci(nb) });
    const s = try sc.sum(try sc.mul(try sc.maximum(dots, try sc.f(0)), try sc.expand(weights, 2)), 1, false);
    var lens: [64]i32 = undefined;
    for (0..L) |l| lens[l] = @intCast((p0 + l + 1) / ratio);
    const seen = try sc.ints(lens[0..L], &.{ ci(L), 1 });
    return sc.where(try sc.lt(try sc.reshape(try sc.arange(0, nb), &.{ 1, ci(nb) }), seen), s, try sc.f(-std.math.inf(f32)));
}

test "dsv41 index scores: the scalar and the matrix kernels are no further from the f64 truth than the composed chain, -inf past the groups seen" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const IH = 64;
    const IHD = 128;
    const nb = 1500;
    const ratio = 4;
    for ([_]struct { L: usize, p0: usize, tile: bool }{ .{ .L = 1, .p0 = 5000, .tile = false }, .{ .L = 40, .p0 = 5000, .tile = true }, .{ .L = 40, .p0 = 5000, .tile = false } }) |c| {
        const q = try sc.astype(try sc.astype(try randn(&sc, &.{ ci(c.L), IH, IHD }, .float32, 121, 1.5), .bfloat16), .float32);
        const keys = try sc.astype(try randn(&sc, &.{ nb, IHD }, .float32, 122, 1.5), .bfloat16);
        const w = try sc.astype(try randn(&sc, &.{ ci(c.L), IH }, .float32, 123, 1.0), .bfloat16);
        const wscale: f32 = 1.0 / @sqrt(@as(f32, IHD)) / @sqrt(@as(f32, IH));
        const got = try hostOf(&sc, if (c.tile) try indexScoresTile(&sc, q, keys, w, wscale, c.p0, ratio, 0) else try indexScores(&sc, q, keys, w, wscale, c.p0, ratio));
        const comp = try hostOf(&sc, try composedIndexScores(&sc, q, keys, w, wscale, c.p0, ratio));
        const qh = try sc_mod.hostF32(q);
        const kh = try hostOf(&sc, keys);
        const wh = try hostOf(&sc, w);
        const truth = try testing.allocator.alloc(f64, c.L * nb);
        defer testing.allocator.free(truth);
        var gv: std.ArrayList(f32) = .empty;
        defer gv.deinit(testing.allocator);
        var cv: std.ArrayList(f32) = .empty;
        defer cv.deinit(testing.allocator);
        var tv: std.ArrayList(f64) = .empty;
        defer tv.deinit(testing.allocator);
        for (0..c.L) |l| for (0..nb) |n| {
            const seen = (c.p0 + l + 1) / ratio;
            const i = l * nb + n;
            if (n >= seen) {
                try testing.expect(std.math.isNegativeInf(got[i]) and std.math.isNegativeInf(comp[i]));
                continue;
            }
            var s: f64 = 0;
            for (0..IH) |h| {
                var d: f64 = 0;
                for (0..IHD) |j| d += @as(f64, qh[(l * IH + h) * IHD + j]) * kh[n * IHD + j];
                s += @as(f64, wh[l * IH + h]) * wscale * @max(d, 0);
            }
            try gv.append(testing.allocator, got[i]);
            try cv.append(testing.allocator, comp[i]);
            try tv.append(testing.allocator, s);
        };
        try expectNoWorse("index scores vs truth", relErr(gv.items, tv.items), relErr(cv.items, tv.items));
    }
}

test "dsv41 index scores: key slices scored at their offset are the whole list's columns bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const IH = 32;
    const IHD = 128;
    const L = 40;
    const nb = 2000;
    const ratio = 2;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        const q = try sc.astype(try randn(&sc, &.{ L, IH, IHD }, .float32, 141, 1.5), dt);
        const keys = try sc.astype(try randn(&sc, &.{ nb, IHD }, .float32, 142, 1.5), dt);
        const w = try sc.astype(try randn(&sc, &.{ L, IH }, .float32, 143, 1.0), .bfloat16);
        const wscale: f32 = 1.0 / @sqrt(@as(f32, IHD)) / @sqrt(@as(f32, IH));
        const p0 = 1700;
        const whole = try hostOf(&sc, try indexScoresTile(&sc, q, keys, w, wscale, p0, ratio, 0));
        var t0: usize = 0;
        while (t0 < nb) : (t0 += 640) {
            const t1 = @min(nb, t0 + 640);
            const part = try hostOf(&sc, try indexScoresTile(&sc, q, try sc.slice(keys, 0, t0, t1), w, wscale, p0, ratio, t0));
            for (0..L) |l| for (t0..t1) |n| {
                try testing.expectEqual(@as(u32, @bitCast(whole[l * nb + n])), @as(u32, @bitCast(part[l * (t1 - t0) + n - t0])));
            };
        }
    }
}

test "dsv41 index scores: IH=32 IHD=128 bf16 tile NAX kernel matches f64 truth across non-aligned rows, causal boundary, and key0 offset" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const IH = 32;
    const IHD = 128;
    const nb = 1024;
    const ratio = 2;
    for ([_]struct { L: usize, p0: usize }{ .{ .L = 25, .p0 = 1500 }, .{ .L = 64, .p0 = 1600 } }) |c| {
        const q = try sc.astype(try sc.astype(try randn(&sc, &.{ ci(c.L), IH, IHD }, .float32, 151 + c.L, 1.5), .bfloat16), .float32);
        const keys = try sc.astype(try randn(&sc, &.{ nb, IHD }, .float32, 152 + c.L, 1.5), .bfloat16);
        const w = try sc.astype(try randn(&sc, &.{ ci(c.L), IH }, .float32, 153 + c.L, 1.0), .bfloat16);
        const wscale: f32 = 1.0 / @sqrt(@as(f32, IHD)) / @sqrt(@as(f32, IH));
        const got = try hostOf(&sc, try indexScoresTile(&sc, q, keys, w, wscale, c.p0, ratio, 0));
        const comp = try hostOf(&sc, try composedIndexScores(&sc, q, keys, w, wscale, c.p0, ratio));
        const qh = try sc_mod.hostF32(q);
        const kh = try hostOf(&sc, keys);
        const wh = try hostOf(&sc, w);
        var gv: std.ArrayList(f32) = .empty;
        defer gv.deinit(testing.allocator);
        var cv: std.ArrayList(f32) = .empty;
        defer cv.deinit(testing.allocator);
        var tv: std.ArrayList(f64) = .empty;
        defer tv.deinit(testing.allocator);
        for (0..c.L) |l| for (0..nb) |n| {
            const seen = (c.p0 + l + 1) / ratio;
            const i = l * nb + n;
            if (n >= seen) {
                try testing.expect(std.math.isNegativeInf(got[i]) and std.math.isNegativeInf(comp[i]));
                continue;
            }
            var s: f64 = 0;
            for (0..IH) |h| {
                var d: f64 = 0;
                for (0..IHD) |j| d += @as(f64, qh[(l * IH + h) * IHD + j]) * kh[n * IHD + j];
                s += @as(f64, wh[l * IH + h]) * wscale * @max(d, 0);
            }
            try gv.append(testing.allocator, got[i]);
            try cv.append(testing.allocator, comp[i]);
            try tv.append(testing.allocator, s);
        };
        try expectNoWorse("index tile nax vs truth", relErr(gv.items, tv.items), relErr(cv.items, tv.items));
    }
}

test "dsv41 index scores: the scalar kernel over packed keys gives the unpacked keys' scores bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const ratio = 1;
    // A few keys, one scale byte a key: arrays MLX passes in the constant address space.
    for ([_]struct { ih: usize, ihd: usize }{ .{ .ih = 32, .ihd = 128 }, .{ .ih = 8, .ihd = 32 } }) |g| for ([_]usize{ 4, 1537 }) |nb| for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]usize{ 1, 2, 3, 4, 5, 8, 16 }) |L| {
        const x = try qat_mod.qat(&sc, try sc.astype(try randn(&sc, &.{ ci(nb), ci(g.ihd) }, .float32, 151, 2.0), dt), .fp4_ue8m0, 32);
        const packed_keys = try qat_mod.packFp4(&sc, x, .fp4_ue8m0, 32);
        const keys = try qat_mod.unpackFp4(&sc, packed_keys, .fp4_ue8m0, 32, dt);
        const q = try sc.astype(try sc.astype(try randn(&sc, &.{ ci(L), ci(g.ih), ci(g.ihd) }, .float32, 152, 1.5), .bfloat16), .float32);
        const w = try sc.astype(try randn(&sc, &.{ ci(L), ci(g.ih) }, .float32, 153, 1.0), .bfloat16);
        const wscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(g.ihd))) / @sqrt(@as(f32, @floatFromInt(g.ih)));
        const p0 = nb - 1;
        const want = try hostOf(&sc, try indexScores(&sc, q, keys, w, wscale, p0, ratio));
        const got = try hostOf(&sc, try indexScoresPacked(&sc, q, packed_keys.codes, packed_keys.scales, w, wscale, p0, ratio, .fp4_ue8m0, 32));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
    };
}

test "dsv41 index scores: the integer matrix kernel gives the packed scalar kernel's scores bit for bit" {
    try mlx.requireGpu();
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !indexNaxFits(.fp4_ue8m0, 32, 32, 128)) return error.SkipZigTest;
    // key_cycle 7 keeps every key on the matrix path (spreads <= 6, q <= 3), 12 mixes in keys the scalar loop must take,
    // and a q without an FP4 grid or one 15 binades wide sends its row to the scalar loop whole.
    for ([_]usize{ 1, 4, 6, 16 }) |rows| for ([_]usize{ 1, 2 }) |ratio| for ([_]usize{ 7, 12 }) |key_cycle| {
        try testing.expect(try indexNaxTrial(testing.allocator, mlx.gpuStream(), .{ .rows = rows, .nb = 1537, .ratio = ratio, .key_cycle = key_cycle, .q_cycle = 4, .extreme_every = 13 }));
    };
    for ([_]usize{ 1, 33, 4, 100 }) |nb| try testing.expect(try indexNaxTrial(testing.allocator, mlx.gpuStream(), .{ .rows = 3, .nb = nb, .ratio = 1, .key_cycle = 10, .q_cycle = 4 }));
    try testing.expect(try indexNaxTrial(testing.allocator, mlx.gpuStream(), .{ .rows = 4, .nb = 1537, .ratio = 1, .key_cycle = 12, .q_cycle = 0 }));
    try testing.expect(try indexNaxTrial(testing.allocator, mlx.gpuStream(), .{ .rows = 4, .nb = 1537, .ratio = 2, .key_cycle = 12, .q_cycle = 4, .wide_row = true }));
}

test "dsv41 index scores: the integer matrix kernel gives the bits the scalar kernel gave on scans saved from a long-context decode (DSV41_INDEX_SCANS)" {
    try mlx.requireGpu();
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !indexNaxFits(.fp4_ue8m0, 32, 32, 128)) return error.SkipZigTest;
    const dir = std.mem.span(std.c.getenv("DSV41_INDEX_SCANS") orelse return error.SkipZigTest);
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    for ([_]u8{ 2, 8, 14, 20 }) |layer| for ([_]usize{ 4096, 32768, 131072, 262144, 524288 }) |pos| {
        const path = try std.fmt.allocPrint(testing.allocator, "{s}/L{d}-pos{d}.safetensors", .{ dir, layer, pos });
        defer testing.allocator.free(path);
        const cpu = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu);
        var loaded = try safetensors.loadFile(testing.allocator, testing.io, path, cpu);
        defer loaded.deinit();
        var got: [7]A = undefined;
        for (&got, [_][]const u8{ "scores", "q", "w", "codes", "scales", "meta", "wscale" }) |*g, key| {
            const arr = loaded.take(key) orelse return error.TestExpectedEqual;
            g.* = try sc.keep(arr);
        }
        const meta = try sc_mod.hostI32(got[5]);
        const q = try sc.astype(got[1], .float32);
        const w = try sc.astype(got[2], .bfloat16);
        const codes = try sc.astype(got[3], .uint8);
        const scales = try sc.astype(got[4], .uint8);
        const wscale = (try sc_mod.hostF32(try sc.astype(got[6], .float32)))[0];
        const p0: usize = @intCast(meta[0]);
        const ratio: usize = @intCast(meta[1]);
        const live = try sc_mod.hostF32(try sc.astype(got[0], .float32));
        const scalar = try sc_mod.hostF32(try indexScoresPacked(&sc, q, codes, scales, w, wscale, p0, ratio, .fp4_ue8m0, 32));
        const matrix = try sc_mod.hostF32(try indexScoresPackedNax(&sc, q, codes, scales, w, wscale, p0, ratio, .fp4_ue8m0, 32));
        try testing.expect(bitsEqual(live, scalar));
        try testing.expect(bitsEqual(live, matrix));
    };
}

const HcData = struct { x: A, y: A, cpre: A, w: A, hw: HcWeights, prev: HcSplit, eps: A, L: usize, hc: usize, d: usize };

fn hcData(sc: *Scope, L: usize, dt: mlx.mlx_dtype) !HcData {
    const hc = 4;
    const D = 5120;
    // A load runs this probe; a GPU that caps the register-heavy kernels' threadgroups below 1024 needs it here too.
    try probeHc(sc.a, sc.s, hc, D, 20);
    const mix = (2 + hc) * hc;
    const f32t = mlx.mlx_dtype.float32;
    const l: c_int = ci(L);
    const cpre = try sc.op1(mlx.mlx_abs, try randn(sc, &.{ l, hc }, f32t, 133, 0.6));
    return .{
        .x = try sc.astype(try randn(sc, &.{ l, hc, D }, f32t, 131, 1.5), dt),
        .y = try sc.astype(try randn(sc, &.{ l, D }, f32t, 132, 1.0), dt),
        .cpre = cpre,
        .w = try sc.astype(try sc.add(try randn(sc, &.{D}, f32t, 134, 0.2), try sc.f(1.0)), dt),
        .hw = .{ .fn_w = try randn(sc, &.{ mix, hc * D }, f32t, 135, 0.02), .scale = try f32Const(sc, &.{ 0.3, 0.5, 0.7 }), .base = try randn(sc, &.{mix}, f32t, 136, 0.5) },
        .prev = .{ .pre = cpre, .post = try randn(sc, &.{ l, hc }, f32t, 137, 0.7), .comb = try randn(sc, &.{ l, hc, hc }, f32t, 138, 0.5) },
        .eps = try hcEps(sc, 1e-6, 1e-6),
        .L = L,
        .hc = hc,
        .d = D,
    };
}

/// `hcMixes`' projection and `rms(hcCollapse)` as the op chains of `dsv41_model.zig`.
fn composedHc(sc: *Scope, d: *const HcData, x: A) !struct { z: A, h: A } {
    const flat = try sc.reshape(try sc.astype(x, .float32), &.{ ci(d.L), ci(d.hc * d.d) });
    const rs = try sc.op1(mlx.mlx_rsqrt, try sc.add(try sc.mean(try sc.op1(mlx.mlx_square, flat), -1, true), try sc.f(1e-6)));
    const mixes = try sc.mul(try sc.matmul(flat, try sc.t2(d.hw.fn_w)), rs);
    const s0 = try sc.slice(d.hw.scale, 0, 0, 1);
    const s1 = try sc.slice(d.hw.scale, 0, 1, 2);
    const s2 = try sc.slice(d.hw.scale, 0, 2, 3);
    const z = try sc.concat(&.{
        try sc.add(try sc.mul(try sc.slice(mixes, 1, 0, 4), s0), try sc.slice(d.hw.base, 0, 0, 4)),
        try sc.add(try sc.mul(try sc.slice(mixes, 1, 4, 8), s1), try sc.slice(d.hw.base, 0, 4, 8)),
        try sc.add(try sc.mul(try sc.slice(mixes, 1, 8, 24), s2), try sc.slice(d.hw.base, 0, 8, 24)),
    }, 1);
    return .{ .z = z, .h = try sc.rms(try w_mod.hcCollapse(sc, x, d.cpre), d.w, 1e-6) };
}

/// The same in f64 for row 0: z and h of the stream `x`.
fn truthHc(sc: *Scope, d: *const HcData, x: A, z: []f64, h: []f64) !void {
    const xh = try hostOf(sc, x);
    const fnw = try sc_mod.hostF32(d.hw.fn_w);
    const scale = try sc_mod.hostF32(d.hw.scale);
    const base = try sc_mod.hostF32(d.hw.base);
    const cpre = try sc_mod.hostF32(d.cpre);
    const w = try hostOf(sc, d.w);
    const N = d.hc * d.d;
    var ss: f64 = 0;
    for (xh[0..N]) |v| ss += @as(f64, v) * v;
    const rs = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(N)) + 1e-6);
    for (0..z.len) |m| {
        var a: f64 = 0;
        for (0..N) |k| a += @as(f64, xh[k]) * fnw[m * N + k];
        z[m] = a * rs * scale[if (m < 4) 0 else if (m < 8) 1 else 2] + base[m];
    }
    var hs: f64 = 0;
    for (0..d.d) |c| {
        var v: f64 = 0;
        for (0..d.hc) |j| v += @as(f64, cpre[j]) * xh[j * d.d + c];
        h[c] = v;
        hs += v * v;
    }
    const inv = 1.0 / @sqrt(hs / @as(f64, @floatFromInt(d.d)) + 1e-6);
    for (h, 0..) |*v, c| v.* = v.* * inv * w[c];
}

test "dsv41 hc stage: the mixes and the normed collapse are no further from the f64 truth than the chain, the expanded stream too" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const d = try hcData(&sc, 1, .float32);
    const z_truth = try testing.allocator.alloc(f64, 24);
    defer testing.allocator.free(z_truth);
    const h_truth = try testing.allocator.alloc(f64, d.d);
    defer testing.allocator.free(h_truth);
    const ref = try composedHc(&sc, &d, d.x);
    try truthHc(&sc, &d, d.x, z_truth, h_truth);
    const st = try hcStage(&sc, d.x, null, d.cpre, d.w, d.hw, d.eps);
    try expectNoWorse("stage z", relErr(try hostOf(&sc, st.z), z_truth), relErr(try hostOf(&sc, ref.z), z_truth));
    try expectNoWorse("stage h", relErr(try hostOf(&sc, st.h), h_truth), relErr(try hostOf(&sc, ref.h), h_truth));
    // the expanded stream: the chain's `hcExpand`, then the same two outputs of its mixes
    const x1_ref = try w_mod.hcExpandOps(&sc, d.x, d.y, d.prev.post, d.prev.comb);
    const sx = try hcStage(&sc, d.x, .{ .y = d.y, .prev = .{ .split = d.prev } }, d.cpre, d.w, d.hw, d.eps);
    const xh = try hostOf(&sc, d.x);
    const yh = try hostOf(&sc, d.y);
    const ph = try sc_mod.hostF32(d.prev.post);
    const ch = try sc_mod.hostF32(d.prev.comb);
    const x1_truth = try testing.allocator.alloc(f64, d.hc * d.d);
    defer testing.allocator.free(x1_truth);
    for (0..d.hc) |i| for (0..d.d) |c| {
        var acc: f64 = @as(f64, ph[i]) * yh[c];
        for (0..d.hc) |j| acc += @as(f64, ch[j * d.hc + i]) * xh[j * d.d + c];
        x1_truth[i * d.d + c] = acc;
    };
    try expectNoWorse("expanded stream", relErr(try hostOf(&sc, sx.x1), x1_truth), relErr(try hostOf(&sc, x1_ref), x1_truth));
    const ref1 = try composedHc(&sc, &d, x1_ref);
    try truthHc(&sc, &d, sx.x1, z_truth, h_truth);
    try expectNoWorse("expand stage z", relErr(try hostOf(&sc, sx.z), z_truth), relErr(try hostOf(&sc, ref1.z), z_truth));
    try expectNoWorse("expand stage h", relErr(try hostOf(&sc, sx.h), h_truth), relErr(try hostOf(&sc, ref1.h), h_truth));
}

test "dsv41 hc stage: a stage that splits its previous mixes gives the split kernel's and the array stage's bytes" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const iters = 20;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]usize{ 1, 3, 16 }) |L| {
        const d = try hcData(&sc, L, dt);
        const za = try randn(&sc, &.{ ci(L), 24 }, .float32, 161, 2.0);
        const sp = try hcSplitZ(&sc, za, d.hc, iters, d.eps);
        const want = try hcStage(&sc, d.x, .{ .y = d.y, .prev = .{ .split = sp } }, sc_mod.none, d.w, d.hw, d.eps);
        const got = try hcStage(&sc, d.x, .{ .y = d.y, .prev = .{ .z = .{ .z = za, .iters = iters } } }, sc_mod.none, d.w, d.hw, d.eps);
        try expectBitEqual("stage z h", try hostOf(&sc, got.h), try hostOf(&sc, want.h));
        try expectBitEqual("stage z mixes", try sc_mod.hostF32(got.z), try sc_mod.hostF32(want.z));
        try expectBitEqual("stage z x1", try hostOf(&sc, got.x1), try hostOf(&sc, want.x1));
    };
}

test "dsv41 hc split: the lane-per-element split gives the thread-per-row split of the mixes" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const mixes = try randn(&sc, &.{ 37, 24 }, .float32, 141, 3.0);
    const scale = try f32Const(&sc, &.{ 0.3, 0.8, 1.1 });
    const base = try randn(&sc, &.{24}, .float32, 142, 1.0);
    const want = try qat_mod.hcSplitOps(&sc, mixes, scale, base, 20, 1e-6);
    const z = try sc.concat(&.{
        try sc.add(try sc.mul(try sc.slice(mixes, 1, 0, 4), try sc.slice(scale, 0, 0, 1)), try sc.slice(base, 0, 0, 4)),
        try sc.add(try sc.mul(try sc.slice(mixes, 1, 4, 8), try sc.slice(scale, 0, 1, 2)), try sc.slice(base, 0, 4, 8)),
        try sc.add(try sc.mul(try sc.slice(mixes, 1, 8, 24), try sc.slice(scale, 0, 2, 3)), try sc.slice(base, 0, 8, 24)),
    }, 1);
    const got = try hcSplitZ(&sc, z, 4, 20, try hcEps(&sc, 1e-6, 1e-6));
    inline for (.{ "pre", "post", "comb" }) |f| {
        const a = try sc_mod.hostF32(@field(got, f));
        const b = try sc_mod.hostF32(@field(want, f));
        for (a, b) |x, y| try testing.expectApproxEqAbs(x, y, 2e-6);
    }
}

test "dsv41 hc wide: the mix and norm kernels give the decode stage's mixes, split and normed collapse, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        const d = try hcData(&sc, 9, dt);
        const st = try hcStage(&sc, d.x, null, d.cpre, d.w, d.hw, d.eps);
        const sp = try hcSplitZ(&sc, st.z, 4, 20, d.eps);
        const z = try hcMix(&sc, d.x, d.hw, d.eps);
        const wide = try hcNorm(&sc, z, d.x, d.cpre, d.w, 20, d.eps);
        try expectBitEqual("hc mix z", try sc_mod.hostF32(z), try sc_mod.hostF32(st.z));
        try expectBitEqual("hc norm h", try hostOf(&sc, wide.h), try hostOf(&sc, st.h));
        try expectBitEqual("hc norm pre", try sc_mod.hostF32(wide.sp.pre), try sc_mod.hostF32(sp.pre));
        try expectBitEqual("hc norm post", try sc_mod.hostF32(wide.sp.post), try sc_mod.hostF32(sp.post));
        try expectBitEqual("hc norm comb", try sc_mod.hostF32(wide.sp.comb), try sc_mod.hostF32(sp.comb));
    }
}

test "dsv41 hc mix on the matrix units: every mix within 2e-6 of the peak of the f64 truth, and a row's bytes are the same wherever it sits in a block" {
    try mlx.requireGpu();
    if (!hcMixNaxFits(4, 5120, 24)) return error.SkipZigTest;
    const N = 4 * 5120;
    {
        const L = 40;
        var sc = Scope.plain(testing.allocator, mlx.gpuStream());
        defer sc.deinit();
        const d = try hcData(&sc, L, .bfloat16);
        const got = try sc_mod.hostF32(try hcMixNax(&sc, d.x, d.hw, d.eps));
        const xs = try sc_mod.hostF32(try sc.astype(try sc.reshape(d.x, &.{ L, N }), .float32));
        const fw = try sc_mod.hostF32(d.hw.fn_w);
        const base = try sc_mod.hostF32(d.hw.base);
        const scales = [_]f64{ 0.3, 0.5, 0.7 };
        var worst: f64 = 0;
        var peak: f64 = 0;
        for (0..L) |r| {
            var ss: f64 = 0;
            for (xs[r * N ..][0..N]) |v| ss += @as(f64, v) * v;
            const rs = 1.0 / @sqrt(ss / @as(f64, N) + 1e-6);
            for (0..24) |j| {
                var dot: f64 = 0;
                for (xs[r * N ..][0..N], fw[j * N ..][0..N]) |v, f| dot += @as(f64, v) * f;
                const want = dot * rs * scales[if (j < 4) 0 else if (j < 8) 1 else 2] + base[j];
                worst = @max(worst, @abs(@as(f64, got[r * 24 + j]) - want));
                peak = @max(peak, @abs(want));
            }
        }
        try testing.expect(worst <= 2e-6 * peak);
    }
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const d = try hcData(&sc, 64, .bfloat16);
    const whole = try sc_mod.hostF32(try hcMixNax(&sc, d.x, d.hw, d.eps));
    const part = try sc_mod.hostF32(try hcMixNax(&sc, try sc.slice(d.x, 0, 5, 42), d.hw, d.eps));
    try expectBitEqual("hc mix nax rows 5..42", part, whole[5 * 24 .. 42 * 24]);
}

test "dsv41 hc mix NAX trial: the release shape passes it, a zero bar and a stream the kernel does not serve decline it" {
    try mlx.requireGpu();
    if (!hcMixNaxFits(4, 5120, 24)) return error.SkipZigTest;
    try testing.expect(try arm_trial.run(mlx.gpuStream(), hcMixNaxTrial, .{ testing.allocator, mlx.gpuStream(), 4, 5120, hc_mix_nax_bar }));
    try testing.expect(!try arm_trial.run(mlx.gpuStream(), hcMixNaxTrial, .{ testing.allocator, mlx.gpuStream(), 4, 5120, 0 }));
    // 4 x 40 is no multiple of the k split, and 9 copies make more mixes than a tile holds
    try testing.expect(!hcMixNaxFits(4, 40, 24));
    try testing.expect(!hcMixNaxFits(9, 5120, 99));
    try testing.expect(!try arm_trial.run(mlx.gpuStream(), hcMixNaxTrial, .{ testing.allocator, mlx.gpuStream(), 4, 40, hc_mix_nax_bar }));
}

test "dsv41 hcStageFast: matches hcStage + hcSplitZ across L=1,6,10 (including routeSplitSlots ride) and is width-exact" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const d = try hcData(&sc, 10, .bfloat16);
    try testing.expect(hcStageFastFits(d.x, d.hw));
    const ref_st = try hcStage(&sc, d.x, null, d.cpre, d.w, d.hw, d.eps);
    const ref_sp = try hcSplitZ(&sc, ref_st.z, 4, 20, d.eps);
    const fast_all = try hcStageFast(&sc, d.x, d.cpre, d.w, d.hw, d.eps);
    const fast_sp = try hcSplitZ(&sc, fast_all.z, 4, 20, d.eps);
    try expectLe("hcStageFast h", relErrF(try hostOf(&sc, fast_all.h), try hostOf(&sc, ref_st.h)), 1e-2);
    try expectLe("hcStageFast pre", relErrF(try sc_mod.hostF32(fast_sp.pre), try sc_mod.hostF32(ref_sp.pre)), 1e-5);
    try expectLe("hcStageFast post", relErrF(try sc_mod.hostF32(fast_sp.post), try sc_mod.hostF32(ref_sp.post)), 1e-5);
    try expectLe("hcStageFast comb", relErrF(try sc_mod.hostF32(fast_sp.comb), try sc_mod.hostF32(ref_sp.comb)), 1e-5);
    // Width-exactness: L=1 and L=6 rows must be bit-identical to L=10 slices.
    const h10 = try hostOf(&sc, fast_all.h);
    const p10 = try sc_mod.hostF32(fast_sp.comb);
    for ([_]usize{ 1, 6 }) |L| {
        const sub = try hcStageFast(&sc, try sc.slice(d.x, 0, 0, L), try sc.slice(d.cpre, 0, 0, L), d.w, d.hw, d.eps);
        const sub_sp = try hcSplitZ(&sc, sub.z, 4, 20, d.eps);
        try expectBitEqual("hcStageFast h width", try hostOf(&sc, sub.h), h10[0 .. L * d.d]);
        try expectBitEqual("hcStageFast comb width", try sc_mod.hostF32(sub_sp.comb), p10[0 .. L * 16]);
    }
    // Riding inside routeSplitSlots with z_part [10, 125].
    const logits = try randn(&sc, &.{ 10, 384 }, .float32, 191, 1.0);
    const bias = try randn(&sc, &.{ 1, 384 }, .float32, 192, 0.2);
    var map_h: [384]i32 = undefined;
    for (&map_h, 0..) |*v, i| v.* = @intCast(i);
    const map = try sc.ints(&map_h, &.{384});
    const rs = try routeSplitSlots(&sc, logits, bias, 6, true, 1.0, fast_all.z, 4, 20, d.eps, map);
    try expectBitEqual("hcStageFast ride pre", try sc_mod.hostF32(rs.split.pre), try sc_mod.hostF32(fast_sp.pre));
    try expectBitEqual("hcStageFast ride post", try sc_mod.hostF32(rs.split.post), try sc_mod.hostF32(fast_sp.post));
    try expectBitEqual("hcStageFast ride comb", try sc_mod.hostF32(rs.split.comb), try sc_mod.hostF32(fast_sp.comb));
}

test "dsv41 hc expand: the kernel gives the op chain's stream, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    try probeHc(sc.a, sc.s, 4, 5120, 20);
    // The kernel reproduces a TF32-class matmul; where the GPU's is true f32 (relative error under 1e-5 of a stream
    // element) the load keeps the chain and there is nothing to compare.
    const tf32_class = blk: {
        const x = try sc.astype(try randn(&sc, &.{ 1, 4, 64 }, .float32, 185, 1.5), .float32);
        const comb = try randn(&sc, &.{ 1, 4, 4 }, .float32, 186, 0.5);
        const got = try hostOf(&sc, try w_mod.hcExpandOps(&sc, x, try sc.zeros(&.{ 1, 64 }, .float32), try sc.zeros(&.{ 1, 4 }, .float32), comb));
        const xs = try hostOf(&sc, x);
        const cs = try hostOf(&sc, comb);
        var worst: f64 = 0;
        for (0..4) |k| for (0..64) |c| {
            var t: f64 = 0;
            for (0..4) |j| t += @as(f64, cs[j * 4 + k]) * xs[j * 64 + c];
            worst = @max(worst, @abs(got[k * 64 + c] - t) / @max(@abs(t), 1e-3));
        };
        break :blk worst > 1e-5;
    };
    if (!tf32_class) return;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]c_int{ 5120, 4096, 1000, 40 }) |D| for ([_]c_int{ 1, 3, 16, 17, 33, 100, 1000, 2048, 4096 }) |L| {
        var cs = Scope.plain(testing.allocator, mlx.gpuStream());
        defer cs.deinit();
        const x = try cs.astype(try randn(&cs, &.{ L, 4, D }, .float32, 181, 1.5), dt);
        const y = try cs.astype(try randn(&cs, &.{ L, D }, .float32, 182, 1.0), dt);
        const post = try randn(&cs, &.{ L, 4 }, .float32, 183, 0.7);
        const comb = try randn(&cs, &.{ L, 4, 4 }, .float32, 184, 0.5);
        const want = try hostOf(&cs, try w_mod.hcExpandOps(&cs, x, y, post, comb));
        const got = try hostOf(&cs, try hcExpandFused(&cs, x, y, post, comb));
        try expectBitEqual("hc expand", got, want);
    };
    try testing.expect(hc_expand_tf32);
}

test "dsv41 engram: the gate kernel writes the op chain's stream, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    var cfg = Config{};
    cfg.hc_mult = 4;
    cfg.eps = 1e-6;
    for ([_]struct { d: u32, L: usize }{ .{ .d = 5120, .L = 1 }, .{ .d = 5120, .L = 5 }, .{ .d = 1000, .L = 2 }, .{ .d = 128, .L = 3 }, .{ .d = 40, .L = 2 } }) |c| {
        cfg.dim = c.d;
        for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
            const d: c_int = @intCast(c.d);
            const l: c_int = ci(c.L);
            const x = try sc.astype(try randn(&sc, &.{ l, 4, d }, .float32, 151, 1.5), dt);
            const kv = try sc.astype(try randn(&sc, &.{ l, 5 * d }, .float32, 152, 1.0), dt);
            const qk = try randn(&sc, &.{ 4, d }, .float32, 153, 0.8);
            const want = try moe_mod.engramGateOps(&sc, &cfg, qk, x, kv);
            const got = try engramGate(&sc, x, kv, qk, 1e-6);
            try expectBitEqual("engram gate", try hostOf(&sc, got), try hostOf(&sc, want));
        }
    }
}

test "dsv41 engram: the gate kernel writes the op chain's stream at prefill widths, on MLX and on the engine" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    var cfg = Config{};
    cfg.hc_mult = 4;
    cfg.eps = 1e-6;
    cfg.dim = 5120;
    var prng = std.Random.DefaultPrng.init(0x3e6a);
    const r = prng.random();
    const big = try testing.allocator.alloc(f32, 2048 * 5 * 5120);
    defer testing.allocator.free(big);
    for (big) |*v| v.* = r.floatNorm(f32) * 1.2;
    for ([_]bool{ false, true }) |own| for ([_]usize{ 17, 2048 }) |n| {
        const s = if (own) mlx.engine.stream() else mlx.gpuStream();
        const scope = mlx.engine.enter(s);
        defer scope.end();
        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();
        const l: c_int = @intCast(n);
        const x = try sc.astype(try sc.floats(big[0 .. n * 4 * 5120], &.{ l, 4, 5120 }), .bfloat16);
        const kv = try sc.astype(try sc.floats(big[big.len - n * 5 * 5120 ..], &.{ l, 5 * 5120 }), .bfloat16);
        const qk = try sc.floats(big[n * 4 * 5120 ..][0 .. 4 * 5120], &.{ 4, 5120 });
        const want = try moe_mod.engramGateOps(&sc, &cfg, qk, x, kv);
        const got = try engramGate(&sc, x, kv, qk, 1e-6);
        try testing.expectEqual(own, mlx.engine.isOurs(got));
        try expectBitEqual("engram gate", try hostOf(&sc, got), try hostOf(&sc, want));
    };
}

test "dsv41 draft: a Markov step's kernel gives the op chain's pick, and its scores and confidence to f32 rounding" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    for ([_]struct { v: c_int, r: c_int, d: c_int, b: usize }{ .{ .v = 1000, .r = 16, .d = 24, .b = 3 }, .{ .v = 4096, .r = 256, .d = 300, .b = 5 }, .{ .v = 300, .r = 8, .d = 5, .b = 2 } }) |c| {
        for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
            const logits = try randn(&sc, &.{ ci(c.b), c.v }, .float32, 161, 2.0);
            const head = try sc.astype(try randn(&sc, &.{ c.v, c.r }, .float32, 162, 0.5), dt);
            const embed = try sc.astype(try randn(&sc, &.{ c.v, c.r }, .float32, 163, 0.5), dt);
            const hout = try sc.astype(try randn(&sc, &.{ ci(c.b), c.d }, .float32, 164, 1.0), dt);
            const cw = try randn(&sc, &.{ 1, c.d + c.r }, .float32, 165, 0.3);
            var prev: i32 = 7;
            for (0..c.b) |k| {
                const at = try sc.ints(&.{prev}, &.{1});
                const got = try markovStep(&sc, logits, head, embed, at, hout, cw, k);
                const me = try sc.astype(try sc.take(embed, at, 0), .float32);
                const want_row = try sc.add(try sc.slice(logits, 0, k, k + 1), try sc.matmul(me, try sc.t2(try sc.astype(head, .float32))));
                const want_conf = try sc.matmul(try sc.concat(&.{ try sc.slice(try sc.astype(hout, .float32), 0, k, k + 1), me }, -1), try sc.t2(cw));
                const row = try sc_mod.hostF32(got.row);
                var first: usize = 0;
                for (row, try sc_mod.hostF32(want_row), 0..) |g, w, i| {
                    try testing.expectApproxEqAbs(w, g, 1e-4 * @max(1, @abs(w)));
                    if (g > row[first]) first = i;
                }
                try testing.expectEqual(@as(usize, @intCast(c.v)), row.len);
                const pick = (try sc_mod.hostI32(got.pick))[0];
                try testing.expectEqual(@as(i32, @intCast(first)), pick);
                const want_c = (try sc_mod.hostF32(want_conf))[0];
                try testing.expectApproxEqAbs(want_c, (try sc_mod.hostF32(got.conf))[0], 1e-4 * @max(1, @abs(want_c)));
                prev = pick;
            }
        }
    }
    // Equal scores go to the lower id, in one threadgroup and across two.
    const v: c_int = 1000;
    const zeros = try sc.zeros(&.{ v, 8 }, .bfloat16);
    var flat: [1000]f32 = @splat(0);
    const at = try sc.ints(&.{0}, &.{1});
    const cw = try sc.zeros(&.{ 1, 12 }, .float32);
    const hout = try sc.zeros(&.{ 1, 4 }, .bfloat16);
    try testing.expectEqual(@as(i32, 0), (try sc_mod.hostI32((try markovStep(&sc, try sc.floats(&flat, &.{ 1, v }), zeros, zeros, at, hout, cw, 0)).pick))[0]);
    flat[700] = 1;
    flat[300] = 1;
    flat[301] = 1;
    try testing.expectEqual(@as(i32, 300), (try sc_mod.hostI32((try markovStep(&sc, try sc.floats(&flat, &.{ 1, v }), zeros, zeros, at, hout, cw, 0)).pick))[0]);
    const no_row = try markovStepWith(&sc, try sc.floats(&flat, &.{ 1, v }), zeros, zeros, at, hout, cw, 0, false);
    try testing.expectEqual(@as(i32, 300), (try sc_mod.hostI32(no_row.pick))[0]);
    try testing.expectEqual(@as(c_int, 1), mlx.getShape(no_row.row)[1]);
}

test "dsv41 draft: attnDsparkNax matches attnCore + inverse RoPE + QAT + grouped layout (W=0 and W>0, plain and ride)" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const H: usize = 64;
    const D: usize = 512;
    const rd: usize = 64;
    const og: usize = 8;
    const B: usize = 5;
    const p0: usize = 19;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    var prng = std.Random.DefaultPrng.init(0x201);
    const r = prng.random();
    const fill = struct {
        fn make(a: std.mem.Allocator, rng: std.Random, n: usize, sd: f32) ![]f32 {
            const buf = try a.alloc(f32, n);
            for (buf) |*v| v.* = rng.floatNorm(f32) * sd;
            return buf;
        }
    }.make;
    const freqs = try ropeFreqs(&sc);
    const pos = try positions(&sc, @intCast(p0), B, 1);
    const sink_h = try fill(testing.allocator, r, H, 1.0);
    defer testing.allocator.free(sink_h);
    const q_h = try fill(testing.allocator, r, B * H * D, 0.5);
    defer testing.allocator.free(q_h);
    const blk_h = try fill(testing.allocator, r, B * D, 0.5);
    defer testing.allocator.free(blk_h);
    const z_h = try fill(testing.allocator, r, B * 24, 0.5);
    defer testing.allocator.free(z_h);
    const win_h = try fill(testing.allocator, r, 37 * D, 0.5);
    defer testing.allocator.free(win_h);
    const sink = try sc.floats(sink_h, &.{ 1, ci(H), 1 });
    const q = try sc.astype(try sc.floats(q_h, &.{ ci(B), ci(H), ci(D) }), .bfloat16);
    const blk = try sc.astype(try sc.floats(blk_h, &.{ ci(B), ci(D) }), .bfloat16);
    const z = try sc.floats(z_h, &.{ ci(B), 24 });
    const eps = try hcEps(&sc, 1e-6, 1e-6);
    for ([_]usize{ 0, 37 }) |W| {
        const win = if (W == 0) try sc.zeros(&.{ 0, ci(D) }, .bfloat16) else try sc.astype(try sc.floats(win_h, &.{ ci(W), ci(D) }), .bfloat16);
        const keys = if (W == 0) blk else try sc.concat(&.{ win, blk }, 0);
        const band = try sc.ge(try sc.zeros(&.{ ci(B), ci(W + B) }, .float32), try sc.f(0));
        const ref_heads = try mla_mod.attnCore(&sc, sink, q, keys, band, sc_mod.none, sc_mod.none, scale, .bfloat16);
        const ref_rot = try ropeTail(&sc, ref_heads, freqs, pos, rd, true, .none, null);
        const ref_g = try sc.transpose(try sc.reshape(ref_rot, &.{ ci(B), ci(og), ci(H * D / og) }), &.{ 1, 0, 2 });
        var sp: ?HcSplit = null;
        const got = try attnDsparkNax(&sc, q, win, blk, sink, p0, scale, freqs, rd, false, og, .{ .z = z, .hc = 4, .iters = 20, .eps = eps }, &sp);
        try testing.expect(sp != null);
        const want_h = try hostOf(&sc, ref_g);
        const got_h = try hostOf(&sc, got);
        try expectLe("dspark nax attn", relErrF(got_h, want_h), 1.0 / 64.0);
        // Fused FP8 QAT epilogue must match standalone QAT on the unquantized kernel output bit for bit.
        const got_qat = try attnDsparkNax(&sc, q, win, blk, sink, p0, scale, freqs, rd, true, og, null, null);
        const ref_qat = try qat_mod.qat(&sc, got, .fp8_ue8m0, 32);
        try expectBitEqual("dspark nax qat", try hostOf(&sc, got_qat), try hostOf(&sc, ref_qat));
        const ref_sp = try hcSplitZ(&sc, z, 4, 20, eps);
        try expectBitEqual("dspark ride pre", try hostOf(&sc, sp.?.pre), try hostOf(&sc, ref_sp.pre));
        try expectBitEqual("dspark ride post", try hostOf(&sc, sp.?.post), try hostOf(&sc, ref_sp.post));
        try expectBitEqual("dspark ride comb", try hostOf(&sc, sp.?.comb), try hostOf(&sc, ref_sp.comb));
    }
}

test "dsv41 kernels: a new row count, pick count, split count or context width compiles no new Metal library" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    // The width this GPU grants, as a load finds it: no load ran in a process that runs this alone.
    try probeTopk(sc.s);
    const keys = mlx.kernel_keys;
    _ = keys.trackForTest();
    const freqs = try ropeFreqs(&sc);
    const Arm = enum { rope, rope_qat, rope_kv, route_split, topk, qat, pack, attn };
    for (std.enums.values(Arm)) |arm| {
        var seen: usize = 0;
        // The first size builds the arm's libraries; every later size must reuse them (all of 8 rows or more: MLX binds
        // an input under 8 elements as `constant`, a second library per binding).
        for ([_]usize{ 9, 12, 13, 20 }, 0..) |n, i| {
            const before = keys.count();
            const out = switch (arm) {
                .rope => try ropeTail(&sc, try randn(&sc, &.{ ci(n), 4, 128 }, .bfloat16, 1, 1.0), freqs, try positions(&sc, 9, n, 1), 64, false, .none, null),
                .rope_qat => try ropeTail(&sc, try randn(&sc, &.{ ci(n), 128 }, .bfloat16, 2, 1.0), freqs, try positions(&sc, 9, n, 1), 64, false, .fp4_e4m3, null),
                .rope_kv => (try ropeKv(&sc, try randn(&sc, &.{ ci(n), 4, 512 }, .bfloat16, 6, 1.0), try randn(&sc, &.{ ci(n), 512 }, .bfloat16, 7, 1.0), try randn(&sc, &.{512}, .bfloat16, 8, 1.0), freqs, try positions(&sc, 9, n, 1), 64, 1e-6, true)).q,
                .route_split => (try routeSplit(&sc, try randn(&sc, &.{ ci(n), 64 }, .float32, 9, 1.0), try randn(&sc, &.{ 1, 64 }, .float32, 10, 1.0), 6, true, 1.0, try randn(&sc, &.{ ci(n), 24 }, .float32, 11, 1.0), 4, 20, try hcEps(&sc, 1e-6, 1e-6))).split.comb,
                .topk => try topkIndices(&sc, try randn(&sc, &.{ 2, 40 }, .float32, 3, 1.0), n),
                .qat => try qat_mod.qat(&sc, try randn(&sc, &.{ ci(n), 64 }, .bfloat16, 4, 1.0), .fp8_ue8m0, 32),
                .pack => blk: {
                    const p = try qat_mod.packFp4(&sc, try qat_mod.qat(&sc, try randn(&sc, &.{ ci(n), 64 }, .bfloat16, 5, 1.0), .fp4_ue8m0, 32), .fp4_ue8m0, 32);
                    break :blk try qat_mod.unpackFp4(&sc, p, .fp4_ue8m0, 32, .bfloat16);
                },
                .attn => blk: {
                    const a = try attnData(&sc, .{ .k = 8 * n }, .bfloat16);
                    break :blk try attnDecodeSplit(&sc, decodeArgs(&a, .bfloat16, freqs), 2 + i);
                },
            };
            try mlx.check(mlx.mlx_array_eval(out));
            if (i == 0) seen = keys.count() - before else if (keys.count() != before) {
                std.debug.print("{t} at size {d} built {d} libraries after the first size's {d}: {s}\n", .{ arm, n, keys.count() - before, seen, keys.last() });
                return error.KernelRebuilt;
            }
        }
    }
}

test "a scope on the engine's stream makes its scalars and host arrays there, outside any forward" {
    try mlx.requireGpu();
    const t = testing;
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    var on_mlx = Scope.plain(t.allocator, mlx.gpuStream());
    defer on_mlx.deinit();
    try t.expect(!mlx.engine.isOurs(try on_mlx.f(1.5)));

    var sc = Scope.plain(t.allocator, mlx.engine.stream());
    defer sc.deinit();
    const calls = mlx.engine.mlxCalls();
    const made = [_]A{ try sc.f(1.5), try sc.i(3), try sc.ints(&.{ 1, 2, 3 }, &.{ 1, 3 }), try sc.floats(&.{ 0.5, 0.25 }, &.{2}) };
    try t.expectEqual(calls, mlx.engine.mlxCalls());
    for (made) |x| try t.expect(mlx.engine.isOurs(x));
    try t.expectEqual(@as(f32, 0.25), (try sc_mod.hostF32(made[3]))[1]);
    try t.expect(!mlx.engine.active);
}

test "dsv41 hc kernels: a halved or narrowed hc_tg is settled where the narrow stage and the wide pair give one row the same bits, whatever D" {
    try mlx.requireGpu();
    const saved = hck.hc_tg;
    defer hck.hc_tg = saved;
    for ([_]usize{ 512, 256 }) |tg| for ([_]usize{ 256, 384, 5120, 4096, 2048 }) |D| {
        hck.hc_tg = tg;
        try probeHc(testing.allocator, mlx.gpuStream(), 4, D, 20);
        try testing.expect(hck.hc_tg <= tg);
        try testing.expect(try hcStageAgrees(testing.allocator, mlx.gpuStream(), 4, D, 20));
    };
}

test "dsv41 topk: the load's probe launches every top-k kernel, so one the GPU grants fewer threads steps topk_tg down" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const saved = sel.topk_tg;
    defer {
        sel.topk_tg = saved;
        mlx.engine.kernel.grant_cap = std.math.maxInt(usize);
        mlx.engine.kernel.grant_cap_name = "";
    }
    for ([_][]const u8{ "dsv41_topk_below", "dsv41_topk_chunk", "dsv41_topk_merge", "dsv41_topk" }) |name| {
        sel.topk_tg = 1024;
        mlx.engine.kernel.grant_cap = 512;
        mlx.engine.kernel.grant_cap_name = name;
        const scope = mlx.engine.enter(mlx.engine.stream());
        defer scope.end();
        try probeTopk(mlx.engine.stream());
        try testing.expectEqual(@as(usize, 512), sel.topk_tg);
    }
}

test "dsv41 ropeKvRingInPlace, ropeTailInPlace, kvRowRingInPlace match ropeKvRing bit for bit and CoW shared rings" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = mlx.engine.enter(mlx.engine.stream());
    defer scope.end();
    var sc = Scope.plain(testing.allocator, mlx.engine.stream());
    defer sc.deinit();

    var prng = std.Random.DefaultPrng.init(0x5150);
    const rand = prng.random();
    const fill = struct {
        fn f32s(a: std.mem.Allocator, r: std.Random, n: usize, scale: f32) ![]f32 {
            const buf = try a.alloc(f32, n);
            for (buf) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * scale;
            return buf;
        }
    };

    for ([_]struct { L: usize, H: usize, D: usize, rd: usize, cap: usize }{
        .{ .L = 1, .H = 16, .D = 512, .rd = 64, .cap = 16 },
        .{ .L = 4, .H = 4, .D = 64, .rd = 16, .cap = 12 },
    }) |g| {
        const q_h = try fill.f32s(testing.allocator, rand, g.L * g.H * g.D, 1.5);
        defer testing.allocator.free(q_h);
        const kv_h = try fill.f32s(testing.allocator, rand, g.L * g.D, 1.5);
        defer testing.allocator.free(kv_h);
        const w_h = try fill.f32s(testing.allocator, rand, g.D, 1.0);
        defer testing.allocator.free(w_h);
        const fr_h = try fill.f32s(testing.allocator, rand, g.rd / 2, 0.25);
        defer testing.allocator.free(fr_h);
        const ring_h = try fill.f32s(testing.allocator, rand, g.cap * g.D, 1.0);
        defer testing.allocator.free(ring_h);

        const q_ref_in = try sc.astype(try sc.floats(q_h, &.{ ci(g.L), ci(g.H), ci(g.D) }), .bfloat16);
        const kv_in = try sc.astype(try sc.floats(kv_h, &.{ ci(g.L), ci(g.D) }), .bfloat16);
        const w_in = try sc.astype(try sc.floats(w_h, &.{ci(g.D)}), .bfloat16);
        const fr_in = try sc.floats(fr_h, &.{ci(g.rd / 2)});
        const ring_ref_in = try sc.astype(try sc.floats(ring_h, &.{ ci(g.cap), ci(g.D) }), .bfloat16);

        var pos_buf: [8]i32 = undefined;
        for (0..g.L) |i| pos_buf[i] = @intCast(g.cap - 2 + i);
        const pos_in = try sc.ints(pos_buf[0..g.L], &.{ci(g.L)});

        const want = try ropeKvRing(&sc, q_ref_in, kv_in, w_in, fr_in, pos_in, g.rd, 1e-6, true, ring_ref_in, g.cap, g.D);

        // 1. Joint in-place on sole tensors.
        const q_ip = try sc.contiguous(q_ref_in);
        const ring_ip = try sc.contiguous(ring_ref_in);
        try testing.expect(try ropeKvRingInPlace(&sc, q_ip, kv_in, w_in, fr_in, pos_in, g.H, g.rd, 1e-6, true, ring_ip, g.cap));
        try expectBitEqual("ropeKvRingInPlace q", try hostOf(&sc, q_ip), try hostOf(&sc, want.q));
        try expectBitEqual("ropeKvRingInPlace ring", try hostOf(&sc, ring_ip), try hostOf(&sc, want.ring));

        // 2. Separate ropeTailInPlace + kvRowRingInPlace, with a shared handle keeping the original ring untouched (CoW).
        const q_sep = try sc.contiguous(q_ref_in);
        const ring_sep = try sc.contiguous(ring_ref_in);
        var ring_snap = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&ring_snap, ring_sep));
        defer _ = mlx.mlx_array_free(ring_snap);
        const orig_bytes = try testing.allocator.dupe(f32, try hostOf(&sc, ring_ref_in));
        defer testing.allocator.free(orig_bytes);

        try testing.expect(try ropeTailInPlace(&sc, q_sep, fr_in, pos_in, g.L, g.H, g.D, g.rd));
        try testing.expect(try kvRowRingInPlace(&sc, kv_in, w_in, fr_in, pos_in, g.rd, 1e-6, true, ring_sep, g.cap));
        try expectBitEqual("ropeTailInPlace q", try hostOf(&sc, q_sep), try hostOf(&sc, want.q));
        try expectBitEqual("kvRowRingInPlace ring", try hostOf(&sc, ring_sep), try hostOf(&sc, want.ring));
        try expectBitEqual("CoW preserved snapshot", try hostOf(&sc, ring_snap), orig_bytes);
    }
}

test "dsv41 attnDecode packed FP4 matches unpackPicks + attnDecode bit for bit across splits and rides" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = mlx.engine.enter(mlx.engine.stream());
    defer scope.end();
    var sc = Scope.plain(testing.allocator, mlx.engine.stream());
    defer sc.deinit();

    var prng = std.Random.DefaultPrng.init(0xA774);
    const rand = prng.random();
    const fill = struct {
        fn f32s(a: std.mem.Allocator, r: std.Random, n: usize, scale: f32) ![]f32 {
            const buf = try a.alloc(f32, n);
            for (buf) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * scale;
            return buf;
        }
    };

    for ([_]struct { L: usize, H: usize, D: usize, rd: usize, K: usize, nc: usize, window: usize, splits: usize }{
        .{ .L = 1, .H = 16, .D = 512, .rd = 64, .K = 32, .nc = 48, .window = 32, .splits = 1 },
        .{ .L = 3, .H = 16, .D = 512, .rd = 64, .K = 64, .nc = 96, .window = 160, .splits = 2 },
        .{ .L = 2, .H = 4, .D = 64, .rd = 16, .K = 16, .nc = 24, .window = 16, .splits = 1 },
    }) |g| {
        try testing.expect(attnDecodePackedFits(g.D, 16));
        const q_h = try fill.f32s(testing.allocator, rand, g.L * g.H * g.D, 0.5);
        defer testing.allocator.free(q_h);
        const ring_h = try fill.f32s(testing.allocator, rand, (g.window + 8) * g.D, 0.5);
        defer testing.allocator.free(ring_h);
        const comp_h = try fill.f32s(testing.allocator, rand, g.nc * g.D, 0.5);
        defer testing.allocator.free(comp_h);
        const sink_h = try fill.f32s(testing.allocator, rand, g.H, 1.0);
        defer testing.allocator.free(sink_h);
        const fr_h = try fill.f32s(testing.allocator, rand, g.rd / 2, 0.25);
        defer testing.allocator.free(fr_h);
        const z_h = try fill.f32s(testing.allocator, rand, g.L * 24, 1.0);
        defer testing.allocator.free(z_h);

        const q = try sc.astype(try sc.floats(q_h, &.{ ci(g.L), ci(g.H), ci(g.D) }), .bfloat16);
        const ring = try sc.astype(try sc.floats(ring_h, &.{ ci(g.window + 8), ci(g.D) }), .bfloat16);
        const comp_raw = try sc.astype(try sc.floats(comp_h, &.{ ci(g.nc), ci(g.D) }), .bfloat16);
        const comp_q = try qat_mod.qat(&sc, comp_raw, .fp4_e4m3, 16);
        const pk = try qat_mod.packFp4(&sc, comp_q, .fp4_e4m3, 16);
        const sink = try sc.floats(sink_h, &.{ 1, ci(g.H), 1 });
        const freqs = try sc.floats(fr_h, &.{ci(g.rd / 2)});
        const z = try sc.floats(z_h, &.{ ci(g.L), 24 });
        const eps = try hcEps(&sc, 1e-6, 1e-6);

        const topk_h = try testing.allocator.alloc(i32, g.L * g.K);
        defer testing.allocator.free(topk_h);
        for (topk_h, 0..) |*v, idx| v.* = if (idx % 11 == 0) -1 else @intCast(rand.uintLessThan(usize, g.nc));
        const topk = try sc.ints(topk_h, &.{ ci(g.L), ci(g.K) });

        const u = try qat_mod.unpackPicks(&sc, pk.codes, pk.scales, topk, .fp4_e4m3, 16, .bfloat16);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(g.D)));

        for ([_]bool{ false, true }) |with_ride| {
            var sp_want: ?HcSplit = null;
            var sp_got: ?HcSplit = null;
            const mixes: ?StageMixes = if (with_ride) .{ .z = z, .hc = 4, .iters = 20, .eps = eps } else null;
            const want = try attnDecodeSplit(&sc, .{
                .q = q,
                .ring = ring,
                .comp = u.rows,
                .topk = u.ids,
                .sink = sink,
                .p0 = g.window + 2,
                .window = g.window,
                .scale = scale,
                .freqs = freqs,
                .rd = g.rd,
                .qat_fp8 = true,
                .out_dt = .bfloat16,
                .groups = if (g.H % 4 == 0) 4 else 0,
                .mixes = mixes,
                .split = &sp_want,
            }, g.splits);
            const got = try attnDecodeSplit(&sc, .{
                .q = q,
                .ring = ring,
                .comp = pk.codes,
                .comp_scales = pk.scales,
                .comp_n = g.nc,
                .pack_mode = .fp4_e4m3,
                .pack_group = 16,
                .topk = topk,
                .sink = sink,
                .p0 = g.window + 2,
                .window = g.window,
                .scale = scale,
                .freqs = freqs,
                .rd = g.rd,
                .qat_fp8 = true,
                .out_dt = .bfloat16,
                .groups = if (g.H % 4 == 0) 4 else 0,
                .mixes = mixes,
                .split = &sp_got,
            }, g.splits);
            try expectBitEqual("attnDecode packed out", try hostOf(&sc, got), try hostOf(&sc, want));
            if (with_ride) {
                try expectBitEqual("attnDecode packed pre", try sc_mod.hostF32(sp_got.?.pre), try sc_mod.hostF32(sp_want.?.pre));
                try expectBitEqual("attnDecode packed post", try sc_mod.hostF32(sp_got.?.post), try sc_mod.hostF32(sp_want.?.post));
                try expectBitEqual("attnDecode packed comb", try sc_mod.hostF32(sp_got.?.comb), try sc_mod.hostF32(sp_want.?.comb));
            }
        }
    }
}

test "dsv41 attnDecode NAX: matches ALU decode within attn_nax_bar across splits, rides and FP4, and is bit-exact across row widths" {
    try mlx.requireGpu();
    if (!mlx.engine.matrixUnits() or !nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = mlx.engine.enter(mlx.engine.stream());
    defer scope.end();
    var sc = Scope.plain(testing.allocator, mlx.engine.stream());
    defer sc.deinit();

    var prng = std.Random.DefaultPrng.init(0xA779);
    const rand = prng.random();
    const fill = struct {
        fn f32s(a: std.mem.Allocator, r: std.Random, n: usize, scale: f32) ![]f32 {
            const buf = try a.alloc(f32, n);
            for (buf) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * scale;
            return buf;
        }
    };

    const H: usize = 64;
    const D: usize = 512;
    const rd: usize = 64;
    const L: usize = 6;
    const window: usize = 128;
    const K: usize = 128;
    const nc: usize = 192;
    const q_h = try fill.f32s(testing.allocator, rand, L * H * D, 0.5);
    defer testing.allocator.free(q_h);
    const ring_h = try fill.f32s(testing.allocator, rand, (window + 16) * D, 0.5);
    defer testing.allocator.free(ring_h);
    const comp_h = try fill.f32s(testing.allocator, rand, nc * D, 0.5);
    defer testing.allocator.free(comp_h);
    const sink_h = try fill.f32s(testing.allocator, rand, H, 1.0);
    defer testing.allocator.free(sink_h);
    const freqs_h = try fill.f32s(testing.allocator, rand, rd / 2, 0.25);
    defer testing.allocator.free(freqs_h);
    const z_h = try fill.f32s(testing.allocator, rand, L * 24, 1.0);
    defer testing.allocator.free(z_h);
    const q = try sc.astype(try sc.floats(q_h, &.{ ci(L), ci(H), ci(D) }), .bfloat16);
    const ring = try sc.astype(try sc.floats(ring_h, &.{ ci(window + 16), ci(D) }), .bfloat16);
    const comp_raw = try sc.astype(try sc.floats(comp_h, &.{ ci(nc), ci(D) }), .bfloat16);
    const comp_q = try qat_mod.qat(&sc, comp_raw, .fp4_e4m3, 16);
    const pk = try qat_mod.packFp4(&sc, comp_q, .fp4_e4m3, 16);
    const sink = try sc.floats(sink_h, &.{ 1, ci(H), 1 });
    const freqs = try sc.floats(freqs_h, &.{ci(rd / 2)});
    const z = try sc.floats(z_h, &.{ ci(L), 24 });
    const eps = try hcEps(&sc, 1e-6, 1e-6);
    const topk_h = try testing.allocator.alloc(i32, L * K);
    defer testing.allocator.free(topk_h);
    for (topk_h, 0..) |*v, idx| v.* = if (idx % 17 == 0) -1 else @intCast(rand.uintLessThan(usize, nc));
    const topk = try sc.ints(topk_h, &.{ ci(L), ci(K) });
    const u = try qat_mod.unpackPicks(&sc, pk.codes, pk.scales, topk, .fp4_e4m3, 16, .bfloat16);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    // Precision vs ALU across splits=1 and splits=4 (f32 output before bf16 rounding, and bf16 with QAT + ride + grouped).
    for ([_]usize{ 1, 4 }) |splits| {
        const ref_f32 = try hostOf(&sc, try attnDecodeSplit(&sc, .{
            .q = q,
            .ring = ring,
            .comp = u.rows,
            .topk = u.ids,
            .sink = sink,
            .p0 = window + 4,
            .window = window,
            .scale = scale,
            .freqs = freqs,
            .rd = rd,
            .out_dt = .float32,
            .nax = false,
        }, splits));
        const nax_f32 = try hostOf(&sc, try attnDecodeSplit(&sc, .{
            .q = q,
            .ring = ring,
            .comp = u.rows,
            .topk = u.ids,
            .sink = sink,
            .p0 = window + 4,
            .window = window,
            .scale = scale,
            .freqs = freqs,
            .rd = rd,
            .out_dt = .float32,
            .nax = true,
        }, splits));
        try testing.expect(maxRelDiff(nax_f32, ref_f32) <= attn_nax_bar);

        // Unpacked vs packed FP4 on NAX must agree bit-for-bit, with ride and grouped output.
        var sp_u: ?HcSplit = null;
        var sp_p: ?HcSplit = null;
        const mixes: StageMixes = .{ .z = z, .hc = 4, .iters = 20, .eps = eps };
        const out_u = try attnDecodeSplit(&sc, .{
            .q = q,
            .ring = ring,
            .comp = u.rows,
            .topk = u.ids,
            .sink = sink,
            .p0 = window + 4,
            .window = window,
            .scale = scale,
            .freqs = freqs,
            .rd = rd,
            .qat_fp8 = true,
            .out_dt = .bfloat16,
            .groups = 8,
            .mixes = mixes,
            .split = &sp_u,
            .nax = true,
        }, splits);
        const out_p = try attnDecodeSplit(&sc, .{
            .q = q,
            .ring = ring,
            .comp = pk.codes,
            .comp_scales = pk.scales,
            .comp_n = nc,
            .pack_mode = .fp4_e4m3,
            .pack_group = 16,
            .topk = topk,
            .sink = sink,
            .p0 = window + 4,
            .window = window,
            .scale = scale,
            .freqs = freqs,
            .rd = rd,
            .qat_fp8 = true,
            .out_dt = .bfloat16,
            .groups = 8,
            .mixes = mixes,
            .split = &sp_p,
            .nax = true,
        }, splits);
        try expectBitEqual("attnDecode NAX packed out", try hostOf(&sc, out_p), try hostOf(&sc, out_u));
        try expectBitEqual("attnDecode NAX ride comb", try sc_mod.hostF32(sp_p.?.comb), try sc_mod.hostF32(sp_u.?.comb));

        // Width-exactness: row r of the L=6 launch matches the 1-row launch bit-for-bit.
        const multi = try hostOf(&sc, try attnDecodeSplit(&sc, .{
            .q = q,
            .ring = ring,
            .comp = u.rows,
            .topk = u.ids,
            .sink = sink,
            .p0 = window + 4,
            .window = window,
            .scale = scale,
            .freqs = freqs,
            .rd = rd,
            .qat_fp8 = true,
            .out_dt = .bfloat16,
            .nax = true,
        }, splits));
        const row_elems = H * D;
        for ([_]usize{ 0, 2, 5 }) |r| {
            const single = try hostOf(&sc, try attnDecodeSplit(&sc, .{
                .q = try sc.slice(q, 0, r, r + 1),
                .ring = ring,
                .comp = u.rows,
                .topk = try sc.slice(u.ids, 0, r, r + 1),
                .sink = sink,
                .p0 = window + 4 + r,
                .window = window,
                .scale = scale,
                .freqs = freqs,
                .rd = rd,
                .qat_fp8 = true,
                .out_dt = .bfloat16,
                .nax = true,
            }, splits));
            try expectBitEqual("attnDecode NAX width-exact", multi[r * row_elems ..][0..row_elems], single);
        }
    }
}

test "dsv41 metallib: FC specs resolve valid parameters, reject OOB, and hold PSO occupancy" {
    try mlx.requireGpu();
    const catalog = @import("../metallib_catalog.zig");
    const metal = @import("../metal.zig");
    const stock = @import("../tensor/stock.zig");

    // Host bounds guards match the static caps baked into the precompiled kernels.
    try testing.expect(attnDecodeFits(512));
    try testing.expect(!attnDecodeFits(0));
    try testing.expect(!attnDecodeFits(544));
    try testing.expect(!attnDecodeFits(1024));
    try testing.expect(attnFusedFits(16, 512));
    try testing.expect(!attnFusedFits(16, 576));
    try testing.expect(!attnFusedFits(0, 256));
    try testing.expect(!attnDecodeNaxFits(16, 768, .bfloat16, .bfloat16, false, 0));

    const dev = try metal.device();
    const lib = try stock.lib(dev);
    const min_threads: usize = if (nax_gate.verifyQmmNaxAvailable()) 1024 else 640;

    const checkPso = struct {
        fn run(d: *const metal.Device, l: metal.Library, r: *const catalog.Resolved, floor: usize) !void {
            var fbuf: [512]u8 = undefined;
            const fname = try std.fmt.bufPrintSentinel(&fbuf, "{s}", .{r.fnName()}, 0);
            var flags: [catalog.max_fc_bools]metal.Flag = undefined;
            for (r.flagSlice(), 0..) |f, i| flags[i] = .{ .index = f.index, .value = f.value };
            var ints_fc: [catalog.max_fc_ints]metal.IntConstant = undefined;
            for (r.intSlice(), 0..) |c, i| ints_fc[i] = .{ .index = c.index, .value = c.value };
            const p = try d.pipelineOfConstants(l, fname, flags[0..r.n_flags], ints_fc[0..r.n_ints]);
            try testing.expect(p.max_threads >= floor);
        }
    }.run;

    var res: catalog.Resolved = undefined;

    // 1. dsv41_attn_decode / _packed_ride / dsv41_attn_split_packed: valid D + OOB rejection.
    const dec_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "ring", .dtype = .bfloat16 },
        .{ .name = "comp", .dtype = .bfloat16 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "sink", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
        .{ .name = "freqs", .dtype = .float32 },
    };
    for ([_]i32{ 64, 128, 256, 512 }) |d_ok| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "D", .value = .{ .int = d_ok } },
            .{ .name = "NSG", .value = .{ .int = 8 } },
            .{ .name = "KT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "RD", .value = .{ .int = 64 } },
            .{ .name = "QAT", .value = .{ .int = 1 } },
            .{ .name = "OG", .value = .{ .int = 8 } },
        };
        try testing.expect(catalog.resolve("dsv41_attn_decode", &dec_ins, &.{.bfloat16}, &targs, &res));
        try checkPso(dev, lib, &res, min_threads);
    }
    for ([_]i32{ 0, 48, 544, 1024 }) |d_bad| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "D", .value = .{ .int = d_bad } },
            .{ .name = "NSG", .value = .{ .int = 8 } },
            .{ .name = "KT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "RD", .value = .{ .int = 0 } },
            .{ .name = "QAT", .value = .{ .int = 0 } },
            .{ .name = "OG", .value = .{ .int = 0 } },
        };
        try testing.expect(!catalog.resolve("dsv41_attn_decode", &dec_ins, &.{.bfloat16}, &targs, &res));
    }

    const dec_pk_ride_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "ring", .dtype = .bfloat16 },
        .{ .name = "ccodes", .dtype = .uint8 },
        .{ .name = "cscales", .dtype = .uint8 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "sink", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
        .{ .name = "freqs", .dtype = .float32 },
        .{ .name = "z", .dtype = .float32 },
        .{ .name = "eps", .dtype = .float32 },
    };
    const dec_pk_ride_ok = [_]catalog.RuntimeTarg{
        .{ .name = "D", .value = .{ .int = 512 } },
        .{ .name = "NSG", .value = .{ .int = 8 } },
        .{ .name = "KT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "RD", .value = .{ .int = 64 } },
        .{ .name = "QAT", .value = .{ .int = 1 } },
        .{ .name = "OG", .value = .{ .int = 8 } },
        .{ .name = "G", .value = .{ .int = 16 } },
        .{ .name = "MODE", .value = .{ .int = 0 } },
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "ITERS", .value = .{ .int = 20 } },
    };
    try testing.expect(catalog.resolve("dsv41_attn_decode_packed_ride", &dec_pk_ride_ins, &.{ .bfloat16, .float32, .float32, .float32 }, &dec_pk_ride_ok, &res));
    try checkPso(dev, lib, &res, min_threads);
    for ([_][3]i32{ .{ 32, 16, 4 }, .{ 192, 8, 4 }, .{ 512, 0, 4 }, .{ 512, 16, 6 }, .{ 512, 16, 0 } }) |bad| {
        var targs = dec_pk_ride_ok;
        targs[0].value = .{ .int = bad[0] };
        targs[7].value = .{ .int = bad[1] };
        targs[9].value = .{ .int = bad[2] };
        try testing.expect(!catalog.resolve("dsv41_attn_decode_packed_ride", &dec_pk_ride_ins, &.{ .bfloat16, .float32, .float32, .float32 }, &targs, &res));
    }

    const sp_pk_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "ring", .dtype = .bfloat16 },
        .{ .name = "ccodes", .dtype = .uint8 },
        .{ .name = "cscales", .dtype = .uint8 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "sink", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
    };
    const sp_pk_ok = [_]catalog.RuntimeTarg{
        .{ .name = "D", .value = .{ .int = 512 } },
        .{ .name = "NSG", .value = .{ .int = 8 } },
        .{ .name = "KT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "G", .value = .{ .int = 16 } },
        .{ .name = "MODE", .value = .{ .int = 0 } },
    };
    try testing.expect(catalog.resolve("dsv41_attn_split_packed", &sp_pk_ins, &.{ .float32, .float32, .float32 }, &sp_pk_ok, &res));
    try checkPso(dev, lib, &res, min_threads);

    // 2. dsv41_attn_softmax: valid NJ + OOB rejection.
    const sm_ins = [_]catalog.RuntimeInput{
        .{ .name = "lw", .dtype = .float16 },
        .{ .name = "lc", .dtype = .float16 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "sink", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
    };
    const sm_ok = [_]catalog.RuntimeTarg{
        .{ .name = "OT", .value = .{ .dtype = .float16 } },
        .{ .name = "NJ", .value = .{ .int = 20 } },
    };
    try testing.expect(catalog.resolve("dsv41_attn_softmax", &sm_ins, &.{ .float16, .float16 }, &sm_ok, &res));
    try checkPso(dev, lib, &res, min_threads);
    for ([_]i32{ 0, 33, 64 }) |nj_bad| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "OT", .value = .{ .dtype = .float16 } },
            .{ .name = "NJ", .value = .{ .int = nj_bad } },
        };
        try testing.expect(!catalog.resolve("dsv41_attn_softmax", &sm_ins, &.{ .float16, .float16 }, &targs, &res));
    }

    // 3. dsv41_attn_fused & dsv41_attn_fused_fp4: valid D + OOB rejection.
    const fus_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "keys", .dtype = .bfloat16 },
        .{ .name = "ccodes", .dtype = .uint8 },
        .{ .name = "cscales", .dtype = .uint8 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "sink", .dtype = .bfloat16 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
        .{ .name = "freqs", .dtype = .float32 },
    };
    const fus_ok = [_]catalog.RuntimeTarg{
        .{ .name = "D", .value = .{ .int = 512 } },
        .{ .name = "HB", .value = .{ .int = 16 } },
        .{ .name = "NSG", .value = .{ .int = 8 } },
        .{ .name = "KT", .value = .{ .int = 16 } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "EPI", .value = .{ .int = 1 } },
        .{ .name = "RD", .value = .{ .int = 64 } },
        .{ .name = "QAT", .value = .{ .int = 1 } },
        .{ .name = "GIN", .value = .{ .int = 4096 } },
        .{ .name = "G", .value = .{ .int = 16 } },
        .{ .name = "MODE", .value = .{ .int = 0 } },
    };
    try testing.expect(catalog.resolve("dsv41_attn_fused_fp4", &fus_ins, &.{.bfloat16}, &fus_ok, &res));
    // An M1 Max grants the fused FP4 core 384 threads a group: without matrix units it is held to what its launch asks.
    try checkPso(dev, lib, &res, if (nax_gate.verifyQmmNaxAvailable()) min_threads else fused_nsg * 32);
    for ([_][2]i32{ .{ 576, 16 }, .{ 32, 16 }, .{ 512, 4 } }) |bad| {
        var targs = fus_ok;
        targs[0].value = .{ .int = bad[0] };
        targs[10].value = .{ .int = bad[1] };
        try testing.expect(!catalog.resolve("dsv41_attn_fused_fp4", &fus_ins, &.{.bfloat16}, &targs, &res));
    }

    // 4. dsv41_index_scores_fp4 & _gather: valid IH/IHD + OOB rejection.
    const idx_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .float32 },
        .{ .name = "codes", .dtype = .uint8 },
        .{ .name = "scales", .dtype = .uint8 },
        .{ .name = "w", .dtype = .bfloat16 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "wsc", .dtype = .float32 },
    };
    const idx_ok = [_]catalog.RuntimeTarg{
        .{ .name = "IH", .value = .{ .int = 32 } },
        .{ .name = "IHD", .value = .{ .int = 128 } },
        .{ .name = "G", .value = .{ .int = 32 } },
        .{ .name = "MODE", .value = .{ .int = 1 } },
    };
    try testing.expect(catalog.resolve("dsv41_index_scores_fp4", &idx_ins, &.{.float32}, &idx_ok, &res));
    try checkPso(dev, lib, &res, min_threads);
    for ([_][3]i32{ .{ 33, 128, 32 }, .{ 32, 132, 32 }, .{ 32, 128, 0 }, .{ 0, 128, 32 } }) |bad| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "IH", .value = .{ .int = bad[0] } },
            .{ .name = "IHD", .value = .{ .int = bad[1] } },
            .{ .name = "G", .value = .{ .int = bad[2] } },
            .{ .name = "MODE", .value = .{ .int = 1 } },
        };
        try testing.expect(!catalog.resolve("dsv41_index_scores_fp4", &idx_ins, &.{.float32}, &targs, &res));
    }

    // 5. DS41 NAX FC specs (when matrix units are present): valid D/RB/SPR + OOB rejection + occupancy.
    if (nax_gate.verifyQmmNaxAvailable()) {
        const nax_ins = [_]catalog.RuntimeInput{
            .{ .name = "q", .dtype = .bfloat16 },
            .{ .name = "ring", .dtype = .bfloat16 },
            .{ .name = "ccodes", .dtype = .uint8 },
            .{ .name = "cscales", .dtype = .uint8 },
            .{ .name = "topk", .dtype = .int32 },
            .{ .name = "sink", .dtype = .float32 },
            .{ .name = "meta", .dtype = .int32 },
            .{ .name = "scal", .dtype = .float32 },
            .{ .name = "freqs", .dtype = .float32 },
        };
        for ([_]i32{ 256, 512 }) |d_ok| {
            const targs = [_]catalog.RuntimeTarg{
                .{ .name = "D", .value = .{ .int = d_ok } },
                .{ .name = "HB", .value = .{ .int = 16 } },
                .{ .name = "NSG", .value = .{ .int = 8 } },
                .{ .name = "KT", .value = .{ .int = 16 } },
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "RD", .value = .{ .int = 64 } },
                .{ .name = "QAT", .value = .{ .int = 1 } },
                .{ .name = "OG", .value = .{ .int = 8 } },
                .{ .name = "G", .value = .{ .int = 16 } },
                .{ .name = "MODE", .value = .{ .int = 0 } },
            };
            try testing.expect(catalog.resolve("dsv41_attn_dec_nax_packed", &nax_ins, &.{.bfloat16}, &targs, &res));
            try checkPso(dev, lib, &res, min_threads);
        }
        const nax_bad = [_]catalog.RuntimeTarg{
            .{ .name = "D", .value = .{ .int = 768 } },
            .{ .name = "HB", .value = .{ .int = 16 } },
            .{ .name = "NSG", .value = .{ .int = 8 } },
            .{ .name = "KT", .value = .{ .int = 16 } },
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "RD", .value = .{ .int = 64 } },
            .{ .name = "QAT", .value = .{ .int = 1 } },
            .{ .name = "OG", .value = .{ .int = 8 } },
            .{ .name = "G", .value = .{ .int = 16 } },
            .{ .name = "MODE", .value = .{ .int = 0 } },
        };
        try testing.expect(!catalog.resolve("dsv41_attn_dec_nax_packed", &nax_ins, &.{.bfloat16}, &nax_bad, &res));

        const idx_nax_ins = [_]catalog.RuntimeInput{
            .{ .name = "qa", .dtype = .float16 },
            .{ .name = "pq", .dtype = .float32 },
            .{ .name = "sqr", .dtype = .int32 },
            .{ .name = "qf", .dtype = .float32 },
            .{ .name = "codes", .dtype = .uint8 },
            .{ .name = "scales", .dtype = .uint8 },
            .{ .name = "w", .dtype = .bfloat16 },
            .{ .name = "meta", .dtype = .int32 },
            .{ .name = "wsc", .dtype = .float32 },
        };
        for ([_][2]i32{ .{ 1, 6 }, .{ 2, 3 }, .{ 3, 2 }, .{ 4, 1 } }) |pair| {
            const targs = [_]catalog.RuntimeTarg{
                .{ .name = "RB", .value = .{ .int = pair[0] } },
                .{ .name = "SPR", .value = .{ .int = pair[1] } },
                .{ .name = "BS", .value = .{ .int = 0 } },
            };
            try testing.expect(catalog.resolve("dsv41_index_scores_nax", &idx_nax_ins, &.{.float32}, &targs, &res));
            try checkPso(dev, lib, &res, min_threads);
        }
        for ([_][2]i32{ .{ 4, 2 }, .{ 5, 1 }, .{ 1, 7 }, .{ 0, 6 } }) |bad| {
            const targs = [_]catalog.RuntimeTarg{
                .{ .name = "RB", .value = .{ .int = bad[0] } },
                .{ .name = "SPR", .value = .{ .int = bad[1] } },
                .{ .name = "BS", .value = .{ .int = 0 } },
            };
            try testing.expect(!catalog.resolve("dsv41_index_scores_nax", &idx_nax_ins, &.{.float32}, &targs, &res));
        }

        // `dsv41_attn_nax` rejects non-multiple-of-4 GIN when EPI != 0 (guards vec<OT, 4> stores).
        const attn_nax_ins = [_]catalog.RuntimeInput{
            .{ .name = "q", .dtype = .bfloat16 },
            .{ .name = "keys", .dtype = .bfloat16 },
            .{ .name = "comp", .dtype = .bfloat16 },
            .{ .name = "topk", .dtype = .int32 },
            .{ .name = "sink", .dtype = .bfloat16 },
            .{ .name = "meta", .dtype = .int32 },
            .{ .name = "scal", .dtype = .float32 },
            .{ .name = "freqs", .dtype = .float32 },
        };
        const attn_nax_bad_gin = [_]catalog.RuntimeTarg{
            .{ .name = "D", .value = .{ .int = 512 } },
            .{ .name = "HB", .value = .{ .int = 16 } },
            .{ .name = "NSG", .value = .{ .int = 8 } },
            .{ .name = "KT", .value = .{ .int = 16 } },
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "EPI", .value = .{ .int = 1 } },
            .{ .name = "RD", .value = .{ .int = 64 } },
            .{ .name = "QAT", .value = .{ .int = 1 } },
            .{ .name = "GIN", .value = .{ .int = 6 } },
        };
        try testing.expect(!catalog.resolve("dsv41_attn_nax", &attn_nax_ins, &.{.bfloat16}, &attn_nax_bad_gin, &res));
    }

    // 6. dsv41_dense_f32x FC RPS, dsv41_hc_stage_fast FC RBLK, and dsv41_hc_expand_v4: valid/OOB + PSO occupancy.
    const dense_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "w", .dtype = .bfloat16 },
    };
    for ([_]i32{ 1, 2, 4 }) |rps_ok| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "RPS", .value = .{ .int = rps_ok } },
        };
        try testing.expect(catalog.resolve("dsv41_dense_f32x", &dense_ins, &.{.bfloat16}, &targs, &res));
        try checkPso(dev, lib, &res, min_threads);
    }
    for ([_]i32{ 0, 3, 5, 8 }) |rps_bad| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "RPS", .value = .{ .int = rps_bad } },
        };
        try testing.expect(!catalog.resolve("dsv41_dense_f32x", &dense_ins, &.{.bfloat16}, &targs, &res));
    }

    const hc_fast_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "fn", .dtype = .float32 },
        .{ .name = "w", .dtype = .bfloat16 },
        .{ .name = "cpre", .dtype = .float32 },
        .{ .name = "scale", .dtype = .float32 },
        .{ .name = "base", .dtype = .float32 },
        .{ .name = "eps", .dtype = .float32 },
    };
    for ([_]i32{ 1, 4, 8 }) |rblk_ok| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "RBLK", .value = .{ .int = rblk_ok } },
        };
        try testing.expect(catalog.resolve("dsv41_hc_stage_fast", &hc_fast_ins, &.{ .bfloat16, .float32 }, &targs, &res));
        try checkPso(dev, lib, &res, min_threads);
    }
    for ([_]i32{ 0, 9 }) |rblk_bad| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "RBLK", .value = .{ .int = rblk_bad } },
        };
        try testing.expect(!catalog.resolve("dsv41_hc_stage_fast", &hc_fast_ins, &.{ .bfloat16, .float32 }, &targs, &res));
    }

    for ([_]catalog.Dtype{ .bfloat16, .float32 }) |dt_ok| {
        const exp_ins = [_]catalog.RuntimeInput{
            .{ .name = "x", .dtype = dt_ok },
            .{ .name = "y", .dtype = dt_ok },
            .{ .name = "post", .dtype = .float32 },
            .{ .name = "comb", .dtype = .float32 },
        };
        const targs = [_]catalog.RuntimeTarg{.{ .name = "T", .value = .{ .dtype = dt_ok } }};
        try testing.expect(catalog.resolve("dsv41_hc_expand_v4", &exp_ins, &.{dt_ok}, &targs, &res));
        try checkPso(dev, lib, &res, min_threads);
    }
    {
        const exp_f16 = [_]catalog.RuntimeInput{
            .{ .name = "x", .dtype = .float16 },
            .{ .name = "y", .dtype = .float16 },
            .{ .name = "post", .dtype = .float32 },
            .{ .name = "comb", .dtype = .float32 },
        };
        const targs = [_]catalog.RuntimeTarg{.{ .name = "T", .value = .{ .dtype = .float16 } }};
        try testing.expect(!catalog.resolve("dsv41_hc_expand_v4", &exp_f16, &.{.float16}, &targs, &res));
    }

    // 7. Relocated DSv41-only HC and index_tile kernels: valid shapes/FC + OOB rejection + PSO occupancy.
    const hc_st_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "cpre", .dtype = .float32 },
        .{ .name = "w", .dtype = .bfloat16 },
        .{ .name = "fn", .dtype = .float32 },
        .{ .name = "scale", .dtype = .float32 },
        .{ .name = "base", .dtype = .float32 },
        .{ .name = "eps", .dtype = .float32 },
    };
    const hc_st_ok = [_]catalog.RuntimeTarg{
        .{ .name = "TG", .value = .{ .int = 1024 } },
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "ND", .value = .{ .int = 5 } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    };
    try testing.expect(catalog.resolve("dsv41_hc_stage", &hc_st_ins, &.{ .bfloat16, .float32 }, &hc_st_ok, &res));
    try checkPso(dev, lib, &res, min_threads);
    const hc_stz_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "y", .dtype = .bfloat16 },
        .{ .name = "za", .dtype = .float32 },
        .{ .name = "w", .dtype = .bfloat16 },
        .{ .name = "fn", .dtype = .float32 },
        .{ .name = "scale", .dtype = .float32 },
        .{ .name = "base", .dtype = .float32 },
        .{ .name = "eps", .dtype = .float32 },
    };
    const hc_stz_ok = hc_st_ok ++ [_]catalog.RuntimeTarg{.{ .name = "ITERS", .value = .{ .int = 20 } }};
    try testing.expect(catalog.resolve("dsv41_hc_stage_z", &hc_stz_ins, &.{ .bfloat16, .float32, .bfloat16 }, &hc_stz_ok, &res));
    try checkPso(dev, lib, &res, min_threads);
    var hc_stz_bad = hc_stz_ok;
    hc_stz_bad[4] = .{ .name = "ITERS", .value = .{ .int = 0 } };
    try testing.expect(!catalog.resolve("dsv41_hc_stage_z", &hc_stz_ins, &.{ .bfloat16, .float32, .bfloat16 }, &hc_stz_bad, &res));
    const hc_st_narrow = [_]catalog.RuntimeTarg{
        .{ .name = "TG", .value = .{ .int = 256 } },
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "ND", .value = .{ .int = 20 } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    };
    try testing.expect(catalog.resolve("dsv41_hc_stage", &hc_st_ins, &.{ .bfloat16, .float32 }, &hc_st_narrow, &res));
    try checkPso(dev, lib, &res, 256);
    for ([_][3]i32{ .{ 1024, 8, 5 }, .{ 1024, 4, 33 }, .{ 2048, 4, 5 }, .{ 1024, 4, 0 } }) |bad| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "TG", .value = .{ .int = bad[0] } },
            .{ .name = "HC", .value = .{ .int = bad[1] } },
            .{ .name = "ND", .value = .{ .int = bad[2] } },
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        };
        try testing.expect(!catalog.resolve("dsv41_hc_stage", &hc_st_ins, &.{ .bfloat16, .float32 }, &targs, &res));
    }
    const tile_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "keys", .dtype = .bfloat16 },
        .{ .name = "w", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "wsc", .dtype = .float32 },
    };
    const tile_ok = [_]catalog.RuntimeTarg{
        .{ .name = "IH", .value = .{ .int = 32 } },
        .{ .name = "IHD", .value = .{ .int = 128 } },
        .{ .name = "KT", .value = .{ .int = 64 } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    };
    try testing.expect(catalog.resolve("dsv41_index_tile", &tile_ins, &.{.float32}, &tile_ok, &res));
    try checkPso(dev, lib, &res, min_threads);
    for ([_][2]i32{ .{ 72, 128 }, .{ 12, 128 }, .{ 32, 136 } }) |bad| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "IH", .value = .{ .int = bad[0] } },
            .{ .name = "IHD", .value = .{ .int = bad[1] } },
            .{ .name = "KT", .value = .{ .int = 64 } },
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        };
        try testing.expect(!catalog.resolve("dsv41_index_tile", &tile_ins, &.{.float32}, &targs, &res));
    }
    if (nax_gate.verifyQmmNaxAvailable()) {
        const mix_nax_ins = [_]catalog.RuntimeInput{
            .{ .name = "x", .dtype = .bfloat16 },
            .{ .name = "fn", .dtype = .float32 },
            .{ .name = "scale", .dtype = .float32 },
            .{ .name = "base", .dtype = .float32 },
            .{ .name = "eps", .dtype = .float32 },
        };
        const mix_nax_ok = [_]catalog.RuntimeTarg{
            .{ .name = "NK", .value = .{ .int = 5120 } },
            .{ .name = "NSG", .value = .{ .int = 16 } },
            .{ .name = "MIXN", .value = .{ .int = 24 } },
            .{ .name = "HC", .value = .{ .int = 4 } },
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        };
        try testing.expect(catalog.resolve("dsv41_hc_mix_nax", &mix_nax_ins, &.{.float32}, &mix_nax_ok, &res));
        try checkPso(dev, lib, &res, 512);
        const tile_nax_ok = [_]catalog.RuntimeTarg{.{ .name = "IT", .value = .{ .int = 4 } }};
        try testing.expect(catalog.resolve("dsv41_index_tile_nax", &tile_ins, &.{.float32}, &tile_nax_ok, &res));
        try checkPso(dev, lib, &res, 256);
    }

    // dsv41_markov_row_batch & dsv41_markov_pick_batch: valid M/T/HT/R/WRITE_ROW + OOB rejection.
    const mb_ins = [_]catalog.RuntimeInput{
        .{ .name = "logits", .dtype = .float32 },
        .{ .name = "head", .dtype = .bfloat16 },
        .{ .name = "embed", .dtype = .bfloat16 },
        .{ .name = "prevs", .dtype = .int32 },
        .{ .name = "hout", .dtype = .bfloat16 },
        .{ .name = "cw", .dtype = .float32 },
        .{ .name = "rows", .dtype = .int32 },
    };
    const mb_outs = [_]catalog.Dtype{ .float32, .float32, .int32, .float32 };
    for ([_]i32{ 2, 3, 4, 5, 6, 7, 8 }) |m_ok| {
        for ([_]i32{ 1, 65, 256 }) |r_ok| {
            for ([_]i32{ 0, 1 }) |wr_ok| {
                const targs = [_]catalog.RuntimeTarg{
                    .{ .name = "R", .value = .{ .int = r_ok } },
                    .{ .name = "TG", .value = .{ .int = 256 } },
                    .{ .name = "M", .value = .{ .int = m_ok } },
                    .{ .name = "WRITE_ROW", .value = .{ .int = wr_ok } },
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "HT", .value = .{ .dtype = .bfloat16 } },
                };
                try testing.expect(catalog.resolve("dsv41_markov_row_batch", &mb_ins, &mb_outs, &targs, &res));
                if (r_ok == 256 and wr_ok == 0) try checkPso(dev, lib, &res, 256);
            }
        }
    }
    const mb_f32_ins = [_]catalog.RuntimeInput{
        .{ .name = "logits", .dtype = .float32 },
        .{ .name = "head", .dtype = .float32 },
        .{ .name = "embed", .dtype = .float32 },
        .{ .name = "prevs", .dtype = .int32 },
        .{ .name = "hout", .dtype = .float32 },
        .{ .name = "cw", .dtype = .float32 },
        .{ .name = "rows", .dtype = .int32 },
    };
    const mb_f32_ok = [_]catalog.RuntimeTarg{
        .{ .name = "R", .value = .{ .int = 255 } },
        .{ .name = "TG", .value = .{ .int = 256 } },
        .{ .name = "M", .value = .{ .int = 4 } },
        .{ .name = "WRITE_ROW", .value = .{ .int = 1 } },
        .{ .name = "T", .value = .{ .dtype = .float32 } },
        .{ .name = "HT", .value = .{ .dtype = .float32 } },
    };
    try testing.expect(catalog.resolve("dsv41_markov_row_batch", &mb_f32_ins, &mb_outs, &mb_f32_ok, &res));
    try checkPso(dev, lib, &res, 256);
    for ([_][4]i32{ .{ 1, 256, 64, 0 }, .{ 9, 256, 64, 0 }, .{ 4, 128, 64, 0 }, .{ 4, 256, 0, 0 }, .{ 4, 256, 257, 0 }, .{ 4, 256, 64, 2 } }) |bad| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "R", .value = .{ .int = bad[2] } },
            .{ .name = "TG", .value = .{ .int = bad[1] } },
            .{ .name = "M", .value = .{ .int = bad[0] } },
            .{ .name = "WRITE_ROW", .value = .{ .int = bad[3] } },
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "HT", .value = .{ .dtype = .bfloat16 } },
        };
        try testing.expect(!catalog.resolve("dsv41_markov_row_batch", &mb_ins, &mb_outs, &targs, &res));
    }
    const mpb_ins = [_]catalog.RuntimeInput{
        .{ .name = "part_val", .dtype = .float32 },
        .{ .name = "part_idx", .dtype = .int32 },
    };
    try testing.expect(catalog.resolve("dsv41_markov_pick_batch", &mpb_ins, &.{.int32}, &.{}, &res));
    try checkPso(dev, lib, &res, 256);
}

test "dsv41 branchless FP4 decode helpers match reference bit-for-bit across all nibbles, E4M3 scales, and 65536 u16 patterns" {
    const e2m1_ref = [16]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };
    const toBf16 = struct {
        fn run(v: f32) u16 {
            const b: u32 = @bitCast(v);
            return @intCast((b +% 0x7FFF +% ((b >> 16) & 1)) >> 16);
        }
    }.run;
    const e4m3Ref = struct {
        fn run(b: u32) f32 {
            const e = (b >> 3) & 15;
            const m = b & 7;
            if (e == 0) return @as(f32, @floatFromInt(m)) * 0.001953125;
            return @bitCast(((e + 120) << 23) | (m << 20));
        }
    }.run;
    const e4m3Half = struct {
        fn run(b: u32) f16 {
            const e = (b >> 3) & 15;
            const m = b & 7;
            if (e == 0) return @as(f16, @floatFromInt(m)) * @as(f16, 0.001953125);
            return @bitCast(@as(u16, @intCast(((e + 8) << 10) | (m << 7))));
        }
    }.run;
    const e2m1Half = struct {
        fn run(nib: u16) f16 {
            const mag: u16 = nib & 7;
            const lo: u16 = if (mag < 2) mag *% 0x3800 else 0x3800 +% (mag << 9);
            return @bitCast(lo | ((nib & 8) << 12));
        }
    }.run;
    const e2m1x2Half = struct {
        fn run(nib: u16) f16 {
            const mag: u16 = nib & 7;
            const lo: u16 = if (mag < 2) mag *% 0x3c00 else 0x3c00 +% (mag << 9);
            return @bitCast(lo | ((nib & 8) << 12));
        }
    }.run;

    // 1. All 256 E4M3 scale bytes: dsv41_e4m3_half bit-exact to scale_of(b, 2).
    for (0..256) |b| {
        const ref = e4m3Ref(@intCast(b));
        const got: f32 = @floatCast(e4m3Half(@intCast(b)));
        try testing.expectEqual(@as(u32, @bitCast(ref)), @as(u32, @bitCast(got)));
    }

    // 2. All 16 E2M1 nibbles x 256 E4M3 scale bytes: exact in half, f32, and bf16 (including -0.0).
    for (0..16) |n| {
        const h_val = e2m1Half(@intCast(n));
        try testing.expectEqual(@as(u32, @bitCast(e2m1_ref[n])), @as(u32, @bitCast(@as(f32, @floatCast(h_val)))));
        for (0..256) |b| {
            const prod_f32 = e2m1_ref[n] * e4m3Ref(@intCast(b));
            const prod_f16: f32 = @floatCast(h_val * e4m3Half(@intCast(b)));
            try testing.expectEqual(@as(u32, @bitCast(prod_f32)), @as(u32, @bitCast(prod_f16)));
            try testing.expectEqual(toBf16(prod_f32), toBf16(prod_f16));
        }
    }

    // 3. All 65,536 ushort patterns: dsv41_e2m1x2_half4 bit-exact to prior lut[256].
    var lut: [256]u32 = undefined;
    for (0..256) |i| {
        var e: [2]u32 = undefined;
        for (0..2) |hf| {
            const nib: u32 = if (hf != 0) @intCast(i >> 4) else @intCast(i & 15);
            const mag: u32 = nib & 7;
            const x2: u32 = if (mag < 4) mag else (2 + (mag & 1)) << @intCast((mag >> 1) - 1);
            const hv: f16 = if ((nib & 8) != 0) -@as(f16, @floatFromInt(x2)) else @as(f16, @floatFromInt(x2));
            e[hf] = @as(u16, @bitCast(hv));
        }
        lut[i] = e[0] | (e[1] << 16);
    }
    for (0..65536) |pk| {
        const p: u16 = @intCast(pk);
        const w0 = lut[pk & 0xff];
        const w1 = lut[pk >> 8];
        const want = [4]u16{ @truncate(w0), @truncate(w0 >> 16), @truncate(w1), @truncate(w1 >> 16) };
        const got = [4]u16{
            @bitCast(e2m1x2Half(p)),
            @bitCast(e2m1x2Half(p >> 4)),
            @bitCast(e2m1x2Half(p >> 8)),
            @bitCast(e2m1x2Half(p >> 12)),
        };
        try testing.expectEqual(want, got);
    }
}

test "dsv41 wave2 edge cases: attn_merge D=96 S=20/36, dense_f32x odd N, hc_expand tail, indexer rows=3/5/6 & gather OOB, masked NAX" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);

    // 1. dsv41_attn_merge: D=96 (D % 64 == 32, non-multiple of 64) with S=20 (16 < S <= 32) and S=36 (S > 32), RoPE + QAT.
    {
        const s = mlx.engine.stream();
        const host = mlx.engine.enter(s);
        defer host.end();
        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();
        const H: usize = 4;
        const D: usize = 96;
        const window: usize = 128;
        const K: usize = 64;
        const nc: usize = 96;
        const freqs = try ropeFreqs(&sc);
        var picks: [K]i32 = undefined;
        for (&picks, 0..) |*v, idx| v.* = if (idx % 11 == 5) -1 else @intCast((idx * 7 + 3) % nc);
        const args: DecodeArgs = .{
            .q = try trialValues(&sc, &.{ 1, ci(H), ci(D) }, .bfloat16, 201, 0.7),
            .ring = try trialValues(&sc, &.{ ci(window), ci(D) }, .bfloat16, 202, 0.7),
            .comp = try trialValues(&sc, &.{ ci(nc), ci(D) }, .bfloat16, 203, 0.7),
            .topk = try sc.ints(&picks, &.{ 1, ci(K) }),
            .sink = try trialValues(&sc, &.{ 1, ci(H), 1 }, .float32, 204, 1.0),
            .p0 = 200,
            .window = window,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))),
            .freqs = freqs,
            .rd = 32,
            .qat_fp8 = true,
            .out_dt = .bfloat16,
            .groups = 2,
        };
        const ref = try hostOf(&sc, try attnDecodeSplit(&sc, args, 1));
        for ([_]usize{ 20, 36 }) |splits| {
            const got = try hostOf(&sc, try attnDecodeSplit(&sc, args, splits));
            try expectLe("attn_merge D=96", maxRelDiff(got, ref), 1e-2);
        }
    }

    // 2. dsv41_dense_f32x: RPS=1 (N <= 64, incl. odd N=33) and RPS=4 (odd N=65) on engine + MLX, plus K % 4 != 0 rejection.
    {
        for ([_]bool{ false, true }) |on_engine| {
            const s = if (on_engine) mlx.engine.stream() else mlx.gpuStream();
            const host = if (on_engine) mlx.engine.enter(s) else null;
            defer if (host) |h| h.end();
            var sc = Scope.plain(testing.allocator, s);
            defer sc.deinit();
            const K = 256;
            const x = try trialValues(&sc, &.{ 2, K }, .bfloat16, 211, 1.5);
            for ([_]usize{ 32, 33, 64, 65 }) |N| {
                const w = try trialValues(&sc, &.{ ci(N), K }, .bfloat16, 212 + N, 0.2);
                const got = try hostOf(&sc, try denseF32x(&sc, x, w));
                const want = try hostOf(&sc, try sc.astype(try sc.matmul(try sc.astype(x, .float32), try sc.t2(try sc.astype(w, .float32))), .bfloat16));
                try expectLe("dense_f32x odd N", maxRelDiff(got, want), 2e-2);
            }
            const x_bad = try trialValues(&sc, &.{ 1, 10 }, .bfloat16, 219, 1.0);
            const w_bad = try trialValues(&sc, &.{ 4, 10 }, .bfloat16, 220, 1.0);
            try testing.expectError(error.TensorShape, denseF32x(&sc, x_bad, w_bad));
        }
    }

    // 3. hcExpandFused: non-multiple-of-4 D=66 fallback + L=1 D=64 (constant post on MLX stream) + engine stream.
    {
        for ([_]bool{ false, true }) |on_engine| {
            const s = if (on_engine) mlx.engine.stream() else mlx.gpuStream();
            const host = if (on_engine) mlx.engine.enter(s) else null;
            defer if (host) |h| h.end();
            var sc = Scope.plain(testing.allocator, s);
            defer sc.deinit();
            for ([_]c_int{ 64, 66 }) |D| {
                const x = try trialValues(&sc, &.{ 1, 4, D }, .bfloat16, 231, 1.5);
                const y = try trialValues(&sc, &.{ 1, D }, .bfloat16, 232, 1.0);
                const post = try trialValues(&sc, &.{ 1, 4 }, .float32, 233, 0.7);
                const comb = try trialValues(&sc, &.{ 1, 4, 4 }, .float32, 234, 0.5);
                const use_ops = @rem(D, 4) == 0 and !hc_expand_tf32 and hc_expand_fp32;
                const want = try hostOf(&sc, if (use_ops) try w_mod.hcExpandOps(&sc, x, y, post, comb) else try hcExpandPerColumn(&sc, x, y, post, comb));
                const got = try hostOf(&sc, try hcExpandFused(&sc, x, y, post, comb));
                try expectBitEqual("hcExpandFused tail/L=1", got, want);
            }
        }
    }

    // 4. NAX indexer rows=3,5,6 with non-multiple-of-BS nb=100, BS=8 (including last partial block) + masked NAX attention.
    if (mlx.engine.matrixUnits() and nax_gate.verifyQmmNaxAvailable()) {
        const s = mlx.engine.stream();
        const host = mlx.engine.enter(s);
        defer host.end();
        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();

        const nb: usize = 100; // Not a multiple of bs=8 (last block 12 covers keys 96..99; 100..103 are OOB!)
        const bs: usize = 8;
        const keys_h = try fp4GridRows(testing.allocator, 0x511, nb, -2, 7, 11);
        defer testing.allocator.free(keys_h);
        const keys = try qat_mod.packFp4(&sc, try sc.floats(keys_h, &.{ ci(nb), 128 }), .fp4_ue8m0, 32);
        for ([_]usize{ 3, 5, 6 }) |L| {
            const q_h = try fp4GridRows(testing.allocator, 0x512 + L, L * 32, -1, 4, 0);
            defer testing.allocator.free(q_h);
            const q = try sc.floats(q_h, &.{ ci(L), 32, 128 });
            const w = try sc.astype(try trialValues(&sc, &.{ ci(L), 32 }, .float32, 0x513 + L, 1.0), .bfloat16);
            const wscale: f32 = 1.0 / @sqrt(128.0) / @sqrt(32.0);
            const p0 = nb - L;
            const want_p = try sc_mod.hostF32(try indexScoresPacked(&sc, q, keys.codes, keys.scales, w, wscale, p0, 1, .fp4_ue8m0, 32));
            const got_p = try sc_mod.hostF32(try indexScoresPackedNax(&sc, q, keys.codes, keys.scales, w, wscale, p0, 1, .fp4_ue8m0, 32));
            try testing.expect(bitsEqual(want_p, got_p));

            // Explicitly include the last partial block (12) and -1 entries in gather blocks.
            const kb: usize = 6;
            const ids = try testing.allocator.alloc(i32, L * kb);
            defer testing.allocator.free(ids);
            for (0..L) |l| {
                ids[l * kb + 0] = 0;
                ids[l * kb + 1] = 3;
                ids[l * kb + 2] = 12; // partial tail block [96..103] where nb=100
                ids[l * kb + 3] = 7;
                ids[l * kb + 4] = -1;
                ids[l * kb + 5] = 11;
            }
            const blocks = try sc.ints(ids, &.{ ci(L), ci(kb) });
            const want_g = try sc_mod.hostF32(try indexScoresGather(&sc, q, keys.codes, keys.scales, w, wscale, p0, 1, .fp4_ue8m0, 32, blocks, bs));
            const got_g = try sc_mod.hostF32(try indexScoresGatherNax(&sc, q, keys.codes, keys.scales, w, wscale, p0, 1, .fp4_ue8m0, 32, blocks, bs));
            try testing.expect(bitsEqual(want_g, got_g));
        }

        // Fully masked topk tiles (all -1) on prefill NAX + split-K NAX must produce zero NaNs.
        const H: usize = 32;
        const D: usize = 256;
        const q = try trialValues(&sc, &.{ 4, ci(H), ci(D) }, .bfloat16, 0x601, 0.5);
        const ring = try trialValues(&sc, &.{ 16, ci(D) }, .bfloat16, 0x602, 0.5);
        const comp = try trialValues(&sc, &.{ 16, ci(D) }, .bfloat16, 0x603, 0.5);
        const sink = try trialValues(&sc, &.{ 1, ci(H), 1 }, .float32, 0x604, 0.5);
        var masked_tk: [4 * 32]i32 = @splat(-1);
        const topk = try sc.ints(&masked_tk, &.{ 4, 32 });
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        const pre_out = try hostOf(&sc, try attnFused(&sc, try sc.reshape(sink, &.{ ci(H), 1 }), q, ring, 4, 8, comp, topk, scale, .bfloat16, null, true));
        for (pre_out) |v| try testing.expect(!std.math.isNan(v));
        const dec_out = try hostOf(&sc, try attnDecodeSplit(&sc, .{
            .q = q,
            .ring = ring,
            .comp = comp,
            .topk = topk,
            .sink = sink,
            .p0 = 4,
            .window = 8,
            .scale = scale,
            .out_dt = .bfloat16,
            .nax = true,
        }, 4));
        for (dec_out) |v| try testing.expect(!std.math.isNan(v));
    }
}

test "dsv41 kernels: guardrails reject unsupported dtypes, zero dims, invalid route/ring args, and NaN markov logits" {
    try testing.expect(!attnDecodeNaxFits(32, 256, .float16, .float16, false, 16));
    try testing.expect(!attnDecodeNaxFits(32, 256, .float32, .bfloat16, false, 16));

    try mlx.requireGpu();
    try testing.expectEqual(nax_gate.verifyQmmNaxAvailable(), attnDecodeNaxFits(32, 256, .bfloat16, .bfloat16, false, 16));
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    const hc_zero = try sc.zeros(&.{ 1, 4, 0 }, .bfloat16);
    const hw_dummy: HcWeights = .{
        .fn_w = try sc.zeros(&.{ 1, 1 }, .bfloat16),
        .scale = try sc.zeros(&.{1}, .float32),
        .base = try sc.zeros(&.{1}, .float32),
    };
    try testing.expect(!hcStageFastFits(hc_zero, hw_dummy));

    const g_in = try sc.zeros(&.{ 1, 8 }, .float32);
    const b_in = try sc.zeros(&.{8}, .float32);
    try testing.expectError(error.RouteTooWide, route(&sc, g_in, b_in, 0, true, 1.0));
    try testing.expectError(error.RouteTooWide, route(&sc, g_in, b_in, 9, true, 1.0));

    const ring0 = try sc.zeros(&.{ 0, 64 }, .bfloat16);
    const q1 = try sc.zeros(&.{ 1, 2, 64 }, .bfloat16);
    const kv1 = try sc.zeros(&.{ 1, 64 }, .bfloat16);
    const nw1 = try sc.zeros(&.{64}, .bfloat16);
    const fr = try sc.zeros(&.{ 1, 16 }, .float32);
    const pos1 = try sc.ints(&.{0}, &.{1});
    try testing.expectError(error.TensorShape, ropeKvRing(&sc, q1, kv1, nw1, fr, pos1, 32, 1e-6, false, ring0, 0, 64));

    // Markov step with all-NaN logits and non-256-aligned vocab must still produce a valid in-range pick (< V).
    const V: usize = 300;
    const R: usize = 4;
    const D: usize = 8;
    const nan_buf = try testing.allocator.alloc(f32, V);
    defer testing.allocator.free(nan_buf);
    @memset(nan_buf, std.math.nan(f32));
    const logits = try sc.floats(nan_buf, &.{ 1, ci(V) });
    const head = try sc.zeros(&.{ ci(V), ci(R) }, .bfloat16);
    const embed = try sc.zeros(&.{ ci(V), ci(R) }, .bfloat16);
    const prev = try sc.ints(&.{0}, &.{1});
    const hout = try sc.zeros(&.{ 1, ci(D) }, .bfloat16);
    const cw = try sc.zeros(&.{ 1, ci(D + R) }, .float32);
    const step = try markovStep(&sc, logits, head, embed, prev, hout, cw, 0);
    const pick = try sc_mod.hostI32(step.pick);
    try testing.expectEqual(@as(usize, 1), pick.len);
    try testing.expect(pick[0] >= 0 and pick[0] < @as(i32, @intCast(V)));
}

test "dsv41 segFfnIn: counted fused launch matches hcStage + hcSplitZ + gateLogits + routeSplitSlots (plain & expand)" {
    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was_enabled;

    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();

    const D: usize = 1024;
    const HC: usize = 4;
    const MIX: usize = (2 + HC) * HC;
    const E: usize = 64;
    const TOPK: usize = 8;
    const ITERS: usize = 4;
    const route_scale: f32 = 1.75;

    for ([_]usize{ 1, 2, 6 }) |R| {
        for ([_]bool{ false, true }) |with_expand| {
            var sc = Scope.plain(testing.allocator, s);
            defer sc.deinit();

            const x = try trialValues(&sc, &.{ ci(R), ci(HC), ci(D) }, .bfloat16, 0x710 + R, 0.5);
            const y_val = try trialValues(&sc, &.{ ci(R), ci(D) }, .bfloat16, 0x720 + R, 0.5);
            const y_opt: ?A = if (with_expand) y_val else null;

            const pre = try trialValues(&sc, &.{ ci(R), ci(HC) }, .float32, 0x730 + R, 0.4);
            const post = try trialValues(&sc, &.{ ci(R), ci(HC) }, .float32, 0x740 + R, 0.4);
            const comb = try trialValues(&sc, &.{ ci(R), ci(HC), ci(HC) }, .float32, 0x750 + R, 0.2);

            const fn_w = try trialValues(&sc, &.{ ci(MIX), ci(HC * D) }, .float32, 0x760 + R, 0.02);
            const scale = try f32Const(&sc, &.{ 0.3, 0.5, 0.7 });
            const base = try trialValues(&sc, &.{ci(MIX)}, .float32, 0x770 + R, 0.25);
            const norm_w = try trialValues(&sc, &.{ci(D)}, .bfloat16, 0x780 + R, 0.5);
            const gate_w = try trialValues(&sc, &.{ ci(E), ci(D) }, .bfloat16, 0x790 + R, 0.15);
            const bias = try trialValues(&sc, &.{ 1, ci(E) }, .float32, 0x7a0 + R, 0.05);
            const eps = try hcEps(&sc, 1e-6, 1e-6);

            var map_vals: [E]i32 = undefined;
            for (&map_vals, 0..) |*v, i| v.* = @intCast((i * 7 + 3) % E);
            const map = try sc.ints(&map_vals, &.{ci(E)});

            try testing.expect(!segFfnInServes(mlx.gpuStream(), R, D, E, TOPK, HC, MIX, x, norm_w, gate_w));
            try testing.expect(segFfnInServes(s, R, D, E, TOPK, HC, MIX, x, norm_w, gate_w));

            const sa: HcSplit = .{ .pre = pre, .post = post, .comb = comb };
            const hw: HcWeights = .{ .fn_w = fn_w, .scale = scale, .base = base };

            // Reference composed path on same stream
            const ex_ref: ?HcExpand = if (y_opt) |yv| .{ .y = yv, .prev = .{ .split = sa } } else null;
            const stg = try hcStage(&sc, x, ex_ref, pre, norm_w, hw, eps);
            const logits = try gateLogits(&sc, stg.h, gate_w);
            const rs = try routeSplitSlots(&sc, logits, bias, TOPK, true, route_scale, stg.z, HC, ITERS, eps, map);

            // Counted fused path
            const got = try segFfnIn(&sc, x, y_opt, sa, hw, norm_w, gate_w, bias, TOPK, true, route_scale, ITERS, eps, map);

            try testing.expect(bitsEqual(try hostOf(&sc, stg.x1), try hostOf(&sc, got.x1)));
            try testing.expect(maxRelDiff(try hostOf(&sc, stg.h), try hostOf(&sc, got.h2)) < 2e-2);
            try testing.expect(maxRelDiff(try sc_mod.hostF32(rs.split.pre), try sc_mod.hostF32(got.split.pre)) < 1e-3);
            try testing.expect(maxRelDiff(try sc_mod.hostF32(rs.split.post), try sc_mod.hostF32(got.split.post)) < 1e-3);
            try testing.expect(maxRelDiff(try sc_mod.hostF32(rs.split.comb), try sc_mod.hostF32(got.split.comb)) < 1e-3);
            try testing.expect(bitsEqual(try sc_mod.hostF32(try sc.astype(rs.routes.idx, .float32)), try sc_mod.hostF32(try sc.astype(got.routes.idx, .float32))));
            try testing.expect(bitsEqual(try sc_mod.hostF32(try sc.astype(rs.routes.local, .float32)), try sc_mod.hostF32(try sc.astype(got.routes.local, .float32))));
            try testing.expect(maxRelDiff(try sc_mod.hostF32(rs.routes.wts), try sc_mod.hostF32(got.routes.wts)) < 1e-3);

            // 1D [E] bias produces identical routes for multi-row batches, and bad bias shape is rejected.
            if (!with_expand and R > 1) {
                const bias_1d = try sc.reshape(bias, &.{ci(E)});
                const got_1d = try segFfnIn(&sc, x, null, sa, hw, norm_w, gate_w, bias_1d, TOPK, true, route_scale, ITERS, eps, map);
                try testing.expect(bitsEqual(try sc_mod.hostF32(try sc.astype(got.routes.idx, .float32)), try sc_mod.hostF32(try sc.astype(got_1d.routes.idx, .float32))));
                const bad_bias = try trialValues(&sc, &.{ 1, ci(E - 1) }, .float32, 0x7b0 + R, 0.05);
                try testing.expectError(error.TensorShape, segFfnIn(&sc, x, null, sa, hw, norm_w, gate_w, bad_bias, TOPK, true, route_scale, ITERS, eps, map));
            }
        }
    }
}

test "dsv41 segFfnIn: -inf and NaN bias keep all top-k picks valid, distinct, and finite without 0x7fffffff OOB" {
    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);

    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();

    const D: usize = 512;
    const HC: usize = 4;
    const MIX: usize = (2 + HC) * HC;
    const E: usize = 64;
    const TOPK: usize = 8;
    const ITERS: usize = 4;
    const route_scale: f32 = 1.75;

    const Case = struct { r: usize, expand: bool };
    for ([_]Case{
        .{ .r = 1, .expand = true },
        .{ .r = 2, .expand = true },
        .{ .r = 1, .expand = false },
    }) |c| {
        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();

        const x = try trialValues(&sc, &.{ ci(c.r), ci(HC), ci(D) }, .bfloat16, 0x910 + c.r, 0.5);
        const y_val = try trialValues(&sc, &.{ ci(c.r), ci(D) }, .bfloat16, 0x920 + c.r, 0.5);
        const y_opt: ?A = if (c.expand) y_val else null;

        const pre = try trialValues(&sc, &.{ ci(c.r), ci(HC) }, .float32, 0x930 + c.r, 0.4);
        const post = try trialValues(&sc, &.{ ci(c.r), ci(HC) }, .float32, 0x940 + c.r, 0.4);
        const comb = try trialValues(&sc, &.{ ci(c.r), ci(HC), ci(HC) }, .float32, 0x950 + c.r, 0.2);

        const fn_w = try trialValues(&sc, &.{ ci(MIX), ci(HC * D) }, .float32, 0x960 + c.r, 0.02);
        const scale = try f32Const(&sc, &.{ 0.3, 0.5, 0.7 });
        const base = try trialValues(&sc, &.{ci(MIX)}, .float32, 0x970 + c.r, 0.25);
        const norm_w = try trialValues(&sc, &.{ci(D)}, .bfloat16, 0x980 + c.r, 0.5);
        const gate_w = try trialValues(&sc, &.{ ci(E), ci(D) }, .bfloat16, 0x990 + c.r, 0.15);
        const eps = try hcEps(&sc, 1e-6, 1e-6);

        var map_vals: [E]i32 = undefined;
        for (&map_vals, 0..) |*v, i| v.* = @intCast((i * 7 + 3) % E);
        const map = try sc.ints(&map_vals, &.{ci(E)});
        const sa: HcSplit = .{ .pre = pre, .post = post, .comb = comb };
        const hw: HcWeights = .{ .fn_w = fn_w, .scale = scale, .base = base };

        // 1. All-(-inf) bias: every pick must be < E, distinct (tie-broken 0..TOPK-1), with finite weights.
        var all_inf: [E]f32 = @splat(-std.math.inf(f32));
        const bias_inf = try sc.floats(&all_inf, &.{ 1, ci(E) });
        const got_inf = try segFfnIn(&sc, x, y_opt, sa, hw, norm_w, gate_w, bias_inf, TOPK, true, route_scale, ITERS, eps, map);
        const idx_inf = try sc_mod.hostI32(try sc.view(got_inf.routes.idx, .int32));
        const loc_inf = try sc_mod.hostI32(got_inf.routes.local);
        const wts_inf = try sc_mod.hostF32(got_inf.routes.wts);
        for (0..c.r) |r| {
            var seen: [E]bool = @splat(false);
            for (0..TOPK) |t| {
                const idx_u: u32 = @bitCast(idx_inf[r * TOPK + t]);
                try testing.expect(idx_u < E);
                try testing.expectEqual(@as(u32, @intCast(t)), idx_u);
                try testing.expect(!seen[idx_u]);
                seen[idx_u] = true;
                try testing.expectEqual(map_vals[idx_u], loc_inf[r * TOPK + t]);
                try testing.expect(std.math.isFinite(wts_inf[r * TOPK + t]));
            }
        }

        // 2. 57 -inf + 2 NaN + 5 finite (+10.0) experts: 5 finite picked first, remaining 3 < E, distinct, finite wts.
        var mix_bias: [E]f32 = @splat(-std.math.inf(f32));
        mix_bias[1] = std.math.nan(f32);
        mix_bias[2] = std.math.nan(f32);
        const fin_experts = [_]usize{ 10, 20, 30, 40, 50 };
        for (fin_experts) |fe| mix_bias[fe] = 10.0;
        const bias_mix = try sc.floats(&mix_bias, &.{ 1, ci(E) });
        const got_mix = try segFfnIn(&sc, x, y_opt, sa, hw, norm_w, gate_w, bias_mix, TOPK, true, route_scale, ITERS, eps, map);
        const idx_mix = try sc_mod.hostI32(try sc.view(got_mix.routes.idx, .int32));
        const loc_mix = try sc_mod.hostI32(got_mix.routes.local);
        const wts_mix = try sc_mod.hostF32(got_mix.routes.wts);
        for (0..c.r) |r| {
            var seen: [E]bool = @splat(false);
            for (0..TOPK) |t| {
                const idx_u: u32 = @bitCast(idx_mix[r * TOPK + t]);
                try testing.expect(idx_u < E);
                try testing.expect(!seen[idx_u]);
                seen[idx_u] = true;
                try testing.expectEqual(map_vals[idx_u], loc_mix[r * TOPK + t]);
                try testing.expect(std.math.isFinite(wts_mix[r * TOPK + t]));
            }
            for (fin_experts) |fe| try testing.expect(seen[fe]);
        }
    }
}

test "dsv41 kernels: hcStageFastEx matches hcExpandFused + hcStageFast and localMaxIdxMasked multi-TG matches scalar argmax" {
    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    const D = 5120;
    const HC = 4;
    const MIX = 24;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        for ([_]usize{ 1, 5 }) |L| {
            const x = try sc.astype(try trialValues(&sc, &.{ ci(L), HC, D }, .float32, 0x810 + L, 0.7), dt);
            const y = try sc.astype(try trialValues(&sc, &.{ ci(L), D }, .float32, 0x820 + L, 0.6), dt);
            const pre = try trialValues(&sc, &.{ ci(L), HC }, .float32, 0x830 + L, 0.3);
            const post = try trialValues(&sc, &.{ ci(L), HC }, .float32, 0x840 + L, 0.4);
            const comb = try trialValues(&sc, &.{ ci(L), HC, HC }, .float32, 0x850 + L, 0.25);
            const norm_w = try sc.astype(try trialValues(&sc, &.{D}, .float32, 0x860 + L, 0.5), dt);
            const fn_w = try trialValues(&sc, &.{ MIX, HC * D }, .float32, 0x870 + L, 0.02);
            const scale = try f32Const(&sc, &.{ 0.3, 0.5, 0.7 });
            const base = try trialValues(&sc, &.{MIX}, .float32, 0x880 + L, 0.4);
            const eps = try hcEps(&sc, 1e-6, 1e-6);
            const hw: HcWeights = .{ .fn_w = fn_w, .scale = scale, .base = base };

            const x1_ref = try hcExpandFusedDef(&sc, x, y, post, comb, true);
            const st_ref = try hcStageFast(&sc, x1_ref, pre, norm_w, hw, eps);
            const st_got = try hcStageFastEx(&sc, x, y, post, comb, pre, norm_w, hw, eps);

            try testing.expect(bitsEqual(try hostOf(&sc, x1_ref), try hostOf(&sc, st_got.x1)));
            try testing.expect(bitsEqual(try hostOf(&sc, st_ref.h), try hostOf(&sc, st_got.h)));
            try testing.expect(bitsEqual(try sc_mod.hostF32(st_ref.z), try sc_mod.hostF32(st_got.z)));
        }
    }

    // Multi-TG localMaxIdxMasked + globalPickU32 parity (including tie-break and masked max).
    var logits_host: [64640]f32 = undefined;
    var mask_host: [64640]u8 = @splat(0);
    for (&logits_host, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 97)) - 50.0;
    logits_host[12345] = 999.0;
    mask_host[12345] = 1; // masked out
    logits_host[40000] = 500.0;
    logits_host[50000] = 500.0; // tie: lower global idx 40000 must win

    const logits_arr = try sc.floats(&logits_host, &.{ 1, 64640 });
    const mask_raw = try sc.keep(try mlx.newData(&mask_host, &.{64640}, .uint8));
    const packed_m = try localMaxIdxMasked(&sc, logits_arr, 1000, mask_raw);
    const pick_m = try globalPickU32(&sc, packed_m);
    try testing.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(pick_m));
    const got_m = try sc_mod.hostI32(try sc.view(pick_m, .int32));
    try testing.expectEqual(@as(u32, 41000), @as(u32, @bitCast(got_m[0])));

    const packed_u = try localMaxIdxMasked(&sc, logits_arr, 1000, null);
    const pick_u = try globalPickU32(&sc, packed_u);
    try testing.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(pick_u));
    const got_u = try sc_mod.hostI32(try sc.view(pick_u, .int32));
    try testing.expectEqual(@as(u32, 13345), @as(u32, @bitCast(got_u[0])));
}

test "dsv41 markovStepBatch: matches markovStepWith bit-for-bit on Cooler and MLX across aligned/odd R, write_row, ties, and bounds" {
    try mlx.requireGpu();
    const Case = struct { v: usize, r: usize, d: usize, dt: mlx.mlx_dtype, hdt: mlx.mlx_dtype, ms: []const usize };
    const cases = [_]Case{
        .{ .v = 1024, .r = 256, .d = 128, .dt = .bfloat16, .hdt = .bfloat16, .ms = &.{ 2, 3, 4, 8 } },
        .{ .v = 1000, .r = 65, .d = 64, .dt = .bfloat16, .hdt = .bfloat16, .ms = &.{ 2, 3, 5, 8 } },
        .{ .v = 1000, .r = 255, .d = 96, .dt = .float32, .hdt = .float32, .ms = &.{ 2, 4, 7 } },
        .{ .v = 517, .r = 3, .d = 32, .dt = .bfloat16, .hdt = .float32, .ms = &.{ 2, 3 } },
    };
    const prev_vals = [_]i32{ 17, 513, 0, 500, 42, 333, 128, 499 };
    const row_vals = [_]i32{ 0, 2, 5, 7, 1, 3, 4, 6 };
    const total_rows: usize = 8;

    const runOnStream = struct {
        fn run(s: mlx.mlx_stream, c: Case) !void {
            var sc = Scope.plain(testing.allocator, s);
            defer sc.deinit();
            var prng = std.Random.DefaultPrng.init(0x5a17e4 ^ c.r ^ (c.v << 8));
            const rnd = prng.random();
            const logits_h = try testing.allocator.alloc(f32, total_rows * c.v);
            defer testing.allocator.free(logits_h);
            for (logits_h) |*v| v.* = rnd.float(f32) * 4.0 - 2.0;
            const head_h = try testing.allocator.alloc(f32, c.v * c.r);
            defer testing.allocator.free(head_h);
            for (head_h) |*v| v.* = rnd.float(f32) * 0.2 - 0.1;
            const embed_h = try testing.allocator.alloc(f32, c.v * c.r);
            defer testing.allocator.free(embed_h);
            for (embed_h) |*v| v.* = rnd.float(f32) * 0.2 - 0.1;
            const hout_h = try testing.allocator.alloc(f32, total_rows * c.d);
            defer testing.allocator.free(hout_h);
            for (hout_h) |*v| v.* = rnd.float(f32) * 0.5 - 0.25;
            const cw_h = try testing.allocator.alloc(f32, c.d + c.r);
            defer testing.allocator.free(cw_h);
            for (cw_h) |*v| v.* = rnd.float(f32) * 0.2 - 0.1;

            const logits = try sc.floats(logits_h, &.{ ci(total_rows), ci(c.v) });
            const head = try sc.astype(try sc.floats(head_h, &.{ ci(c.v), ci(c.r) }), c.dt);
            const embed = try sc.astype(try sc.floats(embed_h, &.{ ci(c.v), ci(c.r) }), c.dt);
            const hout = try sc.astype(try sc.floats(hout_h, &.{ ci(total_rows), ci(c.d) }), c.hdt);
            const cw = try sc.floats(cw_h, &.{ 1, ci(c.d + c.r) });

            for (c.ms) |m| {
                const prevs = try sc.ints(prev_vals[0..m], &.{ci(m)});
                for ([_]bool{ true, false }) |write_row| {
                    const batched = try markovStepBatch(&sc, logits, head, embed, prevs, hout, cw, row_vals[0..m], write_row);
                    const bp = try sc_mod.hostI32(batched.pick);
                    const bc = try sc_mod.hostF32(batched.conf);
                    const br = if (write_row) try sc_mod.hostF32(batched.row) else &[_]f32{};
                    if (!write_row) {
                        try testing.expectEqual(@as(c_int, ci(m)), mlx.getShape(batched.row)[0]);
                        try testing.expectEqual(@as(c_int, 1), mlx.getShape(batched.row)[1]);
                    }
                    for (0..m) |i| {
                        const single = try markovStepWith(&sc, logits, head, embed, try sc.ints(prev_vals[i .. i + 1], &.{1}), hout, cw, @intCast(row_vals[i]), write_row);
                        const sp = try sc_mod.hostI32(single.pick);
                        const sc_v = try sc_mod.hostF32(single.conf);
                        try testing.expectEqual(sp[0], bp[i]);
                        try testing.expectEqual(@as(u32, @bitCast(sc_v[0])), @as(u32, @bitCast(bc[i])));
                        if (write_row) {
                            const sr = try sc_mod.hostF32(single.row);
                            try testing.expect(bitsEqual(sr, br[i * c.v .. (i + 1) * c.v]));
                        }
                    }
                }
            }
        }
    }.run;

    // 1. Cooler stream: all cases, tie-breaking across threadgroups, and host bounds rejection.
    {
        const was_enabled = mlx.engine.enabled;
        mlx.engine.enabled = true;
        defer @import("../test_support.zig").restoreEngine(was_enabled);
        const s = mlx.engine.stream();
        const host = mlx.engine.enter(s);
        defer host.end();
        for (cases) |c| try runOnStream(s, c);

        // Equal scores go to the lower vocab id across threadgroups.
        var sc = Scope.plain(testing.allocator, s);
        defer sc.deinit();
        const v_tie: c_int = 1000;
        const zeros = try sc.zeros(&.{ v_tie, 65 }, .bfloat16);
        var flat: [4 * 1000]f32 = @splat(0);
        flat[0 * 1000 + 700] = 1;
        flat[0 * 1000 + 300] = 1;
        flat[0 * 1000 + 301] = 1;
        flat[1 * 1000 + 999] = 2;
        flat[1 * 1000 + 512] = 2;
        flat[2 * 1000 + 0] = 3;
        flat[2 * 1000 + 256] = 3;
        flat[3 * 1000 + 800] = 1;
        flat[3 * 1000 + 799] = 1;
        const lg = try sc.floats(&flat, &.{ 4, v_tie });
        const hout = try sc.zeros(&.{ 4, 8 }, .bfloat16);
        const cw = try sc.zeros(&.{ 1, 73 }, .float32);
        const prevs4 = try sc.ints(&.{ 0, 1, 2, 3 }, &.{4});
        const tie_step = try markovStepBatch(&sc, lg, zeros, zeros, prevs4, hout, cw, &.{ 0, 1, 2, 3 }, false);
        try testing.expectEqualSlices(i32, &.{ 300, 512, 0, 799 }, try sc_mod.hostI32(tie_step.pick));

        // Host bounds checks: m < 2, m > 8, R > 256, and OOB row_idxs return TensorShape.
        try testing.expectError(error.TensorShape, markovStepBatch(&sc, lg, zeros, zeros, try sc.ints(&.{0}, &.{1}), hout, cw, &.{0}, false));
        try testing.expectError(error.TensorShape, markovStepBatch(&sc, lg, zeros, zeros, try sc.ints(&.{ 0, 1, 2, 3, 4, 5, 6, 7, 8 }, &.{9}), hout, cw, &.{ 0, 1, 2, 3, 0, 1, 2, 3, 0 }, false));
        try testing.expectError(error.TensorShape, markovStepBatch(&sc, lg, try sc.zeros(&.{ v_tie, 257 }, .bfloat16), try sc.zeros(&.{ v_tie, 257 }, .bfloat16), try sc.ints(&.{ 0, 1 }, &.{2}), hout, try sc.zeros(&.{ 1, 265 }, .float32), &.{ 0, 1 }, false));
        try testing.expectError(error.TensorShape, markovStepBatch(&sc, lg, zeros, zeros, try sc.ints(&.{ 0, 1 }, &.{2}), hout, cw, &.{ 0, 4 }, false));
        try testing.expectError(error.TensorShape, markovStepBatch(&sc, lg, zeros, zeros, try sc.ints(&.{ 0, 1 }, &.{2}), hout, cw, &.{ -1, 0 }, false));
    }

    // 2. Legacy MLX stream: aligned and odd R, write_row true and false.
    {
        const was_enabled = mlx.engine.enabled;
        mlx.engine.enabled = false;
        defer @import("../test_support.zig").restoreEngine(was_enabled);
        const s = mlx.mlx_default_gpu_stream_new();
        defer _ = mlx.mlx_stream_free(s);
        try runOnStream(s, .{ .v = 1024, .r = 256, .d = 128, .dt = .bfloat16, .hdt = .bfloat16, .ms = &.{ 2, 4 } });
        try runOnStream(s, .{ .v = 1000, .r = 65, .d = 64, .dt = .bfloat16, .hdt = .bfloat16, .ms = &.{ 2, 4 } });
    }
}
