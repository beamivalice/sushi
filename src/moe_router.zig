const mlx_util = @import("mlx_util.zig");
const trunk = @import("trunk.zig");
const std = @import("std");
const mlx = @import("mlx.zig");
const test_support = @import("test_support.zig");
const testReadF32 = test_support.testReadF32;
const log = @import("log.zig");
const testing = std.testing;
const verify_moe = @import("verify_moe.zig");
const expectError = @import("test_expect.zig").expectError;
const qmatmulBits = verify_moe.qmatmulBits;
const Trunk = trunk.Trunk;
const transposeBf16Weight = mlx_util.transposeBf16Weight;

const routerRefRow = test_support.routerRefRow;

pub fn moeRoutingChain(router_logits: mlx.mlx_array, k: c_int, s: mlx.mlx_stream) !Trunk.MoeRouting {
    return moeRoutingChainOn(router_logits, router_logits, k, s);
}

/// `moeRoutingChain` with the top-k picked on `select` while the weights stay the softmax of `router_logits`
/// (renormalized over the picked experts): a pick that leans on something the weights must not.
pub fn moeRoutingChainOn(router_logits: mlx.mlx_array, select: mlx.mlx_array, k: c_int, s: mlx.mlx_stream) !Trunk.MoeRouting {
    var neg_logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(neg_logits);
    try mlx.check(mlx.mlx_negative(&neg_logits, select, s));

    var partitioned = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(partitioned);
    try mlx.check(mlx.mlx_argpartition_axis(&partitioned, neg_logits, k - 1, -1, s));

    const p_shape = mlx.getShape(partitioned);
    var inds = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(inds);
    {
        var start_arr: [4]c_int = undefined;
        var stop_arr: [4]c_int = undefined;
        var strides_arr: [4]c_int = undefined;
        for (0..p_shape.len) |d| {
            start_arr[d] = 0;
            stop_arr[d] = if (d == p_shape.len - 1) k else p_shape[d];
            strides_arr[d] = 1;
        }
        try mlx.check(mlx.mlx_slice(&inds, partitioned, &start_arr, p_shape.len, &stop_arr, p_shape.len, &strides_arr, p_shape.len, s));
    }

    var probs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(probs);
    try mlx.check(mlx.mlx_softmax_axis(&probs, router_logits, -1, true, s));

    var top_weights = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(top_weights);
    try mlx.check(mlx.mlx_take_along_axis(&top_weights, probs, inds, -1, s));

    var weight_sum_raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(weight_sum_raw);
    try mlx.check(mlx.mlx_sum_axis(&weight_sum_raw, top_weights, -1, false, s));
    var weight_sum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(weight_sum);
    try mlx.check(mlx.mlx_expand_dims(&weight_sum, weight_sum_raw, -1, s));
    var norm_scores = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(norm_scores);
    try mlx.check(mlx.mlx_divide(&norm_scores, top_weights, weight_sum, s));

    return .{ .inds = inds, .norm_scores = norm_scores };
}

// ── Fused MoE router (top-K selection + weight normalization in ONE kernel) ──
//
// The op chains above are ~11 dispatches each — sigmoid/softmax, bias add,
// negate, argpartition (a full 256-wide sort), slice, take_along_axis, sum,
// eps add, divide, scale multiply, cast — over a [rows, E] tensor that is 512
// bytes wide at decode. Every one of them is launch-latency bound, and a MoE
// model pays the whole chain once per LAYER: 40 layers x 11 = 440 dispatches
// per token, none of which move meaningful data.
//
// One threadgroup per row does all of it: phase 1 computes the selection key
// for every expert into threadgroup memory, phase 2 runs K rounds of
// simdgroup-wide argmax with a LOWEST-INDEX tie-break, phase 3 normalizes the
// selected weights. Selection is exact integer/compare logic, so the picked
// expert set is the same set the chain picks whenever the keys are distinct.
//
// The ARITHMETIC deliberately replicates the chain's rather than improving on
// it — same `fast::exp`, same reciprocal-multiply softmax normalization, same
// MLX `Sigmoid` two-sided form, same intermediate rounding to the output dtype
// at the same points. A "more accurate" fused router is still a DIFFERENT
// model: the first live A/B of this kernel computed the softmax weights in one
// f32 pass and diverged from the chain at token ~80, which
// is the known INT4 near-tie argmax class amplified by an avoidable numerical
// change. The tests below therefore assert BIT equality with the chain, not
// just no-worse-than-reference; only the reduction ORDER over the expert axis
// differs (a simd tree vs MLX's N_READS blocking), which cannot move a bf16
// result except at an exact rounding boundary.
//
// Engagement is LOGGED, never inferred — a declined kernel is output-identical to the chain.
/// `sigmoid_bias_grouped` is `sigmoid_bias` with a GROUP LIMIT spliced
/// between the bias and the top-k: the experts are split into NG equal groups,
/// each group is scored by the SUM OF ITS TOP TWO, and every expert outside the
/// best TOPKG groups is excluded via an eligibility mask before selection. The
/// composed chain is ~28 dispatches per MoE layer x 41 layers,
/// and a dispatch prices at 1.76 us on this arch (SUSHI_DISPATCH_PROBE
/// slope over 1000 injected ops), so that chain alone is ~2 ms of a 19 ms token.
/// `softmax_gate` is `softmax` plus the shared-expert gate's logit, a dot of each `x` row (1..32 rows)
/// with a flat weight vector that the simdgroups sitting out the selection compute meanwhile.
const RouterMode = enum(u8) { softmax = 0, sigmoid_bias = 1, sigmoid_bias_grouped = 2, softmax_gate = 3 };

/// Largest expert count the kernel will stage in threadgroup memory. The
/// sigmoid arm keeps two f32 planes (key + raw weight), so 2048 experts is
/// 16 KiB of the 32 KiB budget.
const ROUTER_MAX_EXPERTS: c_int = 2048;

fn moeRouterSource(comptime mode: RouterMode) [:0]const u8 {
    const sigmoid = mode == .sigmoid_bias or mode == .sigmoid_bias_grouped;
    const grouped = mode == .sigmoid_bias_grouped;
    const gate = mode == .softmax_gate;
    const fc_macros =
        \\#ifdef SUSHI_METALLIB
        \\#define MR_LD(p, idx, dt) ((dt) == SUSHI_DT_BF16 ? float(reinterpret_cast<const device bfloat16_t*>(p)[idx]) : ((dt) == SUSHI_DT_F16 ? float(reinterpret_cast<const device float16_t*>(p)[idx]) : reinterpret_cast<const device float*>(p)[idx]))
        \\#define MR_RND(v, dt) ((dt) == SUSHI_DT_BF16 ? float(bfloat16_t(v)) : ((dt) == SUSHI_DT_F16 ? float(float16_t(v)) : (v)))
        \\#define MR_ST(p, idx, v, dt) do { if ((dt) == SUSHI_DT_BF16) reinterpret_cast<device bfloat16_t*>(p)[idx] = bfloat16_t(v); else if ((dt) == SUSHI_DT_F16) reinterpret_cast<device float16_t*>(p)[idx] = float16_t(v); else reinterpret_cast<device float*>(p)[idx] = (v); } while (0)
        \\#define MR_LD4(p, idx, dt) ((dt) == SUSHI_DT_BF16 ? float4(*reinterpret_cast<const device metal::vec<bfloat16_t, 4>*>(reinterpret_cast<const device bfloat16_t*>(p) + (idx))) : float4(*reinterpret_cast<const device metal::vec<float16_t, 4>*>(reinterpret_cast<const device float16_t*>(p) + (idx))))
        \\#else
        \\#define MR_LD(p, idx, dt) float((p)[idx])
        \\#define MR_RND(v, dt) float(TOUT(v))
        \\#define MR_ST(p, idx, v, dt) ((p)[idx] = TOUT(v))
        \\#define MR_LD4(p, idx, dt) float4(*reinterpret_cast<const device metal::vec<TX, 4>*>((p) + (idx)))
        \\#endif
        \\
    ;
    if (!sigmoid) {
        return fc_macros ++ std.fmt.comptimePrint(
            \\uint row = thread_position_in_grid.y;
            \\uint tid = thread_position_in_threadgroup.x;
            \\uint lane = thread_index_in_simdgroup;
            \\
            \\threadgroup float rk[2048];
            \\{s}
            \\size_t rbase = (size_t)row * (size_t)NE;
            \\if (NE <= 256) {{
            \\{s}
            \\  if (tid < 32) {{
            \\    const uint e0 = lane * 4u;
            \\    const uint e1 = (32u + lane) * 4u;
            \\    float v0 = (e0 + 0u < uint(NE)) ? MR_LD(logits, rbase + e0 + 0u, LT_DT) : -INFINITY;
            \\    float v1 = (e0 + 1u < uint(NE)) ? MR_LD(logits, rbase + e0 + 1u, LT_DT) : -INFINITY;
            \\    float v2 = (e0 + 2u < uint(NE)) ? MR_LD(logits, rbase + e0 + 2u, LT_DT) : -INFINITY;
            \\    float v3 = (e0 + 3u < uint(NE)) ? MR_LD(logits, rbase + e0 + 3u, LT_DT) : -INFINITY;
            \\    float v4 = (e1 + 0u < uint(NE)) ? MR_LD(logits, rbase + e1 + 0u, LT_DT) : -INFINITY;
            \\    float v5 = (e1 + 1u < uint(NE)) ? MR_LD(logits, rbase + e1 + 1u, LT_DT) : -INFINITY;
            \\    float v6 = (e1 + 2u < uint(NE)) ? MR_LD(logits, rbase + e1 + 2u, LT_DT) : -INFINITY;
            \\    float v7 = (e1 + 3u < uint(NE)) ? MR_LD(logits, rbase + e1 + 3u, LT_DT) : -INFINITY;
            \\    uint avail = 0u;
            \\    if (e0 + 0u < uint(NE)) avail |= 1u;
            \\    if (e0 + 1u < uint(NE)) avail |= 2u;
            \\    if (e0 + 2u < uint(NE)) avail |= 4u;
            \\    if (e0 + 3u < uint(NE)) avail |= 8u;
            \\    if (e1 + 0u < uint(NE)) avail |= 16u;
            \\    if (e1 + 1u < uint(NE)) avail |= 32u;
            \\    if (e1 + 2u < uint(NE)) avail |= 64u;
            \\    if (e1 + 3u < uint(NE)) avail |= 128u;
            \\    float m0 = metal::max(metal::max(v0, v1), metal::max(v2, v3));
            \\    const float mg0 = simd_max(m0);
            \\    float smax = mg0;
            \\    if (NE > 128) {{
            \\      float m1 = metal::max(metal::max(v4, v5), metal::max(v6, v7));
            \\      smax = metal::max(mg0, simd_max(m1));
            \\    }}
            \\    const bool all_ninf = (smax == -INFINITY);
            \\    float snorm = 0.0f;
            \\    if (!all_ninf) {{
            \\      float acc0 = 0.0f;
            \\      if (e0 + 0u < uint(NE)) acc0 += fast::exp(v0 - smax);
            \\      if (e0 + 1u < uint(NE)) acc0 += fast::exp(v1 - smax);
            \\      if (e0 + 2u < uint(NE)) acc0 += fast::exp(v2 - smax);
            \\      if (e0 + 3u < uint(NE)) acc0 += fast::exp(v3 - smax);
            \\      const float pg0 = simd_sum(acc0);
            \\      float psum = pg0;
            \\      if (NE > 128) {{
            \\        float acc1 = 0.0f;
            \\        if (e1 + 0u < uint(NE)) acc1 += fast::exp(v4 - smax);
            \\        if (e1 + 1u < uint(NE)) acc1 += fast::exp(v5 - smax);
            \\        if (e1 + 2u < uint(NE)) acc1 += fast::exp(v6 - smax);
            \\        if (e1 + 3u < uint(NE)) acc1 += fast::exp(v7 - smax);
            \\        psum = pg0 + simd_sum(acc1);
            \\      }}
            \\      snorm = 1.0f / psum;
            \\    }}
            \\    uint myidx = 0;
            \\    for (uint r = 0; r < uint(NK); ++r) {{
            \\      float best = -INFINITY;
            \\      uint bidx = 0xFFFFFFFFu;
            \\      if ((avail & 1u) != 0u && (bidx == 0xFFFFFFFFu || (!metal::isnan(v0) && (metal::isnan(best) || v0 > best)))) {{ best = v0; bidx = e0 + 0u; }}
            \\      if ((avail & 2u) != 0u && (bidx == 0xFFFFFFFFu || (!metal::isnan(v1) && (metal::isnan(best) || v1 > best)))) {{ best = v1; bidx = e0 + 1u; }}
            \\      if ((avail & 4u) != 0u && (bidx == 0xFFFFFFFFu || (!metal::isnan(v2) && (metal::isnan(best) || v2 > best)))) {{ best = v2; bidx = e0 + 2u; }}
            \\      if ((avail & 8u) != 0u && (bidx == 0xFFFFFFFFu || (!metal::isnan(v3) && (metal::isnan(best) || v3 > best)))) {{ best = v3; bidx = e0 + 3u; }}
            \\      if ((avail & 16u) != 0u && (bidx == 0xFFFFFFFFu || (!metal::isnan(v4) && (metal::isnan(best) || v4 > best)))) {{ best = v4; bidx = e1 + 0u; }}
            \\      if ((avail & 32u) != 0u && (bidx == 0xFFFFFFFFu || (!metal::isnan(v5) && (metal::isnan(best) || v5 > best)))) {{ best = v5; bidx = e1 + 1u; }}
            \\      if ((avail & 64u) != 0u && (bidx == 0xFFFFFFFFu || (!metal::isnan(v6) && (metal::isnan(best) || v6 > best)))) {{ best = v6; bidx = e1 + 2u; }}
            \\      if ((avail & 128u) != 0u && (bidx == 0xFFFFFFFFu || (!metal::isnan(v7) && (metal::isnan(best) || v7 > best)))) {{ best = v7; bidx = e1 + 3u; }}
            \\      const bool has_ord = (bidx != 0xFFFFFFFFu && !metal::isnan(best));
            \\      const float gmax = simd_max(has_ord ? best : -INFINITY);
            \\      const bool any_ord = simd_any(has_ord);
            \\      const uint cand = any_ord ? ((has_ord && best == gmax) ? bidx : 0xFFFFFFFFu) : bidx;
            \\      const uint gidx = metal::min(simd_min(cand), uint(NE - 1));
            \\      if (lane == r) myidx = gidx;
            \\      if (e0 + 0u == gidx) avail &= ~1u;
            \\      if (e0 + 1u == gidx) avail &= ~2u;
            \\      if (e0 + 2u == gidx) avail &= ~4u;
            \\      if (e0 + 3u == gidx) avail &= ~8u;
            \\      if (e1 + 0u == gidx) avail &= ~16u;
            \\      if (e1 + 1u == gidx) avail &= ~32u;
            \\      if (e1 + 2u == gidx) avail &= ~64u;
            \\      if (e1 + 3u == gidx) avail &= ~128u;
            \\    }}
            \\    float w = 0.0f;
            \\    if (all_ninf) {{
            \\      if (lane < uint(NK)) w = 1.0f / float(NK);
            \\    }} else {{
            \\      if (lane < uint(NK)) {{
            \\        w = MR_RND(fast::exp(MR_LD(logits, rbase + myidx, LT_DT) - smax) * snorm, TOUT_DT);
            \\      }}
            \\      float tot = 0.0f;
            \\      for (int j = 0; j < NK; ++j) tot = MR_RND(simd_shuffle(w, ushort(j)) + tot, TOUT_DT);
            \\      const float denom = MR_RND(tot, TOUT_DT);
            \\      w = (denom > 0.0f) ? (w / denom) : ((lane < uint(NK)) ? (1.0f / float(NK)) : 0.0f);
            \\    }}
            \\    if (lane < uint(NK)) {{
            \\      inds[(size_t)row * (size_t)NK + lane] = myidx;
            \\      MR_ST(scores, (size_t)row * (size_t)NK + lane, w, TOUT_DT);
            \\    }}
            \\  }}
            \\{s}
            \\  return;
            \\}}
            \\for (uint e = tid; e < NE; e += TG) {{
            \\  rk[e] = MR_LD(logits, rbase + e, LT_DT);
            \\}}
            \\threadgroup_barrier(mem_flags::mem_threadgroup);
            \\{s}
            \\if (tid < 32) {{
            \\  const int VT = (NE + 3) / 4;
            \\  const int SIMDS = (VT + 31) / 32;
            \\  float lane_max = -INFINITY;
            \\  for (int g = 0; g < SIMDS; ++g) {{
            \\    int vt = g * 32 + int(lane);
            \\    float m = -INFINITY;
            \\    for (int i = 0; i < 4; ++i) {{
            \\      int e = vt * 4 + i;
            \\      if (e < NE) m = metal::max(m, rk[e]);
            \\    }}
            \\    float mg = simd_max(m);
            \\    if (int(lane) == g) lane_max = mg;
            \\  }}
            \\  float smax = simd_max(lane_max);
            \\  const bool all_ninf = (smax == -INFINITY);
            \\  float snorm = 0.0f;
            \\  if (!all_ninf) {{
            \\    float lane_sum = 0.0f;
            \\    for (int g = 0; g < SIMDS; ++g) {{
            \\      int vt = g * 32 + int(lane);
            \\      float acc = 0.0f;
            \\      for (int i = 0; i < 4; ++i) {{
            \\        int e = vt * 4 + i;
            \\        acc += (e < NE) ? fast::exp(rk[e] - smax) : 0.0f;
            \\      }}
            \\      float pg = simd_sum(acc);
            \\      if (int(lane) == g) lane_sum = pg;
            \\    }}
            \\    snorm = 1.0f / simd_sum(lane_sum);
            \\  }}
            \\  uint picked_lo = 0u, picked_hi = 0u;
            \\  uint myidx = 0;
            \\  for (uint r = 0; r < uint(NK); ++r) {{
            \\    float best = -INFINITY;
            \\    uint bidx = 0xFFFFFFFFu;
            \\    for (uint s = 0u, e = lane; e < uint(NE); ++s, e += 32u) {{
            \\      const bool is_picked = (s < 32u) ? ((picked_lo & (1u << s)) != 0u) : ((picked_hi & (1u << (s - 32u))) != 0u);
            \\      if (is_picked) continue;
            \\      float v = rk[e];
            \\      if (bidx == 0xFFFFFFFFu || (!metal::isnan(v) && (metal::isnan(best) || v > best))) {{ best = v; bidx = e; }}
            \\    }}
            \\    const bool has_ord = (bidx != 0xFFFFFFFFu && !metal::isnan(best));
            \\    float gmax = simd_max(has_ord ? best : -INFINITY);
            \\    const bool any_ord = simd_any(has_ord);
            \\    uint cand = any_ord ? ((has_ord && best == gmax) ? bidx : 0xFFFFFFFFu) : bidx;
            \\    uint gidx = metal::min(simd_min(cand), uint(NE - 1));
            \\    if (lane == r) myidx = gidx;
            \\    if ((gidx & 31u) == lane) {{
            \\      const uint slot_idx = gidx >> 5;
            \\      if (slot_idx < 32u) picked_lo |= (1u << slot_idx); else picked_hi |= (1u << (slot_idx - 32u));
            \\    }}
            \\  }}
            \\  float w = 0.0f;
            \\  if (all_ninf) {{
            \\    if (lane < uint(NK)) w = 1.0f / float(NK);
            \\  }} else {{
            \\    if (lane < uint(NK)) {{
            \\      w = MR_RND(fast::exp(MR_LD(logits, rbase + myidx, LT_DT) - smax) * snorm, TOUT_DT);
            \\    }}
            \\    float tot = 0.0f;
            \\    for (int j = 0; j < NK; ++j) tot = MR_RND(simd_shuffle(w, ushort(j)) + tot, TOUT_DT);
            \\    const float denom = MR_RND(tot, TOUT_DT);
            \\    w = (denom > 0.0f) ? (w / denom) : ((lane < uint(NK)) ? (1.0f / float(NK)) : 0.0f);
            \\  }}
            \\  if (lane < uint(NK)) {{
            \\    inds[(size_t)row * (size_t)NK + lane] = myidx;
            \\    MR_ST(scores, (size_t)row * (size_t)NK + lane, w, TOUT_DT);
            \\  }}
            \\}}
            \\{s}
        , .{
            if (gate) "threadgroup float gp[16];" else "",
            if (gate)
                \\  const uint GSG = (GK + 1023) / 1024;
                \\  if (tid >= 32 && tid < 32 * (1 + GSG)) {
                \\    const uint vs = tid / 32 - 1;
                \\    float4 c = 0.0f;
                \\    for (uint i = 0; i < 32; i += 8) {
                \\      const uint idx = vs * 1024 + lane * 8 + i * 32;
                \\      if (idx + 8 <= uint(GK)) {
                \\        for (uint j = 0; j < 8; j += 4) {
                \\          c += MR_LD4(gx, (size_t)row * (size_t)GK + idx + j, TX_DT) *
                \\               MR_LD4(gw, idx + j, TX_DT);
                \\        }
                \\      }
                \\    }
                \\    float ga = c[0] + c[1] + c[2] + c[3];
                \\    ga = simd_sum(ga);
                \\    if (lane == 0) gp[vs] = ga;
                \\  }
            else
                "",
            if (gate)
                \\  threadgroup_barrier(mem_flags::mem_threadgroup);
                \\  if (tid < 16) {
                \\    float gt = (tid < GSG) ? gp[tid] : 0.0f;
                \\    gt = simd_sum(gt);
                \\    if (tid == 0) MR_ST(glogit, row, gt, TOUT_DT);
                \\  }
            else
                "",
            if (gate)
                \\const uint GSG = (GK + 1023) / 1024;
                \\if (tid >= 32 && tid < 32 * (1 + GSG)) {
                \\  const uint vs = tid / 32 - 1;
                \\  float4 c = 0.0f;
                \\  for (uint i = 0; i < 32; i += 8) {
                \\    const uint idx = vs * 1024 + lane * 8 + i * 32;
                \\    if (idx + 8 <= uint(GK)) {
                \\      for (uint j = 0; j < 8; j += 4) {
                \\        c += MR_LD4(gx, (size_t)row * (size_t)GK + idx + j, TX_DT) *
                \\             MR_LD4(gw, idx + j, TX_DT);
                \\      }
                \\    }
                \\  }
                \\  float ga = c[0] + c[1] + c[2] + c[3];
                \\  ga = simd_sum(ga);
                \\  if (lane == 0) gp[vs] = ga;
                \\}
            else
                "",
            if (gate)
                \\threadgroup_barrier(mem_flags::mem_threadgroup);
                \\if (tid < 16) {
                \\  float gt = (tid < GSG) ? gp[tid] : 0.0f;
                \\  gt = simd_sum(gt);
                \\  if (tid == 0) MR_ST(glogit, row, gt, TOUT_DT);
                \\}
            else
                "",
        });
    }
    return fc_macros ++ std.fmt.comptimePrint(
        \\uint row = thread_position_in_grid.y;
        \\uint tid = thread_position_in_threadgroup.x;
        \\uint lane = thread_index_in_simdgroup;
        \\
        \\threadgroup float rk[2048];
        \\{s}
        \\{s}
        \\size_t rbase = (size_t)row * (size_t)NE;
        \\for (uint e = tid; e < NE; e += TG) {{
        \\{s}
        \\}}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\{s}
        \\// Selection runs on simdgroup 0 only: K rounds of "max, then mask".
        \\// simd_min over the candidate indices makes the tie-break the LOWEST
        \\// expert id, so the pick is a pure function of the keys.
        \\if (tid < 32) {{
        \\  uint picked_lo = 0u, picked_hi = 0u;
        \\{s}
        \\{s}
        \\  uint myidx = 0;
        \\  for (uint r = 0; r < uint(NK); ++r) {{
        \\    float best = -INFINITY;
        \\    uint bidx = 0xFFFFFFFFu;
        \\    for (uint s = 0u, e = lane; e < uint(NE); ++s, e += 32u) {{
        \\      const bool is_picked = (s < 32u) ? ((picked_lo & (1u << s)) != 0u) : ((picked_hi & (1u << (s - 32u))) != 0u);
        \\      if (is_picked) continue;
        \\      float v = rk[e];
        \\      if (bidx == 0xFFFFFFFFu || (!metal::isnan(v) && (metal::isnan(best) || v > best))) {{ best = v; bidx = e; }}
        \\    }}
        \\    const bool has_ord = (bidx != 0xFFFFFFFFu && !metal::isnan(best));
        \\    float gmax = simd_max(has_ord ? best : -INFINITY);
        \\    const bool any_ord = simd_any(has_ord);
        \\    uint cand = any_ord ? ((has_ord && best == gmax) ? bidx : 0xFFFFFFFFu) : bidx;
        \\    uint gidx = metal::min(simd_min(cand), uint(NE - 1));
        \\    if (lane == r) myidx = gidx;
        \\    if ((gidx & 31u) == lane) {{
        \\      const uint slot_idx = gidx >> 5;
        \\      if (slot_idx < 32u) picked_lo |= (1u << slot_idx); else picked_hi |= (1u << (slot_idx - 32u));
        \\    }}
        \\  }}
        \\
        \\  float w = 0.0f;
        \\  if (lane < uint(NK)) {{
        \\{s}
        \\  }}
        \\  // MLX's `row_reduce_small` owns an 8-wide row in ONE thread and
        \\  // folds it in ASCENDING order in the reduce's accumulator type —
        \\  // which for a bf16 input is bf16, rounding after every add. A simd
        \\  // butterfly over the same values is a different number.
        \\  float tot = 0.0f;
        \\{s}
        \\{s}
        \\  if (lane < NK) {{
        \\    inds[(size_t)row * (size_t)NK + lane] = myidx;
        \\    MR_ST(scores, (size_t)row * (size_t)NK + lane, w, TOUT_DT);
        \\  }}
        \\}}
        \\{s}
    , .{
        if (grouped)
            "threadgroup float rw[2048];\nthreadgroup float gs[32];"
        else if (sigmoid)
            "threadgroup float rw[2048];"
        else
            "",
        if (gate) "threadgroup float gp[16];" else "",
        if (sigmoid)
            // MLX's `Sigmoid` unary op, verbatim (unary_ops.h): the two-sided
            // form, not 1/(1+exp(-x)) — they differ in the last ulp. `exp` is
            // spelled PRECISE because copying upstream's TEXT is not copying
            // its ARITHMETIC: MLX's metallib is built `-fno-fast-math`
            // (kernels/CMakeLists.txt), so its bare `metal::exp` is the precise
            // one, while this source is JIT-compiled at MathMode::Safe where
            // the same spelling lowers to the fast variant. Measured 13.8% of
            // 1M random f32 sigmoids 1 ulp apart, and 6.1% of the routing
            // weights that come out of them; precise is 0/1M. The softmax arm
            // below spells `fast::exp` for the mirror-image reason (softmax.h
            // asks for fast explicitly). Costs ~1% of the kernel at an 8192-row
            // prefill width and nothing measurable at decode.
            \\  float l = MR_LD(logits, rbase + e, LT_DT);
            \\  float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(l)));
            \\  float sg = (l < 0.0f) ? sy : (1.0f - sy);
            \\  rk[e] = sg + MR_LD(bias, e, BT_DT);
            \\  rw[e] = sg;
        else
            \\  rk[e] = MR_LD(logits, rbase + e, LT_DT);
        ,
        if (gate)
            // MLX's `dot_product` for a bf16/f16 [1,K]x[K,1] matmul, reproduced lane for lane: one
            // virtual simdgroup per 1024 elements, a float4 accumulator over four strided 8-element
            // chunks, then c0+c1+c2+c3 and a simd_sum. Any other order changes the rounded logit.
            \\const uint GSG = (GK + 1023) / 1024;
            \\if (tid >= 32 && tid < 32 * (1 + GSG)) {
            \\  const uint vs = tid / 32 - 1;
            \\  float4 c = 0.0f;
            \\  for (uint i = 0; i < 32; i += 8) {
            \\    const uint idx = vs * 1024 + lane * 8 + i * 32;
            \\    if (idx + 8 <= uint(GK)) {
            \\      for (uint j = 0; j < 8; j += 4) {
            \\        c += float4(*reinterpret_cast<const device metal::vec<TX, 4>*>(gx + (size_t)row * (size_t)GK + idx + j)) *
            \\             float4(*reinterpret_cast<const device metal::vec<TX, 4>*>(gw + idx + j));
            \\      }
            \\    }
            \\  }
            \\  float ga = c[0] + c[1] + c[2] + c[3];
            \\  ga = simd_sum(ga);
            \\  if (lane == 0) gp[vs] = ga;
            \\}
        else
            "",
        if (grouped)
            // The group limit (`group_limited_topk` shape). One lane per group scores
            // it by the SUM OF ITS TOP TWO biased experts, then TOPKG rounds pick the
            // surviving groups into `keep_mask`, and experts outside `keep_mask` are
            // pre-marked ineligible in `picked_lo`/`picked_hi` rather than overwritten
            // with a finite penalty (proof/dsv41-route/MoeRouterInvariants.lean:
            // penalty_hazard, route_winner).
            \\  for (uint g = lane; g < uint(NG); g += 32u) {
            \\    float m1 = -INFINITY, m2 = -INFINITY;
            \\    for (uint j = 0; j < uint(GSZ); ++j) {
            \\      float v = rk[g * uint(GSZ) + j];
            \\      if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) { m2 = v; }
            \\    }
            \\    gs[g] = m1 + m2;
            \\  }
            \\  simdgroup_barrier(mem_flags::mem_threadgroup);
            \\  uint keep_mask = 0u;
            \\  for (uint r = 0; r < uint(TOPKG); ++r) {
            \\    float best = -INFINITY;
            \\    uint bidx = 0xFFFFFFFFu;
            \\    for (uint g = lane; g < uint(NG); g += 32u) {
            \\      if ((keep_mask & (1u << g)) != 0u) continue;
            \\      float v = gs[g];
            \\      if (bidx == 0xFFFFFFFFu || (!metal::isnan(v) && (metal::isnan(best) || v > best))) { best = v; bidx = g; }
            \\    }
            \\    const bool has_ord = (bidx != 0xFFFFFFFFu && !metal::isnan(best));
            \\    float gmax = simd_max(has_ord ? best : -INFINITY);
            \\    const bool any_ord = simd_any(has_ord);
            \\    uint cand = any_ord ? ((has_ord && best == gmax) ? bidx : 0xFFFFFFFFu) : bidx;
            \\    uint gidx = metal::min(simd_min(cand), uint(NG - 1));
            \\    keep_mask |= (1u << gidx);
            \\  }
            \\  for (uint s = 0u, e = lane; e < uint(NE); ++s, e += 32u) {
            \\    if ((keep_mask & (1u << (e / uint(GSZ)))) == 0u) {
            \\      if (s < 32u) picked_lo |= (1u << s); else picked_hi |= (1u << (s - 32u));
            \\    }
            \\  }
        else
            "",
        if (sigmoid)
            ""
        else
            // MLX's `softmax_single_row`, reduction tree included. It launches
            // ceil(NE/4) threads, each summing FOUR consecutive elements in
            // order, then one `simd_sum` per simdgroup, then a final `simd_sum`
            // over the per-simdgroup partials sitting in lanes 0..SIMDS-1 with
            // zeros above. Emulating those virtual threads 32 at a time
            // reproduces the identical butterfly on identical values, which is
            // what makes the rounded bf16 probability bit-equal; a plain
            // strided sum over the same data was 1 ulp off on real inputs.
            \\  const int VT = (NE + 3) / 4;
            \\  const int SIMDS = (VT + 31) / 32;
            \\  float lane_max = -INFINITY;
            \\  for (int g = 0; g < SIMDS; ++g) {
            \\    int vt = g * 32 + int(lane);
            \\    float m = -INFINITY;
            \\    for (int i = 0; i < 4; ++i) {
            \\      int e = vt * 4 + i;
            \\      if (e < NE) m = metal::max(m, rk[e]);
            \\    }
            \\    float mg = simd_max(m);
            \\    if (int(lane) == g) lane_max = mg;
            \\  }
            \\  float smax = simd_max(lane_max);
            \\  float lane_sum = 0.0f;
            \\  for (int g = 0; g < SIMDS; ++g) {
            \\    int vt = g * 32 + int(lane);
            \\    float acc = 0.0f;
            \\    for (int i = 0; i < 4; ++i) {
            \\      int e = vt * 4 + i;
            \\      acc += (e < NE) ? fast::exp(rk[e] - smax) : 0.0f;
            \\    }
            \\    float pg = simd_sum(acc);
            \\    if (int(lane) == g) lane_sum = pg;
            \\  }
            \\  float snorm = 1.0f / simd_sum(lane_sum);
        ,
        if (sigmoid)
            \\    w = rw[myidx];
        else
            // softmax(...) writes probabilities in the OUTPUT dtype, so the
            // per-expert rounding happens here, before the top-K sum.
            \\    w = MR_RND(fast::exp(MR_LD(logits, rbase + myidx, LT_DT) - smax) * snorm, TOUT_DT);
        ,
        if (sigmoid)
            // The chain sums FLOAT32 sigmoid scores, so the accumulator is
            // float — but still ascending, still sequential.
            \\  for (int j = 0; j < NK; ++j) tot += simd_shuffle(w, ushort(j));
        else
            \\  for (int j = 0; j < NK; ++j) tot = MR_RND(simd_shuffle(w, ushort(j)) + tot, TOUT_DT);
        ,
        if (sigmoid)
            \\  if (NORM != 0 && NK > 1) {
            \\    w = w / (tot + 1e-20f);
            \\  }
            \\  // `scale` is a 0-dim array, which MLX binds as `const constant
            \\  // float&` — a reference, not a subscriptable pointer.
            \\  w = w * scale;
        else
            // `sum` over the K probabilities lands back in the output dtype
            // before the divide, exactly as mlx_sum_axis + mlx_divide do.
            \\  w = w / MR_RND(tot, TOUT_DT);
        ,
        if (gate)
            // MLX folds the per-simdgroup sums with a second simd_sum over 16 lanes, zeros past the last.
            \\threadgroup_barrier(mem_flags::mem_threadgroup);
            \\if (tid < 16) {
            \\  float gt = (tid < GSG) ? gp[tid] : 0.0f;
            \\  gt = simd_sum(gt);
            \\  if (tid == 0) glogit[row] = TOUT(gt);
            \\}
        else
            "",
    });
}

pub const ROUTER_SOURCES = [4][:0]const u8{ moeRouterSource(.softmax), moeRouterSource(.sigmoid_bias), moeRouterSource(.sigmoid_bias_grouped), moeRouterSource(.softmax_gate) };
const ROUTER_NAMES = [4][*:0]const u8{ "sushi_moe_router_softmax", "sushi_moe_router_sigmoid", "sushi_moe_router_sigmoid_grouped", "sushi_moe_router_softmax_gate" };
var router_kernels: [4]?mlx.mlx_fast_metal_kernel = @splat(null);

fn getMoeRouterKernel(mode: RouterMode) !mlx.mlx_fast_metal_kernel {
    const mi: usize = @backingInt(mode);
    if (router_kernels[mi]) |k| return k;
    const softmax_inputs = [_][*:0]const u8{"logits"};
    const gate_inputs = [_][*:0]const u8{ "logits", "gx", "gw" };
    const sigmoid_inputs = [_][*:0]const u8{ "logits", "bias", "scale" };
    const input_names: []const [*:0]const u8 = switch (mode) {
        .softmax => &softmax_inputs,
        .softmax_gate => &gate_inputs,
        .sigmoid_bias, .sigmoid_bias_grouped => &sigmoid_inputs,
    };
    const plain_outputs = [_][*:0]const u8{ "inds", "scores" };
    const gate_outputs = [_][*:0]const u8{ "inds", "scores", "glogit" };
    const output_names: []const [*:0]const u8 = if (mode == .softmax_gate) &gate_outputs else &plain_outputs;
    const in_vec = mlx.mlx_vector_string_new_data(input_names.ptr, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(output_names.ptr, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        ROUTER_NAMES[mi],
        in_vec,
        out_vec,
        ROUTER_SOURCES[mi],
        "",
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    router_kernels[mi] = kernel;
    return kernel;
}

/// Threads per row. Selection needs a full simdgroup; phase 1 wants enough
/// threads to cover the expert row without a long strided loop.
fn moeRouterThreadGroup(num_experts: c_int) c_int {
    const rounded = @divTrunc(num_experts + 31, 32) * 32;
    return @max(@as(c_int, 32), @min(@as(c_int, 256), rounded));
}

/// Everything the cached kernel config bakes in. A mismatch re-arms it.
/// Full-shape component for cached metal-kernel config keys. A cached config
/// bakes the OUTPUT SHAPES (and grid) of the call that built it, so the key
/// must carry the caller's actual dims: keying on a PRODUCT (rows, n) collides
/// across layouts with equal element counts and hands the colliding caller an
/// output labeled with the FIRST caller's shape. Live 2026-07-29:
/// a MoE-layer SwiGLU at a 16-token hot-cache-restore prefill is (1,16,512) =
/// 8192 elements — the same count/rank/dtype as a dense mlp_only layer at
/// decode (1,1,8192) — and the mislabeled activation killed the server in the
/// dense down-proj matmul. Every cached config key whose config bakes an
/// input-derived shape uses this instead of derived products.
pub const ShapeKey = struct {
    dims: [8]c_int = @splat(0),
    len: u8 = 0,
    pub fn from(sh: []const c_int) ShapeKey {
        var key = ShapeKey{};
        for (sh, 0..) |d, i| key.dims[i] = d;
        key.len = @intCast(sh.len);
        return key;
    }
};

const RouterCfgKey = struct {
    shape: ShapeKey,
    k: c_int,
    out_dtype: mlx.mlx_dtype,
    norm: bool,
    scale: f32,
    n_group: c_int = 0,
    topk_group: c_int = 0,
    gate_k: c_int = 0,
    gate_dtype: mlx.mlx_dtype = .bfloat16,
};
const RouterCfgSlot = struct {
    cfg: mlx.mlx_fast_metal_kernel_config = .{ .ctx = null },
    key: RouterCfgKey = std.mem.zeroes(RouterCfgKey),
};
var router_cfg_cache: [4]RouterCfgSlot = .{ .{}, .{}, .{}, .{} };

var route_scales: @import("sushi_exl3").side_cache.SideCache(f32, 1) = .{};

pub fn prepareSharedCache(s: mlx.mlx_stream, v: f32) !void {
    const side: u1 = @intFromBool(mlx.engine.isStream(s));
    if (route_scales.get(side, v) != null) return;
    const scope = mlx.engine.enter(s);
    defer scope.end();
    _ = try route_scales.put(side, v, mlx.mlx_array_new_float(v));
}

/// The route scale as an array of the stream's side: a cached array belongs to the side that made it.
fn routeScale(s: mlx.mlx_stream, v: f32) !mlx.mlx_array {
    const side: u1 = @intFromBool(mlx.engine.isStream(s));
    return route_scales.get(side, v) orelse route_scales.put(side, v, mlx.mlx_array_new_float(v));
}

pub var moe_router_fused_override: ?bool = null;
var moe_router_engaged: bool = false;

pub fn moeRouterFusedEnabled() bool {
    return moe_router_fused_override orelse true;
}

/// The shared-expert gate's logit folded into a softmax router: 1..32 `x` rows and the flat weight vector `w`.
pub const RouterGate = struct { x: mlx.mlx_array, w: mlx.mlx_array };

/// One-kernel replacement for `moeRoutingChain` / `sigmoidBiasRoutingChain`.
/// Returns null when the geometry or dtype is outside the supported set, so
/// every caller keeps its chain fallback.
pub fn moeRouterTopK(
    s: mlx.mlx_stream,
    logits: mlx.mlx_array,
    bias: mlx.mlx_array,
    k: c_int,
    mode: RouterMode,
    route_norm: bool,
    route_scale: f32,
    out_dtype: mlx.mlx_dtype,
    n_group: c_int,
    topk_group: c_int,
) !?Trunk.MoeRouting {
    return moeRouterTopKGate(s, logits, bias, k, mode, route_norm, route_scale, out_dtype, n_group, topk_group, null);
}

pub fn moeRouterTopKGate(
    s: mlx.mlx_stream,
    logits: mlx.mlx_array,
    bias: mlx.mlx_array,
    k: c_int,
    mode_in: RouterMode,
    route_norm: bool,
    route_scale: f32,
    out_dtype: mlx.mlx_dtype,
    n_group: c_int,
    topk_group: c_int,
    gate: ?RouterGate,
) !?Trunk.MoeRouting {
    if (!moeRouterFusedEnabled()) return null;
    const mode: RouterMode = if (gate != null and mode_in == .softmax) .softmax_gate else mode_in;
    const sigmoid_mode = mode == .sigmoid_bias or mode == .sigmoid_bias_grouped;
    const lsh = mlx.getShape(logits);
    if (lsh.len < 1 or lsh.len > 4) return null;
    const num_experts = lsh[lsh.len - 1];
    if (num_experts < k or num_experts > ROUTER_MAX_EXPERTS) return null;
    if (k < 1 or k > 32) return null;
    // Nonnegative finite scale keeps sigmoid weights in [0, scale] and avoids NaN cache keys
    // (proof/dsv41-route/MoeRouterInvariants.lean: negative_scale, sigmoid_route_bounds).
    if (!std.math.isFinite(route_scale) or route_scale < 0.0) return null;
    const ldt = mlx.mlx_array_dtype(logits);
    if (ldt != .bfloat16 and ldt != .float16 and ldt != .float32) return null;
    if (sigmoid_mode and bias.ctx == null) return null;
    if (mode == .sigmoid_bias_grouped) {
        // One lane per group, one bit per group in the keep mask, and a group
        // score that is a top-2 sum. Anything outside that declines to the
        // composed chain rather than computing a different model.
        if (n_group <= 1 or n_group > 32) return null;
        if (topk_group <= 0 or topk_group > n_group) return null;
        if (@rem(num_experts, n_group) != 0) return null;
        const group_size = @divExact(num_experts, n_group);
        if (group_size < 2) return null;
        // Strict group exclusion requires surviving groups to hold at least k experts
        // (proof/dsv41-route/MoeRouterInvariants.lean: capacity_hazard, route_winner).
        if (k > topk_group * group_size) return null;
    }

    var rows: c_int = 1;
    for (lsh[0 .. lsh.len - 1]) |d| rows *= d;
    if (rows < 1) return null;

    const base_tg = moeRouterThreadGroup(num_experts);
    // Bit-equality holds per row with MLX's one-block 512-thread `dot_product` (`mtp_dense_rows`,
    // rows 1..32), and each 1024 elements of it needs a simdgroup besides the selecting one.
    var gate_k: c_int = 0;
    var gate_dtype: mlx.mlx_dtype = .bfloat16;
    var tg: c_int = base_tg;
    if (gate) |gt| {
        const wn = mlx.mlx_array_size(gt.w);
        gate_dtype = mlx.mlx_array_dtype(gt.x);
        if (rows > 32 or wn == 0 or wn > 16384 or wn % 8 != 0 or mlx.mlx_array_size(gt.x) != @as(usize, @intCast(rows)) * wn) return null;
        if ((gate_dtype != .bfloat16 and gate_dtype != .float16) or mlx.mlx_array_dtype(gt.w) != gate_dtype or out_dtype != gate_dtype) return null;
        const gsg: c_int = @intCast((wn + 1023) / 1024);
        if (@divTrunc(base_tg, 32) - 1 < gsg) return null;
        gate_k = @intCast(wn);
        if (mode == .softmax_gate and num_experts <= 256) tg = @min(base_tg, 32 * (1 + gsg));
    } else if (mode == .softmax and num_experts <= 256) {
        tg = 32;
    }

    // The whole point of the kernel is to spend ONE dispatch where the chain
    // spent a dozen; rebuilding the config every call would just move that cost
    // to the CPU side (measured +0.16 ms of graph-build per token on a 40-layer MoE).
    // A model's routing geometry is fixed, so one cached config per mode covers
    // decode, and prefill re-arms it once per width.
    const key = RouterCfgKey{
        .shape = ShapeKey.from(lsh),
        .k = k,
        .out_dtype = out_dtype,
        .norm = route_norm,
        .scale = route_scale,
        .n_group = n_group,
        .topk_group = topk_group,
        .gate_k = gate_k,
        .gate_dtype = gate_dtype,
    };
    const slot = &router_cfg_cache[@backingInt(mode)];
    if (slot.cfg.ctx == null or !std.meta.eql(slot.key, key)) {
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        // Outputs keep the caller's leading dims with the expert axis replaced by K.
        var out_shape: [4]c_int = undefined;
        for (lsh[0 .. lsh.len - 1], 0..) |d, i| out_shape[i] = d;
        out_shape[lsh.len - 1] = k;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &out_shape, lsh.len, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &out_shape, lsh.len, out_dtype));
        if (mode == .softmax_gate) {
            var gate_shape = out_shape;
            gate_shape[lsh.len - 1] = 1;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &gate_shape, lsh.len, out_dtype));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GK", gate_k));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "TX", gate_dtype));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, tg, rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "TOUT", out_dtype));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NE", num_experts));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NK", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "TG", tg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NORM", @intFromBool(route_norm)));
        if (mode == .sigmoid_bias_grouped) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NG", n_group));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GSZ", @divExact(num_experts, n_group)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "TOPKG", topk_group));
        }
        if (slot.cfg.ctx != null) _ = mlx.mlx_fast_metal_kernel_config_free(slot.cfg);
        slot.* = .{ .cfg = config, .key = key };
    }
    const config = slot.cfg;

    const softmax_inputs = [_]mlx.mlx_array{logits};
    const gate_inputs = [_]mlx.mlx_array{ logits, if (gate) |gt| gt.x else logits, if (gate) |gt| gt.w else logits };
    const sigmoid = mode == .sigmoid_bias or mode == .sigmoid_bias_grouped;
    const sigmoid_inputs = [_]mlx.mlx_array{ logits, bias, if (sigmoid) try routeScale(s, route_scale) else logits };
    const inputs_arr: []const mlx.mlx_array = switch (mode) {
        .softmax => &softmax_inputs,
        .softmax_gate => &gate_inputs,
        .sigmoid_bias, .sigmoid_bias_grouped => &sigmoid_inputs,
    };
    const inputs_vec = mlx.mlx_vector_array_new_data(inputs_arr.ptr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);

    const kernel = try getMoeRouterKernel(mode);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, config, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != (if (mode == .softmax_gate) @as(usize, 3) else 2)) return error.MetalKernelBadOutputCount;

    var inds = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(inds);
    try mlx.check(mlx.mlx_vector_array_get(&inds, outputs_vec, 0));
    var scores = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(scores);
    try mlx.check(mlx.mlx_vector_array_get(&scores, outputs_vec, 1));
    var gate_logit = mlx.mlx_array{ .ctx = null };
    errdefer _ = mlx.mlx_array_free(gate_logit);
    if (mode == .softmax_gate) {
        gate_logit = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&gate_logit, outputs_vec, 2));
    }

    if (!moe_router_engaged) {
        moe_router_engaged = true;
        log.info("[moe] fused router kernel engaged: mode={s} E={d} K={d} tg={d}\n", .{ @tagName(mode), num_experts, k, tg });
    }
    return .{ .inds = inds, .norm_scores = scores, .gate_logit = gate_logit };
}

test "fused MoE router reproduces the softmax routing chain's top-K and beats its weights" {
    try mlx.requireGpu();
    // Selection is discrete: a different expert set is a different model, so
    // the ids are asserted EXACTLY against an fp64 host reference. The weights
    // follow the kernel rule — no worse than the fp64 reference, never
    // kernel-vs-kernel equality (the chain rounds a full bf16 softmax; the
    // kernel rounds once).
    const s = mlx.gpuStream();
    const allocator = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xC0FFEE11);
    const rnd = prng.random();
    moe_router_fused_override = true;
    defer moe_router_fused_override = null;

    const ROWS: c_int = 5;
    const E: c_int = 256;
    const K: c_int = 8;
    const n: usize = @intCast(ROWS * E);

    const buf = try allocator.alloc(f32, n);
    defer allocator.free(buf);
    // Spread wide enough that a bf16 round-trip leaves the top-K boundary
    // unambiguous; ties there would make "the chain's set" undefined, not wrong.
    for (buf, 0..) |*v, i| v.* = (rnd.float(f32) - 0.5) * 8.0 + @as(f32, @floatFromInt(i % 7)) * 0.011;
    const lsh = [_]c_int{ ROWS, E };
    const l32 = mlx.mlx_array_new_data(buf.ptr, &lsh, 2, .float32);
    defer _ = mlx.mlx_array_free(l32);
    var lbf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lbf);
    try mlx.check(mlx.mlx_astype(&lbf, l32, .bfloat16, s));

    // The kernel and the reference must see the SAME bf16 values.
    const host = try allocator.alloc(f32, n);
    defer allocator.free(host);
    try testReadF32(lbf, host, s);

    const fused = (try moeRouterTopK(s, lbf, .{ .ctx = null }, K, .softmax, true, 1.0, .bfloat16, 0, 0)) orelse
        return error.FusedRouterDeclined;
    defer _ = mlx.mlx_array_free(fused.inds);
    defer _ = mlx.mlx_array_free(fused.norm_scores);
    const chain = try moeRoutingChain(lbf, K, s);
    defer _ = mlx.mlx_array_free(chain.inds);
    defer _ = mlx.mlx_array_free(chain.norm_scores);

    const kn: usize = @intCast(ROWS * K);
    const f_ids = try allocator.alloc(f32, kn);
    defer allocator.free(f_ids);
    const c_ids = try allocator.alloc(f32, kn);
    defer allocator.free(c_ids);
    const f_w = try allocator.alloc(f32, kn);
    defer allocator.free(f_w);
    const c_w = try allocator.alloc(f32, kn);
    defer allocator.free(c_w);
    try testReadF32(fused.inds, f_ids, s);
    try testReadF32(chain.inds, c_ids, s);
    try testReadF32(fused.norm_scores, f_w, s);
    try testReadF32(chain.norm_scores, c_w, s);

    const keys = try allocator.alloc(f64, @intCast(E));
    defer allocator.free(keys);
    var ref_ids: [8]usize = undefined;
    var fused_err: f64 = 0;
    var chain_err: f64 = 0;
    for (0..@intCast(ROWS)) |r| {
        const row = host[r * @as(usize, @intCast(E)) ..][0..@intCast(E)];
        for (row, 0..) |v, i| keys[i] = @floatCast(v);
        routerRefRow(keys, @intCast(K), &ref_ids);

        // Exact ids, in the kernel's descending-key order.
        for (0..@intCast(K)) |j| {
            try testing.expectEqual(ref_ids[j], @as(usize, @intFromFloat(f_ids[r * @as(usize, @intCast(K)) + j])));
        }
        // The chain's order is argpartition's, so compare it as a SET.
        var chain_set: [8]usize = undefined;
        for (0..@intCast(K)) |j| chain_set[j] = @intFromFloat(c_ids[r * @as(usize, @intCast(K)) + j]);
        std.mem.sort(usize, &chain_set, {}, std.sort.asc(usize));
        var ref_sorted = ref_ids;
        std.mem.sort(usize, &ref_sorted, {}, std.sort.asc(usize));
        try testing.expectEqualSlices(usize, &ref_sorted, &chain_set);

        // fp64 reference weights: softmax over the selected logits.
        var denom: f64 = 0;
        var num: [8]f64 = undefined;
        for (0..@intCast(K)) |j| {
            num[j] = @exp(keys[ref_ids[j]] - keys[ref_ids[0]]);
            denom += num[j];
        }
        for (0..@intCast(K)) |j| {
            const want = num[j] / denom;
            const got = f_w[r * @as(usize, @intCast(K)) + j];
            fused_err = @max(fused_err, @abs(want - @as(f64, got)));
            // Chain rows are in argpartition order — find this id's slot.
            var slot: usize = 0;
            while (slot < @as(usize, @intCast(K))) : (slot += 1) {
                if (@as(usize, @intFromFloat(c_ids[r * @as(usize, @intCast(K)) + slot])) == ref_ids[j]) break;
            }
            const chain_got = c_w[r * @as(usize, @intCast(K)) + slot];
            chain_err = @max(chain_err, @abs(want - @as(f64, chain_got)));
            // BIT equality with the chain: the kernel replicates the chain's
            // arithmetic, and anything else is a different model (a live A/B on
            // a live A/B diverged at token ~80 when it did not).
            try testing.expectEqual(chain_got, got);
        }
    }
    try testing.expect(fused_err <= chain_err);
}

test "fused MoE router breaks ties on the lowest expert id at every width and mode" {
    try mlx.requireGpu();
    // Duplicated keys put ties inside the top-K, across lanes and within one
    // lane's strided slice; the pick must stay lowest-index-first.
    const s = mlx.gpuStream();
    const allocator = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x71E5_0001);
    const rnd = prng.random();
    moe_router_fused_override = true;
    defer moe_router_fused_override = null;

    const widths = [_]c_int{ 100, 256, 512, 2048 };
    const modes = [_]RouterMode{ .softmax, .sigmoid_bias };
    const ROWS: c_int = 48;
    const K: c_int = 8;
    for (modes) |mode| for (widths) |E| {
        const ne: usize = @intCast(E);
        const n: usize = @as(usize, @intCast(ROWS)) * ne;
        const buf = try allocator.alloc(f32, n);
        defer allocator.free(buf);
        for (buf) |*v| v.* = @floatFromInt(rnd.uintLessThan(u32, 5));
        const lsh = [_]c_int{ ROWS, E };
        const l32 = mlx.mlx_array_new_data(buf.ptr, &lsh, 2, .float32);
        defer _ = mlx.mlx_array_free(l32);
        const zeros = try allocator.alloc(f32, ne);
        defer allocator.free(zeros);
        @memset(zeros, 0);
        const bsh = [_]c_int{E};
        const bias = mlx.mlx_array_new_data(zeros.ptr, &bsh, 1, .float32);
        defer _ = mlx.mlx_array_free(bias);

        const fused = (try moeRouterTopK(s, l32, bias, K, mode, true, 1.0, .float32, 0, 0)) orelse
            return error.FusedRouterDeclined;
        defer _ = mlx.mlx_array_free(fused.inds);
        defer _ = mlx.mlx_array_free(fused.norm_scores);
        const ids = try allocator.alloc(f32, @as(usize, @intCast(ROWS)) * 8);
        defer allocator.free(ids);
        try testReadF32(fused.inds, ids, s);

        const keys = try allocator.alloc(f64, ne);
        defer allocator.free(keys);
        var ref_ids: [8]usize = undefined;
        for (0..@intCast(ROWS)) |r| {
            for (buf[r * ne ..][0..ne], 0..) |v, i| keys[i] = v;
            routerRefRow(keys, 8, &ref_ids);
            for (0..8) |j| try testing.expectEqual(ref_ids[j], @as(usize, @intFromFloat(ids[r * 8 + j])));
        }
    };
}

test "fused softmax router folds the shared-expert gate dot bit-identically to the matmul it replaces" {
    try mlx.requireGpu();
    // The dot rides the router's idle simdgroups in MLX's own `dot_product` order; the cancelling
    // +-2^16 terms make any other summation order change the bf16 result.
    const s = mlx.gpuStream();
    const allocator = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x6A7E_0002);
    const rnd = prng.random();
    moe_router_fused_override = true;
    defer moe_router_fused_override = null;

    const E: c_int = 512;
    const K: c_int = 10;
    const GK: usize = 2560;
    const bf = struct {
        fn f(buf: []const f32, shape: []const c_int, st: mlx.mlx_stream) !mlx.mlx_array {
            const a32 = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
            defer _ = mlx.mlx_array_free(a32);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, a32, .bfloat16, st));
            return out;
        }
    }.f;
    const lbuf = try allocator.alloc(f32, @intCast(E));
    defer allocator.free(lbuf);
    const xbuf = try allocator.alloc(f32, GK);
    defer allocator.free(xbuf);
    const wbuf = try allocator.alloc(f32, GK);
    defer allocator.free(wbuf);

    for (0..300) |_| {
        for (lbuf) |*v| v.* = (rnd.float(f32) - 0.5) * 8.0;
        for (xbuf) |*v| v.* = (rnd.float(f32) - 0.5) * 4.0;
        for (wbuf) |*v| v.* = (rnd.float(f32) - 0.5) * 0.4;
        for (0..3) |_| {
            const i = rnd.uintLessThan(usize, GK);
            const j = rnd.uintLessThan(usize, GK);
            if (i == j) continue;
            xbuf[i] = 65536.0;
            wbuf[i] = 1.0;
            xbuf[j] = -65536.0;
            wbuf[j] = 1.0;
        }
        const logits = try bf(lbuf, &.{ 1, E }, s);
        defer _ = mlx.mlx_array_free(logits);
        const x = try bf(xbuf, &.{ 1, 1, @intCast(GK) }, s);
        defer _ = mlx.mlx_array_free(x);
        const w_row = try bf(wbuf, &.{ 1, @intCast(GK) }, s);
        defer _ = mlx.mlx_array_free(w_row);
        const w_t = try transposeBf16Weight(w_row, s);
        defer _ = mlx.mlx_array_free(w_t);
        var w_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_flat);
        try mlx.check(mlx.mlx_reshape(&w_flat, w_t, &[_]c_int{@intCast(GK)}, 1, s));
        var w_vec = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_vec);
        try mlx.check(mlx.mlx_contiguous(&w_vec, w_flat, false, s));

        const want = try qmatmulBits(x, w_t, .{ .ctx = null }, .{ .ctx = null }, 0, 0, .affine, s);
        defer _ = mlx.mlx_array_free(want);
        const plain = (try moeRouterTopK(s, logits, .{ .ctx = null }, K, .softmax, true, 1.0, .bfloat16, 0, 0)) orelse
            return error.FusedRouterDeclined;
        defer _ = mlx.mlx_array_free(plain.inds);
        defer _ = mlx.mlx_array_free(plain.norm_scores);
        const gated = (try moeRouterTopKGate(s, logits, .{ .ctx = null }, K, .softmax, true, 1.0, .bfloat16, 0, 0, .{ .x = x, .w = w_vec })) orelse
            return error.FusedRouterDeclined;
        defer _ = mlx.mlx_array_free(gated.inds);
        defer _ = mlx.mlx_array_free(gated.norm_scores);
        defer _ = mlx.mlx_array_free(gated.gate_logit);
        try testing.expect(gated.gate_logit.ctx != null);

        var a: [1]f32 = undefined;
        var b: [1]f32 = undefined;
        try testReadF32(want, &a, s);
        try testReadF32(gated.gate_logit, &b, s);
        try testing.expectEqual(@as(u32, @bitCast(a[0])), @as(u32, @bitCast(b[0])));
        var pi: [10]f32 = undefined;
        var gi: [10]f32 = undefined;
        var ps: [10]f32 = undefined;
        var gs: [10]f32 = undefined;
        try testReadF32(plain.inds, &pi, s);
        try testReadF32(gated.inds, &gi, s);
        try testReadF32(plain.norm_scores, &ps, s);
        try testReadF32(gated.norm_scores, &gs, s);
        try testing.expectEqualSlices(f32, &pi, &gi);
        try testing.expectEqualSlices(f32, &ps, &gs);
    }
}

test "the router declines the gate fold when it has no idle simdgroups or the dot leaves MLX's single-block shape" {
    const s = mlx.gpuStream();
    moe_router_fused_override = true;
    defer moe_router_fused_override = null;
    const ones = struct {
        fn f(n: c_int, st: mlx.mlx_stream) !mlx.mlx_array {
            var o = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(o);
            try mlx.check(mlx.mlx_ones(&o, &[_]c_int{n}, 1, .bfloat16, st));
            return o;
        }
    }.f;
    const small = try ones(32, s);
    defer _ = mlx.mlx_array_free(small);
    const wide = try ones(512, s);
    defer _ = mlx.mlx_array_free(wide);
    const x2560 = try ones(2560, s);
    defer _ = mlx.mlx_array_free(x2560);
    const x2564 = try ones(2564, s);
    defer _ = mlx.mlx_array_free(x2564);
    const x20000 = try ones(20000, s);
    defer _ = mlx.mlx_array_free(x20000);
    // 32 experts: one simdgroup, none left for the dot.
    try testing.expect((try moeRouterTopKGate(s, small, .{ .ctx = null }, 4, .softmax, true, 1.0, .bfloat16, 0, 0, .{ .x = x2560, .w = x2560 })) == null);
    // K not a multiple of 8, and K past one 512-thread block of MLX's kernel.
    try testing.expect((try moeRouterTopKGate(s, wide, .{ .ctx = null }, 4, .softmax, true, 1.0, .bfloat16, 0, 0, .{ .x = x2564, .w = x2564 })) == null);
    try testing.expect((try moeRouterTopKGate(s, wide, .{ .ctx = null }, 4, .softmax, true, 1.0, .bfloat16, 0, 0, .{ .x = x20000, .w = x20000 })) == null);
}

test "moeRouterThreadGroup keeps a full simdgroup and caps at 256" {
    try testing.expectEqual(@as(c_int, 32), moeRouterThreadGroup(8));
    try testing.expectEqual(@as(c_int, 32), moeRouterThreadGroup(32));
    try testing.expectEqual(@as(c_int, 64), moeRouterThreadGroup(33));
    try testing.expectEqual(@as(c_int, 128), moeRouterThreadGroup(128));
    try testing.expectEqual(@as(c_int, 256), moeRouterThreadGroup(256));
    try testing.expectEqual(@as(c_int, 256), moeRouterThreadGroup(2048));
}

test "moeRoutingChain produces top-K indices and renormalized softmax weights" {
    const s = mlx.gpuStream();

    // Two rows of router logits over 6 experts. Top-2 of each row is unambiguous:
    //   row 0: experts {0, 3} (logits 10 and 5)
    //   row 1: experts {1, 4} (logits 10 and 5)
    const n_rows: c_int = 2;
    const n_exp: c_int = 6;
    const k: c_int = 2;
    const data = [_]f32{
        10.0, 0.0,  0.0, 5.0, 0.0, 0.0,
        0.0,  10.0, 0.0, 0.0, 5.0, 0.0,
    };
    const shape = [_]c_int{ n_rows, n_exp };
    const logits = mlx.mlx_array_new_data(&data, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(logits);

    const routed = try moeRoutingChain(logits, k, s);
    defer _ = mlx.mlx_array_free(routed.inds);
    defer _ = mlx.mlx_array_free(routed.norm_scores);

    // Shape check (cheap, no data read needed).
    {
        const inds_shape = mlx.getShape(routed.inds);
        try testing.expectEqual(@as(usize, 2), inds_shape.len);
        try testing.expectEqual(n_rows, inds_shape[0]);
        try testing.expectEqual(k, inds_shape[1]);
        const sc_shape = mlx.getShape(routed.norm_scores);
        try testing.expectEqual(@as(usize, 2), sc_shape.len);
        try testing.expectEqual(n_rows, sc_shape[0]);
        try testing.expectEqual(k, sc_shape[1]);
    }

    // To verify top-K correctness without reading non-contiguous slice memory
    // directly, gather the original logits at the selected indices: gathered[i,j]
    // == logits[i, inds[i,j]]. Then sum across K — for our fixture, the top-2
    // logits in each row are {10, 5}, so the per-row sum must be 15.
    var gathered = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gathered);
    try mlx.check(mlx.mlx_take_along_axis(&gathered, logits, routed.inds, -1, s));
    var gathered_sum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gathered_sum);
    try mlx.check(mlx.mlx_sum_axis(&gathered_sum, gathered, -1, false, s));

    // norm_scores must sum to 1 along K (verifies the renormalize step).
    var scores_sum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores_sum);
    try mlx.check(mlx.mlx_sum_axis(&scores_sum, routed.norm_scores, -1, false, s));

    {
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        _ = mlx.mlx_vector_array_append_value(ev, gathered_sum);
        _ = mlx.mlx_vector_array_append_value(ev, scores_sum);
        try mlx.check(mlx.mlx_eval(ev));
    }

    // gathered_sum and scores_sum are 1D outputs of sum_axis (contiguous).
    const gs = mlx.mlx_array_data_float32(gathered_sum) orelse return error.InvalidDtype;
    const ss = mlx.mlx_array_data_float32(scores_sum) orelse return error.InvalidDtype;
    const tol: f32 = 1e-3;
    try testing.expect(@abs(gs[0] - 15.0) < tol);
    try testing.expect(@abs(gs[1] - 15.0) < tol);
    try testing.expect(@abs(ss[0] - 1.0) < tol);
    try testing.expect(@abs(ss[1] - 1.0) < tol);
}

test "moeRoutingChainOn picks on the selection logits and weights the picked experts by the plain logits' softmax" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    // Expert 0 leads on the logits but is penalized in the selection, as an expert the cache lacks is.
    const logits_host = [_]f32{ 3.0, 2.9, 2.8, -5.0 };
    const select_host = [_]f32{ 2.0, 2.9, 2.8, -5.0 };
    const shape = [_]c_int{ 1, 4 };
    const logits = mlx.mlx_array_new_data(&logits_host, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(logits);
    const select = mlx.mlx_array_new_data(&select_host, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(select);
    const routed = try moeRoutingChainOn(logits, select, 2, s);
    defer _ = mlx.mlx_array_free(routed.inds);
    defer _ = mlx.mlx_array_free(routed.norm_scores);
    var ids: [2]f32 = undefined;
    var weights: [2]f32 = undefined;
    var ids_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids_f);
    try mlx.check(mlx.mlx_astype(&ids_f, routed.inds, .float32, s));
    try testReadF32(ids_f, &ids, s);
    try testReadF32(routed.norm_scores, &weights, s);
    const e1 = @exp(@as(f64, 2.9));
    const e2 = @exp(@as(f64, 2.8));
    for (ids, weights) |id, w| {
        const want: f64 = switch (@as(usize, @intFromFloat(id))) {
            1 => e1 / (e1 + e2),
            2 => e2 / (e1 + e2),
            else => return error.TestUnexpectedResult,
        };
        try testing.expectApproxEqAbs(@as(f32, @floatCast(want)), w, 1e-6);
    }
    try testing.expect(ids[0] != ids[1]);
}

test "a route scale the engine's pool refuses is an error and is not kept: the next call makes it" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was);
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    defer route_scales.drop(1);
    defer mlx.engine.fault.disarm();
    var said: [256]u8 = undefined;
    route_scales.drop(1);
    mlx.engine.fault.arm(1);
    try expectError(error.HostArrayRefused, routeScale(es, 2.5));
    _ = mlx.takeError(&said);
    mlx.engine.fault.disarm();
    const a = try routeScale(es, 2.5);
    try std.testing.expect(a.ctx != null);
    try std.testing.expect(!mlx.errorPending());
}

test "softmax_gate multi-row matches mtp_dense_rows and single-row routing bit-for-bit across rows 1..16" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    moe_router_fused_override = true;
    defer moe_router_fused_override = null;
    const allocator = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x50F76A7E);
    const rnd = prng.random();
    const mtp_dense_rows = @import("mtp_dense_rows.zig");

    const E: c_int = 512;
    const K: c_int = 10;
    const GK: usize = 2560;
    const bf = struct {
        fn f(buf: []const f32, shape: []const c_int, st: mlx.mlx_stream) !mlx.mlx_array {
            const a32 = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
            defer _ = mlx.mlx_array_free(a32);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, a32, .bfloat16, st));
            return out;
        }
    }.f;

    const wbuf = try allocator.alloc(f32, GK);
    defer allocator.free(wbuf);
    for (wbuf) |*v| v.* = (rnd.float(f32) - 0.5) * 0.4;

    for ([_]mlx.mlx_stream{ mlx.gpuStream(), mlx.engine.stream() }) |s| {
        const scope = mlx.engine.enter(s);
        defer scope.end();
        const w_row = try bf(wbuf, &.{ 1, @intCast(GK) }, s);
        defer _ = mlx.mlx_array_free(w_row);
        try mlx.check(mlx.mlx_array_eval(w_row));
        const w_t = try transposeBf16Weight(w_row, s);
        defer _ = mlx.mlx_array_free(w_t);
        try mlx.check(mlx.mlx_array_eval(w_t));
        var w_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_flat);
        try mlx.check(mlx.mlx_reshape(&w_flat, w_t, &[_]c_int{@intCast(GK)}, 1, s));
        var w_vec = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_vec);
        try mlx.check(mlx.mlx_contiguous(&w_vec, w_flat, false, s));

        for ([_]c_int{ 1, 2, 3, 4, 8, 16 }) |rows| {
            const lbuf = try allocator.alloc(f32, @intCast(rows * E));
            defer allocator.free(lbuf);
            const xbuf = try allocator.alloc(f32, @as(usize, @intCast(rows)) * GK);
            defer allocator.free(xbuf);
            for (lbuf) |*v| v.* = (rnd.float(f32) - 0.5) * 8.0;
            for (xbuf) |*v| v.* = (rnd.float(f32) - 0.5) * 4.0;
            const logits = try bf(lbuf, &.{ 1, rows, E }, s);
            defer _ = mlx.mlx_array_free(logits);
            const x = try bf(xbuf, &.{ 1, rows, @intCast(GK) }, s);
            defer _ = mlx.mlx_array_free(x);

            const want_gate = (try mtp_dense_rows.matmul(s, x, w_t)) orelse return error.MtpDenseDeclined;
            defer _ = mlx.mlx_array_free(want_gate);
            const plain = (try moeRouterTopK(s, logits, .{ .ctx = null }, K, .softmax, true, 1.0, .bfloat16, 0, 0)) orelse
                return error.FusedRouterDeclined;
            defer _ = mlx.mlx_array_free(plain.inds);
            defer _ = mlx.mlx_array_free(plain.norm_scores);
            const gated = (try moeRouterTopKGate(s, logits, .{ .ctx = null }, K, .softmax, true, 1.0, .bfloat16, 0, 0, .{ .x = x, .w = w_vec })) orelse
                return error.FusedRouterDeclined;
            defer _ = mlx.mlx_array_free(gated.inds);
            defer _ = mlx.mlx_array_free(gated.norm_scores);
            defer _ = mlx.mlx_array_free(gated.gate_logit);

            try testing.expectEqualSlices(c_int, &.{ 1, rows, 1 }, mlx.getShape(gated.gate_logit));
            const a = try allocator.alloc(f32, @intCast(rows));
            defer allocator.free(a);
            const b = try allocator.alloc(f32, @intCast(rows));
            defer allocator.free(b);
            try testReadF32(want_gate, a, s);
            try testReadF32(gated.gate_logit, b, s);
            for (a, b) |av, bv| try testing.expectEqual(@as(u32, @bitCast(av)), @as(u32, @bitCast(bv)));

            const pi = try allocator.alloc(f32, @intCast(rows * K));
            defer allocator.free(pi);
            const gi = try allocator.alloc(f32, @intCast(rows * K));
            defer allocator.free(gi);
            const ps = try allocator.alloc(f32, @intCast(rows * K));
            defer allocator.free(ps);
            const gs = try allocator.alloc(f32, @intCast(rows * K));
            defer allocator.free(gs);
            try testReadF32(plain.inds, pi, s);
            try testReadF32(gated.inds, gi, s);
            try testReadF32(plain.norm_scores, ps, s);
            try testReadF32(gated.norm_scores, gs, s);
            try testing.expectEqualSlices(f32, pi, gi);
            try testing.expectEqualSlices(f32, ps, gs);
        }
    }
}

test "register-resident softmax and softmax_gate (NE <= 256) match chain and gate matmul bit-for-bit" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    moe_router_fused_override = true;
    defer moe_router_fused_override = null;

    const allocator = testing.allocator;
    const mtp_dense_rows = @import("mtp_dense_rows.zig");
    var prng = std.Random.DefaultPrng.init(0x2560_BEEF);
    const rnd = prng.random();

    const castArr = struct {
        fn f(buf: []const f32, shape: []const c_int, dt: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
            const a32 = try mlx.newData(buf.ptr, shape, .float32);
            defer _ = mlx.mlx_array_free(a32);
            if (dt == .float32) {
                var out = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(out);
                try mlx.check(mlx.mlx_astype(&out, a32, .float32, st));
                return out;
            }
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, a32, dt, st));
            return out;
        }
    }.f;

    // 1. Edge widths crossing the 128-expert boundary + odd widths + NE=256 on both MLX and Cooler.
    const edge_cases = [_]struct { e: c_int, k: c_int }{
        .{ .e = 1, .k = 1 },
        .{ .e = 32, .k = 4 },
        .{ .e = 100, .k = 8 },
        .{ .e = 128, .k = 8 },
        .{ .e = 129, .k = 8 },
        .{ .e = 255, .k = 8 },
        .{ .e = 256, .k = 8 },
    };
    for ([_]mlx.mlx_stream{ mlx.gpuStream(), mlx.engine.stream() }) |s| {
        const scope = mlx.engine.enter(s);
        defer scope.end();

        for (edge_cases) |tc| {
            const rows: c_int = 3;
            const ne: usize = @intCast(tc.e);
            const nk: usize = @intCast(tc.k);
            const n: usize = @intCast(rows * tc.e);
            const buf = try allocator.alloc(f32, n);
            defer allocator.free(buf);
            // Distinct keys so argpartition's top-K set is unambiguous.
            for (buf, 0..) |*v, i| v.* = (rnd.float(f32) - 0.5) * 6.0 + @as(f32, @floatFromInt(i % 13)) * 0.017;

            const lbf = try castArr(buf, &.{ rows, tc.e }, .bfloat16, s);
            defer _ = mlx.mlx_array_free(lbf);

            const fused = (try moeRouterTopK(s, lbf, .{ .ctx = null }, tc.k, .softmax, true, 1.0, .bfloat16, 0, 0)) orelse
                return error.FusedRouterDeclined;
            defer _ = mlx.mlx_array_free(fused.inds);
            defer _ = mlx.mlx_array_free(fused.norm_scores);
            const chain = try moeRoutingChain(lbf, tc.k, s);
            defer _ = mlx.mlx_array_free(chain.inds);
            defer _ = mlx.mlx_array_free(chain.norm_scores);

            const kn: usize = @intCast(rows * tc.k);
            const f_ids = try allocator.alloc(f32, kn);
            defer allocator.free(f_ids);
            const c_ids = try allocator.alloc(f32, kn);
            defer allocator.free(c_ids);
            const f_w = try allocator.alloc(f32, kn);
            defer allocator.free(f_w);
            const c_w = try allocator.alloc(f32, kn);
            defer allocator.free(c_w);
            const host = try allocator.alloc(f32, n);
            defer allocator.free(host);
            try testReadF32(lbf, host, s);
            try testReadF32(fused.inds, f_ids, s);
            try testReadF32(chain.inds, c_ids, s);
            try testReadF32(fused.norm_scores, f_w, s);
            try testReadF32(chain.norm_scores, c_w, s);

            const keys = try allocator.alloc(f64, ne);
            defer allocator.free(keys);
            const ref_ids = try allocator.alloc(usize, nk);
            defer allocator.free(ref_ids);
            for (0..@intCast(rows)) |r| {
                for (host[r * ne ..][0..ne], 0..) |v, i| keys[i] = @floatCast(v);
                routerRefRow(keys, nk, ref_ids);
                for (0..nk) |j| {
                    try testing.expectEqual(ref_ids[j], @as(usize, @intFromFloat(f_ids[r * nk + j])));
                    var slot: usize = 0;
                    while (slot < nk) : (slot += 1) {
                        if (@as(usize, @intFromFloat(c_ids[r * nk + slot])) == ref_ids[j]) break;
                    }
                    try testing.expect(slot < nk);
                    try testing.expectEqual(@as(u32, @bitCast(c_w[r * nk + slot])), @as(u32, @bitCast(f_w[r * nk + j])));
                }
            }
        }

        // 2. Ties across lanes and within 4-element chunks at NE = 128, 129, 256.
        for ([_]c_int{ 128, 129, 256 }) |E| {
            const ne: usize = @intCast(E);
            const rows: c_int = 8;
            const buf = try allocator.alloc(f32, @as(usize, @intCast(rows)) * ne);
            defer allocator.free(buf);
            for (buf) |*v| v.* = @floatFromInt(rnd.uintLessThan(u32, 4));
            const l32 = try castArr(buf, &.{ rows, E }, .float32, s);
            defer _ = mlx.mlx_array_free(l32);
            const fused = (try moeRouterTopK(s, l32, .{ .ctx = null }, 8, .softmax, true, 1.0, .float32, 0, 0)) orelse
                return error.FusedRouterDeclined;
            defer _ = mlx.mlx_array_free(fused.inds);
            defer _ = mlx.mlx_array_free(fused.norm_scores);
            const ids = try allocator.alloc(f32, @as(usize, @intCast(rows)) * 8);
            defer allocator.free(ids);
            try testReadF32(fused.inds, ids, s);
            const keys = try allocator.alloc(f64, ne);
            defer allocator.free(keys);
            var ref_ids: [8]usize = undefined;
            for (0..@intCast(rows)) |r| {
                for (buf[r * ne ..][0..ne], 0..) |v, i| keys[i] = v;
                routerRefRow(keys, 8, &ref_ids);
                for (0..8) |j| try testing.expectEqual(ref_ids[j], @as(usize, @intFromFloat(ids[r * 8 + j])));
            }
        }

        // 3. softmax_gate at NE=256, NK=8, GK=2048 (tg=96) across rows 1..16 with cancelling terms.
        const E: c_int = 256;
        const K: c_int = 8;
        const GK: usize = 2048;
        const wbuf = try allocator.alloc(f32, GK);
        defer allocator.free(wbuf);
        for (wbuf) |*v| v.* = (rnd.float(f32) - 0.5) * 0.4;
        const w_row = try castArr(wbuf, &.{ 1, @intCast(GK) }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(w_row);
        try mlx.check(mlx.mlx_array_eval(w_row));
        const w_t = try transposeBf16Weight(w_row, s);
        defer _ = mlx.mlx_array_free(w_t);
        try mlx.check(mlx.mlx_array_eval(w_t));
        var w_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_flat);
        try mlx.check(mlx.mlx_reshape(&w_flat, w_t, &[_]c_int{@intCast(GK)}, 1, s));
        var w_vec = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_vec);
        try mlx.check(mlx.mlx_contiguous(&w_vec, w_flat, false, s));

        for ([_]c_int{ 1, 2, 4, 8, 16 }) |rows| {
            const lbuf = try allocator.alloc(f32, @intCast(rows * E));
            defer allocator.free(lbuf);
            const xbuf = try allocator.alloc(f32, @as(usize, @intCast(rows)) * GK);
            defer allocator.free(xbuf);
            for (lbuf) |*v| v.* = (rnd.float(f32) - 0.5) * 8.0;
            for (xbuf) |*v| v.* = (rnd.float(f32) - 0.5) * 4.0;
            xbuf[7] = 65536.0;
            xbuf[1031] = -65536.0;
            const logits = try castArr(lbuf, &.{ 1, rows, E }, .bfloat16, s);
            defer _ = mlx.mlx_array_free(logits);
            const x = try castArr(xbuf, &.{ 1, rows, @intCast(GK) }, .bfloat16, s);
            defer _ = mlx.mlx_array_free(x);

            const want_gate = (try mtp_dense_rows.matmul(s, x, w_t)) orelse return error.MtpDenseDeclined;
            defer _ = mlx.mlx_array_free(want_gate);
            const plain = (try moeRouterTopK(s, logits, .{ .ctx = null }, K, .softmax, true, 1.0, .bfloat16, 0, 0)) orelse
                return error.FusedRouterDeclined;
            defer _ = mlx.mlx_array_free(plain.inds);
            defer _ = mlx.mlx_array_free(plain.norm_scores);
            const gated = (try moeRouterTopKGate(s, logits, .{ .ctx = null }, K, .softmax, true, 1.0, .bfloat16, 0, 0, .{ .x = x, .w = w_vec })) orelse
                return error.FusedRouterDeclined;
            defer _ = mlx.mlx_array_free(gated.inds);
            defer _ = mlx.mlx_array_free(gated.norm_scores);
            defer _ = mlx.mlx_array_free(gated.gate_logit);

            const a = try allocator.alloc(f32, @intCast(rows));
            defer allocator.free(a);
            const b = try allocator.alloc(f32, @intCast(rows));
            defer allocator.free(b);
            try testReadF32(want_gate, a, s);
            try testReadF32(gated.gate_logit, b, s);
            for (a, b) |av, bv| try testing.expectEqual(@as(u32, @bitCast(av)), @as(u32, @bitCast(bv)));

            try testing.expect(try test_support.qsaArraysAllEqual(plain.inds, gated.inds, s));
            try testing.expect(try test_support.qsaArraysAllEqual(plain.norm_scores, gated.norm_scores, s));
        }
    }
}

test "fused MoE router guards capacity, losing-group penalty, all -inf softmax, and scale sign (MoeRouterInvariants.lean)" {
    try mlx.requireGpu();
    // Proof-anchored regression test for proof/dsv41-route/MoeRouterInvariants.lean:
    // capacity_hazard, penalty_hazard, negative_scale, sigmoid_route_bounds, and
    // exhausted finite candidates on both NE <= 256 and NE > 256 softmax paths.
    const s = mlx.gpuStream();
    moe_router_fused_override = true;
    defer moe_router_fused_override = null;

    const zeros4 = [_]f32{ 0, 0, 0, 0 };
    const l4 = mlx.mlx_array_new_data(&zeros4, &[_]c_int{ 1, 4 }, 2, .float32);
    defer _ = mlx.mlx_array_free(l4);
    const b4 = mlx.mlx_array_new_data(&zeros4, &[_]c_int{4}, 1, .float32);
    defer _ = mlx.mlx_array_free(b4);

    // 1. capacity_hazard: E=4, n_group=2, topk_group=1, k=3 exceeds surviving capacity (2) -> decline.
    try testing.expect((try moeRouterTopK(s, l4, b4, 3, .sigmoid_bias_grouped, true, 1.0, .float32, 2, 1)) == null);

    // 2. negative_scale / non-finite scale -> decline; scale 0.0 -> accepted with zero weights.
    for ([_]f32{ -1.0, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad_scale| {
        try testing.expect((try moeRouterTopK(s, l4, b4, 1, .sigmoid_bias, true, bad_scale, .float32, 0, 0)) == null);
    }
    {
        const z = (try moeRouterTopK(s, l4, b4, 1, .sigmoid_bias, true, 0.0, .float32, 0, 0)) orelse
            return error.FusedRouterDeclined;
        defer _ = mlx.mlx_array_free(z.inds);
        defer _ = mlx.mlx_array_free(z.norm_scores);
        var zw: [1]f32 = undefined;
        try testReadF32(z.norm_scores, &zw, s);
        try testing.expectEqual(@as(f32, 0.0), zw[0]);
    }

    // 3. penalty_hazard: E=4, groups=2, kept=1, bias=-10001.5 -> group 0 wins and losing group 1 never promoted.
    {
        const deep_bias = [_]f32{ -10001.5, -10001.5, -10001.5, -10001.5 };
        const bd = mlx.mlx_array_new_data(&deep_bias, &[_]c_int{4}, 1, .float32);
        defer _ = mlx.mlx_array_free(bd);
        const r1 = (try moeRouterTopK(s, l4, bd, 1, .sigmoid_bias_grouped, true, 1.0, .float32, 2, 1)) orelse
            return error.FusedRouterDeclined;
        defer _ = mlx.mlx_array_free(r1.inds);
        defer _ = mlx.mlx_array_free(r1.norm_scores);
        var id1: [1]f32 = undefined;
        var w1: [1]f32 = undefined;
        try testReadF32(r1.inds, &id1, s);
        try testReadF32(r1.norm_scores, &w1, s);
        try testing.expectEqual(@as(f32, 0.0), id1[0]);
        try testing.expectEqual(@as(f32, 0.5), w1[0]);

        const r2 = (try moeRouterTopK(s, l4, bd, 2, .sigmoid_bias_grouped, true, 1.0, .float32, 2, 1)) orelse
            return error.FusedRouterDeclined;
        defer _ = mlx.mlx_array_free(r2.inds);
        defer _ = mlx.mlx_array_free(r2.norm_scores);
        var id2: [2]f32 = undefined;
        try testReadF32(r2.inds, &id2, s);
        try testing.expectEqualSlices(f32, &.{ 0.0, 1.0 }, &id2);
    }

    // 4. Exhausted finite candidates on softmax (both NE <= 256 register path and NE > 256 threadgroup path):
    //    no NaN from -inf - (-inf) and distinct lowest-index IDs instead of repeated clamped NE-1.
    const ninf = -std.math.inf(f32);
    {
        const l2_data = [_]f32{ ninf, ninf };
        const l2 = mlx.mlx_array_new_data(&l2_data, &[_]c_int{ 1, 2 }, 2, .float32);
        defer _ = mlx.mlx_array_free(l2);
        const res = (try moeRouterTopK(s, l2, .{ .ctx = null }, 2, .softmax, true, 1.0, .float32, 0, 0)) orelse
            return error.FusedRouterDeclined;
        defer _ = mlx.mlx_array_free(res.inds);
        defer _ = mlx.mlx_array_free(res.norm_scores);
        var ids: [2]f32 = undefined;
        var ws: [2]f32 = undefined;
        try testReadF32(res.inds, &ids, s);
        try testReadF32(res.norm_scores, &ws, s);
        try testing.expectEqualSlices(f32, &.{ 0.0, 1.0 }, &ids);
        try testing.expectEqualSlices(f32, &.{ 0.5, 0.5 }, &ws);
    }
    {
        const l4_mix = [_]f32{ 1.0, ninf, ninf, ninf };
        const lm = mlx.mlx_array_new_data(&l4_mix, &[_]c_int{ 1, 4 }, 2, .float32);
        defer _ = mlx.mlx_array_free(lm);
        const res = (try moeRouterTopK(s, lm, .{ .ctx = null }, 3, .softmax, true, 1.0, .float32, 0, 0)) orelse
            return error.FusedRouterDeclined;
        defer _ = mlx.mlx_array_free(res.inds);
        defer _ = mlx.mlx_array_free(res.norm_scores);
        var ids: [3]f32 = undefined;
        var ws: [3]f32 = undefined;
        try testReadF32(res.inds, &ids, s);
        try testReadF32(res.norm_scores, &ws, s);
        try testing.expectEqualSlices(f32, &.{ 0.0, 1.0, 2.0 }, &ids);
        try testing.expectEqualSlices(f32, &.{ 1.0, 0.0, 0.0 }, &ws);
    }
    {
        var l260_data: [260]f32 = @splat(ninf);
        const l260 = mlx.mlx_array_new_data(&l260_data, &[_]c_int{ 1, 260 }, 2, .float32);
        defer _ = mlx.mlx_array_free(l260);
        const res = (try moeRouterTopK(s, l260, .{ .ctx = null }, 2, .softmax, true, 1.0, .float32, 0, 0)) orelse
            return error.FusedRouterDeclined;
        defer _ = mlx.mlx_array_free(res.inds);
        defer _ = mlx.mlx_array_free(res.norm_scores);
        var ids: [2]f32 = undefined;
        var ws: [2]f32 = undefined;
        try testReadF32(res.inds, &ids, s);
        try testReadF32(res.norm_scores, &ws, s);
        try testing.expectEqualSlices(f32, &.{ 0.0, 1.0 }, &ids);
        try testing.expectEqualSlices(f32, &.{ 0.5, 0.5 }, &ws);
    }
}

test "splithunt: fused MoE router must not blind finite experts or emit duplicate IDs when lane-0 candidate is NaN" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    moe_router_fused_override = true;
    defer moe_router_fused_override = null;

    const nan = std.math.nan(f32);

    // 1. NE=4, K=2: all 4 experts sit in lane 0. Slot 0 = NaN sets best = NaN via `bidx == 0xFFFFFFFFu`,
    //    blinding slots 1..3 (10.0, 5.0, 1.0) and clamping cand=0xFFFFFFFFu to NE-1=3 on EVERY round -> duplicate [3, 3]!
    {
        const l4_data = [_]f32{ nan, 10.0, 5.0, 1.0 };
        const l4 = mlx.mlx_array_new_data(&l4_data, &[_]c_int{ 1, 4 }, 2, .float32);
        defer _ = mlx.mlx_array_free(l4);
        const res = (try moeRouterTopK(s, l4, .{ .ctx = null }, 2, .softmax, true, 1.0, .float32, 0, 0)) orelse
            return error.FusedRouterDeclined;
        defer _ = mlx.mlx_array_free(res.inds);
        defer _ = mlx.mlx_array_free(res.norm_scores);
        var ids: [2]f32 = undefined;
        try testReadF32(res.inds, &ids, s);
        try testing.expect(ids[0] != ids[1]); // distinct expert IDs required
        try testing.expectEqualSlices(f32, &.{ 1.0, 2.0 }, &ids);
    }

    // 2. NE=8, K=2: expert 0 (NaN) in lane 0 blinds expert 1 (100.0) in lane 0, letting lane 1 (1.0) win!
    {
        const l8_data = [_]f32{ nan, 100.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0 };
        const l8 = mlx.mlx_array_new_data(&l8_data, &[_]c_int{ 1, 8 }, 2, .float32);
        defer _ = mlx.mlx_array_free(l8);
        const res = (try moeRouterTopK(s, l8, .{ .ctx = null }, 2, .softmax, true, 1.0, .float32, 0, 0)) orelse
            return error.FusedRouterDeclined;
        defer _ = mlx.mlx_array_free(res.inds);
        defer _ = mlx.mlx_array_free(res.norm_scores);
        var ids: [2]f32 = undefined;
        try testReadF32(res.inds, &ids, s);
        try testing.expectEqual(@as(f32, 1.0), ids[0]);
    }

    // 3. NE=260 (> 256 threadgroup path), K=2: lane 0's first slot e=0 is NaN, blinding e=32 (100.0) in lane 0!
    {
        var l260_data: [260]f32 = @splat(0.0);
        l260_data[0] = nan;
        l260_data[32] = 100.0;
        l260_data[1] = 1.0;
        const l260 = mlx.mlx_array_new_data(&l260_data, &[_]c_int{ 1, 260 }, 2, .float32);
        defer _ = mlx.mlx_array_free(l260);
        const res = (try moeRouterTopK(s, l260, .{ .ctx = null }, 2, .softmax, true, 1.0, .float32, 0, 0)) orelse
            return error.FusedRouterDeclined;
        defer _ = mlx.mlx_array_free(res.inds);
        defer _ = mlx.mlx_array_free(res.norm_scores);
        var ids: [2]f32 = undefined;
        try testReadF32(res.inds, &ids, s);
        try testing.expectEqual(@as(f32, 32.0), ids[0]);
    }

    // 4. sigmoid_bias_grouped NE=64, NG=2, TOPKG=1, K=2: bias[0]=NaN in lane 0 blinds expert 32 (in group 1 or same lane)!
    {
        var lg_data: [64]f32 = @splat(0.0);
        var bg_data: [64]f32 = @splat(0.0);
        bg_data[0] = nan;
        bg_data[32] = 100.0;
        lg_data[1] = 1.0;
        const lg = mlx.mlx_array_new_data(&lg_data, &[_]c_int{ 1, 64 }, 2, .float32);
        defer _ = mlx.mlx_array_free(lg);
        const bg = mlx.mlx_array_new_data(&bg_data, &[_]c_int{64}, 1, .float32);
        defer _ = mlx.mlx_array_free(bg);
        const res = (try moeRouterTopK(s, lg, bg, 2, .sigmoid_bias, true, 1.0, .float32, 0, 0)) orelse
            return error.FusedRouterDeclined;
        defer _ = mlx.mlx_array_free(res.inds);
        defer _ = mlx.mlx_array_free(res.norm_scores);
        var ids: [2]f32 = undefined;
        try testReadF32(res.inds, &ids, s);
        try testing.expectEqual(@as(f32, 32.0), ids[0]);
    }

    // 5. All-NaN NE=4, K=2: fallback still emits distinct lowest unpicked IDs [0, 1] (no duplicates).
    {
        const all_nan = [_]f32{ nan, nan, nan, nan };
        const ln = mlx.mlx_array_new_data(&all_nan, &[_]c_int{ 1, 4 }, 2, .float32);
        defer _ = mlx.mlx_array_free(ln);
        const res = (try moeRouterTopK(s, ln, .{ .ctx = null }, 2, .softmax, true, 1.0, .float32, 0, 0)) orelse
            return error.FusedRouterDeclined;
        defer _ = mlx.mlx_array_free(res.inds);
        defer _ = mlx.mlx_array_free(res.norm_scores);
        var ids: [2]f32 = undefined;
        try testReadF32(res.inds, &ids, s);
        try testing.expectEqualSlices(f32, &.{ 0.0, 1.0 }, &ids);
    }

    // 6. Grouped top-k (NG=2, TOPKG=1, K=2): group 0 has gs[0]=+inf+(-inf)=NaN, group 1 has finite score;
    //    group 1 must win cleanly rather than being blinded by NaN in lane 0.
    {
        var lg_data: [64]f32 = @splat(0.0);
        var bg_data: [64]f32 = @splat(-std.math.inf(f32));
        bg_data[0] = std.math.inf(f32); // group 0: m1=+inf, m2=-inf -> gs[0]=NaN
        bg_data[32] = 10.0; // group 1: finite
        bg_data[33] = 5.0;
        const lg = mlx.mlx_array_new_data(&lg_data, &[_]c_int{ 1, 64 }, 2, .float32);
        defer _ = mlx.mlx_array_free(lg);
        const bg = mlx.mlx_array_new_data(&bg_data, &[_]c_int{64}, 1, .float32);
        defer _ = mlx.mlx_array_free(bg);
        const res = (try moeRouterTopK(s, lg, bg, 2, .sigmoid_bias_grouped, true, 1.0, .float32, 2, 1)) orelse
            return error.FusedRouterDeclined;
        defer _ = mlx.mlx_array_free(res.inds);
        defer _ = mlx.mlx_array_free(res.norm_scores);
        var ids: [2]f32 = undefined;
        try testReadF32(res.inds, &ids, s);
        try testing.expectEqualSlices(f32, &.{ 32.0, 33.0 }, &ids);
    }
}
