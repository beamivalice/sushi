//! MoE router MSL kernel sources (src/moe_router.zig).
//! Pure MSL leaf — zero runtime Metal, MLX, or architecture imports.
const std = @import("std");

pub const RouterMode = enum(u8) { softmax = 0, softmax_gate = 1 };
pub fn moeRouterSource(comptime mode: RouterMode) [:0]const u8 {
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
pub const ROUTER_SOURCES = [2][:0]const u8{ moeRouterSource(.softmax), moeRouterSource(.softmax_gate) };
