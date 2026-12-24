//! Pure Metal source templates for EXL3 F16 / generic prefill GEMM, Hadamard prepare/finish,
//! SwiGLU middle preparation, and finish reduction. Zero host/MLX/policy/format imports.
const std = @import("std");

/// `metalReplaceAll` for a rewrite a kernel depends on: a pattern the source no longer holds is a
/// compile error, never a silently unchanged kernel.
pub fn metalReplaceFound(comptime source: []const u8, comptime old: []const u8, comptime replacement: []const u8) [:0]const u8 {
    @setEvalBranchQuota(1000000);
    if (comptime std.mem.indexOf(u8, source, old) == null) @compileError("kernel rewrite pattern not found: " ++ old);
    return metalReplaceAll(source, old, replacement);
}

pub fn metalReplaceAll(comptime source: []const u8, comptime old: []const u8, comptime replacement: []const u8) [:0]const u8 {
    @setEvalBranchQuota(200000);
    const at = comptime std.mem.indexOf(u8, source, old) orelse return source ++ "";
    return comptime source[0..at] ++ replacement ++ metalReplaceAll(source[at + old.len ..], old, replacement);
}

/// Where lane `lane`'s value of a 128-block lands in lane order: each 16-row tile keeps rows
/// (2q, 2q+1, 2q+8, 2q+9) at 4q..4q+3, the four a GEMV lane with `lane & 3 == q` reads.
pub const LANE_ORDER_SLOT = "((lane & 16u) + ((lane & 7u) >> 1u) * 4u + ((lane & 15u) >> 3u) * 2u + (lane & 1u))";

pub const GEMM_SORTED_SOURCE: [:0]const u8 =
    \\threadgroup float partial[2 * 256];
    \\uint ot = uint(threadgroup_position_in_grid.x);
    \\uint win = uint(threadgroup_position_in_grid.y);
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\uint lane = uint(thread_index_in_simdgroup);
    \\uint lid = uint(thread_index_in_threadgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_HW = N;
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\const uint start = wstarts[win];
    \\const uint n = wnlive[win];
    \\if (n == 0u || n > uint(WIN)) return;
    \\const uint pg = sg >> 1u;
    \\const uint th = sg & 1u;
    \\const uint first = th * 128u + lane * 4u;
    \\uint pos[4];
    \\uint irow[4];
    \\for (uint s = 0u; s < 4u; s++) {
    \\  const uint src = first + s;
    \\  const uint ln = src >> 3u;
    \\  const uint sl = src & 7u;
    \\  const uint prow = (ln & 3u) * 2u;
    \\  const uint col0 = ln >> 2u;
    \\  uint p;
    \\  switch (sl) {
    \\    case 0u: p = prow * 16u + col0; break;
    \\    case 1u: p = (prow + 1u) * 16u + col0; break;
    \\    case 2u: p = (prow + 8u) * 16u + col0; break;
    \\    case 3u: p = (prow + 9u) * 16u + col0; break;
    \\    case 4u: p = prow * 16u + col0 + 8u; break;
    \\    case 5u: p = (prow + 1u) * 16u + col0 + 8u; break;
    \\    case 6u: p = (prow + 8u) * 16u + col0 + 8u; break;
    \\    default: p = (prow + 9u) * 16u + col0 + 8u; break;
    \\  }
    \\  pos[s] = p;
    \\  irow[s] = p >> 4u;
    \\}
    \\uint row = start;
    \\const uint end = start + n;
    \\while (row < end) {
    \\const uint run0 = row;
    \\const uint eid = uint(eids[row]);
    \\uint run_end = row + 1u;
    \\while (run_end < end && uint(eids[run_end]) == eid) run_end++;
    \\const uint nlive = run_end - row;
    \\float4 acc[8][4];
    \\for (uint g = 0u; g < 8u; g++) {
    \\  acc[g][0] = float4(0.0f);
    \\  acc[g][1] = float4(0.0f);
    \\  acc[g][2] = float4(0.0f);
    \\  acc[g][3] = float4(0.0f);
    \\}
    \\  for (uint tk = pg; tk < IT; tk += 2u) {
    \\    const device uint* words = (const device uint*)(trellis + ((((size_t)eid * (size_t)IT + tk) * (size_t)OT + ot) * PACKED_HW));
    \\    const trellis_win wlo_v = trellis_pair_window(first, N);
    \\    const trellis_win whi_v = trellis_pair_window(first + 2u, N);
    \\    const ulong m0 = ((ulong)words[wlo_v.i0] << 32) | (ulong)words[wlo_v.i1];
    \\    const uint f0 = uint(m0 >> wlo_v.sh);
    \\    const ulong m1 = ((ulong)words[whi_v.i0] << 32) | (ulong)words[whi_v.i1];
    \\    const uint f1 = uint(m1 >> whi_v.sh);
    \\    const uint2 lo = uint2(f0 >> wlo_v.fresh, f0);
    \\    const uint2 hi = uint2(f1 >> whi_v.fresh, f1);
    \\    const float2 wlo = trellis_decode2(lo);
    \\    const float2 whi = trellis_decode2(hi);
    \\    const float4 wt = float4(wlo.x, wlo.y, whi.x, whi.y);
    \\    const uint ib = tk * TILE;
    \\    for (uint g = 0u; g < 8u; g++) {
    \\      if (g * 4u >= nlive) break;
    \\      const uint base_r = run0 + g * 4u;
    \\      for (uint s = 0u; s < 4u; s++) {
    \\        const size_t col = (size_t)(ib + irow[s]);
    \\        float4 a = float4(0.0f);
    \\        a.x = float(x[(size_t)base_r * (size_t)(IDIM) + col]);
    \\        if (g * 4u + 1u < nlive) a.y = float(x[(size_t)(base_r + 1u) * (size_t)(IDIM) + col]);
    \\        if (g * 4u + 2u < nlive) a.z = float(x[(size_t)(base_r + 2u) * (size_t)(IDIM) + col]);
    \\        if (g * 4u + 3u < nlive) a.w = float(x[(size_t)(base_r + 3u) * (size_t)(IDIM) + col]);
    \\        acc[g][s] = fma(a, float4(wt[s]), acc[g][s]);
    \\      }
    \\    }
    \\  }
    \\  for (uint g = 0u; g < 8u; g++) {
    \\    for (uint r = 0u; r < 4u; r++) {
    \\      const uint rr = g * 4u + r;
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      for (uint s = 0u; s < 4u; s++) {
    \\        partial[pg * 256u + pos[s]] = acc[g][s][r];
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      if (lid < 16u && rr < nlive) {
    \\        float sum = 0.0f;
    \\        for (uint pr = 0u; pr < 16u; pr++) {
    \\          const uint p = pr * 16u + lid;
    \\          sum += partial[p] + partial[256u + p];
    \\        }
    \\        y[(size_t)(run0 + rr) * (size_t)(ODIM) + ot * TILE + lid] = half(trellis_out(sum));
    \\      }
    \\    }
    \\  }
    \\  row = run_end;
    \\}
;

/// The simdgroup-matrix body's 8x8 fragment readers. A lane at fragment coordinate (fm, fn)
/// owns tile slot group g = 4*fm + fn/2: its pair j, slots (8g+2j, 8g+2j+1), is W^T block
/// (n half j>>1, k half j&1) at (fm, fn) and (fm, fn+1).
pub const GEMM_SIMDMAT_FRAGS: [:0]const u8 =
    \\#define SMAT_UNROLL _Pragma("clang loop unroll(full)")
    \\__attribute__((always_inline)) static inline uint smat_funnel(uint late, uint early, uint s) {
    \\  return uint(((ulong(early) << 32u) | ulong(late)) >> s);
    \\}
    \\template<uint N, bool Scaled = false>
    \\__attribute__((always_inline)) static inline half2 smat_pairh(uint2 cw) {
    \\  if constexpr (Scaled) return trellis_pairh(cw);
    \\  else return trellis_mma_pairh(cw);
    \\}
    \\template<uint N, bool Scaled = false>
    \\__attribute__((always_inline)) static inline half2 smat_pair(uint f, uint s0, uint s1) {
    \\  return smat_pairh<N, Scaled>(uint2(f >> s0, f >> s1));
    \\}
    \\// The group's weights 0..L come from one 32-bit funnel ending at weight L, the rest from
    \\// one ending at weight 7: L is the widest split whose first codeword still fits.
    \\static inline constexpr uint smat_split(uint N, uint max_span) {
    \\  return trellis_end(N, 7u) - trellis_end(N, 0u) <= max_span ? 7u : trellis_end(N, 5u) - trellis_end(N, 0u) <= max_span ? 5u : 3u;
    \\}
    \\template<uint N, bool Scaled = false>
    \\__attribute__((always_inline)) static inline void smat_group(const device uint *words, uint g, thread half2 *p) {
    \\  if constexpr (TRELLIS_LANE_FIRST == 1u) {
    \\    if constexpr (TRELLIS_WIDTH_N(N) == 18u) {
    \\      constexpr uint W = N / 2u;
    \\      constexpr uint low = W & (0u - W);
    \\      constexpr bool full = trellis_lane_sh(N, 1u) + 18u > 32u + (low < 32u ? low : 32u);
    \\      const ulong bits = trellis_window(words, (g + 1u)*W, W, full);
    \\      for (uint j = 0u; j < 4u; ++j) p[j] = smat_pairh<N, Scaled>(uint2(0u, uint(bits >> trellis_lane_sh(N, 2u*j+1u))));
    \\    } else if constexpr (N == 64u) {
    \\      const uint curr = words[g];
    \\      const uint prev = words[(g + 31u) & 31u];
    \\      p[0] = smat_pairh<N, Scaled>(uint2(0u, (prev << 8u) | (curr >> 24u)));
    \\      p[1] = smat_pairh<N, Scaled>(uint2(0u, curr >> 16u));
    \\      p[2] = smat_pairh<N, Scaled>(uint2(0u, curr >> 8u));
    \\      p[3] = smat_pairh<N, Scaled>(uint2(0u, curr));
    \\    } else if constexpr (N <= 42u) {
    \\      constexpr uint W = N / 2u;
    \\      const uint lo = uint(trellis_window(words, W * g + W, W, false));
    \\      p[0] = smat_pair<N, Scaled>(lo, 0u, W - trellis_end(N, 1u));
    \\      p[1] = smat_pair<N, Scaled>(lo, 0u, W - trellis_end(N, 3u));
    \\      p[2] = smat_pair<N, Scaled>(lo, 0u, W - trellis_end(N, 5u));
    \\      p[3] = smat_pair<N, Scaled>(lo, 0u, 0u);
    \\    } else {
    \\      constexpr uint W = N / 2u;
    \\      constexpr uint E = trellis_end(N, 5u);
    \\      const uint lo = uint(trellis_window(words, W * g + E, W, false));
    \\      const uint hi = uint(trellis_window(words, W * g + W, W, false));
    \\      p[0] = smat_pair<N, Scaled>(lo, 0u, E - trellis_end(N, 1u));
    \\      p[1] = smat_pair<N, Scaled>(lo, 0u, E - trellis_end(N, 3u));
    \\      p[2] = smat_pair<N, Scaled>(lo, 0u, 0u);
    \\      p[3] = smat_pair<N, Scaled>(hi, 0u, 0u);
    \\    }
    \\    return;
    \\  }
    \\  if constexpr (N == 64u) {
    \\    const uint cur = words[g];
    \\    const uint prev = words[(g + 31u) & 31u];
    \\    const uint hi = (cur >> 16u) | (prev << 16u);
    \\    p[0] = smat_pair<N, Scaled>(hi, 12u, 8u);
    \\    p[1] = smat_pair<N, Scaled>(hi, 4u, 0u);
    \\    p[2] = smat_pair<N, Scaled>(cur, 12u, 8u);
    \\    p[3] = smat_pair<N, Scaled>(cur, 4u, 0u);
    \\  } else if constexpr (N == 80u) {
    \\    const uint end = 40u * g + 40u;
    \\    const uint last = (end - 1u) >> 5u;
    \\    const uint prev = last - 1u;
    \\    const uint third = prev == 0u ? 39u : prev - 1u;
    \\    const uint s = (0u - end) & 31u;
    \\    const uint a = words[last], b = words[prev], c = words[third];
    \\    const ulong bits = as_type<ulong>(uint2(smat_funnel(a, b, s), smat_funnel(b, c, s)));
    \\    p[0] = smat_pairh<80u, Scaled>(uint2(uint(bits >> 35u), uint(bits >> 30u)));
    \\    p[1] = smat_pairh<80u, Scaled>(uint2(uint(bits >> 25u), uint(bits >> 20u)));
    \\    p[2] = smat_pairh<80u, Scaled>(uint2(uint(bits >> 15u), uint(bits >> 10u)));
    \\    p[3] = smat_pairh<80u, Scaled>(uint2(uint(bits >> 5u), uint(bits)));
    \\  } else if constexpr (trellis_end(N, 3u) - trellis_end(N, 0u) > 32u - TRELLIS_WIDTH_N(N) || N / 2u - trellis_end(N, 4u) > 32u - TRELLIS_WIDTH_N(N)) {
    \\    constexpr uint W = N / 2u;
    \\    const uint end = W * g + W;
    \\    const uint last = (end - 1u) >> 5u;
    \\    const uint prev = last == 0u ? W - 1u : last - 1u;
    \\    const uint third = prev == 0u ? W - 1u : prev - 1u;
    \\    const uint s = (0u - end) & 31u;
    \\    const uint a = words[last], b = words[prev], c = words[third];
    \\    const uint w0 = smat_funnel(a, b, s);
    \\    const uint w1 = smat_funnel(b, c, s);
    \\    if constexpr (trellis_lane_sh(N, 0u) + TRELLIS_WIDTH_N(N) <= 64u) {
    \\      const ulong bits = as_type<ulong>(uint2(w0, w1));
    \\      SMAT_UNROLL for (uint j = 0u; j < 4u; j++) {
    \\        p[j] = smat_pairh<N, Scaled>(uint2(uint(bits >> trellis_lane_sh(N, 2u * j)), uint(bits >> trellis_lane_sh(N, 2u * j + 1u))));
    \\      }
    \\    } else {
    \\      constexpr uint low = W & (0u - W);
    \\      constexpr bool need4 = trellis_lane_sh(N, 0u) + TRELLIS_WIDTH_N(N) > 64u + (low < 32u ? low : 32u);
    \\      const uint w2 = need4 ? smat_funnel(c, words[third == 0u ? W - 1u : third - 1u], s) : (c >> s);
    \\      const ulong b0 = as_type<ulong>(uint2(w0, w1));
    \\      const ulong b1 = as_type<ulong>(uint2(w1, w2));
    \\      SMAT_UNROLL for (uint j = 0u; j < 4u; j++) {
    \\        const uint sh0 = trellis_lane_sh(N, 2u * j);
    \\        const uint sh1 = trellis_lane_sh(N, 2u * j + 1u);
    \\        const uint c0 = sh0 <= 64u - TRELLIS_WIDTH_N(N) ? uint(b0 >> sh0) : uint(b1 >> (sh0 - 32u));
    \\        const uint c1 = sh1 <= 64u - TRELLIS_WIDTH_N(N) ? uint(b0 >> sh1) : uint(b1 >> (sh1 - 32u));
    \\        p[j] = smat_pairh<N, Scaled>(uint2(c0, c1));
    \\      }
    \\    }
    \\  } else {
    \\    constexpr uint W = N / 2u;
    \\    constexpr uint L = smat_split(N, 32u - TRELLIS_WIDTH_N(N));
    \\    const uint lo = uint(trellis_window(words, W * g + trellis_end(N, L), W, false));
    \\    const uint hi = (L < 7u) ? uint(trellis_window(words, W * g + W, W, false)) : 0u;
    \\    constexpr uint E = trellis_end(N, L);
    \\    p[0] = smat_pair<N, Scaled>(lo, E - trellis_end(N, 0u), E - trellis_end(N, 1u));
    \\    p[1] = smat_pair<N, Scaled>(lo, E - trellis_end(N, 2u), E - trellis_end(N, 3u));
    \\    p[2] = L >= 5u ? smat_pair<N, Scaled>(lo, E - trellis_end(N, 4u), E - trellis_end(N, 5u)) : smat_pair<N, Scaled>(hi, W - trellis_end(N, 4u), W - trellis_end(N, 5u));
    \\    p[3] = L == 7u ? smat_pair<N, Scaled>(lo, E - trellis_end(N, 6u), 0u) : smat_pair<N, Scaled>(hi, W - trellis_end(N, 6u), 0u);
    \\  }
    \\}
;

/// A data-dependent block count spills the accumulators, so use compile-time WIN.
/// Short runs repeat their last row; padded rows are never stored.
pub const GEMM_SIMDMAT_SOURCE: [:0]const u8 =
    \\uint win = uint(threadgroup_position_in_grid.y);
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\ushort lane = ushort(thread_index_in_simdgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\const uint start = wstarts[win];
    \\const uint n = wnlive[win];
    \\if (n == 0u || n > uint(WIN)) return;
    \\const uint col0 = uint(threadgroup_position_in_grid.x) * 128u + sg * 32u;
    \\const ushort qid = lane >> 2;
    \\const ushort fm = (qid & 4) + ((lane >> 1) & 3);
    \\const ushort fn = (qid & 2) * 2 + (lane & 1) * 2;
    \\const uint g = uint(fm) * 4u + uint(fn >> 1);
    \\constexpr uint MB = (uint(WIN) + 7u) / 8u;
    \\#define SMAT_RUN(MB_R) do { \
    \\  const uint fn_off = uint(fn) * uint(IDIM); \
    \\  const uint r0_last = min(((MB_R) - 1u) * 8u + uint(fn), nlive - 1u) * uint(IDIM); \
    \\  const uint r1_last = min(((MB_R) - 1u) * 8u + uint(fn) + 1u, nlive - 1u) * uint(IDIM); \
    \\  simdgroup_matrix<float, 8, 8> acc[4][(MB_R)]; \
    \\  SMAT_UNROLL for (uint nb = 0u; nb < 4u; nb++) { \
    \\    SMAT_UNROLL for (uint mb = 0u; mb < (MB_R); mb++) acc[nb][mb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    \\  } \
    \\  for (uint tk = 0u; tk < IT; tk++) { \
    \\    const device half *xb = xrun + tk * TILE; \
    \\    simdgroup_matrix<half, 8, 8> b[2][(MB_R)]; \
    \\    SMAT_UNROLL for (uint mb = 0u; mb < (MB_R); mb++) { \
    \\      const uint r0 = (mb + 1u < (MB_R)) ? (fn_off + (mb * 8u) * uint(IDIM)) : r0_last; \
    \\      const uint r1 = (mb + 1u < (MB_R)) ? (r0 + uint(IDIM)) : r1_last; \
    \\      b[0][mb].thread_elements()[0] = xb[r0]; \
    \\      b[0][mb].thread_elements()[1] = xb[r1]; \
    \\      b[1][mb].thread_elements()[0] = xb[r0 + 8u]; \
    \\      b[1][mb].thread_elements()[1] = xb[r1 + 8u]; \
    \\    } \
    \\    const device uint *words = tiles + (size_t)tk * (size_t)OT * (size_t)PACKED_W; \
    \\    simdgroup_matrix<half, 8, 8> a[4][2]; \
    \\    SMAT_UNROLL for (uint t = 0u; t < 2u; t++) { \
    \\      half2 p[4]; \
    \\      smat_group<N>(words + t * PACKED_W, g, p); \
    \\      SMAT_UNROLL for (uint j = 0u; j < 4u; j++) { \
    \\        a[2u * t + (j >> 1u)][j & 1u].thread_elements()[0] = p[j].x; \
    \\        a[2u * t + (j >> 1u)][j & 1u].thread_elements()[1] = p[j].y; \
    \\      } \
    \\    } \
    \\    SMAT_UNROLL for (uint mb = 0u; mb < (MB_R); mb++) { \
    \\      SMAT_UNROLL for (uint kb = 0u; kb < 2u; kb++) { \
    \\        SMAT_UNROLL for (uint nb = 0u; nb < 4u; nb++) simdgroup_multiply_accumulate(acc[nb][mb], a[nb][kb], b[kb][mb], acc[nb][mb]); \
    \\      } \
    \\    } \
    \\  } \
    \\  SMAT_UNROLL for (uint nb = 0u; nb < 4u; nb++) { \
    \\    const size_t oc = (size_t)(col0 + nb * 8u + uint(fm)); \
    \\    SMAT_UNROLL for (uint mb = 0u; mb < (MB_R); mb++) { \
    \\      const uint m = mb * 8u + uint(fn); \
    \\      if (m < nlive) y[(size_t)(run0 + m) * (size_t)(ODIM) + oc] = half(trellis_out(acc[nb][mb].thread_elements()[0])); \
    \\      if (m + 1u < nlive) y[(size_t)(run0 + m + 1u) * (size_t)(ODIM) + oc] = half(trellis_out(acc[nb][mb].thread_elements()[1])); \
    \\    } \
    \\  } \
    \\} while (0)
    \\uint row = start;
    \\const uint end = start + n;
    \\while (row < end) {
    \\const uint run0 = row;
    \\const uint eid = uint(eids[row]);
    \\uint run_end = row + 1u;
    \\while (run_end < end && uint(eids[run_end]) == eid) run_end++;
    \\const uint nlive = run_end - row;
    \\const device half *xrun = x + (size_t)run0 * (size_t)(IDIM) + uint(fm);
    \\const device uint *tiles = (const device uint *)(trellis + (size_t)eid * (size_t)IT * (size_t)OT * (size_t)N) + (col0 / TILE) * PACKED_W;
    \\if constexpr (MB <= 2u) {
    \\  if (nlive <= 8u) { SMAT_RUN(1u); } else { SMAT_RUN(2u); }
    \\} else {
    \\  switch ((nlive - 1u) >> 3u) {
    \\    case 0u: SMAT_RUN(1u); break;
    \\    case 1u: SMAT_RUN(2u); break;
    \\    case 2u: SMAT_RUN(3u); break;
    \\    default: SMAT_RUN(4u); break;
    \\  }
    \\}
    \\row = run_end;
    \\}
    \\#undef SMAT_RUN
;

pub const GEMM_NAX_INCLUDES: [:0]const u8 =
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\using namespace metal;
    \\using namespace mpp::tensor_ops;
    \\
;

pub const GEMM_NAX_FRAGS: [:0]const u8 =
    \\using nfrag = vec<half, 8>;
    \\template<uint N, bool Scaled = false>
    \\__attribute__((always_inline)) static inline half2 nax_pairh(uint2 cw) {
    \\  if constexpr (Scaled) return trellis_pairh(cw);
    \\  else return trellis_mma_pairh(cw);
    \\}
    \\__attribute__((always_inline)) static inline uint nax_funnel(uint late, uint early, uint s) { return uint(((ulong(early) << 32u) | ulong(late)) >> s); }
    \\template<bool Scaled = false>
    \\__attribute__((always_inline)) static inline nfrag nax_wfrag(const device uint *words, uint lane) {
    \\  constexpr uint N = 64u;
    \\  const uint source0 = (lane & 16u) + ((lane & 7u) << 1u);
    \\  const uint2 current = *(const device uint2 *)(words + source0);
    \\  const uint previous = words[(source0 + 31u) & 31u];
    \\  const uint slot = ((lane >> 3u) & 1u) * 2u;
    \\  const uint hi0 = (current.x >> 16u) | (previous << 16u);
    \\  const uint hi1 = (current.y >> 16u) | (current.x << 16u);
    \\  const uint sh = 12u - slot * 4u;
    \\  const half2 p00 = nax_pairh<N, Scaled>(uint2(hi0 >> sh, hi0 >> (sh - 4u)));
    \\  const half2 p01 = nax_pairh<N, Scaled>(uint2(hi1 >> sh, hi1 >> (sh - 4u)));
    \\  const half2 p10 = nax_pairh<N, Scaled>(uint2(current.x >> sh, current.x >> (sh - 4u)));
    \\  const half2 p11 = nax_pairh<N, Scaled>(uint2(current.y >> sh, current.y >> (sh - 4u)));
    \\  return nfrag(p00.x, p00.y, p01.x, p01.y, p10.x, p10.y, p11.x, p11.y);
    \\}
    \\// A lane's weights are 16m + 2b + {0, 1, 4, 5} and the same + 8: one funnel per quad, ending at
    \\// its last weight. 16 weights span N whole bits, so the shifts depend on b alone.
    \\static inline constexpr uint nax_end(uint N, uint b, uint j) { return ((2u * b + j + 1u) * N) >> 4u; }
    \\__attribute__((always_inline)) static inline uint nax_sh(uint N, uint b, uint j) {
    \\  const uint s0 = nax_end(N, 0u, 5u) - nax_end(N, 0u, j);
    \\  return s0 + b * (nax_end(N, 1u, 5u) - nax_end(N, 1u, j) - s0);
    \\}
    \\template<uint N, bool Scaled = false, typename F>
    \\__attribute__((always_inline)) static inline nfrag nax_quads(F lo, F hi, uint s0, uint s1, uint s4) {
    \\  const half2 p0 = nax_pairh<N, Scaled>(uint2(uint(lo >> s0), uint(lo >> s1)));
    \\  const half2 p1 = nax_pairh<N, Scaled>(uint2(uint(lo >> s4), uint(lo)));
    \\  const half2 p2 = nax_pairh<N, Scaled>(uint2(uint(hi >> s0), uint(hi >> s1)));
    \\  const half2 p3 = nax_pairh<N, Scaled>(uint2(uint(hi >> s4), uint(hi)));
    \\  return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
    \\}
    \\template<uint N, bool Scaled = false>
    \\__attribute__((always_inline)) static inline half2 nax_k5_pair(uint bits) {
    \\  return nax_pairh<N, Scaled>(uint2(bits >> 5u, bits));
    \\}
    \\// A K5 lane's four codeword pairs lie in four adjacent words, funneled once at the lane's offset;
    \\// word 0's predecessor is the tile's last word, as the trellis wraps.
    \\template<uint N, bool Scaled = false>
    \\__attribute__((always_inline)) static inline nfrag nax_k5_frag(const device uint *words, uint lane) {
    \\  const uint group = ((lane & 16u) >> 1u) + (lane & 7u);
    \\  const uint word = (5u * group) >> 1u;
    \\  const uint shift = 26u - 16u * (group & 1u) - 10u * ((lane >> 3u) & 1u);
    \\  const uint prev = words[word == 0u ? N / 2u - 1u : word - 1u];
    \\  const uint x = words[word], y = words[word + 1u], z = words[word + 2u];
    \\  const uint a = nax_funnel(x, prev, shift);
    \\  const uint b = nax_funnel(y, x, shift);
    \\  const uint c = nax_funnel(z, y, shift);
    \\  const half2 p0 = nax_k5_pair<N, Scaled>(nax_funnel(b, a, 28u));
    \\  const half2 p1 = nax_k5_pair<N, Scaled>(b >> 8u);
    \\  const half2 p2 = nax_k5_pair<N, Scaled>(nax_funnel(c, b, 20u));
    \\  const half2 p3 = nax_k5_pair<N, Scaled>(c);
    \\  return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
    \\}
    \\template<uint N, bool Scaled = false>
    \\__attribute__((always_inline)) static inline nfrag nax_wfrag_k(const device uint *words, uint lane) {
    \\  // Every PAIR1 rate (n = 24..64): direct L1 loads + 2 parallel funnels for n = 26..62 (N != 32),
    \\  // or aligned uint2 + previous word with pure 32-bit funnels at K4.
    \\  if constexpr (TRELLIS_LANE_FIRST == 1u && N >= 24u && N <= 64u) {
    \\    if constexpr (TRELLIS_WIDTH_N(N) == 18u && N == 64u) {
    \\      const uint source0 = (lane & 16u) + ((lane & 7u) << 1u);
    \\      const uint2 cur = *(const device uint2 *)(words + source0);
    \\      const uint prev = words[(source0 + 31u) & 31u];
    \\      const uint s = 8u - (((lane >> 3u) & 1u) << 3u);
    \\      const half2 p0 = nax_pairh<64u, Scaled>(uint2(0u, nax_funnel(cur.x, prev, s + 16u)));
    \\      const half2 p1 = nax_pairh<64u, Scaled>(uint2(0u, nax_funnel(cur.x, prev, s)));
    \\      const half2 p2 = nax_pairh<64u, Scaled>(uint2(0u, nax_funnel(cur.y, cur.x, s + 16u)));
    \\      const half2 p3 = nax_pairh<64u, Scaled>(uint2(0u, nax_funnel(cur.y, cur.x, s)));
    \\      return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
    \\    } else if constexpr (TRELLIS_WIDTH_N(N) == 18u && (N == 58u || N == 60u)) {
    \\      constexpr uint W = N / 2u;
    \\      const uint b = (lane >> 3u) & 1u;
    \\      const uint group = ((lane & 16u) >> 1u) + (lane & 7u);
    \\      const uint end = group * N + W + nax_end(N, b, 5u);
    \\      const uint last = (end - 1u) >> 5u;
    \\      const uint s = (0u - end) & 31u;
    \\      const uint d = nax_sh(N, b, 1u);
    \\      uint a, c, p2;
    \\      if constexpr (N == 60u) {
    \\        const uint prev_i = last - 1u;
    \\        const uint even = prev_i & ~1u;
    \\        const bool odd = (prev_i & 1u) != 0u;
    \\        const uint third_i = odd ? last : (prev_i == 0u ? W - 1u : prev_i - 1u);
    \\        const uint2 pair = *(const device uint2 *)(words + even);
    \\        const uint third = words[third_i];
    \\        p2 = odd ? pair.x : third;
    \\        c = odd ? pair.y : pair.x;
    \\        a = odd ? third : pair.y;
    \\      } else {
    \\        a = words[last];
    \\        c = words[last - 1u];
    \\        p2 = words[last == 1u ? W - 1u : last - 2u];
    \\      }
    \\      const uint w0 = nax_funnel(a, c, s);
    \\      const uint w1 = nax_funnel(c, p2, s);
    \\      const half2 p0 = nax_pairh<N, Scaled>(uint2(0u, w1 >> (W + d - 32u)));
    \\      const half2 p1 = nax_pairh<N, Scaled>(uint2(0u, nax_funnel(w0, w1, W)));
    \\      const half2 p2h = nax_pairh<N, Scaled>(uint2(0u, nax_funnel(w0, w1, d)));
    \\      const half2 p3 = nax_pairh<N, Scaled>(uint2(0u, w0));
    \\      return nfrag(p0.x, p0.y, p2h.x, p2h.y, p1.x, p1.y, p3.x, p3.y);
    \\    } else if constexpr (TRELLIS_WIDTH_N(N) == 18u && N >= 58u) {
    \\      // N == 62: even an aligned end needs bit 64. Merge after alignment.
    \\      const uint W = N / 2u;
    \\      const uint b = (lane >> 3u) & 1u;
    \\      const uint group = ((lane & 16u) >> 1u) + (lane & 7u);
    \\      const uint end = group * N + W + nax_end(N, b, 5u);
    \\      const uint last = (end - 1u) >> 5u;
    \\      const uint s = (0u - end) & 31u;
    \\      const uint a = words[last], c = words[last - 1u];
    \\      const uint d = words[last == 1u ? W - 1u : last - 2u];
    \\      const ulong hi = (ulong(c) << 32u) | a;
    \\      const ulong lo = (ulong(d) << 32u) | c;
    \\      // At N=62 even an aligned end needs bit 64. Merge after alignment.
    \\      const ulong bottom = uint(hi >> s);
    \\      const ulong top = lo >> s;
    \\      const ulong earlier = (bottom >> W) | (top << (32u - W));
    \\      const ulong later = bottom | (top << 32u);
    \\      return nax_quads<N, Scaled>(earlier, later, 0u, nax_sh(N, b, 1u), 0u);
    \\    } else if constexpr (N == 64u) {
    \\      const uint source0 = (lane & 16u) + ((lane & 7u) << 1u);
    \\      const uint2 current = *(const device uint2 *)(words + source0);
    \\      const uint previous = words[(source0 + 31u) & 31u];
    \\      const uint s = 8u - (((lane >> 3u) & 1u) << 3u);
    \\      return nax_quads<64u, Scaled>(nax_funnel(current.x, previous, s), nax_funnel(current.y, current.x, s), 0u, 16u, 0u);
    \\    } else if constexpr (N == 32u) {
    \\      const uint b = (lane >> 3u) & 1u;
    \\      const uint group = ((lane & 16u) >> 1u) + (lane & 7u);
    \\      const uint a = words[group];
    \\      const uint pw = words[(group + 15u) & 15u];
    \\      const uint s = 4u - (b << 2u);
    \\      return nax_quads<32u, Scaled>(nax_funnel(a, pw, s + 16u), nax_funnel(a, pw, s), 0u, 8u, 0u);
    \\    } else {
    \\      constexpr uint W = N / 2u;
    \\      const uint b = (lane >> 3u) & 1u;
    \\      const uint group = ((lane & 16u) >> 1u) + (lane & 7u);
    \\      const uint end = group * N + W + nax_end(N, 0u, 5u) + b * (nax_end(N, 1u, 5u) - nax_end(N, 0u, 5u));
    \\      const uint last = (end - 1u) >> 5u;
    \\      const uint s = (0u - end) & 31u;
    \\      const uint d = nax_sh(N, b, 1u);
    \\      if constexpr (N == 24u) {
    \\        const uint pw = words[last == 0u ? W - 1u : last - 1u];
    \\        const uint lo = nax_funnel(words[last], pw, s);
    \\        return nax_quads<N, Scaled>(nax_funnel(lo, pw >> s, W), lo, 0u, d, 0u);
    \\      } else {
    \\        const uint prev_i = (N >= 38u) ? (last - 1u) : (last == 0u ? W - 1u : last - 1u);
    \\        uint w_last, pw, p2;
    \\        if constexpr ((N & 3u) == 0u) {
    \\          const uint even = prev_i & ~1u;
    \\          const bool odd = (prev_i & 1u) != 0u;
    \\          const uint third_i = odd ? last : (prev_i == 0u ? (W - 1u) : (prev_i - 1u));
    \\          const uint2 pair = *(const device uint2 *)(words + even);
    \\          const uint third = words[third_i];
    \\          p2 = odd ? pair.x : third;
    \\          pw = odd ? pair.y : pair.x;
    \\          w_last = odd ? third : pair.y;
    \\        } else {
    \\          w_last = words[last];
    \\          pw = words[prev_i];
    \\          p2 = words[prev_i == 0u ? W - 1u : prev_i - 1u];
    \\        }
    \\        const uint lo = nax_funnel(w_last, pw, s);
    \\        const bool small = (s + W) < 32u;
    \\        const uint hi_w = nax_funnel(small ? w_last : pw, small ? pw : p2, (s + W) & 31u);
    \\        return nax_quads<N, Scaled>(hi_w, lo, 0u, d, 0u);
    \\      }
    \\    }
    \\  }
    \\  if constexpr (N == 32u) {
    \\    const uint group = ((lane & 16u) >> 1u) + (lane & 7u);
    \\    const uint cur = words[group];
    \\    const uint prev = words[(group + 15u) & 15u];
    \\    const uint s = ((lane >> 3u) & 1u) ? 0u : 4u;
    \\    const uint lo = cur >> s;
    \\    const uint hi = ((cur >> 16u) | (prev << 16u)) >> s;
    \\    const half2 p0 = nax_pairh<N, Scaled>(uint2(hi >> 10u, hi >> 8u));
    \\    const half2 p1 = nax_pairh<N, Scaled>(uint2(hi >> 2u, hi));
    \\    const half2 p2 = nax_pairh<N, Scaled>(uint2(lo >> 10u, lo >> 8u));
    \\    const half2 p3 = nax_pairh<N, Scaled>(uint2(lo >> 2u, lo));
    \\    return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
    \\  }
    \\  if constexpr (N == 64u) return nax_wfrag<Scaled>(words, lane);
    \\  if constexpr (N == 80u) return nax_k5_frag<N, Scaled>(words, lane);
    \\  if constexpr (N == 96u) {
    \\    constexpr uint W = 48u;
    \\    const uint b = (lane >> 3u) & 1u;
    \\    const uint end = 8u * N * (lane >> 4u) + N * (lane & 7u) + (nax_end(N, 1u, 5u) - nax_end(N, 0u, 5u)) * b + nax_end(N, 0u, 5u);
    \\    const uint l = (end - 1u) >> 5u;
    \\    const uint s = (0u - end) & 31u;
    \\    const uint sp = (s + 16u) & 31u;
    \\    const uint wm = words[l == 1u ? W - 1u : l - 2u];
    \\    const uint w0 = words[l - 1u];
    \\    const uint w1 = words[l];
    \\    const uint w2 = words[l + 1u];
    \\    const uint2 lo = uint2(nax_funnel(w1, w0, s), nax_funnel(w0, wm, sp));
    \\    const uint2 hi = uint2(nax_funnel(w2, w1, sp), nax_funnel(w2, w1, s));
    \\    const half2 p0 = nax_pairh<N, Scaled>(uint2(lo.y >> 14u, lo.y >> 8u));
    \\    const half2 p1 = nax_pairh<N, Scaled>(uint2(lo.x >> 6u, lo.x));
    \\    const half2 p2 = nax_pairh<N, Scaled>(uint2(hi.y >> 14u, hi.y >> 8u));
    \\    const half2 p3 = nax_pairh<N, Scaled>(uint2(hi.x >> 6u, hi.x));
    \\    return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
    \\  }
    \\  if constexpr (N == 128u) {
    \\    const uint wbase = (((lane & 16u) >> 1u) + (lane & 7u)) << 2u;
    \\    const uint4 v = *(const device uint4 *)(words + wbase);
    \\    const uint prev = words[(wbase + 63u) & 63u];
    \\    const uint s = ((lane >> 3u) & 1u) ? 0u : 16u;
    \\    const uint u0 = nax_funnel(v.x, prev, s);
    \\    const uint u1 = nax_funnel(v.y, v.x, s);
    \\    const uint u2 = nax_funnel(v.z, v.y, s);
    \\    const uint u3 = nax_funnel(v.w, v.z, s);
    \\    const half2 p0 = nax_pairh<N, Scaled>(uint2(u0 >> 8u, u0));
    \\    const half2 p1 = nax_pairh<N, Scaled>(uint2(u1 >> 8u, u1));
    \\    const half2 p2 = nax_pairh<N, Scaled>(uint2(u2 >> 8u, u2));
    \\    const half2 p3 = nax_pairh<N, Scaled>(uint2(u3 >> 8u, u3));
    \\    return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
    \\  }
    \\  constexpr uint W = N / 2u;
    \\  const uint b = (lane >> 3u) & 1u;
    \\  const uint end_lo = 8u * N * (lane >> 4u) + N * (lane & 7u) + (nax_end(N, 1u, 5u) - nax_end(N, 0u, 5u)) * b + nax_end(N, 0u, 5u);
    \\  const uint end_hi = end_lo + W;
    \\  const uint l = (end_hi - 1u) >> 5u;
    \\  const uint s = (0u - end_hi) & 31u;
    \\  const uint s0 = nax_sh(N, b, 0u);
    \\  const uint s1 = nax_sh(N, b, 1u);
    \\  const uint s4 = nax_sh(N, b, 4u);
    \\  constexpr uint max_s0 = (nax_end(N, 0u, 5u) - nax_end(N, 0u, 0u)) > (nax_end(N, 1u, 5u) - nax_end(N, 1u, 0u))
    \\    ? (nax_end(N, 0u, 5u) - nax_end(N, 0u, 0u)) : (nax_end(N, 1u, 5u) - nax_end(N, 1u, 0u));
    \\  if constexpr (W + max_s0 + TRELLIS_WIDTH_N(N) <= 64u) {
    \\    // 3 adjacent words + 2 hardware funnels hold all 64 bits (W + max_s0 + width <= 64; N <= 58 for W16, N <= 60 for W15).
    \\    const uint p1 = l == 0u ? W - 1u : l - 1u;
    \\    const uint p0 = p1 == 0u ? W - 1u : p1 - 1u;
    \\    const uint w2 = words[l], w1 = words[p1], w0 = words[p0];
    \\    const ulong bits = as_type<ulong>(uint2(nax_funnel(w2, w1, s), nax_funnel(w1, w0, s)));
    \\    const half2 hp0 = nax_pairh<N, Scaled>(uint2(uint(bits >> (W + s0)), uint(bits >> (W + s1))));
    \\    const half2 hp1 = nax_pairh<N, Scaled>(uint2(uint(bits >> (W + s4)), uint(bits >> W)));
    \\    const half2 hp2 = nax_pairh<N, Scaled>(uint2(uint(bits >> s0), uint(bits >> s1)));
    \\    const half2 hp3 = nax_pairh<N, Scaled>(uint2(uint(bits >> s4), uint(bits)));
    \\    return nfrag(hp0.x, hp0.y, hp2.x, hp2.y, hp1.x, hp1.y, hp3.x, hp3.y);
    \\  } else if constexpr (N <= 98u) {
    \\    // 4 adjacent words + 3 hardware funnels hold 96 bits (W + s0 + 16 <= 96 for N = 60..98).
    \\    const uint p2 = l == 0u ? W - 1u : l - 1u;
    \\    const uint p1 = p2 == 0u ? W - 1u : p2 - 1u;
    \\    const uint p0 = p1 == 0u ? W - 1u : p1 - 1u;
    \\    const uint w3 = words[l], w2 = words[p2], w1 = words[p1], w0 = words[p0];
    \\    const uint c = nax_funnel(w3, w2, s);
    \\    const uint m = nax_funnel(w2, w1, s);
    \\    const uint a = nax_funnel(w1, w0, s);
    \\    const ulong lo = as_type<ulong>(uint2(c, m));
    \\    const ulong hi = as_type<ulong>(uint2(m, a));
    \\    uint cw5;
    \\    if constexpr (N <= 62u) cw5 = uint(lo >> W);
    \\    else cw5 = uint(hi >> (W - 32u));
    \\    const half2 hp0 = nax_pairh<N, Scaled>(uint2(uint(hi >> (W + s0 - 32u)), uint(hi >> (W + s1 - 32u))));
    \\    const half2 hp1 = nax_pairh<N, Scaled>(uint2(uint(hi >> (W + s4 - 32u)), cw5));
    \\    const half2 hp2 = nax_pairh<N, Scaled>(uint2(uint(lo >> s0), uint(lo >> s1)));
    \\    const half2 hp3 = nax_pairh<N, Scaled>(uint2(c >> s4, c));
    \\    return nfrag(hp0.x, hp0.y, hp2.x, hp2.y, hp1.x, hp1.y, hp3.x, hp3.y);
    \\  } else {
    \\    // 5 adjacent words + 4 hardware funnels hold 128 bits (W + s0 + 16 <= 119 for N = 100..126).
    \\    const uint p3 = l == 0u ? W - 1u : l - 1u;
    \\    const uint p2 = p3 == 0u ? W - 1u : p3 - 1u;
    \\    const uint p1 = p2 == 0u ? W - 1u : p2 - 1u;
    \\    const uint p0 = p1 == 0u ? W - 1u : p1 - 1u;
    \\    const uint w4 = words[l], w3 = words[p3], w2 = words[p2], w1 = words[p1], w0 = words[p0];
    \\    const uint d0 = nax_funnel(w4, w3, s);
    \\    const uint d1 = nax_funnel(w3, w2, s);
    \\    const uint d2 = nax_funnel(w2, w1, s);
    \\    const uint d3 = nax_funnel(w1, w0, s);
    \\    const ulong q0 = as_type<ulong>(uint2(d0, d1));
    \\    const ulong q1 = as_type<ulong>(uint2(d1, d2));
    \\    const ulong q2 = as_type<ulong>(uint2(d2, d3));
    \\    const half2 hp0 = nax_pairh<N, Scaled>(uint2(uint(q2 >> (W + s0 - 64u)), uint(q2 >> (W + s1 - 64u))));
    \\    const half2 hp1 = nax_pairh<N, Scaled>(uint2(uint(q1 >> (W + s4 - 32u)), uint(q1 >> (W - 32u))));
    \\    const half2 hp2 = nax_pairh<N, Scaled>(uint2(uint(q0 >> s0), uint(q0 >> s1)));
    \\    const half2 hp3 = nax_pairh<N, Scaled>(uint2(d0 >> s4, d0));
    \\    return nfrag(hp0.x, hp0.y, hp2.x, hp2.y, hp1.x, hp1.y, hp3.x, hp3.y);
    \\  }
    \\}
    \\__attribute__((always_inline)) static inline uint nax_pack_i8_4(half2 a, half2 b) {
    \\  const uchar4 c0 = as_type<uchar4>(a);
    \\  const uchar4 c1 = as_type<uchar4>(b);
    \\  return as_type<uint>(uchar4(c0.x, c0.z, c1.x, c1.z));
    \\}
    \\template<uint N>
    \\__attribute__((always_inline)) static inline uint2 nax_wfrag_i8_k(const device uint *words, uint lane, half inv_sw_h) {
    \\  const half2 inv2 = half2(inv_sw_h);
    \\#if TRELLIS_FOLD4096
    \\  const nfrag w = nax_wfrag_k<N, false>(words, lane);
    \\  const half2 bias = half2(0.375h);
    \\#else
    \\  const nfrag w = nax_wfrag_k<N, true>(words, lane);
    \\  const half2 bias = half2(1536.0h);
    \\#endif
    \\  const half2 q0 = metal::fma(half2(w[0], w[1]), inv2, bias);
    \\  const half2 q1 = metal::fma(half2(w[2], w[3]), inv2, bias);
    \\  const half2 q2 = metal::fma(half2(w[4], w[5]), inv2, bias);
    \\  const half2 q3 = metal::fma(half2(w[6], w[7]), inv2, bias);
    \\  return uint2(nax_pack_i8_4(q0, q1), nax_pack_i8_4(q2, q3));
    \\}
    \\__attribute__((always_inline)) static inline short2 nax_origin(uint lane) {
    \\  const short qid = short(lane >> 2u);
    \\  return short2(short(((qid & 2) | short(lane & 1u)) * 4), short((qid & 4) | short((lane >> 1u) & 3u)));
    \\}
    \\template <typename D>
    \\__attribute__((always_inline)) static inline void nax_zero(thread D &dst) {
    \\  for (uint s = 0u; s < dst.get_capacity(); s++) dst[s] = 0.0f;
    \\}
    \\// `rem` is the block's live row count: the 16-row tile is padded with zeros
    \\// so a short run still runs the full mma. The half4 read is 8-byte aligned
    \\// because IDIM is a multiple of 16 and origin.x a multiple of 4.
    \\template <typename L, typename X>
    \\static inline void nax_left(thread L &left, const device X *x, uint row, uint idim, uint kbase, short2 origin, uint rem) {
    \\  using x4 = vec<X, 4>;
    \\  const size_t r0 = (size_t)(row + uint(origin.y)) * (size_t)idim + kbase + uint(origin.x);
    \\  const size_t r1 = r0 + 8u * (size_t)idim;
    \\  const x4 v0 = (uint(origin.y) < rem) ? *(const device x4 *)(x + r0) : x4(0);
    \\  const x4 v1 = (uint(origin.y) + 8u < rem) ? *(const device x4 *)(x + r1) : x4(0);
    \\  for (uint c = 0u; c < 4u; c++) {
    \\    left[c] = v0[c];
    \\    left[4 + c] = v1[c];
    \\  }
    \\}
    \\// Element offset of row `row`, clamped to the last input row, at the lane's column.
    \\static inline size_t nax_row(uint row, uint last, uint idim, short2 origin) {
    \\  return (size_t)min(row, last) * (size_t)idim + uint(origin.x);
    \\}
    \\template <typename L, typename X>
    \\static inline void nax_left_rows(thread L &left, const device X *p0, const device X *p1) {
    \\  using x4 = vec<X, 4>;
    \\  const x4 v0 = *(const device x4 *)p0;
    \\  const x4 v1 = *(const device x4 *)p1;
    \\  for (uint c = 0u; c < 4u; c++) {
    \\    left[c] = v0[c];
    \\    left[4 + c] = v1[c];
    \\  }
    \\}
    \\template <typename D, typename Y>
    \\static inline void nax_store(const thread D &dst, device Y *y, uint row, uint odim, uint obase, short2 origin, uint rem) {
    \\  const size_t o0 = (size_t)(row + uint(origin.y)) * (size_t)odim;
    \\  const size_t o1 = o0 + 8u * (size_t)odim;
    \\  const bool l0 = uint(origin.y) < rem;
    \\  const bool l1 = uint(origin.y) + 8u < rem;
    \\  using y4 = vec<Y, 4>;
    \\  for (uint ct = 0u; ct < 2u; ct++) {
    \\    const uint col0 = obase + ct * 16u + uint(origin.x);
    \\    if (col0 >= odim) continue;
    \\    const uint tail = odim - col0;
    \\    if (tail >= 4u) {
    \\      if (l0) *(device y4 *)(y + o0 + col0) = y4(Y(trellis_out(float(dst[ct * 8u]))), Y(trellis_out(float(dst[ct * 8u + 1u]))), Y(trellis_out(float(dst[ct * 8u + 2u]))), Y(trellis_out(float(dst[ct * 8u + 3u]))));
    \\      if (l1) *(device y4 *)(y + o1 + col0) = y4(Y(trellis_out(float(dst[ct * 8u + 4u]))), Y(trellis_out(float(dst[ct * 8u + 5u]))), Y(trellis_out(float(dst[ct * 8u + 6u]))), Y(trellis_out(float(dst[ct * 8u + 7u]))));
    \\    } else {
    \\      if (l0) {
    \\        y[o0 + col0] = Y(trellis_out(float(dst[ct * 8u])));
    \\        if (tail > 1u) y[o0 + col0 + 1u] = Y(trellis_out(float(dst[ct * 8u + 1u])));
    \\        if (tail > 2u) y[o0 + col0 + 2u] = Y(trellis_out(float(dst[ct * 8u + 2u])));
    \\      }
    \\      if (l1) {
    \\        y[o1 + col0] = Y(trellis_out(float(dst[ct * 8u + 4u])));
    \\        if (tail > 1u) y[o1 + col0 + 1u] = Y(trellis_out(float(dst[ct * 8u + 5u])));
    \\        if (tail > 2u) y[o1 + col0 + 2u] = Y(trellis_out(float(dst[ct * 8u + 6u])));
    \\      }
    \\    }
    \\  }
    \\}
    \\__attribute__((always_inline)) static inline float nax_i8_deq(int c, float s, float acc) {
    \\  return (s < 0.0f) ? (acc + ldexp(float(c) * (-s), -64)) : fma(float(c), s, acc);
    \\}
    \\template <typename Y>
    \\__attribute__((always_inline)) static inline void nax_i8_store16(const thread float *acc, device Y *y, uint row, uint odim, uint obase, short2 origin, uint rem, float sw) {
    \\  const size_t o0 = (size_t)(row + uint(origin.y)) * (size_t)odim;
    \\  const size_t o1 = o0 + 8u * (size_t)odim;
    \\  const bool l0 = uint(origin.y) < rem;
    \\  const bool l1 = uint(origin.y) + 8u < rem;
    \\  using y4 = vec<Y, 4>;
    \\  for (uint ct = 0u; ct < 2u; ct++) {
    \\    const uint col0 = obase + ct * 16u + uint(origin.x);
    \\    if (col0 >= odim) continue;
    \\    const uint tail = odim - col0;
    \\    if (tail >= 4u) {
    \\      if (l0) *(device y4 *)(y + o0 + col0) = y4(Y(acc[ct * 8u] * sw), Y(acc[ct * 8u + 1u] * sw), Y(acc[ct * 8u + 2u] * sw), Y(acc[ct * 8u + 3u] * sw));
    \\      if (l1) *(device y4 *)(y + o1 + col0) = y4(Y(acc[ct * 8u + 4u] * sw), Y(acc[ct * 8u + 5u] * sw), Y(acc[ct * 8u + 6u] * sw), Y(acc[ct * 8u + 7u] * sw));
    \\    } else {
    \\      if (l0) {
    \\        y[o0 + col0] = Y(acc[ct * 8u] * sw);
    \\        if (tail > 1u) y[o0 + col0 + 1u] = Y(acc[ct * 8u + 1u] * sw);
    \\        if (tail > 2u) y[o0 + col0 + 2u] = Y(acc[ct * 8u + 2u] * sw);
    \\      }
    \\      if (l1) {
    \\        y[o1 + col0] = Y(acc[ct * 8u + 4u] * sw);
    \\        if (tail > 1u) y[o1 + col0 + 1u] = Y(acc[ct * 8u + 5u] * sw);
    \\        if (tail > 2u) y[o1 + col0 + 2u] = Y(acc[ct * 8u + 6u] * sw);
    \\      }
    \\    }
    \\  }
    \\}
    \\template <typename Y>
    \\__attribute__((always_inline)) static inline void nax_i8_store32(const thread float *acc, device Y *y, uint row, uint odim, uint obase, short2 origin, uint rem, float sw) {
    \\  nax_i8_store16(acc, y, row, odim, obase, origin, rem, sw);
    \\  if (rem > 16u) nax_i8_store16(acc + 16u, y, row + 16u, odim, obase, origin, rem - 16u, sw);
    \\}
;

/// The branch-guarded NAX body GEMM_NAX_SOURCE must reproduce byte for byte (tests only).
pub const GEMM_NAX_REFERENCE_SOURCE: [:0]const u8 =
    \\const bool grid_yx = (WIN >= 65536);
    \\const uint max_win = uint(WIN & 65535);
    \\uint win = grid_yx ? uint(threadgroup_position_in_grid.x) : uint(threadgroup_position_in_grid.y);
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\uint lane = uint(thread_index_in_simdgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_HW = N;
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\const uint start = wstarts[win];
    \\const uint n = wnlive[win];
    \\if (n == 0u || n > max_win) return;
    \\constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, execution_simdgroup> op;
    \\auto left = op.get_left_input_cooperative_tensor<half, half, float>();
    \\auto right = op.get_right_input_cooperative_tensor<half, half, float>();
    \\auto destination = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\auto dest_hi = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\const short2 origin = nax_origin(lane);
    \\const uint output_base = (grid_yx ? uint(threadgroup_position_in_grid.y) : uint(threadgroup_position_in_grid.x)) * 128u + sg * 32u;
    \\uint row = start;
    \\const uint end = start + n;
    \\while (row < end) {
    \\const uint run0 = row;
    \\const uint eid = uint(eids[row]);
    \\uint run_end = row + 1u;
    \\while (run_end < end && uint(eids[run_end]) == eid) run_end++;
    \\const uint nlive = run_end - row;
    \\const uint n_hi = (nlive > TILE) ? (nlive - TILE) : 0u;
    \\nax_zero(destination);
    \\if (n_hi > 0u) nax_zero(dest_hi);
    \\const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW);
    \\for (uint tk = 0u; tk < IT; tk++) {
    \\  const uint kbase = tk * TILE;
    \\  const device uint *words0 = trellis_e + ((size_t)tk * (size_t)OT + output_base / TILE) * PACKED_W;
    \\  const nfrag w0 = nax_wfrag_k<N>(words0, lane);
    \\  const nfrag w1 = nax_wfrag_k<N>(words0 + PACKED_W, lane);
    \\  for (short s = 0; s < 8; s++) {
    \\    right[s] = w0[s];
    \\    right[8 + s] = w1[s];
    \\  }
    \\  nax_left(left, x, run0, uint(IDIM), kbase, origin, nlive);
    \\  op.run(left, right, destination);
    \\  if (n_hi > 0u) {
    \\    nax_left(left, x, run0 + TILE, uint(IDIM), kbase, origin, n_hi);
    \\    op.run(left, right, dest_hi);
    \\  }
    \\}
    \\nax_store(destination, y, run0, uint(ODIM), output_base, origin, nlive);
    \\if (n_hi > 0u) nax_store(dest_hi, y, run0 + TILE, uint(ODIM), output_base, origin, n_hi);
    \\row = run_end;
    \\}
;

/// The NAX body. A lane's x rows are clamped into the input, so a padded row reads a live
/// neighbour whose product is never stored and the loads carry no bounds branch; the k loop is
/// unswitched on the window's second 16-row block and uses native `16x32x32` MMA (2x M5 NAX
/// throughput vs `16x32x16`), with a comptime-folded odd-`IT` tail for `IDIM % 32 != 0` tests.
pub const GEMM_NAX_SOURCE: [:0]const u8 = blk: {
    const decode_w2 =
        \\  const device uint *words = wp;
        \\  const device uint *words1 = wp + k_step;
        \\  wp += 2u * k_step;
        \\  const nfrag w00 = nax_wfrag_k<N>(words, lane);
        \\  const nfrag w01 = nax_wfrag_k<N>(words + PACKED_W, lane);
        \\  const nfrag w10 = nax_wfrag_k<N>(words1, lane);
        \\  const nfrag w11 = nax_wfrag_k<N>(words1 + PACKED_W, lane);
        \\  for (short s = 0; s < 8; s++) {
        \\    right[s] = w00[s];
        \\    right[8 + s] = w01[s];
        \\    right[16 + s] = w10[s];
        \\    right[24 + s] = w11[s];
        \\  }
        \\
    ;
    const open_loop =
        \\#pragma clang loop unroll(disable)
        \\for (uint tk = 0u; tk + 1u < IT; tk += 2u) {
        \\  const uint kbase = tk * TILE;
        \\
    ;
    break :blk
    \\const bool grid_yx = (WIN >= 65536);
    \\const uint max_win = uint(WIN & 65535);
    \\uint win = grid_yx ? uint(threadgroup_position_in_grid.x) : uint(threadgroup_position_in_grid.y);
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\uint lane = uint(thread_index_in_simdgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_HW = N;
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\const uint start = wstarts[win];
    \\const uint n = wnlive[win];
    \\if (n == 0u || n > max_win) return;
    \\constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, execution_simdgroup> op;
    \\auto left = op.get_left_input_cooperative_tensor<half, half, float>();
    \\auto right = op.get_right_input_cooperative_tensor<half, half, float>();
    \\auto destination = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\auto dest_hi = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\const short2 origin = nax_origin(lane);
    \\const uint output_base = (grid_yx ? uint(threadgroup_position_in_grid.y) : uint(threadgroup_position_in_grid.x)) * 128u + sg * 32u;
    \\const uint last_row = uint(x_shape[0]) - 1u;
    \\const size_t k_step = (size_t)OT * PACKED_W;
    \\uint row = start;
    \\const uint end = start + n;
    \\while (row < end) {
    \\const uint run0 = row;
    \\const uint eid = uint(eids[row]);
    \\uint run_end = row + 1u;
    \\while (run_end < end && uint(eids[run_end]) == eid) run_end++;
    \\const uint nlive = run_end - row;
    \\const uint n_hi = (nlive > TILE) ? (nlive - TILE) : 0u;
    \\nax_zero(destination);
    \\if (n_hi > 0u) nax_zero(dest_hi);
    \\const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW);
    \\const device auto *xl0 = x + nax_row(run0 + uint(origin.y), last_row, uint(IDIM), origin);
    \\const device auto *xl1 = x + nax_row(run0 + uint(origin.y) + 8u, last_row, uint(IDIM), origin);
    \\const device auto *xh0 = x + nax_row(run0 + TILE + uint(origin.y), last_row, uint(IDIM), origin);
    \\const device auto *xh1 = x + nax_row(run0 + TILE + uint(origin.y) + 8u, last_row, uint(IDIM), origin);
    \\const device uint *wp = trellis_e + (size_t)(output_base / TILE) * PACKED_W;
    \\if (n_hi > 0u) {
    \\
    ++ open_loop ++ decode_w2 ++
        \\  const half4 a0 = *(const device half4 *)(xl0 + kbase);
        \\  const half4 a1 = *(const device half4 *)(xl1 + kbase);
        \\  const half4 a2 = *(const device half4 *)(xl0 + kbase + TILE);
        \\  const half4 a3 = *(const device half4 *)(xl1 + kbase + TILE);
        \\  for (uint c = 0u; c < 4u; c++) { left[c] = a0[c]; left[4u + c] = a1[c]; left[8u + c] = a2[c]; left[12u + c] = a3[c]; }
        \\  op.run(left, right, destination);
        \\  const half4 b0 = *(const device half4 *)(xh0 + kbase);
        \\  const half4 b1 = *(const device half4 *)(xh1 + kbase);
        \\  const half4 b2 = *(const device half4 *)(xh0 + kbase + TILE);
        \\  const half4 b3 = *(const device half4 *)(xh1 + kbase + TILE);
        \\  for (uint c = 0u; c < 4u; c++) { left[c] = b0[c]; left[4u + c] = b1[c]; left[8u + c] = b2[c]; left[12u + c] = b3[c]; }
        \\  op.run(left, right, dest_hi);
        \\}
        \\} else {
        \\
    ++ open_loop ++ decode_w2 ++
        \\  const half4 a0 = *(const device half4 *)(xl0 + kbase);
        \\  const half4 a1 = *(const device half4 *)(xl1 + kbase);
        \\  const half4 a2 = *(const device half4 *)(xl0 + kbase + TILE);
        \\  const half4 a3 = *(const device half4 *)(xl1 + kbase + TILE);
        \\  for (uint c = 0u; c < 4u; c++) { left[c] = a0[c]; left[4u + c] = a1[c]; left[8u + c] = a2[c]; left[12u + c] = a3[c]; }
        \\  op.run(left, right, destination);
        \\}
        \\}
        \\if ((IT & 1u) != 0u) {
        \\  const uint ktail = (IT - 1u) * TILE;
        \\  const nfrag w00 = nax_wfrag_k<N>(wp, lane);
        \\  const nfrag w01 = nax_wfrag_k<N>(wp + PACKED_W, lane);
        \\  for (short s = 0; s < 8; s++) {
        \\    right[s] = w00[s];
        \\    right[8 + s] = w01[s];
        \\    right[16 + s] = half(0.0h);
        \\    right[24 + s] = half(0.0h);
        \\  }
        \\  const half4 a0 = *(const device half4 *)(xl0 + ktail);
        \\  const half4 a1 = *(const device half4 *)(xl1 + ktail);
        \\  for (uint c = 0u; c < 4u; c++) { left[c] = a0[c]; left[4u + c] = a1[c]; left[8u + c] = half(0.0h); left[12u + c] = half(0.0h); }
        \\  op.run(left, right, destination);
        \\  if (n_hi > 0u) {
        \\    const half4 b0 = *(const device half4 *)(xh0 + ktail);
        \\    const half4 b1 = *(const device half4 *)(xh1 + ktail);
        \\    for (uint c = 0u; c < 4u; c++) { left[c] = b0[c]; left[4u + c] = b1[c]; left[8u + c] = half(0.0h); left[12u + c] = half(0.0h); }
        \\    op.run(left, right, dest_hi);
        \\  }
        \\}
        \\nax_store(destination, y, run0, uint(ODIM), output_base, origin, nlive);
        \\if (n_hi > 0u) nax_store(dest_hi, y, run0 + TILE, uint(ODIM), output_base, origin, n_hi);
        \\row = run_end;
        \\}
    ;
};

pub const GEMM_NAX_TM_SOURCE: [:0]const u8 = metalReplaceFound(
    metalReplaceFound(GEMM_NAX_SOURCE, "const device uint *wp = trellis_e + (size_t)(output_base / TILE) * PACKED_W;", "const device uint *wp = trellis_e + (size_t)(output_base / (2u * TILE)) * (size_t)IT * 2u * PACKED_W;"),
    "const size_t k_step = (size_t)OT * PACKED_W;",
    "const size_t k_step = 2u * PACKED_W;",
);

const kpar_step =
    \\      const nfrag w00 = nax_wfrag_k<N>(wp, lane);
    \\      const nfrag w01 = nax_wfrag_k<N>(wp + PACKED_W, lane);
    \\      const nfrag w10 = nax_wfrag_k<N>(wp + k_step, lane);
    \\      const nfrag w11 = nax_wfrag_k<N>(wp + k_step + PACKED_W, lane);
    \\      wp += wp_stride;
    \\      for (short s = 0; s < 8; s++) {
    \\        right[s] = w00[s];
    \\        right[8 + s] = w01[s];
    \\        right[16 + s] = w10[s];
    \\        right[24 + s] = w11[s];
    \\      }
    \\      const half4 a0 = *(const device half4 *)(x0 + kbase);
    \\      const half4 a1 = short_rows ? a0 : *(const device half4 *)(x1 + kbase);
    \\      const half4 a2 = *(const device half4 *)(x0 + kbase + TILE);
    \\      const half4 a3 = short_rows ? a2 : *(const device half4 *)(x1 + kbase + TILE);
    \\      for (uint c = 0u; c < 4u; c++) { left[c] = a0[c]; left[4u + c] = a1[c]; left[8u + c] = a2[c]; left[12u + c] = a3[c]; }
    \\      op.run(left, right, d);
    \\
;

const kpar_loop =
    \\    const size_t wp_stride = (size_t)(2u * P) * k_step;
    \\    const bool short_rows = chunk <= 8u;
    \\    #pragma clang loop unroll(disable)
    \\    for (uint tk = k; tk < pairs; tk += P) {
    \\      const uint kbase = tk * 32u;
    \\
++ kpar_step ++
    \\    }
;

// A short run consumes only the first eight MMA rows. Keep the second row
// load and the dynamic K split out of the loop on full pairs of KPAR=8 steps.
const kpar_short_loop =
    \\    if (k8 && chunk <= 8u && (IT & 31u) == 0u) {
    \\      const size_t wp_stride = 16u * k_step;
    \\      constexpr bool short_rows = true;
    \\      #pragma clang loop unroll_count(2)
    \\      for (uint t = 0u; t < IT / 16u; t++) {
    \\        const uint kbase = (sg + t * 8u) * 32u;
    \\
++ kpar_step ++
    \\      }
    \\    } else {
    \\
++ kpar_loop ++
    \\
    \\    }
;

/// Narrow-TG K-parallel lossless F16 NAX MoE GEMM (`BN=32`, `256t` = 8 SGs, `8 KiB` TG reduction):
/// uses native `16x32x32` MMA, dynamically selecting `KPAR=8` (`1M x 8K`) when a run chunk has `<= 16`
/// rows and `KPAR=4` (`2M x 4K`) when `> 16` rows, avoiding INT8 quantization on low-M expert runs.
pub const GEMM_NAX_KPAR_SOURCE: [:0]const u8 =
    \\const bool grid_yx = (WIN & 65536) != 0;
    \\const bool grouped = (WIN & 131072) != 0;
    \\const uint max_win = uint(WIN & 65535);
    \\const uint first_win = grid_yx ? uint(threadgroup_position_in_grid.x) : uint(threadgroup_position_in_grid.y);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_HW = N;
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\const uint output_base = (grid_yx ? uint(threadgroup_position_in_grid.y) : uint(threadgroup_position_in_grid.x)) * 32u;
    \\if (output_base >= uint(ODIM)) return;
    \\const short2 origin = nax_origin(lane);
    \\const size_t k_step = (size_t)OT * PACKED_W;
    \\const uint pairs = IT >> 1u;
    \\threadgroup float4 scratch[512];
    \\constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, execution_simdgroup> op;
    \\const uint stride = grid_yx ? threadgroups_per_grid.x : threadgroups_per_grid.y;
    \\const uint limit = grouped ? uint(wnlive_shape[0]) : stride;
    \\for (uint win = first_win; win < limit; win += stride) {
    \\const uint n = wnlive[win];
    \\if (n == 0u || n > max_win) return;
    \\const uint start = wstarts[win];
    \\uint row = start;
    \\const uint end = start + n;
    \\while (row < end) {
    \\  const uint run0 = row;
    \\  const uint eid = uint(eids[row]);
    \\  uint run_end = grouped ? end : row + 1u;
    \\  while (run_end < end && uint(eids[run_end]) == eid) run_end++;
    \\  const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW);
    \\  const device uint *wp_base = trellis_e + (size_t)(output_base / TILE) * PACKED_W;
    \\  const bool is_cont = (win > 0u && run0 == start && (grouped || (wnlive[win - 1u] > 0u && (wstarts[win - 1u] + wnlive[win - 1u]) == start)) && uint(eids[run0 - 1u]) == eid);
    \\  const bool k8 = (max_win <= 16u) || (!is_cont && (run_end - run0) <= 16u);
    \\  // Reuse the final live activation for padding instead of fetching later experts.
    \\  const uint last_row = min(run_end, uint(x_shape[0])) - 1u;
    \\  uint base_r = run0;
    \\  while (base_r < run_end) {
    \\    const uint chunk = run_end - base_r;
    \\    const uint P = k8 ? 8u : 4u;
    \\    const uint R = k8 ? 4u : 2u;
    \\    const uint tile = k8 ? 0u : (sg >> 2u);
    \\    const uint k = k8 ? sg : (sg & 3u);
    \\    const uint m_base = base_r + tile * 16u;
    \\    const uint m_live = (m_base < run_end) ? min(16u, run_end - m_base) : 0u;
    \\    auto left = op.get_left_input_cooperative_tensor<half, half, float>();
    \\    auto right = op.get_right_input_cooperative_tensor<half, half, float>();
    \\    auto d = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\    nax_zero(d);
    \\    const device auto *x0 = x + nax_row(m_base + uint(origin.y), last_row, uint(IDIM), origin);
    \\    const device auto *x1 = x + nax_row(m_base + uint(origin.y) + 8u, last_row, uint(IDIM), origin);
    \\    const device uint *wp = wp_base + (size_t)(2u * k) * k_step;
    \\
++ kpar_loop ++
    \\
    \\    if ((IT & 1u) != 0u && k == 0u) {
    \\      const uint ktail = (IT - 1u) * TILE;
    \\      const device uint *wt = wp_base + (size_t)(IT - 1u) * k_step;
    \\      const nfrag w00 = nax_wfrag_k<N>(wt, lane);
    \\      const nfrag w01 = nax_wfrag_k<N>(wt + PACKED_W, lane);
    \\      for (short s = 0; s < 8; s++) {
    \\        right[s] = w00[s];
    \\        right[8 + s] = w01[s];
    \\        right[16 + s] = half(0.0h);
    \\        right[24 + s] = half(0.0h);
    \\      }
    \\      const half4 a0 = *(const device half4 *)(x0 + ktail);
    \\      const half4 a1 = *(const device half4 *)(x1 + ktail);
    \\      for (uint c = 0u; c < 4u; c++) { left[c] = a0[c]; left[4u + c] = a1[c]; left[8u + c] = half(0.0h); left[12u + c] = half(0.0h); }
    \\      op.run(left, right, d);
    \\    }
    \\    // SG 0 and SG 4 each finish 16 columns. Keep their own quarter in
    \\    // registers and publish the other one, preserving the (s, s+4) sum order.
    \\    if (k8 && chunk <= 8u) {
    \\      const bool live_lane = uint(origin.y) < chunk;
    \\      const uint slot = k * 64u + lane;
    \\      if (k != 0u && live_lane) scratch[slot] = float4(d[0], d[1], d[2], d[3]);
    \\      if (k != 4u && live_lane) scratch[slot + 32u] = float4(d[8], d[9], d[10], d[11]);
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      if ((k == 0u || k == 4u) && live_lane) {
    \\        const uint off = k * 8u + lane;
    \\        float4 v = k == 0u ? float4(d[0], d[1], d[2], d[3]) + scratch[256u + off]
    \\                           : scratch[off] + float4(d[8], d[9], d[10], d[11]);
    \\        #pragma clang loop unroll(full)
    \\        for (uint s = 1u; s < 4u; s++)
    \\          v += scratch[s * 64u + off] + scratch[(s + 4u) * 64u + off];
    \\        const uint col = output_base + k * 4u + uint(origin.x);
    \\        const size_t dst = (size_t)(m_base + uint(origin.y)) * uint(ODIM) + col;
    \\        *(device half4 *)(y + dst) = half4(trellis_out(v.x), trellis_out(v.y), trellis_out(v.z), trellis_out(v.w));
    \\      }
    \\      if (run_end < end) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      break;
    \\    }
    \\    const uint sbase = tile * R * 128u + lane;
    \\    if (k >= R) {
    \\      #pragma clang loop unroll(full)
    \\      for (uint j = 0u; j < 4u; j++) {
    \\        scratch[sbase + (k - R) * 128u + j * 32u] = float4(d[4u * j], d[4u * j + 1u], d[4u * j + 2u], d[4u * j + 3u]);
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (k < R) {
    \\      #pragma clang loop unroll(full)
    \\      for (uint j = 0u; j < 4u; j++) {
    \\        const float4 v = scratch[sbase + k * 128u + j * 32u];
    \\        d[4u * j] += v.x; d[4u * j + 1u] += v.y; d[4u * j + 2u] += v.z; d[4u * j + 3u] += v.w;
    \\      }
    \\      if (k > 0u) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint j = 0u; j < 4u; j++) {
    \\          scratch[sbase + k * 128u + j * 32u] = float4(d[4u * j], d[4u * j + 1u], d[4u * j + 2u], d[4u * j + 3u]);
    \\        }
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (k == 0u) {
    \\      for (uint s = 1u; s < R; s++) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint j = 0u; j < 4u; j++) {
    \\          const float4 v = scratch[sbase + s * 128u + j * 32u];
    \\          d[4u * j] += v.x; d[4u * j + 1u] += v.y; d[4u * j + 2u] += v.z; d[4u * j + 3u] += v.w;
    \\        }
    \\      }
    \\      if (m_live > 0u) nax_store(d, y, m_base, uint(ODIM), output_base, origin, m_live);
    \\    }
    \\    base_r += k8 ? chunk : 32u;
    \\    if (base_r < run_end || run_end < end) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  row = run_end;
    \\}
    \\if (win + stride < limit) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
;

pub const GEMM_NAX_KPAR_TM_SOURCE: [:0]const u8 = metalReplaceFound(
    metalReplaceFound(metalReplaceFound(GEMM_NAX_KPAR_SOURCE, kpar_loop, kpar_short_loop), "const device uint *wp_base = trellis_e + (size_t)(output_base / TILE) * PACKED_W;", "const device uint *wp_base = trellis_e + (size_t)(output_base / (2u * TILE)) * (size_t)IT * 2u * PACKED_W;"),
    "const size_t k_step = (size_t)OT * PACKED_W;",
    "const size_t k_step = 2u * PACKED_W;",
);

/// Local activation tiles keep their original MMA order. Physical pitches
/// and the origin are measured in tiles of the resident expert's projection.
pub fn residentGemm(comptime source: []const u8, comptime pair_major: bool) [:0]const u8 {
    const origin = if (pair_major)
        "(size_t)(OT_LO / 2) * IT_STRIDE * 2u + (size_t)IT_LO * 2u"
    else
        "(size_t)IT_LO * OT_STRIDE + size_t(OT_LO)";
    const located = comptime metalReplaceFound(source, "((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW", "((size_t)eid * IT_STRIDE * OT_STRIDE + " ++ origin ++ ") * PACKED_HW");
    return if (pair_major)
        metalReplaceFound(located, "(size_t)IT * 2u", "(size_t)IT_STRIDE * 2u")
    else
        metalReplaceFound(located, "(size_t)OT", "(size_t)OT_STRIDE");
}

/// Metallib-folded variant of `residentGemm`: when `IT_STRIDE`/`OT_STRIDE`/`IT_LO`/`OT_LO` are 0
/// (TP1 default function constants), Metal PSO specialization constant-folds every ternary away.
pub fn foldResidentGemm(comptime source: []const u8, comptime pair_major: bool) [:0]const u8 {
    const its = "(IT_STRIDE != 0 ? size_t(IT_STRIDE) : size_t(IT))";
    const ots = "(OT_STRIDE != 0 ? size_t(OT_STRIDE) : size_t(OT))";
    const origin = if (pair_major)
        "size_t(OT_LO / 2) * " ++ its ++ " * 2u + size_t(IT_LO) * 2u"
    else
        "size_t(IT_LO) * " ++ ots ++ " + size_t(OT_LO)";
    const located = comptime metalReplaceFound(source, "((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW", "((size_t)eid * " ++ its ++ " * " ++ ots ++ " + " ++ origin ++ ") * PACKED_HW");
    return if (pair_major)
        metalReplaceFound(located, "(size_t)IT * 2u", its ++ " * 2u")
    else
        metalReplaceFound(located, "(size_t)OT", ots);
}

pub const GEMM_SIMDMAT_TM_SOURCE: [:0]const u8 = metalReplaceFound(
    metalReplaceFound(GEMM_SIMDMAT_SOURCE, "(size_t)N) + (col0 / TILE) * PACKED_W;", "(size_t)N) + (col0 / (2u * TILE)) * (size_t)IT * 2u * PACKED_W;"),
    "tiles + (size_t)tk * (size_t)OT * (size_t)PACKED_W;",
    "tiles + (size_t)tk * 2u * (size_t)PACKED_W;",
);

pub const GEMM_SORTED_TM_SOURCE: [:0]const u8 = metalReplaceFound(
    GEMM_SORTED_SOURCE,
    "(trellis + ((((size_t)eid * (size_t)IT + tk) * (size_t)OT + ot) * PACKED_HW));",
    "(trellis + (((size_t)eid * (size_t)IT * (size_t)OT + ((((size_t)(ot >> 1u) * (size_t)IT + tk) << 1u) + (ot & 1u))) * PACKED_HW));",
);

pub const TOKEN_PAIR_PREPARE_SOURCE: [:0]const u8 =
    \\uint block = uint(threadgroup_position_in_grid.x);
    \\uint slot = uint(threadgroup_position_in_grid.y);
    \\ushort lane = thread_index_in_simdgroup;
    \\const uint eid = uint(slots[slot]);
    \\if (eid >= uint(suhg_shape[0])) return;
    \\const uint orig = uint(order[slot]);
    \\const uint row = orig / uint(TOPK);
    \\const uint base = block * 128u;
    \\const size_t xb = (size_t)row * (size_t)(IDIM) + base;
    \\const size_t yb = (size_t)slot * (size_t)(IDIM) + base;
    \\const size_t sb = (size_t)eid * (size_t)(IDIM) + base;
    \\const float x0 = float(x[xb + lane]);
    \\const float x1 = float(x[xb + lane + 32u]);
    \\const float x2 = float(x[xb + lane + 64u]);
    \\const float x3 = float(x[xb + lane + 96u]);
    \\float4 v = float4(
    \\  x0 * float(suhg[sb + lane]),
    \\  x1 * float(suhg[sb + lane + 32u]),
    \\  x2 * float(suhg[sb + lane + 64u]),
    \\  x3 * float(suhg[sb + lane + 96u]));
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\const float sc = 0.08838834764831845f;
    \\float s0 = v.x + v.y;
    \\float s1 = v.x - v.y;
    \\float s2 = v.z + v.w;
    \\float s3 = v.z - v.w;
    \\yg[yb + lane] = half((s0 + s2) * sc);
    \\yg[yb + lane + 32u] = half((s1 + s3) * sc);
    \\yg[yb + lane + 64u] = half((s0 - s2) * sc);
    \\yg[yb + lane + 96u] = half((s1 - s3) * sc);
    \\v = float4(
    \\  x0 * float(suhu[sb + lane]),
    \\  x1 * float(suhu[sb + lane + 32u]),
    \\  x2 * float(suhu[sb + lane + 64u]),
    \\  x3 * float(suhu[sb + lane + 96u]));
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\s0 = v.x + v.y;
    \\s1 = v.x - v.y;
    \\s2 = v.z + v.w;
    \\s3 = v.z - v.w;
    \\yu[yb + lane] = half((s0 + s2) * sc);
    \\yu[yb + lane + 32u] = half((s1 + s3) * sc);
    \\yu[yb + lane + 64u] = half((s0 - s2) * sc);
    \\yu[yb + lane + 96u] = half((s1 - s3) * sc);
;

/// Multi-row (4 SGs x 8 rows = 32 rows/TG) `TOKEN_PAIR_PREPARE_SOURCE` caching `suhg`/`suhu` across
/// consecutive sorted slots of the same expert; bit-exact with `TOKEN_PAIR_PREPARE_SOURCE`.
pub const TOKEN_PAIR_PREPARE_MULTI_SOURCE: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint nslots = uint(slots_shape[0]);
    \\const uint base = block * 128u;
    \\const uint slot0 = uint(threadgroup_position_in_grid.y) * 32u + sg;
    \\const float sc = 0.08838834764831845f;
    \\uint prev_eid = 0xffffffffu;
    \\float4 shg = 0.0f;
    \\float4 shu = 0.0f;
    \\for (uint r = 0u; r < 8u; r++) {
    \\  const uint slot = slot0 + r * 4u;
    \\  if (slot >= nslots) break;
    \\  const uint eid = uint(slots[slot]);
    \\  if (eid >= uint(suhg_shape[0])) continue;
    \\  if (eid != prev_eid) {
    \\    prev_eid = eid;
    \\    const size_t sb = (size_t)eid * (size_t)(IDIM) + base + (size_t)lane * 4u;
    \\    shg = float4(*(const device half4 *)(suhg + sb));
    \\    shu = float4(*(const device half4 *)(suhu + sb));
    \\  }
    \\  const uint orig = uint(order[slot]);
    \\  const uint row = orig / uint(TOPK);
    \\  const size_t xb = (size_t)row * (size_t)(IDIM) + base + (size_t)lane * 4u;
    \\  const size_t yb = (size_t)slot * (size_t)(IDIM) + base + (size_t)lane * 4u;
    \\  float4 x4;
    \\  if constexpr (sizeof(x[0]) == 2) {
    \\    auto x_val = x[0];
    \\    if constexpr (float(decltype(x_val)(1.00390625f)) == 1.0f) {
    \\      const ushort4 u = *(const device ushort4 *)((const device ushort *)x + xb);
    \\      x4 = as_type<float4>(uint4(u) << 16u);
    \\    } else {
    \\      x4 = float4(*(const device half4 *)(x + xb));
    \\    }
    \\  } else {
    \\    x4 = float4(*(const device float4 *)(x + xb));
    \\  }
    \\  float4 v = x4 * shg;
    \\  const float s0 = v.x + v.y, s1 = v.x - v.y, s2 = v.z + v.w, s3 = v.z - v.w;
    \\  v = float4(s0 + s2, s1 + s3, s0 - s2, s1 - s3);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float4 p = simd_shuffle_xor(v, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v = lower ? (v + p) : (p - v);
    \\  }
    \\  *(device half4 *)(yg + yb) = half4(v * sc);
    \\  v = x4 * shu;
    \\  const float t0 = v.x + v.y, t1 = v.x - v.y, t2 = v.z + v.w, t3 = v.z - v.w;
    \\  v = float4(t0 + t2, t1 + t3, t0 - t2, t1 - t3);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float4 p = simd_shuffle_xor(v, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v = lower ? (v + p) : (p - v);
    \\  }
    \\  *(device half4 *)(yu + yb) = half4(v * sc);
    \\}
;

pub const TOKEN_SCATTER_SOURCE: [:0]const u8 =
    \\uint col = uint(thread_position_in_grid.x);
    \\uint slot = uint(thread_position_in_grid.y);
    \\if (col >= uint(DIM)) return;
    \\const uint orig = uint(order[slot]);
    \\y[(size_t)orig * (size_t)(DIM) + col] = x[(size_t)slot * (size_t)(DIM) + col];
;

pub const PREPARE_SOURCE: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint nslots = uint(slots_shape[0]);
    \\const uint base = block * 128u;
    \\const uint slot0 = uint(threadgroup_position_in_grid.y) * 32u + sg;
    \\const float sc = 0.08838834764831845f;
    \\uint prev_eid = 0xffffffffu;
    \\float4 sh = 0.0f;
    \\for (uint r = 0u; r < 8u; r++) {
    \\  const uint slot = slot0 + r * 4u;
    \\  if (slot >= nslots) break;
    \\  const uint eid = uint(slots[slot]);
    \\  if (eid != prev_eid) {
    \\    prev_eid = eid;
    \\    const size_t sb = (size_t)eid * (size_t)(IDIM) + base;
    \\    sh = float4(float(suh[sb + lane]), float(suh[sb + lane + 32u]), float(suh[sb + lane + 64u]), float(suh[sb + lane + 96u]));
    \\  }
    \\  const size_t xb = (size_t)slot * (size_t)(IDIM) + base;
    \\  float4 v = float4(
    \\    float(x[xb + lane]) * sh.x,
    \\    float(x[xb + lane + 32u]) * sh.y,
    \\    float(x[xb + lane + 64u]) * sh.z,
    \\    float(x[xb + lane + 96u]) * sh.w);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  const float s0 = v.x + v.y;
    \\  const float s1 = v.x - v.y;
    \\  const float s2 = v.z + v.w;
    \\  const float s3 = v.z - v.w;
    \\  y[xb + lane] = half((s0 + s2) * sc);
    \\  y[xb + lane + 32u] = half((s1 + s3) * sc);
    \\  y[xb + lane + 64u] = half((s0 - s2) * sc);
    \\  y[xb + lane + 96u] = half((s1 - s3) * sc);
    \\}
;

pub const FINISH_SOURCE: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint nslots = uint(slots_shape[0]);
    \\const uint base = block * 128u + (uint)lane * 4u;
    \\const uint slot0 = uint(threadgroup_position_in_grid.y) * 32u + sg;
    \\const float sc = 0.08838834764831845f;
    \\uint prev_eid = 0xffffffffu;
    \\float4 sh = 0.0f;
    \\using Out4 = vec<OutT, 4>;
    \\for (uint r = 0u; r < 8u; r++) {
    \\  const uint slot = slot0 + r * 4u;
    \\  if (slot >= nslots) break;
    \\  const uint eid = uint(slots[slot]);
    \\  if (eid != prev_eid) {
    \\    prev_eid = eid;
    \\    const size_t sb = (size_t)eid * (size_t)(ODIM) + base;
    \\    sh = float4(*(const device half4 *)(svh + sb));
    \\  }
    \\  const size_t xb = (size_t)slot * (size_t)(ODIM) + base;
    \\  float4 v = float4(*(const device half4 *)(inner + xb));
    \\  const float s0 = v.x + v.y, s1 = v.x - v.y, s2 = v.z + v.w, s3 = v.z - v.w;
    \\  v = float4(s0 + s2, s1 + s3, s0 - s2, s1 - s3);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float4 p = simd_shuffle_xor(v, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v = lower ? (v + p) : (p - v);
    \\  }
    \\  *(device Out4 *)(y + xb) = Out4((v * sc) * sh);
    \\}
;

pub const MID_SOURCE: [:0]const u8 =
    \\uint block = uint(threadgroup_position_in_grid.x);
    \\uint slot = uint(threadgroup_position_in_grid.y);
    \\ushort lane = thread_index_in_simdgroup;
    \\const uint eid = uint(slots[slot]);
    \\if (eid >= uint(svhg_shape[0])) return;
    \\const uint base = block * 128u;
    \\const size_t xb = (size_t)slot * (size_t)(ODIM) + base;
    \\const size_t sb = (size_t)eid * (size_t)(ODIM) + base;
    \\const float sc = 0.08838834764831845f;
    \\float4 v = float4(float(ig[xb + lane]), float(ig[xb + lane + 32u]), float(ig[xb + lane + 64u]), float(ig[xb + lane + 96u]));
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\float s0 = v.x + v.y;
    \\float s1 = v.x - v.y;
    \\float s2 = v.z + v.w;
    \\float s3 = v.z - v.w;
    \\float g0 = (s0 + s2) * sc * float(svhg[sb + lane]);
    \\float g1 = (s1 + s3) * sc * float(svhg[sb + lane + 32u]);
    \\float g2 = (s0 - s2) * sc * float(svhg[sb + lane + 64u]);
    \\float g3 = (s1 - s3) * sc * float(svhg[sb + lane + 96u]);
    \\v = float4(float(iu[xb + lane]), float(iu[xb + lane + 32u]), float(iu[xb + lane + 64u]), float(iu[xb + lane + 96u]));
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\s0 = v.x + v.y;
    \\s1 = v.x - v.y;
    \\s2 = v.z + v.w;
    \\s3 = v.z - v.w;
    \\float u0 = (s0 + s2) * sc * float(svhu[sb + lane]);
    \\float u1 = (s1 + s3) * sc * float(svhu[sb + lane + 32u]);
    \\float u2 = (s0 - s2) * sc * float(svhu[sb + lane + 64u]);
    \\float u3 = (s1 - s3) * sc * float(svhu[sb + lane + 96u]);
    \\if constexpr (CLAMP_LIMIT > 0) {
    \\  if constexpr (CLAMP_LIMIT <= 128) {
    \\    g0 = min(g0, float(CLAMP_LIMIT)); g1 = min(g1, float(CLAMP_LIMIT));
    \\    g2 = min(g2, float(CLAMP_LIMIT)); g3 = min(g3, float(CLAMP_LIMIT));
    \\    u0 = clamp(u0, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\    u1 = clamp(u1, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\    u2 = clamp(u2, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\    u3 = clamp(u3, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\  }
    \\}
    \\const float ysig0 = 1 / (1 + exp(abs(g0)));
    \\const float ysig1 = 1 / (1 + exp(abs(g1)));
    \\const float ysig2 = 1 / (1 + exp(abs(g2)));
    \\const float ysig3 = 1 / (1 + exp(abs(g3)));
    \\const float sig0 = (g0 < 0) ? ysig0 : 1 - ysig0;
    \\const float sig1 = (g1 < 0) ? ysig1 : 1 - ysig1;
    \\const float sig2 = (g2 < 0) ? ysig2 : 1 - ysig2;
    \\const float sig3 = (g3 < 0) ? ysig3 : 1 - ysig3;
    \\float silu0 = g0 * sig0;
    \\float silu1 = g1 * sig1;
    \\float silu2 = g2 * sig2;
    \\float silu3 = g3 * sig3;
    \\if constexpr (CLAMP_LIMIT > 256) {
    \\  const float plim = float(CLAMP_LIMIT - 256);
    \\  silu0 = min(silu0, plim); silu1 = min(silu1, plim);
    \\  silu2 = min(silu2, plim); silu3 = min(silu3, plim);
    \\  u0 = clamp(u0, -plim, plim);
    \\  u1 = clamp(u1, -plim, plim);
    \\  u2 = clamp(u2, -plim, plim);
    \\  u3 = clamp(u3, -plim, plim);
    \\}
    \\const float h0 = silu0 * u0;
    \\const float h1 = silu1 * u1;
    \\const float h2 = silu2 * u2;
    \\const float h3 = silu3 * u3;
    \\v = float4(h0 * float(suhd[sb + lane]), h1 * float(suhd[sb + lane + 32u]), h2 * float(suhd[sb + lane + 64u]), h3 * float(suhd[sb + lane + 96u]));
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\s0 = v.x + v.y;
    \\s1 = v.x - v.y;
    \\s2 = v.z + v.w;
    \\s3 = v.z - v.w;
    \\yd[xb + lane] = half((s0 + s2) * sc);
    \\yd[xb + lane + 32u] = half((s1 + s3) * sc);
    \\yd[xb + lane + 64u] = half((s0 - s2) * sc);
    \\yd[xb + lane + 96u] = half((s1 - s3) * sc);
;

/// Multi-row (4 SGs x 8 rows = 32 rows/TG) `MID_SOURCE` caching `svhg`/`svhu`/`suhd` across
/// consecutive sorted slots of the same expert; bit-exact with `MID_SOURCE`.
pub const MID_MULTI_SOURCE: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint nslots = uint(slots_shape[0]);
    \\const uint base = block * 128u;
    \\const uint slot0 = uint(threadgroup_position_in_grid.y) * 32u + sg;
    \\const float sc = 0.08838834764831845f;
    \\uint prev_eid = 0xffffffffu;
    \\float4 shg = 0.0f;
    \\float4 shu = 0.0f;
    \\float4 shd = 0.0f;
    \\for (uint r = 0u; r < 8u; r++) {
    \\  const uint slot = slot0 + r * 4u;
    \\  if (slot >= nslots) break;
    \\  const uint eid = uint(slots[slot]);
    \\  if (eid >= uint(svhg_shape[0])) continue;
    \\  if (eid != prev_eid) {
    \\    prev_eid = eid;
    \\    const size_t sb = (size_t)eid * (size_t)(ODIM) + base;
    \\    shg = float4(float(svhg[sb + lane]), float(svhg[sb + lane + 32u]), float(svhg[sb + lane + 64u]), float(svhg[sb + lane + 96u]));
    \\    shu = float4(float(svhu[sb + lane]), float(svhu[sb + lane + 32u]), float(svhu[sb + lane + 64u]), float(svhu[sb + lane + 96u]));
    \\    shd = float4(float(suhd[sb + lane]), float(suhd[sb + lane + 32u]), float(suhd[sb + lane + 64u]), float(suhd[sb + lane + 96u]));
    \\  }
    \\  const size_t xb = (size_t)slot * (size_t)(ODIM) + base;
    \\  float4 v = float4(float(ig[xb + lane]), float(ig[xb + lane + 32u]), float(ig[xb + lane + 64u]), float(ig[xb + lane + 96u]));
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  float s0 = v.x + v.y;
    \\  float s1 = v.x - v.y;
    \\  float s2 = v.z + v.w;
    \\  float s3 = v.z - v.w;
    \\  float g0 = (s0 + s2) * sc * shg.x;
    \\  float g1 = (s1 + s3) * sc * shg.y;
    \\  float g2 = (s0 - s2) * sc * shg.z;
    \\  float g3 = (s1 - s3) * sc * shg.w;
    \\  v = float4(float(iu[xb + lane]), float(iu[xb + lane + 32u]), float(iu[xb + lane + 64u]), float(iu[xb + lane + 96u]));
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  float u0 = (s0 + s2) * sc * shu.x;
    \\  float u1 = (s1 + s3) * sc * shu.y;
    \\  float u2 = (s0 - s2) * sc * shu.z;
    \\  float u3 = (s1 - s3) * sc * shu.w;
    \\  if constexpr (CLAMP_LIMIT > 0) {
    \\    if constexpr (CLAMP_LIMIT <= 128) {
    \\      g0 = min(g0, float(CLAMP_LIMIT)); g1 = min(g1, float(CLAMP_LIMIT));
    \\      g2 = min(g2, float(CLAMP_LIMIT)); g3 = min(g3, float(CLAMP_LIMIT));
    \\      u0 = clamp(u0, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\      u1 = clamp(u1, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\      u2 = clamp(u2, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\      u3 = clamp(u3, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\    }
    \\  }
    \\  const float ysig0 = 1 / (1 + exp(abs(g0)));
    \\  const float ysig1 = 1 / (1 + exp(abs(g1)));
    \\  const float ysig2 = 1 / (1 + exp(abs(g2)));
    \\  const float ysig3 = 1 / (1 + exp(abs(g3)));
    \\  const float sig0 = (g0 < 0) ? ysig0 : 1 - ysig0;
    \\  const float sig1 = (g1 < 0) ? ysig1 : 1 - ysig1;
    \\  const float sig2 = (g2 < 0) ? ysig2 : 1 - ysig2;
    \\  const float sig3 = (g3 < 0) ? ysig3 : 1 - ysig3;
    \\  float silu0 = g0 * sig0;
    \\  float silu1 = g1 * sig1;
    \\  float silu2 = g2 * sig2;
    \\  float silu3 = g3 * sig3;
    \\  if constexpr (CLAMP_LIMIT > 256) {
    \\    const float plim = float(CLAMP_LIMIT - 256);
    \\    silu0 = min(silu0, plim); silu1 = min(silu1, plim);
    \\    silu2 = min(silu2, plim); silu3 = min(silu3, plim);
    \\    u0 = clamp(u0, -plim, plim);
    \\    u1 = clamp(u1, -plim, plim);
    \\    u2 = clamp(u2, -plim, plim);
    \\    u3 = clamp(u3, -plim, plim);
    \\  }
    \\  const float h0 = silu0 * u0;
    \\  const float h1 = silu1 * u1;
    \\  const float h2 = silu2 * u2;
    \\  const float h3 = silu3 * u3;
    \\  v = float4(h0 * shd.x, h1 * shd.y, h2 * shd.z, h3 * shd.w);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  yd[xb + lane] = half((s0 + s2) * sc);
    \\  yd[xb + lane + 32u] = half((s1 + s3) * sc);
    \\  yd[xb + lane + 64u] = half((s0 - s2) * sc);
    \\  yd[xb + lane + 96u] = half((s1 - s3) * sc);
    \\}
;

pub const REDUCE_SOURCE: [:0]const u8 =
    \\threadgroup float vals[uint(TOPK) * 128u];
    \\uint block = uint(threadgroup_position_in_grid.x);
    \\uint row = uint(threadgroup_position_in_grid.y);
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\ushort lane = thread_index_in_simdgroup;
    \\const uint base = block * 128u;
    \\const uint slot = row * uint(TOPK) + sg;
    \\const uint eid = uint(slots[slot]);
    \\const size_t xb = (size_t)slot * (size_t)(ODIM) + base;
    \\const size_t sb = (size_t)eid * (size_t)(ODIM) + base;
    \\const float scv = 0.08838834764831845f;
    \\float4 v = float4(float(inner[xb + lane]), float(inner[xb + lane + 32u]), float(inner[xb + lane + 64u]), float(inner[xb + lane + 96u]));
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\const float s0 = v.x + v.y;
    \\const float s1 = v.x - v.y;
    \\const float s2 = v.z + v.w;
    \\const float s3 = v.z - v.w;
    \\vals[sg * 128u + lane] = (s0 + s2) * scv * float(svh[sb + lane]);
    \\vals[sg * 128u + lane + 32u] = (s1 + s3) * scv * float(svh[sb + lane + 32u]);
    \\vals[sg * 128u + lane + 64u] = (s0 - s2) * scv * float(svh[sb + lane + 64u]);
    \\vals[sg * 128u + lane + 96u] = (s1 - s3) * scv * float(svh[sb + lane + 96u]);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (uint(TOPK) >= 4u) {
    \\  if (sg < 4u) {
    \\    const uint c = sg * 32u + lane;
    \\    float a = 0.0f;
    \\    for (uint k = 0u; k < uint(TOPK); k++) {
    \\      const float w = float(sc[row * uint(TOPK) + k]);
    \\      if (w != 0.0f) a += vals[k * 128u + c] * w;
    \\    }
    \\    const size_t yb = (size_t)row * (size_t)(ODIM) + base;
    \\    y[yb + c] = T(a);
    \\  }
    \\} else if (sg == 0u) {
    \\  float a0 = 0.0f;
    \\  float a1 = 0.0f;
    \\  float a2 = 0.0f;
    \\  float a3 = 0.0f;
    \\  for (uint k = 0u; k < uint(TOPK); k++) {
    \\    const float w = float(sc[row * uint(TOPK) + k]);
    \\    if (w != 0.0f) {
    \\      a0 += vals[k * 128u + lane] * w;
    \\      a1 += vals[k * 128u + lane + 32u] * w;
    \\      a2 += vals[k * 128u + lane + 64u] * w;
    \\      a3 += vals[k * 128u + lane + 96u] * w;
    \\    }
    \\  }
    \\  const size_t yb = (size_t)row * (size_t)(ODIM) + base;
    \\  y[yb + lane] = T(a0);
    \\  y[yb + lane + 32u] = T(a1);
    \\  y[yb + lane + 64u] = T(a2);
    \\  y[yb + lane + 96u] = T(a3);
    \\}
;

pub const REDUCE_SHARED_SOURCE: [:0]const u8 = blk: {
    const stores =
        \\  y[yb + lane] = T(a0);
        \\  y[yb + lane + 32u] = T(a1);
        \\  y[yb + lane + 64u] = T(a2);
        \\  y[yb + lane + 96u] = T(a3);
    ;
    // Preserve the separate routed store's rounding before the shared addition.
    const r0 = metalReplaceFound(REDUCE_SOURCE, "    y[yb + c] = T(a);", "    y[yb + c] = T(float(T(a)) + float(shared[yb + c]));");
    break :blk metalReplaceFound(r0, stores,
        \\  y[yb + lane] = T(float(T(a0)) + float(shared[yb + lane]));
        \\  y[yb + lane + 32u] = T(float(T(a1)) + float(shared[yb + lane + 32u]));
        \\  y[yb + lane + 64u] = T(float(T(a2)) + float(shared[yb + lane + 64u]));
        \\  y[yb + lane + 96u] = T(float(T(a3)) + float(shared[yb + lane + 96u]));
    );
};

pub const REDUCE_SHARED_REDO_SOURCE: [:0]const u8 = metalReplaceFound(REDUCE_SHARED_SOURCE,
    \\const size_t xb = (size_t)slot * (size_t)(ODIM) + base;
    \\const size_t sb = (size_t)eid * (size_t)(ODIM) + base;
    \\const float scv = 0.08838834764831845f;
    \\float4 v = float4(float(inner[xb + lane]), float(inner[xb + lane + 32u]), float(inner[xb + lane + 64u]), float(inner[xb + lane + 96u]));
,
    \\const int at = redo[slot];
    \\const device half *rows_in = at >= 0 ? part : inner;
    \\const size_t xb = (size_t)(at >= 0 ? uint(at) : slot) * (size_t)(ODIM) + base;
    \\const size_t sb = (size_t)eid * (size_t)(ODIM) + base;
    \\const float scv = 0.08838834764831845f;
    \\float4 v = float4(float(rows_in[xb + lane]), float(rows_in[xb + lane + 32u]), float(rows_in[xb + lane + 64u]), float(rows_in[xb + lane + 96u]));
);

/// `REDUCE_SHARED_SOURCE` fused with 4-copy hyper-connection stream expand (`[rows, 4, ODIM]`, element type `XT`):
/// rounds `T(float(T(a)) + float(shared[...]))` to `XT`, then writes
/// `XT(post[k] * yv + ((c0 * x0 + c1 * x1) + (c2 * x2 + c3 * x3)))` with 10-bit mantissa-truncated `x1` and `comb`,
/// matching `REDUCE_EXPAND_SOURCE` / `hcExpandFused` bit-for-bit.
pub const REDUCE_SHARED_EXPAND_SOURCE: [:0]const u8 = blk: {
    const c_head_old =
        \\    const uint c = sg * 32u + lane;
        \\    float a = 0.0f;
    ;
    const c_head_new =
        \\    const uint c = sg * 32u + lane;
        \\    const size_t yb = (size_t)row * (size_t)(ODIM) + base;
        \\    const size_t xo = (size_t)row * 4u * (size_t)(ODIM) + base;
        \\    const float shv = float(shared[yb + c]);
        \\    float xv[4];
        \\    for (uint j = 0u; j < 4u; j++) xv[j] = as_type<float>(as_type<uint>(float(x1[xo + j * uint(ODIM) + c])) & 0xFFFFE000u);
        \\    float cb[16];
        \\    for (uint i = 0u; i < 16u; i++) cb[i] = as_type<float>(as_type<uint>(comb[row * 16u + i]) & 0xFFFFE000u);
        \\    float pv[4];
        \\    for (uint k = 0u; k < 4u; k++) pv[k] = post[row * 4u + k];
        \\    float a = 0.0f;
    ;
    const c_tail_old =
        \\    const size_t yb = (size_t)row * (size_t)(ODIM) + base;
        \\    y[yb + c] = T(a);
    ;
    const c_tail_new =
        \\    {
        \\#pragma clang fp contract(off)
        \\      const float yv = float(XT(T(float(T(a)) + shv)));
        \\      for (uint k = 0u; k < 4u; k++) {
        \\        float p[4];
        \\        for (uint j = 0u; j < 4u; j++) p[j] = cb[j * 4u + k] * xv[j];
        \\        y[xo + k * uint(ODIM) + c] = XT(pv[k] * yv + ((p[0] + p[1]) + (p[2] + p[3])));
        \\      }
        \\    }
    ;
    const s_tail_old =
        \\  const size_t yb = (size_t)row * (size_t)(ODIM) + base;
        \\  y[yb + lane] = T(a0);
        \\  y[yb + lane + 32u] = T(a1);
        \\  y[yb + lane + 64u] = T(a2);
        \\  y[yb + lane + 96u] = T(a3);
    ;
    const s_tail_new =
        \\  const size_t yb = (size_t)row * (size_t)(ODIM) + base;
        \\  const size_t xo = (size_t)row * 4u * (size_t)(ODIM) + base;
        \\  float xv[4][4];
        \\  for (uint u = 0u; u < 4u; u++) {
        \\    for (uint j = 0u; j < 4u; j++) xv[u][j] = as_type<float>(as_type<uint>(float(x1[xo + j * uint(ODIM) + lane + 32u * u])) & 0xFFFFE000u);
        \\  }
        \\  float cb[16];
        \\  for (uint i = 0u; i < 16u; i++) cb[i] = as_type<float>(as_type<uint>(comb[row * 16u + i]) & 0xFFFFE000u);
        \\  float pv[4];
        \\  for (uint k = 0u; k < 4u; k++) pv[k] = post[row * 4u + k];
        \\  {
        \\#pragma clang fp contract(off)
        \\    const float yv[4] = {
        \\      float(XT(T(float(T(a0)) + float(shared[yb + lane])))),
        \\      float(XT(T(float(T(a1)) + float(shared[yb + lane + 32u])))),
        \\      float(XT(T(float(T(a2)) + float(shared[yb + lane + 64u])))),
        \\      float(XT(T(float(T(a3)) + float(shared[yb + lane + 96u])))),
        \\    };
        \\    for (uint u = 0u; u < 4u; u++) {
        \\      for (uint k = 0u; k < 4u; k++) {
        \\        float p[4];
        \\        for (uint j = 0u; j < 4u; j++) p[j] = cb[j * 4u + k] * xv[u][j];
        \\        y[xo + k * uint(ODIM) + lane + 32u * u] = XT(pv[k] * yv[u] + ((p[0] + p[1]) + (p[2] + p[3])));
        \\      }
        \\    }
        \\  }
    ;
    const r0 = metalReplaceFound(REDUCE_SOURCE, c_head_old, c_head_new);
    const r1 = metalReplaceFound(r0, c_tail_old, c_tail_new);
    break :blk metalReplaceFound(r1, s_tail_old, s_tail_new);
};

/// Exact-FP32 variant of `REDUCE_SHARED_EXPAND_SOURCE` (without 10-bit TF32 truncation) for non-NAX GPUs
/// where `hc_expand_v4_fp32` passed the probe.
pub const REDUCE_SHARED_EXPAND_FP32_SOURCE: [:0]const u8 = blk: {
    const r0 = metalReplaceFound(
        REDUCE_SHARED_EXPAND_SOURCE,
        "for (uint j = 0u; j < 4u; j++) xv[j] = as_type<float>(as_type<uint>(float(x1[xo + j * uint(ODIM) + c])) & 0xFFFFE000u);",
        "for (uint j = 0u; j < 4u; j++) xv[j] = float(x1[xo + j * uint(ODIM) + c]);",
    );
    const r1 = metalReplaceFound(
        r0,
        "for (uint i = 0u; i < 16u; i++) cb[i] = as_type<float>(as_type<uint>(comb[row * 16u + i]) & 0xFFFFE000u);",
        "for (uint i = 0u; i < 16u; i++) cb[i] = comb[row * 16u + i];",
    );
    break :blk metalReplaceFound(
        r1,
        "for (uint j = 0u; j < 4u; j++) xv[u][j] = as_type<float>(as_type<uint>(float(x1[xo + j * uint(ODIM) + lane + 32u * u])) & 0xFFFFE000u);",
        "for (uint j = 0u; j < 4u; j++) xv[u][j] = float(x1[xo + j * uint(ODIM) + lane + 32u * u]);",
    );
};

/// `shared` is the shared expert's raw down projection and `gate[row]` its gate logit, both T = bf16. The gate and the
/// product round to T at each step MLX's bf16 Sigmoid and Multiply do, so the sum equals the three-op chain's.
pub const REDUCE_GATED_SHARED_SOURCE: [:0]const u8 = blk: {
    const stores =
        \\  y[yb + lane] = T(a0);
        \\  y[yb + lane + 32u] = T(a1);
        \\  y[yb + lane + 64u] = T(a2);
        \\  y[yb + lane + 96u] = T(a3);
    ;
    const r0 = metalReplaceFound(REDUCE_SOURCE, "    y[yb + c] = T(a);",
        \\    const T lg = gate[row];
        \\    const T ex = T(metal::precise::exp(float(metal::abs(lg))));
        \\    const T rc = T(1.0f / float(T(1.0f + float(ex))));
        \\    const float sig = float(lg < T(0.0f) ? rc : T(1.0f - float(rc)));
        \\    y[yb + c] = T(float(T(a)) + float(T(sig * float(shared[yb + c]))));
    );
    break :blk metalReplaceFound(r0, stores,
        \\  const T lg = gate[row];
        \\  const T ex = T(metal::precise::exp(float(metal::abs(lg))));
        \\  const T rc = T(1.0f / float(T(1.0f + float(ex))));
        \\  const float sig = float(lg < T(0.0f) ? rc : T(1.0f - float(rc)));
        \\  y[yb + lane] = T(float(T(a0)) + float(T(sig * float(shared[yb + lane]))));
        \\  y[yb + lane + 32u] = T(float(T(a1)) + float(T(sig * float(shared[yb + lane + 32u]))));
        \\  y[yb + lane + 64u] = T(float(T(a2)) + float(T(sig * float(shared[yb + lane + 64u]))));
        \\  y[yb + lane + 96u] = T(float(T(a3)) + float(T(sig * float(shared[yb + lane + 96u]))));
    );
};

/// Bias added to `|limit|` in `CLAMP_LIMIT` template/FC integer args to request post-SiLU clamping
/// (`min(silu(g), L) * clamp(u, -L, L)`). Keeps template args non-negative so MLX's JIT identifier
/// hashing never emits a `-` sign.
pub const POST_SILU_CLAMP_BIAS: c_int = 256;

pub fn encodeClampLimit(limit: c_int) c_int {
    return if (limit < 0) POST_SILU_CLAMP_BIAS + @as(c_int, @intCast(@abs(limit))) else limit;
}

pub fn residentMid(comptime source: []const u8) [:0]const u8 {
    return metalReplaceFound(source, "(size_t)eid * (size_t)(ODIM) + base", "(size_t)eid * (size_t)OT_STRIDE + OT_LO + base");
}

pub fn foldResidentMid(comptime source: []const u8) [:0]const u8 {
    return metalReplaceFound(source, "(size_t)eid * (size_t)(ODIM) + base", "(size_t)eid * (size_t)(OT_STRIDE != 0 ? OT_STRIDE : ODIM) + (size_t)OT_LO + base");
}
