//! EXL3 multi-row Metal source templates and fragments (`project_rows` SIMD / SMAT / NAX / Finish / Counted / Row32).
const std = @import("std");
const policy = @import("policy.zig");
const src_f16 = @import("kernels_source_f16.zig");

const PROJECT_ROWS_MAX: c_int = policy.PROJECT_ROWS_MAX;

/// The suh + H128 (or svh + H128) butterfly of one 128-block over a simdgroup, unscaled: lane l holds
/// elements l, l+32, l+64, l+96, in `PREPARE_SOURCE`'s arithmetic order.
pub const ROWS_HELPERS: [:0]const u8 =
    \\static inline size_t trellis_seg_at(uint r, uint col, uint rows, uint odim, uint b1, uint b2, uint b3) {
    \\  const uint lo = col < b1 ? 0u : col < b2 ? b1 : col < b3 ? b2 : b3;
    \\  const uint hi = col < b1 ? b1 : col < b2 ? b2 : col < b3 ? b3 : odim;
    \\  return (size_t)lo * rows + (size_t)r * (hi - lo) + (col - lo);
    \\}
    \\static inline void trellis_store(device float *p, float v) { *p = v; }
    \\static inline void trellis_store(device half *p, float v) { *p = half(v); }
    \\static inline void trellis_store(device bfloat16_t *p, float v) { *p = bfloat16_t(v); }
    \\static inline float4 trellis_h128(float4 v, uint lane) {
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float4 p = simd_shuffle_xor(v, bit);
    \\    v = (lane & bit) == 0u ? v + p : p - v;
    \\  }
    \\  const float s0 = v.x + v.y;
    \\  const float s1 = v.x - v.y;
    \\  const float s2 = v.z + v.w;
    \\  const float s3 = v.z - v.w;
    \\  return float4(s0 + s2, s1 + s3, s0 - s2, s1 - s3);
    \\}
    \\// Four consecutive columns per lane. The two register butterflies precede the five SIMD stages.
    \\static inline float4 trellis_finish4(const device float *part, uint splits, uint stride, uint lane) {
    \\  float4 v = 0.0f;
    \\  for (uint s = 0; s < splits; ++s) v += *((const device float4 *)(part + (size_t)s * stride));
    \\  const float4 a(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    \\  v = float4(a.x + a.z, a.y + a.w, a.x - a.z, a.y - a.w);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float4 other = simd_shuffle_xor(v, bit);
    \\    v = (lane & bit) == 0u ? v + other : other - v;
    \\  }
    \\  return v;
    \\}
    \\template <typename OutT>
    \\static inline OutT trellis_rope_lane(OutT a, uint ch, uint lane, float pf, const device float *freqs, int HD, int RD) {
    \\  #pragma clang fp contract(off)
    \\  const uint HEAD = uint(HD - RD);
    \\  if (ch < HEAD) return a;
    \\  const float xv = float(a);
    \\  const float partner = metal::simd_shuffle_xor(xv, ushort(1));
    \\  const float x1 = (lane & 1u) == 0u ? xv : partner;
    \\  const float x2 = (lane & 1u) == 0u ? partner : xv;
    \\  const float theta = pf * freqs[(ch - HEAD) >> 1u];
    \\  const float cs = metal::precise::cos(theta), sn = metal::precise::sin(theta);
    \\  return OutT((lane & 1u) == 0u ? x1 * cs - x2 * sn : x1 * sn + x2 * cs);
    \\}
    \\
;

/// A chunk's read of row r's 128-block at k: the input times suh, through the input H128.
pub const ROWS_X_PLAIN: []const u8 =
    \\    const auto xr = x + (size_t)r * uint(IDIM) + k;
    \\    const float4 v = trellis_h128(float4(
    \\      float(xr[lane]) * float(suh[k + lane]),
    \\      float(xr[lane + 32u]) * float(suh[k + lane + 32u]),
    \\      float(xr[lane + 64u]) * float(suh[k + lane + 64u]),
    \\      float(xr[lane + 96u]) * float(suh[k + lane + 96u])), lane);
    \\
;

/// `ROWS_X_PLAIN` over f32 rows, each element rounded to bf16 as it is read (`Mode.thru_bf16`).
pub const ROWS_X_THRU: []const u8 =
    \\    const auto xr = x + (size_t)r * uint(IDIM) + k;
    \\    const float4 v = trellis_h128(float4(
    \\      float(bfloat16_t(xr[lane])) * float(suh[k + lane]),
    \\      float(bfloat16_t(xr[lane + 32u])) * float(suh[k + lane + 32u]),
    \\      float(bfloat16_t(xr[lane + 64u])) * float(suh[k + lane + 64u]),
    \\      float(bfloat16_t(xr[lane + 96u])) * float(suh[k + lane + 96u])), lane);
    \\
;

/// `ROWS_X_PLAIN` where `x` holds the k-split partials of the launch before this one (`[XG * ROWS * XSPLIT, XODIM]` f32,
/// that launch's bank g making input columns `g * XODIM` on): the block is first finished as `ROWS_FINISH_SOURCE`
/// finishes it, in its order, and rounded to that launch's output type `XT`, so the prepared row is the same bytes.
pub const ROWS_X_PENDING: []const u8 =
    \\    static_assert(GROUPS == 1, "a launch that reads partials has one bank");
    \\    const uint xg = k / uint(XODIM);
    \\    const uint xc = k - xg * uint(XODIM) + lane;
    \\    float4 xv = 0.0f;
    \\    for (uint xs = 0u; xs < uint(XSPLIT); xs++) {
    \\      const device float *xp = x + ((size_t)(xg * uint(ROWS) + r) * uint(XSPLIT) + xs) * uint(XODIM) + xc;
    \\      xv += float4(xp[0], xp[32], xp[64], xp[96]);
    \\    }
    \\    xv = trellis_h128(xv, lane);
    \\    const auto xw = xsvh + (size_t)xg * uint(XODIM) + xc;
    \\    xv = float4(float(XT(xv.x * psc * float(xw[0]))), float(XT(xv.y * psc * float(xw[32]))), float(XT(xv.z * psc * float(xw[64]))), float(XT(xv.w * psc * float(xw[96]))));
    \\    const float4 v = trellis_h128(float4(
    \\      xv.x * float(suh[k + lane]),
    \\      xv.y * float(suh[k + lane + 32u]),
    \\      xv.z * float(suh[k + lane + 64u]),
    \\      xv.w * float(suh[k + lane + 96u])), lane);
    \\
;

/// Keep chunk bounds relative to the split so only device addresses depend on tk0. Each chunk is
/// prepared (suh + H128) for every row into `prep`, element e of a 128-block at offset `PREP_SLOT`.
pub const ROWS_CHUNK_OPEN: []const u8 =
    \\for (uint c0 = 0u; c0 < KT; c0 += CT) {
    \\  const uint c1 = min(c0 + CT, KT);
    \\  const uint nb = (c1 - c0) / 8u;
    \\  if (c0 != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint item = sg; item < uint(ROWS) * nb; item += SGS) {
    \\    const uint r = item / nb;
    \\    const uint b = (item - r * nb) * 128u;
    \\    const uint k = (tk0 + c0) * TILE + b;
    \\
++ ROWS_X_PLAIN ++
    \\    threadgroup half *pw = prep + r * uint(CHUNK) + b + PREP_SLOT;
    \\    pw[0] = half(v.x * psc);
    \\    pw[32] = half(v.y * psc);
    \\    pw[64] = half(v.z * psc);
    \\    pw[96] = half(v.w * psc);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
;

/// `ROWS_CHUNK_OPEN` for the NAX kernels (`ROWS_NAX_BODY`): bijective `((r & 7u) << 3u)` XOR
/// swizzle inside each 128-half block so the K-loop's `half4` loads across rows `origin.y = 0..7`
/// hit distinct threadgroup banks at power-of-two `CHUNK` stride (zero extra TG memory, 0 ULP).
/// Split-relative tile indices keep the chunk bounds independent of the grid position.
pub const ROWS_NAX_CHUNK_OPEN: []const u8 =
    \\for (uint c0 = 0u; c0 < KT; c0 += CT) {
    \\  const uint c1 = min(c0 + CT, KT);
    \\  const uint nb = (c1 - c0) / 8u;
    \\  const uint buf = NBUF > 1u ? ((c0 / CT) & 1u) : 0u;
    \\  if constexpr (NBUF == 1u) {
    \\    if (c0 != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  for (uint item = sg; item < uint(ROWS) * nb; item += SGS) {
    \\    const uint r = item / nb;
    \\    const uint b = (item - r * nb) * 128u;
    \\    const uint k = (tk0 + c0) * TILE + b;
    \\
++ ROWS_X_PLAIN ++
    \\    const uint swz = (r & 7u) << 3u;
    \\    threadgroup half *pb = prep + (buf * uint(ROWS) + r) * uint(CHUNK) + b;
    \\    pb[(PREP_SLOT) ^ swz] = half(v.x * psc);
    \\    pb[(PREP_SLOT + 32u) ^ swz] = half(v.y * psc);
    \\    pb[(PREP_SLOT + 64u) ^ swz] = half(v.z * psc);
    \\    pb[(PREP_SLOT + 96u) ^ swz] = half(v.w * psc);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
;

/// One 8-row half of the NAX epilogue fold (`r_base = 8 * h`, `h_rows = min(8, ROWS - r_base)`).
const ROWS_NAX_FOLD_HALF: []const u8 =
    \\  for (uint r = sg; r < h_rows; r += SGS) {
    \\    float4 v = 0.0f;
    \\    for (uint k = 0u; k < KPARTS; k++) {
    \\      const threadgroup float *pr = tgm + (r * KPARTS + k) * 128u + (lane ^ ((r & 3u) << 3u));
    \\      v += float4(pr[0], pr[32], pr[64], pr[96]);
    \\    }
    \\    v = trellis_h128(v, lane);
    \\    const uint ob = ot0 * TILE + lane;
    \\    const auto yr = y + trellis_seg_at(r_base + r, ob, uint(ROWS), uint(ODIM), uint(SB1), uint(SB2), uint(SB3));
    \\    yr[0] = OutT(v.x * psc * float(svh[ob]));
    \\    yr[32] = OutT(v.y * psc * float(svh[ob + 32u]));
    \\    yr[64] = OutT(v.z * psc * float(svh[ob + 64u]));
    \\    yr[96] = OutT(v.w * psc * float(svh[ob + 96u]));
    \\  }
    \\
;

const ROWS_NAX_FOLD_HALF_ROPE: []const u8 =
    \\  for (uint r = sg; r < h_rows; r += SGS) {
    \\    float4 v = 0.0f;
    \\    for (uint k = 0u; k < KPARTS; k++) {
    \\      const threadgroup float *pr = tgm + (r * KPARTS + k) * 128u + (lane ^ ((r & 3u) << 3u));
    \\      v += float4(pr[0], pr[32], pr[64], pr[96]);
    \\    }
    \\    v = trellis_h128(v, lane);
    \\    const uint ob = ot0 * TILE + lane;
    \\    const uint head_base = (ot0 * TILE) % uint(HD);
    \\    const auto yr = y + trellis_seg_at(r_base + r, ob, uint(ROWS), uint(ODIM), uint(SB1), uint(SB2), uint(SB3));
    \\    if (head_base + 128u <= uint(HD - RD)) {
    \\      yr[0] = OutT(v.x * psc * float(svh[ob]));
    \\      yr[32] = OutT(v.y * psc * float(svh[ob + 32u]));
    \\      yr[64] = OutT(v.z * psc * float(svh[ob + 64u]));
    \\      yr[96] = OutT(v.w * psc * float(svh[ob + 96u]));
    \\    } else {
    \\      const float pf = float(pos[r_base + r]);
    \\      #pragma clang loop unroll(disable)
    \\      for (uint q = 0u; q < 4u; q++) {
    \\        const uint off = q * 32u;
    \\        const float vq = q == 0u ? v.x : (q == 1u ? v.y : (q == 2u ? v.z : v.w));
    \\        yr[off] = trellis_rope_lane<OutT>(OutT(vq * psc * float(svh[ob + off])), head_base + lane + off, lane, pf, freqs, HD, RD);
    \\      }
    \\    }
    \\  }
    \\
;

/// The fold: row r's 128 output sums, KPARTS partials each in `tgm`, through the output H128 + svh.
pub const ROWS_FOLD: []const u8 =
    \\  for (uint r = sg; r < uint(ROWS); r += SGS) {
    \\    float4 v = 0.0f;
    \\    for (uint k = 0u; k < KPARTS; k++) {
    \\      const threadgroup float *pr = tgm + (r * KPARTS + k) * 128u + lane;
    \\      v += float4(pr[0], pr[32], pr[64], pr[96]);
    \\    }
    \\    v = trellis_h128(v, lane);
    \\    const uint ob = ot0 * TILE + lane;
    \\    const auto yr = y + trellis_seg_at(r, ob, uint(ROWS), uint(ODIM), uint(SB1), uint(SB2), uint(SB3));
    \\    yr[0] = OutT(v.x * psc * float(svh[ob]));
    \\    yr[32] = OutT(v.y * psc * float(svh[ob + 32u]));
    \\    yr[64] = OutT(v.z * psc * float(svh[ob + 64u]));
    \\    yr[96] = OutT(v.w * psc * float(svh[ob + 96u]));
    \\  }
    \\
;

/// `ROWS_FOLD` with in-register tail RoPE on each `HD`-channel head's last `RD` channels (zero DRAM roundtrip).
pub const ROWS_FOLD_ROPE: []const u8 =
    \\  for (uint r = sg; r < uint(ROWS); r += SGS) {
    \\    float4 v = 0.0f;
    \\    for (uint k = 0u; k < KPARTS; k++) {
    \\      const threadgroup float *pr = tgm + (r * KPARTS + k) * 128u + lane;
    \\      v += float4(pr[0], pr[32], pr[64], pr[96]);
    \\    }
    \\    v = trellis_h128(v, lane);
    \\    const uint ob = ot0 * TILE + lane;
    \\    const uint ch = (ot0 * TILE) % uint(HD) + lane;
    \\    const float pf = float(pos[r]);
    \\    const auto yr = y + trellis_seg_at(r, ob, uint(ROWS), uint(ODIM), uint(SB1), uint(SB2), uint(SB3));
    \\    yr[0] = trellis_rope_lane<OutT>(OutT(v.x * psc * float(svh[ob])), ch, lane, pf, freqs, HD, RD);
    \\    yr[32] = trellis_rope_lane<OutT>(OutT(v.y * psc * float(svh[ob + 32u])), ch + 32u, lane, pf, freqs, HD, RD);
    \\    yr[64] = trellis_rope_lane<OutT>(OutT(v.z * psc * float(svh[ob + 64u])), ch + 64u, lane, pf, freqs, HD, RD);
    \\    yr[96] = trellis_rope_lane<OutT>(OutT(v.w * psc * float(svh[ob + 96u])), ch + 96u, lane, pf, freqs, HD, RD);
    \\  }
    \\
;

pub const ROWS_HEAD: []const u8 =
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\constexpr uint KT = uint(IDIM) / uint(NSPLIT) / TILE;
    \\constexpr uint CT = uint(CHUNK) / TILE;
    \\constexpr uint PREP_F = uint(ROWS) * uint(CHUNK) / 2u;
    \\constexpr uint NBUF = PART_F >= 2u * PREP_F ? 2u : 1u;
    \\alignas(16) threadgroup float tgm[PREP_F > PART_F ? PREP_F : PART_F];
    \\threadgroup half *prep = (threadgroup half *)tgm;
    \\const uint ot0 = uint(threadgroup_position_in_grid.x) * TGT;
    \\const uint split = uint(threadgroup_position_in_grid.y);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint tk0 = split * KT;
    \\const float psc = 0.08838834764831845f;
    \\if constexpr (GROUPS > 1) {
    \\  const size_t grp = threadgroup_position_in_grid.z;
    \\  x += grp * uint(ROWS) * uint(IDIM);
    \\  trellis += grp * (uint(IDIM) / TILE) * OT * N;
    \\  suh += grp * uint(IDIM);
    \\  svh += grp * uint(ODIM);
    \\  y += grp * (FOLD ? uint(ROWS) : uint(ROWS) * uint(NSPLIT)) * uint(ODIM);
    \\}
    \\if constexpr (uint(SB1) < uint(ODIM)) {
    \\  const uint c0 = ot0 * TILE;
    \\  suh += (uint(c0 >= uint(SB1)) + uint(c0 >= uint(SB2)) + uint(c0 >= uint(SB3))) * uint(IDIM);
    \\}
    \\
;

/// `projectIndexed` over ROWS activation rows of one dense matrix: a lane decodes each of its weights
/// once and feeds every row. A threadgroup owns TGRP output tile pairs, with KPH simdgroups per pair
/// splitting its k range; it prepares that range for every row in threadgroup memory, in GEMV lane
/// order. With one 128-wide output block per threadgroup and no k split (FOLD) it also applies the output
/// H128 + svh; otherwise each k split stores f32 partials that `ROWS_FINISH_SOURCE` sums.
pub const ROWS_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_BODY, "PREP_SLOT", src_f16.LANE_ORDER_SLOT);

pub const COLUMN_ADDRESS = "const uint OT = uint(OT_STRIDE);\ntrellis += size_t(OT_LO) * N;";
pub const FOLD_COLUMN_ADDRESS = "const uint OT = (OT_STRIDE != 0) ? uint(OT_STRIDE) : (uint(ODIM) / TILE);\nif (OT_LO != 0) trellis += size_t(OT_LO) * N;";

/// loop runs at most `ROWS_LOOP_MAX` rows: Metal compiles a longer one 2 to 3x slower (the sums leave registers).
const ROWS_LOOP_MAX: usize = 4;

pub const ROWS_K_LOOP: []const u8 = rowsKLoop();

fn rowsKLoop() []const u8 {
    comptime {
        var s: []const u8 =
            \\  for (uint tk = 0u; tk < c1 - c0; tk += 2u * uint(KPH)) {
            \\    for (uint u = 0u; u < 2u; u++) {
            \\      float2 wd[2][4];
            \\      for (uint o = 0u; o < 2u; o++) {
            \\        const trellis_lane_bits<N> merged = trellis_lane<N>(wp + u * uint(KPH) * OT * PACKED_W + o * PACKED_W, lane);
            \\        for (uint p = 0u; p < 4u; p++) {
            \\          const uint2 cw = uint2(trellis_lane_word(merged, sh[p * 2u]), trellis_lane_word(merged, sh[p * 2u + 1u]));
            \\          wd[o][p] = trellis_decode2(cw);
            \\        }
            \\      }
            \\
        ;
        var r0: usize = 0;
        while (r0 < @as(usize, @intCast(PROJECT_ROWS_MAX))) : (r0 += ROWS_LOOP_MAX) {
            s = s ++ std.fmt.comptimePrint(
                \\      if constexpr (uint(ROWS) > {0d}u) {{
                \\        constexpr uint RN = uint(ROWS) - {0d}u < {1d}u ? uint(ROWS) - {0d}u : {1d}u;
                \\        #pragma clang loop unroll(full)
                \\        for (uint r = 0u; r < {1d}u; r++) if (r < RN) {{
                \\          const float4 xr = float4(*((const threadgroup half4 *)(pp + ({0d}u + r) * uint(CHUNK) + u * uint(KPH) * TILE)));
                \\          for (uint o = 0u; o < 2u; o++) {{
                \\            for (uint p = 0u; p < 4u; p++) {{
                \\              const float2 i2 = (p & 1u) != 0u ? xr.zw : xr.xy;
                \\              acc[{0d}u + r][o][p >> 1u] = fma(i2.y, wd[o][p].y, fma(i2.x, wd[o][p].x, acc[{0d}u + r][o][p >> 1u]));
                \\            }}
                \\          }}
                \\        }}
                \\      }}
                \\
            , .{ r0, ROWS_LOOP_MAX });
        }
        return s ++
            \\    }
            \\    wp += 2u * uint(KPH) * OT * PACKED_W;
            \\    pp += 2u * uint(KPH) * TILE;
            \\  }
            \\
        ;
    }
}

pub const ROWS_BODY: [:0]const u8 =
    \\constexpr uint SGS = uint(TGRP) * uint(KPH);
    \\constexpr uint KPARTS = uint(KPH);
    \\constexpr uint TGT = 2u * uint(TGRP);
    \\constexpr uint PART_F = uint(ROWS) * KPARTS * TGT * 16u;
    \\
++ ROWS_HEAD ++
    \\const uint lid = uint(thread_index_in_threadgroup);
    \\const uint tgp = sg % uint(TGRP);
    \\const uint kph = sg / uint(TGRP);
    \\constexpr uint sh[8] = {trellis_lane_sh(N, 0u), trellis_lane_sh(N, 1u), trellis_lane_sh(N, 2u), trellis_lane_sh(N, 3u), trellis_lane_sh(N, 4u), trellis_lane_sh(N, 5u), trellis_lane_sh(N, 6u), trellis_lane_sh(N, 7u)};
    \\float acc[ROWS][2][2] = {};
    \\const device uint *wt = (const device uint *)trellis + (size_t)(ot0 + 2u * tgp) * PACKED_W;
    \\
++ ROWS_CHUNK_OPEN ++
    \\  const device uint *wp = wt + (size_t)(tk0 + c0 + kph) * OT * PACKED_W;
    \\  const threadgroup half *pp = prep + kph * TILE + (lane & 3u) * 4u;
++ ROWS_K_LOOP ++
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\// Both the K loop and this reduction need constant acc indices for register promotion.
    \\// The metallib sizes acc by row capacity while ROWS selects the active prefix.
    \\#pragma clang loop unroll(full)
    \\for (uint r = 0u; r < sizeof(acc) / sizeof(acc[0]); r++) if (r < uint(ROWS)) {
    \\  for (uint o = 0u; o < 2u; o++) {
    \\    float lo = acc[r][o][0];
    \\    float hi = acc[r][o][1];
    \\    lo += simd_shuffle_xor(lo, 1u);
    \\    hi += simd_shuffle_xor(hi, 1u);
    \\    lo += simd_shuffle_xor(lo, 2u);
    \\    hi += simd_shuffle_xor(hi, 2u);
    \\    if ((lane & 3u) == 0u) {
    \\      threadgroup float *pr = tgm + ((r * KPARTS + kph) * TGT + 2u * tgp + o) * 16u + (lane >> 2u);
    \\      pr[0] = trellis_out(lo);
    \\      pr[8] = trellis_out(hi);
    \\    }
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if constexpr (FOLD) {
    \\
++ ROWS_FOLD ++
    \\} else {
    \\  for (uint i = lid; i < uint(ROWS) * TGT * 16u; i += SGS * 32u) {
    \\    const uint r = i / (TGT * 16u);
    \\    const uint c = i - r * TGT * 16u;
    \\    float sum = 0.0f;
    \\    for (uint k = 0u; k < KPARTS; k++) sum += tgm[(r * KPARTS + k) * TGT * 16u + c];
    \\    trellis_store(y + (size_t)(r * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + c, sum);
    \\  }
    \\}
;

/// `ROWS_SOURCE` on non-NAX hardware using `simdgroup_matrix<half, 8, 8>` (128 cols/TG, `TGRP = 4`,
/// `KPH = 1`, up to `ROWS_SMAT_MAX = 16` rows in one launch). Each simdgroup owns 2 adjacent
/// 16-wide output tiles (32 cols) and accumulates `MB = ceil(ROWS / 8)` 8-row blocks (`1` for `1..8`,
/// `2` for `9..16`). For `ROWS <= 8` (`FC` constant-folded in metallib), the `mb == 1` path is dead-code
/// eliminated; every row keeps identical sum order across `ROWS = 1..16`.
pub const ROWS_SMAT_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_SMAT_BODY, "PREP_SLOT", "lane");

const ROWS_SMAT_BODY: [:0]const u8 =
    \\constexpr uint SGS = 4u * uint(KPH);
    \\constexpr uint KPARTS = uint(KPH);
    \\constexpr uint TGT = 8u;
    \\constexpr uint PART_F = uint(ROWS) * KPARTS * 128u;
    \\constexpr uint MB = (uint(ROWS) + 7u) / 8u;
    \\
++ ROWS_HEAD ++
    \\const uint lid = uint(thread_index_in_threadgroup);
    \\const uint col0 = sg & 3u;
    \\const uint kslice = sg >> 2u;
    \\const ushort qid = ushort(lane >> 2u);
    \\const ushort fm = (qid & 4u) + ((ushort(lane) >> 1u) & 3u);
    \\const ushort fn = (qid & 2u) * 2u + (ushort(lane) & 1u) * 2u;
    \\const uint g = uint(fm) * 4u + uint(fn >> 1u);
    \\constexpr uint sh[8] = {trellis_lane_sh(N, 0u), trellis_lane_sh(N, 1u), trellis_lane_sh(N, 2u), trellis_lane_sh(N, 3u), trellis_lane_sh(N, 4u), trellis_lane_sh(N, 5u), trellis_lane_sh(N, 6u), trellis_lane_sh(N, 7u)};
    \\const uint r0_0 = min(uint(fn), uint(ROWS) - 1u);
    \\const uint r1_0 = min(uint(fn) + 1u, uint(ROWS) - 1u);
    \\const uint r0_1 = min(8u + uint(fn), uint(ROWS) - 1u);
    \\const uint r1_1 = min(8u + uint(fn) + 1u, uint(ROWS) - 1u);
    \\simdgroup_matrix<float, 8, 8> acc[4][MB];
    \\SMAT_UNROLL for (uint nb = 0u; nb < 4u; nb++) {
    \\  SMAT_UNROLL for (uint mb = 0u; mb < MB; mb++) acc[nb][mb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\}
    \\const device uint *wcol = (const device uint *)trellis + ((size_t)tk0 * OT + ot0 + 2u * col0) * PACKED_W;
    \\
++ ROWS_CHUNK_OPEN ++
    \\  const threadgroup half *p00 = prep + r0_0 * uint(CHUNK) + uint(fm);
    \\  const threadgroup half *p01 = prep + r1_0 * uint(CHUNK) + uint(fm);
    \\  const threadgroup half *p10 = (MB > 1u && uint(ROWS) > 8u) ? (prep + r0_1 * uint(CHUNK) + uint(fm)) : p00;
    \\  const threadgroup half *p11 = (MB > 1u && uint(ROWS) > 8u) ? (prep + r1_1 * uint(CHUNK) + uint(fm)) : p01;
    \\  const device uint *wc = wcol + (size_t)(c0 + kslice) * OT * PACKED_W;
    \\  for (uint tk = 0u; tk < c1 - c0; tk += 2u * uint(KPH)) {
    \\    #pragma clang loop unroll(full)
    \\    for (uint u = 0u; u < 2u; u++) {
    \\      const device uint *wp = wc + (size_t)(tk + u * uint(KPH)) * OT * PACKED_W;
    \\      const uint koff = (tk + u * uint(KPH) + kslice) * TILE;
    \\      simdgroup_matrix<half, 8, 8> b0[2];
    \\      b0[0].thread_elements()[0] = p00[koff];
    \\      b0[0].thread_elements()[1] = p01[koff];
    \\      b0[1].thread_elements()[0] = p00[koff + 8u];
    \\      b0[1].thread_elements()[1] = p01[koff + 8u];
    \\      simdgroup_matrix<half, 8, 8> b1[2];
    \\      if constexpr (MB > 1u) {
    \\        if (uint(ROWS) > 8u) {
    \\          b1[0].thread_elements()[0] = p10[koff];
    \\          b1[0].thread_elements()[1] = p11[koff];
    \\          b1[1].thread_elements()[0] = p10[koff + 8u];
    \\          b1[1].thread_elements()[1] = p11[koff + 8u];
    \\        }
    \\      }
    \\      SMAT_UNROLL for (uint t = 0u; t < 2u; t++) {
    \\        simdgroup_matrix<half, 8, 8> a[2][2];
    \\        if constexpr (TRELLIS_LANE_FIRST == 0u) {
    \\          const trellis_lane_bits<N> merged = trellis_lane<N>(wp + t * PACKED_W, g);
    \\          SMAT_UNROLL for (uint j = 0u; j < 4u; j++) {
    \\            const uint2 cw = uint2(trellis_lane_word(merged, sh[2u * j]), trellis_lane_word(merged, sh[2u * j + 1u]));
    \\            const half2 w = trellis_mma_pairh(cw);
    \\            a[j >> 1u][j & 1u].thread_elements()[0] = w.x;
    \\            a[j >> 1u][j & 1u].thread_elements()[1] = w.y;
    \\          }
    \\        } else {
    \\          half2 wf[4];
    \\          smat_group<N>(wp + t * PACKED_W, g, wf);
    \\          SMAT_UNROLL for (uint j = 0u; j < 4u; j++) {
    \\            a[j >> 1u][j & 1u].thread_elements()[0] = wf[j].x;
    \\            a[j >> 1u][j & 1u].thread_elements()[1] = wf[j].y;
    \\          }
    \\        }
    \\        SMAT_UNROLL for (uint kb = 0u; kb < 2u; kb++) {
    \\          SMAT_UNROLL for (uint nb = 0u; nb < 2u; nb++) simdgroup_multiply_accumulate(acc[2u * t + nb][0], a[nb][kb], b0[kb], acc[2u * t + nb][0]);
    \\        }
    \\        if constexpr (MB > 1u) {
    \\          if (uint(ROWS) > 8u) {
    \\            SMAT_UNROLL for (uint kb = 0u; kb < 2u; kb++) {
    \\              SMAT_UNROLL for (uint nb = 0u; nb < 2u; nb++) simdgroup_multiply_accumulate(acc[2u * t + nb][1], a[nb][kb], b1[kb], acc[2u * t + nb][1]);
    \\            }
    \\          }
    \\        }
    \\      }
    \\    }
    \\  }
    \\}
    \\if (FOLD != 0 || KPARTS > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\SMAT_UNROLL for (uint mb = 0u; mb < MB; mb++) {
    \\  if (mb == 0u || uint(ROWS) > 8u) {
    \\    const uint r0 = mb * 8u + uint(fn);
    \\    const uint r1 = r0 + 1u;
    \\    SMAT_UNROLL for (uint nb = 0u; nb < 4u; nb++) {
    \\      const uint col = col0 * 32u + nb * 8u + uint(fm);
    \\      const float v0 = acc[nb][mb].thread_elements()[0];
    \\      const float v1 = acc[nb][mb].thread_elements()[1];
    \\      if (r0 < uint(ROWS)) {
    \\        if constexpr (FOLD || KPARTS > 1u) tgm[(r0 * KPARTS + kslice) * 128u + col] = v0;
    \\        else trellis_store(y + (size_t)(r0 * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + col, trellis_out(v0));
    \\      }
    \\      if (r1 < uint(ROWS)) {
    \\        if constexpr (FOLD || KPARTS > 1u) tgm[(r1 * KPARTS + kslice) * 128u + col] = v1;
    \\        else trellis_store(y + (size_t)(r1 * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + col, trellis_out(v1));
    \\      }
    \\    }
    \\  }
    \\}
    \\if constexpr (FOLD) {
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const float psc = trellis_out(0.08838834764831845f);
    \\
++ ROWS_FOLD ++
    \\} else if constexpr (KPARTS > 1u) {
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint i = lid; i < uint(ROWS) * 128u; i += SGS * 32u) {
    \\    const uint r = i / 128u;
    \\    const uint c = i - r * 128u;
    \\    float sum = 0.0f;
    \\    for (uint k = 0u; k < KPARTS; k++) sum += tgm[(r * KPARTS + k) * 128u + c];
    \\    trellis_store(y + (size_t)(r * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + c, trellis_out(sum));
    \\  }
    \\}
;

/// `ROWS_SMAT_SOURCE` reading already Hadamard-prepared `[ROWS, IDIM]` linear f16 rows directly from
/// device memory (no `suh`, no input H128, no threadgroup prep buffer, `NSPLIT` k-splits).
pub const ROWS_SMAT_PREPPED_SOURCE: [:0]const u8 =
    \\static_assert(UNR == 1 || UNR == 2, "unrolled walk is 1 or 2 k-tiles");
    \\constexpr uint TGT = 8u;
    \\constexpr uint MB = (uint(ROWS) + 7u) / 8u;
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\constexpr uint KT = uint(IDIM) / uint(NSPLIT) / TILE;
    \\const uint ot0 = uint(threadgroup_position_in_grid.x) * TGT;
    \\const uint split = uint(threadgroup_position_in_grid.y);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint tk0 = split * KT;
    \\const uint col0 = sg & 3u;
    \\const ushort qid = ushort(lane >> 2u);
    \\const ushort fm = (qid & 4u) + ((ushort(lane) >> 1u) & 3u);
    \\const ushort fn = (qid & 2u) * 2u + (ushort(lane) & 1u) * 2u;
    \\const uint g = uint(fm) * 4u + uint(fn >> 1u);
    \\constexpr uint sh[8] = {trellis_lane_sh(N, 0u), trellis_lane_sh(N, 1u), trellis_lane_sh(N, 2u), trellis_lane_sh(N, 3u), trellis_lane_sh(N, 4u), trellis_lane_sh(N, 5u), trellis_lane_sh(N, 6u), trellis_lane_sh(N, 7u)};
    \\const uint r0_0 = min(uint(fn), uint(ROWS) - 1u);
    \\const uint r1_0 = min(uint(fn) + 1u, uint(ROWS) - 1u);
    \\const uint r0_1 = min(8u + uint(fn), uint(ROWS) - 1u);
    \\const uint r1_1 = min(8u + uint(fn) + 1u, uint(ROWS) - 1u);
    \\simdgroup_matrix<float, 8, 8> acc[4][MB];
    \\SMAT_UNROLL for (uint nb = 0u; nb < 4u; nb++) {
    \\  SMAT_UNROLL for (uint mb = 0u; mb < MB; mb++) acc[nb][mb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\}
    \\const device uint *wcol = (const device uint *)trellis + ((size_t)tk0 * OT + ot0 + 2u * col0) * PACKED_W;
    \\const device half *p00 = (const device half *)x + (size_t)r0_0 * uint(IDIM) + tk0 * TILE + uint(fm);
    \\const device half *p01 = (const device half *)x + (size_t)r1_0 * uint(IDIM) + tk0 * TILE + uint(fm);
    \\const device half *p10 = (MB > 1u && uint(ROWS) > 8u) ? ((const device half *)x + (size_t)r0_1 * uint(IDIM) + tk0 * TILE + uint(fm)) : p00;
    \\const device half *p11 = (MB > 1u && uint(ROWS) > 8u) ? ((const device half *)x + (size_t)r1_1 * uint(IDIM) + tk0 * TILE + uint(fm)) : p01;
    \\for (uint tk = tk0; tk < tk0 + KT; tk += uint(UNR)) {
    \\  if constexpr (TRELLIS_LANE_FIRST == 0u) {
    \\    trellis_lane_bits<N> merged[UNR][2];
    \\    #pragma clang loop unroll(full)
    \\    for (uint u = 0u; u < uint(UNR); u++) {
    \\      const device uint *wp = wcol + (size_t)(tk + u - tk0) * OT * PACKED_W;
    \\      SMAT_UNROLL for (uint t = 0u; t < 2u; t++) {
    \\        merged[u][t] = trellis_lane<N>(wp + t * PACKED_W, g);
    \\      }
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (uint u = 0u; u < uint(UNR); u++) {
    \\      const uint koff = (tk + u - tk0) * TILE;
    \\      simdgroup_matrix<half, 8, 8> b0[2];
    \\      b0[0].thread_elements()[0] = p00[koff];
    \\      b0[0].thread_elements()[1] = p01[koff];
    \\      b0[1].thread_elements()[0] = p00[koff + 8u];
    \\      b0[1].thread_elements()[1] = p01[koff + 8u];
    \\      simdgroup_matrix<half, 8, 8> b1[2];
    \\      if constexpr (MB > 1u) {
    \\        if (uint(ROWS) > 8u) {
    \\          b1[0].thread_elements()[0] = p10[koff];
    \\          b1[0].thread_elements()[1] = p11[koff];
    \\          b1[1].thread_elements()[0] = p10[koff + 8u];
    \\          b1[1].thread_elements()[1] = p11[koff + 8u];
    \\        }
    \\      }
    \\      SMAT_UNROLL for (uint t = 0u; t < 2u; t++) {
    \\        simdgroup_matrix<half, 8, 8> a[2][2];
    \\        SMAT_UNROLL for (uint j = 0u; j < 4u; j++) {
    \\          const uint2 cw = uint2(trellis_lane_word(merged[u][t], sh[2u * j]), trellis_lane_word(merged[u][t], sh[2u * j + 1u]));
    \\          const half2 w = trellis_mma_pairh(cw);
    \\          a[j >> 1u][j & 1u].thread_elements()[0] = w.x;
    \\          a[j >> 1u][j & 1u].thread_elements()[1] = w.y;
    \\        }
    \\        SMAT_UNROLL for (uint kb = 0u; kb < 2u; kb++) {
    \\          SMAT_UNROLL for (uint nb = 0u; nb < 2u; nb++) simdgroup_multiply_accumulate(acc[2u * t + nb][0], a[nb][kb], b0[kb], acc[2u * t + nb][0]);
    \\        }
    \\        if constexpr (MB > 1u) {
    \\          if (uint(ROWS) > 8u) {
    \\            SMAT_UNROLL for (uint kb = 0u; kb < 2u; kb++) {
    \\              SMAT_UNROLL for (uint nb = 0u; nb < 2u; nb++) simdgroup_multiply_accumulate(acc[2u * t + nb][1], a[nb][kb], b1[kb], acc[2u * t + nb][1]);
    \\            }
    \\          }
    \\        }
    \\      }
    \\    }
    \\  } else {
    \\    #pragma clang loop unroll(full)
    \\    for (uint u = 0u; u < uint(UNR); u++) {
    \\      const device uint *wp = wcol + (size_t)(tk + u - tk0) * OT * PACKED_W;
    \\      const uint koff = (tk + u - tk0) * TILE;
    \\      simdgroup_matrix<half, 8, 8> b0[2];
    \\      b0[0].thread_elements()[0] = p00[koff];
    \\      b0[0].thread_elements()[1] = p01[koff];
    \\      b0[1].thread_elements()[0] = p00[koff + 8u];
    \\      b0[1].thread_elements()[1] = p01[koff + 8u];
    \\      simdgroup_matrix<half, 8, 8> b1[2];
    \\      if constexpr (MB > 1u) {
    \\        if (uint(ROWS) > 8u) {
    \\          b1[0].thread_elements()[0] = p10[koff];
    \\          b1[0].thread_elements()[1] = p11[koff];
    \\          b1[1].thread_elements()[0] = p10[koff + 8u];
    \\          b1[1].thread_elements()[1] = p11[koff + 8u];
    \\        }
    \\      }
    \\      SMAT_UNROLL for (uint t = 0u; t < 2u; t++) {
    \\        half2 wf[4];
    \\        smat_group<N>(wp + t * PACKED_W, g, wf);
    \\        simdgroup_matrix<half, 8, 8> a[2][2];
    \\        SMAT_UNROLL for (uint j = 0u; j < 4u; j++) {
    \\          a[j >> 1u][j & 1u].thread_elements()[0] = wf[j].x;
    \\          a[j >> 1u][j & 1u].thread_elements()[1] = wf[j].y;
    \\        }
    \\        SMAT_UNROLL for (uint kb = 0u; kb < 2u; kb++) {
    \\          SMAT_UNROLL for (uint nb = 0u; nb < 2u; nb++) simdgroup_multiply_accumulate(acc[2u * t + nb][0], a[nb][kb], b0[kb], acc[2u * t + nb][0]);
    \\        }
    \\        if constexpr (MB > 1u) {
    \\          if (uint(ROWS) > 8u) {
    \\            SMAT_UNROLL for (uint kb = 0u; kb < 2u; kb++) {
    \\              SMAT_UNROLL for (uint nb = 0u; nb < 2u; nb++) simdgroup_multiply_accumulate(acc[2u * t + nb][1], a[nb][kb], b1[kb], acc[2u * t + nb][1]);
    \\            }
    \\          }
    \\        }
    \\      }
    \\    }
    \\  }
    \\}
    \\SMAT_UNROLL for (uint mb = 0u; mb < MB; mb++) {
    \\  if (mb == 0u || uint(ROWS) > 8u) {
    \\    const uint r0 = mb * 8u + uint(fn);
    \\    const uint r1 = r0 + 1u;
    \\    SMAT_UNROLL for (uint nb = 0u; nb < 4u; nb++) {
    \\      const uint col = col0 * 32u + nb * 8u + uint(fm);
    \\      const float v0 = acc[nb][mb].thread_elements()[0];
    \\      const float v1 = acc[nb][mb].thread_elements()[1];
    \\      if (r0 < uint(ROWS)) y[(size_t)(r0 * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + col] = trellis_out(v0);
    \\      if (r1 < uint(ROWS)) y[(size_t)(r1 * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + col] = trellis_out(v1);
    \\    }
    \\  }
    \\}
;

/// `ROWS_SOURCE` on the matrix units: a simdgroup owns 32 outputs, decodes them into `matmul2d` weight
/// fragments (the NAX GEMM's) and multiplies every k-tile with a 16-row tile holding the prepared rows
/// (rows past ROWS repeat the last row; their sums are never stored), so a row costs no ALU of its own.
/// A threadgroup owns one 128-wide output block; FOLD as in `ROWS_SOURCE`. UNR k-tiles' fragments are read
/// before their MMAs run, in the one-tile walk's order; R32 reads them on 32-bit funnels where they fit.
pub const ROWS_NAX_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_NAX_BODY, "PREP_SLOT", "lane");

const ROWS_NAX_BODY: [:0]const u8 =
    \\static_assert(UNR == 1 || UNR == 2, "unrolled walk is 1 or 2 k-tiles");
    \\constexpr uint SGS = 4u * uint(KPH);
    \\constexpr uint TGT = 8u;
    \\constexpr bool NAX_K32 = (uint(KPH) >= 2u) && (TGT == 8u);
    \\constexpr uint KPARTS = NAX_K32 ? (uint(KPH) / 2u) : uint(KPH);
    \\constexpr bool WIDE_EP = false;
    \\constexpr uint EP_PASSES = WIDE_EP ? 1u : 2u;
    \\constexpr uint PART_F = ((ROWS <= 8 ? (uint)ROWS : 8u) * KPARTS > (uint)ROWS ? (ROWS <= 8 ? (uint)ROWS : 8u) * KPARTS : (uint)ROWS) * 128u;
    \\
++ ROWS_HEAD ++
    \\constexpr auto desc = matmul2d_descriptor(16, NAX_K32 ? 16 : 32, NAX_K32 ? 32 : 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, execution_simdgroup> op;
    \\auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
    \\auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    \\auto destination = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\nax_zero(destination);
    \\const short2 origin = nax_origin(lane);
    \\const uint xrow = min(uint(origin.y), uint(ROWS) - 1u);
    \\const uint xrow8 = min(uint(origin.y) + 8u, uint(ROWS) - 1u);
    \\const uint swz = (xrow & 7u) << 3u;
    \\const uint swz8 = (xrow8 & 7u) << 3u;
    \\const uint lid = uint(thread_index_in_threadgroup);
    \\const uint col0 = sg & 3u;
    \\const uint kslice = sg >> 2u;
    \\const uint col_k32 = sg & 7u;
    \\const uint kslice_k32 = sg >> 3u;
    \\const device uint *wcol = (const device uint *)trellis + ((size_t)tk0 * OT + ot0 + (NAX_K32 ? col_k32 : 2u * col0)) * PACKED_W;
    \\
++ ROWS_NAX_CHUNK_OPEN ++
    \\  const threadgroup half *pl = prep + (buf * uint(ROWS) + xrow) * uint(CHUNK);
    \\  const threadgroup half *pl8 = prep + (buf * uint(ROWS) + xrow8) * uint(CHUNK);
    \\  if constexpr (NAX_K32) {
    \\    for (uint sub = (c0 >> 1u) + kslice_k32; sub < (c1 >> 1u); sub += uint(UNR) * KPARTS) {
    \\      nfrag wfk[UNR][2];
    \\      #pragma clang loop unroll(full)
    \\      for (uint u = 0u; u < uint(UNR); u++) {
    \\        const device uint *wp = wcol + (size_t)((sub + u * KPARTS) * 2u) * OT * PACKED_W;
    \\        const device uint *wp1 = wp + (size_t)OT * PACKED_W;
    \\        wfk[u][0] = rows_wfrag<N, R32, SW>(wp, lane);
    \\        wfk[u][1] = rows_wfrag<N, R32, SW>(wp1, lane);
    \\      }
    \\      #pragma clang loop unroll(full)
    \\      for (uint u = 0u; u < uint(UNR); u++) {
    \\        for (short s = 0; s < 8; s++) {
    \\          right[s] = wfk[u][0][s];
    \\          right[8 + s] = wfk[u][1][s];
    \\        }
    \\        const uint koff = ((sub + u * KPARTS) * 2u - c0) * TILE + uint(origin.x);
    \\        const half4 a0 = *((const threadgroup half4 *)(pl + (koff ^ swz)));
    \\        const half4 a1 = ROWS > 8 ? *((const threadgroup half4 *)(pl8 + (koff ^ swz8))) : half4(0.0h);
    \\        const half4 b0 = *((const threadgroup half4 *)(pl + ((koff + 16u) ^ swz)));
    \\        const half4 b1 = ROWS > 8 ? *((const threadgroup half4 *)(pl8 + ((koff + 16u) ^ swz8))) : half4(0.0h);
    \\        for (uint c = 0u; c < 4u; c++) {
    \\          left[c] = a0[c];
    \\          left[4 + c] = a1[c];
    \\          left[8 + c] = b0[c];
    \\          left[12 + c] = b1[c];
    \\        }
    \\        op.run(left, right, destination);
    \\      }
    \\    }
    \\  } else {
    \\    for (uint tk = c0 + (kslice + uint(KPH) - c0 % uint(KPH)) % uint(KPH); tk < c1; tk += uint(UNR) * uint(KPH)) {
    \\      #pragma clang loop unroll(full)
    \\      for (uint u = 0u; u < uint(UNR); u++) {
    \\        const device uint *wp = wcol + (size_t)(tk + u * uint(KPH)) * OT * PACKED_W;
    \\        const nfrag wf0 = rows_wfrag<N, R32, SW>(wp, lane);
    \\        for (short s = 0; s < 8; s++) right[s] = wf0[s];
    \\        const nfrag wf1 = rows_wfrag<N, R32, SW>(wp + PACKED_W, lane);
    \\        for (short s = 0; s < 8; s++) right[8 + s] = wf1[s];
    \\        const uint koff = (tk + u * uint(KPH) - c0) * TILE + uint(origin.x);
    \\        const half4 v = *((const threadgroup half4 *)(pl + (koff ^ swz)));
    \\        const half4 v8 = ROWS > 8 ? *((const threadgroup half4 *)(pl8 + (koff ^ swz8))) : half4(0.0h);
    \\        for (uint c = 0u; c < 4u; c++) {
    \\          left[c] = v[c];
    \\          left[4 + c] = v8[c];
    \\        }
    \\        op.run(left, right, destination);
    \\      }
    \\    }
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (uint h = 0u; h < (ROWS > 8 ? EP_PASSES : 1u); h++) {
    \\  if (h > 0u) {
    \\    if constexpr (FOLD || KPARTS > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  if constexpr (WIDE_EP) {
    \\    if constexpr (FOLD || KPARTS > 1u) {
    \\      for (uint ph = 0u; ph < 2u; ph++) {
    \\        const uint row = uint(origin.y) + 8u * ph;
    \\        if (row < uint(ROWS)) {
    \\          const uint col_s = (col_k32 * 16u + uint(origin.x)) ^ ((uint(origin.y) & 3u) << 3u);
    \\          *(threadgroup float4 *)(tgm + (row * KPARTS + kslice_k32) * 128u + col_s) =
    \\            float4(destination[4u * ph], destination[4u * ph + 1u], destination[4u * ph + 2u], destination[4u * ph + 3u]);
    \\        }
    \\      }
    \\    }
    \\  } else {
    \\    const uint row = uint(origin.y) + 8u * h;
    \\    if (row < uint(ROWS)) {
    \\      if constexpr (NAX_K32) {
    \\        if constexpr (FOLD || KPARTS > 1u) {
    \\          const uint col_s = (col_k32 * 16u + uint(origin.x)) ^ ((uint(origin.y) & 3u) << 3u);
    \\          *(threadgroup float4 *)(tgm + (uint(origin.y) * KPARTS + kslice_k32) * 128u + col_s) =
    \\            float4(destination[4u * h], destination[4u * h + 1u], destination[4u * h + 2u], destination[4u * h + 3u]);
    \\        } else {
    \\          for (uint c = 0u; c < 4u; c++) {
    \\            const uint col = col_k32 * 16u + uint(origin.x) + c;
    \\            trellis_store(y + (size_t)(row * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + col, trellis_out(float(destination[4u * h + c])));
    \\          }
    \\        }
    \\      } else if constexpr (FOLD || KPARTS > 1u) {
    \\        // Spread each eight-lane store across 32 banks. XOR within each 32-column
    \\        // block keeps the fold reads contiguous as a set and preserves float4 alignment.
    \\        const uint slot = (uint(origin.x) >> 2u) ^ ((uint(origin.y) & 3u) << 1u);
    \\        threadgroup float4 *const tp = (threadgroup float4 *)(tgm + (uint(origin.y) * KPARTS + kslice) * 128u + col0 * 32u);
    \\        tp[slot] = float4(destination[4u * h], destination[4u * h + 1u], destination[4u * h + 2u], destination[4u * h + 3u]);
    \\        tp[slot ^ 4u] = float4(destination[8u + 4u * h], destination[8u + 4u * h + 1u], destination[8u + 4u * h + 2u], destination[8u + 4u * h + 3u]);
    \\      } else {
    \\        for (uint ct = 0u; ct < 2u; ct++) {
    \\          for (uint c = 0u; c < 4u; c++) {
    \\            const uint col = col0 * 32u + ct * 16u + uint(origin.x) + c;
    \\            trellis_store(y + (size_t)(row * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + col, trellis_out(float(destination[ct * 8u + 4u * h + c])));
    \\          }
    \\        }
    \\      }
    \\    }
    \\  }
    \\  if constexpr (FOLD) {
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const float psc = trellis_out(0.08838834764831845f);
    \\    const uint r_base = WIDE_EP ? 0u : (8u * h);
    \\    const uint h_rows = WIDE_EP ? uint(ROWS) : min(8u, uint(ROWS) - r_base);
    \\
++ ROWS_NAX_FOLD_HALF ++
    \\  } else if constexpr (KPARTS > 1u) {
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const uint r_base = WIDE_EP ? 0u : (8u * h);
    \\    const uint h_rows = WIDE_EP ? uint(ROWS) : min(8u, uint(ROWS) - r_base);
    \\    for (uint i = lid; i < h_rows * 128u; i += SGS * 32u) {
    \\      const uint r = i / 128u;
    \\      const uint c = i - r * 128u;
    \\      float sum = 0.0f;
    \\      for (uint k = 0u; k < KPARTS; k++) sum += tgm[(r * KPARTS + k) * 128u + (c ^ ((r & 3u) << 3u))];
    \\      trellis_store(y + (size_t)((r_base + r) * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + c, trellis_out(sum));
    \\    }
    \\  }
    \\}
;

const ROWS_PREPPED_HEAD: []const u8 =
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\constexpr uint KT = uint(IDIM) / uint(NSPLIT) / TILE;
    \\threadgroup float tgm[(FOLD || KPARTS > 1u) ? PART_F : 1u];
    \\const uint ot0 = uint(threadgroup_position_in_grid.x) * TGT;
    \\const uint split = uint(threadgroup_position_in_grid.y);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint tk0 = split * KT;
    \\
;

/// `ROWS_NAX_SOURCE` reading already Hadamard-prepared `[ROWS, IDIM]` f16 rows directly in linear `lane` order
/// (no `suh`, no input H128, no threadgroup prep buffer).
pub const ROWS_NAX_PREPPED_SOURCE: [:0]const u8 =
    \\static_assert(UNR == 1 || UNR == 2, "unrolled walk is 1 or 2 k-tiles");
    \\constexpr uint SGS = 4u * uint(KPH);
    \\constexpr uint KPARTS = uint(KPH);
    \\constexpr uint TGT = 8u;
    \\constexpr uint PART_F = uint(ROWS) * KPARTS * 128u;
    \\
++ ROWS_PREPPED_HEAD ++
    \\constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, execution_simdgroup> op;
    \\auto left = op.get_left_input_cooperative_tensor<half, half, float>();
    \\auto right = op.get_right_input_cooperative_tensor<half, half, float>();
    \\auto destination = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\nax_zero(destination);
    \\const short2 origin = nax_origin(lane);
    \\const uint xrow = min(uint(origin.y), uint(ROWS) - 1u);
    \\const uint xrow8 = min(uint(origin.y) + 8u, uint(ROWS) - 1u);
    \\const uint lid = uint(thread_index_in_threadgroup);
    \\const uint col0 = sg & 3u;
    \\const uint kslice = sg >> 2u;
    \\const device uint *wcol = (const device uint *)trellis + ((size_t)tk0 * OT + ot0 + 2u * col0) * PACKED_W;
    \\const device half *pl = (const device half *)x + (size_t)xrow * uint(IDIM) + uint(origin.x);
    \\const device half *pl8 = (const device half *)x + (size_t)xrow8 * uint(IDIM) + uint(origin.x);
    \\for (uint tk = tk0 + kslice; tk < tk0 + KT; tk += uint(UNR) * uint(KPH)) {
    \\  nfrag wf[UNR][2];
    \\  #pragma clang loop unroll(full)
    \\  for (uint u = 0u; u < uint(UNR); u++) {
    \\    const device uint *wp = wcol + (size_t)(tk + u * uint(KPH) - tk0) * OT * PACKED_W;
    \\    wf[u][0] = rows_wfrag<N, R32, SW>(wp, lane);
    \\    wf[u][1] = rows_wfrag<N, R32, SW>(wp + PACKED_W, lane);
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (uint u = 0u; u < uint(UNR); u++) {
    \\    for (short s = 0; s < 8; s++) {
    \\      right[s] = wf[u][0][s];
    \\      right[8 + s] = wf[u][1][s];
    \\    }
    \\    const half4 v = *((const device half4 *)(pl + (tk + u * uint(KPH)) * TILE));
    \\    const half4 v8 = ROWS > 8 ? *((const device half4 *)(pl8 + (tk + u * uint(KPH)) * TILE)) : half4(0.0h);
    \\    for (uint c = 0u; c < 4u; c++) {
    \\      left[c] = v[c];
    \\      left[4 + c] = v8[c];
    \\    }
    \\    op.run(left, right, destination);
    \\  }
    \\}
    \\for (uint h = 0u; h < (ROWS > 8 ? 2u : 1u); h++) {
    \\  const uint row = uint(origin.y) + 8u * h;
    \\  if (row >= uint(ROWS)) continue;
    \\  for (uint ct = 0u; ct < 2u; ct++) {
    \\    for (uint c = 0u; c < 4u; c++) {
    \\      const uint col = col0 * 32u + ct * 16u + uint(origin.x) + c;
    \\      if constexpr (FOLD || KPARTS > 1u) tgm[(row * KPARTS + kslice) * 128u + col] = destination[ct * 8u + 4u * h + c];
    \\      else trellis_store(y + (size_t)(row * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + col, trellis_out(float(destination[ct * 8u + 4u * h + c])));
    \\    }
    \\  }
    \\}
    \\if constexpr (FOLD) {
    \\  const float psc = trellis_out(0.08838834764831845f);
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
++ ROWS_FOLD ++
    \\} else if constexpr (KPARTS > 1u) {
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint i = lid; i < uint(ROWS) * 128u; i += SGS * 32u) {
    \\    const uint r = i / 128u;
    \\    const uint c = i - r * 128u;
    \\    float sum = 0.0f;
    \\    for (uint k = 0u; k < KPARTS; k++) sum += tgm[(r * KPARTS + k) * 128u + c];
    \\    trellis_store(y + (size_t)(r * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + c, trellis_out(sum));
    \\  }
    \\}
;

/// Sums a row's k-split partials, then applies the output H128 + svh.
/// Where a finished block of a bank's row lands: bank-major rows, segmented.
const ROWS_FINISH_AT =
    \\device OutT *yr = y + (size_t)g * uint(ROWS) * uint(ODIM) + trellis_seg_at(uint(threadgroup_position_in_grid.y), b, uint(ROWS), uint(ODIM), uint(SB1), uint(SB2), uint(SB3));
;

/// The same block of an unsegmented launch with the banks side by side in each row: `[rows, groups * out]`.
const ROWS_FINISH_AT_ROW_MAJOR =
    \\device OutT *yr = y + ((size_t)threadgroup_position_in_grid.y * uint(GRP) + g) * uint(ODIM) + b;
    \\
;

pub const ROWS_FINISH_SOURCE: [:0]const u8 =
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint b = uint(threadgroup_position_in_grid.x) * 128u + lane * 4u;
    \\const uint g = uint(threadgroup_position_in_grid.z);
    \\const uint r = g * uint(ROWS) + uint(threadgroup_position_in_grid.y);
    \\const float4 v = trellis_finish4(part + (size_t)r * uint(NSPLIT) * uint(ODIM) + b, uint(NSPLIT), uint(ODIM), lane);
    \\const float psc = 0.08838834764831845f;
++ ROWS_FINISH_AT ++
    \\for (uint i = 0; i < 4; ++i) yr[i] = OutT(v[i] * psc * float(svh[g * uint(ODIM) + b + i]));
;

/// `ROWS_FINISH_SOURCE` storing each output as its OutT (bf16) rounding into f32 rows (`Mode.thru_bf16`).
pub const ROWS_FINISH_THRU_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_FINISH_SOURCE, "device OutT *yr", "device float *yr");

pub const ROWS_FINISH_ROW_MAJOR_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_FINISH_SOURCE, ROWS_FINISH_AT, ROWS_FINISH_AT_ROW_MAJOR);

/// `ROWS_FINISH_SOURCE` for a one-bank query projection whose `HD`-channel heads leave tail-rotated by `RD`.
pub const ROWS_FINISH_ROPE_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint b = uint(threadgroup_position_in_grid.x) * 128u + lane * 4u;
    \\const uint r = uint(threadgroup_position_in_grid.y);
    \\float4 v = trellis_finish4(part + (size_t)r * uint(NSPLIT) * uint(ODIM) + b, uint(NSPLIT), uint(ODIM), lane);
    \\const float psc = 0.08838834764831845f;
    \\for (uint i = 0; i < 4; ++i) v[i] = float(OutT(v[i] * psc * float(svh[b + i])));
    \\const uint ch = b % uint(HD);
    \\if (ch >= uint(HD - RD)) {
    \\  for (uint i = 0; i < 4; i += 2) {
    \\    const float theta = float(pos[r]) * freqs[(ch + i - uint(HD - RD)) / 2u];
    \\    const float cs = metal::precise::cos(theta), sn = metal::precise::sin(theta);
    \\    const float x1 = v[i], x2 = v[i + 1];
    \\    v[i] = x1 * cs - x2 * sn;
    \\    v[i + 1] = x1 * sn + x2 * cs;
    \\  }
    \\}
    \\device OutT *yr = y + (size_t)r * uint(ODIM) + b;
    \\for (uint i = 0; i < 4; ++i) yr[i] = OutT(v[i]);
;

/// `ROWS_FINISH_SOURCE` of a one-bank launch whose row `y` leaves as HC streams: stream i is
/// `fma(post[i], y, sum over j of fma(comb[j][i], x[j], acc))` rounded to OutT, `y` rounded to OutT first.
pub const ROWS_FINISH_EXPAND_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint b = uint(threadgroup_position_in_grid.x) * 128u + lane;
    \\const uint r = uint(threadgroup_position_in_grid.y);
    \\float4 v = 0.0f;
    \\for (uint s = 0u; s < uint(NSPLIT); s++) {
    \\  const device float *p = part + (size_t)(r * uint(NSPLIT) + s) * uint(ODIM) + b;
    \\  v += float4(p[0], p[32], p[64], p[96]);
    \\}
    \\v = trellis_h128(v, lane);
    \\const float psc = 0.08838834764831845f;
    \\const size_t row = (size_t)r * uint(HC);
    \\for (uint q = 0u; q < 4u; q++) {
    \\  const uint col = b + 32u * q;
    \\  const float yv = float(OutT(v[q] * psc * float(svh[col])));
    \\  float sv[HC];
    \\  for (uint j = 0u; j < uint(HC); j++) sv[j] = float(x[(row + j) * uint(ODIM) + col]);
    \\  for (uint i = 0u; i < uint(HC); i++) {
    \\    float acc = 0.0f;
    \\    for (uint j = 0u; j < uint(HC); j++) acc = metal::fma(comb[(row + j) * uint(HC) + i], sv[j], acc);
    \\    y[(row + i) * uint(ODIM) + col] = OutT(metal::fma(post[row + i], yv, acc));
    \\  }
    \\}
;

/// `ROWS_FINISH_SOURCE` for a stacked launch whose first NORM columns leave rms-normed with `w`, one threadgroup a
/// row. The norm is MLX's `rms_single_row` on the finished row, sum for sum: a thread squares four neighbours with a
/// fused multiply-add (as MLX's compiled kernel does: f32 outputs show the ulp), a simdgroup sums its 128 columns,
/// simdgroup 0 the simdgroups', and an output is `w * OutT(x * inv)`.
pub const ROWS_FINISH_RMS_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint r = uint(threadgroup_position_in_grid.y);
    \\threadgroup float fin[NORM];
    \\threadgroup float sums[32];
    \\threadgroup float inv_mean[1];
    \\const uint b = sg * 128u + lane;
    \\const bool normed = sg * 128u < uint(NORM);
    \\float4 v = 0.0f;
    \\for (uint s = 0u; s < uint(NSPLIT); s++) {
    \\  const device float *p = part + (size_t)(r * uint(NSPLIT) + s) * uint(ODIM) + b;
    \\  v += float4(p[0], p[32], p[64], p[96]);
    \\}
    \\v = trellis_h128(v, lane);
    \\const float psc = 0.08838834764831845f;
    \\const OutT o0 = OutT(v.x * psc * float(svh[b]));
    \\const OutT o1 = OutT(v.y * psc * float(svh[b + 32u]));
    \\const OutT o2 = OutT(v.z * psc * float(svh[b + 64u]));
    \\const OutT o3 = OutT(v.w * psc * float(svh[b + 96u]));
    \\if (normed) {
    \\  fin[b] = float(o0);
    \\  fin[b + 32u] = float(o1);
    \\  fin[b + 64u] = float(o2);
    \\  fin[b + 96u] = float(o3);
    \\} else {
    \\  device OutT *yr = y + trellis_seg_at(r, b, uint(ROWS), uint(ODIM), uint(SB1), uint(SB2), uint(SB3));
    \\  yr[0] = o0;
    \\  yr[32] = o1;
    \\  yr[64] = o2;
    \\  yr[96] = o3;
    \\}
    \\if (sg == 0u) sums[lane] = 0.0f;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float tx[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    \\float acc = 0.0f;
    \\if (normed) {
    \\  for (int i = 0; i < 4; i++) {
    \\    tx[i] = fin[sg * 128u + lane * 4u + uint(i)];
    \\    acc = metal::fma(tx[i], tx[i], acc);
    \\  }
    \\}
    \\acc = simd_sum(acc);
    \\if (lane == 0u && normed) sums[sg] = acc;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  acc = simd_sum(sums[lane]);
    \\  if (lane == 0u) inv_mean[0] = metal::precise::rsqrt(acc / uint(NORM) + eps[0]);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (normed) {
    \\  const uint c0 = sg * 128u + lane * 4u;
    \\  device OutT *yr = y + trellis_seg_at(r, c0, uint(ROWS), uint(ODIM), uint(SB1), uint(SB2), uint(SB3));
    \\  for (int i = 0; i < 4; i++) yr[i] = w[c0 + uint(i)] * OutT(tx[i] * inv_mean[0]);
    \\}
;

pub const ROWS_RING_HELPERS: [:0]const u8 = ROWS_HELPERS ++
    \\static inline float4 trellis_finish4_mlp(const device float *part, uint splits, uint stride, uint lane) {
    \\  float4 v = 0.0f;
    \\  uint s = 0u;
    \\  for (; s + 4u <= splits; s += 4u) {
    \\    const float4 p0 = *((const device float4 *)(part + (size_t)s * stride));
    \\    const float4 p1 = *((const device float4 *)(part + (size_t)(s + 1u) * stride));
    \\    const float4 p2 = *((const device float4 *)(part + (size_t)(s + 2u) * stride));
    \\    const float4 p3 = *((const device float4 *)(part + (size_t)(s + 3u) * stride));
    \\    v = (((v + p0) + p1) + p2) + p3;
    \\  }
    \\  for (; s < splits; ++s) v += *((const device float4 *)(part + (size_t)s * stride));
    \\  const float4 a(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    \\  v = float4(a.x + a.z, a.y + a.w, a.x - a.z, a.y - a.w);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float4 other = simd_shuffle_xor(v, bit);
    \\    v = (lane & bit) == 0u ? v + other : other - v;
    \\  }
    \\  return v;
    \\}
    \\static inline float trellis_round_scale(float v) {
    \\  uint b = as_type<uint>(v);
    \\  int e = int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
    \\  return as_type<float>(uint(clamp(e + 127, 1, 254)) << 23);
    \\}
    \\static inline float trellis_round_e4m3(float v) {
    \\  if (v == 0.0f) return 0.0f;
    \\  int e = max(int((as_type<uint>(v) >> 23) & 0xFFu) - 127, -6);
    \\  float step = as_type<float>(uint(e - 3 + 127) << 23);
    \\  return min(rint(v / step) * step, 448.0f);
    \\}
    \\static inline float trellis_qat_scale0(float amax) {
    \\  return trellis_round_scale(max(amax, 1e-4f) * (1.0f / 448.0f));
    \\}
    \\static inline float trellis_qat_round0(float v, float s) {
    \\  const float t = clamp(precise::divide(v, s), -448.0f, 448.0f);
    \\  return copysign(trellis_round_e4m3(fabs(t)), t) * s;
    \\}
;

/// `ROWS_FINISH_RMS_SOURCE` for a 2-segment `[NORM, KV_D]` attention input (`wq_a` + `wkv`) that also applies
/// `kv_norm` + tail RoPE + optional fp8 QAT on the `KV_D` segment in the idle simdgroups and copies unchanged rows
/// of `ring` into `rout` in parallel threadgroups, eliminating the `ropeKvRing` barrier and DRAM roundtrip.
const ROWS_FINISH_RMS_RING_BODY: [:0]const u8 =
    \\threadgroup float sums[32];
    \\threadgroup float ksums[32];
    \\threadgroup float inv_mean[1];
    \\threadgroup float kinv[1];
    \\const uint b = sg * 128u + lane * 4u;
    \\const bool normed = sg * 128u < uint(NORM);
    \\constexpr uint Q_SGS = uint(NORM) / 128u;
    \\const uint ksg = sg - Q_SGS;
    \\const float4 v = trellis_finish4(part + (size_t)r * uint(NSPLIT) * uint(ODIM) + b, uint(NSPLIT), uint(ODIM), lane);
    \\const float psc = 0.08838834764831845f;
    \\float4 tx;
    \\float acc = 0.0f;
    \\for (uint i = 0; i < 4; ++i) {
    \\  tx[i] = float(OutT(v[i] * psc * float(svh[b + i])));
    \\  acc = metal::fma(tx[i], tx[i], acc);
    \\}
    \\acc = simd_sum(acc);
    \\if (lane == 0u) {
    \\  if (normed) sums[sg] = acc;
    \\  else ksums[ksg] = acc;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  const float s = simd_sum(lane < Q_SGS ? sums[lane] : 0.0f);
    \\  if (lane == 0u) inv_mean[0] = metal::precise::rsqrt(s / uint(NORM) + eps[0]);
    \\} else if (sg == Q_SGS) {
    \\  const float s = simd_sum(lane < uint(KV_D) / 128u ? ksums[lane] : 0.0f);
    \\  if (lane == 0u) kinv[0] = metal::precise::rsqrt(s / float(KV_D) + eps[0]);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (normed) {
    \\  const uint c0 = sg * 128u + lane * 4u;
    \\  device OutT *qr = qout + (size_t)r * uint(NORM) + c0;
    \\  for (int i = 0; i < 4; i++) qr[i] = w[c0 + uint(i)] * OutT(tx[i] * inv_mean[0]);
    \\} else {
    \\  const uint kt = ksg * 32u + lane;
    \\  const float inv = kinv[0];
    \\  float kv[4];
    \\  for (int i = 0; i < 4; i++) kv[i] = float(kw[kt * 4u + uint(i)] * OutT(tx[i] * inv));
    \\  constexpr uint KHEAD = uint(KV_D - RD);
    \\  for (int i = 0; i < 4; i += 2) {
    \\    const uint idx = kt * 4u + uint(i);
    \\    if (idx >= KHEAD) {
    \\      const float theta = float(pos[r]) * freqs[(idx - KHEAD) >> 1u];
    \\      const float cs = metal::precise::cos(theta), sn = metal::precise::sin(theta);
    \\      const float x1 = kv[i], x2 = kv[i + 1];
    \\      kv[i] = float(OutT(x1 * cs - x2 * sn));
    \\      kv[i + 1] = float(OutT(x1 * sn + x2 * cs));
    \\    }
    \\  }
    \\  if (QAT != 0) {
    \\    float amax = 0.0f;
    \\    for (int i = 0; i < 4; i++) amax = metal::max(amax, metal::abs(kv[i]));
    \\    for (ushort m = 4; m > 0; m >>= 1) amax = metal::max(amax, metal::simd_shuffle_xor(amax, m));
    \\    const float sc = trellis_qat_scale0(amax);
    \\    for (int i = 0; i < 4; i++) kv[i] = trellis_qat_round0(kv[i], sc);
    \\  }
    \\  device OutT *dst = rout + (size_t)(int(pos[r]) % cap) * uint(KV_D) + kt * 4u;
    \\  for (int i = 0; i < 4; i++) dst[i] = OutT(kv[i]);
    \\}
;

pub const ROWS_FINISH_RMS_RING_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint tgid = uint(threadgroup_position_in_grid.x);
    \\const int cap = ring_shape[0];
    \\if (tgid >= uint(ROWS)) {
    \\  constexpr uint U = uint(KV_D) * sizeof(OutT) / 16u;
    \\  const uint u = (tgid - uint(ROWS)) * uint(threads_per_threadgroup.x) + uint(thread_position_in_threadgroup.x);
    \\  if (u >= uint(cap) * U) return;
    \\  if ((int(u / U) + cap - int(pos[0]) % cap) % cap < int(ROWS)) return;
    \\  ((device metal::uint4 *)rout)[u] = ((const device metal::uint4 *)ring)[u];
    \\  return;
    \\}
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint r = tgid;
    \\
++ ROWS_FINISH_RMS_RING_BODY;

/// In-place variant of `ROWS_FINISH_RMS_RING_SOURCE`: writes `ROWS` rows directly into `rout` (the owned KV ring)
/// with no `ring` read and no copy threadgroups. Splits `Q` (`tgid = 2*r`) and `KV` (`tgid = 2*r + 1`) into 2
/// independent threadgroups per row (2x core occupancy, 1 barrier instead of 2, 0B alloca, vectorized 8B/16B I/O,
/// and 4-way MLP split loads preserving exact left-to-right sum order).
pub const ROWS_FINISH_RMS_RING_IP_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint tgid = uint(threadgroup_position_in_grid.x);
    \\const uint r = tgid >> 1u;
    \\const bool is_kv = (tgid & 1u) != 0u;
    \\const int cap = int(CAP);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\threadgroup float sums[32];
    \\const uint seg_sgs = is_kv ? (uint(KV_D) / 128u) : (uint(NORM) / 128u);
    \\const bool active = sg < seg_sgs;
    \\const uint col_off = is_kv ? uint(NORM) : 0u;
    \\const uint local_b = sg * 128u + lane * 4u;
    \\const uint b = col_off + local_b;
    \\float4 tx = float4(0.0f);
    \\float acc = 0.0f;
    \\if (active) {
    \\  const float4 v = trellis_finish4_mlp(part + (size_t)r * uint(NSPLIT) * uint(ODIM) + b, uint(NSPLIT), uint(ODIM), lane);
    \\  const float psc = 0.08838834764831845f;
    \\  const float4 sv = float4(*(const device half4 *)(svh + b));
    \\  #pragma clang loop unroll(full)
    \\  for (uint i = 0; i < 4; ++i) {
    \\    tx[i] = float(OutT(v[i] * psc * sv[i]));
    \\    acc = metal::fma(tx[i], tx[i], acc);
    \\  }
    \\  acc = simd_sum(acc);
    \\  if (lane == 0u) sums[sg] = acc;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (!active) return;
    \\const float s = simd_sum(lane < seg_sgs ? sums[lane] : 0.0f);
    \\const float inv = metal::precise::rsqrt(s / float(is_kv ? uint(KV_D) : uint(NORM)) + eps[0]);
    \\if (!is_kv) {
    \\  const metal::vec<OutT, 4> wv = *(const device metal::vec<OutT, 4> *)(w + local_b);
    \\  metal::vec<OutT, 4> ov;
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 4; ++i) ov[i] = wv[i] * OutT(tx[i] * inv);
    \\  *(device metal::vec<OutT, 4> *)(qout + (size_t)r * uint(NORM) + local_b) = ov;
    \\} else {
    \\  const metal::vec<OutT, 4> kwv = *(const device metal::vec<OutT, 4> *)(kw + local_b);
    \\  float4 kv;
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 4; ++i) kv[i] = float(kwv[i] * OutT(tx[i] * inv));
    \\  const int p_row = int(pos[r]);
    \\  const uint KHEAD = uint(KV_D - RD);
    \\  if (local_b + 2u >= KHEAD) {
    \\    const float pf = float(p_row);
    \\    if (local_b >= KHEAD) {
    \\      const float theta = pf * freqs[(local_b - KHEAD) >> 1u];
    \\      const float cs = metal::precise::cos(theta), sn = metal::precise::sin(theta);
    \\      const float x1 = kv.x, x2 = kv.y;
    \\      kv.x = float(OutT(x1 * cs - x2 * sn));
    \\      kv.y = float(OutT(x1 * sn + x2 * cs));
    \\    }
    \\    {
    \\      const float theta = pf * freqs[(local_b + 2u - KHEAD) >> 1u];
    \\      const float cs = metal::precise::cos(theta), sn = metal::precise::sin(theta);
    \\      const float x1 = kv.z, x2 = kv.w;
    \\      kv.z = float(OutT(x1 * cs - x2 * sn));
    \\      kv.w = float(OutT(x1 * sn + x2 * cs));
    \\    }
    \\  }
    \\  if (QAT != 0) {
    \\    float amax = metal::max(metal::max(metal::abs(kv.x), metal::abs(kv.y)), metal::max(metal::abs(kv.z), metal::abs(kv.w)));
    \\    for (ushort m = 4; m > 0; m >>= 1) amax = metal::max(amax, metal::simd_shuffle_xor(amax, m));
    \\    const float sc = trellis_qat_scale0(amax);
    \\    kv.x = trellis_qat_round0(kv.x, sc);
    \\    kv.y = trellis_qat_round0(kv.y, sc);
    \\    kv.z = trellis_qat_round0(kv.z, sc);
    \\    kv.w = trellis_qat_round0(kv.w, sc);
    \\  }
    \\  *(device metal::vec<OutT, 4> *)(rout + (size_t)(p_row % cap) * uint(KV_D) + local_b) = metal::vec<OutT, 4>(OutT(kv.x), OutT(kv.y), OutT(kv.z), OutT(kv.w));
    \\}
;

pub const ROWS_NAX_ROPE_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_NAX_SOURCE, ROWS_NAX_FOLD_HALF, ROWS_NAX_FOLD_HALF_ROPE);

/// `ROWS_FINISH_RMS_SOURCE` of a launch through bf16 (`Mode.thru_bf16`): each finished output rounded to bf16 and widened,
/// the norm in f32 over `w` widened as stored, the rows f32 (OutT): the through launch, then MLX's f32 rms norm.
pub const ROWS_FINISH_RMS_THRU_SOURCE: [:0]const u8 = blk: {
    var t: []const u8 = ROWS_FINISH_RMS_SOURCE;
    for ([_][]const u8{ "o0", "o1", "o2", "o3" }) |o| t = src_f16.metalReplaceFound(t, "const OutT " ++ o ++ " = OutT(", "const float " ++ o ++ " = THRU_BF16(");
    t = src_f16.metalReplaceFound(t, "yr[i] = w[c0 + uint(i)] * OutT(tx[i] * inv_mean[0]);", "yr[i] = float(w[c0 + uint(i)]) * (tx[i] * inv_mean[0]);");
    break :blk src_f16.metalReplaceFound(t, "#pragma clang fp contract(off)\n", "#pragma clang fp contract(off)\n#define THRU_BF16(v) float(bfloat16_t(v))\n");
};

/// `src` with its row count `RN`, read at run time as `rn`; the threadgroup arrays keep the compiled ROWS (the cap).
fn dynRowsSource(comptime src: []const u8, comptime rn: []const u8) [:0]const u8 {
    comptime {
        var t: []const u8 = src_f16.metalReplaceFound(src, "uint(ROWS)", "RN");
        // Past eight rows is decided at compile time on an eight-row pipeline, at run time on the cap's.
        if (std.mem.indexOf(u8, t, "ROWS > 8") != null) t = src_f16.metalReplaceFound(t, "ROWS > 8", "(ROWS > 8 && RN > 8u)");
        for ([_][]const u8{ "PREP_F", "PART_F" }) |f| {
            if (std.mem.indexOf(u8, t, "constexpr uint " ++ f ++ " = RN") != null)
                t = src_f16.metalReplaceFound(t, "constexpr uint " ++ f ++ " = RN", "constexpr uint " ++ f ++ " = uint(ROWS)");
        }
        if (std.mem.indexOf(u8, t, "constexpr uint MB = (RN + 7u) / 8u;") != null)
            t = src_f16.metalReplaceFound(t, "constexpr uint MB = (RN + 7u) / 8u;", "constexpr uint MB = (uint(ROWS) + 7u) / 8u;");
        return "const uint RN = " ++ rn ++ ";\n" ++ t;
    }
}

pub const ROWS_NAX_DYN_SOURCE: [:0]const u8 = dynRowsSource(ROWS_NAX_SOURCE, "uint(x_shape[0]) / uint(GROUPS)");

pub const ROWS_SMAT_DYN_SOURCE: [:0]const u8 = dynRowsSource(ROWS_SMAT_SOURCE, "uint(x_shape[0]) / uint(GROUPS)");

pub const ROWS_FINISH_DYN_SOURCE: [:0]const u8 = dynRowsSource(ROWS_FINISH_SOURCE, "uint(threadgroups_per_grid.y)");

pub const ROWS_ROPE_INS = [_][*:0]const u8{ "x", "trellis", "suh", "svh", "freqs", "pos" };

pub const ROWS_INS = [_][*:0]const u8{ "x", "trellis", "suh", "svh" };

pub const ROWS_NAX_FRAGS: [:0]const u8 = src_f16.GEMM_NAX_INCLUDES ++ src_f16.GEMM_NAX_FRAGS ++ ROWS_HELPERS ++ W32_FRAGS;

pub const ROWS_SMAT_FRAGS: [:0]const u8 = src_f16.GEMM_SIMDMAT_FRAGS ++ ROWS_HELPERS;

/// `rows_wfrag` delegates to `nax_wfrag_k`, which now carries all branchless funnel fast paths across n16..n128.
const W32_FRAGS: [:0]const u8 =
    \\template<uint N, uint R32, uint SW>
    \\__attribute__((always_inline)) static inline nfrag rows_wfrag(const device uint *words, uint lane) {
    \\  return nax_wfrag_k<N>(words, lane);
    \\}
    \\
;

pub const ROWS_PEND_INS = ROWS_INS ++ [_][*:0]const u8{"xsvh"};

pub const ROWS_PEND_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_SOURCE, ROWS_X_PLAIN, ROWS_X_PENDING);

pub const ROWS_SMAT_PEND_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_SMAT_SOURCE, ROWS_X_PLAIN, ROWS_X_PENDING);

pub const ROWS_NAX_PEND_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_NAX_SOURCE, ROWS_X_PLAIN, ROWS_X_PENDING);

pub const ROWS_THRU_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_SOURCE, ROWS_X_PLAIN, ROWS_X_THRU);

pub const ROWS_SMAT_THRU_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_SMAT_SOURCE, ROWS_X_PLAIN, ROWS_X_THRU);

pub const ROWS_NAX_THRU_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_NAX_SOURCE, ROWS_X_PLAIN, ROWS_X_THRU);

/// A counted launch's stores: a partial by a relaxed device atomic, which the block's last threadgroup reads back; a
/// finished output as its output's type (`trellis_fin`), or by an atomic where the launch's last reads it back. The
/// SwiGLU is MLX's ops': its Sigmoid functor, then `(g · σ(g)) · u` with no fma contraction.
pub const COUNTED_STORE: [:0]const u8 =
    \\static inline void trellis_store_part(device float *p, float v) { metal::atomic_store_explicit((device metal::atomic_float *)p, v, metal::memory_order_relaxed); }
    \\template <typename T, typename V> static inline void trellis_fin(device T *p, V v) { *p = T(v); }
    \\template <typename V> static inline void trellis_fin_atomic(device float *p, V v) { trellis_store_part(p, float(v)); }
    \\static inline float trellis_sigmoid(float x) {
    \\  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    \\  return (x < 0) ? y : 1 - y;
    \\}
    \\static inline float trellis_swiglu(float g, float u) {
    \\  #pragma clang fp contract(off)
    \\  const float a = g * trellis_sigmoid(g);
    \\  return a * u;
    \\}
    \\
;

/// A counted launch's count-in: every threadgroup counts itself in at its 128-wide output block's counter in the
/// counter page `ctr`, fenced at device scope either side; all but the block's last of `ARRIVALS` return.
/// Park the flag at the end of dead prep storage. Only a full scratch block needs a barrier
/// after reading it, since COUNTED_SUM writes just the first ROWS * 128 floats.
const COUNTED_ENTER: [:0]const u8 =
    \\  constexpr uint BT = 128u / (TGT * TILE);
    \\  constexpr uint flag_idx = sizeof(tgm) / sizeof(float) - 1u;
    \\  const uint blk = uint(threadgroup_position_in_grid.x) / BT;
    \\  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    \\  if (lid == 0u) {
    \\    metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\    ((threadgroup uint *)tgm)[flag_idx] = metal::atomic_fetch_add_explicit((device metal::atomic_uint *)ctr + blk, 1u, metal::memory_order_relaxed) == ARRIVALS - 1u ? 1u : 0u;
    \\    metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const bool t_is_last = ((threadgroup uint *)tgm)[flag_idx] != 0u;
    \\  if (!t_is_last) return;
    \\  if (uint(ROWS) * 128u > flag_idx) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\
;

/// The block's partials at `PB` [ROWS · NSPLIT, ODIM] summed into `tgm` [ROWS, 128] as `ROWS_FINISH_SOURCE` sums
/// them: a thread a column, its parts in order. A thread loads the parts of all its columns before it sums any, while
/// they fit 96 registers.
const COUNTED_SUM: [:0]const u8 =
    \\  {
    \\    constexpr uint TT = SGS * 32u;
    \\    constexpr uint PER = (uint(ROWS) * 128u + TT - 1u) / TT;
    \\    constexpr uint BATCH = PER * uint(NSPLIT) <= 96u ? PER : 1u;
    \\    for (uint k0 = 0u; k0 < PER; k0 += BATCH) {
    \\      float pv[BATCH][NSPLIT];
    \\      #pragma clang loop unroll(full)
    \\      for (uint k = 0u; k < BATCH; k++) {
    \\        const uint i = lid + (k0 + k) * TT;
    \\        if (i < uint(ROWS) * 128u) {
    \\          const uint r = i / 128u;
    \\          device metal::atomic_float *p = (device metal::atomic_float *)PB + (size_t)r * uint(NSPLIT) * uint(ODIM) + blk * 128u + (i - r * 128u);
    \\          #pragma clang loop unroll(full)
    \\          for (uint s = 0u; s < uint(NSPLIT); s++) pv[k][s] = metal::atomic_load_explicit(p + (size_t)s * uint(ODIM), metal::memory_order_relaxed);
    \\        }
    \\      }
    \\      #pragma clang loop unroll(full)
    \\      for (uint k = 0u; k < BATCH; k++) {
    \\        const uint i = lid + (k0 + k) * TT;
    \\        if (i < uint(ROWS) * 128u) {
    \\          float acc = 0.0f;
    \\          #pragma clang loop unroll(full)
    \\          for (uint s = 0u; s < uint(NSPLIT); s++) acc += pv[k][s];
    \\          tgm[i] = acc;
    \\        }
    \\      }
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const uint b = blk * 128u + lane;
    \\
;

/// A one-bank block's finish into `fin` [ROWS, ODIM] (segmented by `SB1..SB3`, reducing to row-major when
/// `SB1 == SB2 == SB3 == ODIM`): a simdgroup a row takes the block's H128 and `psc · svh`, each output rounded
/// to OutT, as `ROWS_FINISH_SOURCE` finishes it; the block's counter goes back to zero.
const COUNTED_FIN: [:0]const u8 =
    \\  for (uint r = sg; r < uint(ROWS); r += SGS) {
    \\    const threadgroup float *pr = tgm + r * 128u + lane;
    \\    const float4 v = trellis_h128(float4(pr[0], pr[32], pr[64], pr[96]), lane);
    \\    const auto yr = fin + trellis_seg_at(r, b, uint(ROWS), uint(ODIM), uint(SB1), uint(SB2), uint(SB3));
    \\    trellis_fin(yr, OutT(v.x * psc * float(svh[b])));
    \\    trellis_fin(yr + 32u, OutT(v.y * psc * float(svh[b + 32u])));
    \\    trellis_fin(yr + 64u, OutT(v.z * psc * float(svh[b + 64u])));
    \\    trellis_fin(yr + 96u, OutT(v.w * psc * float(svh[b + 96u])));
    \\  }
    \\  if (lid == 0u) metal::atomic_store_explicit((device metal::atomic_uint *)ctr + blk, 0u, metal::memory_order_relaxed);
    \\
;

/// After its block, the launch's last block to finish (its counter `ctr[ODIM / 128]`) rms-norms each finished row
/// over `w` with `eps[0]` as `ROWS_FINISH_RMS_THRU_SOURCE` does: a virtual simdgroup a (row, 128-column block) squares
/// four neighbours a lane by fma and takes their `simd_sum`, a simdgroup a row the blocks' sums, `rsqrt` of the mean
/// plus eps; an output is `w · (x · inv)`. Every row at once: a simdgroup loads all its blocks before it sums any.
const COUNTED_NORM: [:0]const u8 =
    \\  {
    \\    #pragma clang fp contract(off)
    \\    constexpr uint NB = uint(ODIM) / 128u;
    \\    constexpr uint PAIRS = uint(ROWS) * NB;
    \\    constexpr uint PP = (PAIRS + SGS - 1u) / SGS;
    \\    static_assert(NB <= 32u, "a row's block sums are one simdgroup's lanes");
    \\    threadgroup float *const t_sums = tgm;
    \\    threadgroup float *const t_inv = tgm + uint(ROWS) * 32u;
    \\    metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    \\    if (lid == 0u) {
    \\      metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\      ((threadgroup uint *)tgm)[0] = metal::atomic_fetch_add_explicit((device metal::atomic_uint *)ctr + NB, 1u, metal::memory_order_relaxed) == NB - 1u ? 1u : 0u;
    \\      metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const bool t_norm_last = ((threadgroup uint *)tgm)[0] != 0u;
    \\    if (!t_norm_last) return;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\    for (uint i = lid; i < uint(ROWS) * 32u; i += SGS * 32u) t_sums[i] = 0.0f;
    \\    float tx[PP][4];
    \\    #pragma clang loop unroll(full)
    \\    for (uint k = 0u; k < PP; k++) {
    \\      const uint p = sg + k * SGS;
    \\      if (p < PAIRS) {
    \\        device metal::atomic_float *fp = (device metal::atomic_float *)fin + (size_t)(p / NB) * uint(ODIM) + (p % NB) * 128u + lane * 4u;
    \\        for (int i = 0; i < 4; i++) tx[k][i] = metal::atomic_load_explicit(fp + i, metal::memory_order_relaxed);
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    #pragma clang loop unroll(full)
    \\    for (uint k = 0u; k < PP; k++) {
    \\      const uint p = sg + k * SGS;
    \\      if (p < PAIRS) {
    \\        float acc = 0.0f;
    \\        for (int i = 0; i < 4; i++) acc = metal::fma(tx[k][i], tx[k][i], acc);
    \\        acc = simd_sum(acc);
    \\        if (lane == 0u) t_sums[(p / NB) * 32u + p % NB] = acc;
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint r = sg; r < uint(ROWS); r += SGS) {
    \\      const float acc = simd_sum(t_sums[r * 32u + lane]);
    \\      if (lane == 0u) t_inv[r] = metal::precise::rsqrt(acc / uint(ODIM) + eps[0]);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    #pragma clang loop unroll(full)
    \\    for (uint k = 0u; k < PP; k++) {
    \\      const uint p = sg + k * SGS;
    \\      if (p < PAIRS) {
    \\        const uint c0 = (p % NB) * 128u + lane * 4u;
    \\        device float *fr = fin + (size_t)(p / NB) * uint(ODIM) + c0;
    \\        for (int i = 0; i < 4; i++) fr[i] = float(w[c0 + uint(i)]) * (tx[k][i] * t_inv[p / NB]);
    \\      }
    \\    }
    \\    if (lid == 0u) metal::atomic_store_explicit((device metal::atomic_uint *)ctr + NB, 0u, metal::memory_order_relaxed);
    \\  }
    \\
;

/// A gate and up pair's block (`launchRowsPair`): its last of both banks' threadgroups finishes the gate's block, then
/// the up's, each as `ROWS_FINISH_THRU_SOURCE` does, and stores `trellis_swiglu` of the two into `fin`.
const COUNTED_PAIR_FIN: [:0]const u8 =
    \\  constexpr uint RPS = (uint(ROWS) + SGS - 1u) / SGS;
    \\  float4 gv[RPS];
    \\  for (uint h = 0u; h < 2u; h++) {
++ src_f16.metalReplaceFound(COUNTED_SUM, "PB", "(y0 + (size_t)h * uint(ROWS) * uint(NSPLIT) * uint(ODIM))") ++
    \\    const auto sv = h == 0u ? svh : svh2;
    \\    #pragma clang loop unroll(full)
    \\    for (uint q = 0u; q < RPS; q++) {
    \\      const uint r = sg + q * SGS;
    \\      if (r < uint(ROWS)) {
    \\        const threadgroup float *pr = tgm + r * 128u + lane;
    \\        const float4 v = trellis_h128(float4(pr[0], pr[32], pr[64], pr[96]), lane);
    \\        const float4 o = float4(float(OutT(v.x * psc * float(sv[b]))), float(OutT(v.y * psc * float(sv[b + 32u]))), float(OutT(v.z * psc * float(sv[b + 64u]))), float(OutT(v.w * psc * float(sv[b + 96u]))));
    \\        if (h == 0u) {
    \\          gv[q] = o;
    \\        } else {
    \\          device float *yr = fin + (size_t)r * uint(ODIM) + b;
    \\          yr[0] = trellis_swiglu(gv[q].x, o.x);
    \\          yr[32] = trellis_swiglu(gv[q].y, o.y);
    \\          yr[64] = trellis_swiglu(gv[q].z, o.z);
    \\          yr[96] = trellis_swiglu(gv[q].w, o.w);
    \\        }
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  if (lid == 0u) metal::atomic_store_explicit((device metal::atomic_uint *)ctr + blk, 0u, metal::memory_order_relaxed);
    \\
;

/// A grouped counted launch's bank g (grid z, `GROUPS > 1`): its finished rows at `fin + g · ROWS · ODIM` (the
/// `[G · rows, out]` rows `rows_finish` leaves) and its blocks' counters at `ctr + g · ODIM / 128`. The rows kernel's
/// head has already moved `x`, `trellis`, `suh`, `svh` and the partials `y` to bank g.
const COUNTED_GROUP: [:0]const u8 =
    \\  if constexpr (GROUPS > 1) {
    \\    const size_t grp = threadgroup_position_in_grid.z;
    \\    fin += grp * uint(ROWS) * uint(ODIM);
    \\    ctr += grp * (uint(ODIM) / 128u);
    \\  }
    \\
;

/// The tail a counted launch appends to its rows kernel, `fin` its finished rows.
const COUNTED_TAIL: [:0]const u8 = "{\n  static_assert(PART_F >= uint(ROWS) * 128u, \"the finish sums a block's rows in tgm\");\n" ++ COUNTED_GROUP ++
    src_f16.metalReplaceFound(COUNTED_ENTER, "ARRIVALS", "BT * uint(NSPLIT)") ++ src_f16.metalReplaceFound(COUNTED_SUM, "PB", "y") ++ COUNTED_FIN ++ "}\n";

const COUNTED_NORM_TAIL: [:0]const u8 = "{\n  static_assert(PART_F >= uint(ROWS) * 128u, \"the finish sums a block's rows in tgm\");\n" ++
    src_f16.metalReplaceFound(COUNTED_ENTER, "ARRIVALS", "BT * uint(NSPLIT)") ++ src_f16.metalReplaceFound(COUNTED_SUM, "PB", "y") ++
    src_f16.metalReplaceFound(COUNTED_FIN, "trellis_fin(", "trellis_fin_atomic(") ++ COUNTED_NORM ++ "}\n";

const COUNTED_PAIR_TAIL: [:0]const u8 = "{\n  static_assert(PART_F >= uint(ROWS) * 128u, \"the finish sums a block's rows in tgm\");\n  static_assert(GROUPS == 2, \"a pair is two banks\");\n" ++
    src_f16.metalReplaceFound(COUNTED_ENTER, "ARRIVALS", "2u * BT * uint(NSPLIT)") ++ COUNTED_PAIR_FIN ++ "}\n";

/// A rows source whose partials leave by `trellis_store_part`.
fn countedRows(comptime src: [:0]const u8) [:0]const u8 {
    return src_f16.metalReplaceFound(src, "trellis_store(y + ", "trellis_store_part(y + ");
}

/// `countedRows` of a pair: bank 1's threadgroups (grid z) read `trellis2` and `suh2` over the one input and store
/// their partials past bank 0's; `y0` keeps where bank 0's start.
fn pairRows(comptime src: [:0]const u8) [:0]const u8 {
    return src_f16.metalReplaceFound(countedRows(src),
        \\if constexpr (GROUPS > 1) {
        \\  const size_t grp = threadgroup_position_in_grid.z;
        \\  x += grp * uint(ROWS) * uint(IDIM);
        \\  trellis += grp * (uint(IDIM) / TILE) * OT * N;
        \\  suh += grp * uint(IDIM);
        \\  svh += grp * uint(ODIM);
        \\
    ,
        \\device float *const y0 = y;
        \\if constexpr (GROUPS > 1) {
        \\  const size_t grp = threadgroup_position_in_grid.z;
        \\  if (grp != 0u) {
        \\    trellis = trellis2;
        \\    suh = suh2;
        \\  }
        \\
    );
}

pub const ROWS_THRU_COUNTED_SOURCE: [:0]const u8 = countedRows(ROWS_THRU_SOURCE) ++ COUNTED_TAIL;
pub const ROWS_SMAT_THRU_COUNTED_SOURCE: [:0]const u8 = countedRows(ROWS_SMAT_THRU_SOURCE) ++ COUNTED_TAIL;

/// Counted NAX writes single-part results directly. For a single chunk, place prep
/// above the reduction scratch when it fits. COUNTED_ENTER still synchronizes
/// all readers before the last-group flag reuses prep storage.
fn countedNaxRows() [:0]const u8 {
    const staged = src_f16.metalReplaceFound(countedRows(ROWS_NAX_THRU_SOURCE), "threadgroup half *prep = (threadgroup half *)tgm;",
        \\const uint scratch_f = uint(ROWS) * KPARTS * 128u;
        \\const bool separate = KT <= CT && scratch_f + uint(ROWS) * uint(CHUNK) / 2u <= (PREP_F > PART_F ? PREP_F : PART_F);
        \\threadgroup half *prep = (threadgroup half *)(tgm + (KPARTS > 1u && separate ? scratch_f : 0u));
    );
    return src_f16.metalReplaceFound(staged, "threadgroup_barrier(mem_flags::mem_threadgroup);\nfor (uint h",
        \\if (FOLD || (KPARTS > 1u && !separate)) threadgroup_barrier(mem_flags::mem_threadgroup);
        \\for (uint h
    );
}

pub const ROWS_NAX_THRU_COUNTED_SOURCE: [:0]const u8 = countedNaxRows() ++ COUNTED_TAIL;
pub const ROWS_THRU_COUNTED_RMS_SOURCE: [:0]const u8 = countedRows(ROWS_THRU_SOURCE) ++ COUNTED_NORM_TAIL;
pub const ROWS_SMAT_THRU_COUNTED_RMS_SOURCE: [:0]const u8 = countedRows(ROWS_SMAT_THRU_SOURCE) ++ COUNTED_NORM_TAIL;
pub const ROWS_NAX_THRU_COUNTED_RMS_SOURCE: [:0]const u8 = countedRows(ROWS_NAX_THRU_SOURCE) ++ COUNTED_NORM_TAIL;
pub const ROWS_THRU_COUNTED_PAIR_SOURCE: [:0]const u8 = pairRows(ROWS_THRU_SOURCE) ++ COUNTED_PAIR_TAIL;
pub const ROWS_SMAT_THRU_COUNTED_PAIR_SOURCE: [:0]const u8 = pairRows(ROWS_SMAT_THRU_SOURCE) ++ COUNTED_PAIR_TAIL;
pub const ROWS_NAX_THRU_COUNTED_PAIR_SOURCE: [:0]const u8 = pairRows(ROWS_NAX_THRU_SOURCE) ++ COUNTED_PAIR_TAIL;

pub const ROWS_COUNTED_OUTS = [_][*:0]const u8{ "y", "fin", "ctr" };

/// Fused single-pass row-1..32 FP16/BF16 NAX baseline (`8` SGs, `BN=128`, `32x16x16` MMA, 8 KB overlaid TG mem).
pub const ROWS_NAX_32_SOURCE: [:0]const u8 =
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\const uint IT = uint(IDIM) / TILE;
    \\const uint OT = uint(ODIM) / TILE;
    \\const uint KB_TOT = uint(IDIM) / 128u;
    \\const uint ob = uint(threadgroup_position_in_grid.x);
    \\const uint split = uint(threadgroup_position_in_grid.y);
    \\const uint grp = uint(threadgroup_position_in_grid.z);
    \\const uint kb0 = (split * KB_TOT) / uint(NSPLIT);
    \\const uint kb1 = ((split + 1u) * KB_TOT) / uint(NSPLIT);
    \\const float psc = 0.08838834764831845f;
    \\const short2 origin = nax_origin(lane);
    \\const uint row_base = grp * uint(ROWS);
    \\const uint last_r = uint(ROWS) - 1u;
    \\const uint col_off = sg * 16u + uint(origin.x);
    \\const device uint *trellis_g = (const device uint *)trellis + (size_t)grp * (size_t)IT * (size_t)OT * PACKED_W;
    \\const device half *suh_g = suh + (size_t)grp * (size_t)IDIM;
    \\threadgroup union {
    \\  half prep[32 * 128];
    \\  float ep[16 * 128];
    \\} tgm;
    \\constexpr auto desc = matmul2d_descriptor(32, 16, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, execution_simdgroup> op;
    \\auto left = op.get_left_input_cooperative_tensor<half, half, float>();
    \\auto right = op.get_right_input_cooperative_tensor<half, half, float>();
    \\auto dst = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\nax_zero(dst);
    \\const uint r0 = min(uint(origin.y), last_r);
    \\const uint r1 = min(uint(origin.y) + 8u, last_r);
    \\const uint r2 = min(uint(origin.y) + 16u, last_r);
    \\const uint r3 = min(uint(origin.y) + 24u, last_r);
    \\const threadgroup half *p0 = tgm.prep + r0 * 128u + uint(origin.x);
    \\const threadgroup half *p1 = tgm.prep + r1 * 128u + uint(origin.x);
    \\const threadgroup half *p2 = tgm.prep + r2 * 128u + uint(origin.x);
    \\const threadgroup half *p3 = tgm.prep + r3 * 128u + uint(origin.x);
    \\const device uint *wcol = trellis_g + (size_t)(ob * 8u + sg) * PACKED_W;
    \\for (uint kb = kb0; kb < kb1; kb++) {
    \\  if (kb > kb0) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const uint k = kb * 128u;
    \\  const float4 sh = float4(float(suh_g[k + lane]), float(suh_g[k + lane + 32u]), float(suh_g[k + lane + 64u]), float(suh_g[k + lane + 96u]));
    \\  for (uint r = sg; r < uint(ROWS); r += 8u) {
    \\    const auto xr = x + (size_t)(row_base + r) * (size_t)IDIM + k;
    \\    const float4 v = trellis_h128(float4(float(xr[lane]) * sh.x, float(xr[lane + 32u]) * sh.y, float(xr[lane + 64u]) * sh.z, float(xr[lane + 96u]) * sh.w), lane);
    \\    threadgroup half *pw = tgm.prep + r * 128u + lane;
    \\    pw[0] = half(v.x * psc); pw[32] = half(v.y * psc); pw[64] = half(v.z * psc); pw[96] = half(v.w * psc);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint t = 0u; t < 8u; t += 2u) {
    \\    nfrag wf[2];
    \\    #pragma clang loop unroll(full)
    \\    for (uint u = 0u; u < 2u; u++) {
    \\      wf[u] = nax_wfrag_k<N>(wcol + (size_t)(kb * 8u + t + u) * (size_t)OT * PACKED_W, lane);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (uint u = 0u; u < 2u; u++) {
    \\      for (short s = 0; s < 8; s++) right[s] = wf[u][s];
    \\      const half4 v0 = *(const threadgroup half4 *)(p0 + (t + u) * 16u);
    \\      const half4 v1 = *(const threadgroup half4 *)(p1 + (t + u) * 16u);
    \\      const half4 v2 = *(const threadgroup half4 *)(p2 + (t + u) * 16u);
    \\      const half4 v3 = *(const threadgroup half4 *)(p3 + (t + u) * 16u);
    \\      for (uint c = 0u; c < 4u; c++) { left[c] = v0[c]; left[4u + c] = v1[c]; left[8u + c] = v2[c]; left[12u + c] = v3[c]; }
    \\      op.run(left, right, dst);
    \\    }
    \\  }
    \\}
    \\if (FOLD != 0) {
    \\  const uint ob_col = ob * 128u + lane;
    \\  const device half *sv_g = svh + (size_t)grp * (size_t)ODIM + ob_col;
    \\  const float4 sv = float4(float(sv_g[0]), float(sv_g[32]), float(sv_g[64]), float(sv_g[96]));
    \\  const float out_sc = trellis_out(psc);
    \\  for (uint pass = 0u; pass < 2u; pass++) {
    \\    const uint r_base = pass * 16u;
    \\    if (r_base >= uint(ROWS)) break;
    \\    const uint pass_rows = min(16u, uint(ROWS) - r_base);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (pass == 0u) {
    \\      if (uint(origin.y) < pass_rows) *(threadgroup float4 *)(tgm.ep + uint(origin.y) * 128u + col_off) = float4(dst[0], dst[1], dst[2], dst[3]);
    \\      if (uint(origin.y) + 8u < pass_rows) *(threadgroup float4 *)(tgm.ep + (uint(origin.y) + 8u) * 128u + col_off) = float4(dst[4], dst[5], dst[6], dst[7]);
    \\    } else {
    \\      if (uint(origin.y) < pass_rows) *(threadgroup float4 *)(tgm.ep + uint(origin.y) * 128u + col_off) = float4(dst[8], dst[9], dst[10], dst[11]);
    \\      if (uint(origin.y) + 8u < pass_rows) *(threadgroup float4 *)(tgm.ep + (uint(origin.y) + 8u) * 128u + col_off) = float4(dst[12], dst[13], dst[14], dst[15]);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint lr = sg; lr < pass_rows; lr += 8u) {
    \\      const threadgroup float *pr = tgm.ep + lr * 128u + lane;
    \\      const float4 v = trellis_h128(float4(pr[0], pr[32], pr[64], pr[96]), lane);
    \\      const size_t yoff = (size_t)(row_base + r_base + lr) * (size_t)ODIM + ob_col;
    \\      trellis_store(y + yoff, v.x * out_sc * sv.x);
    \\      trellis_store(y + yoff + 32u, v.y * out_sc * sv.y);
    \\      trellis_store(y + yoff + 64u, v.z * out_sc * sv.z);
    \\      trellis_store(y + yoff + 96u, v.w * out_sc * sv.w);
    \\    }
    \\  }
    \\} else {
    \\  if (uint(origin.y) < uint(ROWS)) {
    \\    const size_t y0 = (size_t)((row_base + uint(origin.y)) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) trellis_store(y + y0 + c, trellis_out(dst[c]));
    \\  }
    \\  if (uint(origin.y) + 8u < uint(ROWS)) {
    \\    const size_t y1 = (size_t)((row_base + uint(origin.y) + 8u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) trellis_store(y + y1 + c, trellis_out(dst[4u + c]));
    \\  }
    \\  if (uint(origin.y) + 16u < uint(ROWS)) {
    \\    const size_t y2 = (size_t)((row_base + uint(origin.y) + 16u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) trellis_store(y + y2 + c, trellis_out(dst[8u + c]));
    \\  }
    \\  if (uint(origin.y) + 24u < uint(ROWS)) {
    \\    const size_t y3 = (size_t)((row_base + uint(origin.y) + 24u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) trellis_store(y + y3 + c, trellis_out(dst[12u + c]));
    \\  }
    \\}
;

/// Pre-prepared row-1..32 FP16/BF16 NAX baseline (`prepareIndexed` + `8` SGs `32x16x16` MMA + fused epilogue)
/// so the microbench isolates pure INT8 NAX ALU speedup from L2-resident input preparation.
pub const ROWS_NAX_32_PREPARED_SOURCE: [:0]const u8 =
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\const uint IT = uint(IDIM) / TILE;
    \\const uint OT = uint(ODIM) / TILE;
    \\const uint KB_TOT = uint(IDIM) / 128u;
    \\const uint ob = uint(threadgroup_position_in_grid.x);
    \\const uint split = uint(threadgroup_position_in_grid.y);
    \\const uint grp = uint(threadgroup_position_in_grid.z);
    \\const uint kb0 = (split * KB_TOT) / uint(NSPLIT);
    \\const uint kb1 = ((split + 1u) * KB_TOT) / uint(NSPLIT);
    \\const float psc = 0.08838834764831845f;
    \\const short2 origin = nax_origin(lane);
    \\const uint row_base = grp * uint(ROWS);
    \\const uint last_r = uint(ROWS) - 1u;
    \\const uint col_off = sg * 16u + uint(origin.x);
    \\const device uint *trellis_g = (const device uint *)trellis + (size_t)grp * (size_t)IT * (size_t)OT * PACKED_W;
    \\threadgroup float ep[16 * 128];
    \\constexpr auto desc = matmul2d_descriptor(32, 16, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, execution_simdgroup> op;
    \\auto left = op.get_left_input_cooperative_tensor<half, half, float>();
    \\auto right = op.get_right_input_cooperative_tensor<half, half, float>();
    \\auto dst = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\nax_zero(dst);
    \\const uint r0 = min(uint(origin.y), last_r);
    \\const uint r1 = min(uint(origin.y) + 8u, last_r);
    \\const uint r2 = min(uint(origin.y) + 16u, last_r);
    \\const uint r3 = min(uint(origin.y) + 24u, last_r);
    \\const device half *p0 = x + (size_t)(row_base + r0) * (size_t)IDIM + uint(origin.x);
    \\const device half *p1 = x + (size_t)(row_base + r1) * (size_t)IDIM + uint(origin.x);
    \\const device half *p2 = x + (size_t)(row_base + r2) * (size_t)IDIM + uint(origin.x);
    \\const device half *p3 = x + (size_t)(row_base + r3) * (size_t)IDIM + uint(origin.x);
    \\const device uint *wcol = trellis_g + (size_t)(ob * 8u + sg) * PACKED_W;
    \\const uint t0 = kb0 * 8u;
    \\const uint t1 = kb1 * 8u;
    \\for (uint t = t0; t < t1; t += 2u) {
    \\  nfrag wf[2];
    \\  #pragma clang loop unroll(full)
    \\  for (uint u = 0u; u < 2u; u++) {
    \\    wf[u] = nax_wfrag_k<N>(wcol + (size_t)(t + u) * (size_t)OT * PACKED_W, lane);
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (uint u = 0u; u < 2u; u++) {
    \\    for (short s = 0; s < 8; s++) right[s] = wf[u][s];
    \\    const half4 v0 = *(const device half4 *)(p0 + (t + u) * 16u);
    \\    const half4 v1 = *(const device half4 *)(p1 + (t + u) * 16u);
    \\    const half4 v2 = *(const device half4 *)(p2 + (t + u) * 16u);
    \\    const half4 v3 = *(const device half4 *)(p3 + (t + u) * 16u);
    \\    for (uint c = 0u; c < 4u; c++) { left[c] = v0[c]; left[4u + c] = v1[c]; left[8u + c] = v2[c]; left[12u + c] = v3[c]; }
    \\    op.run(left, right, dst);
    \\  }
    \\}
    \\if (FOLD != 0) {
    \\  const uint ob_col = ob * 128u + lane;
    \\  const device half *sv_g = svh + (size_t)grp * (size_t)ODIM + ob_col;
    \\  const float4 sv = float4(float(sv_g[0]), float(sv_g[32]), float(sv_g[64]), float(sv_g[96]));
    \\  const float out_sc = trellis_out(psc);
    \\  for (uint pass = 0u; pass < 2u; pass++) {
    \\    const uint r_base = pass * 16u;
    \\    if (r_base >= uint(ROWS)) break;
    \\    const uint pass_rows = min(16u, uint(ROWS) - r_base);
    \\    if (pass > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (pass == 0u) {
    \\      if (uint(origin.y) < pass_rows) *(threadgroup float4 *)(ep + uint(origin.y) * 128u + col_off) = float4(dst[0], dst[1], dst[2], dst[3]);
    \\      if (uint(origin.y) + 8u < pass_rows) *(threadgroup float4 *)(ep + (uint(origin.y) + 8u) * 128u + col_off) = float4(dst[4], dst[5], dst[6], dst[7]);
    \\    } else {
    \\      if (uint(origin.y) < pass_rows) *(threadgroup float4 *)(ep + uint(origin.y) * 128u + col_off) = float4(dst[8], dst[9], dst[10], dst[11]);
    \\      if (uint(origin.y) + 8u < pass_rows) *(threadgroup float4 *)(ep + (uint(origin.y) + 8u) * 128u + col_off) = float4(dst[12], dst[13], dst[14], dst[15]);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint lr = sg; lr < pass_rows; lr += 8u) {
    \\      const threadgroup float *pr = ep + lr * 128u + lane;
    \\      const float4 v = trellis_h128(float4(pr[0], pr[32], pr[64], pr[96]), lane);
    \\      const size_t yoff = (size_t)(row_base + r_base + lr) * (size_t)ODIM + ob_col;
    \\      trellis_store(y + yoff, v.x * out_sc * sv.x);
    \\      trellis_store(y + yoff + 32u, v.y * out_sc * sv.y);
    \\      trellis_store(y + yoff + 64u, v.z * out_sc * sv.z);
    \\      trellis_store(y + yoff + 96u, v.w * out_sc * sv.w);
    \\    }
    \\  }
    \\} else {
    \\  if (uint(origin.y) < uint(ROWS)) {
    \\    const size_t y0 = (size_t)((row_base + uint(origin.y)) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) trellis_store(y + y0 + c, trellis_out(dst[c]));
    \\  }
    \\  if (uint(origin.y) + 8u < uint(ROWS)) {
    \\    const size_t y1 = (size_t)((row_base + uint(origin.y) + 8u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) trellis_store(y + y1 + c, trellis_out(dst[4u + c]));
    \\  }
    \\  if (uint(origin.y) + 16u < uint(ROWS)) {
    \\    const size_t y2 = (size_t)((row_base + uint(origin.y) + 16u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) trellis_store(y + y2 + c, trellis_out(dst[8u + c]));
    \\  }
    \\  if (uint(origin.y) + 24u < uint(ROWS)) {
    \\    const size_t y3 = (size_t)((row_base + uint(origin.y) + 24u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) trellis_store(y + y3 + c, trellis_out(dst[12u + c]));
    \\  }
    \\}
;
