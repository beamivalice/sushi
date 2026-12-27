//! Pure Metal source templates and comptime generators for EXL3 fused decode GEMV, prepared/grouped
//! decode, lane-ordered cooperative GEMV, one-row/shared-row cooperative GEMV, and clamped middle-down.
//! Imports only `std` and `kernels_source_f16.zig`.
const std = @import("std");
const src_f16 = @import("kernels_source_f16.zig");

/// Member capacities a grouped kernel is built for (comptime-checked against `policy.GROUP_BUCKETS`).
pub const GROUP_BUCKETS = [_]c_int{ 2, 4, 8, 16 };

fn indexedCoopBody(comptime split_decl: []const u8, comptime lane_quad: bool) [:0]const u8 {
    const load_in = if (lane_quad)
        "  const float4 in4 = float4(*((const device half4 *)(x + xb + tk * TILE + (lane & 3u) * 4u)));\n" ++
            "const float in0 = in4.x;\n" ++
            "  const float in1 = in4.y;\n" ++
            "  const float in2 = in4.z;\n" ++
            "  const float in3 = in4.w;\n"
    else
        "  const float in0 = float(x[xb + tk * TILE + row0]);\n" ++
            "  const float in1 = float(x[xb + tk * TILE + row1]);\n" ++
            "  const float in2 = float(x[xb + tk * TILE + row2]);\n" ++
            "  const float in3 = float(x[xb + tk * TILE + row3]);\n";
    const load_in2 = if (lane_quad)
        "    const float4 in4 = float4(*((const device half4 *)(x + xb + tk * TILE + (lane & 3u) * 4u)));\n" ++
            "const float in0 = in4.x;\n" ++
            "    const float in1 = in4.y;\n" ++
            "    const float in2 = in4.z;\n" ++
            "    const float in3 = in4.w;\n"
    else
        "    const float in0 = float(x[xb + tk * TILE + row0]);\n" ++
            "    const float in1 = float(x[xb + tk * TILE + row1]);\n" ++
            "    const float in2 = float(x[xb + tk * TILE + row2]);\n" ++
            "    const float in3 = float(x[xb + tk * TILE + row3]);\n";
    return
    \\threadgroup float partial[4 * 256];
    \\uint ot = uint(threadgroup_position_in_grid.x);
    \\uint slot = uint(threadgroup_position_in_grid.y);
    \\
    ++ split_decl ++ "\n" ++
        \\uint sg = uint(simdgroup_index_in_threadgroup);
        \\uint lane = uint(thread_index_in_simdgroup);
        \\uint lid = uint(thread_index_in_threadgroup);
        \\constexpr uint TILE = 16u;
        \\constexpr uint N = uint(NHW);
        \\constexpr uint PACKED_HW = N;
        \\constexpr uint PACKED_W = N / 2u;
        \\constexpr uint IT = uint(IDIM) / TILE;
        \\constexpr uint OT = uint(ODIM) / TILE;
        \\constexpr uint SGS = 4u;
        \\constexpr uint SPLITS = 1u;
        \\const uint eid = uint(slots[slot]);
        \\const uint tiles_per_split = (IT + SPLITS - 1u) / SPLITS;
        \\const uint tk0 = split * tiles_per_split;
        \\const uint tk1 = min(tk0 + tiles_per_split, IT);
        \\const uint prow = (lane & 3u) * 2u;
        \\const uint pcol = lane >> 2u;
        \\uint pos[8];
        \\pos[0] = prow * 16u + pcol;
        \\pos[1] = (prow + 1u) * 16u + pcol;
        \\pos[2] = (prow + 8u) * 16u + pcol;
        \\pos[3] = (prow + 9u) * 16u + pcol;
        \\pos[4] = prow * 16u + pcol + 8u;
        \\pos[5] = (prow + 1u) * 16u + pcol + 8u;
        \\pos[6] = (prow + 8u) * 16u + pcol + 8u;
        \\pos[7] = (prow + 9u) * 16u + pcol + 8u;
        \\const uint row0 = pos[0] >> 4u;
        \\const uint row1 = pos[1] >> 4u;
        \\const uint row2 = pos[2] >> 4u;
        \\const uint row3 = pos[3] >> 4u;
        \\float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        \\const size_t xb = (size_t)slot * (size_t)(IDIM);
        \\const size_t expert_stride = (size_t)IT * (size_t)OT * (size_t)PACKED_HW;
        \\const device uint* trellis_e = (const device uint*)(trellis + (size_t)eid * expert_stride);
        \\if (N == 64u) {
        \\for (uint tk = tk0 + sg; tk < tk1; tk += SGS) {
        \\  const device uint* words = trellis_e + ((size_t)tk * (size_t)OT + ot) * 32u;
        \\  const ulong merged = ((ulong)words[(lane + 31u) & 31u] << 32) | (ulong)words[lane];
        \\
    ++ load_in ++
        \\  const uint sh[8] = {28u, 24u, 20u, 16u, 12u, 8u, 4u, 0u};
        \\  const float ins[8] = {in0, in1, in2, in3, in0, in1, in2, in3};
        \\  for (uint p = 0u; p < 4u; p++) {
        \\    const uint2 cw = uint2(uint(merged >> sh[p * 2u]), uint(merged >> sh[p * 2u + 1u])) & uint2(TRELLIS_WIN_MASK_N(N));
        \\    const float2 w = trellis_decode2(cw);
        \\    acc[p * 2u] = fma(ins[p * 2u], w.x, acc[p * 2u]);
        \\    acc[p * 2u + 1u] = fma(ins[p * 2u + 1u], w.y, acc[p * 2u + 1u]);
        \\  }
        \\}
        \\} else {
        \\  for (uint tk = tk0 + sg; tk < tk1; tk += SGS) {
        \\    const device uint* words = trellis_e + ((size_t)tk * (size_t)OT + ot) * PACKED_W;
        \\    const auto merged = trellis_lane<N>(words, lane);
        \\
    ++ load_in2 ++
        \\    const float ins[8] = {in0, in1, in2, in3, in0, in1, in2, in3};
        \\    for (uint p = 0u; p < 4u; p++) {
        \\      const uint2 cw = uint2(trellis_lane_word(merged, trellis_lane_sh(N, p * 2u)), trellis_lane_word(merged, trellis_lane_sh(N, p * 2u + 1u))) & uint2(TRELLIS_WIN_MASK_N(N));
        \\      const float2 w = trellis_decode2(cw);
        \\      acc[p * 2u] = fma(ins[p * 2u], w.x, acc[p * 2u]);
        \\      acc[p * 2u + 1u] = fma(ins[p * 2u + 1u], w.y, acc[p * 2u + 1u]);
        \\    }
        \\  }
        \\}
        \\for (uint si = 0u; si < 8u; si++) {
        \\  partial[sg * 256u + pos[si]] = acc[si];
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (lid < 16u) {
        \\  float sum = 0.0f;
        \\  for (uint r = 0u; r < 16u; r++) {
        \\    const uint p = r * 16u + lid;
        \\    for (uint g = 0u; g < SGS; g++) {
        \\      sum += partial[g * 256u + p];
        \\    }
        \\  }
        \\  y[(size_t)slot * (size_t)(ODIM) + ot * TILE + lid] = half(trellis_out(sum));
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
    ;
}

pub const INDEXED_COOP_SOURCE: [:0]const u8 = indexedCoopBody("uint split = uint(threadgroup_position_in_grid.z);", false);

pub const INDEXED_PAIR_COOP_SOURCE: [:0]const u8 = COOP_PAIR_INPUTS ++ indexedCoopBody("uint split = 0u;", false);

/// Comptime generator for fused mid-activation + down GEMV (`DOWN_FUSED_SOURCE`).
/// When `clamp_policy` is non-null (e.g. `"SwigluClampPolicy"`), emits zero-overhead
/// `<Policy>::pre_enabled`/`post_enabled`/`post_limit`/`clamp_gate`/`clamp_up` hook calls
/// instead of post-hoc `replaceOnceAlloc` string surgery.
pub fn downFusedSource(comptime clamp_policy: ?[]const u8) [:0]const u8 {
    @setEvalBranchQuota(200000);
    const qual = if (clamp_policy != null) "float" else "const float";
    const pre_hook = if (clamp_policy) |pol|
        "  if (" ++ pol ++ "::pre_enabled()) {\n" ++
            "    g0 = " ++ pol ++ "::clamp_gate(g0, float(FC_I41)); g1 = " ++ pol ++ "::clamp_gate(g1, float(FC_I41));\n" ++
            "    g2 = " ++ pol ++ "::clamp_gate(g2, float(FC_I41)); g3 = " ++ pol ++ "::clamp_gate(g3, float(FC_I41));\n" ++
            "    u0 = " ++ pol ++ "::clamp_up(u0, float(FC_I41));\n" ++
            "    u1 = " ++ pol ++ "::clamp_up(u1, float(FC_I41));\n" ++
            "    u2 = " ++ pol ++ "::clamp_up(u2, float(FC_I41));\n" ++
            "    u3 = " ++ pol ++ "::clamp_up(u3, float(FC_I41));\n" ++
            "  }\n"
    else
        "";
    const post_hook = if (clamp_policy) |pol|
        "  if (" ++ pol ++ "::post_enabled()) {\n" ++
            "    const float plim = " ++ pol ++ "::post_limit();\n" ++
            "    silu0 = " ++ pol ++ "::clamp_gate(silu0, plim); silu1 = " ++ pol ++ "::clamp_gate(silu1, plim);\n" ++
            "    silu2 = " ++ pol ++ "::clamp_gate(silu2, plim); silu3 = " ++ pol ++ "::clamp_gate(silu3, plim);\n" ++
            "    u0 = " ++ pol ++ "::clamp_up(u0, plim);\n" ++
            "    u1 = " ++ pol ++ "::clamp_up(u1, plim);\n" ++
            "    u2 = " ++ pol ++ "::clamp_up(u2, plim);\n" ++
            "    u3 = " ++ pol ++ "::clamp_up(u3, plim);\n" ++
            "  }\n"
    else
        "";
    return
    \\#ifdef SUSHI_METALLIB
    \\constexpr uint OTPT_CAP = 2u;
    \\#else
    \\constexpr uint OTPT_CAP = uint(OTPT);
    \\#endif
    \\threadgroup float partial[4 * 16 * OTPT_CAP];
    \\threadgroup half prepared[uint(IDIM)];
    \\const uint ot = uint(threadgroup_position_in_grid.x) * uint(OTPT);
    \\uint slot = uint(threadgroup_position_in_grid.y);
    \\uint split = uint(threadgroup_position_in_grid.z);
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\uint lane = uint(thread_index_in_simdgroup);
    \\uint lid = uint(thread_index_in_threadgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_HW = N;
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\constexpr uint SGS = 4u;
    \\constexpr uint SPLITS = 1u;
    \\const uint eid = uint(slots[slot]);
    \\const float sc = 0.08838834764831845f;
    \\const uint nblocks = uint(IDIM) / 128u;
    \\for (uint block = sg; block < nblocks; block += SGS) {
    \\  const uint base = block * 128u;
    \\  const size_t sb = (size_t)eid * (size_t)(IDIM) + base;
    \\  float4 v = float4(0.0f, 0.0f, 0.0f, 0.0f);
    \\  for (uint sp = 0u; sp < uint(NSPLIT); sp++) {
    \\    const size_t xb = ((size_t)slot * uint(NSPLIT) + sp) * (size_t)(IDIM) + base;
    \\    v += float4(float(ig[xb + lane]), float(ig[xb + lane + 32u]), float(ig[xb + lane + 64u]), float(ig[xb + lane + 96u]));
    \\  }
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
    \\
    ++ "  " ++ qual ++ " g0 = (s0 + s2) * sc * float(svhg[sb + lane]);\n" ++
        "  " ++ qual ++ " g1 = (s1 + s3) * sc * float(svhg[sb + lane + 32u]);\n" ++
        "  " ++ qual ++ " g2 = (s0 - s2) * sc * float(svhg[sb + lane + 64u]);\n" ++
        "  " ++ qual ++ " g3 = (s1 - s3) * sc * float(svhg[sb + lane + 96u]);\n" ++
        \\  v = float4(0.0f, 0.0f, 0.0f, 0.0f);
        \\  for (uint sp = 0u; sp < uint(NSPLIT); sp++) {
        \\    const size_t xbu = ((size_t)slot * uint(NSPLIT) + sp) * (size_t)(IDIM) + base;
        \\    v += float4(float(iu[xbu + lane]), float(iu[xbu + lane + 32u]), float(iu[xbu + lane + 64u]), float(iu[xbu + lane + 96u]));
        \\  }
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
        \\
    ++ "  " ++ qual ++ " u0 = (s0 + s2) * sc * float(svhu[sb + lane]);\n" ++
        "  " ++ qual ++ " u1 = (s1 + s3) * sc * float(svhu[sb + lane + 32u]);\n" ++
        "  " ++ qual ++ " u2 = (s0 - s2) * sc * float(svhu[sb + lane + 64u]);\n" ++
        "  " ++ qual ++ " u3 = (s1 - s3) * sc * float(svhu[sb + lane + 96u]);\n" ++
        pre_hook ++
        \\  const float ysig0 = 1 / (1 + exp(abs(g0)));
        \\  const float ysig1 = 1 / (1 + exp(abs(g1)));
        \\  const float ysig2 = 1 / (1 + exp(abs(g2)));
        \\  const float ysig3 = 1 / (1 + exp(abs(g3)));
        \\  const float sig0 = (g0 < 0) ? ysig0 : 1 - ysig0;
        \\  const float sig1 = (g1 < 0) ? ysig1 : 1 - ysig1;
        \\  const float sig2 = (g2 < 0) ? ysig2 : 1 - ysig2;
        \\  const float sig3 = (g3 < 0) ? ysig3 : 1 - ysig3;
        \\
    ++ "  " ++ qual ++ " silu0 = g0 * sig0;\n" ++
        "  " ++ qual ++ " silu1 = g1 * sig1;\n" ++
        "  " ++ qual ++ " silu2 = g2 * sig2;\n" ++
        "  " ++ qual ++ " silu3 = g3 * sig3;\n" ++
        post_hook ++
        \\  const float h0 = silu0 * u0;
        \\  const float h1 = silu1 * u1;
        \\  const float h2 = silu2 * u2;
        \\  const float h3 = silu3 * u3;
        \\  v = float4(h0 * float(suhd[sb + lane]), h1 * float(suhd[sb + lane + 32u]), h2 * float(suhd[sb + lane + 64u]), h3 * float(suhd[sb + lane + 96u]));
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
        \\  prepared[base + lane] = half((s0 + s2) * sc);
        \\  prepared[base + lane + 32u] = half((s1 + s3) * sc);
        \\  prepared[base + lane + 64u] = half((s0 - s2) * sc);
        \\  prepared[base + lane + 96u] = half((s1 - s3) * sc);
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\const uint tiles_per_split = (IT + SPLITS - 1u) / SPLITS;
        \\const uint tk0 = split * tiles_per_split;
        \\const uint tk1 = min(tk0 + tiles_per_split, IT);
        \\const uint prow = (lane & 3u) * 2u;
        \\const uint pcol = lane >> 2u;
        \\const uint row0 = prow;
        \\const uint row1 = prow + 1u;
        \\const uint row2 = prow + 8u;
        \\const uint row3 = prow + 9u;
        \\float acc[OTPT_CAP][4] = {};
        \\const device uint* trellis_e = (const device uint*)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW);
        \\if (FUNNEL) {
        \\  // Both k-tiles' words load before either decodes; a k range is whole H128
        \\  // blocks (8 tiles), so the second k-tile of an iteration is always in range.
        \\  const device uint *wp = trellis_e + ((size_t)(tk0 + sg) * (size_t)OT + ot) * PACKED_W;
        \\  const threadgroup half *pp = prepared + (tk0 + sg) * TILE;
        \\  constexpr uint sh[8] = {trellis_lane_sh(N, 0u), trellis_lane_sh(N, 1u), trellis_lane_sh(N, 2u), trellis_lane_sh(N, 3u), trellis_lane_sh(N, 4u), trellis_lane_sh(N, 5u), trellis_lane_sh(N, 6u), trellis_lane_sh(N, 7u)};
        \\  for (uint tk = tk0 + sg; tk < tk1; tk += 2u * SGS) {
        \\    trellis_lane_bits<N> merged[2][OTPT_CAP];
        \\    #pragma clang loop unroll(full)
        \\    for (uint u = 0u; u < 2u; u++) {
        \\      #pragma clang loop unroll(full)
        \\      for (uint o = 0u; o < OTPT_CAP; o++) {
        \\        if (o >= uint(OTPT)) break;
        \\        const device uint *words = wp + u * SGS * OT * PACKED_W + o * PACKED_W;
        \\        merged[u][o] = trellis_lane<N>(words, lane);
        \\      }
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (uint u = 0u; u < 2u; u++) {
        \\      const float in0 = float(pp[u * SGS * TILE + row0]);
        \\      const float in1 = float(pp[u * SGS * TILE + row1]);
        \\      const float in2 = float(pp[u * SGS * TILE + row2]);
        \\      const float in3 = float(pp[u * SGS * TILE + row3]);
        \\      const float4 ins = float4(in0, in1, in2, in3);
        \\      #pragma clang loop unroll(full)
        \\      for (uint o = 0u; o < OTPT_CAP; o++) {
        \\        if (o >= uint(OTPT)) break;
        \\        #pragma clang loop unroll(full)
        \\        for (uint p = 0u; p < 4u; p++) {
        \\          const uint2 cw = uint2(trellis_lane_word(merged[u][o], sh[p * 2u]), trellis_lane_word(merged[u][o], sh[p * 2u + 1u])) & uint2(TRELLIS_WIN_MASK_N(N));
        \\          const float2 w = trellis_decode2(cw);
        \\          const uint ai = p & 2u;
        \\          const float2 x = (p & 1u) == 0u ? ins.xy : ins.zw;
        \\          const float2 sum = fma(x, w, float2(acc[o][ai], acc[o][ai + 1u]));
        \\          acc[o][ai] = sum.x;
        \\          acc[o][ai + 1u] = sum.y;
        \\        }
        \\      }
        \\    }
        \\    wp += 2u * SGS * OT * PACKED_W;
        \\    pp += 2u * SGS * TILE;
        \\  }
        \\} else {
        \\  uint w0[4];
        \\  uint w1[4];
        \\  uint shv[4];
        \\  uint frv[4];
        \\  for (uint p = 0u; p < 4u; p++) {
        \\    const trellis_win wv = trellis_pair_window(lane * 8u + p * 2u, N);
        \\    w0[p] = wv.i0;
        \\    w1[p] = wv.i1;
        \\    shv[p] = wv.sh;
        \\    frv[p] = wv.fresh;
        \\  }
        \\  for (uint tk = tk0 + sg; tk < tk1; tk += SGS) {
        \\    const device uint* words = trellis_e + ((size_t)tk * (size_t)OT + ot) * PACKED_W;
        \\    const float in0 = float(prepared[tk * TILE + row0]);
        \\    const float in1 = float(prepared[tk * TILE + row1]);
        \\    const float in2 = float(prepared[tk * TILE + row2]);
        \\    const float in3 = float(prepared[tk * TILE + row3]);
        \\    const float ins[8] = {in0, in1, in2, in3, in0, in1, in2, in3};
        \\    for (uint p = 0u; p < 4u; p++) {
        \\      const ulong merged = ((ulong)words[w0[p]] << 32) | (ulong)words[w1[p]];
        \\      const uint funnel = uint(merged >> shv[p]);
        \\      const uint2 cw = uint2((funnel >> frv[p]) & TRELLIS_WIN_MASK_N(N), funnel & TRELLIS_WIN_MASK_N(N));
        \\      const float2 w = trellis_decode2(cw);
        \\      const uint ai = p & 2u;
        \\      acc[0][ai] = fma(ins[p * 2u], w.x, acc[0][ai]);
        \\      acc[0][ai + 1u] = fma(ins[p * 2u + 1u], w.y, acc[0][ai + 1u]);
        \\    }
        \\  }
        \\}
        \\
    ++ fastEpilogueSingle(true, true, "*(device half4 *)(y + (size_t)slot * (size_t)(ODIM) + (ot + o) * TILE + q * 4u) = half4(trellis_out(sum.x), trellis_out(sum.y), trellis_out(sum.z), trellis_out(sum.w));") ++
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
    ;
}

pub const DOWN_FUSED_SOURCE: [:0]const u8 = downFusedSource(null);

/// Comptime configuration for `pairGemvSource`: selects single-projection `pair_split`,
/// custom `prepared` threadgroup storage, and zero-overhead `static inline` Core+Hook policy.
pub const PairGemvConfig = struct {
    split_proj: bool = false,
    prep_policy: ?[]const u8 = null,
    prep_decl: ?[]const u8 = null,
};

/// Comptime generator for fused suh+H128 pair GEMV (`PAIR_GEMV_SOURCE` and Core+Hook variants).
pub fn pairGemvSource(comptime cfg: PairGemvConfig) [:0]const u8 {
    @setEvalBranchQuota(200000);
    const prep_decl = if (cfg.prep_decl) |decl|
        decl ++ "\n"
    else
        "threadgroup half prepared[2u * KSPAN];\n";
    const pj_loop = if (cfg.split_proj)
        "    {\nconst uint pj = proj;\n"
    else
        "    for (uint pj = 0u; pj < 2u; pj++) {\n";
    const store_block = if (cfg.prep_policy) |pol|
        "      " ++ pol ++ "::store_block(prepared, pj, KSPAN, b, lane, s0, s1, s2, s3, psc);\n"
    else
        \\      const uint pw = pj * KSPAN + b * 128u;
        \\      prepared[pw + lane] = half((s0 + s2) * psc);
        \\      prepared[pw + lane + 32u] = half((s1 + s3) * psc);
        \\      prepared[pw + lane + 64u] = half((s0 - s2) * psc);
        \\      prepared[pw + lane + 96u] = half((s1 - s3) * psc);
        \\
    ;
    const xb_decl = if (cfg.split_proj)
        "  const uint xb = 0u;\n"
    else
        "  const uint xb = proj * KSPAN;\n";
    const funnel_load = if (cfg.prep_policy) |pol|
        "        const float4 in4 = float4(" ++ pol ++ "::load_tile(pp + u * SGS * TILE, lane & 3u, row0, row1, row2, row3));\n" ++
            "        const float in0 = in4.x;\n" ++
            "        const float in1 = in4.y;\n" ++
            "        const float in2 = in4.z;\n" ++
            "        const float in3 = in4.w;\n" ++
            "        const float4 ins = float4(in0, in1, in2, in3);\n"
    else
        \\        const float in0 = float(pp[u * SGS * TILE + row0]);
        \\        const float in1 = float(pp[u * SGS * TILE + row1]);
        \\        const float in2 = float(pp[u * SGS * TILE + row2]);
        \\        const float in3 = float(pp[u * SGS * TILE + row3]);
        \\        const float4 ins = float4(in0, in1, in2, in3);
        \\
    ;
    const scalar_load = if (cfg.prep_policy) |pol|
        "      const float4 in4 = float4(" ++ pol ++ "::load_tile(prepared + xb + (tk - tk0) * TILE, lane & 3u, row0, row1, row2, row3));\n" ++
            "      const float in0 = in4.x;\n" ++
            "      const float in1 = in4.y;\n" ++
            "      const float in2 = in4.z;\n" ++
            "      const float in3 = in4.w;\n" ++
            "      const float ins[8] = {in0, in1, in2, in3, in0, in1, in2, in3};\n"
    else
        \\      const float in0 = float(prepared[xb + (tk - tk0) * TILE + row0]);
        \\      const float in1 = float(prepared[xb + (tk - tk0) * TILE + row1]);
        \\      const float in2 = float(prepared[xb + (tk - tk0) * TILE + row2]);
        \\      const float in3 = float(prepared[xb + (tk - tk0) * TILE + row3]);
        \\      const float ins[8] = {in0, in1, in2, in3, in0, in1, in2, in3};
        \\
    ;
    return
    \\#ifdef SUSHI_METALLIB
    \\constexpr uint OTPT_CAP = 2u;
    \\#else
    \\constexpr uint OTPT_CAP = uint(OTPT);
    \\#endif
    \\threadgroup float partial[4 * 16 * OTPT_CAP];
    \\const uint ot = uint(threadgroup_position_in_grid.x) * uint(OTPT);
    \\uint slot = uint(threadgroup_position_in_grid.y);
    \\uint split = uint(threadgroup_position_in_grid.z);
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\uint lane = uint(thread_index_in_simdgroup);
    \\uint lid = uint(thread_index_in_threadgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_HW = N;
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\constexpr uint SGS = 4u;
    \\const uint tiles_per_split = (IT + uint(NSPLIT) - 1u) / uint(NSPLIT);
    \\const uint tk0 = split * tiles_per_split;
    \\const uint tk1 = min(tk0 + tiles_per_split, IT);
    \\const uint eid = uint(slots[slot]);
    \\constexpr uint KSPAN = uint(IDIM) / uint(NSPLIT);
    \\
    ++ prep_decl ++
        \\{
        \\  const uint xrow = slot / uint(TOPK);
        \\  const float psc = 0.08838834764831845f;
        \\  for (uint b = sg; b < KSPAN / 128u; b += SGS) {
        \\    const uint pbase = tk0 * TILE + b * 128u;
        \\    const size_t xr = (size_t)xrow * (size_t)(IDIM) + pbase;
        \\    const size_t sr = (size_t)eid * (size_t)(IDIM) + pbase;
        \\    const float x0 = float(x[xr + lane]);
        \\    const float x1 = float(x[xr + lane + 32u]);
        \\    const float x2 = float(x[xr + lane + 64u]);
        \\    const float x3 = float(x[xr + lane + 96u]);
        \\
    ++ pj_loop ++
        \\      const device half *suh = (pj == 0u) ? suhg : suhu;
        \\      float4 v = float4(
        \\        x0 * float(suh[sr + lane]),
        \\        x1 * float(suh[sr + lane + 32u]),
        \\        x2 * float(suh[sr + lane + 64u]),
        \\        x3 * float(suh[sr + lane + 96u]));
        \\      for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
        \\        const float p0 = simd_shuffle_xor(v.x, bit);
        \\        const float p1 = simd_shuffle_xor(v.y, bit);
        \\        const float p2 = simd_shuffle_xor(v.z, bit);
        \\        const float p3 = simd_shuffle_xor(v.w, bit);
        \\        const bool lower = (lane & bit) == 0u;
        \\        v.x = lower ? v.x + p0 : p0 - v.x;
        \\        v.y = lower ? v.y + p1 : p1 - v.y;
        \\        v.z = lower ? v.z + p2 : p2 - v.z;
        \\        v.w = lower ? v.w + p3 : p3 - v.w;
        \\      }
        \\      const float s0 = v.x + v.y;
        \\      const float s1 = v.x - v.y;
        \\      const float s2 = v.z + v.w;
        \\      const float s3 = v.z - v.w;
        \\
    ++ store_block ++
        \\    }
        \\  }
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\const uint prow = (lane & 3u) * 2u;
        \\const uint pcol = lane >> 2u;
        \\const uint row0 = prow;
        \\const uint row1 = prow + 1u;
        \\const uint row2 = prow + 8u;
        \\const uint row3 = prow + 9u;
        \\for (uint proj = 0u; proj < 2u; proj++) {
        \\
    ++ xb_decl ++
        \\  const device ushort *trellis = (proj == 0u) ? tg : tu;
        \\  device float *y = (proj == 0u) ? yg : yu;
        \\  float acc[OTPT_CAP][4] = {};
        \\  const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW);
        \\  if (FUNNEL) {
        \\    // Both k-tiles' words load before either decodes; a k range is whole H128
        \\    // blocks (8 tiles), so the second k-tile of an iteration is always in range.
        \\    const device uint *wp = trellis_e + ((size_t)(tk0 + sg) * (size_t)OT + ot) * PACKED_W;
        \\    const threadgroup half *pp = prepared + xb + sg * TILE;
        \\    constexpr uint sh[8] = {trellis_lane_sh(N, 0u), trellis_lane_sh(N, 1u), trellis_lane_sh(N, 2u), trellis_lane_sh(N, 3u), trellis_lane_sh(N, 4u), trellis_lane_sh(N, 5u), trellis_lane_sh(N, 6u), trellis_lane_sh(N, 7u)};
        \\    for (uint tk = tk0 + sg; tk < tk1; tk += 2u * SGS) {
        \\      trellis_lane_bits<N> merged[2][OTPT_CAP];
        \\      #pragma clang loop unroll(full)
        \\      for (uint u = 0u; u < 2u; u++) {
        \\        #pragma clang loop unroll(full)
        \\        for (uint o = 0u; o < OTPT_CAP; o++) {
        \\          if (o >= uint(OTPT)) break;
        \\          const device uint *words = wp + u * SGS * OT * PACKED_W + o * PACKED_W;
        \\          merged[u][o] = trellis_lane<N>(words, lane);
        \\        }
        \\      }
        \\      #pragma clang loop unroll(full)
        \\      for (uint u = 0u; u < 2u; u++) {
        \\
    ++ funnel_load ++
        \\        #pragma clang loop unroll(full)
        \\        for (uint o = 0u; o < OTPT_CAP; o++) {
        \\          if (o >= uint(OTPT)) break;
        \\          #pragma clang loop unroll(full)
        \\          for (uint p = 0u; p < 4u; p++) {
        \\            const uint2 cw = uint2(trellis_lane_word(merged[u][o], sh[p * 2u]), trellis_lane_word(merged[u][o], sh[p * 2u + 1u])) & uint2(TRELLIS_WIN_MASK_N(N));
        \\            const float2 w = trellis_decode2(cw);
        \\            const uint ai = p & 2u;
        \\            const float2 x = (p & 1u) == 0u ? ins.xy : ins.zw;
        \\            const float2 sum = fma(x, w, float2(acc[o][ai], acc[o][ai + 1u]));
        \\            acc[o][ai] = sum.x;
        \\            acc[o][ai + 1u] = sum.y;
        \\          }
        \\        }
        \\      }
        \\      wp += 2u * SGS * OT * PACKED_W;
        \\      pp += 2u * SGS * TILE;
        \\    }
        \\  } else {
        \\    uint w0[4];
        \\    uint w1[4];
        \\    uint shv[4];
        \\    uint frv[4];
        \\    for (uint p = 0u; p < 4u; p++) {
        \\      const trellis_win wv = trellis_pair_window(lane * 8u + p * 2u, N);
        \\      w0[p] = wv.i0;
        \\      w1[p] = wv.i1;
        \\      shv[p] = wv.sh;
        \\      frv[p] = wv.fresh;
        \\    }
        \\    for (uint tk = tk0 + sg; tk < tk1; tk += SGS) {
        \\      const device uint *words = trellis_e + ((size_t)tk * (size_t)OT + ot) * PACKED_W;
        \\
    ++ scalar_load ++
        \\      for (uint p = 0u; p < 4u; p++) {
        \\        const ulong merged = ((ulong)words[w0[p]] << 32) | (ulong)words[w1[p]];
        \\        const uint funnel = uint(merged >> shv[p]);
        \\        const uint2 cw = uint2((funnel >> frv[p]) & TRELLIS_WIN_MASK_N(N), funnel & TRELLIS_WIN_MASK_N(N));
        \\        const float2 w = trellis_decode2(cw);
        \\        const uint ai = p & 2u;
        \\        acc[0][ai] = fma(ins[p * 2u], w.x, acc[0][ai]);
        \\        acc[0][ai + 1u] = fma(ins[p * 2u + 1u], w.y, acc[0][ai + 1u]);
        \\      }
        \\    }
        \\  }
        \\
    ++ fastEpilogueSingle(true, true, "*(device float4 *)(y + (size_t)(slot * uint(NSPLIT) + split) * (size_t)(ODIM) + (ot + o) * TILE + q * 4u) = float4(trellis_out(sum.x), trellis_out(sum.y), trellis_out(sum.z), trellis_out(sum.w));") ++
        \\  if (proj == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        \\}
    ;
}

/// The suh scale + H128 Hadamard that feeds this GEMV is applied here, over the
/// k range this threadgroup owns, rather than in a dispatch of its own: the tile
/// loop then reads its operands from threadgroup memory instead of device.
pub const PAIR_GEMV_SOURCE: [:0]const u8 = pairGemvSource(.{});

/// Comptime generator for decode-mid kernels (`DECODE_MID_LINEAR_SOURCE`, `DECODE_MID_SOURCE`,
/// and Core+Hook clamped variants).
pub fn decodeMidSource(comptime lane_order: bool, comptime clamp_policy: ?[]const u8) [:0]const u8 {
    @setEvalBranchQuota(200000);
    const down_src = downFusedSource(clamp_policy);
    const start = std.mem.indexOf(u8, down_src, "const float sc =").?;
    const end = start + std.mem.indexOf(u8, down_src[start..], "threadgroup_barrier(mem_flags::mem_threadgroup);").?;
    const head =
        \\const uint slot = uint(threadgroup_position_in_grid.y);
        \\const uint sg = uint(threadgroup_position_in_grid.x);
        \\const uint lane = uint(thread_index_in_simdgroup);
        \\const uint eid = uint(slots[slot]);
        \\if (eid >= uint(svhg_shape[0])) return;
        \\constexpr uint SGS = uint(IDIM) / 128u;
    ;
    const linear: [:0]const u8 = head ++ "\n" ++ src_f16.metalReplaceAll(down_src[start..end], "prepared[base", "prepared[(size_t)slot * uint(IDIM) + base");
    if (!lane_order) return linear;
    return src_f16.metalReplaceFound(linear, "base + lane", "base + " ++ src_f16.LANE_ORDER_SLOT);
}

pub const DECODE_MID_LINEAR_SOURCE: [:0]const u8 = decodeMidSource(false, null);

/// `DECODE_MID_LINEAR_SOURCE` writing each 128-block in lane order so `DOWN_PREPARED_SOURCE` and
/// `downGroupedSource` read one device `half4` per lane and k-tile instead of four strided halves.
pub const DECODE_MID_SOURCE: [:0]const u8 = decodeMidSource(true, null);

const NSG_SGS_OLD = "constexpr uint SGS = 4u;";
const NSG_SGS_NEW = "#ifdef SUSHI_METALLIB\nconst uint SGS = uint(NSG);\n#else\nconstexpr uint SGS = uint(NSG);\n#endif";
const NSG_CAP = "#ifdef SUSHI_METALLIB\nconstexpr uint SGS_CAP = 16u;\n#else\nconstexpr uint SGS_CAP = uint(NSG);\n#endif\n";
const NSG_G2_OLD = "alignas(16) threadgroup float partial[4 * 16 * OTPT_CAP * uint(GROUP)];";
const NSG_G2_NEW = NSG_CAP ++ "alignas(16) threadgroup float partial[SGS_CAP * 16u * OTPT_CAP * uint(GROUP)];";
const NSG_G0_OLD = "threadgroup float partial[4 * 16 * OTPT_CAP];";
const NSG_G0_NEW = NSG_CAP ++ "alignas(16) threadgroup float partial[SGS_CAP * 16u * OTPT_CAP];";

fn u32Lit(comptime n: u32) []const u8 {
    return switch (n) {
        0 => "0",
        1 => "1",
        2 => "2",
        3 => "3",
        4 => "4",
        6 => "6",
        8 => "8",
        12 => "12",
        16 => "16",
        else => std.fmt.comptimePrint("{d}", .{n}),
    };
}

/// Runtime allocator version of `NSG` rewriting for `rate_groups_kernels.zig` and `metallib_trellis_rg.zig`.
/// Rewrites a prepared decode GEMV source (`SGS = 4u`) to take `NSG` in `{4, 6, 8, 16}` as a
/// template int / function constant while keeping `partial` 16B-aligned and sized to `SGS_CAP`.
pub fn withNsgAlloc(alloc: std.mem.Allocator, body: []const u8) ![:0]u8 {
    const at_s = std.mem.indexOf(u8, body, NSG_SGS_OLD) orelse return error.NsgSourceAnchor;
    if (std.mem.indexOfPos(u8, body, at_s + NSG_SGS_OLD.len, NSG_SGS_OLD) != null) return error.NsgSourceAnchor;
    const s0 = try std.mem.concat(alloc, u8, &.{ body[0..at_s], NSG_SGS_NEW, body[at_s + NSG_SGS_OLD.len ..] });
    defer alloc.free(s0);
    const is_g2 = std.mem.indexOf(u8, s0, NSG_G2_OLD) != null;
    const old_p, const new_p = if (is_g2) .{ NSG_G2_OLD, NSG_G2_NEW } else .{ NSG_G0_OLD, NSG_G0_NEW };
    const at_p = std.mem.indexOf(u8, s0, old_p) orelse return error.NsgSourceAnchor;
    if (std.mem.indexOfPos(u8, s0, at_p + old_p.len, old_p) != null) return error.NsgSourceAnchor;
    return std.mem.concatWithSentinel(alloc, u8, &.{ s0[0..at_p], new_p, s0[at_p + old_p.len ..] }, 0);
}

fn unrollO(comptime body: []const u8) []const u8 {
    return "\n#pragma clang loop unroll(full)\nfor (uint o = 0u; o < OTPT_CAP; o++) {\n  if (o >= uint(OTPT)) break;\n" ++ body ++ "}\n";
}

fn unrollJ(comptime M: u32, comptime body: []const u8) []const u8 {
    return "\n#pragma clang loop unroll(full)\nfor (uint j = 0u; j < " ++ u32Lit(M) ++ "u; j++) " ++ body ++ "\n";
}

fn pxInit(comptime is_pair: bool, comptime M: u32, comptime tk_expr: []const u8) []const u8 {
    comptime {
        var out: []const u8 = "const device half *px[" ++ u32Lit(M) ++ "u];\n";
        for (0..M) |j| {
            const js = u32Lit(@intCast(j));
            out = out ++ (if (is_pair)
                "px[" ++ js ++ "u] = prep + ((size_t)members[" ++ js ++ "u] * 2u + (size_t)proj) * uint(IDIM) + " ++ tk_expr ++ " * TILE + (lane & 3u) * 4u;\n"
            else
                "px[" ++ js ++ "u] = middle + (size_t)members[" ++ js ++ "u] * uint(IDIM) + " ++ tk_expr ++ " * TILE + (lane & 3u) * 4u;\n");
        }
        return out;
    }
}

/// Unrolled left-to-right `float4` sum over `SGS` simdgroup planes (`4` or `{4, 6, 8, 16}`), exact 0-ULP order.
fn sgSumFloat4(comptime fixed4: bool) []const u8 {
    comptime {
        const range = struct {
            fn f(comptime lo: []const u8, comptime hi: []const u8, comptime unroll: bool) []const u8 {
                return (if (unroll) "  #pragma clang loop unroll(full)\n" else "") ++
                    "  for (uint g = " ++ lo ++ "; g < " ++ hi ++ "; g++) { const threadgroup float *pg = p + g * PLANE; sum += float4(pg[0], pg[1], pg[2], pg[3]); }\n";
            }
        }.f;
        if (fixed4) return "  float4 sum = float4(0.0f);\n" ++ range("0u", "4u", true);
        return "  float4 sum = float4(0.0f);\n  if (SGS == 4u || SGS == 6u || SGS == 8u || SGS == 16u) {\n" ++
            range("0u", "4u", true) ++
            "    if (SGS >= 6u) {\n" ++ range("4u", "6u", true) ++ "    }\n" ++
            "    if (SGS >= 8u) {\n" ++ range("6u", "8u", true) ++ "    }\n" ++
            "    if (SGS == 16u) {\n" ++ range("8u", "16u", true) ++ "    }\n" ++
            "  } else {\n" ++ range("0u", "SGS", false) ++ "  }\n";
    }
}

fn partialWritePair(comptime idx: []const u8, comptime vx: []const u8, comptime vy: []const u8) []const u8 {
    return "  float2 v = float2(" ++ vx ++ ", " ++ vy ++ ");\n  v += simd_shuffle_xor(v, 1u);\n  v += simd_shuffle_xor(v, 2u);\n" ++
        "  if ((lane & 3u) == 0u) { partial[sg * PLANE + (" ++ idx ++ ") * 16u + pcol] = v.x; partial[sg * PLANE + (" ++ idx ++ ") * 16u + pcol + 8u] = v.y; }\n";
}

/// Bank-conflict-free (`1w`, `PLANE` stride) single-slot `float2` XOR + `float4` SG sum + coalesced store.
fn fastEpilogueSingle(comptime decl_plane: bool, comptime fixed4: bool, comptime store: []const u8) []const u8 {
    return comptime (if (decl_plane) "constexpr uint PLANE = 16u * OTPT_CAP;\n" else "") ++
        unrollO(partialWritePair("o", "acc[o][0] + acc[o][1]", "acc[o][2] + acc[o][3]")) ++
        "threadgroup_barrier(mem_flags::mem_threadgroup);\n" ++
        "if (sg == 0u && lane < 4u * uint(OTPT)) {\n  const uint o = lane >> 2u, q = lane & 3u;\n  const threadgroup float *p = partial + o * 16u + q * 4u;\n" ++
        sgSumFloat4(fixed4) ++ "  " ++ store ++ "\n}\n";
}

/// Bank-conflict-free (`1w`, `PLANE` stride) `M`-member `g ∈ {2, 4}` epilogue across up to `4 * M * OTPT <= 32` lanes.
fn fastEpilogueMultiReduce(comptime M: u32, comptime store: []const u8) []const u8 {
    comptime {
        const mj = switch (M) {
            2 => "(j == 0u) ? members[0] : members[1]",
            3 => "(j == 0u) ? members[0] : (j == 1u) ? members[1] : members[2]",
            4 => "(j == 0u) ? members[0] : (j == 1u) ? members[1] : (j == 2u) ? members[2] : members[3]",
            else => unreachable,
        };
        return "threadgroup_barrier(mem_flags::mem_threadgroup);\nif (sg == 0u && lane < (4u * " ++ u32Lit(M) ++ "u) * uint(OTPT)) {\n" ++
            "  const uint to = lane >> 2u, j = to / uint(OTPT), o = to % uint(OTPT), q = lane & 3u, mj = " ++ mj ++ ";\n" ++
            "  const threadgroup float *p = partial + to * 16u + q * 4u;\n" ++ sgSumFloat4(false) ++ "  " ++ store ++ "\n}\n";
    }
}

fn p1MacStep(comptime M: u32, comptime block2: bool, comptime pi: bool, comptime raw_o: []const u8, comptime xf_src: []const u8) []const u8 {
    comptime {
        if (M == 1) {
            const mac = if (pi) "trellis_p1_pi_mac8<N>" else "trellis_p1_stream_mac8<N>";
            return "{\n  const float4 xf = float4(" ++ xf_src ++ ");" ++
                unrollO("  " ++ mac ++ "(trellis_p1_decode4<N>(" ++ raw_o ++ ", lane), xf, lo[o], hi[o]);\n") ++ "}\n";
        }
        var body: []const u8 = "  const uint4 c16 = trellis_p1_decode4<N>(" ++ raw_o ++ ", lane);\n";
        for (.{
            .{ "x", "lo", "x", "y", "xy" },
            .{ "y", "lo", "z", "w", "zw" },
            .{ "z", "hi", "x", "y", "xy" },
            .{ "w", "hi", "z", "w", "zw" },
        }) |q| {
            const acc = q[1] ++ "[j][o]";
            const upd = if (block2)
                acc ++ " = fma(float(hx[j]." ++ q[3] ++ "), w.y, fma(float(hx[j]." ++ q[2] ++ "), w.x, " ++ acc ++ "));"
            else
                acc ++ " = fma(float2(hx[j]." ++ q[4] ++ "), w, " ++ acc ++ ");";
            body = body ++ "  { const float2 w = trellis_decode2(uint2(0u, c16." ++ q[0] ++ ")); " ++ unrollJ(M, upd) ++ " }\n";
        }
        return unrollO(body);
    }
}

/// Grand Champion PAIR1 4-group prepared loop for `M ∈ {1, 2}` (2-tile unroll + tail) and `M ∈ {3, 4}` (split-tile).
fn p1PreparedArm(comptime is_pair: bool, comptime M: u32, comptime block2: bool, comptime pi: bool, comptime tk_base: []const u8, comptime tk_end: []const u8) []const u8 {
    comptime {
        const ty = if (if (M == 1) pi else !block2) "float2" else "float";
        const ms = u32Lit(M);
        if (M >= 3) {
            const tk_start = tk_base ++ " + sg";
            const mac_w4 = if (block2)
                "lo[j] = fma(xf.w, w[1].y, fma(xf.z, w[1].x, fma(xf.y, w[0].y, fma(xf.x, w[0].x, lo[j]))));\n" ++
                    "hi[j] = fma(xf.w, w[3].y, fma(xf.z, w[3].x, fma(xf.y, w[2].y, fma(xf.x, w[2].x, hi[j]))));"
            else
                "lo[j] = fma(xf.zw, w[1], fma(xf.xy, w[0], lo[j]));\nhi[j] = fma(xf.zw, w[3], fma(xf.xy, w[2], hi[j]));";
            const vx = if (block2) "lo[j]" else "lo[j].x + lo[j].y";
            const vy = if (block2) "hi[j]" else "hi[j].x + hi[j].y";
            return "#pragma clang loop unroll(disable)\nfor (uint tile = 0u; tile < uint(OTPT); tile++) {\n  const device uint *wpt = wp + tile * PACKED_W;\n  " ++
                pxInit(is_pair, M, if (is_pair) "(tk0 + sg)" else "sg") ++ "  " ++ ty ++ " lo[" ++ ms ++ "u] = {}, hi[" ++ ms ++ "u] = {};\n" ++
                "  #pragma clang loop unroll(disable)\n  for (uint tk = " ++ tk_start ++ "; tk < " ++ tk_end ++ "; tk += SGS) {\n" ++
                "    float2 w[4];\n    trellis_p1_decode_w4<N>(trellis_p1_decode4<N>(trellis_p1_load<N>(wpt, lane), lane), w);\n" ++
                "    " ++ unrollJ(M, "{ const float4 xf = float4(*((const device half4 *)px[j])); " ++ mac_w4 ++ " }") ++
                "    if (tk + SGS < " ++ tk_end ++ ") { wpt += SGS * kstep_w; " ++ unrollJ(M, "px[j] += SGS * TILE;") ++ " }\n  }\n  " ++
                unrollJ(M, "{\n" ++ partialWritePair("j * uint(OTPT) + tile", vx, vy) ++ "}") ++ "}\n";
        }
        const tk_init = if (block2) tk_base ++ " + 2u * sg" else tk_base ++ " + sg";
        const tk_cond = if (block2) "tk + 1u < " ++ tk_end else "tk + SGS < " ++ tk_end;
        const w_step = if (block2) "u * kstep_w" else "u * SGS * kstep_w";
        const x1_off = if (block2) "TILE" else "SGS * TILE";
        const decls = if (M == 1)
            ty ++ " lo[OTPT_CAP] = {}, hi[OTPT_CAP] = {};\n"
        else
            pxInit(is_pair, M, if (is_pair) "(tk0 + tk_off)" else "tk_off") ++
                ty ++ " lo[" ++ ms ++ "u][OTPT_CAP] = {}, hi[" ++ ms ++ "u][OTPT_CAP] = {};\n";
        const main_decode = if (M == 1)
            "const half4 x0 = *((const device half4 *)pp), x1 = *((const device half4 *)(pp + " ++ x1_off ++ "));\n" ++
                p1MacStep(1, block2, pi, "raw[0][o]", "x0") ++ p1MacStep(1, block2, pi, "raw[1][o]", "x1")
        else
            "#pragma clang loop unroll(full)\nfor (uint u = 0u; u < 2u; u++) {\n" ++
                "  half4 hx[" ++ ms ++ "u];\n" ++
                unrollJ(M, "hx[j] = *((const device half4 *)(px[j] + u * " ++ x1_off ++ "));") ++
                p1MacStep(M, block2, pi, "raw[u][o]", "") ++ "}\n";
        const tail_decode = if (M == 1)
            p1MacStep(1, block2, pi, "raw0[o]", "*((const device half4 *)pp)")
        else
            "  half4 hx[" ++ ms ++ "u];\n" ++
                unrollJ(M, "hx[j] = *((const device half4 *)px[j]);") ++
                p1MacStep(M, block2, pi, "raw0[o]", "");
        const adv = if (M == 1) "wp += 2u * SGS * kstep_w; pp += 2u * SGS * TILE;" else "wp += 2u * SGS * kstep_w; " ++ unrollJ(M, "px[j] += 2u * SGS * TILE;");
        const finish = if (M == 1)
            unrollO(if (pi)
                "  acc[o][0] = lo[o].x; acc[o][1] = lo[o].y; acc[o][2] = hi[o].x; acc[o][3] = hi[o].y;\n"
            else
                "  acc[o][0] = lo[o]; acc[o][1] = 0.0f; acc[o][2] = hi[o]; acc[o][3] = 0.0f;\n")
        else
            unrollJ(M, "{\n" ++ unrollO(partialWritePair("j * uint(OTPT) + o", if (block2) "lo[j][o]" else "lo[j][o].x + lo[j][o].y", if (block2) "hi[j][o]" else "hi[j][o].x + hi[j][o].y")) ++ "}");
        return decls ++ "uint tk = " ++ tk_init ++ ";\n#pragma clang loop unroll(disable)\nfor (; " ++ tk_cond ++ "; tk += 2u * SGS) {\n" ++
            "  uint2 raw[2][OTPT_CAP];\n  #pragma clang loop unroll(full)\n  for (uint u = 0u; u < 2u; u++) {\n" ++
            unrollO("    raw[u][o] = trellis_p1_load<N>(wp + " ++ w_step ++ " + o * PACKED_W, lane);\n") ++ "  }\n" ++
            main_decode ++ "  if (tk + 2u * SGS < " ++ tk_end ++ ") { " ++ adv ++ " }\n}\n" ++
            "if (tk < " ++ tk_end ++ ") {\n  uint2 raw0[OTPT_CAP];\n" ++
            unrollO("  raw0[o] = trellis_p1_load<N>(wp + o * PACKED_W, lane);\n") ++ tail_decode ++ "}\n" ++ finish;
    }
}

fn legacyMacTile(comptime M: u32, comptime m_expr: []const u8, comptime acc_ref: []const u8) []const u8 {
    comptime {
        const inner = if (M == 1)
            "const float2 x = (p & 1u) == 0u ? ins.xy : ins.zw;\nconst float2 sum = fma(x, w, float2(" ++ acc_ref ++ "[ai], " ++ acc_ref ++ "[ai + 1u]));\n" ++ acc_ref ++ "[ai] = sum.x; " ++ acc_ref ++ "[ai + 1u] = sum.y;\n"
        else
            unrollJ(M, "{ const float2 x = float2((p & 1u) == 0u ? ins[j].xy : ins[j].zw); const float2 sum = fma(x, w, float2(" ++ acc_ref ++ "[ai], " ++ acc_ref ++ "[ai + 1u])); " ++ acc_ref ++ "[ai] = sum.x; " ++ acc_ref ++ "[ai + 1u] = sum.y; }");
        return "#pragma clang loop unroll(full)\nfor (uint p = 0u; p < 4u; p++) {\n" ++
            "  const uint2 cw = uint2(trellis_lane_word(" ++ m_expr ++ ", sh[p * 2u]), trellis_lane_word(" ++ m_expr ++ ", sh[p * 2u + 1u])) & uint2(TRELLIS_WIN_MASK_N(N));\n" ++
            "  const float2 w = trellis_decode2(cw); const uint ai = p & 2u;\n" ++ inner ++ "}\n";
    }
}

fn legacyPreparedArm(comptime is_pair: bool, comptime M: u32, comptime tk_base: []const u8, comptime tk_end: []const u8) []const u8 {
    comptime {
        const ms = u32Lit(M);
        if (M >= 3) {
            return "#pragma clang loop unroll(disable)\nfor (uint tile = 0u; tile < uint(OTPT); tile++) {\n  const device uint *wpt = wp + tile * PACKED_W;\n  " ++
                pxInit(is_pair, M, if (is_pair) "(tk0 + sg)" else "sg") ++ "  float acc[" ++ ms ++ "u][4] = {};\n" ++
                "  for (uint tk = " ++ tk_base ++ " + sg; tk < " ++ tk_end ++ "; tk += SGS) {\n    const trellis_lane_bits<N> merged0 = trellis_lane<N>(wpt, lane);\n    half4 ins[" ++ ms ++ "u];\n    " ++
                unrollJ(M, "ins[j] = *((const device half4 *)px[j]);") ++ "    " ++ legacyMacTile(M, "merged0", "acc[j]") ++
                "    if (tk + SGS < " ++ tk_end ++ ") { wpt += SGS * kstep_w; " ++ unrollJ(M, "px[j] += SGS * TILE;") ++ " }\n  }\n  " ++
                unrollJ(M, "{\n" ++ partialWritePair("j * uint(OTPT) + tile", "acc[j][0] + acc[j][1]", "acc[j][2] + acc[j][3]") ++ "}") ++ "}\n";
        }
        const decls = if (M > 1)
            pxInit(is_pair, M, if (is_pair) "(tk0 + tk_off)" else "tk_off") ++ "float acc[" ++ ms ++ "u][OTPT_CAP][4] = {};\n"
        else
            "constexpr uint sh[8] = {trellis_lane_sh(N, 0u), trellis_lane_sh(N, 1u), trellis_lane_sh(N, 2u), trellis_lane_sh(N, 3u), trellis_lane_sh(N, 4u), trellis_lane_sh(N, 5u), trellis_lane_sh(N, 6u), trellis_lane_sh(N, 7u)};\n";
        const load_x = if (M > 1) "half4 ins[" ++ ms ++ "u];\n" ++ unrollJ(M, "ins[j] = *((const device half4 *)(px[j] + u * u_step_x));") else "const float4 ins = float4(*((const device half4 *)(pp + u * u_step_x)));\n";
        const load_x0 = if (M > 1) "half4 ins[" ++ ms ++ "u];\n" ++ unrollJ(M, "ins[j] = *((const device half4 *)px[j]);") else "const float4 ins = float4(*((const device half4 *)pp));\n";
        const acc_ref = if (M > 1) "acc[j][o]" else "acc[o]";
        const adv = if (M > 1) "wp += 2u * SGS * kstep_w; " ++ unrollJ(M, "px[j] += 2u * SGS * TILE;") else "wp += 2u * SGS * kstep_w; pp += 2u * SGS * TILE;";
        const finish = if (M > 1) unrollJ(M, "{\n" ++ unrollO(partialWritePair("j * uint(OTPT) + o", "acc[j][o][0] + acc[j][o][1]", "acc[j][o][2] + acc[j][o][3]")) ++ "}") else "";
        return decls ++
            "const size_t u_step_w = (SGS > 4u) ? kstep_w : (SGS * kstep_w);\nconst uint u_step_x = (SGS > 4u) ? TILE : (SGS * TILE);\nconst uint tk_need = (SGS > 4u) ? 1u : SGS;\n" ++
            "uint tk = " ++ tk_base ++ " + tk_off;\nfor (; tk + tk_need < " ++ tk_end ++ "; tk += 2u * SGS) {\n  trellis_lane_bits<N> merged[2][OTPT_CAP];\n" ++
            "  #pragma clang loop unroll(full)\n  for (uint u = 0u; u < 2u; u++) {\n" ++ unrollO("    merged[u][o] = trellis_lane<N>(wp + u * u_step_w + o * PACKED_W, lane);\n") ++ "  }\n" ++
            "  #pragma clang loop unroll(full)\n  for (uint u = 0u; u < 2u; u++) {\n" ++ load_x ++ unrollO(legacyMacTile(M, "merged[u][o]", acc_ref)) ++ "  }\n" ++
            "  if (tk + 2u * SGS < " ++ tk_end ++ ") { " ++ adv ++ " }\n}\n" ++
            "if (tk < " ++ tk_end ++ ") {\n  trellis_lane_bits<N> merged0[OTPT_CAP];\n" ++ unrollO("  merged0[o] = trellis_lane<N>(wp + o * PACKED_W, lane);\n") ++
            load_x0 ++ unrollO(legacyMacTile(M, "merged0[o]", acc_ref)) ++ "}\n" ++ finish;
    }
}

/// Grand Champion 1-slot prepared funnel loop (`DOWN_PREPARED`, `PAIR_GEMV_PREPARED`, `g∈{2,4} m=1`).
fn preparedFunnelSingle(comptime tk_base: []const u8, comptime tk_end: []const u8) []const u8 {
    return comptime "if constexpr (trellis_use_p1_4grp(N)) {\n  if (SGS > 4u) {\n" ++
        "    if (N == 32u) {\n" ++ p1PreparedArm(false, 1, true, true, tk_base, tk_end) ++
        "    } else {\n" ++ p1PreparedArm(false, 1, true, false, tk_base, tk_end) ++ "    }\n" ++
        "  } else {\n" ++ p1PreparedArm(false, 1, false, true, tk_base, tk_end) ++ "  }\n" ++
        "} else {\n" ++ legacyPreparedArm(false, 1, tk_base, tk_end) ++ "}\n";
}

/// Grand Champion `M`-member (`M ∈ {2, 3, 4}`) prepared funnel loop: writes reduced planes directly to `partial`.
fn preparedFunnelMulti(comptime is_pair: bool, comptime M: u32, comptime tk_base: []const u8, comptime tk_end: []const u8) []const u8 {
    return comptime "if constexpr (trellis_use_p1_4grp(N)) {\n" ++
        "  if (SGS > 4u) {\n" ++ p1PreparedArm(is_pair, M, true, false, tk_base, tk_end) ++
        "  } else {\n" ++ p1PreparedArm(is_pair, M, false, true, tk_base, tk_end) ++ "  }\n" ++
        "} else {\n" ++ legacyPreparedArm(is_pair, M, tk_base, tk_end) ++ "}\n";
}

fn nonFunnelPreparedTail(comptime x_ptr: []const u8) []const u8 {
    return comptime "} else {\n  uint w0[4], w1[4], shv[4], frv[4];\n" ++
        "  for (uint p = 0u; p < 4u; p++) { const trellis_win wv = trellis_pair_window(lane * 8u + p * 2u, N); w0[p] = wv.i0; w1[p] = wv.i1; shv[p] = wv.sh; frv[p] = wv.fresh; }\n" ++
        "  for (uint tk = tk0 + sg; tk < tk1; tk += SGS) {\n    const device uint *words = trellis_e + ((size_t)tk * (size_t)OT + ot) * PACKED_W;\n" ++
        "    const float4 in4 = float4(*((const device half4 *)(" ++ x_ptr ++ ")));\n    const float ins[8] = {in4.x, in4.y, in4.z, in4.w, in4.x, in4.y, in4.z, in4.w};\n" ++
        "    for (uint p = 0u; p < 4u; p++) {\n      const ulong merged = ((ulong)words[w0[p]] << 32) | (ulong)words[w1[p]];\n      const uint funnel = uint(merged >> shv[p]);\n" ++
        "      const uint2 cw = uint2((funnel >> frv[p]) & TRELLIS_WIN_MASK_N(N), funnel & TRELLIS_WIN_MASK_N(N));\n      const float2 w = trellis_decode2(cw); const uint ai = p & 2u;\n" ++
        "      acc[0][ai] = fma(ins[p * 2u], w.x, acc[0][ai]); acc[0][ai + 1u] = fma(ins[p * 2u + 1u], w.y, acc[0][ai + 1u]);\n    }\n  }\n}\n";
}

fn preparedSingleSource(comptime is_pair: bool) [:0]const u8 {
    comptime {
        @setEvalBranchQuota(600000);
        const head =
            "#ifdef SUSHI_METALLIB\nconstexpr uint OTPT_CAP = 2u;\n#else\nconstexpr uint OTPT_CAP = uint(OTPT);\n#endif\n" ++
            "threadgroup float partial[4 * 16 * OTPT_CAP];\n" ++
            "const uint ot = uint(threadgroup_position_in_grid.x) * uint(OTPT);\n" ++
            "uint slot = uint(threadgroup_position_in_grid.y);\nuint split = uint(threadgroup_position_in_grid.z);\n" ++
            "uint sg = uint(simdgroup_index_in_threadgroup);\nuint lane = uint(thread_index_in_simdgroup);\nuint lid = uint(thread_index_in_threadgroup);\n" ++
            "constexpr uint TILE = 16u;\nconstexpr uint N = uint(NHW);\nconstexpr uint PACKED_HW = N;\nconstexpr uint PACKED_W = N / 2u;\n" ++
            "constexpr uint IT = uint(IDIM) / TILE;\nconstexpr uint OT = uint(ODIM) / TILE;\nconstexpr uint SGS = 4u;\n";
        const setup = if (is_pair)
            "const uint tiles_per_split = (IT + uint(NSPLIT) - 1u) / uint(NSPLIT);\nconst uint tk0 = split * tiles_per_split;\nconst uint tk1 = min(tk0 + tiles_per_split, IT);\n" ++
                "const uint eid = uint(slots[slot]);\nconstexpr uint KSPAN = uint(IDIM) / uint(NSPLIT);\n" ++
                "const device half *prepared = prep + (size_t)slot * 2u * uint(IDIM) + tk0 * TILE;\nconst uint prow = (lane & 3u) * 2u;\nconst uint pcol = lane >> 2u;\n" ++
                "for (uint proj = 0u; proj < 2u; proj++) {\n  const uint xb = proj * uint(IDIM);\n  const device ushort *trellis = (proj == 0u) ? tg : tu;\n  device float *y = (proj == 0u) ? yg : yu;\n" ++
                "  float acc[OTPT_CAP][4] = {};\n  const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW);\n"
        else
            "constexpr uint SPLITS = 1u;\nconst uint eid = uint(slots[slot]);\nconst device half *prepared = middle + (size_t)slot * uint(IDIM);\n" ++
                "const uint tiles_per_split = (IT + SPLITS - 1u) / SPLITS;\nconst uint tk0 = split * tiles_per_split;\nconst uint tk1 = min(tk0 + tiles_per_split, IT);\n" ++
                "const uint prow = (lane & 3u) * 2u;\nconst uint pcol = lane >> 2u;\nfloat acc[OTPT_CAP][4] = {};\n" ++
                "const device uint* trellis_e = (const device uint*)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW);\n";
        const pp = if (is_pair) "prepared + xb + tk_off * TILE + (lane & 3u) * 4u" else "prepared + (tk0 + tk_off) * TILE + (lane & 3u) * 4u";
        const nf = if (is_pair) "prepared + xb + (tk - tk0) * TILE + (lane & 3u) * 4u" else "prepared + tk * TILE + (lane & 3u) * 4u";
        const store = if (is_pair)
            "*(device float4 *)(y + (size_t)(slot * uint(NSPLIT) + split) * (size_t)(ODIM) + (ot + o) * TILE + q * 4u) = float4(trellis_out(sum.x), trellis_out(sum.y), trellis_out(sum.z), trellis_out(sum.w));"
        else
            "*(device half4 *)(y + (size_t)slot * (size_t)(ODIM) + (ot + o) * TILE + q * 4u) = half4(trellis_out(sum.x), trellis_out(sum.y), trellis_out(sum.z), trellis_out(sum.w));";
        const end = if (is_pair) "if (proj == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);\n}" else "threadgroup_barrier(mem_flags::mem_threadgroup);";
        return head ++ setup ++
            "if (FUNNEL) {\n  const uint tk_off = (SGS > 4u) ? (2u * sg) : sg;\n  const size_t kstep_w = (size_t)OT * PACKED_W;\n" ++
            "  const device uint *wp = trellis_e + ((size_t)(tk0 + tk_off) * (size_t)OT + ot) * PACKED_W;\n  const device half *pp = " ++ pp ++ ";\n" ++
            preparedFunnelSingle("tk0", "tk1") ++ nonFunnelPreparedTail(nf) ++ fastEpilogueSingle(true, false, store) ++ end;
    }
}

pub const DOWN_PREPARED_SOURCE: [:0]const u8 = preparedSingleSource(false);

/// A multi-row block's slots routed to one expert share a threadgroup: the slot whose rank
/// among that expert's slots is a multiple of `GROUP` leads itself and the next `GROUP - 1`
/// (the other threadgroups return). Each weight is read and decoded once, then fed to every
/// member's accumulators in the single-slot kernel's order, so every slot's bytes equal the
/// lane-funnel kernel's.
pub const GROUP_SELECT_SOURCE =
    \\const uint grp_nslots = uint(threadgroups_per_grid.y);
    \\const uint NW = (grp_nslots + 31u) / 32u;
    \\const uint eid = uint(slots[first]);
    \\uint members[GROUP];
    \\#pragma clang loop unroll(full)
    \\for (uint j = 0u; j < uint(GROUP); j++) members[j] = first;
    \\uint rank = 0u;
    \\uint m = 0u;
    \\for (uint i = 0u; i < NW; i++) {
    \\  const bool hit = i * 32u + lane < grp_nslots && uint(slots[i * 32u + lane]) == eid;
    \\  const uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(hit)));
    \\  const uint below = first >= (i + 1u) * 32u ? 0xffffffffu : (first <= i * 32u ? 0u : (1u << (first - i * 32u)) - 1u);
    \\  rank += popcount(word & below);
    \\  if (first < (i + 1u) * 32u && rank % uint(GROUP) != 0u) return;
    \\  uint rem = word & ~below;
    \\  while (rem != 0u && m < uint(GROUP)) {
    \\    const uint at = i * 32u + ctz(rem);
    \\    if constexpr (uint(GROUP) == 2u) {
    \\      if (m == 0u) members[0] = at; else members[1] = at;
    \\    } else {
    \\      members[m] = at;
    \\    }
    \\    m++;
    \\    rem &= rem - 1u;
    \\  }
    \\  if (m == uint(GROUP)) break;
    \\}
    \\if (rank % uint(GROUP) != 0u) return;
    \\
;

const GROUP_MEMBERS_SOURCE = GROUP_SELECT_SOURCE ++
    \\const uint prow = (lane & 3u) * 2u;
    \\const uint pcol = lane >> 2u;
    \\constexpr uint sh[8] = {trellis_lane_sh(N, 0u), trellis_lane_sh(N, 1u), trellis_lane_sh(N, 2u), trellis_lane_sh(N, 3u), trellis_lane_sh(N, 4u), trellis_lane_sh(N, 5u), trellis_lane_sh(N, 6u), trellis_lane_sh(N, 7u)};
    \\
;

/// Member counts a grouped kernel's loops are built for: a block of `m` members runs the smallest
/// rung that holds it, so a lone member or a pair does not feed a wide bucket's idle accumulators.
const GROUP_RUNGS = [_]u32{ 1, 2, 3, 4, 6, 8, 12, 16 };

/// Rungs wider than this decode a weight once and sweep the members over it: every member's
/// four inputs are not live at once.
const GROUP_STASH_ABOVE: u32 = 8;

fn appendU32(out: *std.ArrayList(u8), a: std.mem.Allocator, n: u32) !void {
    try out.print(a, "{d}", .{n});
}

fn appendUnrollO(out: *std.ArrayList(u8), a: std.mem.Allocator, body: []const u8) !void {
    try out.appendSlice(a, "\n#pragma clang loop unroll(full)\nfor (uint o = 0u; o < OTPT_CAP; o++) {\n  if (o >= uint(OTPT)) break;\n");
    try out.appendSlice(a, body);
    try out.appendSlice(a, "}\n");
}

fn appendUnrollJ(out: *std.ArrayList(u8), a: std.mem.Allocator, m: u32, body: []const u8) !void {
    try out.print(a, "\n#pragma clang loop unroll(full)\nfor (uint j = 0u; j < {d}u; j++) {s}\n", .{ m, body });
}

fn appendPxInit(out: *std.ArrayList(u8), a: std.mem.Allocator, is_pair: bool, m: u32, tk_expr: []const u8) !void {
    try out.print(a, "const device half *px[{d}u];\n", .{m});
    for (0..m) |j| {
        if (is_pair) {
            try out.print(a, "px[{d}u] = prep + ((size_t)members[{d}u] * 2u + (size_t)proj) * uint(IDIM) + {s} * TILE + (lane & 3u) * 4u;\n", .{ j, j, tk_expr });
        } else {
            try out.print(a, "px[{d}u] = middle + (size_t)members[{d}u] * uint(IDIM) + {s} * TILE + (lane & 3u) * 4u;\n", .{ j, j, tk_expr });
        }
    }
}

fn appendPartialWritePair(out: *std.ArrayList(u8), a: std.mem.Allocator, idx: []const u8, vx: []const u8, vy: []const u8) !void {
    try out.print(
        a,
        "  float2 v = float2({s}, {s});\n  v += simd_shuffle_xor(v, 1u);\n  v += simd_shuffle_xor(v, 2u);\n" ++
            "  if ((lane & 3u) == 0u) {{ partial[sg * PLANE + ({s}) * 16u + pcol] = v.x; partial[sg * PLANE + ({s}) * 16u + pcol + 8u] = v.y; }}\n",
        .{ vx, vy, idx, idx },
    );
}

fn appendFastEpilogueSingle(out: *std.ArrayList(u8), a: std.mem.Allocator, decl_plane: bool, fixed4: bool, store: []const u8) !void {
    if (decl_plane) try out.appendSlice(a, "constexpr uint PLANE = 16u * OTPT_CAP;\n");
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(a);
    try appendPartialWritePair(&body, a, "o", "acc[o][0] + acc[o][1]", "acc[o][2] + acc[o][3]");
    try appendUnrollO(out, a, body.items);
    try out.appendSlice(a, "threadgroup_barrier(mem_flags::mem_threadgroup);\nif (sg == 0u && lane < 4u * uint(OTPT)) {\n  const uint o = lane >> 2u, q = lane & 3u;\n  const threadgroup float *p = partial + o * 16u + q * 4u;\n");
    try out.appendSlice(a, if (fixed4) comptime sgSumFloat4(true) else comptime sgSumFloat4(false));
    try out.print(a, "  {s}\n}}\n", .{store});
}

fn appendFastEpilogueMultiReduce(out: *std.ArrayList(u8), a: std.mem.Allocator, m: u32, store: []const u8) !void {
    const mj: []const u8 = switch (m) {
        2 => "(j == 0u) ? members[0] : members[1]",
        3 => "(j == 0u) ? members[0] : (j == 1u) ? members[1] : members[2]",
        4 => "(j == 0u) ? members[0] : (j == 1u) ? members[1] : (j == 2u) ? members[2] : members[3]",
        else => unreachable,
    };
    try out.print(
        a,
        "threadgroup_barrier(mem_flags::mem_threadgroup);\nif (sg == 0u && lane < (4u * {d}u) * uint(OTPT)) {{\n" ++
            "  const uint to = lane >> 2u, j = to / uint(OTPT), o = to % uint(OTPT), q = lane & 3u, mj = {s};\n" ++
            "  const threadgroup float *p = partial + to * 16u + q * 4u;\n",
        .{ m, mj },
    );
    try out.appendSlice(a, comptime sgSumFloat4(false));
    try out.print(a, "  {s}\n}}\n", .{store});
}

fn appendP1MacStep(out: *std.ArrayList(u8), a: std.mem.Allocator, m: u32, block2: bool, pi: bool, raw_o: []const u8, xf_src: []const u8) !void {
    if (m == 1) {
        const mac = if (pi) "trellis_p1_pi_mac8<N>" else "trellis_p1_stream_mac8<N>";
        try out.print(a, "{{\n  const float4 xf = float4({s});", .{xf_src});
        var inner: std.ArrayList(u8) = .empty;
        defer inner.deinit(a);
        try inner.print(a, "  {s}(trellis_p1_decode4<N>({s}, lane), xf, lo[o], hi[o]);\n", .{ mac, raw_o });
        try appendUnrollO(out, a, inner.items);
        try out.appendSlice(a, "}\n");
        return;
    }
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(a);
    try body.print(a, "  const uint4 c16 = trellis_p1_decode4<N>({s}, lane);\n", .{raw_o});
    const quads = [_][5][]const u8{
        .{ "x", "lo", "x", "y", "xy" },
        .{ "y", "lo", "z", "w", "zw" },
        .{ "z", "hi", "x", "y", "xy" },
        .{ "w", "hi", "z", "w", "zw" },
    };
    for (quads) |q| {
        var upd: std.ArrayList(u8) = .empty;
        defer upd.deinit(a);
        if (block2) {
            try upd.print(a, "{s}[j][o] = fma(float(hx[j].{s}), w.y, fma(float(hx[j].{s}), w.x, {s}[j][o]));", .{ q[1], q[3], q[2], q[1] });
        } else {
            try upd.print(a, "{s}[j][o] = fma(float2(hx[j].{s}), w, {s}[j][o]);", .{ q[1], q[4], q[1] });
        }
        try body.print(a, "  {{ const float2 w = trellis_decode2(uint2(0u, c16.{s})); ", .{q[0]});
        try appendUnrollJ(&body, a, m, upd.items);
        try body.appendSlice(a, " }\n");
    }
    try appendUnrollO(out, a, body.items);
}

fn appendP1PreparedArm(out: *std.ArrayList(u8), a: std.mem.Allocator, is_pair: bool, m: u32, block2: bool, pi: bool, tk_base: []const u8, tk_end: []const u8) !void {
    const ty = if (if (m == 1) pi else !block2) "float2" else "float";
    if (m >= 3) {
        const mac_w4 = if (block2)
            "lo[j] = fma(xf.w, w[1].y, fma(xf.z, w[1].x, fma(xf.y, w[0].y, fma(xf.x, w[0].x, lo[j]))));\n" ++
                "hi[j] = fma(xf.w, w[3].y, fma(xf.z, w[3].x, fma(xf.y, w[2].y, fma(xf.x, w[2].x, hi[j]))));"
        else
            "lo[j] = fma(xf.zw, w[1], fma(xf.xy, w[0], lo[j]));\nhi[j] = fma(xf.zw, w[3], fma(xf.xy, w[2], hi[j]));";
        const vx = if (block2) "lo[j]" else "lo[j].x + lo[j].y";
        const vy = if (block2) "hi[j]" else "hi[j].x + hi[j].y";
        try out.appendSlice(a, "#pragma clang loop unroll(disable)\nfor (uint tile = 0u; tile < uint(OTPT); tile++) {\n  const device uint *wpt = wp + tile * PACKED_W;\n  ");
        try appendPxInit(out, a, is_pair, m, if (is_pair) "(tk0 + sg)" else "sg");
        try out.print(
            a,
            "  {s} lo[{d}u] = {{}}, hi[{d}u] = {{}};\n  #pragma clang loop unroll(disable)\n  for (uint tk = {s} + sg; tk < {s}; tk += SGS) {{\n" ++
                "    float2 w[4];\n    trellis_p1_decode_w4<N>(trellis_p1_decode4<N>(trellis_p1_load<N>(wpt, lane), lane), w);\n    ",
            .{ ty, m, m, tk_base, tk_end },
        );
        var mac_body: std.ArrayList(u8) = .empty;
        defer mac_body.deinit(a);
        try mac_body.print(a, "{{ const float4 xf = float4(*((const device half4 *)px[j])); {s} }}", .{mac_w4});
        try appendUnrollJ(out, a, m, mac_body.items);
        try out.print(a, "    if (tk + SGS < {s}) {{ wpt += SGS * kstep_w; ", .{tk_end});
        try appendUnrollJ(out, a, m, "px[j] += SGS * TILE;");
        try out.appendSlice(a, " }\n  }\n  ");
        var pw_body: std.ArrayList(u8) = .empty;
        defer pw_body.deinit(a);
        try pw_body.appendSlice(a, "{\n");
        try appendPartialWritePair(&pw_body, a, "j * uint(OTPT) + tile", vx, vy);
        try pw_body.appendSlice(a, "}");
        try appendUnrollJ(out, a, m, pw_body.items);
        try out.appendSlice(a, "}\n");
        return;
    }
    const w_step = if (block2) "u * kstep_w" else "u * SGS * kstep_w";
    const x1_off = if (block2) "TILE" else "SGS * TILE";
    if (m == 1) {
        try out.print(a, "{s} lo[OTPT_CAP] = {{}}, hi[OTPT_CAP] = {{}};\n", .{ty});
    } else {
        try appendPxInit(out, a, is_pair, m, if (is_pair) "(tk0 + tk_off)" else "tk_off");
        try out.print(a, "{s} lo[{d}u][OTPT_CAP] = {{}}, hi[{d}u][OTPT_CAP] = {{}};\n", .{ ty, m, m });
    }
    if (block2) {
        try out.print(a, "uint tk = {s} + 2u * sg;\n#pragma clang loop unroll(disable)\nfor (; tk + 1u < {s}; tk += 2u * SGS) {{\n", .{ tk_base, tk_end });
    } else {
        try out.print(a, "uint tk = {s} + sg;\n#pragma clang loop unroll(disable)\nfor (; tk + SGS < {s}; tk += 2u * SGS) {{\n", .{ tk_base, tk_end });
    }
    try out.appendSlice(a, "  uint2 raw[2][OTPT_CAP];\n  #pragma clang loop unroll(full)\n  for (uint u = 0u; u < 2u; u++) {\n");
    var load_body: std.ArrayList(u8) = .empty;
    defer load_body.deinit(a);
    try load_body.print(a, "    raw[u][o] = trellis_p1_load<N>(wp + {s} + o * PACKED_W, lane);\n", .{w_step});
    try appendUnrollO(out, a, load_body.items);
    try out.appendSlice(a, "  }\n");
    if (m == 1) {
        try out.print(a, "const half4 x0 = *((const device half4 *)pp), x1 = *((const device half4 *)(pp + {s}));\n", .{x1_off});
        try appendP1MacStep(out, a, 1, block2, pi, "raw[0][o]", "x0");
        try appendP1MacStep(out, a, 1, block2, pi, "raw[1][o]", "x1");
    } else {
        try out.print(a, "#pragma clang loop unroll(full)\nfor (uint u = 0u; u < 2u; u++) {{\n  half4 hx[{d}u];\n", .{m});
        var hx_body: std.ArrayList(u8) = .empty;
        defer hx_body.deinit(a);
        try hx_body.print(a, "hx[j] = *((const device half4 *)(px[j] + u * {s}));", .{x1_off});
        try appendUnrollJ(out, a, m, hx_body.items);
        try appendP1MacStep(out, a, m, block2, pi, "raw[u][o]", "");
        try out.appendSlice(a, "}\n");
    }
    try out.print(a, "  if (tk + 2u * SGS < {s}) {{ ", .{tk_end});
    if (m == 1) {
        try out.appendSlice(a, "wp += 2u * SGS * kstep_w; pp += 2u * SGS * TILE;");
    } else {
        try out.appendSlice(a, "wp += 2u * SGS * kstep_w; ");
        try appendUnrollJ(out, a, m, "px[j] += 2u * SGS * TILE;");
    }
    try out.print(a, " }}\n}}\nif (tk < {s}) {{\n  uint2 raw0[OTPT_CAP];\n", .{tk_end});
    try appendUnrollO(out, a, "  raw0[o] = trellis_p1_load<N>(wp + o * PACKED_W, lane);\n");
    if (m == 1) {
        try appendP1MacStep(out, a, 1, block2, pi, "raw0[o]", "*((const device half4 *)pp)");
    } else {
        try out.print(a, "  half4 hx[{d}u];\n", .{m});
        try appendUnrollJ(out, a, m, "hx[j] = *((const device half4 *)px[j]);");
        try appendP1MacStep(out, a, m, block2, pi, "raw0[o]", "");
    }
    try out.appendSlice(a, "}\n");
    if (m == 1) {
        try appendUnrollO(out, a, if (pi)
            "  acc[o][0] = lo[o].x; acc[o][1] = lo[o].y; acc[o][2] = hi[o].x; acc[o][3] = hi[o].y;\n"
        else
            "  acc[o][0] = lo[o]; acc[o][1] = 0.0f; acc[o][2] = hi[o]; acc[o][3] = 0.0f;\n");
    } else {
        var fin_o: std.ArrayList(u8) = .empty;
        defer fin_o.deinit(a);
        try appendPartialWritePair(&fin_o, a, "j * uint(OTPT) + o", if (block2) "lo[j][o]" else "lo[j][o].x + lo[j][o].y", if (block2) "hi[j][o]" else "hi[j][o].x + hi[j][o].y");
        var fin_j: std.ArrayList(u8) = .empty;
        defer fin_j.deinit(a);
        try fin_j.appendSlice(a, "{\n");
        try appendUnrollO(&fin_j, a, fin_o.items);
        try fin_j.appendSlice(a, "}");
        try appendUnrollJ(out, a, m, fin_j.items);
    }
}

fn appendLegacyMacTile(out: *std.ArrayList(u8), a: std.mem.Allocator, m: u32, m_expr: []const u8, acc_ref: []const u8) !void {
    try out.print(
        a,
        "#pragma clang loop unroll(full)\nfor (uint p = 0u; p < 4u; p++) {{\n" ++
            "  const uint2 cw = uint2(trellis_lane_word({s}, sh[p * 2u]), trellis_lane_word({s}, sh[p * 2u + 1u])) & uint2(TRELLIS_WIN_MASK_N(N));\n" ++
            "  const float2 w = trellis_decode2(cw); const uint ai = p & 2u;\n",
        .{ m_expr, m_expr },
    );
    if (m == 1) {
        try out.print(
            a,
            "const float2 x = (p & 1u) == 0u ? ins.xy : ins.zw;\nconst float2 sum = fma(x, w, float2({s}[ai], {s}[ai + 1u]));\n{s}[ai] = sum.x; {s}[ai + 1u] = sum.y;\n",
            .{ acc_ref, acc_ref, acc_ref, acc_ref },
        );
    } else {
        var jb: std.ArrayList(u8) = .empty;
        defer jb.deinit(a);
        try jb.print(
            a,
            "{{ const float2 x = float2((p & 1u) == 0u ? ins[j].xy : ins[j].zw); const float2 sum = fma(x, w, float2({s}[ai], {s}[ai + 1u])); {s}[ai] = sum.x; {s}[ai + 1u] = sum.y; }}",
            .{ acc_ref, acc_ref, acc_ref, acc_ref },
        );
        try appendUnrollJ(out, a, m, jb.items);
    }
    try out.appendSlice(a, "}\n");
}

fn appendLegacyPreparedArm(out: *std.ArrayList(u8), a: std.mem.Allocator, is_pair: bool, m: u32, tk_base: []const u8, tk_end: []const u8) !void {
    if (m >= 3) {
        try out.appendSlice(a, "#pragma clang loop unroll(disable)\nfor (uint tile = 0u; tile < uint(OTPT); tile++) {\n  const device uint *wpt = wp + tile * PACKED_W;\n  ");
        try appendPxInit(out, a, is_pair, m, if (is_pair) "(tk0 + sg)" else "sg");
        try out.print(
            a,
            "  float acc[{d}u][4] = {{}};\n  for (uint tk = {s} + sg; tk < {s}; tk += SGS) {{\n    const trellis_lane_bits<N> merged0 = trellis_lane<N>(wpt, lane);\n    half4 ins[{d}u];\n    ",
            .{ m, tk_base, tk_end, m },
        );
        try appendUnrollJ(out, a, m, "ins[j] = *((const device half4 *)px[j]);");
        try out.appendSlice(a, "    ");
        try appendLegacyMacTile(out, a, m, "merged0", "acc[j]");
        try out.print(a, "    if (tk + SGS < {s}) {{ wpt += SGS * kstep_w; ", .{tk_end});
        try appendUnrollJ(out, a, m, "px[j] += SGS * TILE;");
        try out.appendSlice(a, " }\n  }\n  ");
        var pw: std.ArrayList(u8) = .empty;
        defer pw.deinit(a);
        try pw.appendSlice(a, "{\n");
        try appendPartialWritePair(&pw, a, "j * uint(OTPT) + tile", "acc[j][0] + acc[j][1]", "acc[j][2] + acc[j][3]");
        try pw.appendSlice(a, "}");
        try appendUnrollJ(out, a, m, pw.items);
        try out.appendSlice(a, "}\n");
        return;
    }
    if (m > 1) {
        try appendPxInit(out, a, is_pair, m, if (is_pair) "(tk0 + tk_off)" else "tk_off");
        try out.print(a, "float acc[{d}u][OTPT_CAP][4] = {{}};\n", .{m});
    } else {
        try out.appendSlice(a, "constexpr uint sh[8] = {trellis_lane_sh(N, 0u), trellis_lane_sh(N, 1u), trellis_lane_sh(N, 2u), trellis_lane_sh(N, 3u), trellis_lane_sh(N, 4u), trellis_lane_sh(N, 5u), trellis_lane_sh(N, 6u), trellis_lane_sh(N, 7u)};\n");
    }
    const acc_ref = if (m > 1) "acc[j][o]" else "acc[o]";
    try out.print(
        a,
        "const size_t u_step_w = (SGS > 4u) ? kstep_w : (SGS * kstep_w);\nconst uint u_step_x = (SGS > 4u) ? TILE : (SGS * TILE);\nconst uint tk_need = (SGS > 4u) ? 1u : SGS;\n" ++
            "uint tk = {s} + tk_off;\nfor (; tk + tk_need < {s}; tk += 2u * SGS) {{\n  trellis_lane_bits<N> merged[2][OTPT_CAP];\n" ++
            "  #pragma clang loop unroll(full)\n  for (uint u = 0u; u < 2u; u++) {{\n",
        .{ tk_base, tk_end },
    );
    try appendUnrollO(out, a, "    merged[u][o] = trellis_lane<N>(wp + u * u_step_w + o * PACKED_W, lane);\n");
    try out.appendSlice(a, "  }\n  #pragma clang loop unroll(full)\n  for (uint u = 0u; u < 2u; u++) {\n");
    if (m > 1) {
        try out.print(a, "half4 ins[{d}u];\n", .{m});
        try appendUnrollJ(out, a, m, "ins[j] = *((const device half4 *)(px[j] + u * u_step_x));");
    } else {
        try out.appendSlice(a, "const float4 ins = float4(*((const device half4 *)(pp + u * u_step_x)));\n");
    }
    var mac_u: std.ArrayList(u8) = .empty;
    defer mac_u.deinit(a);
    try appendLegacyMacTile(&mac_u, a, m, "merged[u][o]", acc_ref);
    try appendUnrollO(out, a, mac_u.items);
    try out.print(a, "  }}\n  if (tk + 2u * SGS < {s}) {{ ", .{tk_end});
    if (m > 1) {
        try out.appendSlice(a, "wp += 2u * SGS * kstep_w; ");
        try appendUnrollJ(out, a, m, "px[j] += 2u * SGS * TILE;");
    } else {
        try out.appendSlice(a, "wp += 2u * SGS * kstep_w; pp += 2u * SGS * TILE;");
    }
    try out.print(a, " }}\n}}\nif (tk < {s}) {{\n  trellis_lane_bits<N> merged0[OTPT_CAP];\n", .{tk_end});
    try appendUnrollO(out, a, "  merged0[o] = trellis_lane<N>(wp + o * PACKED_W, lane);\n");
    if (m > 1) {
        try out.print(a, "half4 ins[{d}u];\n", .{m});
        try appendUnrollJ(out, a, m, "ins[j] = *((const device half4 *)px[j]);");
    } else {
        try out.appendSlice(a, "const float4 ins = float4(*((const device half4 *)pp));\n");
    }
    var mac_0: std.ArrayList(u8) = .empty;
    defer mac_0.deinit(a);
    try appendLegacyMacTile(&mac_0, a, m, "merged0[o]", acc_ref);
    try appendUnrollO(out, a, mac_0.items);
    try out.appendSlice(a, "}\n");
    if (m > 1) {
        var fin_o: std.ArrayList(u8) = .empty;
        defer fin_o.deinit(a);
        try appendPartialWritePair(&fin_o, a, "j * uint(OTPT) + o", "acc[j][o][0] + acc[j][o][1]", "acc[j][o][2] + acc[j][o][3]");
        var fin_j: std.ArrayList(u8) = .empty;
        defer fin_j.deinit(a);
        try fin_j.appendSlice(a, "{\n");
        try appendUnrollO(&fin_j, a, fin_o.items);
        try fin_j.appendSlice(a, "}");
        try appendUnrollJ(out, a, m, fin_j.items);
    }
}

fn appendPreparedFunnelSingle(out: *std.ArrayList(u8), a: std.mem.Allocator, tk_base: []const u8, tk_end: []const u8) !void {
    try out.appendSlice(a, "if constexpr (trellis_use_p1_4grp(N)) {\n  if (SGS > 4u) {\n    if (N == 32u) {\n");
    try appendP1PreparedArm(out, a, false, 1, true, true, tk_base, tk_end);
    try out.appendSlice(a, "    } else {\n");
    try appendP1PreparedArm(out, a, false, 1, true, false, tk_base, tk_end);
    try out.appendSlice(a, "    }\n  } else {\n");
    try appendP1PreparedArm(out, a, false, 1, false, true, tk_base, tk_end);
    try out.appendSlice(a, "  }\n} else {\n");
    try appendLegacyPreparedArm(out, a, false, 1, tk_base, tk_end);
    try out.appendSlice(a, "}\n");
}

fn appendPreparedFunnelMulti(out: *std.ArrayList(u8), a: std.mem.Allocator, is_pair: bool, m: u32, tk_base: []const u8, tk_end: []const u8) !void {
    try out.appendSlice(a, "if constexpr (trellis_use_p1_4grp(N)) {\n  if (SGS > 4u) {\n");
    try appendP1PreparedArm(out, a, is_pair, m, true, false, tk_base, tk_end);
    try out.appendSlice(a, "  } else {\n");
    try appendP1PreparedArm(out, a, is_pair, m, false, true, tk_base, tk_end);
    try out.appendSlice(a, "  }\n} else {\n");
    try appendLegacyPreparedArm(out, a, is_pair, m, tk_base, tk_end);
    try out.appendSlice(a, "}\n");
}

fn appendGroupLadder(
    out: *std.ArrayList(u8),
    a: std.mem.Allocator,
    g: u32,
    ctx: anytype,
    comptime body_fn: fn (@TypeOf(ctx), *std.ArrayList(u8), std.mem.Allocator, u32, []const u8) anyerror!void,
) !void {
    try out.appendSlice(a, "if (m == 1u) {\n");
    try body_fn(ctx, out, a, 1, "1u");
    try out.appendSlice(a, "}");
    for (GROUP_RUNGS[1..]) |r| {
        if (r < g) {
            var rbuf: [16]u8 = undefined;
            const mc = std.fmt.bufPrint(&rbuf, "{d}u", .{r}) catch unreachable;
            try out.print(a, " else if (m <= {d}u) {{\n", .{r});
            try body_fn(ctx, out, a, r, mc);
            try out.appendSlice(a, "}");
        }
    }
    try out.appendSlice(a, " else {\n");
    try body_fn(ctx, out, a, g, "uint(GROUP)");
    try out.appendSlice(a, "}\n");
}

fn appendGroupFunnelStep(
    out: *std.ArrayList(u8),
    a: std.mem.Allocator,
    size: u32,
    mc: []const u8,
    member_ptr: []const u8,
    lane_quad: bool,
    single_tile: bool,
    bound_limit: ?[]const u8,
    otpt_cap: []const u8,
    w_tile_off: []const u8,
) !void {
    const u_dim = if (single_tile) "1" else "2";
    const u_lim = if (single_tile) "1u" else "2u";
    const step_sgs = if (single_tile) "SGS" else "2u * SGS";
    try out.print(
        a,
        "trellis_lane_bits<N> merged[{s}][{s}];\n" ++
            "if constexpr (trellis_use_p2(N)) {{\n" ++
            "  uint2 p2raw[2][{s}];\n" ++
            "  #pragma clang loop unroll(full)\n" ++
            "  for (uint u = 0u; u < {s}; u++) {{\n" ++
            "    #pragma clang loop unroll(full)\n" ++
            "    for (uint o = 0u; o < {s}; o++) {{\n" ++
            "      if (o >= uint(OTPT)) break;\n" ++
            "      const device uint *words = wp + u * SGS * OT * PACKED_W{s};\n" ++
            "      p2raw[u][o] = trellis_p2_load<N>(words, lane);\n" ++
            "    }}\n" ++
            "  }}\n" ++
            "  #pragma clang loop unroll(full)\n" ++
            "  for (uint u = 0u; u < {s}; u++) {{\n" ++
            "    #pragma clang loop unroll(full)\n" ++
            "    for (uint o = 0u; o < {s}; o++) {{\n" ++
            "      if (o >= uint(OTPT)) break;\n" ++
            "      merged[u][o] = trellis_p2_finish<N>(p2raw[u][o], lane);\n" ++
            "    }}\n" ++
            "  }}\n" ++
            "}} else {{\n" ++
            "  #pragma clang loop unroll(full)\n" ++
            "  for (uint u = 0u; u < {s}; u++) {{\n" ++
            "    #pragma clang loop unroll(full)\n" ++
            "    for (uint o = 0u; o < {s}; o++) {{\n" ++
            "      if (o >= uint(OTPT)) break;\n" ++
            "      const device uint *words = wp + u * SGS * OT * PACKED_W{s};\n" ++
            "      merged[u][o] = trellis_lane<N>(words, lane);\n" ++
            "    }}\n" ++
            "  }}\n" ++
            "}}\n",
        .{ u_dim, otpt_cap, otpt_cap, u_lim, otpt_cap, w_tile_off, u_lim, otpt_cap, u_lim, otpt_cap, w_tile_off },
    );
    if (size > GROUP_STASH_ABOVE) {
        const ins_load = if (lane_quad)
            "    half ins[4];\n" ++
                "    const half4 in4 = *((const device half4 *)(q + (lane & 3u) * 4u));\n" ++
                "    ins[0] = in4.x;\n" ++
                "    ins[1] = in4.y;\n" ++
                "    ins[2] = in4.z;\n" ++
                "    ins[3] = in4.w;\n"
        else
            "    half ins[4];\n" ++
                "    ins[0] = q[prow];\n" ++
                "    ins[1] = q[prow + 1u];\n" ++
                "    ins[2] = q[prow + 8u];\n" ++
                "    ins[3] = q[prow + 9u];\n";
        try out.print(
            a,
            "float2 wq[{s}][{s}][4];\n" ++
                "#pragma clang loop unroll(full)\n" ++
                "for (uint u = 0u; u < {s}; u++) {{\n" ++
                "  #pragma clang loop unroll(full)\n" ++
                "  for (uint o = 0u; o < {s}; o++) {{\n" ++
                "    if (o >= uint(OTPT)) break;\n" ++
                "    #pragma clang loop unroll(full)\n" ++
                "    for (uint p = 0u; p < 4u; p++) {{\n" ++
                "      wq[u][o][p] = trellis_decode2(uint2(trellis_lane_word(merged[u][o], sh[p * 2u]), trellis_lane_word(merged[u][o], sh[p * 2u + 1u])) & uint2(TRELLIS_WIN_MASK_N(N)));\n" ++
                "    }}\n" ++
                "  }}\n" ++
                "}}\n" ++
                "#pragma clang loop unroll(full)\nfor (uint j = 0u; j < {s}; j++) {{\n  #pragma clang loop unroll(full)\n  for (uint u = 0u; u < {s}; u++) {{\n    const auto q = {s} + u * SGS * TILE;\n{s}" ++
                "    #pragma clang loop unroll(full)\n" ++
                "    for (uint o = 0u; o < {s}; o++) {{\n" ++
                "      if (o >= uint(OTPT)) break;\n" ++
                "      #pragma clang loop unroll(full)\n" ++
                "      for (uint p = 0u; p < 4u; p++) {{\n" ++
                "        const uint ai = p & 2u;\n" ++
                "        acc[j][o][ai] = fma(float(ins[(p * 2u) & 3u]), wq[u][o][p].x, acc[j][o][ai]);\n" ++
                "        acc[j][o][ai + 1u] = fma(float(ins[(p * 2u + 1u) & 3u]), wq[u][o][p].y, acc[j][o][ai + 1u]);\n" ++
                "      }}\n" ++
                "    }}\n" ++
                "  }}\n" ++
                "}}\n",
            .{ u_dim, otpt_cap, u_lim, otpt_cap, mc, u_lim, member_ptr, ins_load, otpt_cap },
        );
    } else {
        const ins_j_load = if (lane_quad)
            "    const half4 in4 = *((const device half4 *)(q + (lane & 3u) * 4u));\n" ++
                "    ins[j][0] = in4.x;\n" ++
                "    ins[j][1] = in4.y;\n" ++
                "    ins[j][2] = in4.z;\n" ++
                "    ins[j][3] = in4.w;\n"
        else
            "    ins[j][0] = q[prow];\n" ++
                "    ins[j][1] = q[prow + 1u];\n" ++
                "    ins[j][2] = q[prow + 8u];\n" ++
                "    ins[j][3] = q[prow + 9u];\n";
        try out.print(
            a,
            "#pragma clang loop unroll(full)\n" ++
                "for (uint u = 0u; u < {s}; u++) {{\n" ++
                "  half4 ins[{s}];\n  #pragma clang loop unroll(full)\n  for (uint j = 0u; j < {s}; j++) {{\n    const auto q = {s} + u * SGS * TILE;\n{s}" ++
                "  }}\n" ++
                "  #pragma clang loop unroll(full)\n" ++
                "  for (uint o = 0u; o < {s}; o++) {{\n" ++
                "    if (o >= uint(OTPT)) break;\n" ++
                "    #pragma clang loop unroll(full)\n" ++
                "    for (uint p = 0u; p < 4u; p++) {{\n" ++
                "      const uint2 cw = uint2(trellis_lane_word(merged[u][o], sh[p * 2u]), trellis_lane_word(merged[u][o], sh[p * 2u + 1u])) & uint2(TRELLIS_WIN_MASK_N(N));\n" ++
                "      const float2 w = trellis_decode2(cw);\n" ++
                "      const uint ai = p & 2u;\n" ++
                "      #pragma clang loop unroll(full)\n      for (uint j = 0u; j < {s}; j++) {{\n" ++
                "        const float2 x = float2((p & 1u) == 0u ? ins[j].xy : ins[j].zw);\n" ++
                "        const float2 sum = fma(x, w, float2(acc[j][o][ai], acc[j][o][ai + 1u]));\n" ++
                "        acc[j][o][ai] = sum.x;\n" ++
                "        acc[j][o][ai + 1u] = sum.y;\n" ++
                "      }}\n" ++
                "    }}\n" ++
                "  }}\n" ++
                "}}\n",
            .{ u_lim, mc, mc, member_ptr, ins_j_load, otpt_cap, mc },
        );
    }
    if (bound_limit) |lim| {
        try out.print(a, "if (tk + {s} >= {s}) break; wp += {s} * OT * PACKED_W;\n", .{ step_sgs, lim, step_sgs });
    } else {
        try out.print(a, "wp += {s} * OT * PACKED_W;\n", .{step_sgs});
    }
}

fn appendGroupEpiloguePartial(out: *std.ArrayList(u8), a: std.mem.Allocator, mc: []const u8, two_tile: bool) !void {
    if (two_tile) {
        try out.print(
            a,
            "#pragma clang loop unroll(full)\nfor (uint j = 0u; j < {s}; j++) {{\n" ++
                "  {{\n    const uint o = tile;\n" ++
                "    float clo = acc[j][0][0] + acc[j][0][1];\n" ++
                "    float chi = acc[j][0][2] + acc[j][0][3];\n" ++
                "    clo += simd_shuffle_xor(clo, 1u);\n" ++
                "    chi += simd_shuffle_xor(chi, 1u);\n" ++
                "    clo += simd_shuffle_xor(clo, 2u);\n" ++
                "    chi += simd_shuffle_xor(chi, 2u);\n" ++
                "    if ((lane & 3u) == 0u) {{\n" ++
                "      partial[((j * uint(OTPT) + o) * SGS + sg) * 16u + pcol] = clo;\n" ++
                "      partial[((j * uint(OTPT) + o) * SGS + sg) * 16u + pcol + 8u] = chi;\n" ++
                "    }}\n" ++
                "  }}\n" ++
                "}}\n",
            .{mc},
        );
        return;
    }
    try out.print(
        a,
        "#pragma clang loop unroll(full)\nfor (uint j = 0u; j < {s}; j++) {{\n" ++
            "  #pragma clang loop unroll(full)\n" ++
            "  for (uint o = 0u; o < OTPT_CAP; o++) {{\n" ++
            "    if (o >= uint(OTPT)) break;\n" ++
            "    float clo = acc[j][o][0] + acc[j][o][1];\n" ++
            "    float chi = acc[j][o][2] + acc[j][o][3];\n" ++
            "    clo += simd_shuffle_xor(clo, 1u);\n" ++
            "    chi += simd_shuffle_xor(chi, 1u);\n" ++
            "    clo += simd_shuffle_xor(clo, 2u);\n" ++
            "    chi += simd_shuffle_xor(chi, 2u);\n" ++
            "    if ((lane & 3u) == 0u) {{\n" ++
            "      partial[((j * uint(OTPT) + o) * SGS + sg) * 16u + pcol] = clo;\n" ++
            "      partial[((j * uint(OTPT) + o) * SGS + sg) * 16u + pcol + 8u] = chi;\n" ++
            "    }}\n" ++
            "  }}\n" ++
            "}}\n",
        .{mc},
    );
}

fn appendGroupEpilogueReduce(out: *std.ArrayList(u8), a: std.mem.Allocator, size: u32, y_at: []const u8, cast: []const u8, trailing_barrier: bool) !void {
    const mj_expr: []const u8 = if (size == 1)
        "members[0]"
    else if (size == 2)
        "(j == 0u ? members[0] : members[1])"
    else
        "members[j]";
    try out.print(
        a,
        "threadgroup_barrier(mem_flags::mem_threadgroup);\n" ++
            "for (uint t = lid; t < 16u * uint(OTPT) * m; t += 128u) {{\n" ++
            "  const uint j = t / (16u * uint(OTPT));\n" ++
            "  const uint o = (t >> 4u) % uint(OTPT);\n" ++
            "  const uint e = t & 15u;\n" ++
            "  const uint mj = {s};\n" ++
            "  float sum = 0.0f;\n" ++
            "  #pragma clang loop unroll(full)\n" ++
            "  for (uint g = 0u; g < SGS; g++) {{\n" ++
            "    sum += partial[((j * uint(OTPT) + o) * SGS + g) * 16u + e];\n" ++
            "  }}\n" ++
            "  {s} = {s}(trellis_out(sum));\n" ++
            "}}\n",
        .{ mj_expr, y_at, cast },
    );
    if (trailing_barrier) try out.appendSlice(a, "threadgroup_barrier(mem_flags::mem_threadgroup);\n");
}

fn appendPairFunnelRung(_: void, out: *std.ArrayList(u8), a: std.mem.Allocator, size: u32, mc: []const u8) !void {
    try out.appendSlice(a, "for (uint tk = c0 + sg; tk < c1; tk += 2u * SGS) {\n");
    try appendGroupFunnelStep(out, a, size, mc, "(pp + j * CHUNK)", false, false, null, "OTPT_CAP", " + o * PACKED_W");
    try out.appendSlice(a, "  pp += 2u * SGS * TILE;\n}\n");
}

fn appendPairEpilogueRung(_: void, out: *std.ArrayList(u8), a: std.mem.Allocator, size: u32, mc: []const u8) !void {
    try appendGroupEpiloguePartial(out, a, mc, false);
    try appendGroupEpilogueReduce(out, a, size, "y[(size_t)(mj * uint(NSPLIT) + split) * (size_t)(ODIM) + (ot + o) * TILE + e]", "", true);
}

/// `PAIR_GEMV_SOURCE`'s lane-funnel arm, grouped to `g` members. Members' prepared inputs are staged one
/// projection and one k chunk at a time, so threadgroup memory stays the single-slot 8 KiB.
pub fn pairGroupedSourceAlloc(alloc: std.mem.Allocator, g: u32) ![:0]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.appendSlice(alloc,
        \\constexpr uint TILE = 16u;
        \\constexpr uint N = uint(NHW);
        \\constexpr uint PACKED_W = N / 2u;
        \\constexpr uint IT = uint(IDIM) / TILE;
        \\constexpr uint OT = uint(ODIM) / TILE;
        \\constexpr uint SGS = 4u;
        \\constexpr uint KSPAN = uint(IDIM) / uint(NSPLIT);
        \\constexpr uint CHUNK_FIT = (4096u / uint(GROUP)) / 128u * 128u;
        \\constexpr uint CHUNK = CHUNK_FIT < KSPAN ? CHUNK_FIT : KSPAN;
        \\#ifdef SUSHI_METALLIB
        \\constexpr uint OTPT_CAP = (uint(GROUP) <= 2u) ? 2u : 1u;
        \\#else
        \\constexpr uint OTPT_CAP = uint(OTPT);
        \\#endif
        \\threadgroup float partial[4 * 16 * OTPT_CAP * uint(GROUP)];
        \\threadgroup half prepared[uint(GROUP) * CHUNK];
        \\const uint ot = uint(threadgroup_position_in_grid.x) * uint(OTPT);
        \\const uint first = uint(threadgroup_position_in_grid.y);
        \\const uint split = uint(threadgroup_position_in_grid.z);
        \\const uint sg = uint(simdgroup_index_in_threadgroup);
        \\const uint lane = uint(thread_index_in_simdgroup);
        \\const uint lid = uint(thread_index_in_threadgroup);
        \\const uint tiles_per_split = (IT + uint(NSPLIT) - 1u) / uint(NSPLIT);
        \\const uint tk0 = split * tiles_per_split;
        \\const uint tk1 = min(tk0 + tiles_per_split, IT);
        \\const float psc = 0.08838834764831845f;
        \\
    ++ GROUP_MEMBERS_SOURCE ++
        \\for (uint proj = 0u; proj < 2u; proj++) {
        \\  const device half *suh = (proj == 0u) ? suhg : suhu;
        \\  const device ushort *trellis = (proj == 0u) ? tg : tu;
        \\  device float *y = (proj == 0u) ? yg : yu;
        \\  float acc[GROUP][OTPT_CAP][4] = {};
        \\  const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * N);
        \\  const device uint *wp = trellis_e + ((size_t)(tk0 + sg) * (size_t)OT + ot) * PACKED_W;
        \\  for (uint c0 = tk0; c0 < tk1; c0 += CHUNK / TILE) {
        \\    const uint c1 = min(c0 + CHUNK / TILE, tk1);
        \\    const uint nb = (c1 - c0) * TILE / 128u;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    for (uint j = 0u; j < m; j++) {
        \\      for (uint blk = sg; blk < nb; blk += SGS) {
        \\        const uint pbase = c0 * TILE + blk * 128u;
        \\        const size_t xr = (size_t)(members[j] / uint(TOPK)) * (size_t)(IDIM) + pbase;
        \\        const size_t sr = (size_t)eid * (size_t)(IDIM) + pbase;
        \\        float4 v = float4(
        \\          float(x[xr + lane]) * float(suh[sr + lane]),
        \\          float(x[xr + lane + 32u]) * float(suh[sr + lane + 32u]),
        \\          float(x[xr + lane + 64u]) * float(suh[sr + lane + 64u]),
        \\          float(x[xr + lane + 96u]) * float(suh[sr + lane + 96u]));
        \\        for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
        \\          const float p0 = simd_shuffle_xor(v.x, bit);
        \\          const float p1 = simd_shuffle_xor(v.y, bit);
        \\          const float p2 = simd_shuffle_xor(v.z, bit);
        \\          const float p3 = simd_shuffle_xor(v.w, bit);
        \\          const bool lower = (lane & bit) == 0u;
        \\          v.x = lower ? v.x + p0 : p0 - v.x;
        \\          v.y = lower ? v.y + p1 : p1 - v.y;
        \\          v.z = lower ? v.z + p2 : p2 - v.z;
        \\          v.w = lower ? v.w + p3 : p3 - v.w;
        \\        }
        \\        const float s0 = v.x + v.y;
        \\        const float s1 = v.x - v.y;
        \\        const float s2 = v.z + v.w;
        \\        const float s3 = v.z - v.w;
        \\        const uint pw = j * CHUNK + blk * 128u;
        \\        prepared[pw + lane] = half((s0 + s2) * psc);
        \\        prepared[pw + lane + 32u] = half((s1 + s3) * psc);
        \\        prepared[pw + lane + 64u] = half((s0 - s2) * psc);
        \\        prepared[pw + lane + 96u] = half((s1 - s3) * psc);
        \\      }
        \\    }
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    const threadgroup half *pp = prepared + sg * TILE;
        \\
    );
    try appendGroupLadder(&out, alloc, g, {}, appendPairFunnelRung);
    try out.appendSlice(alloc, "  }\n");
    try appendGroupLadder(&out, alloc, g, {}, appendPairEpilogueRung);
    try out.appendSlice(alloc, "}\n");
    return out.toOwnedSliceSentinel(alloc, 0);
}

fn appendDownGroupedBody(_: void, out: *std.ArrayList(u8), a: std.mem.Allocator, size: u32, mc: []const u8) !void {
    const single_tile = !(size == 2 and std.mem.eql(u8, mc, "2u"));
    const step_sgs = if (single_tile) "SGS" else "2u * SGS";
    try out.print(
        a,
        "float acc[{s}][OTPT_CAP][4] = {{}};\n" ++
            "const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * N);\n" ++
            "const device uint *wp = trellis_e + ((size_t)sg * (size_t)OT + ot) * PACKED_W;\n" ++
            "const device half *pbase = middle + sg * TILE;\n" ++
            "uint po[{s}];\n#pragma clang loop unroll(full)\nfor (uint j = 0u; j < {s}; j++) po[j] = members[j] * uint(IDIM);\n" ++
            "for (uint tk = sg; tk < IT; tk += {s}) {{\n",
        .{ mc, mc, mc, step_sgs },
    );
    try appendGroupFunnelStep(out, a, size, mc, "(pbase + po[j])", true, single_tile, "IT", "OTPT_CAP", " + o * PACKED_W");
    try out.print(a, "  pbase += {s} * TILE;\n}}\n", .{step_sgs});
    try appendGroupEpiloguePartial(out, a, mc, false);
    try appendGroupEpilogueReduce(out, a, size, "y[(size_t)mj * (size_t)(ODIM) + (ot + o) * TILE + e]", "half", false);
}

fn downGroupedWithAlloc(alloc: std.mem.Allocator, g: u32) ![:0]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.appendSlice(alloc,
        \\constexpr uint TILE = 16u;
        \\constexpr uint N = uint(NHW);
        \\constexpr uint PACKED_W = N / 2u;
        \\constexpr uint IT = uint(IDIM) / TILE;
        \\constexpr uint OT = uint(ODIM) / TILE;
        \\constexpr uint SGS = 4u;
        \\#ifdef SUSHI_METALLIB
        \\constexpr uint OTPT_CAP = (uint(GROUP) <= 2u) ? 2u : 1u;
        \\#else
        \\constexpr uint OTPT_CAP = uint(OTPT);
        \\#endif
        \\threadgroup float partial[4 * 16 * OTPT_CAP * uint(GROUP)];
        \\const uint ot = uint(threadgroup_position_in_grid.x) * uint(OTPT);
        \\const uint first = uint(threadgroup_position_in_grid.y);
        \\const uint sg = uint(simdgroup_index_in_threadgroup);
        \\const uint lane = uint(thread_index_in_simdgroup);
        \\const uint lid = uint(thread_index_in_threadgroup);
        \\
    ++ GROUP_MEMBERS_SOURCE);
    try appendGroupLadder(&out, alloc, g, {}, appendDownGroupedBody);
    return out.toOwnedSliceSentinel(alloc, 0);
}

fn appendGroupSelectRegSource(out: *std.ArrayList(u8), a: std.mem.Allocator, g: u32) !void {
    const m_ty = if (g == 2) "uint2" else "uint4";
    const m_ins = if (g == 2) "members[1] = at;" else "if (m == 1u) members[1] = at; else if (m == 2u) members[2] = at; else members[3] = at;";
    try out.print(
        a,
        "const uint grp_nslots = uint(threadgroups_per_grid.y);\n" ++
            "const uint NW = (grp_nslots + 31u) / 32u;\n" ++
            "const uint eid = uint(slots[first]);\n" ++
            "{s} members = {s}(first);\n" ++
            "uint rank = 0u;\n" ++
            "uint m = 1u;\n" ++
            "for (uint i = 0u; i < NW; i++) {{\n" ++
            "  const bool hit = i * 32u + lane != first && i * 32u + lane < grp_nslots && uint(slots[i * 32u + lane]) == eid;\n" ++
            "  const uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(hit)));\n" ++
            "  const uint below = first >= (i + 1u) * 32u ? 0xffffffffu : (first <= i * 32u ? 0u : (1u << (first - i * 32u)) - 1u);\n" ++
            "  rank += popcount(word & below);\n" ++
            "  if (first < (i + 1u) * 32u && rank % uint(GROUP) != 0u) return;\n" ++
            "  uint rem = word & ~below;\n" ++
            "  while (rem != 0u && m < uint(GROUP)) {{\n" ++
            "    const uint at = i * 32u + ctz(rem);\n" ++
            "    {s}\n" ++
            "    m++;\n" ++
            "    rem &= rem - 1u;\n" ++
            "  }}\n" ++
            "  if (m == uint(GROUP)) break;\n" ++
            "}}\n" ++
            "if (rank % uint(GROUP) != 0u) return;\n" ++
            "const uint prow = (lane & 3u) * 2u;\n" ++
            "const uint pcol = lane >> 2u;\n" ++
            "constexpr uint sh[8] = {{trellis_lane_sh(N, 0u), trellis_lane_sh(N, 1u), trellis_lane_sh(N, 2u), trellis_lane_sh(N, 3u), trellis_lane_sh(N, 4u), trellis_lane_sh(N, 5u), trellis_lane_sh(N, 6u), trellis_lane_sh(N, 7u)}};\n",
        .{ m_ty, m_ty, m_ins },
    );
}

fn appendG24Rung(is_pair: bool, out: *std.ArrayList(u8), a: std.mem.Allocator, size: u32, _: []const u8) !void {
    const tk_base = if (is_pair) "tk0" else "0u";
    const tk_end = if (is_pair) "tk1" else "IT";
    const tk_expr = if (size >= 3) (if (is_pair) "(tk0 + sg)" else "sg") else (if (is_pair) "(tk0 + tk_off)" else "tk_off");
    if (is_pair) try out.appendSlice(a, "for (uint proj = 0u; proj < 2u; proj++) {\n  const device ushort *trellis = (proj == 0u) ? tg : tu;\n  device float *y = (proj == 0u) ? yg : yu;\n");
    try out.appendSlice(a, "const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * N);\n");
    if (size < 3) try out.appendSlice(a, "const uint tk_off = (SGS > 4u) ? (2u * sg) : sg;\n");
    try out.print(a, "const size_t kstep_w = (size_t)OT * PACKED_W;\nconst device uint *wp = trellis_e + ((size_t){s} * (size_t)OT + ot) * PACKED_W;\n", .{tk_expr});
    const idx = if (size == 1) "members[0]" else "mj";
    var store_buf: [256]u8 = undefined;
    const store = if (is_pair)
        std.fmt.bufPrint(&store_buf, "*(device float4 *)(y + (size_t)({s} * uint(NSPLIT) + split) * (size_t)(ODIM) + (ot + o) * TILE + q * 4u) = float4(trellis_out(sum.x), trellis_out(sum.y), trellis_out(sum.z), trellis_out(sum.w));", .{idx}) catch unreachable
    else
        std.fmt.bufPrint(&store_buf, "*(device half4 *)(y + (size_t){s} * (size_t)(ODIM) + (ot + o) * TILE + q * 4u) = half4(trellis_out(sum.x), trellis_out(sum.y), trellis_out(sum.z), trellis_out(sum.w));", .{idx}) catch unreachable;
    if (size == 1) {
        try out.appendSlice(a, "float acc[OTPT_CAP][4] = {};\nconst device half *pp = ");
        if (is_pair) {
            try out.print(a, "prep + ((size_t)members[0] * 2u + (size_t)proj) * uint(IDIM) + {s} * TILE + (lane & 3u) * 4u;\n", .{tk_expr});
        } else {
            try out.appendSlice(a, "middle + (size_t)members[0] * uint(IDIM) + tk_off * TILE + (lane & 3u) * 4u;\n");
        }
        try appendPreparedFunnelSingle(out, a, tk_base, tk_end);
        try appendFastEpilogueSingle(out, a, false, false, store);
    } else {
        try appendPreparedFunnelMulti(out, a, is_pair, size, tk_base, tk_end);
        try appendFastEpilogueMultiReduce(out, a, size, store);
    }
    if (is_pair) try out.appendSlice(a, "if (proj == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);\n}\n");
}

fn g24SourceAlloc(alloc: std.mem.Allocator, g: u32, is_pair: bool) ![:0]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.appendSlice(alloc, "constexpr uint TILE = 16u;\nconstexpr uint N = uint(NHW);\nconstexpr uint PACKED_W = N / 2u;\nconstexpr uint IT = uint(IDIM) / TILE;\nconstexpr uint OT = uint(ODIM) / TILE;\nconstexpr uint SGS = 4u;\n" ++
        "#ifdef SUSHI_METALLIB\nconstexpr uint OTPT_CAP = 2u;\n#else\nconstexpr uint OTPT_CAP = uint(OTPT);\n#endif\n" ++
        "constexpr uint PLANE = 16u * OTPT_CAP * uint(GROUP);\nalignas(16) threadgroup float partial[4 * 16 * OTPT_CAP * uint(GROUP)];\n" ++
        "const uint ot = uint(threadgroup_position_in_grid.x) * uint(OTPT);\nconst uint first = uint(threadgroup_position_in_grid.y);\n");
    if (is_pair) try out.appendSlice(alloc, "const uint split = uint(threadgroup_position_in_grid.z);\n");
    try out.appendSlice(alloc, "const uint sg = uint(simdgroup_index_in_threadgroup);\nconst uint lane = uint(thread_index_in_simdgroup);\nconst uint lid = uint(thread_index_in_threadgroup);\n");
    if (is_pair) try out.appendSlice(alloc, "const uint tiles_per_split = (IT + uint(NSPLIT) - 1u) / uint(NSPLIT);\nconst uint tk0 = split * tiles_per_split;\nconst uint tk1 = min(tk0 + tiles_per_split, IT);\n");
    try appendGroupSelectRegSource(&out, alloc, g);
    try appendGroupLadder(&out, alloc, g, is_pair, appendG24Rung);
    return out.toOwnedSliceSentinel(alloc, 0);
}

/// `DOWN_PREPARED_SOURCE`'s lane-funnel arm, grouped to `g` members; each member reads its own lane-ordered middle.
pub fn downGroupedSourceAlloc(alloc: std.mem.Allocator, g: u32) ![:0]u8 {
    if (g == 2 or g == 4) return g24SourceAlloc(alloc, g, false);
    return downGroupedWithAlloc(alloc, g);
}

/// Shared-NAX (`fz_down_g2_snax` / `fz_down_g4_snax`) down GEMV: unified 4-group `block2` + `NSG` + bank-free `PLANE`.
pub fn downGroupedSnaxSourceAlloc(alloc: std.mem.Allocator, g: u32) ![:0]u8 {
    if (g == 2 or g == 4) return g24SourceAlloc(alloc, g, false);
    return downGroupedWithAlloc(alloc, g);
}

/// The prepared pair kernel's source grouped to bucket `group`, for the rate-grouped chain to rewrite per rate class.
pub fn pairPreparedGroupedTextAlloc(alloc: std.mem.Allocator, group: c_int) ![:0]u8 {
    for (GROUP_BUCKETS) |bucket| {
        if (group == bucket) return pairPreparedGroupedSourceAlloc(alloc, @intCast(bucket));
    }
    return error.BadTrellisGroup;
}

/// `pairPreparedGroupedTextAlloc` with the low-register body chosen on the 64-GPR cliff GPUs.
pub fn pairPreparedGroupedTextForAlloc(alloc: std.mem.Allocator, group: c_int, lowreg: bool) ![:0]u8 {
    if (!lowreg) return pairPreparedGroupedTextAlloc(alloc, group);
    for (GROUP_BUCKETS) |bucket| {
        if (group == bucket) return pairPreparedGroupedLowRegSourceAlloc(alloc, @intCast(bucket));
    }
    return error.BadTrellisGroup;
}

/// The prepared down kernel's source grouped to bucket `group`.
pub fn downPreparedGroupedTextAlloc(alloc: std.mem.Allocator, group: c_int) ![:0]u8 {
    for (GROUP_BUCKETS) |bucket| {
        if (group == bucket) return downGroupedSourceAlloc(alloc, @intCast(bucket));
    }
    return error.BadTrellisGroup;
}

/// A slot's Hadamard-prepared input for both projections, `[slot][gate|up][IDIM]` f16: the values
/// `PAIR_GEMV_SOURCE` otherwise re-derives in every threadgroup of the slot, in lane order.
pub const PAIR_PREP_SOURCE: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint slot = uint(threadgroup_position_in_grid.y);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint eid = uint(slots[slot]);
    \\if (eid >= uint(suhg_shape[0])) return;
    \\const uint pbase = block * 128u;
    \\const size_t xr = (size_t)(slot / uint(TOPK)) * (size_t)(IDIM) + pbase;
    \\const size_t sr = (size_t)eid * (size_t)(IDIM) + pbase;
    \\const float psc = 0.08838834764831845f;
    \\const float x0 = float(x[xr + lane]);
    \\const float x1 = float(x[xr + lane + 32u]);
    \\const float x2 = float(x[xr + lane + 64u]);
    \\const float x3 = float(x[xr + lane + 96u]);
    \\const uint lslot = 
++ src_f16.LANE_ORDER_SLOT ++ ";\n" ++
    \\{
    \\  float4 v = float4(
    \\    x0 * float(suhg[sr + lane]),
    \\    x1 * float(suhg[sr + lane + 32u]),
    \\    x2 * float(suhg[sr + lane + 64u]),
    \\    x3 * float(suhg[sr + lane + 96u]));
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
    \\  const size_t pw = ((size_t)slot * 2u) * (size_t)(IDIM) + pbase + lslot;
    \\  prep[pw] = half((s0 + s2) * psc);
    \\  prep[pw + 32u] = half((s1 + s3) * psc);
    \\  prep[pw + 64u] = half((s0 - s2) * psc);
    \\  prep[pw + 96u] = half((s1 - s3) * psc);
    \\}
    \\{
    \\  float4 v = float4(
    \\    x0 * float(suhu[sr + lane]),
    \\    x1 * float(suhu[sr + lane + 32u]),
    \\    x2 * float(suhu[sr + lane + 64u]),
    \\    x3 * float(suhu[sr + lane + 96u]));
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
    \\  const size_t pw = ((size_t)slot * 2u + 1u) * (size_t)(IDIM) + pbase + lslot;
    \\  prep[pw] = half((s0 + s2) * psc);
    \\  prep[pw + 32u] = half((s1 + s3) * psc);
    \\  prep[pw + 64u] = half((s0 - s2) * psc);
    \\  prep[pw + 96u] = half((s1 - s3) * psc);
    \\}
;

/// `PAIR_GEMV_SOURCE` reading its slot's prepared input from device memory instead of
/// preparing its K span in threadgroup memory; every arm reads the same values in the same order.
pub const PAIR_GEMV_PREPARED_SOURCE: [:0]const u8 = preparedSingleSource(true);

fn appendPairPreparedGroupedBody(two_tile: bool, out: *std.ArrayList(u8), a: std.mem.Allocator, size: u32, mc: []const u8) !void {
    const single_tile = !(size == 2 and std.mem.eql(u8, mc, "2u"));
    const step_sgs = if (single_tile) "SGS" else "2u * SGS";
    const otpt_cap = if (two_tile) "1u" else "OTPT_CAP";
    const w_tile_off = if (two_tile) " + tile * PACKED_W" else " + o * PACKED_W";
    const tile_open = if (two_tile) "\n#pragma clang loop unroll(disable)\nfor (uint tile = 0u; tile < uint(OTPT); tile++) {\n" else "";
    try out.appendSlice(a,
        \\for (uint proj = 0u; proj < 2u; proj++) {
        \\  const device ushort *trellis = (proj == 0u) ? tg : tu;
        \\  device float *y = (proj == 0u) ? yg : yu;
        \\
    );
    try out.print(
        a,
        "  {s}float acc[{s}][{s}][4] = {{}};\n" ++
            "  const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * N);\n" ++
            "  const device uint *wp = trellis_e + ((size_t)(tk0 + sg) * (size_t)OT + ot) * PACKED_W;\n" ++
            "  const device half *pbase = prep + (size_t)proj * uint(IDIM) + (tk0 + sg) * TILE;\n" ++
            "  uint po[{s}];\n  #pragma clang loop unroll(full)\n  for (uint j = 0u; j < {s}; j++) po[j] = members[j] * (2u * uint(IDIM));\n" ++
            "  for (uint tk = tk0 + sg; tk < tk1; tk += {s}) {{\n",
        .{ tile_open, mc, otpt_cap, mc, mc, step_sgs },
    );
    try appendGroupFunnelStep(out, a, size, mc, "(pbase + po[j])", true, single_tile, "tk1", otpt_cap, w_tile_off);
    try out.print(a, "    pbase += {s} * TILE;\n  }}\n", .{step_sgs});
    try appendGroupEpiloguePartial(out, a, mc, two_tile);
    if (two_tile) try out.appendSlice(a, "}\n");
    try appendGroupEpilogueReduce(out, a, size, "y[(size_t)(mj * uint(NSPLIT) + split) * (size_t)(ODIM) + (ot + o) * TILE + e]", "", true);
    try out.appendSlice(a, "}\n");
}

fn pairPreparedGroupedWithAlloc(alloc: std.mem.Allocator, g: u32, two_tile: bool) ![:0]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.appendSlice(alloc,
        \\constexpr uint TILE = 16u;
        \\constexpr uint N = uint(NHW);
        \\constexpr uint PACKED_W = N / 2u;
        \\constexpr uint IT = uint(IDIM) / TILE;
        \\constexpr uint OT = uint(ODIM) / TILE;
        \\constexpr uint SGS = 4u;
        \\#ifdef SUSHI_METALLIB
        \\constexpr uint OTPT_CAP = (uint(GROUP) <= 2u) ? 2u : 1u;
        \\#else
        \\constexpr uint OTPT_CAP = uint(OTPT);
        \\#endif
        \\threadgroup float partial[4 * 16 * OTPT_CAP * uint(GROUP)];
        \\const uint ot = uint(threadgroup_position_in_grid.x) * uint(OTPT);
        \\const uint first = uint(threadgroup_position_in_grid.y);
        \\const uint split = uint(threadgroup_position_in_grid.z);
        \\const uint sg = uint(simdgroup_index_in_threadgroup);
        \\const uint lane = uint(thread_index_in_simdgroup);
        \\const uint lid = uint(thread_index_in_threadgroup);
        \\const uint tiles_per_split = (IT + uint(NSPLIT) - 1u) / uint(NSPLIT);
        \\const uint tk0 = split * tiles_per_split;
        \\const uint tk1 = min(tk0 + tiles_per_split, IT);
        \\
    ++ GROUP_MEMBERS_SOURCE);
    try appendGroupLadder(&out, alloc, g, two_tile, appendPairPreparedGroupedBody);
    return out.toOwnedSliceSentinel(alloc, 0);
}

/// `pairGroupedSourceAlloc` on the prepared input: members read their own prepared rows.
pub fn pairPreparedGroupedSourceAlloc(alloc: std.mem.Allocator, g: u32) ![:0]u8 {
    if (g == 2 or g == 4) return g24SourceAlloc(alloc, g, true);
    return pairPreparedGroupedWithAlloc(alloc, g, false);
}

/// Low-register variant for GPUs with the 64-GPR occupancy cliff (generation 17 / Apple10 and later).
pub fn pairPreparedGroupedLowRegSourceAlloc(alloc: std.mem.Allocator, g: u32) ![:0]u8 {
    return pairPreparedGroupedWithAlloc(alloc, g, g == 2);
}

/// Shared-NAX (`fz_pair_g2_snax` / `fz_pair_g4_snax`) pair GEMV: unified 4-group `block2` + `NSG` + bank-free `PLANE`.
pub fn pairPreparedGroupedSnaxSourceAlloc(alloc: std.mem.Allocator, g: u32) ![:0]u8 {
    if (g == 2 or g == 4) return g24SourceAlloc(alloc, g, true);
    return pairPreparedGroupedWithAlloc(alloc, g, false);
}

pub const CLAMPED_MIDDLE_DOWN_SOURCE: [:0]const u8 = blk: {
    @setEvalBranchQuota(100000);
    const mid_begin = std.mem.indexOf(u8, src_f16.MID_SOURCE, "const float sc =").?;
    const mid_end = std.mem.indexOf(u8, src_f16.MID_SOURCE, "yd[xb + lane]").?;
    const ot = "uint ot = uint(threadgroup_position_in_grid.x);";
    const coop_begin = std.mem.indexOf(u8, INDEXED_COOP_SOURCE, ot).? + ot.len;
    const xb = "const size_t xb = (size_t)slot * (size_t)(IDIM);";
    const coop_xb = std.mem.indexOf(u8, INDEXED_COOP_SOURCE, xb).?;
    const prefix =
        \\threadgroup float partial[4 * 256];
        \\threadgroup half prepared[uint(IDIM)];
        \\{
        \\ const uint slot = threadgroup_position_in_grid.y;
        \\ const uint eid = uint(slots[slot]);
        \\ const ushort lane = thread_index_in_simdgroup;
        \\ for (uint block = simdgroup_index_in_threadgroup; block < uint(IDIM)/128u; block += 4u) {
        \\  const uint base = block * 128u;
        \\  const size_t xb = (size_t)slot * uint(IDIM) + base;
        \\  const size_t sb = (size_t)eid * uint(IDIM) + base;
        \\
    ;
    const bridge =
        \\prepared[base + lane] = half((s0 + s2) * sc);
        \\prepared[base + lane + 32u] = half((s1 + s3) * sc);
        \\prepared[base + lane + 64u] = half((s0 - s2) * sc);
        \\prepared[base + lane + 96u] = half((s1 - s3) * sc);
        \\ }
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\const threadgroup half* x = prepared;
        \\for (uint output_tile = 0; output_tile < uint(OTPT); ++output_tile) {
        \\ uint ot = uint(threadgroup_position_in_grid.x) * uint(OTPT) + output_tile;
        \\
    ;
    break :blk prefix ++ src_f16.MID_SOURCE[mid_begin..mid_end] ++ bridge ++ INDEXED_COOP_SOURCE[coop_begin..coop_xb] ++
        "const size_t xb = 0u;" ++ INDEXED_COOP_SOURCE[coop_xb + xb.len ..] ++ "\n}\n";
};

pub const LANE_PREP_SOURCE: [:0]const u8 = blk: {
    @setEvalBranchQuota(1000000);
    break :blk src_f16.metalReplaceAll(src_f16.TOKEN_PAIR_PREPARE_SOURCE, "[yb + lane", "[yb + " ++ src_f16.LANE_ORDER_SLOT);
};

pub const LANE_PREP_UNSORTED_SOURCE = src_f16.metalReplaceFound(LANE_PREP_SOURCE, "const uint orig = uint(order[slot]);", "const uint orig = slot;");

pub const LANE_PAIR_SOURCE: [:0]const u8 = COOP_PAIR_INPUTS ++ indexedCoopBody("uint split = 0u;", true);

pub const DOWN_LANE_MID_SOURCE = src_f16.metalReplaceAll(src_f16.MID_SOURCE, "yd[xb + lane", "yd[xb + " ++ src_f16.LANE_ORDER_SLOT);

pub const DOWN_LANE_COOP_SOURCE: [:0]const u8 = indexedCoopBody("uint split = uint(threadgroup_position_in_grid.z);", true);

/// One-row decode GEMV body. A threadgroup carries two output tiles and a simdgroup two k-tiles per
/// iteration, so four tile reads are in flight and each input quad serves both tiles. Every output cell
/// keeps its k order (tile sg, sg+4, ...) and the epilogue its r-then-simdgroup sum, so the bytes are the
/// lane kernels'. Three or more tiles per group or k-tiles per iteration spill.
pub const ONE_ROW_COOP_SOURCE: [:0]const u8 = "constexpr bool grouped_rows = false; constexpr uint row_count = 1u; constexpr uint outputs = 2u;\n" ++ COOP_OUTPUTS_SOURCE;

pub const SHARED_ROWS_COOP_SOURCE: [:0]const u8 = "constexpr bool grouped_rows = true; constexpr uint row_count = uint(ROWS); constexpr uint outputs = uint(SHARED_ROWS);\n" ++ COOP_OUTPUTS_SOURCE;

const COOP_OUTPUTS_SOURCE: [:0]const u8 =
    \\threadgroup float partial[(outputs >= 4u ? 1u : outputs) * 4u * 256u];
    \\const uint ot = uint(threadgroup_position_in_grid.x) * (grouped_rows ? 1u : 2u);
    \\const uint slot = uint(threadgroup_position_in_grid.y) * (grouped_rows ? outputs : 1u);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint lid = uint(thread_index_in_threadgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\constexpr uint SGS = 4u;
    \\float acc[outputs][8] = {};
    \\const size_t expert_stride = (size_t)IT * (size_t)OT * (size_t)N;
    \\const device uint* wp = (const device uint*)(trellis + (size_t)uint(slots[slot]) * expert_stride) + ((size_t)sg * (size_t)OT + ot) * PACKED_W;
    \\const device half* xp = x + (size_t)slot * (size_t)(IDIM) + sg * TILE + (lane & 3u) * 4u;
    \\constexpr uint sh[8] = {trellis_lane_sh(N, 0u), trellis_lane_sh(N, 1u), trellis_lane_sh(N, 2u), trellis_lane_sh(N, 3u), trellis_lane_sh(N, 4u), trellis_lane_sh(N, 5u), trellis_lane_sh(N, 6u), trellis_lane_sh(N, 7u)};
    \\for (uint tk = sg; tk < IT; tk += 2u * SGS) {
    \\  trellis_lane_bits<N> merged[2][grouped_rows ? 1 : 2];
    \\  #pragma clang loop unroll(full)
    \\  for (uint u = 0u; u < 2u; u++) {
    \\    #pragma clang loop unroll(full)
    \\    for (uint o = 0u; o < (grouped_rows ? 1u : 2u); o++) {
    \\      merged[u][o] = trellis_lane<N>(wp + u * SGS * OT * PACKED_W + o * PACKED_W, lane);
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (uint u = 0u; u < 2u; u++) {
    \\    if constexpr (grouped_rows) {
    \\      if constexpr (outputs >= 4u) {
    \\        half4 input[outputs];
    \\        #pragma clang loop unroll(full)
    \\        for (uint r = 0u; r < outputs; r++) {
    \\          const uint offset = slot + r < row_count ? r * uint(IDIM) : 0u;
    \\          input[r] = *((const device half4 *)(xp + offset + u * SGS * TILE));
    \\        }
    \\        #pragma clang loop unroll(full)
    \\        for (uint p = 0u; p < 4u; p++) {
    \\          const uint2 cw = uint2(trellis_lane_word(merged[u][0], sh[p * 2u]), trellis_lane_word(merged[u][0], sh[p * 2u + 1u])) & uint2(TRELLIS_WIN_MASK_N(N));
    \\          const float2 w = trellis_decode2(cw);
    \\          #pragma clang loop unroll(full)
    \\          for (uint r = 0u; r < outputs; r++) {
    \\            const half2 in2 = (p & 1u) == 0u ? input[r].xy : input[r].zw;
    \\            acc[r][p * 2u] = fma(float(in2.x), w.x, acc[r][p * 2u]);
    \\            acc[r][p * 2u + 1u] = fma(float(in2.y), w.y, acc[r][p * 2u + 1u]);
    \\          }
    \\        }
    \\      } else {
    \\        float4 input[outputs];
    \\        #pragma clang loop unroll(full)
    \\        for (uint r = 0u; r < outputs; r++) {
    \\          const uint offset = slot + r < row_count ? r * uint(IDIM) : 0u;
    \\          input[r] = float4(*((const device half4 *)(xp + offset + u * SGS * TILE)));
    \\        }
    \\        #pragma clang loop unroll(full)
    \\        for (uint p = 0u; p < 4u; p++) {
    \\          const uint2 cw = uint2(trellis_lane_word(merged[u][0], sh[p * 2u]), trellis_lane_word(merged[u][0], sh[p * 2u + 1u])) & uint2(TRELLIS_WIN_MASK_N(N));
    \\          const float2 w = trellis_decode2(cw);
    \\          #pragma clang loop unroll(full)
    \\          for (uint r = 0u; r < outputs; r++) {
    \\            acc[r][p * 2u] = fma(input[r][(p * 2u) & 3u], w.x, acc[r][p * 2u]);
    \\            acc[r][p * 2u + 1u] = fma(input[r][(p * 2u + 1u) & 3u], w.y, acc[r][p * 2u + 1u]);
    \\          }
    \\        }
    \\      }
    \\    } else {
    \\      const float4 in4 = float4(*((const device half4 *)(xp + u * SGS * TILE)));
    \\      const float ins[8] = {in4.x, in4.y, in4.z, in4.w, in4.x, in4.y, in4.z, in4.w};
    \\      #pragma clang loop unroll(full)
    \\      for (uint o = 0u; o < 2u; o++) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint p = 0u; p < 4u; p++) {
    \\          const uint2 cw = uint2(trellis_lane_word(merged[u][o], sh[p * 2u]), trellis_lane_word(merged[u][o], sh[p * 2u + 1u])) & uint2(TRELLIS_WIN_MASK_N(N));
    \\          const float2 w = trellis_decode2(cw);
    \\          acc[o][p * 2u] = fma(ins[p * 2u], w.x, acc[o][p * 2u]);
    \\          acc[o][p * 2u + 1u] = fma(ins[p * 2u + 1u], w.y, acc[o][p * 2u + 1u]);
    \\        }
    \\      }
    \\    }
    \\  }
    \\  wp += 2u * SGS * OT * PACKED_W;
    \\  xp += 2u * SGS * TILE;
    \\}
    \\const uint prow = (lane & 3u) * 2u;
    \\const uint pcol = lane >> 2u;
    \\uint pos[8];
    \\pos[0] = prow * 16u + pcol;
    \\pos[1] = (prow + 1u) * 16u + pcol;
    \\pos[2] = (prow + 8u) * 16u + pcol;
    \\pos[3] = (prow + 9u) * 16u + pcol;
    \\pos[4] = prow * 16u + pcol + 8u;
    \\pos[5] = (prow + 1u) * 16u + pcol + 8u;
    \\pos[6] = (prow + 8u) * 16u + pcol + 8u;
    \\pos[7] = (prow + 9u) * 16u + pcol + 8u;
    \\if constexpr (outputs >= 4u) {
    \\  for (uint o = 0u; o < outputs; o++) {
    \\    if (o > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint si = 0u; si < 8u; si++) {
    \\      partial[sg * 256u + pos[si]] = acc[o][si];
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (lid < 16u) {
    \\      float sum = 0.0f;
    \\      for (uint r = 0u; r < 16u; r++) {
    \\        for (uint g = 0u; g < SGS; g++) {
    \\          sum += partial[g * 256u + r * 16u + lid];
    \\        }
    \\      }
    \\      const uint row = slot + (grouped_rows ? o : 0u);
    \\      if (!grouped_rows || row < row_count) y[(size_t)row * (size_t)(ODIM) + (ot + (grouped_rows ? 0u : o)) * TILE + lid] = half(trellis_out(sum));
    \\    }
    \\  }
    \\} else {
    \\  for (uint o = 0u; o < outputs; o++) {
    \\    for (uint si = 0u; si < 8u; si++) {
    \\      partial[(o * 4u + sg) * 256u + pos[si]] = acc[o][si];
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (lid < outputs * 16u) {
    \\    const uint o = lid >> 4u;
    \\    const uint c = lid & 15u;
    \\    float sum = 0.0f;
    \\    for (uint r = 0u; r < 16u; r++) {
    \\      for (uint g = 0u; g < SGS; g++) {
    \\        sum += partial[(o * 4u + g) * 256u + r * 16u + c];
    \\      }
    \\    }
    \\    const uint row = slot + (grouped_rows ? o : 0u);
    \\    if (!grouped_rows || row < row_count) y[(size_t)row * (size_t)(ODIM) + (ot + (grouped_rows ? 0u : o)) * TILE + c] = half(trellis_out(sum));
    \\  }
    \\}
;

const COOP_PAIR_INPUTS =
    \\const bool upper = threadgroup_position_in_grid.z != 0u;
    \\const device half* x = upper ? xu : xg;
    \\const device ushort* trellis = upper ? tu : tg;
    \\device half* y = upper ? yu : yg;
    \\
;

pub const ONE_ROW_PAIR_SOURCE: [:0]const u8 = COOP_PAIR_INPUTS ++ ONE_ROW_COOP_SOURCE;

pub const SHARED_ROWS_PAIR_SOURCE: [:0]const u8 = COOP_PAIR_INPUTS ++ SHARED_ROWS_COOP_SOURCE;

test "pairPreparedGroupedSourceAlloc keeps the unrolled two-output-tile body for g == 2" {
    const t = std.testing;
    const src = try pairPreparedGroupedSourceAlloc(t.allocator, 2);
    defer t.allocator.free(src);
    try t.expect(std.mem.indexOf(u8, src, "OTPT_CAP") != null);
    try t.expect(std.mem.indexOf(u8, src, "for (uint tile") == null);
    try t.expect(std.mem.indexOf(u8, src, "trellis_use_p1_4grp") != null);
    const low = try pairPreparedGroupedLowRegSourceAlloc(t.allocator, 2);
    defer t.allocator.free(low);
    try t.expect(std.mem.indexOf(u8, low, "for (uint tile") != null);
}

test "withNsgAlloc rewrites all ten prepared g0/g2/g4 sources cleanly" {
    const t = std.testing;
    const g2d = try downGroupedSourceAlloc(t.allocator, 2);
    defer t.allocator.free(g2d);
    const g2ds = try downGroupedSnaxSourceAlloc(t.allocator, 2);
    defer t.allocator.free(g2ds);
    const g4d = try downGroupedSourceAlloc(t.allocator, 4);
    defer t.allocator.free(g4d);
    const g4ds = try downGroupedSnaxSourceAlloc(t.allocator, 4);
    defer t.allocator.free(g4ds);
    const g2p = try pairPreparedGroupedSourceAlloc(t.allocator, 2);
    defer t.allocator.free(g2p);
    const g2ps = try pairPreparedGroupedSnaxSourceAlloc(t.allocator, 2);
    defer t.allocator.free(g2ps);
    const g4p = try pairPreparedGroupedSourceAlloc(t.allocator, 4);
    defer t.allocator.free(g4p);
    const g4ps = try pairPreparedGroupedSnaxSourceAlloc(t.allocator, 4);
    defer t.allocator.free(g4ps);
    const sources = [_][]const u8{
        DOWN_PREPARED_SOURCE,
        PAIR_GEMV_PREPARED_SOURCE,
        g2d,
        g2ds,
        g4d,
        g4ds,
        g2p,
        g2ps,
        g4p,
        g4ps,
    };
    for (sources) |base| {
        const rt = try withNsgAlloc(t.allocator, base);
        defer t.allocator.free(rt);
        try t.expect(std.mem.indexOf(u8, rt, "uint(NSG)") != null);
        try t.expect(std.mem.indexOf(u8, rt, "SGS_CAP") != null);
        try t.expect(std.mem.indexOf(u8, rt, "constexpr uint SGS = 4u;") == null);
    }
}

test "pairGemvSource and downFusedSource emit Core+Hook call sites cleanly" {
    const t = std.testing;
    const pair_hooked = pairGemvSource(.{ .prep_policy = "PairPrepPolicy" });
    try t.expect(std.mem.indexOf(u8, pair_hooked, "PairPrepPolicy::store_block(") != null);
    try t.expect(std.mem.indexOf(u8, pair_hooked, "PairPrepPolicy::load_tile(") != null);
    try t.expect(std.mem.indexOf(u8, pair_hooked, "for (uint pj = 0u; pj < 2u; pj++) {") != null);
    try t.expect(std.mem.indexOf(u8, pair_hooked, "const uint xb = proj * KSPAN;") != null);

    const split_hooked = pairGemvSource(.{
        .split_proj = true,
        .prep_policy = "PairSplitPrepPolicy",
        .prep_decl = "threadgroup half4 prep_s[320];",
    });
    try t.expect(std.mem.indexOf(u8, split_hooked, "PairSplitPrepPolicy::store_block(") != null);
    try t.expect(std.mem.indexOf(u8, split_hooked, "PairSplitPrepPolicy::load_tile(") != null);
    try t.expect(std.mem.indexOf(u8, split_hooked, "const uint pj = proj;") != null);
    try t.expect(std.mem.indexOf(u8, split_hooked, "const uint xb = 0u;") != null);
    try t.expect(std.mem.indexOf(u8, split_hooked, "threadgroup half4 prep_s[320];") != null);

    const down_hooked = downFusedSource("SwigluClampPolicy");
    try t.expect(std.mem.indexOf(u8, down_hooked, "SwigluClampPolicy::clamp_gate(") != null);
    try t.expect(std.mem.indexOf(u8, down_hooked, "SwigluClampPolicy::clamp_up(") != null);
    try t.expect(std.mem.indexOf(u8, down_hooked, "const float g0 =") == null);

    const mid_hooked = decodeMidSource(true, "SwigluClampPolicy");
    try t.expect(std.mem.indexOf(u8, mid_hooked, "SwigluClampPolicy::clamp_gate(") != null);
    try t.expect(std.mem.indexOf(u8, mid_hooked, "SwigluClampPolicy::clamp_up(") != null);
    try t.expect(std.mem.indexOf(u8, mid_hooked, src_f16.LANE_ORDER_SLOT) != null);

    // Unhooked stock sources remain intact for JIT / legacy callers.
    try t.expect(std.mem.indexOf(u8, PAIR_GEMV_SOURCE, "prepared[pw + lane]") != null);
    try t.expect(std.mem.indexOf(u8, DOWN_FUSED_SOURCE, "const float g0 =") != null);
}
