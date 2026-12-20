//! Pure Metal source templates and comptime generators for EXL3 fused decode GEMV, prepared/grouped
//! decode, lane-ordered cooperative GEMV, one-row/shared-row cooperative GEMV, and clamped middle-down.
//! Imports only `std` and `kernels_source_f16.zig`.
const std = @import("std");
const src_f16 = @import("kernels_source_f16.zig");

/// Member capacities a grouped kernel is built for (comptime-checked against `policy.GROUP_BUCKETS`).
pub const GROUP_BUCKETS = [_]c_int{ 2, 4, 8, 16 };

pub const INDEXED_COOP_SOURCE: [:0]const u8 =
    \\threadgroup float partial[4 * 256];
    \\uint ot = uint(threadgroup_position_in_grid.x);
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
    \\  const float in0 = float(x[xb + tk * TILE + row0]);
    \\  const float in1 = float(x[xb + tk * TILE + row1]);
    \\  const float in2 = float(x[xb + tk * TILE + row2]);
    \\  const float in3 = float(x[xb + tk * TILE + row3]);
    \\  const uint sh[8] = {28u, 24u, 20u, 16u, 12u, 8u, 4u, 0u};
    \\  const float ins[8] = {in0, in1, in2, in3, in0, in1, in2, in3};
    \\  for (uint p = 0u; p < 4u; p++) {
    \\    const uint2 cw = uint2(uint(merged >> sh[p * 2u]), uint(merged >> sh[p * 2u + 1u])) & uint2(EXL3_WIN_MASK_N(N));
    \\    const float2 w = exl3_decode2(cw);
    \\    acc[p * 2u] = fma(ins[p * 2u], w.x, acc[p * 2u]);
    \\    acc[p * 2u + 1u] = fma(ins[p * 2u + 1u], w.y, acc[p * 2u + 1u]);
    \\  }
    \\}
    \\} else {
    \\  for (uint tk = tk0 + sg; tk < tk1; tk += SGS) {
    \\    const device uint* words = trellis_e + ((size_t)tk * (size_t)OT + ot) * PACKED_W;
    \\    const auto merged = exl3_lane<N>(words, lane);
    \\    const float in0 = float(x[xb + tk * TILE + row0]);
    \\    const float in1 = float(x[xb + tk * TILE + row1]);
    \\    const float in2 = float(x[xb + tk * TILE + row2]);
    \\    const float in3 = float(x[xb + tk * TILE + row3]);
    \\    const float ins[8] = {in0, in1, in2, in3, in0, in1, in2, in3};
    \\    for (uint p = 0u; p < 4u; p++) {
    \\      const uint2 cw = uint2(exl3_lane_word(merged, exl3_lane_sh(N, p * 2u)), exl3_lane_word(merged, exl3_lane_sh(N, p * 2u + 1u))) & uint2(EXL3_WIN_MASK_N(N));
    \\      const float2 w = exl3_decode2(cw);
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
    \\  y[(size_t)slot * (size_t)(ODIM) + ot * TILE + lid] = half(exl3_out(sum));
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
;

pub const INDEXED_PAIR_COOP_SOURCE: [:0]const u8 = blk: {
    const split = "uint split = uint(threadgroup_position_in_grid.z);";
    const at = std.mem.indexOf(u8, INDEXED_COOP_SOURCE, split).?;
    const pointers =
        \\const bool upper = threadgroup_position_in_grid.z != 0u;
        \\const device half* x = upper ? xu : xg;
        \\const device ushort* trellis = upper ? tu : tg;
        \\device half* y = upper ? yu : yg;
        \\
    ;
    // Grid Z selects a projection, never a K split. Keep the original loop
    // and four-simdgroup reduction exactly as the standalone kernel.
    break :blk pointers ++ INDEXED_COOP_SOURCE[0..at] ++ "uint split = 0u;" ++ INDEXED_COOP_SOURCE[at + split.len ..];
};

pub const DOWN_FUSED_SOURCE: [:0]const u8 =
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
    \\  const float g0 = (s0 + s2) * sc * float(svhg[sb + lane]);
    \\  const float g1 = (s1 + s3) * sc * float(svhg[sb + lane + 32u]);
    \\  const float g2 = (s0 - s2) * sc * float(svhg[sb + lane + 64u]);
    \\  const float g3 = (s1 - s3) * sc * float(svhg[sb + lane + 96u]);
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
    \\  const float u0 = (s0 + s2) * sc * float(svhu[sb + lane]);
    \\  const float u1 = (s1 + s3) * sc * float(svhu[sb + lane + 32u]);
    \\  const float u2 = (s0 - s2) * sc * float(svhu[sb + lane + 64u]);
    \\  const float u3 = (s1 - s3) * sc * float(svhu[sb + lane + 96u]);
    \\  const float ysig0 = 1 / (1 + exp(abs(g0)));
    \\  const float ysig1 = 1 / (1 + exp(abs(g1)));
    \\  const float ysig2 = 1 / (1 + exp(abs(g2)));
    \\  const float ysig3 = 1 / (1 + exp(abs(g3)));
    \\  const float sig0 = (g0 < 0) ? ysig0 : 1 - ysig0;
    \\  const float sig1 = (g1 < 0) ? ysig1 : 1 - ysig1;
    \\  const float sig2 = (g2 < 0) ? ysig2 : 1 - ysig2;
    \\  const float sig3 = (g3 < 0) ? ysig3 : 1 - ysig3;
    \\  const float silu0 = g0 * sig0;
    \\  const float silu1 = g1 * sig1;
    \\  const float silu2 = g2 * sig2;
    \\  const float silu3 = g3 * sig3;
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
    \\  constexpr uint sh[8] = {exl3_lane_sh(N, 0u), exl3_lane_sh(N, 1u), exl3_lane_sh(N, 2u), exl3_lane_sh(N, 3u), exl3_lane_sh(N, 4u), exl3_lane_sh(N, 5u), exl3_lane_sh(N, 6u), exl3_lane_sh(N, 7u)};
    \\  for (uint tk = tk0 + sg; tk < tk1; tk += 2u * SGS) {
    \\    exl3_lane_bits<N> merged[2][OTPT_CAP];
    \\    #pragma clang loop unroll(full)
    \\    for (uint u = 0u; u < 2u; u++) {
    \\      #pragma clang loop unroll(full)
    \\      for (uint o = 0u; o < OTPT_CAP; o++) {
    \\        if (o >= uint(OTPT)) break;
    \\        const device uint *words = wp + u * SGS * OT * PACKED_W + o * PACKED_W;
    \\        merged[u][o] = exl3_lane<N>(words, lane);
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
    \\          const uint2 cw = uint2(exl3_lane_word(merged[u][o], sh[p * 2u]), exl3_lane_word(merged[u][o], sh[p * 2u + 1u])) & uint2(EXL3_WIN_MASK_N(N));
    \\          const float2 w = exl3_decode2(cw);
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
    \\    const exl3_win wv = exl3_pair_window(lane * 8u + p * 2u, N);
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
    \\      const uint2 cw = uint2((funnel >> frv[p]) & EXL3_WIN_MASK_N(N), funnel & EXL3_WIN_MASK_N(N));
    \\      const float2 w = exl3_decode2(cw);
    \\      const uint ai = p & 2u;
    \\      acc[0][ai] = fma(ins[p * 2u], w.x, acc[0][ai]);
    \\      acc[0][ai + 1u] = fma(ins[p * 2u + 1u], w.y, acc[0][ai + 1u]);
    \\    }
    \\  }
    \\}
    \\#pragma clang loop unroll(full)
    \\for (uint o = 0u; o < OTPT_CAP; o++) {
    \\  if (o >= uint(OTPT)) break;
    \\  float clo = acc[o][0] + acc[o][1];
    \\  float chi = acc[o][2] + acc[o][3];
    \\  clo += simd_shuffle_xor(clo, 1u);
    \\  chi += simd_shuffle_xor(chi, 1u);
    \\  clo += simd_shuffle_xor(clo, 2u);
    \\  chi += simd_shuffle_xor(chi, 2u);
    \\  if ((lane & 3u) == 0u) {
    \\    partial[(o * SGS + sg) * 16u + pcol] = clo;
    \\    partial[(o * SGS + sg) * 16u + pcol + 8u] = chi;
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (lid < 16u * uint(OTPT)) {
    \\  const uint o = lid >> 4u;
    \\  float sum = 0.0f;
    \\  for (uint g = 0u; g < SGS; g++) {
    \\    sum += partial[(o * SGS + g) * 16u + (lid & 15u)];
    \\  }
    \\  y[(size_t)slot * (size_t)(ODIM) + (ot + o) * TILE + (lid & 15u)] = half(exl3_out(sum));
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
;

/// The suh scale + H128 Hadamard that feeds this GEMV is applied here, over the
/// k range this threadgroup owns, rather than in a dispatch of its own: the tile
/// loop then reads its operands from threadgroup memory instead of device.
pub const PAIR_GEMV_SOURCE: [:0]const u8 =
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
    \\threadgroup half prepared[2u * KSPAN];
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
    \\    for (uint pj = 0u; pj < 2u; pj++) {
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
    \\      const uint pw = pj * KSPAN + b * 128u;
    \\      prepared[pw + lane] = half((s0 + s2) * psc);
    \\      prepared[pw + lane + 32u] = half((s1 + s3) * psc);
    \\      prepared[pw + lane + 64u] = half((s0 - s2) * psc);
    \\      prepared[pw + lane + 96u] = half((s1 - s3) * psc);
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
    \\  const uint xb = proj * KSPAN;
    \\  const device ushort *trellis = (proj == 0u) ? tg : tu;
    \\  device float *y = (proj == 0u) ? yg : yu;
    \\  float acc[OTPT_CAP][4] = {};
    \\  const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW);
    \\  if (FUNNEL) {
    \\    // Both k-tiles' words load before either decodes; a k range is whole H128
    \\    // blocks (8 tiles), so the second k-tile of an iteration is always in range.
    \\    const device uint *wp = trellis_e + ((size_t)(tk0 + sg) * (size_t)OT + ot) * PACKED_W;
    \\    const threadgroup half *pp = prepared + xb + sg * TILE;
    \\    constexpr uint sh[8] = {exl3_lane_sh(N, 0u), exl3_lane_sh(N, 1u), exl3_lane_sh(N, 2u), exl3_lane_sh(N, 3u), exl3_lane_sh(N, 4u), exl3_lane_sh(N, 5u), exl3_lane_sh(N, 6u), exl3_lane_sh(N, 7u)};
    \\    for (uint tk = tk0 + sg; tk < tk1; tk += 2u * SGS) {
    \\      exl3_lane_bits<N> merged[2][OTPT_CAP];
    \\      #pragma clang loop unroll(full)
    \\      for (uint u = 0u; u < 2u; u++) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint o = 0u; o < OTPT_CAP; o++) {
    \\          if (o >= uint(OTPT)) break;
    \\          const device uint *words = wp + u * SGS * OT * PACKED_W + o * PACKED_W;
    \\          merged[u][o] = exl3_lane<N>(words, lane);
    \\        }
    \\      }
    \\      #pragma clang loop unroll(full)
    \\      for (uint u = 0u; u < 2u; u++) {
    \\        const float in0 = float(pp[u * SGS * TILE + row0]);
    \\        const float in1 = float(pp[u * SGS * TILE + row1]);
    \\        const float in2 = float(pp[u * SGS * TILE + row2]);
    \\        const float in3 = float(pp[u * SGS * TILE + row3]);
    \\        const float4 ins = float4(in0, in1, in2, in3);
    \\        #pragma clang loop unroll(full)
    \\        for (uint o = 0u; o < OTPT_CAP; o++) {
    \\          if (o >= uint(OTPT)) break;
    \\          #pragma clang loop unroll(full)
    \\          for (uint p = 0u; p < 4u; p++) {
    \\            const uint2 cw = uint2(exl3_lane_word(merged[u][o], sh[p * 2u]), exl3_lane_word(merged[u][o], sh[p * 2u + 1u])) & uint2(EXL3_WIN_MASK_N(N));
    \\            const float2 w = exl3_decode2(cw);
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
    \\      const exl3_win wv = exl3_pair_window(lane * 8u + p * 2u, N);
    \\      w0[p] = wv.i0;
    \\      w1[p] = wv.i1;
    \\      shv[p] = wv.sh;
    \\      frv[p] = wv.fresh;
    \\    }
    \\    for (uint tk = tk0 + sg; tk < tk1; tk += SGS) {
    \\      const device uint *words = trellis_e + ((size_t)tk * (size_t)OT + ot) * PACKED_W;
    \\      const float in0 = float(prepared[xb + (tk - tk0) * TILE + row0]);
    \\      const float in1 = float(prepared[xb + (tk - tk0) * TILE + row1]);
    \\      const float in2 = float(prepared[xb + (tk - tk0) * TILE + row2]);
    \\      const float in3 = float(prepared[xb + (tk - tk0) * TILE + row3]);
    \\      const float ins[8] = {in0, in1, in2, in3, in0, in1, in2, in3};
    \\      for (uint p = 0u; p < 4u; p++) {
    \\        const ulong merged = ((ulong)words[w0[p]] << 32) | (ulong)words[w1[p]];
    \\        const uint funnel = uint(merged >> shv[p]);
    \\        const uint2 cw = uint2((funnel >> frv[p]) & EXL3_WIN_MASK_N(N), funnel & EXL3_WIN_MASK_N(N));
    \\        const float2 w = exl3_decode2(cw);
    \\        const uint ai = p & 2u;
    \\        acc[0][ai] = fma(ins[p * 2u], w.x, acc[0][ai]);
    \\        acc[0][ai + 1u] = fma(ins[p * 2u + 1u], w.y, acc[0][ai + 1u]);
    \\      }
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (uint o = 0u; o < OTPT_CAP; o++) {
    \\    if (o >= uint(OTPT)) break;
    \\    float clo = acc[o][0] + acc[o][1];
    \\    float chi = acc[o][2] + acc[o][3];
    \\    clo += simd_shuffle_xor(clo, 1u);
    \\    chi += simd_shuffle_xor(chi, 1u);
    \\    clo += simd_shuffle_xor(clo, 2u);
    \\    chi += simd_shuffle_xor(chi, 2u);
    \\    if ((lane & 3u) == 0u) {
    \\      partial[(o * SGS + sg) * 16u + pcol] = clo;
    \\      partial[(o * SGS + sg) * 16u + pcol + 8u] = chi;
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (lid < 16u * uint(OTPT)) {
    \\    const uint o = lid >> 4u;
    \\    float sum = 0.0f;
    \\    for (uint g = 0u; g < SGS; g++) {
    \\      sum += partial[(o * SGS + g) * 16u + (lid & 15u)];
    \\    }
    \\    y[(size_t)(slot * uint(NSPLIT) + split) * (size_t)(ODIM) + (ot + o) * TILE + (lid & 15u)] = exl3_out(sum);
    \\  }
    \\  if (proj == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
;

pub const DECODE_MID_LINEAR_SOURCE: [:0]const u8 = blk: {
    @setEvalBranchQuota(200000);
    const start = std.mem.indexOf(u8, DOWN_FUSED_SOURCE, "const float sc =").?;
    const end = start + std.mem.indexOf(u8, DOWN_FUSED_SOURCE[start..], "threadgroup_barrier(mem_flags::mem_threadgroup);").?;
    const head =
        \\const uint slot = uint(threadgroup_position_in_grid.y);
        \\const uint sg = uint(threadgroup_position_in_grid.x);
        \\const uint lane = uint(thread_index_in_simdgroup);
        \\const uint eid = uint(slots[slot]);
        \\constexpr uint SGS = uint(IDIM) / 128u;
    ;
    break :blk head ++ "\n" ++ src_f16.metalReplaceAll(DOWN_FUSED_SOURCE[start..end], "prepared[base", "prepared[(size_t)slot * uint(IDIM) + base");
};

/// `DECODE_MID_LINEAR_SOURCE` writing each 128-block in lane order so `DOWN_PREPARED_SOURCE` and
/// `downGroupedSource` read one device `half4` per lane and k-tile instead of four strided halves.
pub const DECODE_MID_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(DECODE_MID_LINEAR_SOURCE, "base + lane", "base + " ++ src_f16.LANE_ORDER_SLOT);

pub const DOWN_PREPARED_SOURCE: [:0]const u8 = blk: {
    @setEvalBranchQuota(400000);
    const start = std.mem.indexOf(u8, DOWN_FUSED_SOURCE, "const float sc =").?;
    const barrier = "threadgroup_barrier(mem_flags::mem_threadgroup);";
    const end = start + std.mem.indexOf(u8, DOWN_FUSED_SOURCE[start..], barrier).? + barrier.len;
    const head = src_f16.metalReplaceAll(DOWN_FUSED_SOURCE[0..start], "threadgroup half prepared[uint(IDIM)];", "");
    const tail = src_f16.metalReplaceAll(DOWN_FUSED_SOURCE[end..], "const threadgroup half *pp", "const device half *pp");
    break :blk laneQuadReads(head ++ "const device half *prepared = middle + (size_t)slot * uint(IDIM);\n" ++ tail);
};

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
    \\constexpr uint sh[8] = {exl3_lane_sh(N, 0u), exl3_lane_sh(N, 1u), exl3_lane_sh(N, 2u), exl3_lane_sh(N, 3u), exl3_lane_sh(N, 4u), exl3_lane_sh(N, 5u), exl3_lane_sh(N, 6u), exl3_lane_sh(N, 7u)};
    \\
;

/// Member counts a grouped kernel's loops are built for: a block of `m` members runs the smallest
/// rung that holds it, so a lone member or a pair does not feed a wide bucket's idle accumulators.
const GROUP_RUNGS = [_]u32{ 1, 2, 3, 4, 6, 8, 12, 16 };

/// Rungs wider than this decode a weight once and sweep the members over it: every member's
/// four inputs are not live at once.
const GROUP_STASH_ABOVE: u32 = 8;

/// `body(size, mc)` for each rung up to bucket `g`; `mc` is the rung's member count as source text.
fn groupLadder(comptime g: u32, comptime body: fn (comptime u32, comptime []const u8) []const u8) []const u8 {
    @setEvalBranchQuota(1000000);
    comptime var out: []const u8 = "if (m == 1u) {\n" ++ body(1, "1u") ++ "}";
    inline for (GROUP_RUNGS[1..]) |r| {
        if (r < g) out = out ++ std.fmt.comptimePrint(" else if (m <= {d}u) {{\n", .{r}) ++ body(r, std.fmt.comptimePrint("{d}u", .{r})) ++ "}";
    }
    return out ++ " else {\n" ++ body(g, "uint(GROUP)") ++ "}\n";
}

/// One funnel iteration (two k-tiles, `OTPT` output tiles) over `mc` members; `member_ptr`
/// points at member j's inputs for this iteration's first k-tile.
fn groupFunnelStep(comptime size: u32, comptime mc: []const u8, comptime member_ptr: []const u8) []const u8 {
    const loads = "exl3_lane_bits<N> merged[2][OTPT_CAP];\n" ++
        \\if constexpr (exl3_use_p2(N)) {
        \\  uint2 p2raw[2][OTPT_CAP];
        \\  #pragma clang loop unroll(full)
        \\  for (uint u = 0u; u < 2u; u++) {
        \\    #pragma clang loop unroll(full)
        \\    for (uint o = 0u; o < OTPT_CAP; o++) {
        \\      if (o >= uint(OTPT)) break;
        \\      const device uint *words = wp + u * SGS * OT * PACKED_W + o * PACKED_W;
        \\      p2raw[u][o] = exl3_p2_load<N>(words, lane);
        \\    }
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (uint u = 0u; u < 2u; u++) {
        \\    #pragma clang loop unroll(full)
        \\    for (uint o = 0u; o < OTPT_CAP; o++) {
        \\      if (o >= uint(OTPT)) break;
        \\      merged[u][o] = exl3_p2_finish<N>(p2raw[u][o], lane);
        \\    }
        \\  }
        \\} else {
        \\  #pragma clang loop unroll(full)
        \\  for (uint u = 0u; u < 2u; u++) {
        \\    #pragma clang loop unroll(full)
        \\    for (uint o = 0u; o < OTPT_CAP; o++) {
        \\      if (o >= uint(OTPT)) break;
        \\      const device uint *words = wp + u * SGS * OT * PACKED_W + o * PACKED_W;
        \\      merged[u][o] = exl3_lane<N>(words, lane);
        \\    }
        \\  }
        \\}
        \\
    ;
    if (size > GROUP_STASH_ABOVE) return loads ++
        \\float2 wq[2][OTPT_CAP][4];
        \\#pragma clang loop unroll(full)
        \\for (uint u = 0u; u < 2u; u++) {
        \\  #pragma clang loop unroll(full)
        \\  for (uint o = 0u; o < OTPT_CAP; o++) {
        \\    if (o >= uint(OTPT)) break;
        \\    #pragma clang loop unroll(full)
        \\    for (uint p = 0u; p < 4u; p++) {
        \\      wq[u][o][p] = exl3_decode2(uint2(exl3_lane_word(merged[u][o], sh[p * 2u]), exl3_lane_word(merged[u][o], sh[p * 2u + 1u])) & uint2(EXL3_WIN_MASK_N(N)));
        \\    }
        \\  }
        \\}
        \\
    ++ "#pragma clang loop unroll(full)\nfor (uint j = 0u; j < " ++ mc ++ "; j++) {\n  #pragma clang loop unroll(full)\n  for (uint u = 0u; u < 2u; u++) {\n    const auto q = " ++ member_ptr ++ " + u * SGS * TILE;\n" ++
        \\    half ins[4];
        \\    ins[0] = q[prow];
        \\    ins[1] = q[prow + 1u];
        \\    ins[2] = q[prow + 8u];
        \\    ins[3] = q[prow + 9u];
        \\    #pragma clang loop unroll(full)
        \\    for (uint o = 0u; o < OTPT_CAP; o++) {
        \\      if (o >= uint(OTPT)) break;
        \\      #pragma clang loop unroll(full)
        \\      for (uint p = 0u; p < 4u; p++) {
        \\        const uint ai = p & 2u;
        \\        acc[j][o][ai] = fma(float(ins[(p * 2u) & 3u]), wq[u][o][p].x, acc[j][o][ai]);
        \\        acc[j][o][ai + 1u] = fma(float(ins[(p * 2u + 1u) & 3u]), wq[u][o][p].y, acc[j][o][ai + 1u]);
        \\      }
        \\    }
        \\  }
        \\}
        \\wp += 2u * SGS * OT * PACKED_W;
        \\
    ;
    return loads ++
        \\#pragma clang loop unroll(full)
        \\for (uint u = 0u; u < 2u; u++) {
        \\
    ++ "  half4 ins[" ++ mc ++ "];\n  #pragma clang loop unroll(full)\n  for (uint j = 0u; j < " ++ mc ++ "; j++) {\n    const auto q = " ++ member_ptr ++ " + u * SGS * TILE;\n" ++
        \\    ins[j][0] = q[prow];
        \\    ins[j][1] = q[prow + 1u];
        \\    ins[j][2] = q[prow + 8u];
        \\    ins[j][3] = q[prow + 9u];
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (uint o = 0u; o < OTPT_CAP; o++) {
        \\    if (o >= uint(OTPT)) break;
        \\    #pragma clang loop unroll(full)
        \\    for (uint p = 0u; p < 4u; p++) {
        \\      const uint2 cw = uint2(exl3_lane_word(merged[u][o], sh[p * 2u]), exl3_lane_word(merged[u][o], sh[p * 2u + 1u])) & uint2(EXL3_WIN_MASK_N(N));
        \\      const float2 w = exl3_decode2(cw);
        \\      const uint ai = p & 2u;
        \\
    ++ "      #pragma clang loop unroll(full)\n      for (uint j = 0u; j < " ++ mc ++ "; j++) {\n" ++
        \\        const float2 x = float2((p & 1u) == 0u ? ins[j].xy : ins[j].zw);
        \\        const float2 sum = fma(x, w, float2(acc[j][o][ai], acc[j][o][ai + 1u]));
        \\        acc[j][o][ai] = sum.x;
        \\        acc[j][o][ai + 1u] = sum.y;
        \\      }
        \\    }
        \\  }
        \\}
        \\wp += 2u * SGS * OT * PACKED_W;
        \\
    ;
}

/// The single-slot kernels' tile reduction for each of `mc` members, the first `m` stored. `y_at`
/// indexes the output with `mj` (member slot), `o` and `e`, the store's index within its 16-wide tile row.
fn groupEpilogue(comptime size: u32, comptime mc: []const u8, comptime y_at: []const u8, comptime cast: []const u8, comptime trailing_barrier: bool) []const u8 {
    const mj_expr = if (size == 1)
        "members[0]"
    else if (size == 2)
        "(j == 0u ? members[0] : members[1])"
    else
        "members[j]";
    return "#pragma clang loop unroll(full)\nfor (uint j = 0u; j < " ++ mc ++ "; j++) {\n" ++
        \\  #pragma clang loop unroll(full)
        \\  for (uint o = 0u; o < OTPT_CAP; o++) {
        \\    if (o >= uint(OTPT)) break;
        \\    float clo = acc[j][o][0] + acc[j][o][1];
        \\    float chi = acc[j][o][2] + acc[j][o][3];
        \\    clo += simd_shuffle_xor(clo, 1u);
        \\    chi += simd_shuffle_xor(chi, 1u);
        \\    clo += simd_shuffle_xor(clo, 2u);
        \\    chi += simd_shuffle_xor(chi, 2u);
        \\    if ((lane & 3u) == 0u) {
        \\      partial[((j * uint(OTPT) + o) * SGS + sg) * 16u + pcol] = clo;
        \\      partial[((j * uint(OTPT) + o) * SGS + sg) * 16u + pcol + 8u] = chi;
        \\    }
        \\  }
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\for (uint t = lid; t < 16u * uint(OTPT) * m; t += 128u) {
        \\  const uint j = t / (16u * uint(OTPT));
        \\  const uint o = (t >> 4u) % uint(OTPT);
        \\  const uint e = t & 15u;
        \\  const uint mj = 
    ++ mj_expr ++ ";\n" ++
        \\  float sum = 0.0f;
        \\  #pragma clang loop unroll(full)
        \\  for (uint g = 0u; g < SGS; g++) {
        \\    sum += partial[((j * uint(OTPT) + o) * SGS + g) * 16u + e];
        \\  }
        \\
    ++ "  " ++ y_at ++ " = " ++ cast ++ "(exl3_out(sum));\n" ++
        \\}
        \\
    ++ (if (trailing_barrier) "threadgroup_barrier(mem_flags::mem_threadgroup);\n" else "");
}

fn pairFunnelRung(comptime size: u32, comptime mc: []const u8) []const u8 {
    return "for (uint tk = c0 + sg; tk < c1; tk += 2u * SGS) {\n" ++ groupFunnelStep(size, mc, "(pp + j * CHUNK)") ++
        \\  pp += 2u * SGS * TILE;
        \\}
        \\
    ;
}

fn pairEpilogueRung(comptime size: u32, comptime mc: []const u8) []const u8 {
    return groupEpilogue(size, mc, "y[(size_t)(mj * uint(NSPLIT) + split) * (size_t)(ODIM) + (ot + o) * TILE + e]", "", true);
}

/// `PAIR_GEMV_SOURCE`'s lane-funnel arm, grouped to `g` members. Members' prepared inputs are staged one
/// projection and one k chunk at a time, so threadgroup memory stays the single-slot 8 KiB.
pub fn pairGroupedSource(comptime g: u32) [:0]const u8 {
    @setEvalBranchQuota(1000000);
    return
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
    ++ groupLadder(g, pairFunnelRung) ++
        \\  }
        \\
    ++ groupLadder(g, pairEpilogueRung) ++
        \\}
        \\
    ;
}

/// Stop before the final pointer advance so the last expert stays within its allocation
/// for nonzero `sg` or `ot`, while keeping a single counted-loop exit on SNAX raw bodies.
fn boundStride(comptime limit: []const u8, comptime body: []const u8) []const u8 {
    return src_f16.metalReplaceFound(
        body,
        "wp += 2u * SGS * OT * PACKED_W;",
        "wp += (tk + 2u * SGS < " ++ limit ++ ") ? (2u * SGS * OT * PACKED_W) : 0u;",
    );
}

/// Consume one K tile before loading the next (non-SNAX grouped kernels).
fn preparedStep(comptime size: u32, comptime mc: []const u8, comptime limit: []const u8, comptime body: []const u8) []const u8 {
    const replace = src_f16.metalReplaceFound;
    // The last stride can form pointers beyond one-past-end for nonzero sg or ot.
    const bounded = replace(body, "wp += 2u * SGS", "if (tk + 2u * SGS >= " ++ limit ++ ") break; wp += 2u * SGS");
    if (size == 2 and std.mem.eql(u8, mc, "2u")) return bounded;
    const step = replace(bounded, "2u * SGS", "SGS");
    const single = replace(replace(step, "u < 2u", "u < 1u"), "merged[2]", "merged[1]");
    return if (size > GROUP_STASH_ABOVE) replace(single, "wq[2]", "wq[1]") else single;
}

fn downGroupedTemplate(comptime size: u32, comptime mc: []const u8) []const u8 {
    return "float acc[" ++ mc ++ "][OTPT_CAP][4] = {};\n" ++
        \\const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * N);
        \\const device uint *wp = trellis_e + ((size_t)sg * (size_t)OT + ot) * PACKED_W;
        \\const device half *pbase = middle + sg * TILE;
        \\
    ++ "uint po[" ++ mc ++ "];\n#pragma clang loop unroll(full)\nfor (uint j = 0u; j < " ++ mc ++ "; j++) po[j] = members[j] * uint(IDIM);\n" ++
        \\for (uint tk = sg; tk < IT; tk += 2u * SGS) {
        \\
    ++ groupFunnelStep(size, mc, "(pbase + po[j])") ++
        \\  pbase += 2u * SGS * TILE;
        \\}
        \\
    ++ groupEpilogue(size, mc, "y[(size_t)mj * (size_t)(ODIM) + (ot + o) * TILE + e]", "half", false);
}

fn downGroupedRawBody(comptime size: u32, comptime mc: []const u8) []const u8 {
    return boundStride("IT", downGroupedTemplate(size, mc));
}

fn downGroupedBody(comptime size: u32, comptime mc: []const u8) []const u8 {
    return preparedStep(size, mc, "IT", downGroupedTemplate(size, mc));
}

fn downGroupedWith(comptime g: u32, comptime body: fn (comptime u32, comptime []const u8) []const u8) [:0]const u8 {
    @setEvalBranchQuota(1000000);
    return laneQuadReads(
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
    ++ GROUP_MEMBERS_SOURCE ++ groupLadder(g, body));
}

/// `DOWN_PREPARED_SOURCE`'s lane-funnel arm, grouped to `g` members; each member reads its own lane-ordered middle.
pub fn downGroupedSource(comptime g: u32) [:0]const u8 {
    return downGroupedWith(g, downGroupedBody);
}

/// Shared-NAX (`fz_down_g2_snax` / `snaxFour` base) down GEMV: keeps the two-K-tile funnel and
/// simultaneous two-output-tile pass with the bounds-checked stride (`snaxFour` narrows `m >= 2`).
pub fn downGroupedSnaxSource(comptime g: u32) [:0]const u8 {
    return downGroupedWith(g, downGroupedRawBody);
}

/// A decode GEMV source reading its prepared input as one device half4 per lane and k-tile from a
/// lane-ordered buffer instead of four halves; the values and their order are unchanged.
fn laneQuadReads(comptime src: [:0]const u8) [:0]const u8 {
    @setEvalBranchQuota(1000000);
    var out: [:0]const u8 = src;
    for ([_][2][]const u8{
        .{ "pp[u * SGS * TILE + row", "pp + u * SGS * TILE" },
        .{ "prepared[xb + (tk - tk0) * TILE + row", "prepared + xb + (tk - tk0) * TILE" },
        .{ "prepared[tk * TILE + row", "prepared + tk * TILE" },
    }) |r| {
        if (std.mem.indexOf(u8, out, "const float in0 = float(" ++ r[0] ++ "0]);") == null) continue;
        out = src_f16.metalReplaceAll(out, "const float in0 = float(" ++ r[0] ++ "0]);", "const float4 in4 = float4(*((const device half4 *)(" ++ r[1] ++ " + (lane & 3u) * 4u)));\nconst float in0 = in4.x;");
        out = src_f16.metalReplaceFound(out, "const float in1 = float(" ++ r[0] ++ "1]);", "const float in1 = in4.y;");
        out = src_f16.metalReplaceFound(out, "const float in2 = float(" ++ r[0] ++ "2]);", "const float in2 = in4.z;");
        out = src_f16.metalReplaceFound(out, "const float in3 = float(" ++ r[0] ++ "3]);", "const float in3 = in4.w;");
    }
    if (std.mem.indexOf(u8, out, "ins[j][0] = q[prow];") != null) {
        out = src_f16.metalReplaceAll(out, "ins[j][0] = q[prow];", "const half4 in4 = *((const device half4 *)(q + (lane & 3u) * 4u));\n    ins[j][0] = in4.x;");
        out = src_f16.metalReplaceFound(out, "ins[j][1] = q[prow + 1u];", "ins[j][1] = in4.y;");
        out = src_f16.metalReplaceFound(out, "ins[j][2] = q[prow + 8u];", "ins[j][2] = in4.z;");
        out = src_f16.metalReplaceFound(out, "ins[j][3] = q[prow + 9u];", "ins[j][3] = in4.w;");
    }
    if (std.mem.indexOf(u8, out, "ins[0] = q[prow];") != null) {
        out = src_f16.metalReplaceAll(out, "ins[0] = q[prow];", "const half4 in4 = *((const device half4 *)(q + (lane & 3u) * 4u));\n    ins[0] = in4.x;");
        out = src_f16.metalReplaceFound(out, "ins[1] = q[prow + 1u];", "ins[1] = in4.y;");
        out = src_f16.metalReplaceFound(out, "ins[2] = q[prow + 8u];", "ins[2] = in4.z;");
        out = src_f16.metalReplaceFound(out, "ins[3] = q[prow + 9u];", "ins[3] = in4.w;");
    }
    if (std.mem.indexOf(u8, out, "in4") == null) @compileError("no prepared read was rewritten");
    if (std.mem.indexOf(u8, out, "row0]") != null or std.mem.indexOf(u8, out, "q[prow]") != null) @compileError("a prepared read kept the natural layout");
    return out;
}

/// The prepared pair kernel's source grouped to bucket `group`, for the rate-grouped chain to rewrite per rate class.
pub fn pairPreparedGroupedText(group: c_int) ![:0]const u8 {
    inline for (GROUP_BUCKETS) |bucket| {
        if (group == bucket) return comptime pairPreparedGroupedSource(@intCast(bucket));
    }
    return error.BadExl3Group;
}

/// `pairPreparedGroupedText` with the low-register body chosen on the 64-GPR cliff GPUs.
pub fn pairPreparedGroupedTextFor(group: c_int, lowreg: bool) ![:0]const u8 {
    if (!lowreg) return pairPreparedGroupedText(group);
    inline for (GROUP_BUCKETS) |bucket| {
        if (group == bucket) return comptime pairPreparedGroupedLowRegSource(@intCast(bucket));
    }
    return error.BadExl3Group;
}

/// The prepared down kernel's source grouped to bucket `group`.
pub fn downPreparedGroupedText(group: c_int) ![:0]const u8 {
    inline for (GROUP_BUCKETS) |bucket| {
        if (group == bucket) return comptime downGroupedSource(@intCast(bucket));
    }
    return error.BadExl3Group;
}

/// A slot's Hadamard-prepared input for both projections, `[slot][gate|up][IDIM]` f16: the values
/// `PAIR_GEMV_SOURCE` otherwise re-derives in every threadgroup of the slot, in lane order.
pub const PAIR_PREP_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(PAIR_PREP_BODY, "LANE_SLOT", src_f16.LANE_ORDER_SLOT);

const PAIR_PREP_BODY: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint slot = uint(threadgroup_position_in_grid.y);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint eid = uint(slots[slot]);
    \\const uint pbase = block * 128u;
    \\const size_t xr = (size_t)(slot / uint(TOPK)) * (size_t)(IDIM) + pbase;
    \\const size_t sr = (size_t)eid * (size_t)(IDIM) + pbase;
    \\const float psc = 0.08838834764831845f;
    \\const float x0 = float(x[xr + lane]);
    \\const float x1 = float(x[xr + lane + 32u]);
    \\const float x2 = float(x[xr + lane + 64u]);
    \\const float x3 = float(x[xr + lane + 96u]);
    \\const uint lslot = LANE_SLOT;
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
pub const PAIR_GEMV_PREPARED_SOURCE: [:0]const u8 = blk: {
    @setEvalBranchQuota(400000);
    const start = std.mem.indexOf(u8, PAIR_GEMV_SOURCE, "threadgroup half prepared[2u * KSPAN];").?;
    const barrier = "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    const end = start + std.mem.indexOf(u8, PAIR_GEMV_SOURCE[start..], barrier).? + barrier.len;
    const body = PAIR_GEMV_SOURCE[0..start] ++ "const device half *prepared = prep + (size_t)slot * 2u * uint(IDIM) + tk0 * TILE;\n" ++ PAIR_GEMV_SOURCE[end..];
    break :blk laneQuadReads(src_f16.metalReplaceFound(src_f16.metalReplaceFound(body, "const uint xb = proj * KSPAN;", "const uint xb = proj * uint(IDIM);"), "const threadgroup half *pp", "const device half *pp"));
};

fn pairPreparedGroupedTemplate(comptime size: u32, comptime mc: []const u8) []const u8 {
    return
    \\for (uint proj = 0u; proj < 2u; proj++) {
    \\  const device ushort *trellis = (proj == 0u) ? tg : tu;
    \\  device float *y = (proj == 0u) ? yg : yu;
    \\
    ++ "  float acc[" ++ mc ++ "][OTPT_CAP][4] = {};\n" ++
        \\  const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * N);
        \\  const device uint *wp = trellis_e + ((size_t)(tk0 + sg) * (size_t)OT + ot) * PACKED_W;
        \\  const device half *pbase = prep + (size_t)proj * uint(IDIM) + (tk0 + sg) * TILE;
        \\
    ++ "  uint po[" ++ mc ++ "];\n  #pragma clang loop unroll(full)\n  for (uint j = 0u; j < " ++ mc ++ "; j++) po[j] = members[j] * (2u * uint(IDIM));\n" ++
        \\  for (uint tk = tk0 + sg; tk < tk1; tk += 2u * SGS) {
        \\
    ++ groupFunnelStep(size, mc, "(pbase + po[j])") ++
        \\    pbase += 2u * SGS * TILE;
        \\  }
        \\
    ++ groupEpilogue(size, mc, "y[(size_t)(mj * uint(NSPLIT) + split) * (size_t)(ODIM) + (ot + o) * TILE + e]", "", true) ++
        \\}
        \\
    ;
}

fn pairPreparedGroupedRawBody(comptime size: u32, comptime mc: []const u8) []const u8 {
    return boundStride("tk1", pairPreparedGroupedTemplate(size, mc));
}

fn pairPreparedGroupedBody(comptime size: u32, comptime mc: []const u8) []const u8 {
    return preparedStep(size, mc, "tk1", pairPreparedGroupedTemplate(size, mc));
}

/// Reuse one accumulator bank across output tiles. Write each tile to its
/// original partials before the shared barrier.
fn pairTwoTileBody(comptime size: u32, comptime mc: []const u8) []const u8 {
    const body = pairPreparedGroupedBody(size, mc);
    const start = std.mem.indexOf(u8, body, "float acc[").?;
    const end = std.mem.indexOf(u8, body, "threadgroup_barrier(").?;
    const replace = src_f16.metalReplaceFound;
    const tile = replace(body[start..end], "OTPT_CAP", "1u");
    const loads = replace(tile, " + o * PACKED_W", " + tile * PACKED_W");
    const stores = std.mem.indexOf(u8, loads, "    float clo =").?;
    const loop = std.mem.lastIndexOf(u8, loads[0..stores], "  #pragma clang loop unroll(full)").?;
    return body[0..start] ++
        \\
        \\#pragma clang loop unroll(disable)
        \\for (uint tile = 0u; tile < uint(OTPT); tile++) {
        \\
    ++ loads[0..loop] ++ "  {\n    const uint o = tile;\n" ++
        replace(loads[stores..], "acc[j][o]", "acc[j][0]") ++ "}\n" ++ body[end..];
}

fn pairPreparedGroupedWith(comptime g: u32, comptime body: fn (comptime u32, comptime []const u8) []const u8) [:0]const u8 {
    @setEvalBranchQuota(1000000);
    return laneQuadReads(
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
    ++ GROUP_MEMBERS_SOURCE ++ groupLadder(g, body));
}

/// `pairGroupedSource` on the prepared input: members read their own prepared rows.
pub fn pairPreparedGroupedSource(comptime g: u32) [:0]const u8 {
    return pairPreparedGroupedWith(g, pairPreparedGroupedBody);
}

/// Low-register variant for GPUs with the 64-GPR occupancy cliff (generation 17 / Apple10 and later).
pub fn pairPreparedGroupedLowRegSource(comptime g: u32) [:0]const u8 {
    return pairPreparedGroupedWith(g, if (g == 2) pairTwoTileBody else pairPreparedGroupedBody);
}

/// Shared-NAX (`fz_pair_g2_snax` / `snaxFour` base) pair GEMV: keeps the two-K-tile funnel and
/// simultaneous two-output-tile pass with the bounds-checked stride (`snaxFour` narrows `m >= 2`).
pub fn pairPreparedGroupedSnaxSource(comptime g: u32) [:0]const u8 {
    return pairPreparedGroupedWith(g, pairPreparedGroupedRawBody);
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

pub const LANE_PAIR_SOURCE: [:0]const u8 = blk: {
    @setEvalBranchQuota(1000000);
    var body = INDEXED_PAIR_COOP_SOURCE;
    body = src_f16.metalReplaceAll(body, "const float in0 = float(x[xb + tk * TILE + row0]);", "const float4 in4 = float4(*((const device half4 *)(x + xb + tk * TILE + (lane & 3u) * 4u)));\nconst float in0 = in4.x;");
    body = src_f16.metalReplaceAll(body, "const float in1 = float(x[xb + tk * TILE + row1]);", "const float in1 = in4.y;");
    body = src_f16.metalReplaceAll(body, "const float in2 = float(x[xb + tk * TILE + row2]);", "const float in2 = in4.z;");
    body = src_f16.metalReplaceAll(body, "const float in3 = float(x[xb + tk * TILE + row3]);", "const float in3 = in4.w;");
    break :blk body;
};

// Lane-ordered half4 reads for the clamped middle and the down projection.
fn downLaneReads(comptime source: [:0]const u8, comptime space: []const u8) [:0]const u8 {
    @setEvalBranchQuota(1000000);
    var body = source;
    body = src_f16.metalReplaceAll(body, "const float in0 = float(x[xb + tk * TILE + row0]);", "const float4 in4 = float4(*((const " ++ space ++ " half4 *)(x + xb + tk * TILE + (lane & 3u) * 4u)));\nconst float in0 = in4.x;");
    body = src_f16.metalReplaceAll(body, "const float in1 = float(x[xb + tk * TILE + row1]);", "const float in1 = in4.y;");
    body = src_f16.metalReplaceAll(body, "const float in2 = float(x[xb + tk * TILE + row2]);", "const float in2 = in4.z;");
    body = src_f16.metalReplaceAll(body, "const float in3 = float(x[xb + tk * TILE + row3]);", "const float in3 = in4.w;");
    return body;
}

pub const DOWN_LANE_MID_SOURCE = src_f16.metalReplaceAll(src_f16.MID_SOURCE, "yd[xb + lane", "yd[xb + " ++ src_f16.LANE_ORDER_SLOT);

pub const DOWN_LANE_COOP_SOURCE = downLaneReads(INDEXED_COOP_SOURCE, "device");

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
    \\constexpr uint sh[8] = {exl3_lane_sh(N, 0u), exl3_lane_sh(N, 1u), exl3_lane_sh(N, 2u), exl3_lane_sh(N, 3u), exl3_lane_sh(N, 4u), exl3_lane_sh(N, 5u), exl3_lane_sh(N, 6u), exl3_lane_sh(N, 7u)};
    \\for (uint tk = sg; tk < IT; tk += 2u * SGS) {
    \\  exl3_lane_bits<N> merged[2][grouped_rows ? 1 : 2];
    \\  #pragma clang loop unroll(full)
    \\  for (uint u = 0u; u < 2u; u++) {
    \\    #pragma clang loop unroll(full)
    \\    for (uint o = 0u; o < (grouped_rows ? 1u : 2u); o++) {
    \\      merged[u][o] = exl3_lane<N>(wp + u * SGS * OT * PACKED_W + o * PACKED_W, lane);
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
    \\          const uint2 cw = uint2(exl3_lane_word(merged[u][0], sh[p * 2u]), exl3_lane_word(merged[u][0], sh[p * 2u + 1u])) & uint2(EXL3_WIN_MASK_N(N));
    \\          const float2 w = exl3_decode2(cw);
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
    \\          const uint2 cw = uint2(exl3_lane_word(merged[u][0], sh[p * 2u]), exl3_lane_word(merged[u][0], sh[p * 2u + 1u])) & uint2(EXL3_WIN_MASK_N(N));
    \\          const float2 w = exl3_decode2(cw);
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
    \\          const uint2 cw = uint2(exl3_lane_word(merged[u][o], sh[p * 2u]), exl3_lane_word(merged[u][o], sh[p * 2u + 1u])) & uint2(EXL3_WIN_MASK_N(N));
    \\          const float2 w = exl3_decode2(cw);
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
    \\      if (!grouped_rows || row < row_count) y[(size_t)row * (size_t)(ODIM) + (ot + (grouped_rows ? 0u : o)) * TILE + lid] = half(exl3_out(sum));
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
    \\    if (!grouped_rows || row < row_count) y[(size_t)row * (size_t)(ODIM) + (ot + (grouped_rows ? 0u : o)) * TILE + c] = half(exl3_out(sum));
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

test "pairPreparedGroupedSource keeps the unrolled two-output-tile body for g == 2" {
    const t = std.testing;
    const src = comptime pairPreparedGroupedSource(2);
    try t.expect(std.mem.indexOf(u8, src, "OTPT_CAP") != null);
    try t.expect(std.mem.indexOf(u8, src, "for (uint tile") == null);
    const low = comptime pairPreparedGroupedLowRegSource(2);
    try t.expect(std.mem.indexOf(u8, low, "for (uint tile") != null);
}
