//! FP8 block GEMV/dequant/tile MSL kernel sources (src/fp8_block.zig).
//! Pure MSL leaf — zero runtime Metal, MLX, or architecture imports.
const std = @import("std");

pub const E4M3_HEADER =
    \\static inline float4 sushi_e4m3_decode4(uint w) {
    \\    uint lo = ((w & 0x007F007Fu) << 7) | ((w & 0x00800080u) << 8);
    \\    uint hs = w >> 8;
    \\    uint hi = ((hs & 0x007F007Fu) << 7) | ((hs & 0x00800080u) << 8);
    \\    half2 h02 = as_type<half2>(lo) * half2((half)256.0f);
    \\    half2 h13 = as_type<half2>(hi) * half2((half)256.0f);
    \\    return float4(float(h02.x), float(h13.x), float(h02.y), float(h13.y));
    \\}
;
pub const GEOMETRY =
    \\const uint RPR = uint(P0 + P1 + P2);
    \\const uint NROWS = uint(TP) * RPR;
    \\const uint KC = uint(K) / 16u;
    \\const uint KB = uint(K) / 128u;
    \\
;
pub const GEMV_DIRECT_CAP =
    \\#ifdef SUSHI_METALLIB
    \\constexpr int FP8_M_CAP = 8;
    \\constexpr int FP8_NR_CAP = 4;
    \\#else
    \\constexpr int FP8_M_CAP = M;
    \\constexpr int FP8_NR_CAP = NR;
    \\#endif
    \\
;
pub const GEMV_STAGED_CAP =
    \\#ifdef SUSHI_METALLIB
    \\constexpr int FP8_M_CAP = 16;
    \\constexpr int FP8_NR_CAP = 4;
    \\#else
    \\constexpr int FP8_M_CAP = M;
    \\constexpr int FP8_NR_CAP = NR;
    \\#endif
    \\
;
pub const GEMV_HEAD = GEOMETRY ++
    \\uint lane = thread_index_in_simdgroup;
    \\uint row0 = (threadgroup_position_in_grid.x * uint(SGS) + simdgroup_index_in_threadgroup) * uint(NR);
    \\const device uint4* wp[FP8_NR_CAP];
    \\uint srow[FP8_NR_CAP];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < FP8_NR_CAP; ++r) {
    \\  if (r >= NR) break;
    \\  uint o = metal::min(row0 + uint(r), NROWS - 1u);
    \\  uint rank = o / RPR;
    \\  srow[r] = (rank * uint(BPR) + (o - rank * RPR) / 128u) * KB;
    \\  wp[r] = (const device uint4*)(w + (size_t)o * (size_t)K);
    \\}
    \\float acc[FP8_M_CAP][FP8_NR_CAP];
    \\#pragma clang loop unroll(full)
    \\for (int m = 0; m < FP8_M_CAP; ++m) {
    \\  if (m >= M) break;
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < FP8_NR_CAP; ++r) { if (r >= NR) break; acc[m][r] = 0.0f; }
    \\}
    \\
;
pub const GEMV_DIRECT =
    \\for (uint c = lane; c < KC; c += 32u) {
    \\  uint4 wr[FP8_NR_CAP];
    \\  float sc[FP8_NR_CAP];
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < FP8_NR_CAP; ++r) {
    \\    if (r >= NR) break;
    \\    wr[r] = wp[r][c];
    \\    sc[r] = scales[srow[r] + (c >> 3)];
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 4; ++i) {
    \\    float4 wv[FP8_NR_CAP];
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < FP8_NR_CAP; ++r) { if (r >= NR) break; wv[r] = sushi_e4m3_decode4(wr[r][i]) * sc[r]; }
    \\    #pragma clang loop unroll(full)
    \\    for (int m = 0; m < FP8_M_CAP; ++m) {
    \\      if (m >= M) break;
    \\      float4 xv = float4(*((const device vec<T, 4>*)(x + (size_t)m * (size_t)K + c * 16u + uint(i) * 4u)));
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < FP8_NR_CAP; ++r) { if (r >= NR) break; acc[m][r] += dot(xv, wv[r]); }
    \\    }
    \\  }
    \\}
    \\
;
pub const GEMV_STAGED =
    \\threadgroup float xs[FP8_M_CAP * 128 * S];
    \\uint tid = simdgroup_index_in_threadgroup * 32u + lane;
    \\for (uint k0 = 0; k0 < uint(K); k0 += 128u * uint(S)) {
    \\  for (uint i = tid; i < uint(M) * 128u * uint(S); i += 32u * uint(SGS)) {
    \\    uint m = i / (128u * uint(S));
    \\    xs[i] = float(x[(size_t)m * (size_t)K + k0 + (i - m * 128u * uint(S))]);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  #pragma clang loop unroll(full)
    \\  for (int b = 0; b < S; ++b) {
    \\    uint col = k0 + uint(b) * 128u + lane * 4u;
    \\    float4 wv[FP8_NR_CAP];
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < FP8_NR_CAP; ++r) {
    \\      if (r >= NR) break;
    \\      wv[r] = sushi_e4m3_decode4(((const device uint*)wp[r])[col >> 2]) * scales[srow[r] + (col >> 7)];
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int m = 0; m < FP8_M_CAP; ++m) {
    \\      if (m >= M) break;
    \\      float4 xv = *((threadgroup const float4*)(xs + m * 128 * S + b * 128) + lane);
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < FP8_NR_CAP; ++r) { if (r >= NR) break; acc[m][r] += dot(xv, wv[r]); }
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\
;
pub const GEMV_TAIL =
    \\#pragma clang loop unroll(full)
    \\for (int m = 0; m < FP8_M_CAP; ++m) {
    \\  if (m >= M) break;
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < FP8_NR_CAP; ++r) {
    \\    if (r >= NR) break;
    \\    float total = simd_sum(acc[m][r]);
    \\    uint o = row0 + uint(r);
    \\    if (lane == 0u && o < NROWS) {
    \\      uint rank = o / RPR;
    \\      uint local = o - rank * RPR;
    \\
;
pub const GEMV_STORE_1 =
    \\      y[(size_t)m * NROWS + o] = T(total);
    \\    }
    \\  }
    \\}
;
pub const GEMV_STORE_3 =
    \\      if (local < uint(P0)) yq[(size_t)m * (TP * P0) + rank * P0 + local] = T(total);
    \\      else if (local < uint(P0 + P1)) yk[(size_t)m * (TP * P1) + rank * P1 + (local - P0)] = T(total);
    \\      else yv[(size_t)m * (TP * P2) + rank * P2 + (local - P0 - P1)] = T(float(T(total)) * as_type<float>(uint(VSB)));
    \\    }
    \\  }
    \\}
;
pub const DEQUANT_BODY = GEOMETRY ++
    \\uint c = thread_position_in_grid.x;
    \\uint o = thread_position_in_grid.y;
    \\if (c >= KC || o >= NROWS) return;
    \\uint rank = o / RPR;
    \\uint local = o - rank * RPR;
    \\float sc = scales[(rank * uint(BPR) + local / 128u) * KB + (c >> 3)];
    \\uint4 wr = ((const device uint4*)(w + (size_t)o * (size_t)K))[c];
    \\
;
pub const DEQUANT_DST_1 =
    \\device T* dst = y + (size_t)o * (size_t)K;
    \\
;
pub const DEQUANT_DST_3 =
    \\device T* dst = local < uint(P0) ? yq + (size_t)(rank * P0 + local) * (size_t)K
    \\    : local < uint(P0 + P1) ? yk + (size_t)(rank * P1 + local - P0) * (size_t)K
    \\    : yv + (size_t)(rank * P2 + local - P0 - P1) * (size_t)K;
    \\
;
pub const DEQUANT_TAIL =
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < 4; ++i) {
    \\  *((device vec<T, 4>*)(dst + c * 16u + uint(i) * 4u)) = vec<T, 4>(sushi_e4m3_decode4(wr[i]) * sc);
    \\}
;
pub const TILE_HEADER = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n" ++ E4M3_HEADER;
pub const TILE_ROW_TILES = 8;
pub const TILE_BODY = GEOMETRY ++
    \\using namespace mpp::tensor_ops;
    \\constexpr uint NSG = 8u;
    \\constexpr uint BN = 32u;
    \\const uint KCH = uint(K) / NSG;
    \\uint tid = thread_position_in_threadgroup.x;
    \\uint sg = simdgroup_index_in_threadgroup;
    \\uint lane = thread_index_in_simdgroup;
    \\uint n0 = threadgroup_position_in_grid.y * BN;
    \\threadgroup T b_tile[NSG][16 * BN];
    \\threadgroup float partial[NSG][16 * BN];
    \\constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, metal::execution_simdgroup> op;
    \\uint mb = threadgroup_position_in_grid.z * uint(MT) * 16u;
    \\tensor<device T, dextents<int, 2>, tensor_inline> A((device T*)x + (size_t)mb * (size_t)K, dextents<int, 2>{K, MT * 16}, array<int, 2>{1, K});
    \\tensor<threadgroup T, dextents<int, 2>, tensor_inline> B(b_tile[sg], dextents<int, 2>{int(BN), 16}, array<int, 2>{1, int(BN)});
    \\tensor<threadgroup float, dextents<int, 2>, tensor_inline> C(partial[sg], dextents<int, 2>{int(BN), 16}, array<int, 2>{1, int(BN)});
    \\#define SUSHI_FP8_CT op.template get_destination_cooperative_tensor<tensor<device T, extents<int, 16, 16>, tensor_inline>, tensor<threadgroup T, extents<int, 32, 16>, tensor_inline>, float>()
    \\
++ tileRepeat(
    \\auto c$ = SUSHI_FP8_CT;
    \\if (MT > $) { for (uint16_t i = 0; i < c$.get_capacity(); ++i) c$[i] = 0.0f; }
    \\
) ++
    \\uint o_read = metal::min(n0 + lane, NROWS - 1u);
    \\uint rank_read = o_read / RPR;
    \\const device uint4* wrow = (const device uint4*)(w + (size_t)o_read * (size_t)K);
    \\auto srow = scales + (rank_read * uint(BPR) + (o_read - rank_read * RPR) / 128u) * KB;
    \\for (uint k0 = sg * KCH; k0 < (sg + 1u) * KCH; k0 += 16u) {
    \\  uint4 wr = wrow[k0 >> 4];
    \\  float sc = srow[k0 >> 7];
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 4; ++i) {
    \\    float4 v = sushi_e4m3_decode4(wr[i]) * sc;
    \\    b_tile[sg][(i * 4 + 0) * BN + lane] = T(v.x);
    \\    b_tile[sg][(i * 4 + 1) * BN + lane] = T(v.y);
    \\    b_tile[sg][(i * 4 + 2) * BN + lane] = T(v.z);
    \\    b_tile[sg][(i * 4 + 3) * BN + lane] = T(v.w);
    \\  }
    \\  simdgroup_barrier(mem_flags::mem_threadgroup);
    \\  auto tb = B.template slice<32, 16>(0, 0);
    \\
++ tileRepeat(
    \\  if (MT > $) { auto ta = A.template slice<16, 16>(int(k0), $ * 16); op.run(ta, tb, c$); }
    \\
) ++
    \\  simdgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\
;
pub const TILE_REDUCE_HEAD =
    \\if (MT > $) {
    \\  c$.store(C.template slice<32, 16>(0, 0));
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint off = tid; off < 16u * BN; off += 32u * NSG) {
    \\    float acc = ((partial[0][off] + partial[1][off]) + (partial[2][off] + partial[3][off])) +
    \\        ((partial[4][off] + partial[5][off]) + (partial[6][off] + partial[7][off]));
    \\    uint row = mb + $u * 16u + off / BN;
    \\    uint o = n0 + off % BN;
    \\    if (row < uint(M) && o < NROWS) {
    \\      uint rank = o / RPR;
    \\      uint local = o - rank * RPR;
    \\
;
pub const TILE_STORE_1 =
    \\      y[(size_t)row * NROWS + o] = T(acc);
    \\
;
pub const TILE_STORE_3 =
    \\      if (local < uint(P0)) yq[(size_t)row * (TP * P0) + rank * P0 + local] = T(acc);
    \\      else if (local < uint(P0 + P1)) yk[(size_t)row * (TP * P1) + rank * P1 + (local - P0)] = T(acc);
    \\      else yv[(size_t)row * (TP * P2) + rank * P2 + (local - P0 - P1)] = T(float(T(acc)) * as_type<float>(uint(VSB)));
    \\
;
pub const TILE_REDUCE_TAIL =
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\
;
pub fn tileRepeat(comptime text: []const u8) []const u8 {
    comptime {
        @setEvalBranchQuota(100_000);
        // Split once and join per tile: a comptime loop over every byte costs seconds of Sema.
        var pieces: []const []const u8 = &.{};
        var rest = text;
        while (std.mem.indexOfScalar(u8, rest, '$')) |i| : (rest = rest[i + 1 ..]) pieces = pieces ++ .{rest[0..i]};
        var out: []const u8 = "";
        for (0..TILE_ROW_TILES) |t| {
            for (pieces) |p| out = out ++ p ++ &[_]u8{'0' + t};
            out = out ++ rest;
        }
        return out;
    }
}
pub fn tileSource(comptime three: bool) [:0]const u8 {
    comptime {
        const store = if (three) TILE_STORE_3 else TILE_STORE_1;
        const text = TILE_BODY ++ tileRepeat(TILE_REDUCE_HEAD ++ store ++ TILE_REDUCE_TAIL);
        var buf: [text.len:0]u8 = undefined;
        @memcpy(buf[0..text.len], text);
        const final = buf;
        return &final;
    }
}
