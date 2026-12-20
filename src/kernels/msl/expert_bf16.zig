//! BF16 expert MoE MSL kernel sources (src/expert_bf16_kernels.zig).
//! Pure MSL leaf — zero runtime Metal, MLX, or architecture imports.

pub const ROUTE_PACK_SOURCE: [:0]const u8 =
    \\threadgroup uint keys[512];
    \\uint tid = thread_position_in_threadgroup.x;
    \\uint M = uint(M_size);
    \\if (M == 0u || M > 512u) {
    \\  if (tid == 0u && M == 0u) chunks[0] = 0u;
    \\  return;
    \\}
    \\uint P = 1u;
    \\while (P < M) P <<= 1u;
    \\for (uint i = tid; i < P; i += 256u) {
    \\  uint kv = 0xFFFFFFFFu;
    \\  if (i < M) {
    \\    uint e = uint(inds[i]);
    \\    if (e >= uint(EXPERTS)) e = uint(EXPERTS);
    \\    kv = (e << 10) | i;
    \\  }
    \\  keys[i] = kv;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (uint k = 2u; k <= P; k <<= 1u) {
    \\  for (uint j = k >> 1u; j > 0u; j >>= 1u) {
    \\    for (uint i = tid; i < P; i += 256u) {
    \\      uint ixj = i ^ j;
    \\      if (ixj > i) {
    \\        uint a = keys[i];
    \\        uint b = keys[ixj];
    \\        bool asc = (i & k) == 0u;
    \\        if ((asc && a > b) || (!asc && a < b)) {
    \\          keys[i] = b;
    \\          keys[ixj] = a;
    \\        }
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\if (tid == 0u) {
    \\  uint ng = 0u;
    \\  uint i = 0u;
    \\  while (i < M) {
    \\    uint kv = keys[i];
    \\    if (kv == 0xFFFFFFFFu) break;
    \\    uint e = kv >> 10;
    \\    uint sl0 = kv & 1023u;
    \\    uint c = 1u;
    \\    uint sl1 = sl0, sl2 = sl0, sl3 = sl0;
    \\    if (i + 1u < M && keys[i + 1u] != 0xFFFFFFFFu && (keys[i + 1u] >> 10) == e) {
    \\      sl1 = keys[i + 1u] & 1023u;
    \\      c = 2u;
    \\      if (i + 2u < M && keys[i + 2u] != 0xFFFFFFFFu && (keys[i + 2u] >> 10) == e) {
    \\        sl2 = keys[i + 2u] & 1023u;
    \\        c = 3u;
    \\        if (i + 3u < M && keys[i + 3u] != 0xFFFFFFFFu && (keys[i + 3u] >> 10) == e) {
    \\          sl3 = keys[i + 3u] & 1023u;
    \\          c = 4u;
    \\        }
    \\      }
    \\    }
    \\    uint base = ng * 6u;
    \\    chunks[base + 0u] = e;
    \\    chunks[base + 1u] = c;
    \\    chunks[base + 2u] = sl0;
    \\    chunks[base + 3u] = sl1;
    \\    chunks[base + 4u] = sl2;
    \\    chunks[base + 5u] = sl3;
    \\    ng += 1u;
    \\    i += c;
    \\  }
    \\  chunks[M * 6u] = ng;
    \\}
;
pub const RES_GATEUP_GROUPED_SOURCE: [:0]const u8 =
    \\constexpr int TM = 2;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint tile = threadgroup_position_in_grid.x;
    \\const uint g = threadgroup_position_in_grid.z;
    \\const uint M = threadgroups_per_grid.z;
    \\if (g >= chunks[M * 6u]) return;
    \\
    \\const uint row0 = (tile * uint(SGS) + sg) * uint(TM);
    \\if (row0 >= uint(NDIM)) return;
    \\
    \\const uint base = g * 6u;
    \\const uint eid = chunks[base + 0u];
    \\const uint count = chunks[base + 1u];
    \\const uint sl0 = chunks[base + 2u];
    \\const uint sl1 = chunks[base + 3u];
    \\const uint sl2 = chunks[base + 4u];
    \\const uint sl3 = chunks[base + 5u];
    \\if (eid >= uint(EXPERTS)) {
    \\  if (lane == 0u) {
    \\    uint sls[4] = { sl0, sl1, sl2, sl3 };
    \\    for (uint v = 0u; v < count; ++v) {
    \\      device T* hp = h + (size_t)sls[v] * (size_t)NDIM + (size_t)row0;
    \\      hp[0] = T(0);
    \\      if (row0 + 1u < uint(NDIM)) hp[1] = T(0);
    \\    }
    \\  }
    \\  return;
    \\}
    \\
    \\const uint K4 = uint(KDIM) / 4u;
    \\const uint n_iter = K4 / 32u;
    \\const device vec<T, 4>* gp = (const device vec<T, 4>*)gate + (size_t)eid * (size_t)GSTRIDE_4 + (size_t)row0 * (size_t)K4;
    \\const device vec<T, 4>* pp = (const device vec<T, 4>*)up + (size_t)eid * (size_t)USTRIDE_4 + (size_t)row0 * (size_t)K4;
    \\const device vec<T, 4>* xbase = (const device vec<T, 4>*)x;
    \\const size_t r1 = (row0 + 1u < uint(NDIM)) ? (size_t)K4 : 0u;
    \\
    \\if (count == 1u) {
    \\  const device vec<T, 4>* xp0 = xbase + (size_t)(sl0 / uint(TOPK)) * (size_t)K4;
    \\  float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    \\  uint bn = lane;
    \\  for (uint i = 0u; i < n_iter; ++i) {
    \\    float4 xv = float4(xp0[bn]);
    \\    g0 += dot(xv, float4(gp[bn]));
    \\    g1 += dot(xv, float4(gp[r1 + bn]));
    \\    u0 += dot(xv, float4(pp[bn]));
    \\    u1 += dot(xv, float4(pp[r1 + bn]));
    \\    bn += 32u;
    \\  }
    \\  if ((K4 % 32u) != 0u && bn < K4) {
    \\    float4 xv = float4(xp0[bn]);
    \\    g0 += dot(xv, float4(gp[bn]));
    \\    g1 += dot(xv, float4(gp[r1 + bn]));
    \\    u0 += dot(xv, float4(pp[bn]));
    \\    u1 += dot(xv, float4(pp[r1 + bn]));
    \\  }
    \\  g0 = simd_sum(g0); u0 = simd_sum(u0);
    \\  g1 = simd_sum(g1); u1 = simd_sum(u1);
    \\  if (lane == 0u) {
    \\    device T* hp = h + (size_t)sl0 * (size_t)NDIM + (size_t)row0;
    \\    hp[0] = T((g0 / (1.0f + metal::exp(-g0))) * u0);
    \\    if (row0 + 1u < uint(NDIM)) hp[1] = T((g1 / (1.0f + metal::exp(-g1))) * u1);
    \\  }
    \\} else if (count == 2u) {
    \\  const device vec<T, 4>* xp0 = xbase + (size_t)(sl0 / uint(TOPK)) * (size_t)K4;
    \\  const device vec<T, 4>* xp1 = xbase + (size_t)(sl1 / uint(TOPK)) * (size_t)K4;
    \\  float g00 = 0.0f, g01 = 0.0f, g10 = 0.0f, g11 = 0.0f;
    \\  float u00 = 0.0f, u01 = 0.0f, u10 = 0.0f, u11 = 0.0f;
    \\  uint bn = lane;
    \\  for (uint i = 0u; i < n_iter; ++i) {
    \\    float4 x0 = float4(xp0[bn]);
    \\    float4 x1 = float4(xp1[bn]);
    \\    float4 gw0 = float4(gp[bn]);
    \\    g00 += dot(x0, gw0); g10 += dot(x1, gw0);
    \\    float4 gw1 = float4(gp[r1 + bn]);
    \\    g01 += dot(x0, gw1); g11 += dot(x1, gw1);
    \\    float4 uw0 = float4(pp[bn]);
    \\    u00 += dot(x0, uw0); u10 += dot(x1, uw0);
    \\    float4 uw1 = float4(pp[r1 + bn]);
    \\    u01 += dot(x0, uw1); u11 += dot(x1, uw1);
    \\    bn += 32u;
    \\  }
    \\  if ((K4 % 32u) != 0u && bn < K4) {
    \\    float4 x0 = float4(xp0[bn]);
    \\    float4 x1 = float4(xp1[bn]);
    \\    float4 gw0 = float4(gp[bn]);
    \\    g00 += dot(x0, gw0); g10 += dot(x1, gw0);
    \\    float4 gw1 = float4(gp[r1 + bn]);
    \\    g01 += dot(x0, gw1); g11 += dot(x1, gw1);
    \\    float4 uw0 = float4(pp[bn]);
    \\    u00 += dot(x0, uw0); u10 += dot(x1, uw0);
    \\    float4 uw1 = float4(pp[r1 + bn]);
    \\    u01 += dot(x0, uw1); u11 += dot(x1, uw1);
    \\  }
    \\  g00 = simd_sum(g00); u00 = simd_sum(u00);
    \\  g01 = simd_sum(g01); u01 = simd_sum(u01);
    \\  g10 = simd_sum(g10); u10 = simd_sum(u10);
    \\  g11 = simd_sum(g11); u11 = simd_sum(u11);
    \\  if (lane == 0u) {
    \\    device T* hp0 = h + (size_t)sl0 * (size_t)NDIM + (size_t)row0;
    \\    hp0[0] = T((g00 / (1.0f + metal::exp(-g00))) * u00);
    \\    if (row0 + 1u < uint(NDIM)) hp0[1] = T((g01 / (1.0f + metal::exp(-g01))) * u01);
    \\    device T* hp1 = h + (size_t)sl1 * (size_t)NDIM + (size_t)row0;
    \\    hp1[0] = T((g10 / (1.0f + metal::exp(-g10))) * u10);
    \\    if (row0 + 1u < uint(NDIM)) hp1[1] = T((g11 / (1.0f + metal::exp(-g11))) * u11);
    \\  }
    \\} else if (count == 3u) {
    \\  const device vec<T, 4>* xp0 = xbase + (size_t)(sl0 / uint(TOPK)) * (size_t)K4;
    \\  const device vec<T, 4>* xp1 = xbase + (size_t)(sl1 / uint(TOPK)) * (size_t)K4;
    \\  const device vec<T, 4>* xp2 = xbase + (size_t)(sl2 / uint(TOPK)) * (size_t)K4;
    \\  float g_r[3][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    \\  float u_r[3][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    \\  uint bn = lane;
    \\  for (uint i = 0u; i < n_iter; ++i) {
    \\    float4 x0 = float4(xp0[bn]);
    \\    float4 x1 = float4(xp1[bn]);
    \\    float4 x2 = float4(xp2[bn]);
    \\    float4 gw0 = float4(gp[bn]);
    \\    g_r[0][0] += dot(x0, gw0); g_r[1][0] += dot(x1, gw0); g_r[2][0] += dot(x2, gw0);
    \\    float4 gw1 = float4(gp[r1 + bn]);
    \\    g_r[0][1] += dot(x0, gw1); g_r[1][1] += dot(x1, gw1); g_r[2][1] += dot(x2, gw1);
    \\    float4 uw0 = float4(pp[bn]);
    \\    u_r[0][0] += dot(x0, uw0); u_r[1][0] += dot(x1, uw0); u_r[2][0] += dot(x2, uw0);
    \\    float4 uw1 = float4(pp[r1 + bn]);
    \\    u_r[0][1] += dot(x0, uw1); u_r[1][1] += dot(x1, uw1); u_r[2][1] += dot(x2, uw1);
    \\    bn += 32u;
    \\  }
    \\  if ((K4 % 32u) != 0u && bn < K4) {
    \\    float4 x0 = float4(xp0[bn]);
    \\    float4 x1 = float4(xp1[bn]);
    \\    float4 x2 = float4(xp2[bn]);
    \\    float4 gw0 = float4(gp[bn]);
    \\    g_r[0][0] += dot(x0, gw0); g_r[1][0] += dot(x1, gw0); g_r[2][0] += dot(x2, gw0);
    \\    float4 gw1 = float4(gp[r1 + bn]);
    \\    g_r[0][1] += dot(x0, gw1); g_r[1][1] += dot(x1, gw1); g_r[2][1] += dot(x2, gw1);
    \\    float4 uw0 = float4(pp[bn]);
    \\    u_r[0][0] += dot(x0, uw0); u_r[1][0] += dot(x1, uw0); u_r[2][0] += dot(x2, uw0);
    \\    float4 uw1 = float4(pp[r1 + bn]);
    \\    u_r[0][1] += dot(x0, uw1); u_r[1][1] += dot(x1, uw1); u_r[2][1] += dot(x2, uw1);
    \\  }
    \\  uint sls[3] = { sl0, sl1, sl2 };
    \\  #pragma clang loop unroll(full)
    \\  for (int v = 0; v < 3; ++v) {
    \\    float ag0 = simd_sum(g_r[v][0]); float au0 = simd_sum(u_r[v][0]);
    \\    float ag1 = simd_sum(g_r[v][1]); float au1 = simd_sum(u_r[v][1]);
    \\    if (lane == 0u) {
    \\      device T* hp = h + (size_t)sls[v] * (size_t)NDIM + (size_t)row0;
    \\      hp[0] = T((ag0 / (1.0f + metal::exp(-ag0))) * au0);
    \\      if (row0 + 1u < uint(NDIM)) hp[1] = T((ag1 / (1.0f + metal::exp(-ag1))) * au1);
    \\    }
    \\  }
    \\} else {
    \\  const device vec<T, 4>* xp0 = xbase + (size_t)(sl0 / uint(TOPK)) * (size_t)K4;
    \\  const device vec<T, 4>* xp1 = xbase + (size_t)(sl1 / uint(TOPK)) * (size_t)K4;
    \\  const device vec<T, 4>* xp2 = xbase + (size_t)(sl2 / uint(TOPK)) * (size_t)K4;
    \\  const device vec<T, 4>* xp3 = xbase + (size_t)(sl3 / uint(TOPK)) * (size_t)K4;
    \\  float g_r[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    \\  float u_r[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    \\  uint bn = lane;
    \\  for (uint i = 0u; i < n_iter; ++i) {
    \\    float4 x0 = float4(xp0[bn]);
    \\    float4 x1 = float4(xp1[bn]);
    \\    float4 x2 = float4(xp2[bn]);
    \\    float4 x3 = float4(xp3[bn]);
    \\    float4 gw0 = float4(gp[bn]);
    \\    g_r[0][0] += dot(x0, gw0); g_r[1][0] += dot(x1, gw0); g_r[2][0] += dot(x2, gw0); g_r[3][0] += dot(x3, gw0);
    \\    float4 gw1 = float4(gp[r1 + bn]);
    \\    g_r[0][1] += dot(x0, gw1); g_r[1][1] += dot(x1, gw1); g_r[2][1] += dot(x2, gw1); g_r[3][1] += dot(x3, gw1);
    \\    float4 uw0 = float4(pp[bn]);
    \\    u_r[0][0] += dot(x0, uw0); u_r[1][0] += dot(x1, uw0); u_r[2][0] += dot(x2, uw0); u_r[3][0] += dot(x3, uw0);
    \\    float4 uw1 = float4(pp[r1 + bn]);
    \\    u_r[0][1] += dot(x0, uw1); u_r[1][1] += dot(x1, uw1); u_r[2][1] += dot(x2, uw1); u_r[3][1] += dot(x3, uw1);
    \\    bn += 32u;
    \\  }
    \\  if ((K4 % 32u) != 0u && bn < K4) {
    \\    float4 x0 = float4(xp0[bn]);
    \\    float4 x1 = float4(xp1[bn]);
    \\    float4 x2 = float4(xp2[bn]);
    \\    float4 x3 = float4(xp3[bn]);
    \\    float4 gw0 = float4(gp[bn]);
    \\    g_r[0][0] += dot(x0, gw0); g_r[1][0] += dot(x1, gw0); g_r[2][0] += dot(x2, gw0); g_r[3][0] += dot(x3, gw0);
    \\    float4 gw1 = float4(gp[r1 + bn]);
    \\    g_r[0][1] += dot(x0, gw1); g_r[1][1] += dot(x1, gw1); g_r[2][1] += dot(x2, gw1); g_r[3][1] += dot(x3, gw1);
    \\    float4 uw0 = float4(pp[bn]);
    \\    u_r[0][0] += dot(x0, uw0); u_r[1][0] += dot(x1, uw0); u_r[2][0] += dot(x2, uw0); u_r[3][0] += dot(x3, uw0);
    \\    float4 uw1 = float4(pp[r1 + bn]);
    \\    u_r[0][1] += dot(x0, uw1); u_r[1][1] += dot(x1, uw1); u_r[2][1] += dot(x2, uw1); u_r[3][1] += dot(x3, uw1);
    \\  }
    \\  uint sls[4] = { sl0, sl1, sl2, sl3 };
    \\  #pragma clang loop unroll(full)
    \\  for (int v = 0; v < 4; ++v) {
    \\    float ag0 = simd_sum(g_r[v][0]); float au0 = simd_sum(u_r[v][0]);
    \\    float ag1 = simd_sum(g_r[v][1]); float au1 = simd_sum(u_r[v][1]);
    \\    if (lane == 0u) {
    \\      device T* hp = h + (size_t)sls[v] * (size_t)NDIM + (size_t)row0;
    \\      hp[0] = T((ag0 / (1.0f + metal::exp(-ag0))) * au0);
    \\      if (row0 + 1u < uint(NDIM)) hp[1] = T((ag1 / (1.0f + metal::exp(-ag1))) * au1);
    \\    }
    \\  }
    \\}
;
pub const RES_DOWN_GROUPED_SOURCE: [:0]const u8 =
    \\constexpr int TM = 4;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint tile = threadgroup_position_in_grid.x;
    \\const uint g = threadgroup_position_in_grid.z;
    \\const uint M = threadgroups_per_grid.z;
    \\if (g >= chunks[M * 6u]) return;
    \\
    \\const uint row0 = (tile * uint(SGS) + sg) * uint(TM);
    \\if (row0 >= uint(NDIM)) return;
    \\
    \\const uint base = g * 6u;
    \\const uint eid = chunks[base + 0u];
    \\const uint count = chunks[base + 1u];
    \\const uint sl0 = chunks[base + 2u];
    \\const uint sl1 = chunks[base + 3u];
    \\const uint sl2 = chunks[base + 4u];
    \\const uint sl3 = chunks[base + 5u];
    \\if (eid >= uint(EXPERTS)) {
    \\  if (lane == 0u) {
    \\    uint sls[4] = { sl0, sl1, sl2, sl3 };
    \\    for (uint v = 0u; v < count; ++v) {
    \\      device T* op = out + (size_t)sls[v] * (size_t)NDIM + (size_t)row0;
    \\      #pragma clang loop unroll(full)
    \\      for (int tm = 0; tm < TM; ++tm) {
    \\        if (row0 + uint(tm) < uint(NDIM)) op[tm] = T(0);
    \\      }
    \\    }
    \\  }
    \\  return;
    \\}
    \\
    \\const uint K4 = uint(KDIM) / 4u;
    \\const uint n_iter = K4 / 32u;
    \\const device vec<T, 4>* dp = (const device vec<T, 4>*)down + (size_t)eid * (size_t)DSTRIDE_4 + (size_t)row0 * (size_t)K4;
    \\const device vec<T, 4>* hbase = (const device vec<T, 4>*)h;
    \\size_t roff[TM];
    \\#pragma clang loop unroll(full)
    \\for (int tm = 0; tm < TM; ++tm) roff[tm] = (row0 + uint(tm) < uint(NDIM)) ? (size_t)tm * (size_t)K4 : 0u;
    \\
    \\if (count == 1u) {
    \\  const device vec<T, 4>* hp0 = hbase + (size_t)sl0 * (size_t)K4;
    \\  float acc[TM] = {0.0f, 0.0f, 0.0f, 0.0f};
    \\  uint bn = lane;
    \\  for (uint i = 0u; i < n_iter; ++i) {
    \\    float4 h0 = float4(hp0[bn]);
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm) acc[tm] += dot(h0, float4(dp[roff[tm] + bn]));
    \\    bn += 32u;
    \\  }
    \\  if ((K4 % 32u) != 0u && bn < K4) {
    \\    float4 h0 = float4(hp0[bn]);
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm) acc[tm] += dot(h0, float4(dp[roff[tm] + bn]));
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int tm = 0; tm < TM; ++tm) {
    \\    float s_acc = simd_sum(acc[tm]);
    \\    if (lane == 0u && row0 + uint(tm) < uint(NDIM)) out[(size_t)sl0 * (size_t)NDIM + (size_t)(row0 + uint(tm))] = T(s_acc);
    \\  }
    \\} else if (count == 2u) {
    \\  const device vec<T, 4>* hp0 = hbase + (size_t)sl0 * (size_t)K4;
    \\  const device vec<T, 4>* hp1 = hbase + (size_t)sl1 * (size_t)K4;
    \\  float acc[2][TM] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    \\  uint bn = lane;
    \\  for (uint i = 0u; i < n_iter; ++i) {
    \\    float4 h0 = float4(hp0[bn]);
    \\    float4 h1 = float4(hp1[bn]);
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm) {
    \\      float4 dv = float4(dp[roff[tm] + bn]);
    \\      acc[0][tm] += dot(h0, dv);
    \\      acc[1][tm] += dot(h1, dv);
    \\    }
    \\    bn += 32u;
    \\  }
    \\  if ((K4 % 32u) != 0u && bn < K4) {
    \\    float4 h0 = float4(hp0[bn]);
    \\    float4 h1 = float4(hp1[bn]);
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm) {
    \\      float4 dv = float4(dp[roff[tm] + bn]);
    \\      acc[0][tm] += dot(h0, dv);
    \\      acc[1][tm] += dot(h1, dv);
    \\    }
    \\  }
    \\  uint sls[2] = { sl0, sl1 };
    \\  #pragma clang loop unroll(full)
    \\  for (int v = 0; v < 2; ++v) {
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm) {
    \\      float s_acc = simd_sum(acc[v][tm]);
    \\      if (lane == 0u && row0 + uint(tm) < uint(NDIM)) out[(size_t)sls[v] * (size_t)NDIM + (size_t)(row0 + uint(tm))] = T(s_acc);
    \\    }
    \\  }
    \\} else if (count == 3u) {
    \\  const device vec<T, 4>* hp0 = hbase + (size_t)sl0 * (size_t)K4;
    \\  const device vec<T, 4>* hp1 = hbase + (size_t)sl1 * (size_t)K4;
    \\  const device vec<T, 4>* hp2 = hbase + (size_t)sl2 * (size_t)K4;
    \\  float acc[3][TM] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    \\  uint bn = lane;
    \\  for (uint i = 0u; i < n_iter; ++i) {
    \\    float4 h0 = float4(hp0[bn]);
    \\    float4 h1 = float4(hp1[bn]);
    \\    float4 h2 = float4(hp2[bn]);
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm) {
    \\      float4 dv = float4(dp[roff[tm] + bn]);
    \\      acc[0][tm] += dot(h0, dv);
    \\      acc[1][tm] += dot(h1, dv);
    \\      acc[2][tm] += dot(h2, dv);
    \\    }
    \\    bn += 32u;
    \\  }
    \\  if ((K4 % 32u) != 0u && bn < K4) {
    \\    float4 h0 = float4(hp0[bn]);
    \\    float4 h1 = float4(hp1[bn]);
    \\    float4 h2 = float4(hp2[bn]);
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm) {
    \\      float4 dv = float4(dp[roff[tm] + bn]);
    \\      acc[0][tm] += dot(h0, dv);
    \\      acc[1][tm] += dot(h1, dv);
    \\      acc[2][tm] += dot(h2, dv);
    \\    }
    \\  }
    \\  uint sls[3] = { sl0, sl1, sl2 };
    \\  #pragma clang loop unroll(full)
    \\  for (int v = 0; v < 3; ++v) {
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm) {
    \\      float s_acc = simd_sum(acc[v][tm]);
    \\      if (lane == 0u && row0 + uint(tm) < uint(NDIM)) out[(size_t)sls[v] * (size_t)NDIM + (size_t)(row0 + uint(tm))] = T(s_acc);
    \\    }
    \\  }
    \\} else {
    \\  const device vec<T, 4>* hp0 = hbase + (size_t)sl0 * (size_t)K4;
    \\  const device vec<T, 4>* hp1 = hbase + (size_t)sl1 * (size_t)K4;
    \\  const device vec<T, 4>* hp2 = hbase + (size_t)sl2 * (size_t)K4;
    \\  const device vec<T, 4>* hp3 = hbase + (size_t)sl3 * (size_t)K4;
    \\  float acc[4][TM] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    \\  uint bn = lane;
    \\  for (uint i = 0u; i < n_iter; ++i) {
    \\    float4 h0 = float4(hp0[bn]);
    \\    float4 h1 = float4(hp1[bn]);
    \\    float4 h2 = float4(hp2[bn]);
    \\    float4 h3 = float4(hp3[bn]);
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm) {
    \\      float4 dv = float4(dp[roff[tm] + bn]);
    \\      acc[0][tm] += dot(h0, dv);
    \\      acc[1][tm] += dot(h1, dv);
    \\      acc[2][tm] += dot(h2, dv);
    \\      acc[3][tm] += dot(h3, dv);
    \\    }
    \\    bn += 32u;
    \\  }
    \\  if ((K4 % 32u) != 0u && bn < K4) {
    \\    float4 h0 = float4(hp0[bn]);
    \\    float4 h1 = float4(hp1[bn]);
    \\    float4 h2 = float4(hp2[bn]);
    \\    float4 h3 = float4(hp3[bn]);
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm) {
    \\      float4 dv = float4(dp[roff[tm] + bn]);
    \\      acc[0][tm] += dot(h0, dv);
    \\      acc[1][tm] += dot(h1, dv);
    \\      acc[2][tm] += dot(h2, dv);
    \\      acc[3][tm] += dot(h3, dv);
    \\    }
    \\  }
    \\  uint sls[4] = { sl0, sl1, sl2, sl3 };
    \\  #pragma clang loop unroll(full)
    \\  for (int v = 0; v < 4; ++v) {
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm) {
    \\      float s_acc = simd_sum(acc[v][tm]);
    \\      if (lane == 0u && row0 + uint(tm) < uint(NDIM)) out[(size_t)sls[v] * (size_t)NDIM + (size_t)(row0 + uint(tm))] = T(s_acc);
    \\    }
    \\  }
    \\}
;
pub const WEIGHTED_SUM_SOURCE: [:0]const u8 =
    \\uint idx = thread_position_in_grid.x;
    \\uint r = thread_position_in_grid.y;
    \\uint n4 = uint(NDIM) / 4u;
    \\if (idx >= n4) return;
    \\const device vec<T, 4>* dbase = (const device vec<T, 4>*)(down_tmp + (size_t)r * (size_t)TOPK * (size_t)NDIM) + idx;
    \\float4 acc = float4(0.0f);
    \\for (uint k = 0u; k < uint(TOPK); ++k) {
    \\  float wk = float(weights[r * uint(TOPK) + k]);
    \\  acc += wk * float4(dbase[(size_t)k * (size_t)n4]);
    \\}
    \\((device vec<T, 4>*)(y + (size_t)r * (size_t)NDIM))[idx] = vec<T, 4>(acc);
;
pub const RES_GATEUP_SOURCE: [:0]const u8 =
    \\constexpr int TM = 4;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint tile = threadgroup_position_in_grid.x;
    \\const uint pair = threadgroup_position_in_grid.z;
    \\const uint row0 = (tile * uint(SGS) + sg) * uint(TM);
    \\if (row0 >= uint(NDIM)) return;
    \\const uint r = pair / uint(TOPK);
    \\const uint eid = uint(inds[pair]);
    \\if (eid >= uint(EXPERTS)) {
    \\  if (lane == 0u) {
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm) {
    \\      if (row0 + uint(tm) < uint(NDIM)) h[(size_t)pair * (size_t)NDIM + (size_t)(row0 + uint(tm))] = T(0);
    \\    }
    \\  }
    \\  return;
    \\}
    \\const uint K4 = uint(KDIM) / 4u;
    \\const uint n_iter = K4 / 32u;
    \\const device vec<T, 4>* gp = (const device vec<T, 4>*)gate + (size_t)eid * (size_t)GSTRIDE_4 + (size_t)row0 * (size_t)K4;
    \\const device vec<T, 4>* pp = (const device vec<T, 4>*)up + (size_t)eid * (size_t)USTRIDE_4 + (size_t)row0 * (size_t)K4;
    \\const device vec<T, 4>* xp = (const device vec<T, 4>*)x + (size_t)r * (size_t)K4;
    \\size_t roff[TM];
    \\#pragma clang loop unroll(full)
    \\for (int tm = 0; tm < TM; ++tm) roff[tm] = (row0 + uint(tm) < uint(NDIM)) ? (size_t)tm * (size_t)K4 : 0u;
    \\float g_res[TM] = {0.0f, 0.0f, 0.0f, 0.0f};
    \\float u_res[TM] = {0.0f, 0.0f, 0.0f, 0.0f};
    \\uint bn = lane;
    \\for (uint i = 0u; i < n_iter; ++i) {
    \\  float4 xv = float4(xp[bn]);
    \\  #pragma clang loop unroll(full)
    \\  for (int tm = 0; tm < TM; ++tm) g_res[tm] += dot(xv, float4(gp[roff[tm] + bn]));
    \\  #pragma clang loop unroll(full)
    \\  for (int tm = 0; tm < TM; ++tm) u_res[tm] += dot(xv, float4(pp[roff[tm] + bn]));
    \\  bn += 32u;
    \\}
    \\if ((K4 % 32u) != 0u && bn < K4) {
    \\  float4 xv = float4(xp[bn]);
    \\  #pragma clang loop unroll(full)
    \\  for (int tm = 0; tm < TM; ++tm) g_res[tm] += dot(xv, float4(gp[roff[tm] + bn]));
    \\  #pragma clang loop unroll(full)
    \\  for (int tm = 0; tm < TM; ++tm) u_res[tm] += dot(xv, float4(pp[roff[tm] + bn]));
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int tm = 0; tm < TM; ++tm) {
    \\  float ag = simd_sum(g_res[tm]);
    \\  float au = simd_sum(u_res[tm]);
    \\  if (lane == 0u && row0 + uint(tm) < uint(NDIM)) {
    \\    float act = ag / (1.0f + metal::exp(-ag));
    \\    h[(size_t)pair * (size_t)NDIM + (size_t)(row0 + uint(tm))] = T(act * au);
    \\  }
    \\}
;
pub const DOWNRED_REG_SOURCE: [:0]const u8 =
    \\constexpr int TM = 4;
    \\threadgroup float partial[32 * TM];
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint tile = threadgroup_position_in_grid.x;
    \\const uint r = threadgroup_position_in_grid.z;
    \\const uint K4 = uint(KDIM) / 4u;
    \\const uint n_iter = K4 / 32u;
    \\const device vec<T, 4>* hbase = (const device vec<T, 4>*)h + (size_t)r * (size_t)TOPK * (size_t)K4;
    \\const device vec<T, 4>* dbase = (const device vec<T, 4>*)down;
    \\if (SSG == 1) {
    \\  const uint row0 = (tile * uint(SGS) + sg) * uint(TM);
    \\  if (row0 >= uint(NDIM)) return;
    \\  size_t roff[TM];
    \\  #pragma clang loop unroll(full)
    \\  for (int tm = 0; tm < TM; ++tm) roff[tm] = (row0 + uint(tm) < uint(NDIM)) ? (size_t)tm * (size_t)K4 : 0u;
    \\  float total[TM] = {0.0f, 0.0f, 0.0f, 0.0f};
    \\  for (uint k = 0u; k < uint(TOPK); ++k) {
    \\    uint eid = uint(slots[r * uint(TOPK) + k]);
    \\    if (EXPERTS > 0 && eid >= uint(EXPERTS)) continue;
    \\    float wk = float(weights[r * uint(TOPK) + k]);
    \\    const device vec<T, 4>* dp = dbase + (size_t)eid * (size_t)DSTRIDE_4 + (size_t)row0 * (size_t)K4;
    \\    const device vec<T, 4>* hp = hbase + (size_t)k * (size_t)K4;
    \\    float acc[TM] = {0.0f, 0.0f, 0.0f, 0.0f};
    \\    uint bn = lane;
    \\    for (uint i = 0u; i < n_iter; ++i) {
    \\      float4 hv = float4(hp[bn]);
    \\      #pragma clang loop unroll(full)
    \\      for (int tm = 0; tm < TM; ++tm) acc[tm] += dot(hv, float4(dp[roff[tm] + bn]));
    \\      bn += 32u;
    \\    }
    \\    if ((K4 % 32u) != 0u && bn < K4) {
    \\      float4 hv = float4(hp[bn]);
    \\      #pragma clang loop unroll(full)
    \\      for (int tm = 0; tm < TM; ++tm) acc[tm] += dot(hv, float4(dp[roff[tm] + bn]));
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm) {
    \\      float s_acc = simd_sum(acc[tm]);
    \\      if (lane == 0u) total[tm] += wk * s_acc;
    \\    }
    \\  }
    \\  if (lane == 0u) {
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm) {
    \\      if (row0 + uint(tm) < uint(NDIM)) y[(size_t)r * (size_t)NDIM + (size_t)(row0 + uint(tm))] = T(total[tm]);
    \\    }
    \\  }
    \\} else {
    \\  const uint row0 = tile * uint(TM);
    \\  if (row0 >= uint(NDIM)) return;
    \\  size_t roff[TM];
    \\  #pragma clang loop unroll(full)
    \\  for (int tm = 0; tm < TM; ++tm) roff[tm] = (row0 + uint(tm) < uint(NDIM)) ? (size_t)tm * (size_t)K4 : 0u;
    \\  for (uint k = sg; k < uint(TOPK); k += uint(SSG)) {
    \\    uint eid = uint(slots[r * uint(TOPK) + k]);
    \\    if (EXPERTS > 0 && eid >= uint(EXPERTS)) {
    \\      if (lane == 0u) {
    \\        #pragma clang loop unroll(full)
    \\        for (int tm = 0; tm < TM; ++tm) partial[k * uint(TM) + uint(tm)] = 0.0f;
    \\      }
    \\      continue;
    \\    }
    \\    const device vec<T, 4>* dp = dbase + (size_t)eid * (size_t)DSTRIDE_4 + (size_t)row0 * (size_t)K4;
    \\    const device vec<T, 4>* hp = hbase + (size_t)k * (size_t)K4;
    \\    float acc[TM] = {0.0f, 0.0f, 0.0f, 0.0f};
    \\    uint bn = lane;
    \\    for (uint i = 0u; i < n_iter; ++i) {
    \\      float4 hv = float4(hp[bn]);
    \\      #pragma clang loop unroll(full)
    \\      for (int tm = 0; tm < TM; ++tm) acc[tm] += dot(hv, float4(dp[roff[tm] + bn]));
    \\      bn += 32u;
    \\    }
    \\    if ((K4 % 32u) != 0u && bn < K4) {
    \\      float4 hv = float4(hp[bn]);
    \\      #pragma clang loop unroll(full)
    \\      for (int tm = 0; tm < TM; ++tm) acc[tm] += dot(hv, float4(dp[roff[tm] + bn]));
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm) {
    \\      float s_acc = simd_sum(acc[tm]);
    \\      if (lane == 0u) partial[k * uint(TM) + uint(tm)] = s_acc;
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (sg == 0u && lane < uint(TM) && row0 + lane < uint(NDIM)) {
    \\    float total = 0.0f;
    \\    for (uint k = 0u; k < uint(TOPK); ++k) {
    \\      total += float(weights[r * uint(TOPK) + k]) * partial[k * uint(TM) + lane];
    \\    }
    \\    y[(size_t)r * (size_t)NDIM + (size_t)(row0 + lane)] = T(total);
    \\  }
    \\}
;
pub const GATEUP_SOURCE: [:0]const u8 =
    \\uint lane = thread_index_in_simdgroup;
    \\uint sg = simdgroup_index_in_threadgroup;
    \\uint tile = threadgroup_position_in_grid.x;
    \\uint pair = threadgroup_position_in_grid.z;
    \\
    \\const uint ROWS = 32u / uint(LPR);
    \\const uint KV = uint(KDIM) / 8u;
    \\const int IT = int((KV + uint(LPR) - 1u) / uint(LPR));
    \\
    \\uint sub = lane % uint(LPR);
    \\uint rl = lane / uint(LPR);
    \\uint n0 = ((tile * uint(SGS) + sg) * ROWS + rl) * uint(NPT);
    \\uint r = pair / uint(TOPK);
    \\
    \\uint eid = uint(slots[pair]);
    \\size_t gbase = (size_t)eid * (size_t)(2 * NDIM) * (size_t)KDIM + (size_t)n0 * (size_t)KDIM;
    \\const device uint4* gp = (const device uint4*)(slab + gbase);
    \\const device uint4* pp = (const device uint4*)(slab + gbase + (size_t)NDIM * (size_t)KDIM);
    \\const device uint4* xp = (const device uint4*)(x + (size_t)r * (size_t)KDIM);
    \\const uint RSTRIDE = uint(KDIM) / 8u;
    \\
    \\#ifdef SUSHI_METALLIB
    \\constexpr int NPT_CAP = 8;
    \\#else
    \\constexpr int NPT_CAP = NPT;
    \\#endif
    \\float4 gl[NPT_CAP], gh[NPT_CAP], ul[NPT_CAP], uh[NPT_CAP];
    \\#pragma clang loop unroll(full)
    \\for (int t = 0; t < NPT_CAP; ++t) { if (t >= NPT) break; gl[t] = float4(0.0f); gh[t] = float4(0.0f); ul[t] = float4(0.0f); uh[t] = float4(0.0f); }
    \\for (int i = 0; i < IT; ++i) {
    \\  uint vi = sub + uint(LPR) * uint(i);
    \\  bool ok = vi < KV;
    \\  uint vs = ok ? vi : 0u;
    \\  uint4 xw = ok ? xp[vs] : uint4(0u);
    \\  float4 xlo = as_type<float4>(xw << 16);
    \\  float4 xhi = as_type<float4>(xw & 0xffff0000u);
    \\  #pragma clang loop unroll(full)
    \\  for (int t = 0; t < NPT_CAP; ++t) {
    \\    if (t >= NPT) break;
    \\    uint4 gw = ok ? gp[uint(t) * RSTRIDE + vs] : uint4(0u);
    \\    uint4 uw = ok ? pp[uint(t) * RSTRIDE + vs] : uint4(0u);
    \\    gl[t] += xlo * as_type<float4>(gw << 16);
    \\    gh[t] += xhi * as_type<float4>(gw & 0xffff0000u);
    \\    ul[t] += xlo * as_type<float4>(uw << 16);
    \\    uh[t] += xhi * as_type<float4>(uw & 0xffff0000u);
    \\  }
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int t = 0; t < NPT_CAP; ++t) {
    \\  if (t >= NPT) break;
    \\  float4 gt = gl[t] + gh[t];
    \\  float4 ut = ul[t] + uh[t];
    \\  float acc_g = (gt.x + gt.y) + (gt.z + gt.w);
    \\  float acc_u = (ut.x + ut.y) + (ut.z + ut.w);
    \\  for (uint d = uint(LPR) / 2u; d >= 1u; d >>= 1u) {
    \\    acc_g += simd_shuffle_xor(acc_g, ushort(d));
    \\    acc_u += simd_shuffle_xor(acc_u, ushort(d));
    \\  }
    \\  if (sub == 0u) {
    \\    float act = acc_g / (1.0f + metal::exp(-acc_g));
    \\    h[(size_t)pair * (size_t)NDIM + (size_t)(n0 + uint(t))] = T(act * acc_u);
    \\  }
    \\}
;
pub const DOWNRED_SOURCE: [:0]const u8 =
    \\threadgroup float partial[1024];
    \\#ifdef SUSHI_METALLIB
    \\threadgroup uint4 hstage[512];
    \\#else
    \\threadgroup uint4 hstage[STAGE ? 512 : 1];
    \\#endif
    \\#ifdef SUSHI_METALLIB
    \\constexpr int NPT_CAP = 8;
    \\#else
    \\constexpr int NPT_CAP = NPT;
    \\#endif
    \\uint lane = thread_index_in_simdgroup;
    \\uint sg = simdgroup_index_in_threadgroup;
    \\uint tile = threadgroup_position_in_grid.x;
    \\uint r = threadgroup_position_in_grid.z;
    \\
    \\const uint ROWS = 32u / uint(LPR);
    \\const uint BLK = ROWS * uint(NPT);
    \\const uint KV = uint(KDIM) / 8u;
    \\const int IT = int((KV + uint(LPR) - 1u) / uint(LPR));
    \\const uint SPS = uint(TOPK) / uint(SSG);
    \\const uint RSTRIDE = uint(KDIM) / 8u;
    \\
    \\uint sub = lane % uint(LPR);
    \\uint rl = lane / uint(LPR);
    \\uint n0 = tile * BLK + rl * uint(NPT);
    \\const device uint4* hbase = (const device uint4*)(h + (size_t)r * (size_t)TOPK * (size_t)KDIM);
    \\
    \\for (uint c = 0; c < SPS; ++c) {
    \\  uint slot = sg * SPS + c;
    \\  uint eid = uint(slots[r * uint(TOPK) + slot]);
    \\  const device uint4* dp = (const device uint4*)(down + (size_t)eid * (size_t)NDIM * (size_t)KDIM + (size_t)n0 * (size_t)KDIM);
    \\  const device uint4* hp = hbase + (size_t)slot * (size_t)RSTRIDE;
    \\  if (STAGE) {
    \\    threadgroup uint4* hs = hstage + sg * KV;
    \\    for (uint v = lane; v < KV; v += 32u) hs[v] = hp[v];
    \\    simdgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  float4 al[NPT_CAP], ah[NPT_CAP];
    \\  #pragma clang loop unroll(full)
    \\  for (int t = 0; t < NPT_CAP; ++t) { if (t >= NPT) break; al[t] = float4(0.0f); ah[t] = float4(0.0f); }
    \\  for (int i = 0; i < IT; ++i) {
    \\    uint vi = sub + uint(LPR) * uint(i);
    \\    bool ok = vi < KV;
    \\    uint vs = ok ? vi : 0u;
    \\    uint4 hw = ok ? (STAGE ? hstage[sg * KV + vs] : hp[vs]) : uint4(0u);
    \\    float4 hlo = as_type<float4>(hw << 16);
    \\    float4 hhi = as_type<float4>(hw & 0xffff0000u);
    \\    #pragma clang loop unroll(full)
    \\    for (int t = 0; t < NPT_CAP; ++t) {
    \\      if (t >= NPT) break;
    \\      uint4 dw = ok ? dp[uint(t) * RSTRIDE + vs] : uint4(0u);
    \\      al[t] += hlo * as_type<float4>(dw << 16);
    \\      ah[t] += hhi * as_type<float4>(dw & 0xffff0000u);
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int t = 0; t < NPT_CAP; ++t) {
    \\    if (t >= NPT) break;
    \\    float4 at = al[t] + ah[t];
    \\    float acc = (at.x + at.y) + (at.z + at.w);
    \\    for (uint d = uint(LPR) / 2u; d >= 1u; d >>= 1u) acc += simd_shuffle_xor(acc, ushort(d));
    \\    if (sub == 0u) partial[slot * BLK + rl * uint(NPT) + uint(t)] = acc;
    \\  }
    \\  if (STAGE && SPS > 1) simdgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u && lane < BLK) {
    \\  float total = 0.0f;
    \\  for (uint k = 0; k < uint(TOPK); ++k) {
    \\    total += weights[r * uint(TOPK) + k] * partial[k * BLK + lane];
    \\  }
    \\  y[(size_t)r * (size_t)NDIM + (size_t)(tile * BLK + lane)] = T(total);
    \\}
;
