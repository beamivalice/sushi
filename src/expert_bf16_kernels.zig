const std = @import("std");
const mlx = @import("mlx.zig");
const log = @import("log.zig");
const expectError = @import("test_expect.zig").expectError;

pub const DOWN_KERNEL_MIN_ROWS: usize = 1;

/// Measured crossover: the fused `down+reduce` kernel beats `gather_mm + mul + sum`
/// from one row through `MAX_ROWS` on both `qwen4_moe` and `qwen4_exp` (NAX and non-NAX).
pub fn downKernelPreferred(rows: usize) bool {
    return rows >= DOWN_KERNEL_MIN_ROWS and rows <= @as(usize, @intCast(MAX_ROWS));
}

pub const MAX_ROWS: c_int = 16;
pub const MAX_TOPK: c_int = 32;
pub const RESIDENT_MAX_ROWS: c_int = 16;
/// Switch from 2-op direct dispatch to 4-op chunked worklist once total routed slots
/// (`R * topk`) reach 40 (`R >= 5` on `K=8`, `R >= 4` on `K=10`) so multi-row expert
/// collisions share weight reads instead of overflowing SLC.
pub const RESIDENT_CHUNKED_MIN_SLOTS: c_int = 40;

pub var gateup_lpr: c_int = 8;
pub var down_lpr: c_int = 8;
pub var gateup_rows_per_lane: c_int = 0;
pub var down_rows_per_lane: c_int = 0;
pub var res_gateup_sgs: c_int = 4;
pub var down_v2_sgs: c_int = 4;
pub var down_v2_ssg: c_int = 0; // 0 = auto

const GATEUP_PREFERRED_NPT: c_int = 2;
const DOWN_PREFERRED_NPT: c_int = 4;
const DOWN_STAGE_BUDGET_BYTES: c_int = 8192;
pub var down_slot_groups: c_int = 0;
pub var down_stage_activation: bool = true;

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

var gateup_kernel: ?mlx.mlx_fast_metal_kernel = null;
var downred_kernel: ?mlx.mlx_fast_metal_kernel = null;
var res_gateup_kernel: ?mlx.mlx_fast_metal_kernel = null;
var downred_reg_kernel: ?mlx.mlx_fast_metal_kernel = null;
var route_pack_kernel: ?mlx.mlx_fast_metal_kernel = null;
var res_gateup_grouped_kernel: ?mlx.mlx_fast_metal_kernel = null;
var res_down_grouped_kernel: ?mlx.mlx_fast_metal_kernel = null;
var weighted_sum_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn CfgCache(comptime Key: type, comptime CAP: usize) type {
    return struct {
        const Self = @This();
        keys: [CAP]Key = @splat(std.mem.zeroes(Key)),
        cfgs: [CAP]?mlx.mlx_fast_metal_kernel_config = @splat(null),
        used: [CAP]u64 = @splat(0),
        tick: u64 = 0,

        fn get(self: *Self, key: Key) ?mlx.mlx_fast_metal_kernel_config {
            for (self.cfgs, 0..) |c, i| {
                if (c != null and std.meta.eql(self.keys[i], key)) {
                    self.tick += 1;
                    self.used[i] = self.tick;
                    return c.?;
                }
            }
            return null;
        }

        fn put(self: *Self, key: Key, cfg: mlx.mlx_fast_metal_kernel_config) void {
            var victim: usize = 0;
            var oldest: u64 = std.math.maxInt(u64);
            for (self.cfgs, 0..) |c, i| {
                if (c == null) {
                    victim = i;
                    break;
                }
                if (self.used[i] < oldest) {
                    oldest = self.used[i];
                    victim = i;
                }
            }
            if (self.cfgs[victim]) |old| _ = mlx.mlx_fast_metal_kernel_config_free(old);
            self.cfgs[victim] = cfg;
            self.keys[victim] = key;
            self.tick += 1;
            self.used[victim] = self.tick;
        }
    };
}

const GateUpKey = struct { r: c_int, topk: c_int, n: c_int, k: c_int, lpr: c_int, sgs: c_int, npt: c_int };
var gateup_cfgs: CfgCache(GateUpKey, 8) = .{};
var gateup_engaged: bool = false;

const DownRedKey = struct { r: c_int, topk: c_int, n: c_int, k: c_int, lpr: c_int, npt: c_int, ssg: c_int, stage: bool };
var downred_cfgs: CfgCache(DownRedKey, 8) = .{};
var downred_engaged: bool = false;
var resident_engaged: bool = false;

const ResGateUpKey = struct {
    r: c_int,
    topk: c_int,
    n: c_int,
    k: c_int,
    sgs: c_int,
    gstride_4: c_int,
    ustride_4: c_int,
    experts: c_int,
};
var res_gateup_cfgs: CfgCache(ResGateUpKey, 16) = .{};

const DownRedRegKey = struct {
    r: c_int,
    topk: c_int,
    n: c_int,
    k: c_int,
    sgs: c_int,
    ssg: c_int,
    dstride_4: c_int,
    experts: c_int,
    wt_f32: bool,
};
var downred_reg_cfgs: CfgCache(DownRedRegKey, 16) = .{};

const RoutePackKey = struct { m: c_int, experts: c_int };
var route_pack_cfgs: CfgCache(RoutePackKey, 16) = .{};

const ResGateUpGroupedKey = struct {
    r: c_int,
    topk: c_int,
    n: c_int,
    k: c_int,
    sgs: c_int,
    gstride_4: c_int,
    ustride_4: c_int,
    experts: c_int,
};
var res_gateup_grouped_cfgs: CfgCache(ResGateUpGroupedKey, 16) = .{};

const ResDownGroupedKey = struct {
    r: c_int,
    topk: c_int,
    n: c_int,
    k: c_int,
    sgs: c_int,
    dstride_4: c_int,
    experts: c_int,
};
var res_down_grouped_cfgs: CfgCache(ResDownGroupedKey, 16) = .{};

const WeightedSumKey = struct { r: c_int, topk: c_int, n: c_int, wt_f32: bool };
var weighted_sum_cfgs: CfgCache(WeightedSumKey, 16) = .{};

fn getRoutePackKernel() !mlx.mlx_fast_metal_kernel {
    if (route_pack_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "inds", "M_size" };
    const output_names = [_][*:0]const u8{"chunks"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new("sushi_expert_bf16_route_pack", in_vec, out_vec, ROUTE_PACK_SOURCE, "", false, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    route_pack_kernel = kernel;
    return kernel;
}

fn getResGateUpGroupedKernel() !mlx.mlx_fast_metal_kernel {
    if (res_gateup_grouped_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "x", "gate", "up", "chunks" };
    const output_names = [_][*:0]const u8{"h"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new("sushi_expert_bf16_res_gateup_grouped", in_vec, out_vec, RES_GATEUP_GROUPED_SOURCE, "", false, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    res_gateup_grouped_kernel = kernel;
    return kernel;
}

fn getResDownGroupedKernel() !mlx.mlx_fast_metal_kernel {
    if (res_down_grouped_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "h", "down", "chunks" };
    const output_names = [_][*:0]const u8{"out"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new("sushi_expert_bf16_res_down_grouped", in_vec, out_vec, RES_DOWN_GROUPED_SOURCE, "", false, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    res_down_grouped_kernel = kernel;
    return kernel;
}

fn getWeightedSumKernel() !mlx.mlx_fast_metal_kernel {
    if (weighted_sum_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "down_tmp", "weights" };
    const output_names = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new("sushi_expert_bf16_weighted_sum", in_vec, out_vec, WEIGHTED_SUM_SOURCE, "", false, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    weighted_sum_kernel = kernel;
    return kernel;
}

fn getResGateUpKernel() !mlx.mlx_fast_metal_kernel {
    if (res_gateup_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "x", "gate", "up", "inds" };
    const output_names = [_][*:0]const u8{"h"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_expert_bf16_res_gateup_swiglu",
        in_vec,
        out_vec,
        RES_GATEUP_SOURCE,
        "",
        false,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    res_gateup_kernel = kernel;
    return kernel;
}

fn getDownReduceRegKernel() !mlx.mlx_fast_metal_kernel {
    if (downred_reg_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "h", "down", "slots", "weights" };
    const output_names = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_expert_bf16_down_reduce_reg",
        in_vec,
        out_vec,
        DOWNRED_REG_SOURCE,
        "",
        false,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    downred_reg_kernel = kernel;
    return kernel;
}

const MAX_EXPERTS: c_int = (1 << 22) - 1;
const BankLayout = struct { e: c_int, n: c_int, k: c_int, estride_4: c_int };

fn bankLayout(w: mlx.mlx_array, transposed: bool) ?BankLayout {
    if (w.ctx == null or mlx.mlx_array_dtype(w) != .bfloat16) return null;
    const sh = mlx.getShape(w);
    if (sh.len != 3) return null;
    const e = sh[0];
    const n = if (transposed) sh[2] else sh[1];
    const k = if (transposed) sh[1] else sh[2];
    if (e < 1 or e > MAX_EXPERTS or n < 1 or k < 8 or @rem(k, 4) != 0) return null;
    if (!mlx.engine.isOurs(w)) {
        var avail = false;
        if (mlx._mlx_array_is_available(&avail, w) != 0 or !avail) return null;
    }
    const st = mlx.mlx_array_strides(w);
    const k_stride = if (transposed) st[1] else st[2];
    const n_stride = if (transposed) st[2] else st[1];
    const nk: usize = @as(usize, @intCast(n)) * @as(usize, @intCast(k));
    if (k_stride != 1 or n_stride != @as(usize, @intCast(k))) return null;
    if (st[0] < nk or st[0] % 4 != 0) return null;
    const estride_4 = st[0] / 4;
    if (estride_4 > @as(usize, @intCast(std.math.maxInt(c_int)))) return null;
    return .{ .e = e, .n = n, .k = k, .estride_4 = @intCast(estride_4) };
}

fn autoDownV2Ssg(rows: c_int, topk: c_int) c_int {
    if (down_v2_ssg > 0) return @min(down_v2_ssg, topk);
    if (rows <= 2) {
        var d: c_int = @min(topk, 5);
        while (d > 1) : (d -= 1) {
            if (@rem(topk, d) == 0) return d;
        }
        return 1;
    }
    return 1;
}

pub fn resGateUpSwiglu(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    gate: mlx.mlx_array,
    up: mlx.mlx_array,
    inds: mlx.mlx_array,
) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return null;
    if (x.ctx == null or inds.ctx == null) return null;
    if (mlx.mlx_array_dtype(x) != .bfloat16) return null;
    const idt = mlx.mlx_array_dtype(inds);
    if (idt != .uint32 and idt != .int32) return null;
    const xsh = mlx.getShape(x);
    if (xsh.len != 2) return null;
    const R = xsh[0];
    const K = xsh[1];
    if (R < 1 or R > MAX_ROWS) return null;
    const gl = bankLayout(gate, true) orelse return null;
    const ul = bankLayout(up, true) orelse return null;
    if (gl.e != ul.e or gl.n != ul.n or gl.k != ul.k or gl.k != K) return null;
    const N = gl.n;
    const ish = mlx.getShape(inds);
    if (ish.len != 2 or ish[0] != R) return null;
    const topk = ish[1];
    if (topk < 1 or topk > MAX_TOPK) return null;

    const sgs = if (res_gateup_sgs > 0) @min(res_gateup_sgs, 32) else 4;
    const blk = sgs * 4;
    const tiles = @divTrunc(N + blk - 1, blk);

    const key = ResGateUpKey{
        .r = R,
        .topk = topk,
        .n = N,
        .k = K,
        .sgs = sgs,
        .gstride_4 = gl.estride_4,
        .ustride_4 = ul.estride_4,
        .experts = gl.e,
    };
    const cached = res_gateup_cfgs.get(key) orelse blk_c: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const out_shape = [_]c_int{ R, topk, N };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32 * tiles, sgs, R * topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, sgs, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NDIM", N));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KDIM", K));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SGS", sgs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GSTRIDE_4", gl.estride_4));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "USTRIDE_4", ul.estride_4));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "EXPERTS", gl.e));
        res_gateup_cfgs.put(key, cfg);
        break :blk_c cfg;
    };

    var x_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_c);
    try mlx.check(mlx.mlx_contiguous(&x_c, x, false, s));
    var inds_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_c);
    try mlx.check(mlx.mlx_contiguous(&inds_c, inds, false, s));

    const inputs_arr = [_]mlx.mlx_array{ x_c, gate, up, inds_c };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    const kernel = try getResGateUpKernel();
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, cached, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    return out;
}

fn downReduceRegInner(
    s: mlx.mlx_stream,
    h: mlx.mlx_array,
    down: mlx.mlx_array,
    slots: mlx.mlx_array,
    weights: mlx.mlx_array,
    transposed: bool,
    unchecked_experts: bool,
) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return null;
    if (h.ctx == null or slots.ctx == null or weights.ctx == null) return null;
    if (mlx.mlx_array_dtype(h) != .bfloat16) return null;
    const idt = mlx.mlx_array_dtype(slots);
    if (idt != .uint32 and idt != .int32) return null;
    const wdt = mlx.mlx_array_dtype(weights);
    if (wdt != .bfloat16 and wdt != .float32) return null;
    const hsh = mlx.getShape(h);
    if (hsh.len != 3) return null;
    const R = hsh[0];
    const topk = hsh[1];
    const K = hsh[2];
    if (R < 1 or R > MAX_ROWS or topk < 1 or topk > MAX_TOPK) return null;
    const dl = bankLayout(down, transposed) orelse return null;
    if (dl.k != K) return null;
    const N = dl.n;
    const ssh = mlx.getShape(slots);
    if (ssh.len != 2 or ssh[0] != R or ssh[1] != topk) return null;
    const wsh = mlx.getShape(weights);
    if (wsh.len != 2 or wsh[0] != R or wsh[1] != topk) return null;

    if (unchecked_experts) {
        try checkSlotsAny(s, slots, R, topk, dl.e);
    }
    const fc_experts: c_int = if (unchecked_experts) 0 else dl.e;

    const ssg = autoDownV2Ssg(R, topk);
    const sgs = if (ssg == 1) (if (down_v2_sgs > 0) @min(down_v2_sgs, 32) else 4) else ssg;
    const blk = if (ssg == 1) sgs * 4 else 4;
    const tiles = @divTrunc(N + blk - 1, blk);

    const key = DownRedRegKey{
        .r = R,
        .topk = topk,
        .n = N,
        .k = K,
        .sgs = sgs,
        .ssg = ssg,
        .dstride_4 = dl.estride_4,
        .experts = fc_experts,
        .wt_f32 = wdt == .float32,
    };
    const cached = downred_reg_cfgs.get(key) orelse blk_c: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const out_shape = [_]c_int{ R, N };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, 2, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32 * tiles, sgs, R));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, sgs, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NDIM", N));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KDIM", K));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SGS", sgs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SSG", ssg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "DSTRIDE_4", dl.estride_4));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "EXPERTS", fc_experts));
        downred_reg_cfgs.put(key, cfg);
        break :blk_c cfg;
    };

    var h_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h_c);
    try mlx.check(mlx.mlx_contiguous(&h_c, h, false, s));
    var slots_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(slots_c);
    try mlx.check(mlx.mlx_contiguous(&slots_c, slots, false, s));
    var w_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_c);
    try mlx.check(mlx.mlx_contiguous(&w_c, weights, false, s));

    const inputs_arr = [_]mlx.mlx_array{ h_c, down, slots_c, w_c };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    const kernel = try getDownReduceRegKernel();
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, cached, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    return out;
}

pub fn downReduceReg(
    s: mlx.mlx_stream,
    h: mlx.mlx_array,
    down: mlx.mlx_array,
    slots: mlx.mlx_array,
    weights: mlx.mlx_array,
    transposed: bool,
) !?mlx.mlx_array {
    return downReduceRegInner(s, h, down, slots, weights, transposed, false);
}

fn routePack(s: mlx.mlx_stream, inds_c: mlx.mlx_array, M: c_int, experts: c_int) !mlx.mlx_array {
    const key = RoutePackKey{ .m = M, .experts = experts };
    const cached = route_pack_cfgs.get(key) orelse blk: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const c_shape = [_]c_int{ M + 1, 6 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &c_shape, 2, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "EXPERTS", experts));
        route_pack_cfgs.put(key, cfg);
        break :blk cfg;
    };
    const m_arr = try mlx.newInt(M);
    defer _ = mlx.mlx_array_free(m_arr);
    const inputs_arr = [_]mlx.mlx_array{ inds_c, m_arr };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    const kernel = try getRoutePackKernel();
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, cached, s));
    var chunks = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(chunks);
    try mlx.check(mlx.mlx_vector_array_get(&chunks, outputs_vec, 0));
    return chunks;
}

pub fn residentMoeGrouped(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    gate: mlx.mlx_array,
    up: mlx.mlx_array,
    down: mlx.mlx_array,
    inds: mlx.mlx_array,
    weights: mlx.mlx_array,
) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return null;
    if (x.ctx == null or inds.ctx == null or weights.ctx == null) return null;
    if (mlx.mlx_array_dtype(x) != .bfloat16) return null;
    const idt = mlx.mlx_array_dtype(inds);
    if (idt != .uint32 and idt != .int32) return null;
    const wdt = mlx.mlx_array_dtype(weights);
    if (wdt != .bfloat16 and wdt != .float32) return null;
    const xsh = mlx.getShape(x);
    if (xsh.len != 2) return null;
    const R = xsh[0];
    const H = xsh[1];
    if (R < 1 or R > MAX_ROWS) return null;
    const gl = bankLayout(gate, true) orelse return null;
    const ul = bankLayout(up, true) orelse return null;
    const dl = bankLayout(down, true) orelse return null;
    if (gl.e != ul.e or gl.e != dl.e or gl.n != ul.n or gl.k != ul.k or gl.k != H) return null;
    if (dl.k != gl.n or dl.n != H) return null;
    const I = gl.n;
    const ish = mlx.getShape(inds);
    if (ish.len != 2 or ish[0] != R) return null;
    const topk = ish[1];
    if (topk < 1 or topk > MAX_TOPK or R * topk > 512) return null;
    const wsh = mlx.getShape(weights);
    if (wsh.len != 2 or wsh[0] != R or wsh[1] != topk) return null;
    if (@rem(H, 4) != 0) return null;

    const gu_sgs: c_int = if (res_gateup_sgs > 0) @min(res_gateup_sgs, 32) else 4;
    const gu_blk = gu_sgs * 2;
    const gu_tiles = @divTrunc(I + gu_blk - 1, gu_blk);

    const dn_sgs: c_int = if (down_v2_sgs > 0) @min(down_v2_sgs, 32) else 4;
    const dn_blk = dn_sgs * 4;
    const dn_tiles = @divTrunc(H + dn_blk - 1, dn_blk);

    var x_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_c);
    try mlx.check(mlx.mlx_contiguous(&x_c, x, false, s));
    var inds_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_c);
    try mlx.check(mlx.mlx_contiguous(&inds_c, inds, false, s));
    var w_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_c);
    try mlx.check(mlx.mlx_contiguous(&w_c, weights, false, s));

    const M = R * topk;
    const chunks = try routePack(s, inds_c, M, gl.e);
    defer _ = mlx.mlx_array_free(chunks);

    // Gate+Up+SwiGLU chunked
    const gu_key = ResGateUpGroupedKey{
        .r = R,
        .topk = topk,
        .n = I,
        .k = H,
        .sgs = gu_sgs,
        .gstride_4 = gl.estride_4,
        .ustride_4 = ul.estride_4,
        .experts = gl.e,
    };
    const gu_cfg = res_gateup_grouped_cfgs.get(gu_key) orelse blk: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const out_shape = [_]c_int{ R, topk, I };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32 * gu_tiles, gu_sgs, M));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, gu_sgs, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NDIM", I));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KDIM", H));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SGS", gu_sgs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GSTRIDE_4", gl.estride_4));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "USTRIDE_4", ul.estride_4));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "EXPERTS", gl.e));
        res_gateup_grouped_cfgs.put(gu_key, cfg);
        break :blk cfg;
    };
    const gu_ins = [_]mlx.mlx_array{ x_c, gate, up, chunks };
    const gu_in_vec = mlx.mlx_vector_array_new_data(&gu_ins, gu_ins.len);
    defer _ = mlx.mlx_vector_array_free(gu_in_vec);
    const gu_k = try getResGateUpGroupedKernel();
    var gu_out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(gu_out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&gu_out_vec, gu_k, gu_in_vec, gu_cfg, s));
    var h = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h);
    try mlx.check(mlx.mlx_vector_array_get(&h, gu_out_vec, 0));

    // Down chunked
    const dn_key = ResDownGroupedKey{
        .r = R,
        .topk = topk,
        .n = H,
        .k = I,
        .sgs = dn_sgs,
        .dstride_4 = dl.estride_4,
        .experts = dl.e,
    };
    const dn_cfg = res_down_grouped_cfgs.get(dn_key) orelse blk: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const out_shape = [_]c_int{ R, topk, H };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32 * dn_tiles, dn_sgs, M));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, dn_sgs, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NDIM", H));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KDIM", I));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SGS", dn_sgs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "DSTRIDE_4", dl.estride_4));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "EXPERTS", dl.e));
        res_down_grouped_cfgs.put(dn_key, cfg);
        break :blk cfg;
    };
    const dn_ins = [_]mlx.mlx_array{ h, down, chunks };
    const dn_in_vec = mlx.mlx_vector_array_new_data(&dn_ins, dn_ins.len);
    defer _ = mlx.mlx_vector_array_free(dn_in_vec);
    const dn_k = try getResDownGroupedKernel();
    var dn_out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(dn_out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&dn_out_vec, dn_k, dn_in_vec, dn_cfg, s));
    var down_tmp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(down_tmp);
    try mlx.check(mlx.mlx_vector_array_get(&down_tmp, dn_out_vec, 0));

    // Weighted sum over TOPK
    const ws_key = WeightedSumKey{ .r = R, .topk = topk, .n = H, .wt_f32 = wdt == .float32 };
    const ws_cfg = weighted_sum_cfgs.get(ws_key) orelse blk: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const out_shape = [_]c_int{ R, H };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, 2, .bfloat16));
        const n4 = @divExact(H, 4);
        const tg = @min(n4, 256);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n4, R, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NDIM", H));
        weighted_sum_cfgs.put(ws_key, cfg);
        break :blk cfg;
    };
    const ws_ins = [_]mlx.mlx_array{ down_tmp, w_c };
    const ws_in_vec = mlx.mlx_vector_array_new_data(&ws_ins, ws_ins.len);
    defer _ = mlx.mlx_vector_array_free(ws_in_vec);
    const ws_k = try getWeightedSumKernel();
    var ws_out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ws_out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ws_out_vec, ws_k, ws_in_vec, ws_cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ws_out_vec, 0));
    return out;
}

/// Fused streamed `down + weighted sum` on contiguous `[U, H, I]` BF16 expert slab.
/// Accepts `.bfloat16` or `.float32` weights directly without a widening cast dispatch.
/// Validates `slots` host-side against `U` and compiles with `EXPERTS = 0` so normal
/// `layer.slabs[1]` (`U1`) and overflow `union_slabs[1]` (`U2`) share one Cooler PSO.
pub fn downReduceStreamed(
    s: mlx.mlx_stream,
    h: mlx.mlx_array,
    down: mlx.mlx_array,
    slots: mlx.mlx_array,
    weights: mlx.mlx_array,
) !?mlx.mlx_array {
    const out = (try downReduceRegInner(s, h, down, slots, weights, false, true)) orelse return null;
    if (!downred_engaged) {
        downred_engaged = true;
        const hsh = mlx.getShape(h);
        const dsh = mlx.getShape(down);
        log.info("[expert-bf16] down+reduce slab kernel engaged: rows={d} topk={d} hidden={d} inter={d} ssg={d}\n", .{
            hsh[0], hsh[1], dsh[1], dsh[2], autoDownV2Ssg(hsh[0], hsh[1]),
        });
    }
    return out;
}

/// Fused resident dense BF16 MoE (`rows = 1..RESIDENT_MAX_ROWS`, `silu` SwiGLU).
/// Expects zero-copy transposed 3D BF16 banks (`[E, H, I]` for gate/up and `[E, I, H]` for down,
/// underlying contiguous `[E, out, in]` storage with `strides[1] == 1, strides[2] == in`).
/// Uses 2-op direct dispatch (`resGateUpSwiglu` + `downReduceReg`) while `rows * topk < RESIDENT_CHUNKED_MIN_SLOTS`
/// and 4-op GPU chunked worklist (`routePack` + chunked gate/up + chunked down + weighted sum) once
/// `rows * topk >= RESIDENT_CHUNKED_MIN_SLOTS` to share weights across duplicate expert hits.
pub fn residentMoeFused(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    gate: mlx.mlx_array,
    up: mlx.mlx_array,
    down: mlx.mlx_array,
    inds: mlx.mlx_array,
    weights: mlx.mlx_array,
) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return null;
    if (x.ctx == null or inds.ctx == null or weights.ctx == null) return null;
    if (mlx.mlx_array_dtype(x) != .bfloat16) return null;
    const xsh = mlx.getShape(x);
    if (xsh.len != 2) return null;
    const R = xsh[0];
    if (R < 1 or R > RESIDENT_MAX_ROWS) return null;
    const ish = mlx.getShape(inds);
    if (ish.len != 2 or ish[0] != R) return null;
    const topk = ish[1];
    if (topk < 1 or topk > MAX_TOPK or R * topk > 512) return null;

    if (R * topk < RESIDENT_CHUNKED_MIN_SLOTS) {
        // Validate down bank before launching gate+up so any shape/layout mismatch declines cleanly
        // without wasting a gate+up dispatch.
        const gl = bankLayout(gate, true) orelse return null;
        const ul = bankLayout(up, true) orelse return null;
        const dl = bankLayout(down, true) orelse return null;
        if (gl.e != ul.e or gl.e != dl.e or gl.n != ul.n or gl.k != ul.k or gl.k != xsh[1]) return null;
        if (dl.k != gl.n or dl.n != xsh[1]) return null;
        const wdt = mlx.mlx_array_dtype(weights);
        if (wdt != .bfloat16 and wdt != .float32) return null;
        const wsh = mlx.getShape(weights);
        if (wsh.len != 2 or wsh[0] != R or wsh[1] != topk) return null;

        const h = (try resGateUpSwiglu(s, x, gate, up, inds)) orelse return null;
        defer _ = mlx.mlx_array_free(h);
        const y = (try downReduceReg(s, h, down, inds, weights, true)) orelse return null;
        if (!resident_engaged) {
            resident_engaged = true;
            log.info("[expert-bf16] resident MoE fused kernel engaged: rows={d} topk={d} hidden={d} inter={d} arm=direct\n", .{ R, topk, xsh[1], gl.n });
        }
        return y;
    }

    const y = (try residentMoeGrouped(s, x, gate, up, down, inds, weights)) orelse return null;
    if (!resident_engaged) {
        resident_engaged = true;
        const gl = bankLayout(gate, true).?;
        log.info("[expert-bf16] resident MoE fused kernel engaged: rows={d} topk={d} hidden={d} inter={d} arm=chunked\n", .{ R, topk, xsh[1], gl.n });
    }
    return y;
}

fn getGateUpKernel() !mlx.mlx_fast_metal_kernel {
    if (gateup_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "x", "slab", "slots" };
    const output_names = [_][*:0]const u8{"h"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_expert_bf16_gateup_swiglu",
        in_vec,
        out_vec,
        GATEUP_SOURCE,
        "",
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    gateup_kernel = kernel;
    return kernel;
}

fn getDownReduceKernel() !mlx.mlx_fast_metal_kernel {
    if (downred_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "h", "down", "slots", "weights" };
    const output_names = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_expert_bf16_down_reduce",
        in_vec,
        out_vec,
        DOWNRED_SOURCE,
        "",
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    downred_kernel = kernel;
    return kernel;
}

fn autoSlotGroups(topk: c_int, k: c_int) c_int {
    var d = topk;
    while (d > 1) : (d -= 1) {
        if (@rem(topk, d) == 0 and @as(i64, d) * @as(i64, k) * 2 <= DOWN_STAGE_BUDGET_BYTES) return d;
    }
    return 1;
}

fn autoRowsPerLane(n: c_int, rows: c_int, preferred: c_int, max_block: c_int) c_int {
    var npt = preferred;
    while (npt > 1) : (npt -= 1) {
        if (rows * npt <= max_block and @rem(n, rows * npt) == 0) return npt;
    }
    return 1;
}

fn simdgroupsPerGroup(tiles: c_int) c_int {
    var sgs: c_int = 8;
    while (sgs > 1) : (sgs -= 1) {
        if (@rem(tiles, sgs) == 0) return sgs;
    }
    return 1;
}

fn checkSlots(s: mlx.mlx_stream, slots: mlx.mlx_array, rows: c_int, topk: c_int, slab_slots: c_int) !void {
    if (mlx.mlx_array_dtype(slots) != .int32) return error.SlotsNotInt32;
    return checkSlotsAny(s, slots, rows, topk, slab_slots);
}

fn checkSlotsAny(s: mlx.mlx_stream, slots: mlx.mlx_array, rows: c_int, topk: c_int, slab_slots: c_int) !void {
    const dt = mlx.mlx_array_dtype(slots);
    if (dt != .int32 and dt != .uint32) return error.SlotsNotInt32;
    const sh = mlx.getShape(slots);
    if (sh.len != 2 or sh[0] != rows or sh[1] != topk) return error.SlotsShapeMismatch;
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, slots, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const count: usize = @intCast(rows * topk);
    if (dt == .int32) {
        const ptr = mlx.mlx_array_data_int32(contig) orelse return error.SlotsUnreadable;
        for (ptr[0..count]) |id| {
            if (id < 0 or id >= slab_slots) return error.SlotOutOfRange;
        }
    } else {
        const ptr = mlx.mlx_array_data_uint32(contig) orelse return error.SlotsUnreadable;
        const limit: u32 = @intCast(slab_slots);
        for (ptr[0..count]) |id| {
            if (id >= limit) return error.SlotOutOfRange;
        }
    }
}

pub fn gateUpSwiglu(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    slab: mlx.mlx_array,
    slots: mlx.mlx_array,
) !mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return error.MetalKernelNeedsGpuStream;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(slab) != .bfloat16) return error.ExpectedBf16;
    const xsh = mlx.getShape(x);
    if (xsh.len != 2) return error.BadActivationShape;
    const wsh = mlx.getShape(slab);
    if (wsh.len != 3) return error.BadSlabShape;
    const U = wsh[0];
    if (U <= 0) return error.EmptySlab;
    if (@rem(wsh[1], 2) != 0) return error.BadSlabShape;
    const N = @divExact(wsh[1], 2);
    const K = wsh[2];
    if (N < 1) return error.BadSlabShape;
    if (K != xsh[1]) return error.HiddenWidthMismatch;
    if (K < 8 or @rem(K, 8) != 0) return error.UnsupportedHiddenWidth;
    const R = xsh[0];
    if (R < 1 or R > MAX_ROWS) return error.RowsOutOfRange;
    const ssh = mlx.getShape(slots);
    if (ssh.len != 2) return error.SlotsShapeMismatch;
    const topk = ssh[1];
    if (topk < 1 or topk > MAX_TOPK) return error.TopKOutOfRange;
    const lpr = gateup_lpr;
    if (lpr != 1 and lpr != 2 and lpr != 4 and lpr != 8 and lpr != 16 and lpr != 32) return error.UnsupportedLaneSplit;
    const lane_rows = @divExact(@as(c_int, 32), lpr);
    const npt = if (gateup_rows_per_lane > 0) gateup_rows_per_lane else autoRowsPerLane(N, lane_rows, GATEUP_PREFERRED_NPT, 1024);
    if (npt < 1 or npt > 8) return error.UnsupportedRowBlock;
    const rows_per_sg = lane_rows * npt;
    if (@rem(N, rows_per_sg) != 0) return error.UnsupportedIntermediateWidth;
    const tiles = @divExact(N, rows_per_sg);
    const sgs = simdgroupsPerGroup(tiles);
    try checkSlots(s, slots, R, topk, U);

    const key = GateUpKey{ .r = R, .topk = topk, .n = N, .k = K, .lpr = lpr, .sgs = sgs, .npt = npt };
    const cached = gateup_cfgs.get(key) orelse blk: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        const out_shape = [_]c_int{ R, topk, N };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32 * @divExact(tiles, sgs), sgs, R * topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, sgs, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NDIM", N));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KDIM", K));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "LPR", lpr));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SGS", sgs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NPT", npt));
        gateup_cfgs.put(key, cfg);
        break :blk cfg;
    };

    const inputs_arr = [_]mlx.mlx_array{ x, slab, slots };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    const kernel = try getGateUpKernel();
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, cached, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    if (!gateup_engaged) {
        gateup_engaged = true;
        log.info("[expert-bf16] gate+up+SwiGLU slab kernel engaged: rows={d} topk={d} inter={d} hidden={d} lanes={d} rpl={d}\n", .{ R, topk, N, K, lpr, npt });
    }
    return out;
}

pub fn downReduce(
    s: mlx.mlx_stream,
    h: mlx.mlx_array,
    down: mlx.mlx_array,
    slots: mlx.mlx_array,
    weights: mlx.mlx_array,
) !mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return error.MetalKernelNeedsGpuStream;
    if (mlx.mlx_array_dtype(h) != .bfloat16 or mlx.mlx_array_dtype(down) != .bfloat16) return error.ExpectedBf16;
    if (mlx.mlx_array_dtype(weights) != .float32) return error.ExpectedF32Weights;
    const hsh = mlx.getShape(h);
    if (hsh.len != 3) return error.BadActivationShape;
    const dsh = mlx.getShape(down);
    if (dsh.len != 3) return error.BadSlabShape;
    const U = dsh[0];
    if (U <= 0) return error.EmptySlab;
    const N = dsh[1];
    const K = dsh[2];
    if (N < 1) return error.BadSlabShape;
    if (K != hsh[2]) return error.IntermediateWidthMismatch;
    if (K < 8 or @rem(K, 8) != 0) return error.UnsupportedIntermediateWidth;
    const R = hsh[0];
    if (R < 1 or R > MAX_ROWS) return error.RowsOutOfRange;
    const topk = hsh[1];
    if (topk < 1 or topk > MAX_TOPK) return error.TopKOutOfRange;
    const wsh = mlx.getShape(weights);
    if (wsh.len != 2 or wsh[0] != R or wsh[1] != topk) return error.WeightsShapeMismatch;
    const lpr = down_lpr;
    if (lpr != 1 and lpr != 2 and lpr != 4 and lpr != 8 and lpr != 16 and lpr != 32) return error.UnsupportedLaneSplit;
    const lane_rows = @divExact(@as(c_int, 32), lpr);
    const stage = down_stage_activation and @as(i64, K) * 2 <= DOWN_STAGE_BUDGET_BYTES;
    const npt = if (down_rows_per_lane > 0) down_rows_per_lane else autoRowsPerLane(N, lane_rows, DOWN_PREFERRED_NPT, 32);
    if (npt < 1 or npt > 8) return error.UnsupportedRowBlock;
    const rows_per_sg = lane_rows * npt;
    if (rows_per_sg > 32) return error.UnsupportedRowBlock;
    if (@rem(N, rows_per_sg) != 0) return error.UnsupportedHiddenWidth;
    try checkSlots(s, slots, R, topk, U);

    const ssg = if (down_slot_groups > 0) down_slot_groups else if (stage) autoSlotGroups(topk, K) else topk;
    if (ssg < 1 or ssg > topk or ssg > 32 or @rem(topk, ssg) != 0) return error.UnsupportedSlotGrouping;
    if (stage and @as(i64, ssg) * @as(i64, @divExact(K, 8)) > 512) return error.UnsupportedSlotGrouping;
    const key = DownRedKey{ .r = R, .topk = topk, .n = N, .k = K, .lpr = lpr, .npt = npt, .ssg = ssg, .stage = stage };
    const cached = downred_cfgs.get(key) orelse blk: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        const out_shape = [_]c_int{ R, N };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, 2, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32 * @divExact(N, rows_per_sg), ssg, R));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, ssg, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NDIM", N));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KDIM", K));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "LPR", lpr));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NPT", npt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SSG", ssg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "STAGE", @intFromBool(stage)));
        downred_cfgs.put(key, cfg);
        break :blk cfg;
    };

    const inputs_arr = [_]mlx.mlx_array{ h, down, slots, weights };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    const kernel = try getDownReduceKernel();
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, cached, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    if (!downred_engaged) {
        downred_engaged = true;
        log.info("[expert-bf16] down+reduce slab kernel engaged: rows={d} topk={d} hidden={d} inter={d} lanes={d} rpl={d} slot_groups={d} staged={}\n", .{ R, topk, N, K, lpr, npt, ssg, stage });
    }
    return out;
}

const testing = std.testing;

fn bfToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

const Bf16Array = struct {
    arr: mlx.mlx_array,
    bits: []u16,

    fn deinit(self: *Bf16Array, alloc: std.mem.Allocator) void {
        _ = mlx.mlx_array_free(self.arr);
        alloc.free(self.bits);
    }
};

fn randBf16(alloc: std.mem.Allocator, _: mlx.mlx_stream, rnd: std.Random, shape: []const c_int) !Bf16Array {
    var count: usize = 1;
    for (shape) |d| count *= @intCast(d);
    const bits = try alloc.alloc(u16, count);
    errdefer alloc.free(bits);
    fillDeterministicBf16(bits, 1.0, rnd.int(u64) | 1);
    const ab = try mlx.newData(bits.ptr, shape, .bfloat16);
    errdefer _ = mlx.mlx_array_free(ab);
    return .{ .arr = ab, .bits = bits };
}

fn fromF32(alloc: std.mem.Allocator, s: mlx.mlx_stream, vals: []const f32, shape: []const c_int) !Bf16Array {
    const a32 = try mlx.newData(vals.ptr, shape, .float32);
    defer _ = mlx.mlx_array_free(a32);
    var ab = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ab);
    try mlx.check(mlx.mlx_astype(&ab, a32, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(ab));
    const src = mlx.mlx_array_data_bfloat16(ab) orelse return error.Bf16Unreadable;
    const bits = try alloc.alloc(u16, vals.len);
    @memcpy(bits, src[0..vals.len]);
    return .{ .arr = ab, .bits = bits };
}

fn readBf16(alloc: std.mem.Allocator, arr: mlx.mlx_array) ![]f32 {
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, arr, false, mlx.gpuStream()));
    try mlx.check(mlx.mlx_array_eval(contig));
    const n = mlx.mlx_array_size(contig);
    const src = mlx.mlx_array_data_bfloat16(contig) orelse return error.Bf16Unreadable;
    const out = try alloc.alloc(f32, n);
    for (out, 0..) |*v, i| v.* = bfToF32(src[i]);
    return out;
}

const ErrStats = struct {
    max: f32 = 0,
    rms: f32 = 0,
    finite: bool = true,
};

fn errStats(got: []const f32, truth: []const f32) ErrStats {
    var st = ErrStats{};
    var acc: f64 = 0;
    for (got, truth) |g, t| {
        if (!std.math.isFinite(g)) st.finite = false;
        const d = @abs(g - t);
        if (d > st.max) st.max = d;
        acc += @as(f64, d) * @as(f64, d);
    }
    st.rms = @floatCast(@sqrt(acc / @as(f64, @floatFromInt(got.len))));
    return st;
}

fn siluF32(v: f32) f32 {
    return v / (1.0 + @exp(-v));
}

fn gateUpTruth(
    alloc: std.mem.Allocator,
    xb: []const u16,
    slab: []const u16,
    slots: []const i32,
    R: usize,
    topk: usize,
    N: usize,
    K: usize,
) ![]f32 {
    const out = try alloc.alloc(f32, R * topk * N);
    const total_work = R * topk * N * K;
    const n_threads: usize = if (R >= 2 and total_work >= 262_144) @min(R, 8) else 1;
    if (n_threads <= 1) {
        gateUpRows(xb, slab, slots, out, 0, R, topk, N, K);
        return out;
    }
    const Ctx = struct {
        xb: []const u16,
        slab: []const u16,
        slots: []const i32,
        out: []f32,
        topk: usize,
        N: usize,
        K: usize,
        fn run(ctx: *const @This(), r0: usize, r1: usize) void {
            gateUpRows(ctx.xb, ctx.slab, ctx.slots, ctx.out, r0, r1, ctx.topk, ctx.N, ctx.K);
        }
    };
    const ctx = Ctx{ .xb = xb, .slab = slab, .slots = slots, .out = out, .topk = topk, .N = N, .K = K };
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    var i: usize = 0;
    while (i + 1 < n_threads) : (i += 1) {
        const r0 = (R * i) / n_threads;
        const r1 = (R * (i + 1)) / n_threads;
        threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{ &ctx, r0, r1 }) catch {
            Ctx.run(&ctx, r0, r1);
            continue;
        };
        spawned += 1;
    }
    {
        const r0 = (R * i) / n_threads;
        const r1 = (R * (i + 1)) / n_threads;
        Ctx.run(&ctx, r0, r1);
    }
    for (threads[0..spawned]) |th| th.join();
    return out;
}

fn gateUpRows(
    xb: []const u16,
    slab: []const u16,
    slots: []const i32,
    out: []f32,
    r0: usize,
    r1: usize,
    topk: usize,
    N: usize,
    K: usize,
) void {
    var r = r0;
    while (r < r1) : (r += 1) {
        for (0..topk) |k| {
            const slot: usize = @intCast(slots[r * topk + k]);
            for (0..N) |n| {
                const gbase = (slot * 2 * N + n) * K;
                const ubase = (slot * 2 * N + N + n) * K;
                var ga: f32 = 0;
                var ua: f32 = 0;
                var j: usize = 0;
                const xrow = r * K;
                while (j + 8 <= K) : (j += 8) {
                    const xv8 = @as(@Vector(8, f32), @bitCast(@as(@Vector(8, u32), xb[xrow + j ..][0..8].*) << @splat(16)));
                    const gv8 = @as(@Vector(8, f32), @bitCast(@as(@Vector(8, u32), slab[gbase + j ..][0..8].*) << @splat(16)));
                    const uv8 = @as(@Vector(8, f32), @bitCast(@as(@Vector(8, u32), slab[ubase + j ..][0..8].*) << @splat(16)));
                    ga += @reduce(.Add, xv8 * gv8);
                    ua += @reduce(.Add, xv8 * uv8);
                }
                while (j < K) : (j += 1) {
                    const xv = bfToF32(xb[xrow + j]);
                    ga += xv * bfToF32(slab[gbase + j]);
                    ua += xv * bfToF32(slab[ubase + j]);
                }
                out[(r * topk + k) * N + n] = siluF32(ga) * ua;
            }
        }
    }
}

fn downTruth(
    alloc: std.mem.Allocator,
    hb: []const u16,
    slab: []const u16,
    slots: []const i32,
    w: []const f32,
    R: usize,
    topk: usize,
    N: usize,
    K: usize,
) ![]f32 {
    const out = try alloc.alloc(f32, R * N);
    const total_work = R * topk * N * K;
    const n_threads: usize = if (R >= 2 and total_work >= 262_144) @min(R, 8) else 1;
    if (n_threads <= 1) {
        downRows(hb, slab, slots, w, out, 0, R, topk, N, K);
        return out;
    }
    const Ctx = struct {
        hb: []const u16,
        slab: []const u16,
        slots: []const i32,
        w: []const f32,
        out: []f32,
        topk: usize,
        N: usize,
        K: usize,
        fn run(ctx: *const @This(), r0: usize, r1: usize) void {
            downRows(ctx.hb, ctx.slab, ctx.slots, ctx.w, ctx.out, r0, r1, ctx.topk, ctx.N, ctx.K);
        }
    };
    const ctx = Ctx{ .hb = hb, .slab = slab, .slots = slots, .w = w, .out = out, .topk = topk, .N = N, .K = K };
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    var i: usize = 0;
    while (i + 1 < n_threads) : (i += 1) {
        const r0 = (R * i) / n_threads;
        const r1 = (R * (i + 1)) / n_threads;
        threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{ &ctx, r0, r1 }) catch {
            Ctx.run(&ctx, r0, r1);
            continue;
        };
        spawned += 1;
    }
    {
        const r0 = (R * i) / n_threads;
        const r1 = (R * (i + 1)) / n_threads;
        Ctx.run(&ctx, r0, r1);
    }
    for (threads[0..spawned]) |th| th.join();
    return out;
}

fn downRows(
    hb: []const u16,
    slab: []const u16,
    slots: []const i32,
    w: []const f32,
    out: []f32,
    r0: usize,
    r1: usize,
    topk: usize,
    N: usize,
    K: usize,
) void {
    var r = r0;
    while (r < r1) : (r += 1) {
        for (0..N) |n| {
            var total: f32 = 0;
            for (0..topk) |k| {
                const slot: usize = @intCast(slots[r * topk + k]);
                const dbase = (slot * N + n) * K;
                var acc: f32 = 0;
                var j: usize = 0;
                const hrow = (r * topk + k) * K;
                while (j + 8 <= K) : (j += 8) {
                    const hv8 = @as(@Vector(8, f32), @bitCast(@as(@Vector(8, u32), hb[hrow + j ..][0..8].*) << @splat(16)));
                    const dv8 = @as(@Vector(8, f32), @bitCast(@as(@Vector(8, u32), slab[dbase + j ..][0..8].*) << @splat(16)));
                    acc += @reduce(.Add, hv8 * dv8);
                }
                while (j < K) : (j += 1) {
                    acc += bfToF32(hb[hrow + j]) * bfToF32(slab[dbase + j]);
                }
                total += w[r * topk + k] * acc;
            }
            out[r * N + n] = total;
        }
    }
}

fn sliceTranspose(s: mlx.mlx_stream, slab: mlx.mlx_array, row0: c_int, row1: c_int) !mlx.mlx_array {
    const sh = mlx.getShape(slab);
    const strides = [_]c_int{ 1, 1, 1 };
    var raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(raw);
    try mlx.check(mlx.mlx_slice(&raw, slab, &[_]c_int{ 0, row0, 0 }, 3, &[_]c_int{ sh[0], row1, sh[2] }, 3, &strides, 3, s));
    var t = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(t);
    try mlx.check(mlx.mlx_transpose_axes(&t, raw, &[_]c_int{ 0, 2, 1 }, 3, s));
    return t;
}

fn gatherMmGateUp(s: mlx.mlx_stream, x: mlx.mlx_array, slab: mlx.mlx_array, slots: mlx.mlx_array, R: c_int, K: c_int, N: c_int) !mlx.mlx_array {
    const no_idx = mlx.mlx_array{ .ctx = null };
    var x4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x4);
    try mlx.check(mlx.mlx_reshape(&x4, x, &[_]c_int{ R, 1, 1, K }, 4, s));
    const gv = try sliceTranspose(s, slab, 0, N);
    defer _ = mlx.mlx_array_free(gv);
    const uv = try sliceTranspose(s, slab, N, 2 * N);
    defer _ = mlx.mlx_array_free(uv);
    var g4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g4);
    try mlx.check(mlx.mlx_gather_mm(&g4, x4, gv, no_idx, slots, false, s));
    var uu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(uu);
    try mlx.check(mlx.mlx_gather_mm(&uu, x4, uv, no_idx, slots, false, s));
    var g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g);
    try mlx.check(mlx.mlx_squeeze(&g, g4, s));
    var u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u);
    try mlx.check(mlx.mlx_squeeze(&u, uu, s));
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, g, s));
    var act = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act);
    try mlx.check(mlx.mlx_multiply(&act, g, sig, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_multiply(&out, act, u, s));
    return out;
}

fn gatherMmDownReduce(s: mlx.mlx_stream, h: mlx.mlx_array, down: mlx.mlx_array, slots: mlx.mlx_array, w: mlx.mlx_array, R: c_int, topk: c_int, K: c_int) !mlx.mlx_array {
    const no_idx = mlx.mlx_array{ .ctx = null };
    var h4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h4);
    try mlx.check(mlx.mlx_reshape(&h4, h, &[_]c_int{ R, topk, 1, K }, 4, s));
    var dv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dv);
    try mlx.check(mlx.mlx_transpose_axes(&dv, down, &[_]c_int{ 0, 2, 1 }, 3, s));
    var d4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d4);
    try mlx.check(mlx.mlx_gather_mm(&d4, h4, dv, no_idx, slots, false, s));
    var d3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d3);
    try mlx.check(mlx.mlx_squeeze(&d3, d4, s));
    var wb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wb);
    try mlx.check(mlx.mlx_astype(&wb, w, .bfloat16, s));
    var we = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(we);
    try mlx.check(mlx.mlx_expand_dims(&we, wb, -1, s));
    var weighted = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(weighted);
    try mlx.check(mlx.mlx_multiply(&weighted, d3, we, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_sum_axis(&out, weighted, -2, false, s));
    return out;
}

fn randomSlots(alloc: std.mem.Allocator, rnd: std.Random, R: usize, topk: usize, U: usize) ![]i32 {
    const slots = try alloc.alloc(i32, R * topk);
    for (slots) |*v| v.* = @intCast(rnd.uintLessThan(usize, U));
    for (0..R) |r| {
        slots[r * topk + 1] = slots[r * topk];
        if (topk > 4) slots[r * topk + 4] = slots[r * topk + 3];
    }
    if (R > 1) {
        for (0..topk) |k| slots[topk + k] = slots[k];
    }
    return slots;
}

fn runGateUpShape(alloc: std.mem.Allocator, s: mlx.mlx_stream, rnd: std.Random, U: c_int, R: c_int, topk: c_int, N: c_int, K: c_int) !void {
    var x = try randBf16(alloc, s, rnd, &[_]c_int{ R, K });
    defer x.deinit(alloc);
    var slab = try randBf16(alloc, s, rnd, &[_]c_int{ U, 2 * N, K });
    defer slab.deinit(alloc);
    const slots_host = try randomSlots(alloc, rnd, @intCast(R), @intCast(topk), @intCast(U));
    defer alloc.free(slots_host);
    const slots = try mlx.newData(slots_host.ptr, &[_]c_int{ R, topk }, .int32);
    defer _ = mlx.mlx_array_free(slots);

    const truth = try gateUpTruth(alloc, x.bits, slab.bits, slots_host, @intCast(R), @intCast(topk), @intCast(N), @intCast(K));
    defer alloc.free(truth);

    const kout = try gateUpSwiglu(s, x.arr, slab.arr, slots);
    defer _ = mlx.mlx_array_free(kout);
    const kvals = try readBf16(alloc, kout);
    defer alloc.free(kvals);

    const gout = try gatherMmGateUp(s, x.arr, slab.arr, slots, R, K, N);
    defer _ = mlx.mlx_array_free(gout);
    const gvals = try readBf16(alloc, gout);
    defer alloc.free(gvals);

    const ks = errStats(kvals, truth);
    const gs = errStats(gvals, truth);
    try testing.expect(ks.finite);
    try testing.expect(gs.finite);
    try testing.expect(ks.max <= gs.max);
    try testing.expect(ks.rms <= gs.rms);
}

fn runDownShape(alloc: std.mem.Allocator, s: mlx.mlx_stream, rnd: std.Random, U: c_int, R: c_int, topk: c_int, N: c_int, K: c_int) !void {
    var h = try randBf16(alloc, s, rnd, &[_]c_int{ R, topk, K });
    defer h.deinit(alloc);
    var slab = try randBf16(alloc, s, rnd, &[_]c_int{ U, N, K });
    defer slab.deinit(alloc);
    const slots_host = try randomSlots(alloc, rnd, @intCast(R), @intCast(topk), @intCast(U));
    defer alloc.free(slots_host);
    const slots = try mlx.newData(slots_host.ptr, &[_]c_int{ R, topk }, .int32);
    defer _ = mlx.mlx_array_free(slots);
    const w_host = try alloc.alloc(f32, @intCast(R * topk));
    defer alloc.free(w_host);
    for (w_host) |*v| v.* = rnd.float(f32);
    const w = try mlx.newData(w_host.ptr, &[_]c_int{ R, topk }, .float32);
    defer _ = mlx.mlx_array_free(w);

    const truth = try downTruth(alloc, h.bits, slab.bits, slots_host, w_host, @intCast(R), @intCast(topk), @intCast(N), @intCast(K));
    defer alloc.free(truth);

    const kout = try downReduce(s, h.arr, slab.arr, slots, w);
    defer _ = mlx.mlx_array_free(kout);
    const kvals = try readBf16(alloc, kout);
    defer alloc.free(kvals);

    const gout = try gatherMmDownReduce(s, h.arr, slab.arr, slots, w, R, topk, K);
    defer _ = mlx.mlx_array_free(gout);
    const gvals = try readBf16(alloc, gout);
    defer alloc.free(gvals);

    const ks = errStats(kvals, truth);
    const gs = errStats(gvals, truth);
    try testing.expect(ks.finite);
    try testing.expect(gs.finite);
    try testing.expect(ks.max <= gs.max);
    try testing.expect(ks.rms <= gs.rms);
}

test "bf16 slab gate+up+SwiGLU is no worse than the gather_mm reference against fp32 truth" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const alloc = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xB16C0DE1);
    const rnd = prng.random();
    for ([_]c_int{ 16, 64, 512 }) |U| {
        for ([_]c_int{ 1, 2, 4, 8, 16 }) |R| {
            try runGateUpShape(alloc, s, rnd, U, R, 10, 64, 128);
        }
    }
}

test "bf16 slab down+reduce is no worse than the gather_mm reference against fp32 truth" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const alloc = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xD0117EED);
    const rnd = prng.random();
    for ([_]c_int{ 16, 64, 512 }) |U| {
        for ([_]c_int{ 1, 2, 4, 8, 16 }) |R| {
            try runDownShape(alloc, s, rnd, U, R, 10, 128, 64);
        }
    }
}

test "bf16 slab kernels hold parity at the Qwen3.8-Flash-Next expert geometry" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const alloc = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x9E77E57);
    const rnd = prng.random();
    try runGateUpShape(alloc, s, rnd, 8, 1, 10, 640, 2560);
    try runDownShape(alloc, s, rnd, 8, 1, 10, 2560, 640);
}

const PARITY_VARIANTS = [_]struct { lanes: c_int, rpl: c_int, groups: c_int, stage: bool }{
    .{ .lanes = 8, .rpl = 0, .groups = 0, .stage = true },
    .{ .lanes = 8, .rpl = 0, .groups = 0, .stage = false },
    .{ .lanes = 1, .rpl = 1, .groups = 10, .stage = true },
    .{ .lanes = 2, .rpl = 2, .groups = 5, .stage = true },
    .{ .lanes = 8, .rpl = 0, .groups = 0, .stage = true },
    .{ .lanes = 8, .rpl = 4, .groups = 10, .stage = false },
    .{ .lanes = 8, .rpl = 4, .groups = 10, .stage = true },
    .{ .lanes = 8, .rpl = 8, .groups = 10, .stage = true },
    .{ .lanes = 8, .rpl = 4, .groups = 2, .stage = true },
    .{ .lanes = 8, .rpl = 4, .groups = 1, .stage = true },
    .{ .lanes = 16, .rpl = 2, .groups = 2, .stage = true },
    .{ .lanes = 32, .rpl = 4, .groups = 1, .stage = true },
};

test "bf16 slab kernels hold parity at every lane split and unroll width" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const alloc = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x1A4E5);
    const rnd = prng.random();
    const saved_gl = gateup_lpr;
    const saved_dl = down_lpr;
    const saved_gu = gateup_rows_per_lane;
    const saved_du = down_rows_per_lane;
    const saved_gr = down_slot_groups;
    const saved_st = down_stage_activation;
    defer {
        gateup_lpr = saved_gl;
        down_lpr = saved_dl;
        gateup_rows_per_lane = saved_gu;
        down_rows_per_lane = saved_du;
        down_slot_groups = saved_gr;
        down_stage_activation = saved_st;
    }
    for (PARITY_VARIANTS) |v| {
        gateup_lpr = v.lanes;
        down_lpr = v.lanes;
        gateup_rows_per_lane = v.rpl;
        down_rows_per_lane = v.rpl;
        down_slot_groups = v.groups;
        down_stage_activation = v.stage;
        try runGateUpShape(alloc, s, rnd, 8, 2, 10, 32, 128);
        try runDownShape(alloc, s, rnd, 8, 2, 10, 64, 56);
    }
}

test "bf16 slab down+reduce sums the top-k partials in ascending k order" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const alloc = testing.allocator;
    const U: c_int = 4;
    const R: c_int = 1;
    const topk: c_int = 10;
    const N: c_int = 8;
    const K: c_int = 8;

    const hvals = try alloc.alloc(f32, @intCast(R * topk * K));
    defer alloc.free(hvals);
    @memset(hvals, 0);
    for (0..@intCast(topk)) |k| hvals[k * @as(usize, @intCast(K))] = 1.0;
    var h = try fromF32(alloc, s, hvals, &[_]c_int{ R, topk, K });
    defer h.deinit(alloc);

    const dvals = try alloc.alloc(f32, @intCast(U * N * K));
    defer alloc.free(dvals);
    @memset(dvals, 0);
    for (0..@intCast(U)) |u| {
        for (0..@intCast(N)) |n| dvals[(u * @as(usize, @intCast(N)) + n) * @as(usize, @intCast(K))] = 1.0;
    }
    var slab = try fromF32(alloc, s, dvals, &[_]c_int{ U, N, K });
    defer slab.deinit(alloc);

    const slots_host = try alloc.alloc(i32, @intCast(R * topk));
    defer alloc.free(slots_host);
    @memset(slots_host, 0);
    const slots = mlx.mlx_array_new_data(slots_host.ptr, &[_]c_int{ R, topk }, 2, .int32);
    defer _ = mlx.mlx_array_free(slots);

    const w_host = try alloc.alloc(f32, @intCast(R * topk));
    defer alloc.free(w_host);
    @memset(w_host, 0);
    w_host[0] = 1.0;
    w_host[1] = 1.0e20;
    w_host[2] = -1.0e20;
    const w = mlx.mlx_array_new_data(w_host.ptr, &[_]c_int{ R, topk }, 2, .float32);
    defer _ = mlx.mlx_array_free(w);

    const kout = try downReduce(s, h.arr, slab.arr, slots, w);
    defer _ = mlx.mlx_array_free(kout);
    const kvals = try readBf16(alloc, kout);
    defer alloc.free(kvals);
    for (kvals) |v| try testing.expectEqual(@as(f32, 0.0), v);
}

test "bf16 slab down kernel is preferred across its measured row range" {
    try testing.expect(!downKernelPreferred(0));
    try testing.expect(downKernelPreferred(1));
    try testing.expect(downKernelPreferred(2));
    try testing.expect(downKernelPreferred(4));
    try testing.expect(downKernelPreferred(8));
    try testing.expect(downKernelPreferred(@intCast(MAX_ROWS)));
    try testing.expect(!downKernelPreferred(@intCast(MAX_ROWS + 1)));
    try testing.expectEqual(@as(usize, 1), DOWN_KERNEL_MIN_ROWS);
}

test "bf16 slab kernels decline outside their contract" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const alloc = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xDEC11E);
    const rnd = prng.random();
    const U: c_int = 4;
    const N: c_int = 16;
    const K: c_int = 32;
    const topk: c_int = 4;

    var slab = try randBf16(alloc, s, rnd, &[_]c_int{ U, 2 * N, K });
    defer slab.deinit(alloc);
    var down = try randBf16(alloc, s, rnd, &[_]c_int{ U, N, K });
    defer down.deinit(alloc);
    var x = try randBf16(alloc, s, rnd, &[_]c_int{ 1, K });
    defer x.deinit(alloc);
    var hh = try randBf16(alloc, s, rnd, &[_]c_int{ 1, topk, K });
    defer hh.deinit(alloc);

    const ok_host = try alloc.alloc(i32, @intCast(topk));
    defer alloc.free(ok_host);
    @memset(ok_host, 1);
    const ok_slots = mlx.mlx_array_new_data(ok_host.ptr, &[_]c_int{ 1, topk }, 2, .int32);
    defer _ = mlx.mlx_array_free(ok_slots);
    const w_host = try alloc.alloc(f32, @intCast(topk));
    defer alloc.free(w_host);
    @memset(w_host, 0.5);
    const w = mlx.mlx_array_new_data(w_host.ptr, &[_]c_int{ 1, topk }, 2, .float32);
    defer _ = mlx.mlx_array_free(w);

    var empty = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(empty);
    const strides = [_]c_int{ 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&empty, slab.arr, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 0, 2 * N, K }, 3, &strides, 3, s));
    try expectError(error.EmptySlab, gateUpSwiglu(s, x.arr, empty, ok_slots));

    var empty_down = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(empty_down);
    try mlx.check(mlx.mlx_slice(&empty_down, down.arr, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 0, N, K }, 3, &strides, 3, s));
    try expectError(error.EmptySlab, downReduce(s, hh.arr, empty_down, ok_slots, w));

    var wide = try randBf16(alloc, s, rnd, &[_]c_int{ MAX_ROWS + 1, K });
    defer wide.deinit(alloc);
    const wide_host = try alloc.alloc(i32, @intCast((MAX_ROWS + 1) * topk));
    defer alloc.free(wide_host);
    @memset(wide_host, 0);
    const wide_slots = mlx.mlx_array_new_data(wide_host.ptr, &[_]c_int{ MAX_ROWS + 1, topk }, 2, .int32);
    defer _ = mlx.mlx_array_free(wide_slots);
    try expectError(error.RowsOutOfRange, gateUpSwiglu(s, wide.arr, slab.arr, wide_slots));
    var wide_h = try randBf16(alloc, s, rnd, &[_]c_int{ MAX_ROWS + 1, topk, K });
    defer wide_h.deinit(alloc);
    const wide_w_host = try alloc.alloc(f32, @intCast((MAX_ROWS + 1) * topk));
    defer alloc.free(wide_w_host);
    @memset(wide_w_host, 0.5);
    const wide_w = mlx.mlx_array_new_data(wide_w_host.ptr, &[_]c_int{ MAX_ROWS + 1, topk }, 2, .float32);
    defer _ = mlx.mlx_array_free(wide_w);
    try expectError(error.RowsOutOfRange, downReduce(s, wide_h.arr, down.arr, wide_slots, wide_w));

    const bad_host = try alloc.alloc(i32, @intCast(topk));
    defer alloc.free(bad_host);
    @memset(bad_host, 0);
    bad_host[topk - 1] = U;
    const bad_slots = mlx.mlx_array_new_data(bad_host.ptr, &[_]c_int{ 1, topk }, 2, .int32);
    defer _ = mlx.mlx_array_free(bad_slots);
    try expectError(error.SlotOutOfRange, gateUpSwiglu(s, x.arr, slab.arr, bad_slots));
    try expectError(error.SlotOutOfRange, downReduce(s, hh.arr, down.arr, bad_slots, w));

    const neg_host = try alloc.alloc(i32, @intCast(topk));
    defer alloc.free(neg_host);
    @memset(neg_host, 0);
    neg_host[0] = -1;
    const neg_slots = mlx.mlx_array_new_data(neg_host.ptr, &[_]c_int{ 1, topk }, 2, .int32);
    defer _ = mlx.mlx_array_free(neg_slots);
    try expectError(error.SlotOutOfRange, gateUpSwiglu(s, x.arr, slab.arr, neg_slots));
}

fn residentTruth(
    alloc: std.mem.Allocator,
    xb: []const u16,
    gb: []const u16,
    ub: []const u16,
    db: []const u16,
    inds: []const u32,
    w: []const f32,
    R: usize,
    topk: usize,
    H: usize,
    I: usize,
) ![]f32 {
    const h_mid = try alloc.alloc(u16, R * topk * I);
    defer alloc.free(h_mid);
    for (0..R) |r| {
        for (0..topk) |k| {
            const eid: usize = inds[r * topk + k];
            for (0..I) |i_idx| {
                var ga: f32 = 0;
                var ua: f32 = 0;
                const row_base = (eid * I + i_idx) * H;
                for (0..H) |j| {
                    const xv = bfToF32(xb[r * H + j]);
                    ga += xv * bfToF32(gb[row_base + j]);
                    ua += xv * bfToF32(ub[row_base + j]);
                }
                const f = siluF32(ga) * ua;
                const raw: u32 = @bitCast(f);
                h_mid[(r * topk + k) * I + i_idx] = @truncate((raw +% 0x7FFF +% ((raw >> 16) & 1)) >> 16);
            }
        }
    }
    const out = try alloc.alloc(f32, R * H);
    for (0..R) |r| {
        for (0..H) |h_idx| {
            var total: f32 = 0;
            for (0..topk) |k| {
                const eid: usize = inds[r * topk + k];
                var acc: f32 = 0;
                const dbase = (eid * H + h_idx) * I;
                for (0..I) |j| {
                    acc += bfToF32(h_mid[(r * topk + k) * I + j]) * bfToF32(db[dbase + j]);
                }
                total += w[r * topk + k] * acc;
            }
            out[r * H + h_idx] = total;
        }
    }
    return out;
}

fn fillDeterministicBf16(bits: []u16, scale: f32, seed: u64) void {
    var st: u64 = seed;
    for (bits) |*b| {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        const u: f32 = @as(f32, @floatFromInt(@as(u32, @truncate(st)) & 0xFFFF)) / 65535.0 - 0.5;
        const raw: u32 = @bitCast(u * scale);
        b.* = @truncate((raw +% 0x7FFF +% ((raw >> 16) & 1)) >> 16);
    }
}

test "bf16 resident fused MoE holds parity on 2048x512 (K=8) and 2560x640 (K=10) geometries across rows 1..16" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const alloc = testing.allocator;

    const Geos = [_]struct { E: c_int, K: c_int, H: c_int, I: c_int }{
        .{ .E = 16, .K = 8, .H = 2048, .I = 512 },
        .{ .E = 16, .K = 10, .H = 2560, .I = 640 },
    };
    var prng = std.Random.DefaultPrng.init(0xB16F0E42);
    const rnd = prng.random();

    for (Geos) |geo| {
        const gw_raw = try makeBenchBf16(alloc, &[_]c_int{ geo.E, geo.I, geo.H }, 0.05, 0x101 + @as(u64, @intCast(geo.H)));
        defer _ = mlx.mlx_array_free(gw_raw);
        const uw_raw = try makeBenchBf16(alloc, &[_]c_int{ geo.E, geo.I, geo.H }, 0.05, 0x202 + @as(u64, @intCast(geo.H)));
        defer _ = mlx.mlx_array_free(uw_raw);
        const dw_raw = try makeBenchBf16(alloc, &[_]c_int{ geo.E, geo.H, geo.I }, 0.05, 0x303 + @as(u64, @intCast(geo.H)));
        defer _ = mlx.mlx_array_free(dw_raw);

        var gw_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gw_t);
        try mlx.check(mlx.mlx_transpose_axes(&gw_t, gw_raw, &[_]c_int{ 0, 2, 1 }, 3, s));
        var uw_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(uw_t);
        try mlx.check(mlx.mlx_transpose_axes(&uw_t, uw_raw, &[_]c_int{ 0, 2, 1 }, 3, s));
        var dw_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dw_t);
        try mlx.check(mlx.mlx_transpose_axes(&dw_t, dw_raw, &[_]c_int{ 0, 2, 1 }, 3, s));
        try mlx.check(mlx.mlx_array_eval(gw_t));
        try mlx.check(mlx.mlx_array_eval(uw_t));
        try mlx.check(mlx.mlx_array_eval(dw_t));

        for ([_]c_int{ 1, 2, 4, 8, 16 }) |R| {
            const x = try makeBenchBf16(alloc, &[_]c_int{ R, geo.H }, 1.0, 0x404 + @as(u64, @intCast(R * geo.H)));
            defer _ = mlx.mlx_array_free(x);
            const ih = try alloc.alloc(u32, @intCast(R * geo.K));
            defer alloc.free(ih);
            const ih32 = try alloc.alloc(i32, @intCast(R * geo.K));
            defer alloc.free(ih32);
            for (0..@intCast(R * geo.K)) |idx| {
                // Intentionally cluster some experts so duplicate expert IDs across rows are exercised at every R > 1.
                const e: u32 = if (idx % 3 == 0) @intCast(idx % 4) else @intCast(rnd.uintLessThan(usize, @intCast(geo.E)));
                ih[idx] = e;
                ih32[idx] = @intCast(e);
            }
            const inds_u32 = try mlx.newData(ih.ptr, &[_]c_int{ R, geo.K }, .uint32);
            defer _ = mlx.mlx_array_free(inds_u32);
            const inds_i32 = try mlx.newData(ih32.ptr, &[_]c_int{ R, geo.K }, .int32);
            defer _ = mlx.mlx_array_free(inds_i32);

            const wh = try alloc.alloc(f32, @intCast(R * geo.K));
            defer alloc.free(wh);
            for (wh) |*v| v.* = (rnd.float(f32) + 0.1) / @as(f32, @floatFromInt(geo.K));
            const w32 = try mlx.newData(wh.ptr, &[_]c_int{ R, geo.K }, .float32);
            defer _ = mlx.mlx_array_free(w32);
            var wbf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wbf);
            try mlx.check(mlx.mlx_astype(&wbf, w32, .bfloat16, s));

            const stock_out = if (R == 1)
                try benchStockResUnsorted(s, x, gw_t, uw_t, dw_t, inds_u32, wbf, R, geo.K, geo.H)
            else
                try benchStockResSorted(s, x, gw_t, uw_t, dw_t, inds_u32, wbf, R, geo.K, geo.H);
            defer _ = mlx.mlx_array_free(stock_out);
            const stock_vals = try readBf16(alloc, stock_out);
            defer alloc.free(stock_vals);

            // Test residentMoeFused with u32 inds + bf16 weights
            const fused_out = (try residentMoeFused(s, x, gw_t, uw_t, dw_t, inds_u32, wbf)) orelse return error.ResidentFusedDeclined;
            defer _ = mlx.mlx_array_free(fused_out);
            const fused_vals = try readBf16(alloc, fused_out);
            defer alloc.free(fused_vals);
            const st = errStats(fused_vals, stock_vals);
            try testing.expect(st.finite);
            try testing.expect(st.max <= 2e-2);

            // Test i32 inds + f32 weights (moe_scores_f32 path) on R=1 (direct) and R=8 (chunked)
            if (R == 1 or R == 8) {
                const f32_out = (try residentMoeFused(s, x, gw_t, uw_t, dw_t, inds_i32, w32)) orelse return error.ResidentFusedDeclined;
                defer _ = mlx.mlx_array_free(f32_out);
                const f32_vals = try readBf16(alloc, f32_out);
                defer alloc.free(f32_vals);
                const st_f32 = errStats(f32_vals, stock_vals);
                try testing.expect(st_f32.finite);
                try testing.expect(st_f32.max <= 2e-2);
            }

            // Also verify streamed downReduceStreamed on exact geometry at R=1 and R=8
            if (R == 1 or R == 8) {
                const h_mid = (try resGateUpSwiglu(s, x, gw_t, uw_t, inds_u32)) orelse return error.ResGateUpDeclined;
                defer _ = mlx.mlx_array_free(h_mid);
                const sd_out = (try downReduceStreamed(s, h_mid, dw_raw, inds_i32, wbf)) orelse return error.StreamedDownDeclined;
                defer _ = mlx.mlx_array_free(sd_out);
                const sd_vals = try readBf16(alloc, sd_out);
                defer alloc.free(sd_vals);
                const st_sd = errStats(sd_vals, stock_vals);
                try testing.expect(st_sd.finite);
                try testing.expect(st_sd.max <= 2e-2);
            }
        }
    }
}

test "bf16 resident fused MoE handles duplicate experts, multi-chunk splits, tail dims, and extreme weights" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const alloc = testing.allocator;

    // 1. Non-128-multiple K tail (H=136, I=72) and odd N (I=70 -> wait K=72 is %4==0, N=70 is not %4==0 for gate/up!)
    //    plus 100% duplicate expert across all 16 rows (exercises 4-token chunk splitting: 16 -> 4+4+4+4) and mixed 1/2/3/4/5/7 counts.
    {
        const E: c_int = 8;
        const K: c_int = 4;
        const H: c_int = 136; // 136 % 128 != 0 (tests K-tail!) and H % 4 == 0
        const I: c_int = 72; // 72 % 128 != 0 (tests K-tail on down!)
        const R: c_int = 16;

        const gbits = try alloc.alloc(u16, @intCast(E * I * H));
        defer alloc.free(gbits);
        fillDeterministicBf16(gbits, 0.25, 0xA1);
        const ubits = try alloc.alloc(u16, @intCast(E * I * H));
        defer alloc.free(ubits);
        fillDeterministicBf16(ubits, 0.25, 0xB2);
        const dbits = try alloc.alloc(u16, @intCast(E * H * I));
        defer alloc.free(dbits);
        fillDeterministicBf16(dbits, 0.25, 0xC3);
        const xbits = try alloc.alloc(u16, @intCast(R * H));
        defer alloc.free(xbits);
        fillDeterministicBf16(xbits, 1.0, 0xD4);

        const gw_raw = try mlx.newData(gbits.ptr, &[_]c_int{ E, I, H }, .bfloat16);
        defer _ = mlx.mlx_array_free(gw_raw);
        const uw_raw = try mlx.newData(ubits.ptr, &[_]c_int{ E, I, H }, .bfloat16);
        defer _ = mlx.mlx_array_free(uw_raw);
        const dw_raw = try mlx.newData(dbits.ptr, &[_]c_int{ E, H, I }, .bfloat16);
        defer _ = mlx.mlx_array_free(dw_raw);
        const x = try mlx.newData(xbits.ptr, &[_]c_int{ R, H }, .bfloat16);
        defer _ = mlx.mlx_array_free(x);

        var gw_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gw_t);
        try mlx.check(mlx.mlx_transpose_axes(&gw_t, gw_raw, &[_]c_int{ 0, 2, 1 }, 3, s));
        var uw_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(uw_t);
        try mlx.check(mlx.mlx_transpose_axes(&uw_t, uw_raw, &[_]c_int{ 0, 2, 1 }, 3, s));
        var dw_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dw_t);
        try mlx.check(mlx.mlx_transpose_axes(&dw_t, dw_raw, &[_]c_int{ 0, 2, 1 }, 3, s));
        try mlx.check(mlx.mlx_array_eval(gw_t));
        try mlx.check(mlx.mlx_array_eval(uw_t));
        try mlx.check(mlx.mlx_array_eval(dw_t));

        // Slot 0 of every row -> expert 0 (16x collision -> 4 chunks of 4!)
        // Slot 1..3 -> mix of counts 1, 2, 3, 5, 7 across experts 1..7.
        const ih = try alloc.alloc(u32, @intCast(R * K));
        defer alloc.free(ih);
        const wh = try alloc.alloc(f32, @intCast(R * K));
        defer alloc.free(wh);
        for (0..@intCast(R)) |r| {
            ih[r * 4 + 0] = 0; // 16 hits
            ih[r * 4 + 1] = if (r < 7) 1 else if (r < 12) 2 else if (r < 15) 3 else 4; // 7, 5, 3, 1 hits
            ih[r * 4 + 2] = if (r < 2) 5 else 6; // 2, 14 hits
            ih[r * 4 + 3] = 7; // 16 hits
            wh[r * 4 + 0] = 0.4;
            wh[r * 4 + 1] = -0.25;
            wh[r * 4 + 2] = 0.0; // zero weight edge case
            wh[r * 4 + 3] = 0.6;
        }
        const inds = try mlx.newData(ih.ptr, &[_]c_int{ R, K }, .uint32);
        defer _ = mlx.mlx_array_free(inds);
        const w32 = try mlx.newData(wh.ptr, &[_]c_int{ R, K }, .float32);
        defer _ = mlx.mlx_array_free(w32);

        const truth = try residentTruth(alloc, xbits, gbits, ubits, dbits, ih, wh, @intCast(R), @intCast(K), @intCast(H), @intCast(I));
        defer alloc.free(truth);

        const out = (try residentMoeFused(s, x, gw_t, uw_t, dw_t, inds, w32)) orelse return error.ResidentFusedDeclined;
        defer _ = mlx.mlx_array_free(out);
        const got = try readBf16(alloc, out);
        defer alloc.free(got);
        const st = errStats(got, truth);
        try testing.expect(st.finite);
        try testing.expect(st.max <= 2e-2);
    }

    // 2. Ascending-K cancellation test (1.0 + 1e20 - 1e20 == 0.0) on downReduceReg (both SSG>1 and SSG==1) and residentMoeGrouped (WEIGHTED_SUM).
    {
        const E: c_int = 4;
        const K: c_int = 8;
        const H: c_int = 16;
        const I: c_int = 16;
        const ones_h = try alloc.alloc(f32, @intCast(K * I));
        defer alloc.free(ones_h);
        @memset(ones_h, 0);
        for (0..@intCast(K)) |k| ones_h[k * @as(usize, @intCast(I))] = 1.0;
        var h1 = try fromF32(alloc, s, ones_h, &[_]c_int{ 1, K, I });
        defer h1.deinit(alloc);

        const dvals = try alloc.alloc(f32, @intCast(E * H * I));
        defer alloc.free(dvals);
        @memset(dvals, 0);
        for (0..@intCast(E)) |e| {
            for (0..@intCast(H)) |n| dvals[(e * @as(usize, @intCast(H)) + n) * @as(usize, @intCast(I))] = 1.0;
        }
        var d_slab = try fromF32(alloc, s, dvals, &[_]c_int{ E, H, I });
        defer d_slab.deinit(alloc);
        var d_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(d_t);
        try mlx.check(mlx.mlx_transpose_axes(&d_t, d_slab.arr, &[_]c_int{ 0, 2, 1 }, 3, s));
        try mlx.check(mlx.mlx_array_eval(d_t));

        const slots_h = [_]u32{ 0, 0, 0, 0, 0, 0, 0, 0 };
        const slots = try mlx.newData(&slots_h, &[_]c_int{ 1, K }, .uint32);
        defer _ = mlx.mlx_array_free(slots);
        const w_h = [_]f32{ 1.0, 1.0e20, -1.0e20, 0.0, 0.0, 0.0, 0.0, 0.0 };
        const w32 = try mlx.newData(&w_h, &[_]c_int{ 1, K }, .float32);
        defer _ = mlx.mlx_array_free(w32);

        const saved_ssg = down_v2_ssg;
        defer down_v2_ssg = saved_ssg;
        for ([_]c_int{ 1, 4 }) |ssg_v| {
            down_v2_ssg = ssg_v;
            const y = (try downReduceReg(s, h1.arr, d_t, slots, w32, true)) orelse return error.DownRegDeclined;
            defer _ = mlx.mlx_array_free(y);
            const yv = try readBf16(alloc, y);
            defer alloc.free(yv);
            for (yv) |v| try testing.expectEqual(@as(f32, 0.0), v);
        }

        // Same ascending-K cancellation test through residentMoeGrouped (WEIGHTED_SUM, R*K = 40 >= RESIDENT_CHUNKED_MIN_SLOTS).
        const Rg: c_int = 5;
        const xg_vals = try alloc.alloc(f32, @intCast(Rg * H));
        defer alloc.free(xg_vals);
        @memset(xg_vals, 0);
        for (0..@intCast(Rg)) |r| xg_vals[r * @as(usize, @intCast(H))] = 1.0;
        var xg = try fromF32(alloc, s, xg_vals, &[_]c_int{ Rg, H });
        defer xg.deinit(alloc);

        const g_vals = try alloc.alloc(f32, @intCast(E * I * H));
        defer alloc.free(g_vals);
        const u_vals = try alloc.alloc(f32, @intCast(E * I * H));
        defer alloc.free(u_vals);
        @memset(g_vals, 0);
        @memset(u_vals, 0);
        // silu(64) == 64 exact in FP32/BF16, so silu(64) * (1/64) == 1.0 exact (power of 2 -> exact FMA product).
        for (0..@intCast(E)) |e| {
            g_vals[e * @as(usize, @intCast(I * H))] = 64.0;
            u_vals[e * @as(usize, @intCast(I * H))] = 1.0 / 64.0;
        }
        var g_slab = try fromF32(alloc, s, g_vals, &[_]c_int{ E, I, H });
        defer g_slab.deinit(alloc);
        var u_slab = try fromF32(alloc, s, u_vals, &[_]c_int{ E, I, H });
        defer u_slab.deinit(alloc);
        var g_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g_t);
        try mlx.check(mlx.mlx_transpose_axes(&g_t, g_slab.arr, &[_]c_int{ 0, 2, 1 }, 3, s));
        var u_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(u_t);
        try mlx.check(mlx.mlx_transpose_axes(&u_t, u_slab.arr, &[_]c_int{ 0, 2, 1 }, 3, s));
        try mlx.check(mlx.mlx_array_eval(g_t));
        try mlx.check(mlx.mlx_array_eval(u_t));

        const g_slots_h = try alloc.alloc(u32, @intCast(Rg * K));
        defer alloc.free(g_slots_h);
        @memset(g_slots_h, 0);
        const g_slots = try mlx.newData(g_slots_h.ptr, &[_]c_int{ Rg, K }, .uint32);
        defer _ = mlx.mlx_array_free(g_slots);
        const g_wh = try alloc.alloc(f32, @intCast(Rg * K));
        defer alloc.free(g_wh);
        for (0..@intCast(Rg)) |r| {
            const base = r * @as(usize, @intCast(K));
            g_wh[base + 0] = 1.0;
            g_wh[base + 1] = 1.0e20;
            g_wh[base + 2] = -1.0e20;
            for (3..@intCast(K)) |kk| g_wh[base + kk] = 0.0;
        }
        const g_w32 = try mlx.newData(g_wh.ptr, &[_]c_int{ Rg, K }, .float32);
        defer _ = mlx.mlx_array_free(g_w32);
        const yg = (try residentMoeFused(s, xg.arr, g_t, u_t, d_t, g_slots, g_w32)) orelse return error.ResidentGroupedDeclined;
        defer _ = mlx.mlx_array_free(yg);
        const ygv = try readBf16(alloc, yg);
        defer alloc.free(ygv);
        for (ygv) |v| try testing.expectEqual(@as(f32, 0.0), v);
    }
}

test "bf16 resident fused MoE declines outside its contract and supports packed gate+up strides" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const alloc = testing.allocator;
    const E: c_int = 4;
    const K: c_int = 4;
    const H: c_int = 32;
    const I: c_int = 16;

    const x = try makeBenchBf16(alloc, &[_]c_int{ 1, H }, 1.0, 0x71);
    defer _ = mlx.mlx_array_free(x);
    // Packed [E, 2*I, H] sliced into gate/up + transposed -> non-compact expert stride (2*I*H)!
    const packed_gu = try makeBenchBf16(alloc, &[_]c_int{ E, 2 * I, H }, 0.2, 0x72);
    defer _ = mlx.mlx_array_free(packed_gu);
    const dw_raw = try makeBenchBf16(alloc, &[_]c_int{ E, H, I }, 0.2, 0x73);
    defer _ = mlx.mlx_array_free(dw_raw);
    const strides = [_]c_int{ 1, 1, 1 };
    var g_sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_sl);
    try mlx.check(mlx.mlx_slice(&g_sl, packed_gu, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ E, I, H }, 3, &strides, 3, s));
    var u_sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u_sl);
    try mlx.check(mlx.mlx_slice(&u_sl, packed_gu, &[_]c_int{ 0, I, 0 }, 3, &[_]c_int{ E, 2 * I, H }, 3, &strides, 3, s));
    var gw_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gw_t);
    try mlx.check(mlx.mlx_transpose_axes(&gw_t, g_sl, &[_]c_int{ 0, 2, 1 }, 3, s));
    var uw_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(uw_t);
    try mlx.check(mlx.mlx_transpose_axes(&uw_t, u_sl, &[_]c_int{ 0, 2, 1 }, 3, s));
    var dw_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dw_t);
    try mlx.check(mlx.mlx_transpose_axes(&dw_t, dw_raw, &[_]c_int{ 0, 2, 1 }, 3, s));
    try mlx.check(mlx.mlx_array_eval(gw_t));
    try mlx.check(mlx.mlx_array_eval(uw_t));
    try mlx.check(mlx.mlx_array_eval(dw_t));

    const ih = [_]u32{ 0, 1, 2, 3 };
    const inds = try mlx.newData(&ih, &[_]c_int{ 1, K }, .uint32);
    defer _ = mlx.mlx_array_free(inds);
    const wh = [_]f32{ 0.25, 0.25, 0.25, 0.25 };
    const w32 = try mlx.newData(&wh, &[_]c_int{ 1, K }, .float32);
    defer _ = mlx.mlx_array_free(w32);
    var wbf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wbf);
    try mlx.check(mlx.mlx_astype(&wbf, w32, .bfloat16, s));

    // Packed strided view MUST work accurately and match stock gather_mm
    const fused = (try residentMoeFused(s, x, gw_t, uw_t, dw_t, inds, wbf)) orelse return error.PackedStrideDeclined;
    defer _ = mlx.mlx_array_free(fused);
    const stock = try benchStockResUnsorted(s, x, gw_t, uw_t, dw_t, inds, wbf, 1, K, H);
    defer _ = mlx.mlx_array_free(stock);
    const fv = try readBf16(alloc, fused);
    defer alloc.free(fv);
    const sv = try readBf16(alloc, stock);
    defer alloc.free(sv);
    const st = errStats(fv, sv);
    try testing.expect(st.finite);
    try testing.expect(st.max <= 2e-2);

    // Contiguous [E, H, I] (materialized transpose, strides[1] == I != 1) MUST decline cleanly (return null).
    var gw_contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gw_contig);
    try mlx.check(mlx.mlx_contiguous(&gw_contig, gw_t, false, s));
    try mlx.check(mlx.mlx_array_eval(gw_contig));
    try testing.expect((try residentMoeFused(s, x, gw_contig, uw_t, dw_t, inds, wbf)) == null);

    // Rows past RESIDENT_MAX_ROWS MUST decline cleanly (return null).
    const x_wide = try makeBenchBf16(alloc, &[_]c_int{ RESIDENT_MAX_ROWS + 1, H }, 1.0, 0x74);
    defer _ = mlx.mlx_array_free(x_wide);
    const wide_ih = try alloc.alloc(u32, @intCast((RESIDENT_MAX_ROWS + 1) * K));
    defer alloc.free(wide_ih);
    @memset(wide_ih, 0);
    const wide_inds = try mlx.newData(wide_ih.ptr, &[_]c_int{ RESIDENT_MAX_ROWS + 1, K }, .uint32);
    defer _ = mlx.mlx_array_free(wide_inds);
    const wide_wh = try alloc.alloc(f32, @intCast((RESIDENT_MAX_ROWS + 1) * K));
    defer alloc.free(wide_wh);
    @memset(wide_wh, 0.25);
    const wide_w = try mlx.newData(wide_wh.ptr, &[_]c_int{ RESIDENT_MAX_ROWS + 1, K }, .float32);
    defer _ = mlx.mlx_array_free(wide_w);
    try testing.expect((try residentMoeFused(s, x_wide, gw_t, uw_t, dw_t, wide_inds, wide_w)) == null);

    // Unevaluated MLX transpose view MUST decline cleanly (no unchecked mlx_array_strides read).
    var gw_uneval = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gw_uneval);
    try mlx.check(mlx.mlx_transpose_axes(&gw_uneval, g_sl, &[_]c_int{ 0, 2, 1 }, 3, s));
    if (!mlx.engine.isOurs(gw_uneval)) {
        try testing.expect((try residentMoeFused(s, x, gw_uneval, uw_t, dw_t, inds, wbf)) == null);
    }

    // K == 4 (buffer size < 8 on MLX) MUST decline cleanly on both H = 4 and I = 4.
    {
        const x4 = try makeBenchBf16(alloc, &[_]c_int{ 1, 4 }, 1.0, 0x75);
        defer _ = mlx.mlx_array_free(x4);
        const g4_raw = try makeBenchBf16(alloc, &[_]c_int{ E, 16, 4 }, 0.2, 0x76);
        defer _ = mlx.mlx_array_free(g4_raw);
        const d4_raw = try makeBenchBf16(alloc, &[_]c_int{ E, 4, 16 }, 0.2, 0x77);
        defer _ = mlx.mlx_array_free(d4_raw);
        var g4_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g4_t);
        try mlx.check(mlx.mlx_transpose_axes(&g4_t, g4_raw, &[_]c_int{ 0, 2, 1 }, 3, s));
        var d4_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(d4_t);
        try mlx.check(mlx.mlx_transpose_axes(&d4_t, d4_raw, &[_]c_int{ 0, 2, 1 }, 3, s));
        try mlx.check(mlx.mlx_array_eval(g4_t));
        try mlx.check(mlx.mlx_array_eval(d4_t));
        try testing.expect((try residentMoeFused(s, x4, g4_t, g4_t, d4_t, inds, wbf)) == null);

        const x16 = try makeBenchBf16(alloc, &[_]c_int{ 1, 16 }, 1.0, 0x78);
        defer _ = mlx.mlx_array_free(x16);
        const g16_raw = try makeBenchBf16(alloc, &[_]c_int{ E, 4, 16 }, 0.2, 0x79);
        defer _ = mlx.mlx_array_free(g16_raw);
        const d16_raw = try makeBenchBf16(alloc, &[_]c_int{ E, 16, 4 }, 0.2, 0x7a);
        defer _ = mlx.mlx_array_free(d16_raw);
        var g16_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g16_t);
        try mlx.check(mlx.mlx_transpose_axes(&g16_t, g16_raw, &[_]c_int{ 0, 2, 1 }, 3, s));
        var d16_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(d16_t);
        try mlx.check(mlx.mlx_transpose_axes(&d16_t, d16_raw, &[_]c_int{ 0, 2, 1 }, 3, s));
        try mlx.check(mlx.mlx_array_eval(g16_t));
        try mlx.check(mlx.mlx_array_eval(d16_t));
        try testing.expect((try residentMoeFused(s, x16, g16_t, g16_t, d16_t, inds, wbf)) == null);
    }

    // Null array handles MUST decline cleanly without crashing.
    const empty = mlx.mlx_array{ .ctx = null };
    try testing.expect((try residentMoeFused(s, empty, gw_t, uw_t, dw_t, inds, wbf)) == null);
    try testing.expect((try residentMoeFused(s, x, gw_t, uw_t, dw_t, empty, wbf)) == null);
    try testing.expect((try residentMoeFused(s, x, gw_t, uw_t, dw_t, inds, empty)) == null);
    try testing.expect((try resGateUpSwiglu(s, empty, gw_t, uw_t, inds)) == null);
    try testing.expect((try resGateUpSwiglu(s, x, gw_t, uw_t, empty)) == null);
    try testing.expect((try downReduceReg(s, empty, dw_t, inds, wbf, true)) == null);
    try testing.expect((try downReduceStreamed(s, empty, dw_raw, inds, wbf)) == null);
}

fn benchStockResUnsorted(s: mlx.mlx_stream, x: mlx.mlx_array, gw: mlx.mlx_array, uw: mlx.mlx_array, dw: mlx.mlx_array, inds: mlx.mlx_array, w: mlx.mlx_array, R: c_int, topk: c_int, H: c_int) !mlx.mlx_array {
    const trunk_kernels = @import("trunk_kernels.zig");
    const no_idx = mlx.mlx_array{ .ctx = null };
    var x5 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x5);
    try mlx.check(mlx.mlx_reshape(&x5, x, &[_]c_int{ 1, R, 1, 1, H }, 5, s));
    var inds3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds3);
    try mlx.check(mlx.mlx_reshape(&inds3, inds, &[_]c_int{ 1, R, topk }, 3, s));
    var g5 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g5);
    try mlx.check(mlx.mlx_gather_mm(&g5, x5, gw, no_idx, inds3, false, s));
    var g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g);
    try mlx.check(mlx.mlx_squeeze(&g, g5, s));
    var up5 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(up5);
    try mlx.check(mlx.mlx_gather_mm(&up5, x5, uw, no_idx, inds3, false, s));
    var u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u);
    try mlx.check(mlx.mlx_squeeze(&u, up5, s));
    const act = (try trunk_kernels.fusedSwiGLU(s, g, u)).?;
    defer _ = mlx.mlx_array_free(act);
    var act_exp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act_exp);
    try mlx.check(mlx.mlx_expand_dims(&act_exp, act, -2, s));
    var d5 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d5);
    try mlx.check(mlx.mlx_gather_mm(&d5, act_exp, dw, no_idx, inds3, false, s));
    var d3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d3);
    try mlx.check(mlx.mlx_squeeze(&d3, d5, s));
    var d_rkh = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d_rkh);
    try mlx.check(mlx.mlx_reshape(&d_rkh, d3, &[_]c_int{ R, topk, H }, 3, s));
    var we = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(we);
    try mlx.check(mlx.mlx_expand_dims(&we, w, -1, s));
    var weighted = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(weighted);
    try mlx.check(mlx.mlx_multiply(&weighted, d_rkh, we, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_sum_axis(&out, weighted, -2, false, s));
    return out;
}

fn benchStockResSorted(s: mlx.mlx_stream, x: mlx.mlx_array, gw: mlx.mlx_array, uw: mlx.mlx_array, dw: mlx.mlx_array, inds: mlx.mlx_array, w: mlx.mlx_array, R: c_int, topk: c_int, H: c_int) !mlx.mlx_array {
    const trunk_kernels = @import("trunk_kernels.zig");
    const no_idx = mlx.mlx_array{ .ctx = null };
    const total: c_int = R * topk;
    var flat_inds = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat_inds);
    try mlx.check(mlx.mlx_reshape(&flat_inds, inds, &[_]c_int{total}, 1, s));
    var order = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(order);
    try mlx.check(mlx.mlx_argsort_axis(&order, flat_inds, 0, s));
    var inv_order = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inv_order);
    try mlx.check(mlx.mlx_argsort_axis(&inv_order, order, 0, s));
    var sorted_inds = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sorted_inds);
    try mlx.check(mlx.mlx_take_axis(&sorted_inds, flat_inds, order, 0, s));
    const k_arr = try mlx.newInt(topk);
    defer _ = mlx.mlx_array_free(k_arr);
    var lhs_idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lhs_idx);
    try mlx.check(mlx.mlx_floor_divide(&lhs_idx, order, k_arr, s));
    var x_g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_g);
    try mlx.check(mlx.mlx_take_axis(&x_g, x, lhs_idx, 0, s));
    var x_rep = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_rep);
    try mlx.check(mlx.mlx_reshape(&x_rep, x_g, &[_]c_int{ total, 1, H }, 3, s));
    var g3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g3);
    try mlx.check(mlx.mlx_gather_mm(&g3, x_rep, gw, no_idx, sorted_inds, false, s));
    var g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g);
    try mlx.check(mlx.mlx_squeeze(&g, g3, s));
    var up3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(up3);
    try mlx.check(mlx.mlx_gather_mm(&up3, x_rep, uw, no_idx, sorted_inds, false, s));
    var u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u);
    try mlx.check(mlx.mlx_squeeze(&u, up3, s));
    const act = (try trunk_kernels.fusedSwiGLU(s, g, u)).?;
    defer _ = mlx.mlx_array_free(act);
    var act_exp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act_exp);
    try mlx.check(mlx.mlx_expand_dims(&act_exp, act, -2, s));
    var d3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d3);
    try mlx.check(mlx.mlx_gather_mm(&d3, act_exp, dw, no_idx, sorted_inds, false, s));
    var d_sq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d_sq);
    try mlx.check(mlx.mlx_squeeze(&d_sq, d3, s));
    var d_un = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d_un);
    try mlx.check(mlx.mlx_take_axis(&d_un, d_sq, inv_order, 0, s));
    var d_rkh = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d_rkh);
    try mlx.check(mlx.mlx_reshape(&d_rkh, d_un, &[_]c_int{ R, topk, H }, 3, s));
    var we = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(we);
    try mlx.check(mlx.mlx_expand_dims(&we, w, -1, s));
    var weighted = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(weighted);
    try mlx.check(mlx.mlx_multiply(&weighted, d_rkh, we, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_sum_axis(&out, weighted, -2, false, s));
    return out;
}

fn readBf16On(alloc: std.mem.Allocator, s: mlx.mlx_stream, arr: mlx.mlx_array) ![]f32 {
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, arr, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const n = mlx.mlx_array_size(contig);
    const src = mlx.mlx_array_data_bfloat16(contig) orelse return error.Bf16Unreadable;
    const out = try alloc.alloc(f32, n);
    for (out, 0..) |*v, i| v.* = bfToF32(src[i]);
    return out;
}

fn makeBenchBf16(alloc: std.mem.Allocator, shape: []const c_int, scale: f32, seed: u64) !mlx.mlx_array {
    var count: usize = 1;
    for (shape) |d| count *= @intCast(d);
    const bits = try alloc.alloc(u16, count);
    defer alloc.free(bits);
    fillDeterministicBf16(bits, scale, seed);
    return mlx.newData(bits.ptr, shape, .bfloat16);
}

test "bf16 resident and streamed fused MoE hold Cooler metallib parity on 128x128 (E=64, K=8) geometry" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const alloc = testing.allocator;
    const E: c_int = 64;
    const K: c_int = 8;
    const H: c_int = 128;
    const I: c_int = 128;

    const gw_raw = try makeBenchBf16(alloc, &[_]c_int{ E, I, H }, 0.1, 0x7101);
    defer _ = mlx.mlx_array_free(gw_raw);
    const uw_raw = try makeBenchBf16(alloc, &[_]c_int{ E, I, H }, 0.1, 0x7102);
    defer _ = mlx.mlx_array_free(uw_raw);
    const dw_raw = try makeBenchBf16(alloc, &[_]c_int{ E, H, I }, 0.1, 0x7103);
    defer _ = mlx.mlx_array_free(dw_raw);

    var gw_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gw_t);
    try mlx.check(mlx.mlx_transpose_axes(&gw_t, gw_raw, &[_]c_int{ 0, 2, 1 }, 3, s));
    var uw_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(uw_t);
    try mlx.check(mlx.mlx_transpose_axes(&uw_t, uw_raw, &[_]c_int{ 0, 2, 1 }, 3, s));
    var dw_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dw_t);
    try mlx.check(mlx.mlx_transpose_axes(&dw_t, dw_raw, &[_]c_int{ 0, 2, 1 }, 3, s));

    var prng = std.Random.DefaultPrng.init(0x7104);
    const rnd = prng.random();
    for ([_]c_int{ 1, 2, 4, 8, 16 }) |R| {
        const x = try makeBenchBf16(alloc, &[_]c_int{ R, H }, 1.0, 0x7110 + @as(u64, @intCast(R)));
        defer _ = mlx.mlx_array_free(x);
        const ih = try alloc.alloc(u32, @intCast(R * K));
        defer alloc.free(ih);
        const ih32 = try alloc.alloc(i32, @intCast(R * K));
        defer alloc.free(ih32);
        for (0..@intCast(R * K)) |idx| {
            const e: u32 = if (idx % 2 == 0) @intCast(idx % 6) else @intCast(rnd.uintLessThan(usize, @intCast(E)));
            ih[idx] = e;
            ih32[idx] = @intCast(e);
        }
        const inds = try mlx.newData(ih.ptr, &[_]c_int{ R, K }, .uint32);
        defer _ = mlx.mlx_array_free(inds);
        const slots = try mlx.newData(ih32.ptr, &[_]c_int{ R, K }, .int32);
        defer _ = mlx.mlx_array_free(slots);

        const wh = try alloc.alloc(f32, @intCast(R * K));
        defer alloc.free(wh);
        for (wh) |*v| v.* = (rnd.float(f32) + 0.05) / @as(f32, @floatFromInt(K));
        const w32 = try mlx.newData(wh.ptr, &[_]c_int{ R, K }, .float32);
        defer _ = mlx.mlx_array_free(w32);
        var wbf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wbf);
        try mlx.check(mlx.mlx_astype(&wbf, w32, .bfloat16, s));

        const stock_out = if (R == 1)
            try benchStockResUnsorted(s, x, gw_t, uw_t, dw_t, inds, wbf, R, K, H)
        else
            try benchStockResSorted(s, x, gw_t, uw_t, dw_t, inds, wbf, R, K, H);
        defer _ = mlx.mlx_array_free(stock_out);
        const stock_vals = try readBf16On(alloc, s, stock_out);
        defer alloc.free(stock_vals);

        const fused_out = (try residentMoeFused(s, x, gw_t, uw_t, dw_t, inds, wbf)) orelse return error.ResidentFusedDeclined;
        defer _ = mlx.mlx_array_free(fused_out);
        const fused_vals = try readBf16On(alloc, s, fused_out);
        defer alloc.free(fused_vals);
        const st = errStats(fused_vals, stock_vals);
        try testing.expect(st.finite);
        try testing.expect(st.max <= 2e-2);

        const h_mid = (try resGateUpSwiglu(s, x, gw_t, uw_t, inds)) orelse return error.ResGateUpDeclined;
        defer _ = mlx.mlx_array_free(h_mid);
        const sd_out = (try downReduceStreamed(s, h_mid, dw_raw, slots, wbf)) orelse return error.StreamedDownDeclined;
        defer _ = mlx.mlx_array_free(sd_out);
        const sd_vals = try readBf16On(alloc, s, sd_out);
        defer alloc.free(sd_vals);
        const st_sd = errStats(sd_vals, stock_vals);
        try testing.expect(st_sd.finite);
        try testing.expect(st_sd.max <= 2e-2);

        // Also exercise native .float32 weights on both direct (R=1) and chunked (R=8) Cooler paths.
        if (R == 1 or R == 8) {
            const fused_f32 = (try residentMoeFused(s, x, gw_t, uw_t, dw_t, inds, w32)) orelse return error.ResidentFusedDeclined;
            defer _ = mlx.mlx_array_free(fused_f32);
            const ff_vals = try readBf16On(alloc, s, fused_f32);
            defer alloc.free(ff_vals);
            const st_ff = errStats(ff_vals, stock_vals);
            try testing.expect(st_ff.finite);
            try testing.expect(st_ff.max <= 2e-2);

            const sd_f32 = (try downReduceStreamed(s, h_mid, dw_raw, slots, w32)) orelse return error.StreamedDownDeclined;
            defer _ = mlx.mlx_array_free(sd_f32);
            const sf_vals = try readBf16On(alloc, s, sd_f32);
            defer alloc.free(sf_vals);
            const st_sf = errStats(sf_vals, stock_vals);
            try testing.expect(st_sf.finite);
            try testing.expect(st_sf.max <= 2e-2);
        }
    }

    // Packed [E, 2*I, H] non-zero slice offset on Cooler (direct R=1 and chunked R=8).
    {
        const packed_gu = try makeBenchBf16(alloc, &[_]c_int{ E, 2 * I, H }, 0.1, 0x7140);
        defer _ = mlx.mlx_array_free(packed_gu);
        const st1 = [_]c_int{ 1, 1, 1 };
        var g_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g_sl);
        try mlx.check(mlx.mlx_slice(&g_sl, packed_gu, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ E, I, H }, 3, &st1, 3, s));
        var u_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(u_sl);
        try mlx.check(mlx.mlx_slice(&u_sl, packed_gu, &[_]c_int{ 0, I, 0 }, 3, &[_]c_int{ E, 2 * I, H }, 3, &st1, 3, s));
        var pg_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pg_t);
        try mlx.check(mlx.mlx_transpose_axes(&pg_t, g_sl, &[_]c_int{ 0, 2, 1 }, 3, s));
        var pu_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pu_t);
        try mlx.check(mlx.mlx_transpose_axes(&pu_t, u_sl, &[_]c_int{ 0, 2, 1 }, 3, s));

        for ([_]c_int{ 1, 8 }) |R| {
            const x = try makeBenchBf16(alloc, &[_]c_int{ R, H }, 1.0, 0x7141 + @as(u64, @intCast(R)));
            defer _ = mlx.mlx_array_free(x);
            const ih = try alloc.alloc(u32, @intCast(R * K));
            defer alloc.free(ih);
            const wh = try alloc.alloc(f32, @intCast(R * K));
            defer alloc.free(wh);
            for (0..@intCast(R * K)) |idx| {
                ih[idx] = @intCast((idx * 7 + 3) % @as(usize, @intCast(E)));
                wh[idx] = 1.0 / @as(f32, @floatFromInt(K));
            }
            const inds = try mlx.newData(ih.ptr, &[_]c_int{ R, K }, .uint32);
            defer _ = mlx.mlx_array_free(inds);
            const w32 = try mlx.newData(wh.ptr, &[_]c_int{ R, K }, .float32);
            defer _ = mlx.mlx_array_free(w32);
            var wbf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wbf);
            try mlx.check(mlx.mlx_astype(&wbf, w32, .bfloat16, s));

            const stock = if (R == 1)
                try benchStockResUnsorted(s, x, pg_t, pu_t, dw_t, inds, wbf, R, K, H)
            else
                try benchStockResSorted(s, x, pg_t, pu_t, dw_t, inds, wbf, R, K, H);
            defer _ = mlx.mlx_array_free(stock);
            const sv = try readBf16On(alloc, s, stock);
            defer alloc.free(sv);

            const fused = (try residentMoeFused(s, x, pg_t, pu_t, dw_t, inds, wbf)) orelse return error.PackedStrideDeclined;
            defer _ = mlx.mlx_array_free(fused);
            const fv = try readBf16On(alloc, s, fused);
            defer alloc.free(fv);
            const st_p = errStats(fv, sv);
            try testing.expect(st_p.finite);
            try testing.expect(st_p.max <= 2e-2);
        }
    }

    // M > 256 (P = 512 multi-element bitonic sort in routePack) on Cooler: R = 16, K = 18 -> M = 288.
    {
        const R_big: c_int = 16;
        const K_big: c_int = 18;
        const x = try makeBenchBf16(alloc, &[_]c_int{ R_big, H }, 0.8, 0x7150);
        defer _ = mlx.mlx_array_free(x);
        const ih = try alloc.alloc(u32, @intCast(R_big * K_big));
        defer alloc.free(ih);
        const wh = try alloc.alloc(f32, @intCast(R_big * K_big));
        defer alloc.free(wh);
        for (0..@intCast(R_big * K_big)) |idx| {
            ih[idx] = if (idx % 3 == 0) @intCast(idx % 5) else @intCast((idx * 13 + 5) % @as(usize, @intCast(E)));
            wh[idx] = (0.5 + @as(f32, @floatFromInt(idx % 7)) * 0.1) / @as(f32, @floatFromInt(K_big));
        }
        const inds = try mlx.newData(ih.ptr, &[_]c_int{ R_big, K_big }, .uint32);
        defer _ = mlx.mlx_array_free(inds);
        const w32 = try mlx.newData(wh.ptr, &[_]c_int{ R_big, K_big }, .float32);
        defer _ = mlx.mlx_array_free(w32);
        var wbf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wbf);
        try mlx.check(mlx.mlx_astype(&wbf, w32, .bfloat16, s));

        const stock = try benchStockResSorted(s, x, gw_t, uw_t, dw_t, inds, wbf, R_big, K_big, H);
        defer _ = mlx.mlx_array_free(stock);
        const sv = try readBf16On(alloc, s, stock);
        defer alloc.free(sv);
        const fused = (try residentMoeFused(s, x, gw_t, uw_t, dw_t, inds, wbf)) orelse return error.ResidentFusedDeclined;
        defer _ = mlx.mlx_array_free(fused);
        const fv = try readBf16On(alloc, s, fused);
        defer alloc.free(fv);
        const st_big = errStats(fv, sv);
        try testing.expect(st_big.finite);
        try testing.expect(st_big.max <= 2e-2);
    }

    // Streamed downReduceStreamed union-slab overflow regression: warming on U1=8 and switching
    // post-seal to U2=16 MUST compile 0 late Cooler pipelines (EXPERTS = 0 host-validated sentinel).
    {
        const U1: c_int = 8;
        const U2: c_int = 16;
        const down_u1 = try makeBenchBf16(alloc, &[_]c_int{ U1, H, I }, 0.1, 0x7160);
        defer _ = mlx.mlx_array_free(down_u1);
        const down_u2 = try makeBenchBf16(alloc, &[_]c_int{ U2, H, I }, 0.1, 0x7161);
        defer _ = mlx.mlx_array_free(down_u2);

        for ([_]c_int{ 1, 4 }) |R| {
            const h_w = try makeBenchBf16(alloc, &[_]c_int{ R, K, I }, 0.5, 0x7162 + @as(u64, @intCast(R)));
            defer _ = mlx.mlx_array_free(h_w);
            const sh1 = try alloc.alloc(i32, @intCast(R * K));
            defer alloc.free(sh1);
            const wh1 = try alloc.alloc(f32, @intCast(R * K));
            defer alloc.free(wh1);
            for (0..@intCast(R * K)) |idx| {
                sh1[idx] = @intCast(idx % @as(usize, @intCast(U1)));
                wh1[idx] = 1.0 / @as(f32, @floatFromInt(K));
            }
            const slots1 = try mlx.newData(sh1.ptr, &[_]c_int{ R, K }, .int32);
            defer _ = mlx.mlx_array_free(slots1);
            const w32 = try mlx.newData(wh1.ptr, &[_]c_int{ R, K }, .float32);
            defer _ = mlx.mlx_array_free(w32);
            var wbf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wbf);
            try mlx.check(mlx.mlx_astype(&wbf, w32, .bfloat16, s));

            const warm_y = (try downReduceStreamed(s, h_w, down_u1, slots1, wbf)) orelse return error.StreamedDownDeclined;
            defer _ = mlx.mlx_array_free(warm_y);
            try mlx.check(mlx.mlx_array_eval(warm_y));
        }

        // Prepare U2 inputs before sealing so only downReduceStreamed dispatches run under the seal.
        const rows_ov = [_]c_int{ 1, 4 };
        var h_ovs: [2]mlx.mlx_array = undefined;
        var slots_ovs: [2]mlx.mlx_array = undefined;
        var w32_ovs: [2]mlx.mlx_array = undefined;
        var wbf_ovs: [2]mlx.mlx_array = undefined;
        var init_n: usize = 0;
        defer for (0..init_n) |idx| {
            _ = mlx.mlx_array_free(h_ovs[idx]);
            _ = mlx.mlx_array_free(slots_ovs[idx]);
            _ = mlx.mlx_array_free(w32_ovs[idx]);
            _ = mlx.mlx_array_free(wbf_ovs[idx]);
        };
        for (rows_ov, 0..) |R, ri| {
            h_ovs[ri] = try makeBenchBf16(alloc, &[_]c_int{ R, K, I }, 0.5, 0x7170 + @as(u64, @intCast(R)));
            const sh2 = try alloc.alloc(i32, @intCast(R * K));
            defer alloc.free(sh2);
            const wh2 = try alloc.alloc(f32, @intCast(R * K));
            defer alloc.free(wh2);
            for (0..@intCast(R * K)) |idx| {
                sh2[idx] = @intCast((idx + 8) % @as(usize, @intCast(U2))); // exercises slots >= U1
                wh2[idx] = 1.0 / @as(f32, @floatFromInt(K));
            }
            slots_ovs[ri] = try mlx.newData(sh2.ptr, &[_]c_int{ R, K }, .int32);
            w32_ovs[ri] = try mlx.newData(wh2.ptr, &[_]c_int{ R, K }, .float32);
            wbf_ovs[ri] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&wbf_ovs[ri], w32_ovs[ri], .bfloat16, s));
            try mlx.check(mlx.mlx_array_eval(wbf_ovs[ri]));
            init_n = ri + 1;
        }

        var over_ys = [_]mlx.mlx_array{ .{ .ctx = null }, .{ .ctx = null } };
        defer for (over_ys) |y| {
            if (y.ctx != null) _ = mlx.mlx_array_free(y);
        };
        {
            mlx.engine.seal(true);
            defer mlx.engine.seal(false);
            const late_before = mlx.engine.latePipelines();
            for (0..rows_ov.len) |ri| {
                over_ys[ri] = (try downReduceStreamed(s, h_ovs[ri], down_u2, slots_ovs[ri], wbf_ovs[ri])) orelse return error.StreamedDownDeclined;
                try mlx.check(mlx.mlx_array_eval(over_ys[ri]));
            }
            try testing.expectEqual(late_before, mlx.engine.latePipelines());
        }
        for (0..rows_ov.len) |ri| {
            const ov = try readBf16On(alloc, s, over_ys[ri]);
            defer alloc.free(ov);
            const ref_out = try downReduce(s, h_ovs[ri], down_u2, slots_ovs[ri], w32_ovs[ri]);
            defer _ = mlx.mlx_array_free(ref_out);
            const rv = try readBf16On(alloc, s, ref_out);
            defer alloc.free(rv);
            const st_ov = errStats(ov, rv);
            try testing.expect(st_ov.finite);
            try testing.expect(st_ov.max <= 2e-2);
        }

        // Host slot bounds check MUST reject out-of-range slots before launching unchecked kernel.
        const h_bad = try makeBenchBf16(alloc, &[_]c_int{ 1, K, I }, 0.5, 0x7180);
        defer _ = mlx.mlx_array_free(h_bad);
        const bad_sh = [_]i32{ 0, 1, 2, 3, 4, 5, 6, U2 };
        const bad_slots = try mlx.newData(&bad_sh, &[_]c_int{ 1, K }, .int32);
        defer _ = mlx.mlx_array_free(bad_slots);
        const bad_wh = [_]f32{ 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125 };
        const bad_w = try mlx.newData(&bad_wh, &[_]c_int{ 1, K }, .float32);
        defer _ = mlx.mlx_array_free(bad_w);
        try expectError(error.SlotOutOfRange, downReduceStreamed(s, h_bad, down_u2, bad_slots, bad_w));
    }
}
