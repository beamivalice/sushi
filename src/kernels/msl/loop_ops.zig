//! Loop / LoRA fused op MSL kernel sources (src/tensor/loop_ops.zig).
//! Pure MSL leaf — zero runtime Metal, MLX, or architecture imports.

pub const LOOP_HEADER =
    \\inline float sushi_loop_ld(const device uint8_t* p, size_t idx, int dt) {
    \\  if (dt == SUSHI_DT_BF16) return float(reinterpret_cast<const device bfloat16_t*>(p)[idx]);
    \\  if (dt == SUSHI_DT_F16) return float(reinterpret_cast<const device float16_t*>(p)[idx]);
    \\  return reinterpret_cast<const device float*>(p)[idx];
    \\}
    \\inline void sushi_loop_st(device uint8_t* p, size_t idx, float v, int dt) {
    \\  if (dt == SUSHI_DT_BF16) reinterpret_cast<device bfloat16_t*>(p)[idx] = bfloat16_t(v);
    \\  else if (dt == SUSHI_DT_F16) reinterpret_cast<device float16_t*>(p)[idx] = float16_t(v);
    \\  else reinterpret_cast<device float*>(p)[idx] = v;
    \\}
    \\inline void sushi_loop_cp(device uint8_t* dst, const device uint8_t* src, size_t idx, int dt) {
    \\  if (dt == SUSHI_DT_BF16 || dt == SUSHI_DT_F16) {
    \\    reinterpret_cast<device uint16_t*>(dst)[idx] = reinterpret_cast<const device uint16_t*>(src)[idx];
    \\  } else {
    \\    reinterpret_cast<device uint32_t*>(dst)[idx] = reinterpret_cast<const device uint32_t*>(src)[idx];
    \\  }
    \\}
    \\inline void sushi_loop_cp2(device uint8_t* dst, size_t dst_idx, const device uint8_t* src, size_t src_idx, int dt) {
    \\  if (dt == SUSHI_DT_BF16 || dt == SUSHI_DT_F16) {
    \\    reinterpret_cast<device uint16_t*>(dst)[dst_idx] = reinterpret_cast<const device uint16_t*>(src)[src_idx];
    \\  } else {
    \\    reinterpret_cast<device uint32_t*>(dst)[dst_idx] = reinterpret_cast<const device uint32_t*>(src)[src_idx];
    \\  }
    \\}
    \\inline float sushi_loop_round(float v, int dt) {
    \\  if (dt == SUSHI_DT_BF16) return float(bfloat16_t(v));
    \\  if (dt == SUSHI_DT_F16) return float(float16_t(v));
    \\  return v;
    \\}
    \\inline float sushi_loop_add_round(float base_v, float dv, int base_dt, int round_dt, bool is_sushi) {
    \\  if (dv == 0.0f && base_dt == round_dt) return base_v;
    \\  if (is_sushi) {
    \\    return sushi_loop_round(sushi_loop_round(base_v, round_dt) + sushi_loop_round(dv, round_dt), round_dt);
    \\  }
    \\  return sushi_loop_round(base_v + dv, round_dt);
    \\}
    \\inline float sushi_loop_sigmoid_f32(float x) {
    \\  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    \\  return (x < 0.0f) ? y : (1.0f - y);
    \\}
    \\inline float4 sushi_loop_ld4(const device uint8_t* p, size_t idx, int dt) {
    \\  if (dt == SUSHI_DT_BF16) {
    \\    const metal::vec<bfloat16_t, 4> v = *(const device metal::vec<bfloat16_t, 4>*)(reinterpret_cast<const device bfloat16_t*>(p) + idx);
    \\    return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
    \\  }
    \\  if (dt == SUSHI_DT_F16) return float4(*(const device half4*)(reinterpret_cast<const device half*>(p) + idx));
    \\  return *(const device float4*)(reinterpret_cast<const device float*>(p) + idx);
    \\}
    \\inline void sushi_loop_st4(device uint8_t* p, size_t idx, float4 v, int dt) {
    \\  if (dt == SUSHI_DT_BF16) {
    \\    *(device metal::vec<bfloat16_t, 4>*)(reinterpret_cast<device bfloat16_t*>(p) + idx) = metal::vec<bfloat16_t, 4>(bfloat16_t(v.x), bfloat16_t(v.y), bfloat16_t(v.z), bfloat16_t(v.w));
    \\  } else if (dt == SUSHI_DT_F16) {
    \\    *(device half4*)(reinterpret_cast<device half*>(p) + idx) = half4(v);
    \\  } else {
    \\    *(device float4*)(reinterpret_cast<device float*>(p) + idx) = v;
    \\  }
    \\}
    \\inline void sushi_loop_cp4(device uint8_t* dst, const device uint8_t* src, size_t idx, int dt) {
    \\  if (dt == SUSHI_DT_BF16 || dt == SUSHI_DT_F16) {
    \\    *(device ushort4*)(reinterpret_cast<device uint16_t*>(dst) + idx) = *(const device ushort4*)(reinterpret_cast<const device uint16_t*>(src) + idx);
    \\  } else {
    \\    *(device uint4*)(reinterpret_cast<device uint32_t*>(dst) + idx) = *(const device uint4*)(reinterpret_cast<const device uint32_t*>(src) + idx);
    \\  }
    \\}
    \\inline float2 sushi_loop_tg_sum2(float2 partial, uint lane, uint sg, threadgroup float2* scratch) {
    \\  const float2 s = float2(metal::simd_sum(partial.x), metal::simd_sum(partial.y));
    \\  if (lane == 0u) scratch[sg] = s;
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float2 tot = float2(0.0f);
    \\  for (uint i = 0u; i < 8u; ++i) tot += scratch[i];
    \\  return tot;
    \\}
    \\inline float sushi_loop_tg_sum1(float partial, uint lane, uint sg, threadgroup float* scratch) {
    \\  const float s = metal::simd_sum(partial);
    \\  if (lane == 0u) scratch[sg] = s;
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float tot = 0.0f;
    \\  for (uint i = 0u; i < 8u; ++i) tot += scratch[i];
    \\  return tot;
    \\}
    \\inline float sushi_loop_ld_coh(const device uint8_t* p, size_t idx, int dt) {
    \\#if __METAL_VERSION__ >= 320
    \\  if (dt == SUSHI_DT_BF16) return float(((const device coherent(device) bfloat16_t*)p)[idx]);
    \\  if (dt == SUSHI_DT_F16) return float(((const device coherent(device) float16_t*)p)[idx]);
    \\  return ((const device coherent(device) float*)p)[idx];
    \\#else
    \\#error "sushi_loop_ld_coh requires Metal 3.2+ coherent(device)"
    \\#endif
    \\}
    \\inline void sushi_loop_st_coh(device uint8_t* p, size_t idx, float v, int dt) {
    \\#if __METAL_VERSION__ >= 320
    \\  if (dt == SUSHI_DT_BF16) ((device coherent(device) bfloat16_t*)p)[idx] = bfloat16_t(v);
    \\  else if (dt == SUSHI_DT_F16) ((device coherent(device) float16_t*)p)[idx] = float16_t(v);
    \\  else ((device coherent(device) float*)p)[idx] = v;
    \\#else
    \\#error "sushi_loop_st_coh requires Metal 3.2+ coherent(device)"
    \\#endif
    \\}
;
pub const LOOP_PROJ_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\if (OP == 4 || OP == 5) {
    \\  const uint lane = thread_index_in_simdgroup;
    \\  const uint sg = simdgroup_index_in_threadgroup;
    \\  const uint h = threadgroup_position_in_grid.y;
    \\  const uint r = threadgroup_position_in_grid.z;
    \\  const int S = base_shape[1], W = base_shape[2];
    \\  const size_t idx0 = (size_t(r) * size_t(S) + size_t(h)) * size_t(W);
    \\  const bool fast = (W <= 8192) && ((W & 3) == 0);
    \\  threadgroup float tg1[8];
    \\  threadgroup float2 tg2[8];
    \\  float4 reg[8];
    \\  if (OP == 4) {
    \\    const uint norm_mode = uint(flags) & 3u;
    \\    float ss = 0.0f;
    \\    if (fast) {
    \\      int chunk = 0;
    \\      for (int d = int(tid) * 4; d < W; d += 1024, ++chunk) {
    \\        const float4 v = sushi_loop_ld4(base, idx0 + size_t(d), T_DT);
    \\        reg[chunk] = v;
    \\        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    \\      }
    \\    } else {
    \\      for (int d = int(tid); d < W; d += 256) {
    \\        const float v = sushi_loop_ld(base, idx0 + size_t(d), T_DT);
    \\        ss += v * v;
    \\      }
    \\    }
    \\    const float rms = metal::precise::sqrt(sushi_loop_tg_sum1(ss, lane, sg, tg1) / float(W) + eps_s);
    \\    if (fast) {
    \\      int c2 = 0;
    \\      for (int d = int(tid) * 4; d < W; d += 1024, ++c2) {
    \\        float4 v = reg[c2] / rms;
    \\        if (norm_mode != 0u) {
    \\          const size_t wi = (norm_mode == 2u ? size_t(h) * size_t(W) : 0u) + size_t(d);
    \\          v *= (float4(1.0f) + *(const device float4*)(reinterpret_cast<const device float*>(p0) + wi));
    \\        }
    \\        sushi_loop_st4(out, idx0 + size_t(d), v, OT_DT);
    \\      }
    \\    } else {
    \\      for (int d = int(tid); d < W; d += 256) {
    \\        float v = sushi_loop_ld(base, idx0 + size_t(d), T_DT) / rms;
    \\        if (norm_mode != 0u) v *= (1.0f + reinterpret_cast<const device float*>(p0)[(norm_mode == 2u ? size_t(h) * size_t(W) : 0u) + size_t(d)]);
    \\        sushi_loop_st(out, idx0 + size_t(d), v, OT_DT);
    \\      }
    \\    }
    \\  } else {
    \\    const uint mask = as_type<uint>(flags);
    \\    const float omega = scale;
    \\    const bool apply = (omega != 0.0f) && (mask == 0xFFFFFFFFu || (r < 32u && (((mask >> r) & 1u) != 0u)));
    \\    if (!apply) {
    \\      if ((W & 3) == 0) {
    \\        for (int d = int(tid) * 4; d < W; d += 1024) sushi_loop_cp4(out, base, idx0 + size_t(d), T_DT);
    \\      } else {
    \\        for (int d = int(tid); d < W; d += 256) sushi_loop_cp(out, base, idx0 + size_t(d), T_DT);
    \\      }
    \\      return;
    \\    }
    \\    float2 ss = float2(0.0f);
    \\    if (fast) {
    \\      int chunk = 0;
    \\      for (int d = int(tid) * 4; d < W; d += 1024, ++chunk) {
    \\        const float4 ff = sushi_loop_ld4(base, idx0 + size_t(d), T_DT);
    \\        const float4 rf = sushi_loop_ld4(aux, idx0 + size_t(d), T_DT);
    \\        const float4 hv = ff + omega * (ff - rf);
    \\        reg[chunk] = hv;
    \\        ss.x += ff.x * ff.x + ff.y * ff.y + ff.z * ff.z + ff.w * ff.w;
    \\        ss.y += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    \\      }
    \\    } else {
    \\      for (int d = int(tid); d < W; d += 256) {
    \\        const float ff = sushi_loop_ld(base, idx0 + size_t(d), T_DT);
    \\        const float rf = sushi_loop_ld(aux, idx0 + size_t(d), T_DT);
    \\        const float hv = ff + omega * (ff - rf);
    \\        ss.x += ff * ff;
    \\        ss.y += hv * hv;
    \\      }
    \\    }
    \\    const float2 tot = sushi_loop_tg_sum2(ss, lane, sg, tg2);
    \\    const float ratio = metal::precise::sqrt(tot.x / float(W) + eps_s) / metal::precise::sqrt(tot.y / float(W) + eps_s);
    \\    if (fast) {
    \\      int c2 = 0;
    \\      for (int d = int(tid) * 4; d < W; d += 1024, ++c2) sushi_loop_st4(out, idx0 + size_t(d), reg[c2] * ratio, OT_DT);
    \\    } else {
    \\      for (int d = int(tid); d < W; d += 256) {
    \\        const float ff = sushi_loop_ld(base, idx0 + size_t(d), T_DT);
    \\        const float rf = sushi_loop_ld(aux, idx0 + size_t(d), T_DT);
    \\        sushi_loop_st(out, idx0 + size_t(d), (ff + omega * (ff - rf)) * ratio, OT_DT);
    \\      }
    \\    }
    \\  }
    \\  return;
    \\}
    \\if (OP == 3) {
    \\  const uint lane = thread_index_in_simdgroup;
    \\  const uint sg = simdgroup_index_in_threadgroup;
    \\  const int rk = int(threadgroup_position_in_grid.x) * 4 + int(sg);
    \\  const int g = int(threadgroup_position_in_grid.y);
    \\  const int r0 = int(threadgroup_position_in_grid.z) * TILE_M;
    \\  const int L = (LAYOUT == 2) ? base_shape[1] : base_shape[0];
    \\  const int G = (LAYOUT == 0) ? 1 : ((LAYOUT == 1) ? base_shape[1] : base_shape[0]);
    \\  const int K = (LAYOUT == 0) ? base_shape[1] : base_shape[2];
    \\  const int R = GROUPED_W ? b_shape[1] : b_shape[0];
    \\  if (rk >= R || r0 >= L) return;
    \\  const int m_act = metal::min(TILE_M, L - r0);
    \\  const size_t a_off = (GROUPED_W ? (size_t(g) * size_t(R) + size_t(rk)) : size_t(rk)) * size_t(K);
    \\  size_t x_off[4], o_off[4];
    \\  for (int m = 0; m < m_act; ++m) {
    \\    const size_t ri = (LAYOUT == 0) ? size_t(r0 + m)
    \\                    : ((LAYOUT == 1) ? (size_t(r0 + m) * size_t(G) + size_t(g))
    \\                                     : (size_t(g) * size_t(L) + size_t(r0 + m)));
    \\    x_off[m] = ri * size_t(K);
    \\    o_off[m] = ri * size_t(R) + size_t(rk);
    \\  }
    \\  float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    \\  if ((K & 3) == 0) {
    \\    for (int k = int(lane) * 4; k < K; k += 128) {
    \\      const float4 av = sushi_loop_ld4(b, a_off + size_t(k), WT_DT);
    \\      for (int m = 0; m < m_act; ++m) {
    \\        const float4 xv = sushi_loop_ld4(base, x_off[m] + size_t(k), T_DT);
    \\        acc[m] += xv.x * av.x + xv.y * av.y + xv.z * av.z + xv.w * av.w;
    \\      }
    \\    }
    \\  } else {
    \\    for (int k = int(lane); k < K; k += 32) {
    \\      const float av = sushi_loop_ld(b, a_off + size_t(k), WT_DT);
    \\      for (int m = 0; m < m_act; ++m) acc[m] += sushi_loop_ld(base, x_off[m] + size_t(k), T_DT) * av;
    \\    }
    \\  }
    \\  for (int m = 0; m < m_act; ++m) {
    \\    const float tot = metal::simd_sum(acc[m]);
    \\    if (lane == 0u) reinterpret_cast<device float*>(out)[o_off[m]] = tot;
    \\  }
    \\  return;
    \\}
    \\const int n = int(threadgroup_position_in_grid.x) * 128 + int(tid);
    \\const int g = int(threadgroup_position_in_grid.y);
    \\const int r0 = int(threadgroup_position_in_grid.z) * 4;
    \\const int L = (LAYOUT == 2) ? base_shape[1] : base_shape[0];
    \\const int G = (LAYOUT == 0) ? 1 : ((LAYOUT == 1) ? base_shape[1] : base_shape[0]);
    \\const int N = (LAYOUT == 0) ? base_shape[1] : base_shape[2];
    \\const int R = (LAYOUT == 0) ? mid_shape[1] : mid_shape[2];
    \\const bool mid_bcast = (LAYOUT == 1) && (mid_shape[1] == 1);
    \\if (r0 >= L) return;
    \\const int m_act = metal::min(4, L - r0);
    \\size_t r_idx[4];
    \\for (int m = 0; m < m_act; ++m) {
    \\  r_idx[m] = (LAYOUT == 0) ? size_t(r0 + m)
    \\           : ((LAYOUT == 1) ? (size_t(r0 + m) * size_t(G) + size_t(g))
    \\                            : (size_t(g) * size_t(L) + size_t(r0 + m)));
    \\}
    \\const size_t b_base = GROUPED_W ? (size_t(g) * size_t(R) * size_t(N)) : 0u;
    \\const device float* mid_f = reinterpret_cast<const device float*>(mid);
    \\const device float* p0_f = reinterpret_cast<const device float*>(p0);
    \\const device float* p1_f = reinterpret_cast<const device float*>(p1);
    \\const device float* p2_f = reinterpret_cast<const device float*>(p2);
    \\const device float* stats_f = reinterpret_cast<const device float*>(stats);
    \\threadgroup float s_mid[4][128];
    \\float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    \\for (int k0 = 0; k0 < R; k0 += 128) {
    \\  const int ck = metal::min(128, R - k0);
    \\  if (int(tid) < ck) {
    \\    for (int m = 0; m < m_act; ++m) {
    \\      const size_t mr = mid_bcast ? size_t(r0 + m) : r_idx[m];
    \\      s_mid[m][tid] = mid_f[mr * size_t(R) + size_t(k0) + size_t(tid)];
    \\    }
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (n < N) {
    \\    for (int k = 0; k < ck; ++k) {
    \\      const float bv = sushi_loop_ld(b, b_base + size_t(k0 + k) * size_t(N) + size_t(n), WT_DT);
    \\      for (int m = 0; m < m_act; ++m) acc[m] += s_mid[m][k] * bv;
    \\    }
    \\  }
    \\  if (k0 + 128 < R) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
    \\if (n >= N) return;
    \\if (OP == 0) {
    \\  const bool is_sushi = (flags & 1) != 0;
    \\  const bool row_major = (LAYOUT == 2) && ((flags & 2) != 0);
    \\  for (int m = 0; m < m_act; ++m) {
    \\    const size_t in_idx = r_idx[m] * size_t(N) + size_t(n);
    \\    const size_t out_idx = row_major ? ((size_t(r0 + m) * size_t(G) + size_t(g)) * size_t(N) + size_t(n)) : in_idx;
    \\    const float dv = scale * acc[m];
    \\    if (dv == 0.0f && T_DT == OT_DT) {
    \\      sushi_loop_cp2(out, out_idx, base, in_idx, T_DT);
    \\    } else if (is_sushi) {
    \\      const float br = sushi_loop_round(sushi_loop_ld(base, in_idx, T_DT), OT_DT);
    \\      const float dr = sushi_loop_round(dv, OT_DT);
    \\      sushi_loop_st(out, out_idx, br + dr, OT_DT);
    \\    } else {
    \\      sushi_loop_st(out, out_idx, sushi_loop_ld(base, in_idx, T_DT) + dv, OT_DT);
    \\    }
    \\  }
    \\} else if (OP == 1) {
    \\  const bool gs_is_tanh = (flags & 2) != 0;
    \\  const bool gs_per_hc = (flags & 4) != 0;
    \\  const bool gm_per_hc = (flags & 8) != 0;
    \\  const uint norm_mode = (uint(flags) >> 4u) & 3u;
    \\  const float gsv = p0_f[(gs_per_hc ? (size_t(g) * size_t(N)) : 0u) + size_t(n)];
    \\  const float gmv = p1_f[(gm_per_hc ? (size_t(g) * size_t(N)) : 0u) + size_t(n)];
    \\  const float g_s = gs_is_tanh ? gsv : metal::precise::tanh(gsv);
    \\  const float nw = norm_mode == 1u ? (1.0f + p2_f[n]) : (norm_mode == 2u ? (1.0f + p2_f[size_t(g) * size_t(N) + size_t(n)]) : 1.0f);
    \\  for (int m = 0; m < m_act; ++m) {
    \\    const size_t ri = r_idx[m];
    \\    const size_t idx = ri * size_t(N) + size_t(n);
    \\    if (g_s == 0.0f && gmv == 0.0f) {
    \\      sushi_loop_cp(out, base, idx, T_DT);
    \\    } else {
    \\      const float rms_s = stats_f[ri * 3u];
    \\      const float s_scale = stats_f[ri * 3u + 2u];
    \\      const float af = sushi_loop_ld(base, idx, T_DT);
    \\      const float ns = (sushi_loop_ld(aux, idx, T_DT) / rms_s) * nw;
    \\      const float s_hat = ns * s_scale;
    \\      const float mixed = af + g_s * (s_hat - af);
    \\      sushi_loop_st(out, idx, mixed + gmv * acc[m], OT_DT);
    \\    }
    \\  }
    \\} else if (OP == 2) {
    \\  const uint dk_mode = uint(flags) & 3u;
    \\  const uint gm_mode = (uint(flags) >> 2u) & 3u;
    \\  const float dk = dk_mode == 0u ? p0_f[0] : (dk_mode == 1u ? p0_f[n] : (dk_mode == 2u ? p0_f[size_t(g) * size_t(N) + size_t(n)] : p0_f[g]));
    \\  const float gm = gm_mode == 0u ? p1_f[0] : (gm_mode == 1u ? p1_f[n] : (gm_mode == 2u ? p1_f[size_t(g) * size_t(N) + size_t(n)] : p1_f[g]));
    \\  for (int m = 0; m < m_act; ++m) {
    \\    const size_t idx = r_idx[m] * size_t(N) + size_t(n);
    \\    if (dk == 1.0f && gm == 0.0f) {
    \\      sushi_loop_cp(out, base, idx, T_DT);
    \\    } else {
    \\      sushi_loop_st(out, idx, dk * sushi_loop_ld(base, idx, T_DT) + gm * acc[m], OT_DT);
    \\    }
    \\  }
    \\}
;
pub const ENTRY_NORM_CONCAT_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint h = threadgroup_position_in_grid.y;
    \\const uint r = threadgroup_position_in_grid.z;
    \\const int hc = anchor_shape[1], D = anchor_shape[2];
    \\const size_t ri = size_t(r) * size_t(hc) + size_t(h);
    \\const size_t base = ri * size_t(D);
    \\const size_t out_base = base * 2u;
    \\const uint ns_mode = uint(modes) & 3u;
    \\const uint na_mode = (uint(modes) >> 2u) & 3u;
    \\const bool mul_ref_rms = (uint(modes) & 16u) != 0u;
    \\const bool fast = (D <= 8192) && ((D & 3) == 0);
    \\threadgroup float2 tg2[8];
    \\threadgroup float tg1[8];
    \\float4 sv_reg[8], av_reg[8];
    \\float2 ss = float2(0.0f);
    \\if (fast) {
    \\  int chunk = 0;
    \\  for (int d = int(tid) * 4; d < D; d += 1024, ++chunk) {
    \\    const float4 sv = sushi_loop_ld4(prev, base + size_t(d), T_DT);
    \\    const float4 av = sushi_loop_ld4(anchor, base + size_t(d), T_DT);
    \\    sv_reg[chunk] = sv;
    \\    av_reg[chunk] = av;
    \\    ss.x += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
    \\    ss.y += av.x * av.x + av.y * av.y + av.z * av.z + av.w * av.w;
    \\  }
    \\} else {
    \\  for (int d = int(tid); d < D; d += 256) {
    \\    const float sv = sushi_loop_ld(prev, base + size_t(d), T_DT);
    \\    const float av = sushi_loop_ld(anchor, base + size_t(d), T_DT);
    \\    ss.x += sv * sv;
    \\    ss.y += av * av;
    \\  }
    \\}
    \\const float2 tot = sushi_loop_tg_sum2(ss, lane, sg, tg2);
    \\const float rms_s = metal::precise::sqrt(tot.x / float(D) + eps);
    \\const float rms_a = metal::precise::sqrt(tot.y / float(D) + eps);
    \\float s_scale = rms_a;
    \\if (!mul_ref_rms) {
    \\  if (ns_mode == 0u) {
    \\    s_scale = rms_a / metal::precise::sqrt((tot.x / (rms_s * rms_s)) / float(D) + eps);
    \\  } else {
    \\    float ss_ns = 0.0f;
    \\    if (fast) {
    \\      int c2 = 0;
    \\      for (int d = int(tid) * 4; d < D; d += 1024, ++c2) {
    \\        const size_t wi = (ns_mode == 2u ? size_t(h) * size_t(D) : 0u) + size_t(d);
    \\        const float4 ns = (sv_reg[c2] / rms_s) * (float4(1.0f) + *(const device float4*)(reinterpret_cast<const device float*>(norm_s_w) + wi));
    \\        ss_ns += ns.x * ns.x + ns.y * ns.y + ns.z * ns.z + ns.w * ns.w;
    \\      }
    \\    } else {
    \\      for (int d = int(tid); d < D; d += 256) {
    \\        const size_t wi = (ns_mode == 2u ? size_t(h) * size_t(D) : 0u) + size_t(d);
    \\        const float ns = (sushi_loop_ld(prev, base + size_t(d), T_DT) / rms_s) * (1.0f + reinterpret_cast<const device float*>(norm_s_w)[wi]);
    \\        ss_ns += ns * ns;
    \\      }
    \\    }
    \\    s_scale = rms_a / metal::precise::sqrt(sushi_loop_tg_sum1(ss_ns, lane, sg, tg1) / float(D) + eps);
    \\  }
    \\}
    \\if (tid == 0u) {
    \\  stats[ri * 3u + 0u] = rms_s;
    \\  stats[ri * 3u + 1u] = rms_a;
    \\  stats[ri * 3u + 2u] = s_scale;
    \\}
    \\if (fast) {
    \\  int c3 = 0;
    \\  for (int d = int(tid) * 4; d < D; d += 1024, ++c3) {
    \\    float4 ns = sv_reg[c3] / rms_s;
    \\    float4 na = av_reg[c3] / rms_a;
    \\    if (ns_mode != 0u) {
    \\      const size_t wi = (ns_mode == 2u ? size_t(h) * size_t(D) : 0u) + size_t(d);
    \\      ns *= (float4(1.0f) + *(const device float4*)(reinterpret_cast<const device float*>(norm_s_w) + wi));
    \\    }
    \\    if (na_mode != 0u) {
    \\      const size_t wi = (na_mode == 2u ? size_t(h) * size_t(D) : 0u) + size_t(d);
    \\      na *= (float4(1.0f) + *(const device float4*)(reinterpret_cast<const device float*>(norm_a_w) + wi));
    \\    }
    \\    sushi_loop_st4(cat, out_base + size_t(d), ns, OT_DT);
    \\    sushi_loop_st4(cat, out_base + size_t(D) + size_t(d), na, OT_DT);
    \\  }
    \\} else {
    \\  for (int d = int(tid); d < D; d += 256) {
    \\    float ns = sushi_loop_ld(prev, base + size_t(d), T_DT) / rms_s;
    \\    float na = sushi_loop_ld(anchor, base + size_t(d), T_DT) / rms_a;
    \\    if (ns_mode != 0u) ns *= (1.0f + reinterpret_cast<const device float*>(norm_s_w)[(ns_mode == 2u ? size_t(h) * size_t(D) : 0u) + size_t(d)]);
    \\    if (na_mode != 0u) na *= (1.0f + reinterpret_cast<const device float*>(norm_a_w)[(na_mode == 2u ? size_t(h) * size_t(D) : 0u) + size_t(d)]);
    \\    sushi_loop_st(cat, out_base + size_t(d), ns, OT_DT);
    \\    sushi_loop_st(cat, out_base + size_t(D) + size_t(d), na, OT_DT);
    \\  }
    \\}
;
pub const LORA_PAIR_SWIGLU_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\const int n = int(threadgroup_position_in_grid.x) * 128 + int(tid);
    \\const int r0 = int(threadgroup_position_in_grid.z) * 4;
    \\const int L = base_g_shape[0];
    \\const int N = base_g_shape[1];
    \\const int Rg = b_g_shape[0];
    \\const int Ru = b_u_shape[0];
    \\if (r0 >= L) return;
    \\const int m_act = metal::min(4, L - r0);
    \\threadgroup float s_mid[4][128];
    \\float acc_g[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    \\float acc_u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    \\if (scale_g != 0.0f) {
    \\  for (int k0 = 0; k0 < Rg; k0 += 128) {
    \\    const int ck = metal::min(128, Rg - k0);
    \\    if (int(tid) < ck) {
    \\      for (int m = 0; m < m_act; ++m) {
    \\        s_mid[m][tid] = mid_g[size_t(r0 + m) * size_t(mg_stride) + size_t(mg_off + k0) + size_t(tid)];
    \\      }
    \\    }
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    if (n < N) {
    \\      for (int k = 0; k < ck; ++k) {
    \\        const float bv = sushi_loop_ld(b_g, size_t(k0 + k) * size_t(N) + size_t(n), WG_DT);
    \\        for (int m = 0; m < m_act; ++m) acc_g[m] += s_mid[m][k] * bv;
    \\      }
    \\    }
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\if (scale_u != 0.0f) {
    \\  for (int k0 = 0; k0 < Ru; k0 += 128) {
    \\    const int ck = metal::min(128, Ru - k0);
    \\    if (int(tid) < ck) {
    \\      for (int m = 0; m < m_act; ++m) {
    \\        s_mid[m][tid] = mid_u[size_t(r0 + m) * size_t(mu_stride) + size_t(mu_off + k0) + size_t(tid)];
    \\      }
    \\    }
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    if (n < N) {
    \\      for (int k = 0; k < ck; ++k) {
    \\        const float bv = sushi_loop_ld(b_u, size_t(k0 + k) * size_t(N) + size_t(n), WU_DT);
    \\        for (int m = 0; m < m_act; ++m) acc_u[m] += s_mid[m][k] * bv;
    \\      }
    \\    }
    \\    if (k0 + 128 < Ru) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\if (n >= N) return;
    \\const bool sushi_g = (flags & 1) != 0;
    \\const bool sushi_u = (flags & 2) != 0;
    \\for (int m = 0; m < m_act; ++m) {
    \\  const size_t idx = size_t(r0 + m) * size_t(N) + size_t(n);
    \\  const float bg = sushi_loop_ld(base_g, idx, TG_DT);
    \\  const float bu = sushi_loop_ld(base_u, idx, TU_DT);
    \\  float g = (scale_g == 0.0f) ? sushi_loop_round(bg, OT_DT) : sushi_loop_add_round(bg, scale_g * acc_g[m], TG_DT, OT_DT, sushi_g);
    \\  float u = (scale_u == 0.0f) ? sushi_loop_round(bu, OT_DT) : sushi_loop_add_round(bu, scale_u * acc_u[m], TU_DT, OT_DT, sushi_u);
    \\  if (limit > 0.0f) {
    \\    g = metal::isnan(g) ? g : (g < limit ? g : limit);
    \\    u = metal::isnan(u) ? u : (u > -limit ? u : -limit);
    \\    u = metal::isnan(u) ? u : (u < limit ? u : limit);
    \\  }
    \\  const float act = (g * sushi_loop_sigmoid_f32(g)) * u;
    \\  sushi_loop_st(out, idx, act, OT_DT);
    \\}
;
pub const LORA_UP_RMSNORM_HEADER = LOOP_HEADER ++ "\n" ++
    \\template <int CAP>
    \\inline void sushi_loop_lora_rmsnorm_body(
    \\    const device uint8_t* base,
    \\    const device float* mid,
    \\    const device uint8_t* b,
    \\    const device uint8_t* norm_w,
    \\    device uint8_t* out,
    \\    float scale,
    \\    float eps,
    \\    bool is_sushi,
    \\    int r,
    \\    int N,
    \\    int R,
    \\    uint tid,
    \\    uint lane,
    \\    uint sg,
    \\    threadgroup float* s_mid,
    \\    threadgroup float* tg1,
    \\    int T_DT,
    \\    int WT_DT,
    \\    int NW_DT,
    \\    int OT_DT) {
    \\  #pragma clang fp contract(off)
    \\  const size_t row_base = size_t(r) * size_t(N);
    \\  const size_t mid_row = size_t(r) * size_t(R);
    \\  float reg[CAP];
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < CAP; ++c) reg[c] = 0.0f;
    \\  if (scale != 0.0f) {
    \\    for (int k0 = 0; k0 < R; k0 += 128) {
    \\      const int ck = metal::min(128, R - k0);
    \\      if (int(tid) < ck) s_mid[tid] = mid[mid_row + size_t(k0) + size_t(tid)];
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      for (int k = 0; k < ck; ++k) {
    \\        const float mv = s_mid[k];
    \\        const size_t b_row = size_t(k0 + k) * size_t(N);
    \\        #pragma clang loop unroll(full)
    \\        for (int c = 0; c < CAP; ++c) {
    \\          const int n = int(tid) + c * 256;
    \\          if (n < N) reg[c] += mv * sushi_loop_ld(b, b_row + size_t(n), WT_DT);
    \\        }
    \\      }
    \\      if (k0 + 128 < R) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    }
    \\  }
    \\  float ss = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < CAP; ++c) {
    \\    const int n = int(tid) + c * 256;
    \\    if (n < N) {
    \\      const float bv = sushi_loop_ld(base, row_base + size_t(n), T_DT);
    \\      const float yv = (scale == 0.0f) ? sushi_loop_round(bv, OT_DT) : sushi_loop_add_round(bv, scale * reg[c], T_DT, OT_DT, is_sushi);
    \\      reg[c] = yv;
    \\      ss += yv * yv;
    \\    }
    \\  }
    \\  const float inv = metal::precise::rsqrt(sushi_loop_tg_sum1(ss, lane, sg, tg1) / float(N) + eps);
    \\  const int norm_dt = (NW_DT == OT_DT) ? OT_DT : SUSHI_DT_F32;
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < CAP; ++c) {
    \\    const int n = int(tid) + c * 256;
    \\    if (n < N) {
    \\      const float normed = sushi_loop_round(reg[c] * inv, norm_dt);
    \\      const float wv = sushi_loop_round(sushi_loop_ld(norm_w, size_t(n), NW_DT), norm_dt);
    \\      sushi_loop_st(out, row_base + size_t(n), wv * normed, OT_DT);
    \\    }
    \\  }
    \\}
;
pub const LORA_UP_RMSNORM_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const int r = int(threadgroup_position_in_grid.y);
    \\const int N = base_shape[1];
    \\const int R = b_shape[0];
    \\const bool is_sushi = (flags & 1) != 0;
    \\threadgroup float s_mid[128];
    \\threadgroup float tg1[8];
    \\if (CAP == 8) {
    \\  sushi_loop_lora_rmsnorm_body<8>(base, mid, b, norm_w, out, scale, eps, is_sushi, r, N, R, tid, lane, sg, s_mid, tg1, T_DT, WT_DT, NW_DT, OT_DT);
    \\} else if (CAP == 16) {
    \\  sushi_loop_lora_rmsnorm_body<16>(base, mid, b, norm_w, out, scale, eps, is_sushi, r, N, R, tid, lane, sg, s_mid, tg1, T_DT, WT_DT, NW_DT, OT_DT);
    \\} else {
    \\  sushi_loop_lora_rmsnorm_body<32>(base, mid, b, norm_w, out, scale, eps, is_sushi, r, N, R, tid, lane, sg, s_mid, tg1, T_DT, WT_DT, NW_DT, OT_DT);
    \\}
;
pub const LORA_UP_EXPAND_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\const int n = int(threadgroup_position_in_grid.x) * 128 + int(tid);
    \\const int r0 = int(threadgroup_position_in_grid.z) * 4;
    \\const int L = base_shape[0];
    \\const int N = base_shape[1];
    \\const int R = b_shape[0];
    \\if (r0 >= L) return;
    \\const int m_act = metal::min(4, L - r0);
    \\threadgroup float s_mid[4][128];
    \\float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    \\if (scale != 0.0f) {
    \\  for (int k0 = 0; k0 < R; k0 += 128) {
    \\    const int ck = metal::min(128, R - k0);
    \\    if (int(tid) < ck) {
    \\      for (int m = 0; m < m_act; ++m) s_mid[m][tid] = mid[size_t(r0 + m) * size_t(R) + size_t(k0) + size_t(tid)];
    \\    }
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    if (n < N) {
    \\      for (int k = 0; k < ck; ++k) {
    \\        const float bv = sushi_loop_ld(b, size_t(k0 + k) * size_t(N) + size_t(n), WT_DT);
    \\        for (int m = 0; m < m_act; ++m) acc[m] += s_mid[m][k] * bv;
    \\      }
    \\    }
    \\    if (k0 + 128 < R) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\if (n >= N) return;
    \\const bool is_sushi = (flags & 1) != 0;
    \\for (int m = 0; m < m_act; ++m) {
    \\  const int r = r0 + m;
    \\  const size_t base_idx = size_t(r) * size_t(N) + size_t(n);
    \\  const float base_v = sushi_loop_ld(base, base_idx, T_DT);
    \\  const float yv = (scale == 0.0f) ? sushi_loop_round(base_v, XT_DT) : sushi_loop_add_round(base_v, scale * acc[m], T_DT, XT_DT, is_sushi);
    \\  const size_t row = size_t(r) * size_t(HC);
    \\  float sv[8];
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < 8; ++j) {
    \\    if (j >= HC) break;
    \\    sv[j] = sushi_loop_ld(x, (row + size_t(j)) * size_t(N) + size_t(n), XT_DT);
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 8; ++i) {
    \\    if (i >= HC) break;
    \\    float s_acc = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < 8; ++j) {
    \\      if (j >= HC) break;
    \\      s_acc = metal::fma(comb[(row + size_t(j)) * size_t(HC) + size_t(i)], sv[j], s_acc);
    \\    }
    \\    sushi_loop_st(out, (row + size_t(i)) * size_t(N) + size_t(n), metal::fma(post[row + size_t(i)], yv, s_acc), XT_DT);
    \\  }
    \\}
;
pub const UP_PROJ_SS_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const int tile_x = int(threadgroup_position_in_grid.x);
    \\const int d = tile_x * 128 + int(tid);
    \\const int g = int(threadgroup_position_in_grid.y);
    \\const int r0 = int(threadgroup_position_in_grid.z) * TILE_M;
    \\const int L = mid_shape[0];
    \\const int hc = hc_s;
    \\const int R = mid_shape[2];
    \\const int D = GROUPED_W ? b_shape[2] : b_shape[1];
    \\const int n_tiles = (D + 127) >> 7;
    \\const bool mid_bcast = (mid_shape[1] == 1);
    \\if (r0 >= L) return;
    \\const int m_act = (TILE_M == 1) ? 1 : metal::min(TILE_M, L - r0);
    \\size_t r_idx[4];
    \\for (int m = 0; m < m_act; ++m) r_idx[m] = size_t(r0 + m) * size_t(hc) + size_t(g);
    \\const size_t b_base = GROUPED_W ? (size_t(g) * size_t(R) * size_t(D)) : 0u;
    \\threadgroup float s_mid[4][128];
    \\float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    \\for (int k0 = 0; k0 < R; k0 += 128) {
    \\  const int ck = metal::min(128, R - k0);
    \\  if (int(tid) < ck) {
    \\    if (TILE_M == 1) {
    \\      const size_t mr = mid_bcast ? size_t(r0) : r_idx[0];
    \\      s_mid[0][tid] = mid[mr * size_t(R) + size_t(k0) + size_t(tid)];
    \\    } else {
    \\      for (int m = 0; m < m_act; ++m) {
    \\        const size_t mr = mid_bcast ? size_t(r0 + m) : r_idx[m];
    \\        s_mid[m][tid] = mid[mr * size_t(R) + size_t(k0) + size_t(tid)];
    \\      }
    \\    }
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (d < D) {
    \\    if (TILE_M == 1) {
    \\      float a0 = acc[0];
    \\      for (int k = 0; k < ck; ++k) {
    \\        a0 += s_mid[0][k] * sushi_loop_ld(b, b_base + size_t(k0 + k) * size_t(D) + size_t(d), WT_DT);
    \\      }
    \\      acc[0] = a0;
    \\    } else {
    \\      for (int k = 0; k < ck; ++k) {
    \\        const float bv = sushi_loop_ld(b, b_base + size_t(k0 + k) * size_t(D) + size_t(d), WT_DT);
    \\        for (int m = 0; m < m_act; ++m) acc[m] += s_mid[m][k] * bv;
    \\      }
    \\    }
    \\  }
    \\  if (k0 + 128 < R) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
    \\if (d < D) {
    \\  for (int m = 0; m < m_act; ++m) acc_out[r_idx[m] * size_t(D) + size_t(d)] = acc[m];
    \\}
    \\threadgroup float tg_ss[4][4];
    \\for (int m = 0; m < m_act; ++m) {
    \\  const float sq = (d < D) ? (acc[m] * acc[m]) : 0.0f;
    \\  const float s = metal::simd_sum(sq);
    \\  if (lane == 0u) tg_ss[m][sg] = s;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (tid < uint(m_act)) {
    \\  const int m = int(tid);
    \\  part_ss[r_idx[m] * size_t(n_tiles) + size_t(tile_x)] = tg_ss[m][0] + tg_ss[m][1] + tg_ss[m][2] + tg_ss[m][3];
    \\}
;
pub const UP_MIX_RMS_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const int g = int(threadgroup_position_in_grid.y);
    \\const int r = int(threadgroup_position_in_grid.z);
    \\const int hc = base_shape[1];
    \\const int D = base_shape[2];
    \\const bool direct_acc_ss = (flags & 64) != 0;
    \\const int n_tiles = part_ss_shape[2];
    \\const size_t ri = size_t(r) * size_t(hc) + size_t(g);
    \\const size_t row_base = ri * size_t(D);
    \\const size_t pss_base = ri * size_t(n_tiles);
    \\threadgroup float tg1[8];
    \\threadgroup float2 tg2[8];
    \\float pss = 0.0f;
    \\if (!direct_acc_ss) {
    \\  for (int t = int(tid); t < n_tiles; t += 256) pss += part_ss[pss_base + size_t(t)];
    \\}
    \\if (MODE == 0) {
    \\  if (direct_acc_ss) {
    \\    if ((D & 3) == 0) {
    \\      for (int d = int(tid) * 4; d < D; d += 1024) {
    \\        const float4 ac = *(const device float4*)(acc + row_base + size_t(d));
    \\        pss += ac.x * ac.x + ac.y * ac.y + ac.z * ac.z + ac.w * ac.w;
    \\      }
    \\    } else {
    \\      for (int d = int(tid); d < D; d += 256) {
    \\        const float ac = acc[row_base + size_t(d)];
    \\        pss += ac * ac;
    \\      }
    \\    }
    \\  }
    \\  const float tot_acc = sushi_loop_tg_sum1(pss, lane, sg, tg1);
    \\  const float rms_s = stats[ri * 3u];
    \\  const float rms_a = stats[ri * 3u + 1u];
    \\  const float s_scale = stats[ri * 3u + 2u];
    \\  const float d_scale = (tot_acc > 0.0f) ? (rms_a / metal::precise::sqrt(tot_acc / float(D) + eps)) : 0.0f;
    \\  const bool gs_is_tanh = (flags & 2) != 0;
    \\  const bool gs_per_hc = (flags & 4) != 0;
    \\  const bool gm_per_hc = (flags & 8) != 0;
    \\  const uint norm_mode = (uint(flags) >> 4u) & 3u;
    \\  const size_t gs_off = gs_per_hc ? (size_t(g) * size_t(D)) : 0u;
    \\  const size_t gm_off = gm_per_hc ? (size_t(g) * size_t(D)) : 0u;
    \\  const size_t nw_off = (norm_mode == 2u) ? (size_t(g) * size_t(D)) : 0u;
    \\  if ((D & 3) == 0) {
    \\    for (int d = int(tid) * 4; d < D; d += 1024) {
    \\      const size_t idx = row_base + size_t(d);
    \\      const float4 gsv = *(const device float4*)(p0 + gs_off + size_t(d));
    \\      const float4 gmv = *(const device float4*)(p1 + gm_off + size_t(d));
    \\      const float4 gs4 = gs_is_tanh ? gsv : float4(metal::precise::tanh(gsv.x), metal::precise::tanh(gsv.y), metal::precise::tanh(gsv.z), metal::precise::tanh(gsv.w));
    \\      const float4 af = sushi_loop_ld4(base, idx, T_DT);
    \\      const float4 pf = sushi_loop_ld4(aux, idx, T_DT);
    \\      const float4 ac = *(const device float4*)(acc + idx);
    \\      const float4 nw = (norm_mode == 0u) ? float4(1.0f) : (float4(1.0f) + *(const device float4*)(p2 + nw_off + size_t(d)));
    \\      float4 ov;
    \\      #pragma clang loop unroll(full)
    \\      for (int j = 0; j < 4; ++j) {
    \\        if (gs4[j] == 0.0f && gmv[j] == 0.0f) {
    \\          ov[j] = af[j];
    \\        } else {
    \\          const float ns = (pf[j] / rms_s) * nw[j];
    \\          const float s_hat = ns * s_scale;
    \\          const float mixed = af[j] + gs4[j] * (s_hat - af[j]);
    \\          ov[j] = mixed + gmv[j] * (ac[j] * d_scale);
    \\        }
    \\      }
    \\      sushi_loop_st4(out, idx, ov, OT_DT);
    \\    }
    \\  } else {
    \\    for (int d = int(tid); d < D; d += 256) {
    \\      const size_t idx = row_base + size_t(d);
    \\      const float gsv = p0[gs_off + size_t(d)];
    \\      const float gmv = p1[gm_off + size_t(d)];
    \\      const float g_s = gs_is_tanh ? gsv : metal::precise::tanh(gsv);
    \\      if (g_s == 0.0f && gmv == 0.0f) {
    \\        sushi_loop_cp(out, base, idx, T_DT);
    \\      } else {
    \\        const float nw = (norm_mode == 0u) ? 1.0f : (1.0f + p2[nw_off + size_t(d)]);
    \\        const float af = sushi_loop_ld(base, idx, T_DT);
    \\        const float ns = (sushi_loop_ld(aux, idx, T_DT) / rms_s) * nw;
    \\        const float s_hat = ns * s_scale;
    \\        const float mixed = af + g_s * (s_hat - af);
    \\        sushi_loop_st(out, idx, mixed + gmv * (acc[idx] * d_scale), OT_DT);
    \\      }
    \\    }
    \\  }
    \\} else {
    \\  const bool fast = (D <= 8192) && ((D & 3) == 0);
    \\  float4 x_reg[8];
    \\  float ss_x = 0.0f;
    \\  if (fast) {
    \\    int chunk = 0;
    \\    for (int d = int(tid) * 4; d < D; d += 1024, ++chunk) {
    \\      const float4 xv = sushi_loop_ld4(base, row_base + size_t(d), T_DT);
    \\      x_reg[chunk] = xv;
    \\      ss_x += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    \\      if (direct_acc_ss) {
    \\        const float4 ac = *(const device float4*)(acc + row_base + size_t(d));
    \\        pss += ac.x * ac.x + ac.y * ac.y + ac.z * ac.z + ac.w * ac.w;
    \\      }
    \\    }
    \\  } else if ((D & 3) == 0) {
    \\    for (int d = int(tid) * 4; d < D; d += 1024) {
    \\      const float4 xv = sushi_loop_ld4(base, row_base + size_t(d), T_DT);
    \\      ss_x += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    \\      if (direct_acc_ss) {
    \\        const float4 ac = *(const device float4*)(acc + row_base + size_t(d));
    \\        pss += ac.x * ac.x + ac.y * ac.y + ac.z * ac.z + ac.w * ac.w;
    \\      }
    \\    }
    \\  } else {
    \\    for (int d = int(tid); d < D; d += 256) {
    \\      const float xv = sushi_loop_ld(base, row_base + size_t(d), T_DT);
    \\      ss_x += xv * xv;
    \\      if (direct_acc_ss) {
    \\        const float ac = acc[row_base + size_t(d)];
    \\        pss += ac * ac;
    \\      }
    \\    }
    \\  }
    \\  const float2 tot = sushi_loop_tg_sum2(float2(ss_x, pss), lane, sg, tg2);
    \\  const float rms_x = metal::precise::sqrt(tot.x / float(D) + eps);
    \\  const float d_scale = (tot.y > 0.0f) ? (rms_x / metal::precise::sqrt(tot.y / float(D) + eps)) : 0.0f;
    \\  const uint dk_mode = uint(flags) & 3u;
    \\  const uint gm_mode = (uint(flags) >> 2u) & 3u;
    \\  if ((D & 3) == 0) {
    \\    const float4 dk_sc = (dk_mode == 0u) ? float4(p0[0]) : ((dk_mode == 3u) ? float4(p0[g]) : float4(0.0f));
    \\    const float4 gm_sc = (gm_mode == 0u) ? float4(p1[0]) : ((gm_mode == 3u) ? float4(p1[g]) : float4(0.0f));
    \\    const size_t dk_off = (dk_mode == 2u) ? (size_t(g) * size_t(D)) : 0u;
    \\    const size_t gm_off = (gm_mode == 2u) ? (size_t(g) * size_t(D)) : 0u;
    \\    int chunk = 0;
    \\    for (int d = int(tid) * 4; d < D; d += 1024, ++chunk) {
    \\      const size_t idx = row_base + size_t(d);
    \\      const float4 xv = fast ? x_reg[chunk] : sushi_loop_ld4(base, idx, T_DT);
    \\      const float4 ac = *(const device float4*)(acc + idx);
    \\      const float4 dk4 = (dk_mode == 0u || dk_mode == 3u) ? dk_sc : *(const device float4*)(p0 + dk_off + size_t(d));
    \\      const float4 gm4 = (gm_mode == 0u || gm_mode == 3u) ? gm_sc : *(const device float4*)(p1 + gm_off + size_t(d));
    \\      float4 ov;
    \\      #pragma clang loop unroll(full)
    \\      for (int j = 0; j < 4; ++j) {
    \\        ov[j] = (dk4[j] == 1.0f && gm4[j] == 0.0f) ? xv[j] : (dk4[j] * xv[j] + gm4[j] * (ac[j] * d_scale));
    \\      }
    \\      sushi_loop_st4(out, idx, ov, OT_DT);
    \\    }
    \\  } else {
    \\    for (int d = int(tid); d < D; d += 256) {
    \\      const size_t idx = row_base + size_t(d);
    \\      const float dk = dk_mode == 0u ? p0[0] : (dk_mode == 1u ? p0[d] : (dk_mode == 2u ? p0[size_t(g) * size_t(D) + size_t(d)] : p0[g]));
    \\      const float gm = gm_mode == 0u ? p1[0] : (gm_mode == 1u ? p1[d] : (gm_mode == 2u ? p1[size_t(g) * size_t(D) + size_t(d)] : p1[g]));
    \\      if (dk == 1.0f && gm == 0.0f) {
    \\        sushi_loop_cp(out, base, idx, T_DT);
    \\      } else {
    \\        sushi_loop_st(out, idx, dk * sushi_loop_ld(base, idx, T_DT) + gm * (acc[idx] * d_scale), OT_DT);
    \\      }
    \\    }
    \\  }
    \\}
;
pub const LORA_UP_ROPE_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\const int n = int(threadgroup_position_in_grid.x) * 128 + int(tid);
    \\const int r0 = int(threadgroup_position_in_grid.z) * 4;
    \\const int L = base_shape[0];
    \\const int N = base_shape[1];
    \\const int R = b_shape[0];
    \\if (r0 >= L) return;
    \\const int m_act = metal::min(4, L - r0);
    \\threadgroup float s_mid[4][128];
    \\float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    \\if (scale != 0.0f) {
    \\  for (int k0 = 0; k0 < R; k0 += 128) {
    \\    const int ck = metal::min(128, R - k0);
    \\    if (int(tid) < ck) {
    \\      for (int m = 0; m < m_act; ++m) s_mid[m][tid] = mid[size_t(r0 + m) * size_t(R) + size_t(k0) + size_t(tid)];
    \\    }
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    if (n < N) {
    \\      for (int k = 0; k < ck; ++k) {
    \\        const float bv = sushi_loop_ld(b, size_t(k0 + k) * size_t(N) + size_t(n), WT_DT);
    \\        for (int m = 0; m < m_act; ++m) acc[m] += s_mid[m][k] * bv;
    \\      }
    \\    }
    \\    if (k0 + 128 < R) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\const bool is_sushi = (flags & 1) != 0;
    \\const int head = head_dim - rope_dim;
    \\const int c = (n < N) ? (n % head_dim) : 0;
    \\const bool in_rope = (n < N) && (c >= head);
    \\const bool is_odd = (c & 1) != 0;
    \\const float freq = in_rope ? freqs[(c - head) >> 1] : 0.0f;
    \\for (int m = 0; m < m_act; ++m) {
    \\  const int r = r0 + m;
    \\  const size_t idx = size_t(r) * size_t(N) + size_t(n);
    \\  float yv = 0.0f;
    \\  if (n < N) {
    \\    const float dv = (scale == 0.0f) ? 0.0f : (scale * acc[m]);
    \\    if (in_rope) {
    \\      const float bv = sushi_loop_ld(base, idx, T_DT);
    \\      yv = (scale == 0.0f) ? sushi_loop_round(bv, OT_DT) : sushi_loop_add_round(bv, dv, T_DT, OT_DT, is_sushi);
    \\    } else if (dv == 0.0f && T_DT == OT_DT) {
    \\      sushi_loop_cp(out, base, idx, T_DT);
    \\    } else if (scale == 0.0f) {
    \\      sushi_loop_st(out, idx, sushi_loop_ld(base, idx, T_DT), OT_DT);
    \\    } else if (is_sushi) {
    \\      const float br = sushi_loop_round(sushi_loop_ld(base, idx, T_DT), OT_DT);
    \\      const float dr = sushi_loop_round(dv, OT_DT);
    \\      sushi_loop_st(out, idx, br + dr, OT_DT);
    \\    } else {
    \\      sushi_loop_st(out, idx, sushi_loop_ld(base, idx, T_DT) + dv, OT_DT);
    \\    }
    \\  }
    \\  const float partner = metal::simd_shuffle_xor(yv, 1u);
    \\  if (in_rope) {
    \\    const float x1 = is_odd ? partner : yv;
    \\    const float x2 = is_odd ? yv : partner;
    \\    const float theta = float(pos[r]) * freq;
    \\    const float cs = metal::precise::cos(theta);
    \\    const float sn = metal::precise::sin(theta);
    \\    const float rot = is_odd ? (x1 * sn + x2 * cs) : (x1 * cs - x2 * sn);
    \\    sushi_loop_st(out, idx, rot, OT_DT);
    \\  }
    \\}
;
pub const LORA_DOWN_SPLITK_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const int rk_blk = int(threadgroup_position_in_grid.x);
    \\const int rk = rk_blk * 4 + int(sg);
    \\const int gm = int(threadgroup_position_in_grid.y);
    \\const int ks = int(threadgroup_position_in_grid.z);
    \\const int L = (LAYOUT == 2) ? x_shape[1] : x_shape[0];
    \\const int G = (LAYOUT == 0) ? 1 : ((LAYOUT == 1) ? x_shape[1] : x_shape[0]);
    \\const int K = (LAYOUT == 0) ? x_shape[1] : x_shape[2];
    \\const int R = GROUPED_W ? a_t_shape[1] : a_t_shape[0];
    \\const int m_blk = gm / G;
    \\const int g = gm - m_blk * G;
    \\const int r0 = m_blk * 4;
    \\const int m_act = metal::min(4, L - r0);
    \\const int s_k = s_k_arg;
    \\const int chunk_k = chunk_k_arg;
    \\const int r_blks = (R + 3) / 4;
    \\size_t ri[4];
    \\for (int m = 0; m < m_act; ++m) {
    \\  ri[m] = (LAYOUT == 0) ? size_t(r0 + m)
    \\        : ((LAYOUT == 1) ? (size_t(r0 + m) * size_t(G) + size_t(g))
    \\                         : (size_t(g) * size_t(L) + size_t(r0 + m)));
    \\}
    \\if (rk < R) {
    \\  const int k_start = ks * chunk_k;
    \\  const int k_end = metal::min(K, k_start + chunk_k);
    \\  const size_t a_off = (GROUPED_W ? (size_t(g) * size_t(R) + size_t(rk)) : size_t(rk)) * size_t(K);
    \\  float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    \\  for (int k = k_start + int(lane) * 4; k < k_end; k += 128) {
    \\    const float4 av = sushi_loop_ld4(a_t, a_off + size_t(k), WT_DT);
    \\    for (int m = 0; m < m_act; ++m) {
    \\      const float4 xv = sushi_loop_ld4(x, ri[m] * size_t(K) + size_t(k), T_DT);
    \\      acc[m] += xv.x * av.x + xv.y * av.y + xv.z * av.z + xv.w * av.w;
    \\    }
    \\  }
    \\  for (int m = 0; m < m_act; ++m) {
    \\    const float tot = metal::simd_sum(acc[m]);
    \\    if (lane == 0u) {
    \\      const size_t gl_m = size_t(r0 + m) * size_t(G) + size_t(g);
    \\      const size_t p_idx = (gl_m * size_t(s_k) + size_t(ks)) * size_t(R) + size_t(rk);
    \\      metal::atomic_store_explicit((device metal::atomic_float*)part + p_idx, tot, metal::memory_order_relaxed);
    \\    }
    \\  }
    \\}
    \\threadgroup bool t_last[1];
    \\const uint blk = uint(gm);
    \\const uint arrivals = uint(r_blks) * uint(s_k);
    \\metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\threadgroup_barrier(metal::mem_flags::mem_device);
    \\if (tid == 0u) {
    \\  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\  t_last[0] = metal::atomic_fetch_add_explicit((device metal::atomic_uint*)ctr + blk, 1u, metal::memory_order_relaxed) == (arrivals - 1u);
    \\  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (!t_last[0]) return;
    \\metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\for (int rk_i = int(tid); rk_i < R; rk_i += 128) {
    \\  for (int m = 0; m < m_act; ++m) {
    \\    const size_t gl_m = size_t(r0 + m) * size_t(G) + size_t(g);
    \\    const size_t p_base = gl_m * size_t(s_k) * size_t(R) + size_t(rk_i);
    \\    float sum = 0.0f;
    \\    for (int s = 0; s < s_k; ++s) {
    \\      sum += metal::atomic_load_explicit((device metal::atomic_float*)part + p_base + size_t(s) * size_t(R), metal::memory_order_relaxed);
    \\    }
    \\    out[ri[m] * size_t(R) + size_t(rk_i)] = sum;
    \\  }
    \\}
    \\if (tid == 0u) {
    \\  metal::atomic_store_explicit((device metal::atomic_uint*)ctr + blk, 0u, metal::memory_order_relaxed);
    \\}
;
pub const LORA_UP_RMSNORM_MT_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const int tb = int(threadgroup_position_in_grid.x);
    \\const int r = int(threadgroup_position_in_grid.y);
    \\const int N = base_shape[1];
    \\const int R = b_shape[0];
    \\const int ntg = (N + 127) / 128;
    \\const int n = tb * 128 + int(tid);
    \\const bool is_sushi = (flags & 1) != 0;
    \\const size_t row_base = size_t(r) * size_t(N);
    \\const size_t mid_row = size_t(r) * size_t(R);
    \\threadgroup float s_mid[128];
    \\float acc = 0.0f;
    \\if (scale != 0.0f) {
    \\  for (int k0 = 0; k0 < R; k0 += 128) {
    \\    const int ck = metal::min(128, R - k0);
    \\    if (int(tid) < ck) s_mid[tid] = mid[mid_row + size_t(k0) + size_t(tid)];
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    if (n < N) {
    \\      for (int k = 0; k < ck; ++k) {
    \\        acc += s_mid[k] * sushi_loop_ld(b, size_t(k0 + k) * size_t(N) + size_t(n), WT_DT);
    \\      }
    \\    }
    \\    if (k0 + 128 < R) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\float yv = 0.0f;
    \\if (n < N) {
    \\  const float bv = sushi_loop_ld(base, row_base + size_t(n), T_DT);
    \\  yv = (scale == 0.0f) ? sushi_loop_round(bv, OT_DT) : sushi_loop_add_round(bv, scale * acc, T_DT, OT_DT, is_sushi);
    \\  sushi_loop_st_coh(out, row_base + size_t(n), yv, OT_DT);
    \\}
    \\threadgroup float tg4[4];
    \\const float sg_ss = metal::simd_sum(yv * yv);
    \\if (lane == 0u) tg4[sg] = sg_ss;
    \\threadgroup bool t_last[1];
    \\metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\threadgroup_barrier(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup);
    \\if (tid == 0u) {
    \\  const float ss_tb = (tg4[0] + tg4[1]) + (tg4[2] + tg4[3]);
    \\  device metal::atomic_float* ss_part = (device metal::atomic_float*)(ctr + CTR_OFF);
    \\  metal::atomic_store_explicit(ss_part + size_t(r) * size_t(ntg) + size_t(tb), ss_tb, metal::memory_order_relaxed);
    \\  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\  t_last[0] = metal::atomic_fetch_add_explicit((device metal::atomic_uint*)ctr + uint(r), 1u, metal::memory_order_relaxed) == uint(ntg - 1);
    \\  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (!t_last[0]) return;
    \\metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\threadgroup float s_inv[1];
    \\if (tid == 0u) {
    \\  device metal::atomic_float* ss_part = (device metal::atomic_float*)(ctr + CTR_OFF);
    \\  const size_t ss_base = size_t(r) * size_t(ntg);
    \\  float ss_tot = 0.0f;
    \\  for (int i = 0; i < ntg; ++i) {
    \\    ss_tot += metal::atomic_load_explicit(ss_part + ss_base + size_t(i), metal::memory_order_relaxed);
    \\  }
    \\  s_inv[0] = metal::precise::rsqrt(ss_tot / float(N) + eps);
    \\  metal::atomic_store_explicit((device metal::atomic_uint*)ctr + uint(r), 0u, metal::memory_order_relaxed);
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const float inv = s_inv[0];
    \\const int norm_dt = (NW_DT == OT_DT) ? OT_DT : SUSHI_DT_F32;
    \\for (int idx = int(tid); idx < N; idx += 128) {
    \\  const float y_cur = sushi_loop_ld_coh(out, row_base + size_t(idx), OT_DT);
    \\  const float normed = sushi_loop_round(y_cur * inv, norm_dt);
    \\  const float wv = sushi_loop_round(sushi_loop_ld(norm_w, size_t(idx), NW_DT), norm_dt);
    \\  sushi_loop_st_coh(out, row_base + size_t(idx), wv * normed, OT_DT);
    \\}
;
