//! Pure leaf containing DSv4.1 MSL kernel source constants.
//! Imports ONLY `std` and `../kernels/msl/{metal_def,hc}.zig`.
const std = @import("std");
const metal_def = @import("../kernels/msl/metal_def.zig");
const hck = @import("../kernels/msl/hc.zig");

// ── src/dsv41/dsv41_kernels.zig ──
pub const k = struct {
    const qat_mod = qat;
    pub const EXPERT_HEADER =
        \\inline float dsv41_e2m1(uint n) {
        \\  const uint m = n & 7u, e = m >> 1, f = m & 1u;
        \\  const float v = e == 0u ? 0.5f * float(f) : (1.0f + 0.5f * float(f)) * float(1u << (e - 1u));
        \\  return (n & 8u) ? -v : v;
        \\}
        \\inline float dsv41_e4m3(uint b) {
        \\  const ushort v = ushort(b & 127u);
        \\  const ushort u = ushort((v << 7) | (((v + 1) >> 7) << 14) | ((b >> 7) << 15));
        \\  return float(as_type<half>(u)) * 256.0f;
        \\}
        \\inline float dsv41_e8m0(uint e) {
        \\  return as_type<float>(e == 0u ? 0x400000u : (e << 23));
        \\}
        \\template <int R, int NB, bool FP4, typename X>
        \\inline void dsv41_dots(const device uint32_t* w0, const device uint8_t* s0, const device uint32_t* w1, const device uint8_t* s1,
        \\                       thread const size_t* rows, const device X* x, int K, uint lane, thread float* acc) {
        \\  constexpr int VPW = FP4 ? 8 : 4;
        \\  const int KP = K / VPW, KG = K / 32, KW = K / VPW;
        \\  for (int i = 0; i < NB * R; ++i) acc[i] = 0.0f;
        \\  for (int pk = int(lane); pk < KP; pk += 32) {
        \\    const int kb = pk * VPW, gi = kb / 32;
        \\    float xp[VPW];
        \\    for (int i = 0; i < VPW; ++i) xp[i] = float(x[kb + i]);
        \\    for (int b = 0; b < NB; ++b) {
        \\      const device uint32_t* w = b == 0 ? w0 : w1;
        \\      const device uint8_t* sc = b == 0 ? s0 : s1;
        \\      for (int r = 0; r < R; ++r) {
        \\        const uint32_t q = w[rows[r] * KW + pk];
        \\        float d = 0.0f;
        \\        for (int i = 0; i < VPW; ++i) d += xp[i] * (FP4 ? dsv41_e2m1((q >> (4 * i)) & 15u) : dsv41_e4m3((q >> (8 * i)) & 255u));
        \\        acc[b * R + r] += dsv41_e8m0(uint(sc[rows[r] * KG + gi])) * d;
        \\      }
        \\    }
        \\  }
        \\  for (int i = 0; i < NB * R; ++i) acc[i] = metal::simd_sum(acc[i]);
        \\}
    ;
    pub const ROUTE_SOURCE = "\n#define ROUTE_SLOT(i, e)\n" ++ ROUTE_BODY;
    pub const ROUTE_SLOTS_SOURCE = "\n#define ROUTE_SLOT(i, e) local[i] = map[e]\n" ++ ROUTE_BODY;
    pub const ROUTE_BODY =
        \\const int e = thread_position_in_threadgroup.x, l = threadgroup_position_in_grid.y;
        \\const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        \\const int E = logits_shape[1];
        \\#ifdef SUSHI_METALLIB
        \\threadgroup float t_s[1024], t_cv[32 * 32];
        \\threadgroup int t_pick[32], t_ci[32 * 32];
        \\#else
        \\threadgroup float t_s[1024], t_cv[32 * K];
        \\threadgroup int t_pick[K], t_ci[32 * K];
        \\#endif
        \\float s = 0.0f, v = -INFINITY;
        \\bool avail = (e < E);
        \\if (avail) {
        \\  const float z = logits[size_t(l) * E + e];
        \\  const float y = metal::exp(-metal::abs(z)), yp = 1.0f + y;
        \\  const float lp = yp == 1.0f ? y : y * (metal::log(yp) / (yp - 1.0f));
        \\  s = metal::sqrt(metal::max(z, 0.0f) + lp);
        \\  v = s + bias[(bias_shape[0] == 1 ? 0 : l) * E + e];
        \\  t_s[e] = s;
        \\}
        \\if (e < K) t_pick[e] = 0;
        \\// A simdgroup's K best, best first, need no barrier; a candidate's place among them all is its pick.
        \\for (int r = 0; r < K; ++r) {
        \\  const bool has_ord = avail && !metal::isnan(v);
        \\  float bv = -INFINITY;
        \\  int bi = 0x7fffffff;
        \\  if (metal::simd_any(has_ord)) {
        \\    bv = metal::simd_max(has_ord ? v : -INFINITY);
        \\    bi = metal::simd_min((has_ord && v == bv) ? e : 0x7fffffff);
        \\  } else if (metal::simd_any(avail)) {
        \\    bi = metal::simd_min(avail ? e : 0x7fffffff);
        \\    bv = NAN;
        \\  }
        \\  if (lane == 0u) { t_cv[sg * K + r] = bv; t_ci[sg * K + r] = bi; }
        \\  if (e == bi) avail = false;
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const int nc = int((threads_per_threadgroup.x + 31) / 32) * K;
        \\if (nc <= 128) {
        \\  if (sg == 0u) {
        \\    float lv[4];
        \\    int li[4];
        \\    #pragma clang loop unroll(full)
        \\    for (int c = 0; c < 4; ++c) {
        \\      const int j = int(lane) + c * 32;
        \\      const bool ok = j < nc && t_ci[j] != 0x7fffffff;
        \\      lv[c] = ok ? t_cv[j] : -INFINITY;
        \\      li[c] = ok ? t_ci[j] : 0x7fffffff;
        \\    }
        \\    float sum = 0.0f;
        \\    for (int r = 0; r < K; ++r) {
        \\      float mv = -INFINITY;
        \\      int mi = 0x7fffffff;
        \\      bool m_ord = false;
        \\      #pragma clang loop unroll(full)
        \\      for (int c = 0; c < 4; ++c) {
        \\        const int ci = li[c];
        \\        if (ci == 0x7fffffff) continue;
        \\        const float cv = lv[c];
        \\        const bool c_ord = !metal::isnan(cv);
        \\        bool better = false;
        \\        if (mi == 0x7fffffff) {
        \\          better = true;
        \\        } else if (c_ord != m_ord) {
        \\          better = c_ord;
        \\        } else if (c_ord) {
        \\          better = (cv > mv) || (cv == mv && ci < mi);
        \\        } else {
        \\          better = (ci < mi);
        \\        }
        \\        if (better) { mv = cv; mi = ci; m_ord = c_ord; }
        \\      }
        \\      int bi = 0x7fffffff;
        \\      if (metal::simd_any(m_ord)) {
        \\        const float bv = metal::simd_max(m_ord ? mv : -INFINITY);
        \\        bi = metal::simd_min((m_ord && mv == bv) ? mi : 0x7fffffff);
        \\      } else if (metal::simd_any(mi != 0x7fffffff)) {
        \\        bi = metal::simd_min(mi);
        \\      }
        \\      if (lane == 0u) { t_pick[r] = bi; if (bi >= 0 && bi < E) sum += t_s[bi]; }
        \\      #pragma clang loop unroll(full)
        \\      for (int c = 0; c < 4; ++c) { if (li[c] == bi) { lv[c] = -INFINITY; li[c] = 0x7fffffff; } }
        \\    }
        \\    if (lane == 0u) {
        \\      const float div = NORM ? sum + 1e-20f : 1.0f;
        \\      for (int r = 0; r < K; ++r) {
        \\        const int p = t_pick[r];
        \\        const int ps = (p >= 0 && p < E) ? p : 0;
        \\        idx[l * K + r] = uint(ps);
        \\        ROUTE_SLOT(l * K + r, ps);
        \\        wts[l * K + r] = (p >= 0 && p < E ? t_s[p] : 0.0f) / div * scal[0];
        \\      }
        \\    }
        \\  }
        \\  return;
        \\}
        \\if (e < nc) {
        \\  const float cv = t_cv[e];
        \\  const int ci = t_ci[e];
        \\  if (ci != 0x7fffffff) {
        \\    const bool c_ord = !metal::isnan(cv);
        \\    int place = 0;
        \\    for (int j = 0; j < nc; ++j) {
        \\      const int ui = t_ci[j];
        \\      if (ui == 0x7fffffff) continue;
        \\      const float u = t_cv[j];
        \\      const bool u_ord = !metal::isnan(u);
        \\      bool u_better = false;
        \\      if (u_ord != c_ord) {
        \\        u_better = u_ord;
        \\      } else if (u_ord) {
        \\        u_better = (u > cv) || (u == cv && (ui < ci || (ui == ci && j < e)));
        \\      } else {
        \\        u_better = (ui < ci) || (ui == ci && j < e);
        \\      }
        \\      place += u_better ? 1 : 0;
        \\    }
        \\    if (place < K) t_pick[place] = ci;
        \\  }
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (e == 0) {
        \\  float sum = 0.0f;
        \\  for (int r = 0; r < K; ++r) { const int p = t_pick[r]; if (p >= 0 && p < E) sum += t_s[p]; }
        \\  const float div = NORM ? sum + 1e-20f : 1.0f;
        \\  for (int r = 0; r < K; ++r) {
        \\    const int p = t_pick[r];
        \\    const int ps = (p >= 0 && p < E) ? p : 0;
        \\    idx[l * K + r] = uint(ps);
        \\    ROUTE_SLOT(l * K + r, ps);
        \\    wts[l * K + r] = (p >= 0 && p < E ? t_s[p] : 0.0f) / div * scal[0];
        \\  }
        \\}
    ;
    pub const VEC_LOAD_HEADER: [:0]const u8 =
        \\template <typename V> inline metal::vec<V, 2> dsv41_ld2(const device V* p) { return *(const device metal::vec<V, 2>*)p; }
        \\template <typename V> inline metal::vec<V, 2> dsv41_ld2(const constant V* p) { return *(const constant metal::vec<V, 2>*)p; }
        \\template <typename V> inline metal::vec<V, 4> dsv41_ld4(const device V* p) { return *(const device metal::vec<V, 4>*)p; }
        \\template <typename V> inline metal::vec<V, 4> dsv41_ld4(const constant V* p) { return *(const constant metal::vec<V, 4>*)p; }
        \\template <typename V> inline metal::vec<V, 8> dsv41_ld8(const device V* p) { return *(const device metal::vec<V, 8>*)p; }
        \\template <typename V> inline metal::vec<V, 8> dsv41_ld8(const constant V* p) { return *(const constant metal::vec<V, 8>*)p; }
        \\template <typename V> inline uint4 dsv41_ld_u4(const device V* p) { return *(const device uint4*)p; }
        \\template <typename V> inline uint4 dsv41_ld_u4(const constant V* p) { return *(const constant uint4*)p; }
        \\template <typename V> inline ushort dsv41_ld_u16_at(const device V* p, size_t i) { return ((const device ushort*)p)[i]; }
        \\template <typename V> inline ushort dsv41_ld_u16_at(const constant V* p, size_t i) { return ((const constant ushort*)p)[i]; }
        \\inline ushort dsv41_ld_u16(const device uchar* p) { return *(const device ushort*)p; }
        \\inline ushort dsv41_ld_u16(const constant uchar* p) { return *(const constant ushort*)p; }
        \\inline uint dsv41_ld_u32(const device uchar* p) { return *(const device uint*)p; }
        \\inline uint dsv41_ld_u32(const constant uchar* p) { return *(const constant uint*)p; }
        \\
    ;
    pub const ROUTE_SPLIT_PRE =
        \\if (threadgroup_position_in_grid.x == 1u) {
        \\#pragma clang fp contract(off)
        \\  if (simdgroup_index_in_threadgroup != 0u) return;
        \\  const int l = threadgroup_position_in_grid.y;
    ++ "\n" ++ HC_SPLIT_GLOBAL ++ HC_SPLIT_BODY ++
        \\  return;
        \\}
    ;
    pub const ROUTE_SPLIT_SOURCE = ROUTE_SPLIT_PRE ++ ROUTE_SOURCE;
    pub const ROUTE_SPLIT_SLOTS_SOURCE = ROUTE_SPLIT_PRE ++ ROUTE_SLOTS_SOURCE;
    /// Verify-consensus singleton-tail MoE expert pruning ("Swift Routing"):
    /// counts global expert frequency `u_cnt[e]` across all `R * K` slots in one simdgroup,
    /// unconditionally keeps ranks `0..min_rank-1` and any expert shared across `>= 2` rows (`u_cnt >= 2`),
    /// prunes remaining singleton tail slots (optionally after cumulative kept weight reaches `ratio * w_orig`)
    /// by writing sentinel `0xffffffffu` (`idx_out`/`local_out`) and `0.0f` weight (`wts_out`),
    /// and renormalizes remaining kept weights per row so their sum matches the original top-K weight sum.
    /// Operates on global expert IDs (`0..E-1`) before local slot mapping so TP2 ranks stay bit-identical
    /// with zero extra collective communication.
    pub const SWIFT_PRUNE_SOURCE: [:0]const u8 =
        \\const uint lane = uint(thread_index_in_simdgroup);
        \\const uint R = uint(idx_shape[0]);
        \\const uint K = uint(idx_shape[1]);
        \\if (K == 0u || K > 32u) return;
        \\const uint N = R * K;
        \\const uint min_rank = uint(cfg[0]);
        \\const float ratio = as_type<float>(uint(cfg[1]));
        \\const uint map_mode = uint(cfg[2]);
        \\const uint n_experts = uint(cfg[3]);
        \\const uint e_cap = (n_experts < 1024u) ? n_experts : 1024u;
        \\threadgroup metal::atomic_uint u_cnt[1024];
        \\for (uint i = lane; i < e_cap; i += 32u) {
        \\  metal::atomic_store_explicit(&u_cnt[i], 0u, metal::memory_order_relaxed);
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\for (uint i = lane; i < N; i += 32u) {
        \\  const uint e = idx[i];
        \\  if (e < e_cap) {
        \\    metal::atomic_fetch_add_explicit(&u_cnt[e], 1u, metal::memory_order_relaxed);
        \\  }
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\for (uint row = lane; row < R; row += 32u) {
        \\  const uint base = row * K;
        \\  uint keep_mask = 0u;
        \\  float w_orig = 0.0f;
        \\  float w_kept = 0.0f;
        \\  for (uint k = 0u; k < K; ++k) {
        \\    const uint e = idx[base + k];
        \\    const float w = wts[base + k];
        \\    w_orig += w;
        \\    const uint cnt = (e < e_cap) ? metal::atomic_load_explicit(&u_cnt[e], metal::memory_order_relaxed) : 0u;
        \\    if ((k < min_rank) || (cnt >= 2u)) {
        \\      keep_mask |= (1u << k);
        \\      w_kept += w;
        \\    }
        \\  }
        \\  bool any_pruned = false;
        \\  const float target = ratio * w_orig;
        \\  for (uint k = min_rank; k < K; ++k) {
        \\    if ((keep_mask & (1u << k)) == 0u) {
        \\      if (ratio > 0.0f && w_kept < target) {
        \\        keep_mask |= (1u << k);
        \\        w_kept += wts[base + k];
        \\      } else {
        \\        any_pruned = true;
        \\      }
        \\    }
        \\  }
        \\  const float raw_renorm = (any_pruned && w_kept > 0.0f) ? (w_orig / w_kept) : 1.0f;
        \\  const float renorm = metal::isfinite(raw_renorm) ? raw_renorm : 1.0f;
        \\  for (uint k = 0u; k < K; ++k) {
        \\    const uint pos = base + k;
        \\    if ((keep_mask & (1u << k)) != 0u) {
        \\      const uint e = idx[pos];
        \\      const float w = wts[pos];
        \\      idx_out[pos] = e;
        \\      wts_out[pos] = any_pruned ? (w * renorm) : w;
        \\      int loc = int(e);
        \\      if (map_mode == 1u) {
        \\        loc = map[pos];
        \\      } else if (map_mode == 2u) {
        \\        loc = (e < e_cap) ? map[e] : -1;
        \\      }
        \\      local_out[pos] = uint(loc);
        \\    } else {
        \\      idx_out[pos] = 0xffffffffu;
        \\      wts_out[pos] = 0.0f;
        \\      local_out[pos] = 0xffffffffu;
        \\    }
        \\  }
        \\}
    ;
    pub const BLOCK_MAX_PIN_SOURCE: [:0]const u8 =
        \\const int b = int(thread_position_in_grid.x), l = int(thread_position_in_grid.y);
        \\const int L = scores_shape[0], nb = scores_shape[1], bs = meta[0];
        \\const int n_blocks = (nb + bs - 1) / bs;
        \\if (l >= L || b >= n_blocks) return;
        \\const int lv = lens[l];
        \\const int last = lv > 0 ? ((lv - 1) / bs) : -1;
        \\float out_v;
        \\if (b == last) {
        \\  out_v = INFINITY;
        \\} else {
        \\  const int j0 = b * bs, j1 = metal::min(nb, j0 + bs);
        \\  const device float* row = scores + size_t(l) * nb;
        \\  float mx = -INFINITY;
        \\  for (int j = j0; j < j1; ++j) mx = metal::max(mx, row[j]);
        \\  out_v = mx;
        \\}
        \\blocks[size_t(l) * n_blocks + b] = out_v;
    ;
    pub const ROPE_TAIL_V4_SOURCE =
        \\#pragma clang fp contract(off)
        \\const uint g = thread_position_in_grid.x;
        \\const size_t N = size_t(x_shape[0]) * size_t(ROW);
        \\const size_t i = size_t(g) * 4;
        \\if (QK == 0 && i >= size_t(N)) return;
        \\if (i >= size_t(N)) {
        \\  if (QK != 0) {
        \\    float amax = 0.0f;
        \\    for (ushort m = (QK == 3 ? 2 : 4); m > 0; m >>= 1) amax = metal::max(amax, metal::simd_shuffle_xor(amax, m));
        \\  }
        \\  return;
        \\}
        \\const int c = int(i % size_t(D)), row = int(i / size_t(ROW));
        \\const int head = D - RD;
        \\const metal::vec<T, 4> xv = dsv41_ld4(x + i);
        \\float r[4] = { float(xv[0]), float(xv[1]), float(xv[2]), float(xv[3]) };
        \\if (c + 2 >= head) {
        \\  const float pos_r = float(pos[row]);
        \\  const float inv_s = INV ? -1.0f : 1.0f;
        \\  #pragma clang loop unroll(full)
        \\  for (int j = 0; j < 2; ++j) {
        \\    const int cc = c + j * 2;
        \\    if (cc >= head) {
        \\      const float theta = pos_r * freqs[(cc - head) / 2];
        \\      const float cs = metal::precise::cos(theta), sn = inv_s * metal::precise::sin(theta);
        \\      const float x1 = r[j * 2], x2 = r[j * 2 + 1];
        \\      r[j * 2]     = float(T(x1 * cs - x2 * sn));
        \\      r[j * 2 + 1] = float(T(x1 * sn + x2 * cs));
        \\    }
        \\  }
        \\}
        \\if (QK != 0) {
        \\  float amax = metal::max(metal::max(metal::abs(r[0]), metal::abs(r[1])), metal::max(metal::abs(r[2]), metal::abs(r[3])));
        \\  for (ushort m = (QK == 3 ? 2 : 4); m > 0; m >>= 1) amax = metal::max(amax, metal::simd_shuffle_xor(amax, m));
        \\  const float sc = qat_scale_m(amax, QK - 1);
        \\  #pragma clang loop unroll(full)
        \\  for (int j = 0; j < 4; ++j) r[j] = qat_round_m(r[j], sc, QK - 1);
        \\}
        \\*(device metal::vec<OT, 4>*)(out + i) = metal::vec<OT, 4>(OT(T(r[0])), OT(T(r[1])), OT(T(r[2])), OT(T(r[3])));
    ;
    pub const COMPRESS_POOL_RMS_SOURCE =
        \\#pragma clang fp contract(off)
        \\const int G = kv_shape[0] / R;
        \\const int g = int(threadgroup_position_in_grid.y) * 4 + int(simdgroup_index_in_threadgroup);
        \\if (g >= G) return;
        \\const uint lane = thread_index_in_simdgroup;
        \\constexpr int V_MAX = 16;
        \\const int V = D / 32;
        \\const int d_base = int(lane) * V;
        \\float pooled[V_MAX], acc = 0.0f;
        \\#pragma clang loop unroll(full)
        \\for (int c = 0; c < 4; ++c) {
        \\  if (c * 4 >= V) break;
        \\  const int d = d_base + c * 4;
        \\  float4 mx = float4(-INFINITY);
        \\  for (int r = 0; r < R; ++r) {
        \\    const float4 gv = dsv41_ld4(gate + size_t(g * R + r) * D + d);
        \\    mx = metal::max(mx, gv);
        \\  }
        \\  float4 se = float4(0.0f), num = float4(0.0f);
        \\  for (int r = 0; r < R; ++r) {
        \\    const float4 gv = dsv41_ld4(gate + size_t(g * R + r) * D + d);
        \\    const float4 kvv = dsv41_ld4(kv + size_t(g * R + r) * D + d);
        \\    const float4 e = metal::exp(gv - mx);
        \\    se += e;
        \\    num += kvv * e;
        \\  }
        \\  const float4 p = num / se;
        \\  #pragma clang loop unroll(full)
        \\  for (int j = 0; j < 4; ++j) {
        \\    const float pf = float(OT(p[j]));
        \\    pooled[c * 4 + j] = pf;
        \\    acc = metal::fma(pf, pf, acc);
        \\  }
        \\}
        \\acc = metal::simd_sum(acc);
        \\const float inv = metal::precise::rsqrt(acc / float(D) + eps[0]);
        \\#pragma clang loop unroll(full)
        \\for (int c = 0; c < 2; ++c) {
        \\  if (c * 8 >= V) break;
        \\  const int d = d_base + c * 8;
        \\  const metal::vec<OT, 8> wv = dsv41_ld8(w + d);
        \\  *(device metal::vec<OT, 8>*)(out + size_t(g) * D + d) = metal::vec<OT, 8>(
        \\    wv[0] * OT(pooled[c * 8 + 0] * inv), wv[1] * OT(pooled[c * 8 + 1] * inv),
        \\    wv[2] * OT(pooled[c * 8 + 2] * inv), wv[3] * OT(pooled[c * 8 + 3] * inv),
        \\    wv[4] * OT(pooled[c * 8 + 4] * inv), wv[5] * OT(pooled[c * 8 + 5] * inv),
        \\    wv[6] * OT(pooled[c * 8 + 6] * inv), wv[7] * OT(pooled[c * 8 + 7] * inv));
        \\}
    ;
    pub fn attnDecBody(comptime packed_comp: bool) [:0]const u8 {
        return
        \\const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        \\const int i = threadgroup_position_in_grid.y, h = threadgroup_position_in_grid.x;
        \\const int p0 = meta[0], K = meta[2], window = meta[3], cap = meta[4], nc = meta[5];
        \\const int H = q_shape[1];
        \\const int V = D / 32;
        \\#ifdef SUSHI_METALLIB
        \\constexpr int D_CAP = 512, V_CAP = D_CAP / 32;
        \\#else
        \\constexpr int D_CAP = D, V_CAP = V;
        \\#endif
        \\const int pos = p0 + i;
        \\const int lo = metal::max(0, pos - window + 1);
        \\const int nw = pos - lo + 1;
        \\float qv[V_CAP], acc[V_CAP];
        \\#pragma clang loop unroll(full)
        \\for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; qv[v] = float(q[(size_t(i) * H + h) * D + lane * V + v]); acc[v] = 0.0f; }
        \\float mx = -INFINITY, den = 0.0f;
        \\const float scale = scal[0];
        \\const int Ki = meta[6] > 0 ? metal::min(K, (pos + 1) / meta[6]) : K;
        \\const int S = int(threadgroups_per_grid.z), sp = threadgroup_position_in_grid.z, chunk = (nw + Ki + S - 1) / S;
        \\const int t_lo = sp * chunk, t_hi = metal::min(nw + Ki, t_lo + chunk);
        \\for (int t = t_lo + sg; t < t_hi; t += NSG) {
        \\  float kv[V_CAP], dot = 0.0f;
        ++ (if (packed_comp)
            \\  if (t < nw) {
            \\    const device KT* rp = ring + size_t((lo + t) % cap) * D + lane * V;
            \\    if (V % 4 == 0) {
            \\      #pragma clang loop unroll(full)
            \\      for (int v = 0; v + 4 <= V_CAP; v += 4) {
            \\        if (v + 4 > V) break;
            \\        const metal::vec<KT, 4> u = *(const device metal::vec<KT, 4>*)(rp + v);
            \\        kv[v] = float(u.x); kv[v + 1] = float(u.y); kv[v + 2] = float(u.z); kv[v + 3] = float(u.w);
            \\      }
            \\    } else {
            \\      #pragma clang loop unroll(full)
            \\      for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; kv[v] = float(rp[v]); }
            \\    }
            \\    #pragma clang loop unroll(full)
            \\    for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; dot += qv[v] * kv[v]; }
            \\  } else {
            \\    const int c = topk[i * K + t - nw];
            \\    if (c < 0 || c >= nc) continue;
            \\    const device uchar* cp = ccodes + size_t(c) * (D / 2) + lane * (V / 2);
            \\    const device uchar* sc_row = cscales + size_t(c) * (D / G);
            \\    const float sc0 = (G >= V) ? scale_of(uint(sc_row[(lane * V) / G]), MODE) : 0.0f;
            \\    if (V % 8 == 0) {
            \\      #pragma clang loop unroll(full)
            \\      for (int b = 0; b + 4 <= V_CAP / 2; b += 4) {
            \\        if (b + 4 > V / 2) break;
            \\        const uint word = *(const device uint*)(cp + b);
            \\        #pragma clang loop unroll(full)
            \\        for (int j = 0; j < 4; ++j) {
            \\          const int bi = b + j;
            \\          const float sv = (G >= V) ? sc0 : scale_of(uint(sc_row[(lane * V + bi * 2) / G]), MODE);
            \\          const uint byte = (word >> (j * 8)) & 0xffu;
            \\          const float lv = E2M1[byte & 7u] * sv;
            \\          const float hv = E2M1[(byte >> 4) & 7u] * sv;
            \\          kv[2 * bi] = float(KT((byte & 8u) ? -lv : lv));
            \\          kv[2 * bi + 1] = float(KT((byte & 128u) ? -hv : hv));
            \\        }
            \\      }
            \\    } else {
            \\      #pragma clang loop unroll(full)
            \\      for (int b = 0; b < V_CAP / 2; ++b) {
            \\        if (b >= V / 2) break;
            \\        const float sv = (G >= V) ? sc0 : scale_of(uint(sc_row[(lane * V + b * 2) / G]), MODE);
            \\        const uint byte = uint(cp[b]);
            \\        const float lv = E2M1[byte & 7u] * sv;
            \\        const float hv = E2M1[(byte >> 4) & 7u] * sv;
            \\        kv[2 * b] = float(KT((byte & 8u) ? -lv : lv));
            \\        kv[2 * b + 1] = float(KT((byte & 128u) ? -hv : hv));
            \\      }
            \\    }
            \\    #pragma clang loop unroll(full)
            \\    for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; dot += qv[v] * kv[v]; }
            \\  }
        else
            \\  const device KT* row;
            \\  if (t < nw) row = ring + size_t((lo + t) % cap) * D;
            \\  else {
            \\    const int c = topk[i * K + t - nw];
            \\    if (c < 0 || c >= nc) continue;
            \\    row = comp + size_t(c) * D;
            \\  }
            \\  const device KT* rp = row + lane * V;
            \\  if (V % 4 == 0) {
            \\    #pragma clang loop unroll(full)
            \\    for (int v = 0; v + 4 <= V_CAP; v += 4) {
            \\      if (v + 4 > V) break;
            \\      const metal::vec<KT, 4> u = *(const device metal::vec<KT, 4>*)(rp + v);
            \\      kv[v] = float(u.x); kv[v + 1] = float(u.y); kv[v + 2] = float(u.z); kv[v + 3] = float(u.w);
            \\    }
            \\  } else {
            \\    #pragma clang loop unroll(full)
            \\    for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; kv[v] = float(rp[v]); }
            \\  }
            \\  #pragma clang loop unroll(full)
            \\  for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; dot += qv[v] * kv[v]; }
        ) ++ "\n" ++
            \\  const float s = metal::simd_sum(dot) * scale;
            \\  if (!metal::isfinite(s)) continue;
            \\  const float nm = metal::max(mx, s);
            \\  const float corr = metal::precise::exp(mx - nm), p = metal::precise::exp(s - nm);
            \\  den = den * corr + p;
            \\  #pragma clang loop unroll(full)
            \\  for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; acc[v] = acc[v] * corr + p * kv[v]; }
            \\  mx = nm;
            \\}
            \\threadgroup float t_acc[NSG * D_CAP];
            \\threadgroup float t_mx[NSG], t_den[NSG];
            \\#pragma clang loop unroll(full)
            \\for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; t_acc[sg * D + lane * V + v] = acc[v]; }
            \\if (lane == 0) { t_mx[sg] = mx; t_den[sg] = den; }
            \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        ;
    }
    pub const ATTN_DEC_BODY = attnDecBody(false);
    pub const ATTN_DEC_PACKED_BODY = attnDecBody(true);
    pub const UNROPE_HEADER =
        \\template <typename OT, typename P>
        \\inline OT dsv41_unrope(OT v, int d, int pos, P freqs, int RD, int D) {
        \\  #pragma clang fp contract(off)
        \\  const float pv = metal::simd_shuffle_xor(float(v), ushort(1));
        \\  if (RD == 0 || d < D - RD) return v;
        \\  const bool even = (d - (D - RD)) % 2 == 0;
        \\  const float x1 = even ? float(v) : pv, x2 = even ? pv : float(v);
        \\  const float theta = float(pos) * freqs[(d - (D - RD)) / 2];
        \\  const float cs = metal::precise::cos(theta), sn = -metal::precise::sin(theta);
        \\  return OT(even ? x1 * cs - x2 * sn : x1 * sn + x2 * cs);
        \\}
    ;
    pub const HEAD_AT_HEADER =
        \\// Head h of row i among L rows: `[L, H]`, or grouped `[OG, L, H / OG]` as an output projection's banks read it.
        \\inline size_t dsv41_head_at(int i, int h, int H, int L, int OG) {
        \\  if (OG == 0) return size_t(i) * H + h;
        \\  const int per = H / metal::max(OG, 1);
        \\  return (size_t(h / per) * L + i) * per + h % per;
        \\}
    ;
    pub const HEADS_HEADER = qat_mod.QAT_HEADER ++ UNROPE_HEADER ++ VEC_LOAD_HEADER ++
        \\template <typename OT>
        \\inline OT dsv41_fp8_store(OT v) {
        \\  #pragma clang fp contract(off)
        \\  #pragma clang fp reassociate(off)
        \\  const float s = qat_scale<0>(metal::simd_max(metal::fabs(float(v))));
        \\  return static_cast<OT>(qat_round<0>(float(v), s));
        \\}
    ++ "\n" ++ HEAD_AT_HEADER;
    pub const ATTN_SPLIT_TAIL =
        \\float M = -INFINITY, l = 0.0f, w[NSG];
        \\for (int g = 0; g < NSG; ++g) if (t_den[g] > 0.0f && metal::isfinite(t_mx[g])) M = metal::max(M, t_mx[g]);
        \\const bool m_fin = metal::isfinite(M);
        \\for (int g = 0; g < NSG; ++g) {
        \\  w[g] = (t_den[g] > 0.0f && m_fin && metal::isfinite(t_mx[g])) ? metal::precise::exp(t_mx[g] - M) : 0.0f;
        \\  if (w[g] > 0.0f) l += t_den[g] * w[g];
        \\}
        \\const size_t base = (size_t(i) * H + h) * S + sp;
        \\for (int d = sg * 32 + lane; d < D; d += NSG * 32) {
        \\  float o = 0.0f;
        \\  for (int g = 0; g < NSG; ++g) if (w[g] > 0.0f) o += t_acc[g * D + d] * w[g];
        \\  pacc[base * D + d] = o;
        \\}
        \\if (sg == 0 && lane == 0) { pm[base] = M; pl[base] = l; }
    ;
    pub const ATTN_SPLIT_SOURCE = ATTN_DEC_BODY ++ ATTN_SPLIT_TAIL;
    pub const ATTN_SPLIT_PACKED_SOURCE = ATTN_DEC_PACKED_BODY ++ ATTN_SPLIT_TAIL;
    pub const ATTN_EPI_HEADER = qat_mod.QAT_HEADER ++
        \\template <typename T>
        \\inline void dsv41_rope_pair(thread float& a, thread float& b, int pos, float freq) {
        \\  #pragma clang fp contract(off)
        \\  const float theta = float(pos) * freq;
        \\  const float cs = metal::precise::cos(theta), sn = -metal::precise::sin(theta);
        \\  const float x1 = a, x2 = b;
        \\  a = float(T(x1 * cs - x2 * sn));
        \\  b = float(T(x1 * sn + x2 * cs));
        \\}
        \\inline void dsv41_qat_scale0_pair(float amax, thread float& sc, thread float& inv_sc) {
        \\  const float v = metal::max(amax, 1e-4f) * (1.0f / 448.0f);
        \\  const uint b = as_type<uint>(v);
        \\  const int e = metal::clamp(int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0) + 127, 1, 254);
        \\  sc = as_type<float>(uint(e) << 23);
        \\  inv_sc = (e < 254) ? as_type<float>(uint(254 - e) << 23) : (1.0f / sc);
        \\}
        \\inline float4 dsv41_qat_round0_f4(float4 v, float s, float inv_s) {
        \\  const float4 t = metal::clamp(v * inv_s, float4(-448.0f), float4(448.0f));
        \\  const float4 a = metal::fabs(t);
        \\  const int4 e = metal::max(int4((as_type<uint4>(a) >> uint4(23)) & uint4(0xFFu)) - int4(127), int4(-6));
        \\  const float4 step = as_type<float4>(uint4(e + int4(124)) << uint4(23));
        \\  const float4 inv_step = as_type<float4>(uint4(int4(130) - e) << uint4(23));
        \\  const float4 r = metal::select(metal::min(metal::rint(a * inv_step) * step, float4(448.0f)), float4(0.0f), a == float4(0.0f));
        \\  return metal::copysign(r, t) * s;
        \\}
        \\template <typename OT>
        \\inline metal::vec<OT, 4> dsv41_qat_round0_vec4(float4 v, float s, float inv_s) {
        \\  const float4 o = dsv41_qat_round0_f4(v, s, inv_s);
        \\  return metal::vec<OT, 4>(static_cast<OT>(o[0]), static_cast<OT>(o[1]), static_cast<OT>(o[2]), static_cast<OT>(o[3]));
        \\}
        \\
    ;
    pub const ATTN_NAX_HEADER = metal_def.NAX_HEADER ++ "\n" ++ VEC_LOAD_HEADER;
    pub const ATTN_NAX_LOAD_ROWS =
        \\  auto kv_row = [&](int src) {
        \\    return src >= 0 ? keys + size_t(src) * D : (src < -1 ? comp + size_t(-2 - src) * D : nullptr);
        \\  };
        \\  const auto row0 = kv_row(source_row(int(nr0))), row1 = kv_row(source_row(int(nr0) + 8));
    ++ "\n" ++ ATTN_NAX_LOAD_FRAGMENT;
    pub const ATTN_NAX_LOAD_FRAGMENT =
        \\  T kf[QS_CAP][16];
        \\  #pragma clang loop unroll(full)
        \\  for (int ks = 0; ks < QS_CAP; ++ks) {
        \\    if (ks >= QS) break;
        \\    const int kd = d0 + ks * 32 + int(nc0);
        \\    const auto zero = metal::vec<T, 4>(T(0));
        \\    const auto k0 = row0 ? dsv41_ld4(row0 + kd) : zero;
        \\    const auto k1 = row1 ? dsv41_ld4(row1 + kd) : zero;
        \\    const auto k2 = row0 ? dsv41_ld4(row0 + kd + 16) : zero;
        \\    const auto k3 = row1 ? dsv41_ld4(row1 + kd + 16) : zero;
        \\    kf[ks][0] = k0[0]; kf[ks][1] = k0[1]; kf[ks][2] = k0[2]; kf[ks][3] = k0[3];
        \\    kf[ks][4] = k1[0]; kf[ks][5] = k1[1]; kf[ks][6] = k1[2]; kf[ks][7] = k1[3];
        \\    kf[ks][8] = k2[0]; kf[ks][9] = k2[1]; kf[ks][10] = k2[2]; kf[ks][11] = k2[3];
        \\    kf[ks][12] = k3[0]; kf[ks][13] = k3[1]; kf[ks][14] = k3[2]; kf[ks][15] = k3[3];
        \\  }
    ;
    pub const ATTN_NAX_FP4_HELPER =
        \\inline half dsv41_e4m3_half(uint b) {
        \\  const uint e = (b >> 3) & 15u, m = b & 7u;
        \\  return e == 0u ? half(m) * half(0.001953125f) : as_type<half>(ushort(((e + 8u) << 10) | (m << 7)));
        \\}
        \\inline half4 dsv41_e2m1_half4(ushort p) {
        \\  const ushort4 nib = ushort4(p, p >> 4, p >> 8, p >> 12);
        \\  const ushort4 mag = nib & ushort4(7u);
        \\  const ushort4 lo = metal::select(ushort4(0x3800u) + (mag << ushort4(9u)), mag * ushort4(0x3800u), mag < ushort4(2u));
        \\  return as_type<half4>(lo | ((nib & ushort4(8u)) << ushort4(12u)));
        \\}
    ;
    pub const ATTN_NAX_LOAD_FP4 =
        \\  const int src0 = source_row(int(nr0)), src1 = source_row(int(nr0) + 8);
        \\  T kf[QS_CAP][16];
        \\  #pragma clang loop unroll(full)
        \\  for (int ks = 0; ks < QS_CAP; ++ks) {
        \\    if (ks >= QS) break;
        \\    const int kd = d0 + ks * 32 + int(nc0);
        \\    metal::vec<T, 4> k0 = metal::vec<T, 4>(T(0)), k2 = metal::vec<T, 4>(T(0));
        \\    if (src0 < -1) {
        \\      const size_t r0 = size_t(-2 - src0);
        \\      const ushort p0 = dsv41_ld_u16(ccodes + r0 * (D / 2) + kd / 2);
        \\      const ushort p2 = dsv41_ld_u16(ccodes + r0 * (D / 2) + (kd + 16) / 2);
        \\      if (MODE == 2) {
        \\        half sc0, sc2;
        \\        if (G == 16) {
        \\          const ushort sp_b = dsv41_ld_u16(cscales + r0 * (D / 16) + (d0 + ks * 32) / 16);
        \\          sc0 = dsv41_e4m3_half(sp_b & 255u);
        \\          sc2 = dsv41_e4m3_half(sp_b >> 8);
        \\        } else {
        \\          sc0 = dsv41_e4m3_half(uint(cscales[r0 * (D / G) + kd / G]));
        \\          sc2 = (G >= 32) ? sc0 : dsv41_e4m3_half(uint(cscales[r0 * (D / G) + (kd + 16) / G]));
        \\        }
        \\        const half4 h0 = dsv41_e2m1_half4(p0) * sc0;
        \\        const half4 h2 = dsv41_e2m1_half4(p2) * sc2;
        \\        k0 = metal::vec<T, 4>(static_cast<T>(h0[0]), static_cast<T>(h0[1]), static_cast<T>(h0[2]), static_cast<T>(h0[3]));
        \\        k2 = metal::vec<T, 4>(static_cast<T>(h2[0]), static_cast<T>(h2[1]), static_cast<T>(h2[2]), static_cast<T>(h2[3]));
        \\      } else {
        \\        const float sc0 = scale_of(uint(cscales[r0 * (D / G) + kd / G]), MODE);
        \\        const float sc2 = (G >= 32) ? sc0 : scale_of(uint(cscales[r0 * (D / G) + (kd + 16) / G]), MODE);
        \\        const float4 f0 = float4(dsv41_e2m1_half4(p0)) * sc0;
        \\        const float4 f2 = float4(dsv41_e2m1_half4(p2)) * sc2;
        \\        k0 = metal::vec<T, 4>(static_cast<T>(f0[0]), static_cast<T>(f0[1]), static_cast<T>(f0[2]), static_cast<T>(f0[3]));
        \\        k2 = metal::vec<T, 4>(static_cast<T>(f2[0]), static_cast<T>(f2[1]), static_cast<T>(f2[2]), static_cast<T>(f2[3]));
        \\      }
        \\    } else if (src0 >= 0) {
        \\      const size_t k_off = size_t(src0) * D + kd;
        \\      k0 = dsv41_ld4(keys + k_off);
        \\      k2 = dsv41_ld4(keys + k_off + 16);
        \\    }
        \\    metal::vec<T, 4> k1 = metal::vec<T, 4>(T(0)), k3 = metal::vec<T, 4>(T(0));
        \\    if (src1 < -1) {
        \\      const size_t r1 = size_t(-2 - src1);
        \\      const ushort p1 = dsv41_ld_u16(ccodes + r1 * (D / 2) + kd / 2);
        \\      const ushort p3 = dsv41_ld_u16(ccodes + r1 * (D / 2) + (kd + 16) / 2);
        \\      if (MODE == 2) {
        \\        half sc1, sc3;
        \\        if (G == 16) {
        \\          const ushort sp_b = dsv41_ld_u16(cscales + r1 * (D / 16) + (d0 + ks * 32) / 16);
        \\          sc1 = dsv41_e4m3_half(sp_b & 255u);
        \\          sc3 = dsv41_e4m3_half(sp_b >> 8);
        \\        } else {
        \\          sc1 = dsv41_e4m3_half(uint(cscales[r1 * (D / G) + kd / G]));
        \\          sc3 = (G >= 32) ? sc1 : dsv41_e4m3_half(uint(cscales[r1 * (D / G) + (kd + 16) / G]));
        \\        }
        \\        const half4 h1 = dsv41_e2m1_half4(p1) * sc1;
        \\        const half4 h3 = dsv41_e2m1_half4(p3) * sc3;
        \\        k1 = metal::vec<T, 4>(static_cast<T>(h1[0]), static_cast<T>(h1[1]), static_cast<T>(h1[2]), static_cast<T>(h1[3]));
        \\        k3 = metal::vec<T, 4>(static_cast<T>(h3[0]), static_cast<T>(h3[1]), static_cast<T>(h3[2]), static_cast<T>(h3[3]));
        \\      } else {
        \\        const float sc1 = scale_of(uint(cscales[r1 * (D / G) + kd / G]), MODE);
        \\        const float sc3 = (G >= 32) ? sc1 : scale_of(uint(cscales[r1 * (D / G) + (kd + 16) / G]), MODE);
        \\        const float4 f1 = float4(dsv41_e2m1_half4(p1)) * sc1;
        \\        const float4 f3 = float4(dsv41_e2m1_half4(p3)) * sc3;
        \\        k1 = metal::vec<T, 4>(static_cast<T>(f1[0]), static_cast<T>(f1[1]), static_cast<T>(f1[2]), static_cast<T>(f1[3]));
        \\        k3 = metal::vec<T, 4>(static_cast<T>(f3[0]), static_cast<T>(f3[1]), static_cast<T>(f3[2]), static_cast<T>(f3[3]));
        \\      }
        \\    } else if (src1 >= 0) {
        \\      const size_t k_off = size_t(src1) * D + kd;
        \\      k1 = dsv41_ld4(keys + k_off);
        \\      k3 = dsv41_ld4(keys + k_off + 16);
        \\    }
        \\    kf[ks][0] = k0[0]; kf[ks][1] = k0[1]; kf[ks][2] = k0[2]; kf[ks][3] = k0[3];
        \\    kf[ks][4] = k1[0]; kf[ks][5] = k1[1]; kf[ks][6] = k1[2]; kf[ks][7] = k1[3];
        \\    kf[ks][8] = k2[0]; kf[ks][9] = k2[1]; kf[ks][10] = k2[2]; kf[ks][11] = k2[3];
        \\    kf[ks][12] = k3[0]; kf[ks][13] = k3[1]; kf[ks][14] = k3[2]; kf[ks][15] = k3[3];
        \\  }
    ;
    pub const ATTN_NAX_FP4_LUT_HEADER: [:0]const u8 =
        \\constant half DSV41_E4M3_LUT[128] = {
        \\  0.0h, 0.001953125h, 0.00390625h, 0.005859375h, 0.0078125h, 0.009765625h, 0.01171875h, 0.013671875h,
        \\  0.015625h, 0.017578125h, 0.01953125h, 0.021484375h, 0.0234375h, 0.025390625h, 0.02734375h, 0.029296875h,
        \\  0.03125h, 0.03515625h, 0.0390625h, 0.04296875h, 0.046875h, 0.05078125h, 0.0546875h, 0.05859375h,
        \\  0.0625h, 0.0703125h, 0.078125h, 0.0859375h, 0.09375h, 0.1015625h, 0.109375h, 0.1171875h,
        \\  0.125h, 0.140625h, 0.15625h, 0.171875h, 0.1875h, 0.203125h, 0.21875h, 0.234375h,
        \\  0.25h, 0.28125h, 0.3125h, 0.34375h, 0.375h, 0.40625h, 0.4375h, 0.46875h,
        \\  0.5h, 0.5625h, 0.625h, 0.6875h, 0.75h, 0.8125h, 0.875h, 0.9375h,
        \\  1.0h, 1.125h, 1.25h, 1.375h, 1.5h, 1.625h, 1.75h, 1.875h,
        \\  2.0h, 2.25h, 2.5h, 2.75h, 3.0h, 3.25h, 3.5h, 3.75h,
        \\  4.0h, 4.5h, 5.0h, 5.5h, 6.0h, 6.5h, 7.0h, 7.5h,
        \\  8.0h, 9.0h, 10.0h, 11.0h, 12.0h, 13.0h, 14.0h, 15.0h,
        \\  16.0h, 18.0h, 20.0h, 22.0h, 24.0h, 26.0h, 28.0h, 30.0h,
        \\  32.0h, 36.0h, 40.0h, 44.0h, 48.0h, 52.0h, 56.0h, 60.0h,
        \\  64.0h, 72.0h, 80.0h, 88.0h, 96.0h, 104.0h, 112.0h, 120.0h,
        \\  128.0h, 144.0h, 160.0h, 176.0h, 192.0h, 208.0h, 224.0h, 240.0h,
        \\  256.0h, 288.0h, 320.0h, 352.0h, 384.0h, 416.0h, 448.0h, 480.0h
        \\};
        \\#define DSV41_E2_ROW(HI) \
        \\  half2( 0.0h, HI), half2( 0.5h, HI), half2( 1.0h, HI), half2( 1.5h, HI), \
        \\  half2( 2.0h, HI), half2( 3.0h, HI), half2( 4.0h, HI), half2( 6.0h, HI), \
        \\  half2(-0.0h, HI), half2(-0.5h, HI), half2(-1.0h, HI), half2(-1.5h, HI), \
        \\  half2(-2.0h, HI), half2(-3.0h, HI), half2(-4.0h, HI), half2(-6.0h, HI)
        \\constant half2 DSV41_E2M1_PAIR_LUT[256] = {
        \\  DSV41_E2_ROW( 0.0h), DSV41_E2_ROW( 0.5h), DSV41_E2_ROW( 1.0h), DSV41_E2_ROW( 1.5h),
        \\  DSV41_E2_ROW( 2.0h), DSV41_E2_ROW( 3.0h), DSV41_E2_ROW( 4.0h), DSV41_E2_ROW( 6.0h),
        \\  DSV41_E2_ROW(-0.0h), DSV41_E2_ROW(-0.5h), DSV41_E2_ROW(-1.0h), DSV41_E2_ROW(-1.5h),
        \\  DSV41_E2_ROW(-2.0h), DSV41_E2_ROW(-3.0h), DSV41_E2_ROW(-4.0h), DSV41_E2_ROW(-6.0h)
        \\};
        \\#undef DSV41_E2_ROW
        \\
    ;
    pub const ATTN_NAX_FP4_PACK_HEADER: [:0]const u8 = qat_mod.PACK_HEADER ++ "\n" ++ ATTN_NAX_FP4_HELPER ++ "\n" ++ ATTN_NAX_FP4_LUT_HEADER;
    pub const DEQUANT_COMP_FP4_SOURCE: [:0]const u8 =
        \\const uint gid = thread_position_in_grid.x;
        \\const uint nc = uint(ccodes_shape[0]);
        \\const uint chunks = uint(D / 32);
        \\const uint total = nc * chunks;
        \\if (gid >= total) return;
        \\const uint row = gid / chunks;
        \\const uint ch = gid % chunks;
        \\const uint4 pk = dsv41_ld_u4(ccodes + size_t(row) * (D / 2) + ch * 16);
        \\uint sb0, sb1, sb2, sb3;
        \\if (G >= 32) {
        \\  sb0 = uint(cscales[size_t(row) * (D / G) + (ch * 32) / G]);
        \\  sb1 = sb0; sb2 = sb0; sb3 = sb0;
        \\} else if (G == 16) {
        \\  const ushort sc2 = dsv41_ld_u16(cscales + size_t(row) * (D / 16) + ch * 2);
        \\  sb0 = sc2 & 255u; sb1 = sb0;
        \\  sb2 = sc2 >> 8; sb3 = sb2;
        \\} else {
        \\  const uint sc4 = dsv41_ld_u32(cscales + size_t(row) * (D / 8) + ch * 4);
        \\  sb0 = sc4 & 255u; sb1 = (sc4 >> 8) & 255u; sb2 = (sc4 >> 16) & 255u; sb3 = sc4 >> 24;
        \\}
        \\auto dec8 = [&](uint w, uint sb) -> metal::vec<T, 8> {
        \\  const half4 q0 = dsv41_e2m1_half4(ushort(w & 0xffffu));
        \\  const half4 q1 = dsv41_e2m1_half4(ushort(w >> 16));
        \\  if (MODE == 2) {
        \\    const half sc = dsv41_e4m3_half(sb);
        \\    const half4 h0 = q0 * sc, h1 = q1 * sc;
        \\    return metal::vec<T, 8>(
        \\      static_cast<T>(h0[0]), static_cast<T>(h0[1]), static_cast<T>(h0[2]), static_cast<T>(h0[3]),
        \\      static_cast<T>(h1[0]), static_cast<T>(h1[1]), static_cast<T>(h1[2]), static_cast<T>(h1[3]));
        \\  } else {
        \\    const float sc = scale_of(sb, MODE);
        \\    const float4 f0 = float4(q0) * sc, f1 = float4(q1) * sc;
        \\    return metal::vec<T, 8>(
        \\      static_cast<T>(f0[0]), static_cast<T>(f0[1]), static_cast<T>(f0[2]), static_cast<T>(f0[3]),
        \\      static_cast<T>(f1[0]), static_cast<T>(f1[1]), static_cast<T>(f1[2]), static_cast<T>(f1[3]));
        \\  }
        \\};
        \\device metal::vec<T, 8>* dst = (device metal::vec<T, 8>*)(out + size_t(row) * D + ch * 32);
        \\dst[0] = dec8(pk.x, sb0);
        \\dst[1] = dec8(pk.y, sb1);
        \\dst[2] = dec8(pk.z, sb2);
        \\dst[3] = dec8(pk.w, sb3);
    ;
    pub const Fp4Scratch = struct {
        pub const correction = 8 * 16 * 32;
        // RoPE uses two 256-float banks. Late SIMD groups can still be reading correction.
        pub const normalization = 512;
    };

    /// Zero-alloca inline softmax + pa load macro shared by `unpack_f16` `MODE == 2` NVFP4 NAX prefill and decode.
    pub const ATTN_NAX_FP4_U16_SOFTMAX_MACROS =
        \\#define DSV41_U16_UNROLL _Pragma("clang loop unroll(full)")
        \\#define DSV41_U16_SOFTMAX_2B18K(S_CT, VALID_MASK, SCALE_EXPR) do { \
        \\  *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0)) * 32 + (int(nc0) ^ sw(int(nr0)))) = \
        \\    float4((S_CT)[0], (S_CT)[1], (S_CT)[2], (S_CT)[3]); \
        \\  *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0) + 8) * 32 + (int(nc0) ^ sw(int(nr0)))) = \
        \\    float4((S_CT)[4], (S_CT)[5], (S_CT)[6], (S_CT)[7]); \
        \\  *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0)) * 32 + ((16 + int(nc0)) ^ sw(int(nr0)))) = \
        \\    float4((S_CT)[8], (S_CT)[9], (S_CT)[10], (S_CT)[11]); \
        \\  *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0) + 8) * 32 + ((16 + int(nc0)) ^ sw(int(nr0)))) = \
        \\    float4((S_CT)[12], (S_CT)[13], (S_CT)[14], (S_CT)[15]); \
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup); \
        \\  float sv[2], tmax = -INFINITY; \
        \\  DSV41_U16_UNROLL \
        \\  for (int jj = 0; jj < 2; ++jj) { \
        \\    const int j = sub + jj * TPH; \
        \\    float v = -INFINITY; \
        \\    if ((((VALID_MASK) >> j) & 1u) != 0u) { \
        \\      float a_sum = 0.0f; \
        \\      DSV41_U16_UNROLL \
        \\      for (int g = 0; g < NSG; ++g) a_sum += sp[(g * HB + hh) * 32 + (j ^ sw(hh))]; \
        \\      v = a_sum * (SCALE_EXPR); \
        \\      if (!metal::isfinite(v)) v = -INFINITY; \
        \\    } \
        \\    sv[jj] = v; tmax = metal::max(tmax, v); \
        \\  } \
        \\  for (int off = TPH / 2; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off))); \
        \\  const float mn = metal::max(m, tmax); \
        \\  const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f; \
        \\  float psum = 0.0f; \
        \\  DSV41_U16_UNROLL \
        \\  for (int jj = 0; jj < 2; ++jj) { \
        \\    const int j = sub + jj * TPH; \
        \\    const float p = (sv[jj] > -INFINITY) ? metal::exp2(sv[jj] - mn) : 0.0f; \
        \\    psum += p; \
        \\    pf_h[hh * 32 + (j ^ sw(hh))] = half(p * DSV41_V_SHIFT); \
        \\  } \
        \\  for (int off = TPH / 2; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off)); \
        \\  lsum = lsum * corr + psum; \
        \\  m = mn; \
        \\  if (sub == 0) cr[hh] = corr; \
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup); \
        \\  const float cr0 = cr[int(nr0)], cr1 = cr[int(nr0) + 8]; \
        \\  if (metal::simd_any(cr0 != 1.0f || cr1 != 1.0f)) { \
        \\    DSV41_U16_UNROLL \
        \\    for (int h = 0; h < 2; ++h) { \
        \\      DSV41_U16_UNROLL \
        \\      for (int j = 0; j < 4; ++j) { \
        \\        of0[8 * h + j] *= cr0; of0[8 * h + 4 + j] *= cr1; \
        \\        if (QS > 1) { of1[8 * h + j] *= cr0; of1[8 * h + 4 + j] *= cr1; } \
        \\      } \
        \\    } \
        \\  } \
        \\  const half4 h00 = *(const threadgroup half4*)(pf_h + int(nr0) * 32 + (int(nc0) ^ sw(int(nr0)))); \
        \\  const half4 h01 = *(const threadgroup half4*)(pf_h + (int(nr0) + 8) * 32 + (int(nc0) ^ sw(int(nr0)))); \
        \\  const half4 h10 = *(const threadgroup half4*)(pf_h + int(nr0) * 32 + ((16 + int(nc0)) ^ sw(int(nr0)))); \
        \\  const half4 h11 = *(const threadgroup half4*)(pf_h + (int(nr0) + 8) * 32 + ((16 + int(nc0)) ^ sw(int(nr0)))); \
        \\  DSV41_U16_UNROLL \
        \\  for (int j = 0; j < 4; ++j) { \
        \\    pa[j] = h00[j]; pa[4 + j] = h01[j]; pa[8 + j] = h10[j]; pa[12 + j] = h11[j]; \
        \\  } \
        \\} while (0)
        \\
    ;
    /// `unpack_f16` `MODE == 2` (`NVFP4 E2M1 x E4M3 -> half` bit-exact) 1-pass `half x half` NAX `KT=32` body.
    /// Zero `alloca` (macro softmax/epilogue), `QSAFE` prologue rescale (`|Q| > 16384 -> 16384`),
    /// `KSAFE` window-tile power-of-2 rescale (`|u| > 32768 -> <=16384`), `17,472 B` TG.
    pub fn attnNaxFp4U16Source(comptime is_decode: bool, comptime split_k: bool, comptime use_fc: bool, comptime is_span: bool) [:0]const u8 {
        return "if (MODE == 2) {\n" ++ ATTN_NAX_FP4_U16_SOFTMAX_MACROS ++
            \\  const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
            \\  const ushort lane = thread_index_in_simdgroup;
            \\  const int l = int(threadgroup_position_in_grid.y), h0 = int(threadgroup_position_in_grid.x) * HB;
            \\  const int H = q_shape[1];
            \\  constexpr int NT = NSG * 32, TPH = NT / HB;
            \\  const int DS = D / NSG, QS = DS / 32;
            \\  const int d0 = int(sg) * DS;
            \\  const int hh = int(tid) / TPH, sub = int(tid) % TPH;
            \\  const short nr0 = sushi_nax_r(lane, 0), nc0 = sushi_nax_c(lane, 0);
            \\  const short fcol = short(nc0 * 2);
            \\  auto sw = [](int r) { return (r & 1) << 4; };
            \\  constexpr int correction_offset =
        ++ std.fmt.comptimePrint("{d}", .{Fp4Scratch.correction}) ++
            \\;
            \\  static_assert(correction_offset == NSG * HB * 32, "unexpected FP4 tile");
            \\  threadgroup float sp[correction_offset + HB];
            \\  threadgroup float* cr = sp + correction_offset;
            \\  threadgroup half pf_h[HB * 32];
            \\  constexpr float LOG2E = 1.4426950408889634f;
            \\  constexpr float INV_LOG2E = 0.6931471805599453f;
            \\  constexpr float DSV41_V_SHIFT = 128.0f;
            \\  constexpr float DSV41_INV_V_SHIFT = 0.0078125f;
            \\
        ++ (if (is_decode)
            \\  const int p0 = meta[0], K = meta[2], window = meta[3], cap = meta[4], nc = meta[5];
            \\  const int pos = p0 + l;
            \\  const int lo = metal::max(0, pos - window + 1);
            \\  const int nw = (window > 0 && pos >= lo) ? (pos - lo + 1) : 0;
            \\  const int Ki = meta[6] > 0 ? metal::min(K, (pos + 1) / meta[6]) : K;
            \\  const int S = int(threadgroups_per_grid.z), sp_idx = int(threadgroup_position_in_grid.z);
            \\  const int chunk = (nw + Ki + S - 1) / S;
            \\  const int t_lo = sp_idx * chunk, t_hi = metal::min(nw + Ki, t_lo + chunk);
            \\  const auto keys = ring;
            \\
        else
            \\  const int wp = meta[0], window = meta[1], K = meta[2], nc = meta[3];
            \\  const int c1 = wp + l, c0 = metal::max(0, c1 - window + 1);
            \\  const int nw = (window > 0 && c1 >= c0) ? (c1 - c0 + 1) : 0;
            \\  const int pos = meta[4] + l;
            \\  const int t_lo = 0, t_hi = nw + K;
            \\  const int Ki = K;
            \\
        ) ++ (if (split_k)
            \\  float m = -INFINITY, lsum = 0.0f;
            \\
        else if (use_fc)
            \\  const float sink_val = sushi_fc_ld(sink, h0 + hh, ST_DT) * LOG2E;
            \\  const bool sink_fin = metal::isfinite(sink_val);
            \\  float m = sink_fin ? sink_val : -INFINITY, lsum = sink_fin ? 1.0f : 0.0f;
            \\
        else
            \\  const float sink_val = float(sink[h0 + hh]) * LOG2E;
            \\  const bool sink_fin = metal::isfinite(sink_val);
            \\  float m = sink_fin ? sink_val : -INFINITY, lsum = sink_fin ? 1.0f : 0.0f;
            \\
        ) ++
            \\  float scale_hh = scal[0] * LOG2E;
            \\  constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
            \\  mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
            \\  auto qa0 = qk_op.template get_left_input_cooperative_tensor<half, half, float>();
            \\  auto qa1 = qk_op.template get_left_input_cooperative_tensor<half, half, float>();
            \\  auto kb = qk_op.template get_right_input_cooperative_tensor<half, half, float>();
            \\  using qa_t = metal::remove_addrspace_t<decltype(qa0)>;
            \\  using kb_t = metal::remove_addrspace_t<decltype(kb)>;
            \\  {
            \\    const auto zq8 = metal::vec<T, 8>(T(0));
            \\    const device T* qp0 = q + (size_t(l) * H + h0 + int(nr0)) * D + d0 + int(fcol);
            \\    const device T* qp1 = q + (size_t(l) * H + h0 + int(nr0) + 8) * D + d0 + int(fcol);
            \\    const auto a00 = dsv41_ld8(qp0), a01 = dsv41_ld8(qp1);
            \\    const auto a10 = (QS > 1) ? dsv41_ld8(qp0 + 32) : zq8;
            \\    const auto a11 = (QS > 1) ? dsv41_ld8(qp1 + 32) : zq8;
            \\    float m0 = 0.0f, m1 = 0.0f;
            \\    #pragma clang loop unroll(full)
            \\    for (int j = 0; j < 8; ++j) {
            \\      m0 = metal::max(m0, metal::abs(float(a00[j])));
            \\      m1 = metal::max(m1, metal::abs(float(a01[j])));
            \\      if (QS > 1) {
            \\        m0 = metal::max(m0, metal::abs(float(a10[j])));
            \\        m1 = metal::max(m1, metal::abs(float(a11[j])));
            \\      }
            \\    }
            \\    m0 = metal::max(m0, metal::simd_shuffle_xor(m0, ushort(1)));
            \\    m0 = metal::max(m0, metal::simd_shuffle_xor(m0, ushort(8)));
            \\    m1 = metal::max(m1, metal::simd_shuffle_xor(m1, ushort(1)));
            \\    m1 = metal::max(m1, metal::simd_shuffle_xor(m1, ushort(8)));
            \\    if (nc0 == 0) {
            \\      sp[int(sg) * 16 + int(nr0)] = m0;
            \\      sp[int(sg) * 16 + int(nr0) + 8] = m1;
            \\    }
            \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\    if (tid < 16u) {
            \\      float mx = 0.0f;
            \\      #pragma clang loop unroll(full)
            \\      for (int g = 0; g < NSG; ++g) mx = metal::max(mx, sp[g * 16 + int(tid)]);
            \\      const bool ov = (mx > 16384.0f) && metal::isfinite(mx);
            \\      sp[128 + int(tid)] = ov ? (16384.0f / mx) : 1.0f;
            \\      sp[144 + int(tid)] = ov ? (mx / 16384.0f) : 1.0f;
            \\    }
            \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\    const float qs0 = sp[128 + int(nr0)], qs1 = sp[128 + int(nr0) + 8];
            \\    scale_hh = (scal[0] * LOG2E) * sp[144 + hh];
            \\    #pragma clang loop unroll(full)
            \\    for (int j = 0; j < 4; ++j) {
            \\      qa0[j] = half(float(a00[j]) * qs0); qa0[4 + j] = half(float(a01[j]) * qs1);
            \\      qa0[8 + j] = half(float(a00[4 + j]) * qs0); qa0[12 + j] = half(float(a01[4 + j]) * qs1);
            \\      if (QS > 1) {
            \\        qa1[j] = half(float(a10[j]) * qs0); qa1[4 + j] = half(float(a11[j]) * qs1);
            \\        qa1[8 + j] = half(float(a10[4 + j]) * qs0); qa1[12 + j] = half(float(a11[4 + j]) * qs1);
            \\      }
            \\    }
            \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\  }
            \\  constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
            \\  mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
            \\  auto pa = pv_op.template get_left_input_cooperative_tensor<half, half, float>();
            \\  auto vb = pv_op.template get_right_input_cooperative_tensor<half, half, float>();
            \\  auto of0 = pv_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(vb)>, float>();
            \\  auto of1 = pv_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(vb)>, float>();
            \\  #pragma clang loop unroll(full)
            \\  for (int i = 0; i < 16; ++i) { of0[i] = 0.0f; if (QS > 1) of1[i] = 0.0f; }
            \\  const int kd0 = d0 + int(fcol), kd1 = d0 + 32 + int(fcol);
            \\  const uint g0 = uint(kd0) / uint(G), g1 = (QS > 1) ? (uint(kd1) / uint(G)) : 0u;
            \\  const int win_hi = metal::min(t_hi, nw);
            \\  if (t_lo < win_hi) {
            \\    const auto z8 = metal::vec<T, 8>(T(0));
            \\    for (int t0 = t_lo; t0 < win_hi; t0 += 32) {
            \\      const int rem = win_hi - t0;
            \\      const uint valid_mask = rem >= 32 ? 0xffffffffu : ((1u << uint(rem)) - 1u);
            \\      const int k0 = t0 + int(nr0), k1 = k0 + 8, k2 = k0 + 16, k3 = k0 + 24;
            \\
        ++ (if (is_decode)
            \\      const size_t ro0 = (k0 < win_hi) ? size_t((lo + k0) % cap) * D : 0u;
            \\      const size_t ro1 = (k1 < win_hi) ? size_t((lo + k1) % cap) * D : 0u;
            \\      const size_t ro2 = (k2 < win_hi) ? size_t((lo + k2) % cap) * D : 0u;
            \\      const size_t ro3 = (k3 < win_hi) ? size_t((lo + k3) % cap) * D : 0u;
            \\
        else
            \\      const size_t ro0 = (k0 < win_hi) ? size_t(c0 + k0) * D : 0u;
            \\      const size_t ro1 = (k1 < win_hi) ? size_t(c0 + k1) * D : 0u;
            \\      const size_t ro2 = (k2 < win_hi) ? size_t(c0 + k2) * D : 0u;
            \\      const size_t ro3 = (k3 < win_hi) ? size_t(c0 + k3) * D : 0u;
            \\
        ) ++
            \\      const auto u00 = k0 < win_hi ? dsv41_ld8(keys + ro0 + kd0) : z8;
            \\      const auto u01 = k1 < win_hi ? dsv41_ld8(keys + ro1 + kd0) : z8;
            \\      const auto u02 = k2 < win_hi ? dsv41_ld8(keys + ro2 + kd0) : z8;
            \\      const auto u03 = k3 < win_hi ? dsv41_ld8(keys + ro3 + kd0) : z8;
            \\      const auto u10 = (QS > 1 && k0 < win_hi) ? dsv41_ld8(keys + ro0 + kd1) : z8;
            \\      const auto u11 = (QS > 1 && k1 < win_hi) ? dsv41_ld8(keys + ro1 + kd1) : z8;
            \\      const auto u12 = (QS > 1 && k2 < win_hi) ? dsv41_ld8(keys + ro2 + kd1) : z8;
            \\      const auto u13 = (QS > 1 && k3 < win_hi) ? dsv41_ld8(keys + ro3 + kd1) : z8;
            \\      float lm0 = 0.0f, lm1 = 0.0f;
            \\      #pragma clang loop unroll(full)
            \\      for (int j = 0; j < 8; ++j) {
            \\        const float v0 = float(u00[j]), v1 = float(u01[j]), v2 = float(u02[j]), v3 = float(u03[j]);
            \\        if (metal::isfinite(v0)) lm0 = metal::max(lm0, metal::abs(v0));
            \\        if (metal::isfinite(v1)) lm0 = metal::max(lm0, metal::abs(v1));
            \\        if (metal::isfinite(v2)) lm0 = metal::max(lm0, metal::abs(v2));
            \\        if (metal::isfinite(v3)) lm0 = metal::max(lm0, metal::abs(v3));
            \\        if (QS > 1) {
            \\          const float w0 = float(u10[j]), w1 = float(u11[j]), w2 = float(u12[j]), w3 = float(u13[j]);
            \\          if (metal::isfinite(w0)) lm1 = metal::max(lm1, metal::abs(w0));
            \\          if (metal::isfinite(w1)) lm1 = metal::max(lm1, metal::abs(w1));
            \\          if (metal::isfinite(w2)) lm1 = metal::max(lm1, metal::abs(w2));
            \\          if (metal::isfinite(w3)) lm1 = metal::max(lm1, metal::abs(w3));
            \\        }
            \\      }
            \\      lm0 = metal::simd_max(lm0);
            \\      const bool k_ov0 = (lm0 > 32768.0f) && metal::isfinite(lm0);
            \\      const float e0 = k_ov0 ? metal::floor(14.0f - metal::log2(lm0)) : 0.0f;
            \\      const float ks0 = k_ov0 ? metal::exp2(e0) : 1.0f;
            \\      const float inv_ks0 = k_ov0 ? metal::exp2(-e0) : 1.0f;
            \\      float ks1 = 1.0f, inv_ks1 = 1.0f;
            \\      bool k_ov1 = false;
            \\      if (QS > 1) {
            \\        lm1 = metal::simd_max(lm1);
            \\        k_ov1 = (lm1 > 32768.0f) && metal::isfinite(lm1);
            \\        const float e1 = k_ov1 ? metal::floor(14.0f - metal::log2(lm1)) : 0.0f;
            \\        ks1 = k_ov1 ? metal::exp2(e1) : 1.0f;
            \\        inv_ks1 = k_ov1 ? metal::exp2(-e1) : 1.0f;
            \\      }
            \\      threadgroup float* sv_sp = sp + int(sg) * 512 + int(lane) * 16;
            \\      auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
            \\      #pragma clang loop unroll(full)
            \\      for (int i = 0; i < 16; ++i) s_ct[i] = 0.0f;
            \\      #pragma clang loop unroll(full)
            \\      for (int j = 0; j < 4; ++j) {
            \\        kb[j] = half(float(u00[j]) * ks0); kb[4 + j] = half(float(u01[j]) * ks0);
            \\        kb[8 + j] = half(float(u02[j]) * ks0); kb[12 + j] = half(float(u03[j]) * ks0);
            \\        kb[16 + j] = half(float(u00[4 + j]) * ks0); kb[20 + j] = half(float(u01[4 + j]) * ks0);
            \\        kb[24 + j] = half(float(u02[4 + j]) * ks0); kb[28 + j] = half(float(u03[4 + j]) * ks0);
            \\      }
            \\      qk_op.run(qa0, kb, s_ct);
            \\      if (k_ov0) {
            \\        #pragma clang loop unroll(full)
            \\        for (int i = 0; i < 16; ++i) s_ct[i] *= inv_ks0;
            \\      }
            \\      if (QS > 1) {
            \\        #pragma clang loop unroll(full)
            \\        for (int j = 0; j < 4; ++j) {
            \\          kb[j] = half(float(u10[j]) * ks1); kb[4 + j] = half(float(u11[j]) * ks1);
            \\          kb[8 + j] = half(float(u12[j]) * ks1); kb[12 + j] = half(float(u13[j]) * ks1);
            \\          kb[16 + j] = half(float(u10[4 + j]) * ks1); kb[20 + j] = half(float(u11[4 + j]) * ks1);
            \\          kb[24 + j] = half(float(u12[4 + j]) * ks1); kb[28 + j] = half(float(u13[4 + j]) * ks1);
            \\        }
            \\        if (k_ov1) {
            \\          #pragma clang loop unroll(full)
            \\          for (int i = 0; i < 16; ++i) { sv_sp[i] = s_ct[i]; s_ct[i] = 0.0f; }
            \\          qk_op.run(qa1, kb, s_ct);
            \\          #pragma clang loop unroll(full)
            \\          for (int i = 0; i < 16; ++i) s_ct[i] = sv_sp[i] + s_ct[i] * inv_ks1;
            \\          metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\        } else {
            \\          qk_op.run(qa1, kb, s_ct);
            \\        }
            \\      }
            \\      DSV41_U16_SOFTMAX_2B18K(s_ct, valid_mask, scale_hh);
            \\      #pragma clang loop unroll(full)
            \\      for (int j = 0; j < 4; ++j) {
            \\        vb[0 + j]  = half(float(u00[j]) * ks0); vb[8 + j]  = half(float(u00[4 + j]) * ks0);
            \\        vb[4 + j]  = half(float(u01[j]) * ks0); vb[12 + j] = half(float(u01[4 + j]) * ks0);
            \\        vb[16 + j] = half(float(u02[j]) * ks0); vb[24 + j] = half(float(u02[4 + j]) * ks0);
            \\        vb[20 + j] = half(float(u03[j]) * ks0); vb[28 + j] = half(float(u03[4 + j]) * ks0);
            \\      }
            \\      if (k_ov0) {
            \\        #pragma clang loop unroll(full)
            \\        for (int i = 0; i < 16; ++i) { sv_sp[i] = of0[i]; of0[i] = 0.0f; }
            \\        pv_op.run(pa, vb, of0);
            \\        #pragma clang loop unroll(full)
            \\        for (int i = 0; i < 16; ++i) of0[i] = sv_sp[i] + of0[i] * inv_ks0;
            \\        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\      } else {
            \\        pv_op.run(pa, vb, of0);
            \\      }
            \\      if (QS > 1) {
            \\        #pragma clang loop unroll(full)
            \\        for (int j = 0; j < 4; ++j) {
            \\          vb[0 + j]  = half(float(u10[j]) * ks1); vb[8 + j]  = half(float(u10[4 + j]) * ks1);
            \\          vb[4 + j]  = half(float(u11[j]) * ks1); vb[12 + j] = half(float(u11[4 + j]) * ks1);
            \\          vb[16 + j] = half(float(u12[j]) * ks1); vb[24 + j] = half(float(u12[4 + j]) * ks1);
            \\          vb[20 + j] = half(float(u13[j]) * ks1); vb[28 + j] = half(float(u13[4 + j]) * ks1);
            \\        }
            \\        if (k_ov1) {
            \\          #pragma clang loop unroll(full)
            \\          for (int i = 0; i < 16; ++i) { sv_sp[i] = of1[i]; of1[i] = 0.0f; }
            \\          pv_op.run(pa, vb, of1);
            \\          #pragma clang loop unroll(full)
            \\          for (int i = 0; i < 16; ++i) of1[i] = sv_sp[i] + of1[i] * inv_ks1;
            \\          metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\        } else {
            \\          pv_op.run(pa, vb, of1);
            \\        }
            \\      }
            \\    }
            \\  }
            \\  const device int* id_row = topk + size_t(l) * K;
            \\  const int c_lo = metal::max(t_lo, nw);
            \\  for (int t0 = c_lo; t0 < t_hi; t0 += 32) {
            \\    const int tk_idx = t0 - nw + int(lane);
            \\    int cid = -1;
            \\    if (t0 + int(lane) < t_hi && tk_idx < Ki) {
            \\      const int c = id_row[tk_idx];
            \\      if (c >= 0 && c < nc) cid = c;
            \\    }
            \\    const uint valid_mask = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(cid >= 0)));
            \\    if (valid_mask == 0u) continue;
            \\    const int r_id[4] = {
            \\      metal::simd_shuffle(cid, ushort(nr0)),
            \\      metal::simd_shuffle(cid, ushort(nr0 + 8)),
            \\      metal::simd_shuffle(cid, ushort(nr0 + 16)),
            \\      metal::simd_shuffle(cid, ushort(nr0 + 24))
            \\    };
            \\    uint pk0[4], pk1[4];
            \\    half sc0[4], sc1[4];
            \\    #pragma clang loop unroll(full)
            \\    for (int rk = 0; rk < 4; ++rk) {
            \\      if (r_id[rk] >= 0) {
            \\        const size_t row = size_t(r_id[rk]);
            \\        pk0[rk] = dsv41_ld_u32(ccodes + row * (D / 2) + (kd0 >> 1));
            \\        sc0[rk] = DSV41_E4M3_LUT[cscales[row * (D / G) + g0] & 127u];
            \\        if (QS > 1) {
            \\          pk1[rk] = dsv41_ld_u32(ccodes + row * (D / 2) + (kd1 >> 1));
            \\          sc1[rk] = (G >= 64) ? sc0[rk] : DSV41_E4M3_LUT[cscales[row * (D / G) + g1] & 127u];
            \\        }
            \\      } else { pk0[rk] = 0u; sc0[rk] = 0.0h; if (QS > 1) { pk1[rk] = 0u; sc1[rk] = 0.0h; } }
            \\    }
            \\    auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
            \\    #pragma clang loop unroll(full)
            \\    for (int i = 0; i < 16; ++i) s_ct[i] = 0.0f;
            \\    #pragma clang loop unroll(full)
            \\    for (int rk = 0; rk < 4; ++rk) {
            \\      const uchar4 b = as_type<uchar4>(pk0[rk]);
            \\      const half4 x0 = half4(DSV41_E2M1_PAIR_LUT[b.x], DSV41_E2M1_PAIR_LUT[b.y]) * sc0[rk];
            \\      const half4 x1 = half4(DSV41_E2M1_PAIR_LUT[b.z], DSV41_E2M1_PAIR_LUT[b.w]) * sc0[rk];
            \\      #pragma clang loop unroll(full)
            \\      for (int j = 0; j < 4; ++j) { kb[rk * 4 + j] = x0[j]; kb[16 + rk * 4 + j] = x1[j]; }
            \\    }
            \\    qk_op.run(qa0, kb, s_ct);
            \\    if (QS > 1) {
            \\      #pragma clang loop unroll(full)
            \\      for (int rk = 0; rk < 4; ++rk) {
            \\        const uchar4 b = as_type<uchar4>(pk1[rk]);
            \\        const half4 x0 = half4(DSV41_E2M1_PAIR_LUT[b.x], DSV41_E2M1_PAIR_LUT[b.y]) * sc1[rk];
            \\        const half4 x1 = half4(DSV41_E2M1_PAIR_LUT[b.z], DSV41_E2M1_PAIR_LUT[b.w]) * sc1[rk];
            \\        #pragma clang loop unroll(full)
            \\        for (int j = 0; j < 4; ++j) { kb[rk * 4 + j] = x0[j]; kb[16 + rk * 4 + j] = x1[j]; }
            \\      }
            \\      qk_op.run(qa1, kb, s_ct);
            \\    }
            \\    DSV41_U16_SOFTMAX_2B18K(s_ct, valid_mask, scale_hh);
            \\    #pragma clang loop unroll(full)
            \\    for (int rk = 0; rk < 4; ++rk) {
            \\      const uchar4 b = as_type<uchar4>(pk0[rk]);
            \\      const half4 x0 = half4(DSV41_E2M1_PAIR_LUT[b.x], DSV41_E2M1_PAIR_LUT[b.y]) * sc0[rk];
            \\      const half4 x1 = half4(DSV41_E2M1_PAIR_LUT[b.z], DSV41_E2M1_PAIR_LUT[b.w]) * sc0[rk];
            \\      const int bv = (rk >> 1) * 16 + (rk & 1) * 4;
            \\      #pragma clang loop unroll(full)
            \\      for (int j = 0; j < 4; ++j) { vb[bv + j] = x0[j]; vb[bv + 8 + j] = x1[j]; }
            \\    }
            \\    pv_op.run(pa, vb, of0);
            \\    if (QS > 1) {
            \\      #pragma clang loop unroll(full)
            \\      for (int rk = 0; rk < 4; ++rk) {
            \\        const uchar4 b = as_type<uchar4>(pk1[rk]);
            \\        const half4 x0 = half4(DSV41_E2M1_PAIR_LUT[b.x], DSV41_E2M1_PAIR_LUT[b.y]) * sc1[rk];
            \\        const half4 x1 = half4(DSV41_E2M1_PAIR_LUT[b.z], DSV41_E2M1_PAIR_LUT[b.w]) * sc1[rk];
            \\        const int bv = (rk >> 1) * 16 + (rk & 1) * 4;
            \\        #pragma clang loop unroll(full)
            \\        for (int j = 0; j < 4; ++j) { vb[bv + j] = x0[j]; vb[bv + 8 + j] = x1[j]; }
            \\      }
            \\      pv_op.run(pa, vb, of1);
            \\    }
            \\  }
            \\#undef DSV41_U16_SOFTMAX_2B18K
            \\#undef DSV41_U16_UNROLL
            \\
        ++ (if (split_k)
            \\  if (sub == 0) {
            \\    const size_t base = (size_t(l) * H + h0 + hh) * S + sp_idx;
            \\    pm[base] = (m > -INFINITY) ? (m * INV_LOG2E) : -INFINITY;
            \\    pl[base] = lsum;
            \\  }
            \\  #pragma clang loop unroll(full)
            \\  for (int hs = 0; hs < 2; ++hs) {
            \\    const int head = h0 + int(nr0) + hs * 8;
            \\    const size_t base = (size_t(l) * H + head) * S + sp_idx;
            \\    device float* dst0 = pacc + base * D + d0 + int(fcol);
            \\    *(device float4*)(dst0) = float4(of0[hs * 4 + 0], of0[hs * 4 + 1], of0[hs * 4 + 2], of0[hs * 4 + 3]) * DSV41_INV_V_SHIFT;
            \\    *(device float4*)(dst0 + 4) = float4(of0[8 + hs * 4 + 0], of0[8 + hs * 4 + 1], of0[8 + hs * 4 + 2], of0[8 + hs * 4 + 3]) * DSV41_INV_V_SHIFT;
            \\    if (QS > 1) {
            \\      device float* dst1 = dst0 + 32;
            \\      *(device float4*)(dst1) = float4(of1[hs * 4 + 0], of1[hs * 4 + 1], of1[hs * 4 + 2], of1[hs * 4 + 3]) * DSV41_INV_V_SHIFT;
            \\      *(device float4*)(dst1 + 4) = float4(of1[8 + hs * 4 + 0], of1[8 + hs * 4 + 1], of1[8 + hs * 4 + 2], of1[8 + hs * 4 + 3]) * DSV41_INV_V_SHIFT;
            \\    }
            \\  }
            \\  return;
            \\}
            \\
        else blk: {
            const round_expr = if (use_fc) "sushi_fc_round" else "dsv41_t_round";
            const store_stmt = if (is_decode)
                if (use_fc)
                    if (is_span)
                        "const size_t dst_off = dsv41_head_at(meta[7] + l, head, H, meta[1], OG) * D + d0 + ks * 32 + int(fcol); \\\n      sushi_fc_st4(out, dst_off, b0, OT_DT); \\\n      sushi_fc_st4(out, dst_off + 4, b1, OT_DT);"
                    else
                        "const size_t dst_off = dsv41_head_at(l, head, H, meta[1], OG) * D + d0 + ks * 32 + int(fcol); \\\n      sushi_fc_st4(out, dst_off, b0, OT_DT); \\\n      sushi_fc_st4(out, dst_off + 4, b1, OT_DT);"
                else if (is_span)
                    "device OT* dst = out + dsv41_head_at(meta[7] + l, head, H, meta[1], OG) * D + d0 + ks * 32 + int(fcol); \\\n      *(device metal::vec<OT, 8>*)dst = metal::vec<OT, 8>(OT(b0[0]), OT(b0[1]), OT(b0[2]), OT(b0[3]), OT(b1[0]), OT(b1[1]), OT(b1[2]), OT(b1[3]));"
                else
                    "device OT* dst = out + dsv41_head_at(l, head, H, meta[1], OG) * D + d0 + ks * 32 + int(fcol); \\\n      *(device metal::vec<OT, 8>*)dst = metal::vec<OT, 8>(OT(b0[0]), OT(b0[1]), OT(b0[2]), OT(b0[3]), OT(b1[0]), OT(b1[1]), OT(b1[2]), OT(b1[3]));"
            else
                \\const int flat = head * D + d0 + ks * 32 + int(fcol); \
                \\      const int rem = flat % GIN; \
                \\      if ((GIN & 7) == 0 && (rem & 7) == 0 && rem + 8 <= GIN) { \
                \\        device OT* dst = out + (size_t(flat / GIN) * out_stride + out_off) * GIN + rem; \
                \\        *(device metal::vec<OT, 8>*)dst = metal::vec<OT, 8>(OT(b0[0]), OT(b0[1]), OT(b0[2]), OT(b0[3]), OT(b1[0]), OT(b1[1]), OT(b1[2]), OT(b1[3])); \
                \\      } else { \
                \\        const int flat1 = flat + 4; \
                \\        device OT* dst0 = out + (size_t(flat / GIN) * out_stride + out_off) * GIN + rem; \
                \\        device OT* dst1 = out + (size_t(flat1 / GIN) * out_stride + out_off) * GIN + flat1 % GIN; \
                \\        *(device metal::vec<OT, 4>*)dst0 = metal::vec<OT, 4>(OT(b0[0]), OT(b0[1]), OT(b0[2]), OT(b0[3])); \
                \\        *(device metal::vec<OT, 4>*)dst1 = metal::vec<OT, 4>(OT(b1[0]), OT(b1[1]), OT(b1[2]), OT(b1[3])); \
                \\      }
            ;
            const plain_store = if (use_fc)
                ""
            else
                \\    } else { \
                \\      device OT* dst = out + (size_t(l) * H + head) * D + d0 + ks * 32 + int(fcol); \
                \\      *(device metal::vec<OT, 8>*)dst = metal::vec<OT, 8>( \
                \\        OT((ACC)[hs * 4 + 0] * inv), OT((ACC)[hs * 4 + 1] * inv), \
                \\        OT((ACC)[hs * 4 + 2] * inv), OT((ACC)[hs * 4 + 3] * inv), \
                \\        OT((ACC)[8 + hs * 4 + 0] * inv), OT((ACC)[8 + hs * 4 + 1] * inv), \
                \\        OT((ACC)[8 + hs * 4 + 2] * inv), OT((ACC)[8 + hs * 4 + 3] * inv)); \
                \\
            ;
            const do_epi = if (is_decode) "true" else "EPI";
            const round_call = if (use_fc) round_expr ++ "(x, OT_DT)" else "float(OT(x))";
            break :blk
            \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\  threadgroup float* norm = sp +
            ++ std.fmt.comptimePrint("{d}", .{Fp4Scratch.normalization}) ++
                \\;
                \\  if (sub == 0) norm[hh] = (lsum > 0.0f) ? (1.0f / (lsum * DSV41_V_SHIFT)) : 0.0f;
                \\  if (
            ++ do_epi ++
                \\ && RD > 0 && int(tid) < RD / 2) {
                \\    #pragma clang fp contract(off)
                \\    const float theta = float(pos) * freqs[tid];
                \\    sp[tid] = metal::precise::cos(theta);
                \\    sp[256 + tid] = -metal::precise::sin(theta);
                \\  }
                \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                \\  const bool sg_rope = (RD > 0) && (d0 + DS > D - RD);
                \\
            ++ (if (!is_decode)
                \\  const int out_stride = meta[5], out_off = meta[6] + l;
                \\
            else
                "") ++
                \\#define DSV41_U16_EMIT_UNROLL _Pragma("clang loop unroll(full)")
                \\#define DSV41_U16_EMIT_CONTRACT_OFF _Pragma("clang fp contract(off)")
                \\#define DSV41_U16_EMIT(KS, ACC) do { \
                \\  const int ks = (KS); \
                \\  DSV41_U16_EMIT_UNROLL \
                \\  for (int hs = 0; hs < 2; ++hs) { \
                \\    const int row = int(nr0) + hs * 8; \
                \\    const float inv = norm[row]; \
                \\    const int head = h0 + row; \
                \\    if (
            ++ do_epi ++
                \\) { \
                \\      float v[8]; \
                \\      DSV41_U16_EMIT_UNROLL \
                \\      for (int j = 0; j < 4; ++j) { \
                \\        { const float x = (ACC)[hs * 4 + j] * inv; v[j] = 
            ++ round_call ++
                \\; } \
                \\        { const float x = (ACC)[8 + hs * 4 + j] * inv; v[4 + j] = 
            ++ round_call ++
                \\; } \
                \\      } \
                \\      if (sg_rope) { \
                \\        DSV41_U16_EMIT_CONTRACT_OFF \
                \\        DSV41_U16_EMIT_UNROLL \
                \\        for (int p = 0; p < 4; ++p) { \
                \\          const int c = d0 + ks * 32 + int(fcol) + p * 2; \
                \\          if (c >= D - RD) { \
                \\            const float x1 = v[p * 2], x2 = v[p * 2 + 1]; \
                \\            const int rp = (c - (D - RD)) / 2; \
                \\            const float cs = sp[rp], sn = sp[256 + rp]; \
                \\            { const float x = x1 * cs - x2 * sn; v[p * 2] = 
            ++ round_call ++
                \\; } \
                \\            { const float x = x1 * sn + x2 * cs; v[p * 2 + 1] = 
            ++ round_call ++
                \\; } \
                \\          } \
                \\        } \
                \\      } \
                \\      float4 b0, b1; \
                \\      if (QAT) { \
                \\        float amax = 0.0f; \
                \\        DSV41_U16_EMIT_UNROLL \
                \\        for (int j = 0; j < 8; ++j) amax = metal::max(amax, metal::abs(v[j])); \
                \\        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1))); \
                \\        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8))); \
                \\        float sc, inv_sc; \
                \\        dsv41_qat_scale0_pair(amax, sc, inv_sc); \
                \\        b0 = dsv41_qat_round0_f4(float4(v[0], v[1], v[2], v[3]), sc, inv_sc); \
                \\        b1 = dsv41_qat_round0_f4(float4(v[4], v[5], v[6], v[7]), sc, inv_sc); \
                \\      } else { \
                \\        b0 = float4(v[0], v[1], v[2], v[3]); \
                \\        b1 = float4(v[4], v[5], v[6], v[7]); \
                \\      } \
                \\      
            ++ store_stmt ++
                \\ \
                \\
            ++ plain_store ++
                \\    } \
                \\  } \
                \\} while (0)
                \\  DSV41_U16_EMIT(0, of0);
                \\  if (QS > 1) DSV41_U16_EMIT(1, of1);
                \\#undef DSV41_U16_EMIT
                \\#undef DSV41_U16_EMIT_UNROLL
                \\#undef DSV41_U16_EMIT_CONTRACT_OFF
                \\  return;
                \\}
                \\
            ;
        });
    }
    pub fn attnNaxKt32Source(comptime packed_comp: bool) [:0]const u8 {
        return (if (packed_comp) attnNaxFp4U16Source(false, false, false, false) else "") ++
            \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
            \\const ushort lane = thread_index_in_simdgroup;
            \\const int l = int(threadgroup_position_in_grid.y), h0 = int(threadgroup_position_in_grid.x) * HB;
            \\const int wp = meta[0], window = meta[1], K = meta[2], nc = meta[3];
            \\const int H = q_shape[1];
            \\const int c1 = wp + l, c0 = metal::max(0, c1 - window + 1), nw = c1 - c0 + 1;
            \\constexpr int NT = NSG * 32, TPH = NT / HB, NJ = KT / TPH;
            \\const int DS = D / NSG, QS = DS / 32;
            \\const int d0 = int(sg) * DS;
            \\auto sw = [](int r) { return (r & 1) << 4; };
            \\threadgroup float sp[NSG * HB * KT];
            \\threadgroup metal::vec<T, 2> phl[HB * KT];
            \\threadgroup float cr[HB], rl[HB];
            \\const int hh = int(tid) / TPH, sub = int(tid) % TPH;
            \\constexpr float LOG2E = 1.4426950408889634f;
            \\const float sink_val = float(sink[h0 + hh]) * LOG2E;
            \\const bool sink_fin = metal::isfinite(sink_val);
            \\float m = sink_fin ? sink_val : -INFINITY, lsum = sink_fin ? 1.0f : 0.0f;
            \\const float scale = scal[0] * LOG2E;
            \\const short nr0 = sushi_nax_r(lane, 0), nc0 = sushi_nax_c(lane, 0);
            \\const short fcol = short(nc0 * 2);
            \\constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
            \\mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
            \\constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
            \\mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
            \\auto qk_a0 = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
            \\auto qk_a1 = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
            \\auto qk_b = qk_op.template get_right_input_cooperative_tensor<T, T, float>();
            \\using qk_at = metal::remove_addrspace_t<decltype(qk_a0)>;
            \\using qk_bt = metal::remove_addrspace_t<decltype(qk_b)>;
            \\auto pv_a = pv_op.template get_left_input_cooperative_tensor<T, T, float>();
            \\auto pv_b = pv_op.template get_right_input_cooperative_tensor<T, T, float>();
            \\using pv_at = metal::remove_addrspace_t<decltype(pv_a)>;
            \\using pv_bt = metal::remove_addrspace_t<decltype(pv_b)>;
            \\auto of0 = pv_op.template get_destination_cooperative_tensor<pv_at, pv_bt, float>();
            \\auto of1 = pv_op.template get_destination_cooperative_tensor<pv_at, pv_bt, float>();
            \\#pragma clang loop unroll(full)
            \\for (int i = 0; i < 16; ++i) {
            \\  of0[i] = 0.0f;
            \\  if (QS > 1) of1[i] = 0.0f;
            \\}
            \\{
            \\  const auto q_b0 = q + (size_t(l) * H + h0 + int(nr0)) * D + d0 + int(fcol);
            \\  const auto q_b1 = q + (size_t(l) * H + h0 + int(nr0) + 8) * D + d0 + int(fcol);
            \\  const auto qa0 = dsv41_ld8(q_b0), qb0 = dsv41_ld8(q_b1);
            \\  #pragma clang loop unroll(full)
            \\  for (int j = 0; j < 4; ++j) {
            \\    qk_a0[j] = qa0[j]; qk_a0[4 + j] = qb0[j]; qk_a0[8 + j] = qa0[4 + j]; qk_a0[12 + j] = qb0[4 + j];
            \\  }
            \\  if (QS > 1) {
            \\    const auto qa1 = dsv41_ld8(q_b0 + 32), qb1 = dsv41_ld8(q_b1 + 32);
            \\    #pragma clang loop unroll(full)
            \\    for (int j = 0; j < 4; ++j) {
            \\      qk_a1[j] = qa1[j]; qk_a1[4 + j] = qb1[j]; qk_a1[8 + j] = qa1[4 + j]; qk_a1[12 + j] = qb1[4 + j];
            \\    }
            \\  }
            \\}
            \\const auto z8 = metal::vec<T, 8>(T(0));
            \\const int kd0 = d0 + int(fcol), kd1 = d0 + 32 + int(fcol);
            \\
            \\auto do_qk_softmax = [&](metal::vec<T, 8> u00, metal::vec<T, 8> u01, metal::vec<T, 8> u02, metal::vec<T, 8> u03,
            \\                         metal::vec<T, 8> u10, metal::vec<T, 8> u11, metal::vec<T, 8> u12, metal::vec<T, 8> u13,
            \\                         uint valid_mask) {
            \\  auto s_ct = qk_op.template get_destination_cooperative_tensor<qk_at, qk_bt, float>();
            \\  #pragma clang loop unroll(full)
            \\  for (int i = 0; i < 16; ++i) s_ct[i] = 0.0f;
            \\  #pragma clang loop unroll(full)
            \\  for (int j = 0; j < 4; ++j) {
            \\    qk_b[j] = u00[j]; qk_b[4 + j] = u01[j]; qk_b[8 + j] = u02[j]; qk_b[12 + j] = u03[j];
            \\    qk_b[16 + j] = u00[4 + j]; qk_b[20 + j] = u01[4 + j]; qk_b[24 + j] = u02[4 + j]; qk_b[28 + j] = u03[4 + j];
            \\  }
            \\  qk_op.run(qk_a0, qk_b, s_ct);
            \\  if (QS > 1) {
            \\    #pragma clang loop unroll(full)
            \\    for (int j = 0; j < 4; ++j) {
            \\      qk_b[j] = u10[j]; qk_b[4 + j] = u11[j]; qk_b[8 + j] = u12[j]; qk_b[12 + j] = u13[j];
            \\      qk_b[16 + j] = u10[4 + j]; qk_b[20 + j] = u11[4 + j]; qk_b[24 + j] = u12[4 + j]; qk_b[28 + j] = u13[4 + j];
            \\    }
            \\    qk_op.run(qk_a1, qk_b, s_ct);
            \\  }
            \\  *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0)) * KT + (int(nc0) ^ sw(int(nr0)))) = float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]);
            \\  *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0) + 8) * KT + (int(nc0) ^ sw(int(nr0)))) = float4(s_ct[4], s_ct[5], s_ct[6], s_ct[7]);
            \\  *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0)) * KT + ((16 + int(nc0)) ^ sw(int(nr0)))) = float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]);
            \\  *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0) + 8) * KT + ((16 + int(nc0)) ^ sw(int(nr0)))) = float4(s_ct[12], s_ct[13], s_ct[14], s_ct[15]);
            \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\  float sv[NJ], tmax = -INFINITY;
            \\  #pragma clang loop unroll(full)
            \\  for (int jj = 0; jj < NJ; ++jj) {
            \\    const int j = sub + jj * TPH;
            \\    float v = -INFINITY;
            \\    if (((valid_mask >> j) & 1u) != 0u) {
            \\      float a = 0.0f;
            \\      #pragma clang loop unroll(full)
            \\      for (int g = 0; g < NSG; ++g) a += sp[(g * HB + hh) * KT + (j ^ sw(hh))];
            \\      v = a * scale;
            \\      if (!metal::isfinite(v)) v = -INFINITY;
            \\    }
            \\    sv[jj] = v;
            \\    tmax = metal::max(tmax, v);
            \\  }
            \\  for (int off = TPH / 2; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
            \\  const float mn = metal::max(m, tmax);
            \\  const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
            \\  float psum = 0.0f;
            \\  #pragma clang loop unroll(full)
            \\  for (int jj = 0; jj < NJ; ++jj) {
            \\    const int j = sub + jj * TPH;
            \\    const float p = (sv[jj] > -INFINITY) ? metal::exp2(sv[jj] - mn) : 0.0f;
            \\    psum += p;
            \\    const T hi = T(p);
            \\    phl[hh * KT + (j ^ sw(hh))] = metal::vec<T, 2>(T(p - float(hi)), hi);
            \\  }
            \\  for (int off = TPH / 2; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
            \\  lsum = lsum * corr + psum;
            \\  m = mn;
            \\  if (sub == 0) cr[hh] = corr;
            \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\  const float cr0 = cr[int(nr0)], cr1 = cr[int(nr0) + 8];
            \\  if (metal::simd_any(cr0 != 1.0f || cr1 != 1.0f)) {
            \\    #pragma clang loop unroll(full)
            \\    for (int h = 0; h < 2; ++h) {
            \\      #pragma clang loop unroll(full)
            \\      for (int j = 0; j < 4; ++j) {
            \\        of0[8 * h + j] *= cr0; of0[8 * h + 4 + j] *= cr1;
            \\        if (QS > 1) { of1[8 * h + j] *= cr0; of1[8 * h + 4 + j] *= cr1; }
            \\      }
            \\    }
            \\  }
            \\};
            \\
            \\auto do_pv_half = [&](int f, metal::vec<T, 8> w0, metal::vec<T, 8> w1, metal::vec<T, 8> w2, metal::vec<T, 8> w3) {
            \\  const metal::vec<T, 8> r0 = *(const threadgroup metal::vec<T, 8>*)(phl + int(nr0) * KT + ((f * 16 + int(nc0)) ^ sw(int(nr0))));
            \\  const metal::vec<T, 8> r1 = *(const threadgroup metal::vec<T, 8>*)(phl + (int(nr0) + 8) * KT + ((f * 16 + int(nc0)) ^ sw(int(nr0))));
            \\  #pragma clang loop unroll(full)
            \\  for (int j = 0; j < 4; ++j) {
            \\    pv_a[j] = r0[2 * j]; pv_a[4 + j] = r1[2 * j];
            \\    pv_a[8 + j] = r0[2 * j + 1]; pv_a[12 + j] = r1[2 * j + 1];
            \\  }
            \\  #pragma clang loop unroll(full)
            \\  for (int j = 0; j < 4; ++j) {
            \\    pv_b[j] = w0[j]; pv_b[4 + j] = w1[j]; pv_b[8 + j] = w0[4 + j]; pv_b[12 + j] = w1[4 + j];
            \\    pv_b[16 + j] = w0[j]; pv_b[20 + j] = w1[j]; pv_b[24 + j] = w0[4 + j]; pv_b[28 + j] = w1[4 + j];
            \\  }
            \\  pv_op.run(pv_a, pv_b, of0);
            \\  if (QS > 1) {
            \\    #pragma clang loop unroll(full)
            \\    for (int j = 0; j < 4; ++j) {
            \\      pv_b[j] = w2[j]; pv_b[4 + j] = w3[j]; pv_b[8 + j] = w2[4 + j]; pv_b[12 + j] = w3[4 + j];
            \\      pv_b[16 + j] = w2[j]; pv_b[20 + j] = w3[j]; pv_b[24 + j] = w2[4 + j]; pv_b[28 + j] = w3[4 + j];
            \\    }
            \\    pv_op.run(pv_a, pv_b, of1);
            \\  }
            \\};
            \\
            \\auto do_pv = [&](metal::vec<T, 8> u00, metal::vec<T, 8> u01, metal::vec<T, 8> u02, metal::vec<T, 8> u03,
            \\                 metal::vec<T, 8> u10, metal::vec<T, 8> u11, metal::vec<T, 8> u12, metal::vec<T, 8> u13) {
            \\  do_pv_half(0, u00, u01, u10, u11);
            \\  do_pv_half(1, u02, u03, u12, u13);
            \\};
            \\
            \\// Phase 1: contiguous sliding window [c0, c0 + nw)
            \\for (int t0 = 0; t0 < nw; t0 += KT) {
            \\  const int rem = nw - t0;
            \\  const uint valid_mask = rem >= KT ? 0xffffffffu : ((1u << uint(rem)) - 1u);
            \\  const int k0 = t0 + int(nr0), k1 = k0 + 8, k2 = k0 + 16, k3 = k0 + 24;
            \\  const auto u00 = k0 < nw ? dsv41_ld8(keys + size_t(c0 + k0) * D + kd0) : z8;
            \\  const auto u01 = k1 < nw ? dsv41_ld8(keys + size_t(c0 + k1) * D + kd0) : z8;
            \\  const auto u02 = k2 < nw ? dsv41_ld8(keys + size_t(c0 + k2) * D + kd0) : z8;
            \\  const auto u03 = k3 < nw ? dsv41_ld8(keys + size_t(c0 + k3) * D + kd0) : z8;
            \\  const auto u10 = (QS > 1 && k0 < nw) ? dsv41_ld8(keys + size_t(c0 + k0) * D + kd1) : z8;
            \\  const auto u11 = (QS > 1 && k1 < nw) ? dsv41_ld8(keys + size_t(c0 + k1) * D + kd1) : z8;
            \\  const auto u12 = (QS > 1 && k2 < nw) ? dsv41_ld8(keys + size_t(c0 + k2) * D + kd1) : z8;
            \\  const auto u13 = (QS > 1 && k3 < nw) ? dsv41_ld8(keys + size_t(c0 + k3) * D + kd1) : z8;
            \\  do_qk_softmax(u00, u01, u02, u03, u10, u11, u12, u13, valid_mask);
            \\  do_pv(u00, u01, u02, u03, u10, u11, u12, u13);
            \\}
            \\
            \\// Phase 2: selected compressed rows [0, K)
            \\for (int t0 = 0; t0 < K; t0 += KT) {
            \\  const int tk_idx = t0 + int(lane);
            \\  int cid = -1;
            \\  if (tk_idx < K) {
            \\    const int c = topk[size_t(l) * K + tk_idx];
            \\    if (c >= 0 && c < nc) cid = c;
            \\  }
            \\  const uint valid_mask = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(cid >= 0)));
            \\  if (valid_mask == 0u) continue;
            \\  const int r0 = metal::simd_shuffle(cid, ushort(nr0));
            \\  const int r1 = metal::simd_shuffle(cid, ushort(nr0 + 8));
            \\  const int r2 = metal::simd_shuffle(cid, ushort(nr0 + 16));
            \\  const int r3 = metal::simd_shuffle(cid, ushort(nr0 + 24));
            \\
        ++ (if (packed_comp)
            \\  auto ld_fp4 = [&](int r, int kd) -> metal::vec<T, 8> {
            \\    if (r < 0) return z8;
            \\    const size_t row = size_t(r);
            \\    const uint pk = dsv41_ld_u32(ccodes + row * (D / 2) + kd / 2);
            \\    const half4 q0 = dsv41_e2m1_half4(ushort(pk & 0xffffu));
            \\    const half4 q1 = dsv41_e2m1_half4(ushort(pk >> 16));
            \\    if (MODE == 2) {
            \\      const half sc = dsv41_e4m3_half(uint(cscales[row * (D / G) + kd / G]));
            \\      const half4 h0 = q0 * sc, h1 = q1 * sc;
            \\      return metal::vec<T, 8>(
            \\        static_cast<T>(h0[0]), static_cast<T>(h0[1]), static_cast<T>(h0[2]), static_cast<T>(h0[3]),
            \\        static_cast<T>(h1[0]), static_cast<T>(h1[1]), static_cast<T>(h1[2]), static_cast<T>(h1[3]));
            \\    } else {
            \\      const float sc = scale_of(uint(cscales[row * (D / G) + kd / G]), MODE);
            \\      const float4 f0 = float4(q0) * sc, f1 = float4(q1) * sc;
            \\      return metal::vec<T, 8>(
            \\        static_cast<T>(f0[0]), static_cast<T>(f0[1]), static_cast<T>(f0[2]), static_cast<T>(f0[3]),
            \\        static_cast<T>(f1[0]), static_cast<T>(f1[1]), static_cast<T>(f1[2]), static_cast<T>(f1[3]));
            \\    }
            \\  };
            \\  const auto u00 = ld_fp4(r0, kd0), u01 = ld_fp4(r1, kd0), u02 = ld_fp4(r2, kd0), u03 = ld_fp4(r3, kd0);
            \\  const auto u10 = (QS > 1) ? ld_fp4(r0, kd1) : z8;
            \\  const auto u11 = (QS > 1) ? ld_fp4(r1, kd1) : z8;
            \\  const auto u12 = (QS > 1) ? ld_fp4(r2, kd1) : z8;
            \\  const auto u13 = (QS > 1) ? ld_fp4(r3, kd1) : z8;
            \\
        else
            \\  const auto u00 = r0 >= 0 ? dsv41_ld8(comp + size_t(r0) * D + kd0) : z8;
            \\  const auto u01 = r1 >= 0 ? dsv41_ld8(comp + size_t(r1) * D + kd0) : z8;
            \\  const auto u02 = r2 >= 0 ? dsv41_ld8(comp + size_t(r2) * D + kd0) : z8;
            \\  const auto u03 = r3 >= 0 ? dsv41_ld8(comp + size_t(r3) * D + kd0) : z8;
            \\  const auto u10 = (QS > 1 && r0 >= 0) ? dsv41_ld8(comp + size_t(r0) * D + kd1) : z8;
            \\  const auto u11 = (QS > 1 && r1 >= 0) ? dsv41_ld8(comp + size_t(r1) * D + kd1) : z8;
            \\  const auto u12 = (QS > 1 && r2 >= 0) ? dsv41_ld8(comp + size_t(r2) * D + kd1) : z8;
            \\  const auto u13 = (QS > 1 && r3 >= 0) ? dsv41_ld8(comp + size_t(r3) * D + kd1) : z8;
            \\
        ) ++
            \\  do_qk_softmax(u00, u01, u02, u03, u10, u11, u12, u13, valid_mask);
            \\  do_pv(u00, u01, u02, u03, u10, u11, u12, u13);
            \\}
            \\
            \\if (sub == 0) rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
            \\// Precompute inverse-RoPE (cos, -sin) once across the threadgroup into dead `sp`, bit-exact with per-SG trig
            \\// while dropping `cs_tbl`/`sn_tbl` register pressure (RD <= D <= 512, so RD/2 <= NT = 256 fits in 1 pass).
            \\if (EPI && RD > 0 && int(tid) < RD / 2) {
            \\  #pragma clang fp contract(off)
            \\  const float theta = float(meta[4] + l) * freqs[tid];
            \\  sp[tid] = metal::precise::cos(theta);
            \\  sp[256 + tid] = -metal::precise::sin(theta);
            \\}
            \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\if (EPI) {
            \\  const bool sg_rope = (RD > 0) && (d0 + DS > D - RD);
            \\  const int out_stride = meta[5], out_off = meta[6] + l;
            \\  auto emit_epi = [&](int ks, const thread auto& acc) {
            \\    #pragma clang loop unroll(full)
            \\    for (int hs = 0; hs < 2; ++hs) {
            \\      const int row = int(nr0) + hs * 8;
            \\      const float inv = rl[row];
            \\      const int head = h0 + row;
            \\      float v[8];
            \\      #pragma clang loop unroll(full)
            \\      for (int j = 0; j < 4; ++j) {
            \\        v[j] = float(OT(acc[hs * 4 + j] * inv));
            \\        v[4 + j] = float(OT(acc[8 + hs * 4 + j] * inv));
            \\      }
            \\      if (sg_rope) {
            \\        #pragma clang fp contract(off)
            \\        #pragma clang loop unroll(full)
            \\        for (int p = 0; p < 4; ++p) {
            \\          const int c = d0 + ks * 32 + int(fcol) + p * 2;
            \\          if (c >= D - RD) {
            \\            const float x1 = v[p * 2], x2 = v[p * 2 + 1];
            \\            const int rp = (c - (D - RD)) / 2;
            \\            const float cs = sp[rp], sn = sp[256 + rp];
            \\            v[p * 2] = float(OT(x1 * cs - x2 * sn));
            \\            v[p * 2 + 1] = float(OT(x1 * sn + x2 * cs));
            \\          }
            \\        }
            \\      }
            \\      metal::vec<OT, 4> b0, b1;
            \\      if (QAT) {
            \\        float amax = 0.0f;
            \\        #pragma clang loop unroll(full)
            \\        for (int j = 0; j < 8; ++j) amax = metal::max(amax, metal::abs(v[j]));
            \\        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
            \\        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8)));
            \\        float sc, inv_sc;
            \\        dsv41_qat_scale0_pair(amax, sc, inv_sc);
            \\        b0 = dsv41_qat_round0_vec4<OT>(float4(v[0], v[1], v[2], v[3]), sc, inv_sc);
            \\        b1 = dsv41_qat_round0_vec4<OT>(float4(v[4], v[5], v[6], v[7]), sc, inv_sc);
            \\      } else {
            \\        b0 = metal::vec<OT, 4>(OT(v[0]), OT(v[1]), OT(v[2]), OT(v[3]));
            \\        b1 = metal::vec<OT, 4>(OT(v[4]), OT(v[5]), OT(v[6]), OT(v[7]));
            \\      }
            \\      const int flat = head * D + d0 + ks * 32 + int(fcol);
            \\      const int rem = flat % GIN;
            \\      if ((GIN & 7) == 0 && (rem & 7) == 0 && rem + 8 <= GIN) {
            \\        device OT* dst = out + (size_t(flat / GIN) * out_stride + out_off) * GIN + rem;
            \\        *(device metal::vec<OT, 8>*)dst = metal::vec<OT, 8>(b0[0], b0[1], b0[2], b0[3], b1[0], b1[1], b1[2], b1[3]);
            \\      } else {
            \\        const int flat1 = flat + 4;
            \\        device OT* dst0 = out + (size_t(flat / GIN) * out_stride + out_off) * GIN + rem;
            \\        device OT* dst1 = out + (size_t(flat1 / GIN) * out_stride + out_off) * GIN + flat1 % GIN;
            \\        *(device metal::vec<OT, 4>*)dst0 = b0;
            \\        *(device metal::vec<OT, 4>*)dst1 = b1;
            \\      }
            \\    }
            \\  };
            \\  emit_epi(0, of0);
            \\  if (QS > 1) emit_epi(1, of1);
            \\} else {
            \\  auto emit_plain = [&](int ks, const thread auto& acc) {
            \\    #pragma clang loop unroll(full)
            \\    for (int hs = 0; hs < 2; ++hs) {
            \\      const int row = int(nr0) + hs * 8;
            \\      const float inv = rl[row];
            \\      const int head = h0 + row;
            \\      device OT* dst = out + (size_t(l) * H + head) * D + d0 + ks * 32 + int(fcol);
            \\      *(device metal::vec<OT, 8>*)dst = metal::vec<OT, 8>(
            \\        OT(acc[hs * 4 + 0] * inv), OT(acc[hs * 4 + 1] * inv),
            \\        OT(acc[hs * 4 + 2] * inv), OT(acc[hs * 4 + 3] * inv),
            \\        OT(acc[8 + hs * 4 + 0] * inv), OT(acc[8 + hs * 4 + 1] * inv),
            \\        OT(acc[8 + hs * 4 + 2] * inv), OT(acc[8 + hs * 4 + 3] * inv));
            \\    }
            \\  };
            \\  emit_plain(0, of0);
            \\  if (QS > 1) emit_plain(1, of1);
            \\}
        ;
    }
    pub const ATTN_NAX_KT32_SOURCE: [:0]const u8 = attnNaxKt32Source(false);
    pub const ATTN_NAX_FP4_KT32_SOURCE: [:0]const u8 = attnNaxKt32Source(true);
    pub const ATTN_DEC_NAX_RIDE_PRE: [:0]const u8 =
        \\if (threadgroup_position_in_grid.x == uint(q_shape[1] / HB)) {
        \\#pragma clang fp contract(off)
        \\  if (simdgroup_index_in_threadgroup != 0u || threadgroup_position_in_grid.z != 0u) return;
        \\  const int l = threadgroup_position_in_grid.y;
        \\  threadgroup float t_zr[64];
    ++ "\n" ++ HC_SPLIT_LOAD ++ HC_SPLIT_BODY ++
        \\  return;
        \\}
        \\
    ;
    pub const ATTN_DEC_NAX_PACKED_U16_SOURCE: [:0]const u8 = attnNaxFp4U16Source(true, false, true, false);
    pub const ATTN_DEC_NAX_PACKED_SPAN_U16_SOURCE: [:0]const u8 = attnNaxFp4U16Source(true, false, true, true);
    pub fn attnDecNaxSource(comptime packed_comp: bool, comptime split_k: bool, comptime ride: bool) [:0]const u8 {
        // HC runs in a separate threadgroup and returns before the attention path.
        if (packed_comp) {
            return (if (ride) ATTN_DEC_NAX_RIDE_PRE else "") ++
                attnNaxFp4U16Source(true, split_k, false, false) ++
                \\threadgroup float sp[(NSG - 1) * KT * HB];
                \\
            ++ attnDecNaxTail(true, split_k, ride);
        }
        return
        \\threadgroup float sp[(NSG - 1) * KT * HB];
        ++ "\n" ++ (if (ride)
            \\if (threadgroup_position_in_grid.x == uint(q_shape[1] / HB)) {
            \\#pragma clang fp contract(off)
            \\  if (simdgroup_index_in_threadgroup != 0u || threadgroup_position_in_grid.z != 0u) return;
            \\  const int l = threadgroup_position_in_grid.y;
            \\  threadgroup float* t_zr = sp;
        ++ "\n" ++ HC_SPLIT_LOAD ++ HC_SPLIT_BODY ++
            \\  return;
            \\}
        else
            "") ++ "\n" ++ attnDecNaxTail(false, split_k, ride);
    }
    fn attnDecNaxTail(comptime packed_comp: bool, comptime split_k: bool, comptime ride: bool) [:0]const u8 {
        return
        \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
        \\const ushort lane = thread_index_in_simdgroup;
        \\const int l = threadgroup_position_in_grid.y, h0 = threadgroup_position_in_grid.x * HB;
        \\const int p0 = meta[0], K = meta[2], window = meta[3], cap = meta[4], nc = meta[5];
        \\const int H = q_shape[1];
        \\const int pos = p0 + l;
        \\const int lo = metal::max(0, pos - window + 1);
        \\const int nw = pos - lo + 1;
        \\const int Ki = meta[6] > 0 ? metal::min(K, (pos + 1) / meta[6]) : K;
        \\const int S = int(threadgroups_per_grid.z), sp_idx = threadgroup_position_in_grid.z;
        \\const int chunk = (nw + Ki + S - 1) / S;
        \\const int t_lo = sp_idx * chunk, t_hi = metal::min(nw + Ki, t_lo + chunk);
        \\const auto keys = ring;
        // The two barriers separate producers from consumers, but neither protects an overlay
        // from late readers. Keep each group's own two heads in registers and exchange only
        // the seven remote pairs, leaving one independent word per probability.
        \\constexpr int NT = NSG * 32, TPH = NT / HB;
        \\static_assert(NSG == 8 && KT == 16 && HB == 16);
        \\const int DS = D / NSG, QS = DS / 32, OF = DS / 16;
        \\#ifdef SUSHI_METALLIB
        \\constexpr int QS_CAP = 2, OF_CAP = 4;
        \\#else
        \\constexpr int QS_CAP = QS, OF_CAP = OF;
        \\#endif
        \\const int d0 = int(sg) * DS;
        \\threadgroup uint probs[HB * KT];
        \\auto prob_index = [](int h, int k) { return (h * KT + k) ^ (h & 3) ^ ((h & 4) << 2); };
        ++ (if (split_k)
            ""
        else
            "\n" ++
                \\threadgroup float rl[HB];
        ) ++ "\n" ++
            \\const int hh = int(tid) / TPH, sub = int(tid) % TPH;
            \\constexpr float LOG2E = 1.4426950408889634f;
            \\constexpr float INV_LOG2E = 0.6931471805599453f;
        ++ (if (split_k)
            \\float m = -INFINITY, lsum = 0.0f;
        else
            \\const float sink_val = float(sink[h0 + hh]) * LOG2E;
            \\const bool sink_fin = metal::isfinite(sink_val);
            \\float m = sink_fin ? sink_val : -INFINITY, lsum = sink_fin ? 1.0f : 0.0f;
        ) ++ "\n" ++
            \\const float scale = scal[0] * LOG2E;
            \\T qt[QS_CAP][16];
            \\float o[OF_CAP * 8];
            \\#pragma clang loop unroll(full)
            \\for (int ks = 0; ks < QS_CAP; ++ks) {
            \\  if (ks >= QS) break;
            \\  #pragma clang loop unroll(full)
            \\  for (int i = 0; i < 16; ++i) qt[ks][i] = q[(size_t(l) * H + h0) * D + sushi_nax_c(lane, i % 8) * D + d0 + ks * 32 + (i / 8) * 16 + sushi_nax_r(lane, i % 8)];
            \\}
            \\#pragma clang loop unroll(full)
            \\for (int i = 0; i < OF_CAP * 8; ++i) { if (i >= OF * 8) break; o[i] = 0.0f; }
            \\const short nr0 = sushi_nax_r(lane, 0), nc0 = sushi_nax_c(lane, 0);
            // Flatten just the unpacked split tile loop to scalarize the MMA fragments.
            // MS4 wraps the same loop again, so both nested scopes use run_tiles.
        ++ "\n" ++ (if (split_k and !packed_comp and !ride)
            \\auto run_tiles = [&]() __attribute__((flatten, always_inline)) {
        else
            "") ++ "\n" ++
            \\for (int t0 = t_lo; t0 < t_hi; t0 += KT) {
            \\  const int t = t0 + int(lane % KT);
            \\  int row_source = -1;
            \\  if (t < t_hi) {
            \\    if (t < nw) row_source = (lo + t) % cap;
            \\    else {
            \\      const int c = topk[size_t(l) * K + t - nw];
            \\      if (c >= 0 && c < nc) row_source = -2 - c;
            \\    }
            \\  }
            \\  if (!metal::simd_any(row_source != -1)) continue;
            \\  auto source_row = [&](int j) { return metal::simd_shuffle(row_source, ushort(j)); };
        ++ "\n" ++ (if (packed_comp) ATTN_NAX_LOAD_FP4 else ATTN_NAX_LOAD_ROWS) ++ "\n" ++
            \\  float s[8];
            \\  #pragma clang loop unroll(full)
            \\  for (int i = 0; i < 8; ++i) s[i] = 0.0f;
            \\  #pragma clang loop unroll(full)
            \\  for (int ks = 0; ks < QS_CAP; ++ks) { if (ks >= QS) break; sushi_nax_mma<16, 32>(s, kf[ks], qt[ks]); }
            \\  // XOR maps the local pair to slot zero (omitted). Rotate the banks by
            \\  // pair so both the NAX fragment stores and the transposed reads spread out.
            \\  #pragma clang loop unroll(full)
            \\  for (int i = 0; i < 8; i += 2) {
            \\    const int pair = (int(nc0) + (i & 2)) / 2;
            \\    const int slot = pair ^ int(sg);
            \\    const int key = int(nr0) + (i >= 4 ? 8 : 0);
            \\    if (slot != 0) {
            \\      const int idx = ((slot - 1) * NSG + pair) * 32 + ((key * 2) ^ (pair * 4));
            \\      *(threadgroup float2*)(sp + idx) = float2(s[i], s[i+1]);
            \\    }
            \\  }
            \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\  // Invert sushi_nax_r/c for the local pair, then select the key half and head.
            \\  const ushort src = ushort(((sub & 3) << 1) | ((sub & 4) << 2) | ((sg & 2) >> 1) | ((sg & 4) << 1));
            \\  const float4 local = metal::simd_shuffle((sg & 1) ? float4(s[2], s[3], s[6], s[7]) : float4(s[0], s[1], s[4], s[5]), src);
            \\  const float own = local[(sub >> 3) * 2 + (hh & 1)];
            \\  float v = -INFINITY;
            \\  // TPH == KT == 16, so both half-warps already hold their own key.
            \\  if (row_source != -1) {
            \\    const int idx = int(sg) * 32 + ((sub * 2 + (hh & 1)) ^ (int(sg) * 4));
            \\    float a = 0.0f;
            \\    #pragma clang loop unroll(full)
            \\    for (int g = 0; g < NSG; ++g) {
            \\      const int slot = g ^ int(sg);
            \\      a += slot == 0 ? own : sp[(slot - 1) * NT + idx];
            \\    }
            \\    v = a * scale;
            \\    if (!metal::isfinite(v)) v = -INFINITY;
            \\  }
            \\  float tmax = v;
            \\  for (int off = TPH / 2; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
            \\  const float mn = metal::max(m, tmax);
            \\  const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
            \\  const float p = (v > -INFINITY) ? metal::exp2(v - mn) : 0.0f;
            \\  // FP32 p is in [0,1], so its top two bits are zero. Each key carries
            \\  // two bits of the head's FP32 rescale, preserving both values exactly.
            \\  probs[prob_index(hh, sub)] = as_type<uint>(p) | ((as_type<uint>(corr) >> (2 * sub)) << 30);
            \\  float psum = p;
            \\  for (int off = TPH / 2; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
            \\  lsum = lsum * corr + psum;
            \\  m = mn;
            \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\  T ah[8], al[8];
            \\  float rescale[2];
            \\  #pragma clang loop unroll(full)
            \\  for (int r = 0; r < 2; ++r) {
            \\    uint bits = 0;
            \\    #pragma clang loop unroll(full)
            \\    for (int j = 0; j < 4; ++j) {
            \\      const uint word = probs[prob_index(int(nr0) + 8 * r, int(nc0) + j)];
            \\      bits |= (word >> 30) << (2 * j);
            \\      const float prob = as_type<float>(word & 0x3fffffffu);
            \\      ah[4*r+j] = T(prob);
            \\      al[4*r+j] = T(prob - float(ah[4*r+j]));
            \\    }
            \\    // Lanes differing in bits 0 and 3 cover the four key quads of a head.
            \\    bits <<= 2 * int(nc0);
            \\    bits |= metal::simd_shuffle_xor(bits, 1);
            \\    bits |= metal::simd_shuffle_xor(bits, 8);
            \\    rescale[r] = as_type<float>(bits);
            \\  }
            \\  const float cr0 = rescale[0], cr1 = rescale[1];
            \\  #pragma clang loop unroll(full)
            \\  for (int f = 0; f < OF_CAP; ++f) {
            \\    if (f >= OF) break;
            \\    o[f * 8 + 0] *= cr0; o[f * 8 + 1] *= cr0; o[f * 8 + 2] *= cr0; o[f * 8 + 3] *= cr0;
            \\    o[f * 8 + 4] *= cr1; o[f * 8 + 5] *= cr1; o[f * 8 + 6] *= cr1; o[f * 8 + 7] *= cr1;
            \\  }
            \\  #pragma clang loop unroll(full)
            \\  for (int g = 0; g < QS_CAP; ++g) {
            \\    if (g >= QS) break;
            \\    sushi_nax_mma<32, 16>(o + g * 16, al, kf[g]);
            \\    sushi_nax_mma<32, 16>(o + g * 16, ah, kf[g]);
            \\  }
            \\}
        ++ "\n" ++ (if (split_k and !packed_comp and !ride)
            \\};
            \\run_tiles();
        else
            "") ++ "\n" ++ (if (split_k)
            \\if (sub == 0) {
            \\  const size_t base = (size_t(l) * H + h0 + hh) * S + sp_idx;
            \\  pm[base] = (m > -INFINITY) ? (m * INV_LOG2E) : -INFINITY;
            \\  pl[base] = lsum;
            \\}
            \\const int cc0 = sushi_nax_c(lane, 0);
            \\#pragma clang loop unroll(full)
            \\for (int hs = 0; hs < 2; ++hs) {
            \\  const int head = h0 + sushi_nax_r(lane, hs * 4);
            \\  const size_t base = (size_t(l) * H + head) * S + sp_idx;
            \\  device float* dst = pacc + base * D + d0 + cc0;
            \\  #pragma clang loop unroll(full)
            \\  for (int f = 0; f < OF_CAP; ++f) {
            \\    if (f >= OF) break;
            \\    *(device float4*)(dst + f * 16) = float4(
            \\      o[f * 8 + hs * 4 + 0], o[f * 8 + hs * 4 + 1],
            \\      o[f * 8 + hs * 4 + 2], o[f * 8 + hs * 4 + 3]);
            \\  }
            \\}
        else
            \\if (sub == 0) rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
            \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\const int cc0 = sushi_nax_c(lane, 0);
            \\#pragma clang loop unroll(full)
            \\for (int hs = 0; hs < 2; ++hs) {
            \\  const int row = sushi_nax_r(lane, hs * 4);
            \\  const float inv = rl[row];
            \\  const int head = h0 + row;
            \\  float v[OF_CAP][4];
            \\  #pragma clang loop unroll(full)
            \\  for (int f = 0; f < OF_CAP; ++f) {
            \\    if (f >= OF) break;
            \\    #pragma clang loop unroll(full)
            \\    for (int j = 0; j < 4; ++j) v[f][j] = float(OT(o[f * 8 + hs * 4 + j] * inv));
            \\    #pragma clang loop unroll(full)
            \\    for (int p = 0; p < 2; ++p) {
            \\      const int c = d0 + f * 16 + cc0 + p * 2;
            \\      if (RD > 0 && c >= D - RD) dsv41_rope_pair<OT>(v[f][p * 2], v[f][p * 2 + 1], pos, freqs[(c - (D - RD)) / 2]);
            \\    }
            \\  }
            \\  if (QAT) {
            \\    #pragma clang loop unroll(full)
            \\    for (int g = 0; g < OF_CAP / 2; ++g) {
            \\      if (g >= OF / 2) break;
            \\      float amax = 0.0f;
            \\      #pragma clang loop unroll(full)
            \\      for (int f = g * 2; f < g * 2 + 2; ++f)
            \\        #pragma clang loop unroll(full)
            \\        for (int j = 0; j < 4; ++j) amax = metal::max(amax, metal::abs(v[f][j]));
            \\      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
            \\      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8)));
            \\      const float sc = qat_scale<0>(amax);
            \\      #pragma clang loop unroll(full)
            \\      for (int f = g * 2; f < g * 2 + 2; ++f)
            \\        #pragma clang loop unroll(full)
            \\        for (int j = 0; j < 4; ++j) v[f][j] = float(static_cast<OT>(qat_round<0>(v[f][j], sc)));
            \\    }
            \\  }
            \\  device OT* dst_head = out + dsv41_head_at(l, head, H, meta[1], OG) * D + d0 + cc0;
            \\  #pragma clang loop unroll(full)
            \\  for (int f = 0; f < OF_CAP; ++f) {
            \\    if (f >= OF) break;
            \\    *(device metal::vec<OT, 4>*)(dst_head + f * 16) = metal::vec<OT, 4>(OT(v[f][0]), OT(v[f][1]), OT(v[f][2]), OT(v[f][3]));
            \\  }
            \\}
        );
    }
    pub const ATTN_DEC_NAX_EPI_HEADER = ATTN_NAX_HEADER ++ ATTN_EPI_HEADER ++ "\n" ++ HEAD_AT_HEADER;
    pub const ATTN_SPLIT_NAX_SOURCE = attnDecNaxSource(false, true, false);
    pub const ATTN_SPLIT_NAX_RIDE_SOURCE = attnDecNaxSource(false, true, true);
    pub const ATTN_SPLIT_NAX_PACKED_SOURCE = attnDecNaxSource(true, true, false);
    pub const ATTN_SPLIT_NAX_PACKED_RIDE_SOURCE = attnDecNaxSource(true, true, true);

    /// Zero-spill `KT = 32` `sym_i8` `unpack_f16` decode/split/span/ride attention (`8,192 B` TG, ~95 GPR MED, 0 alloca).
    /// Separate `ccodes [nc, D]` u8 (two's-complement int8) and `cscales [nc, D/G]` half; shared K==V registers reused
    /// directly between QK and 1-pass `half x half` PV (`V_SHIFT = 128.0f`).
    pub fn attnDecNaxI8Source(comptime split_k: bool, comptime ride: bool, comptime span: bool) [:0]const u8 {
        return
        \\alignas(16) threadgroup float scratch[2048];
        ++ "\n" ++ (if (ride)
            \\if (threadgroup_position_in_grid.x == uint(q_shape[1] / HB)) {
            \\#pragma clang fp contract(off)
            \\  if (simdgroup_index_in_threadgroup != 0u || threadgroup_position_in_grid.z != 0u) return;
            \\  const int l = threadgroup_position_in_grid.y;
            \\  threadgroup float* t_zr = scratch;
        ++ "\n" ++ HC_SPLIT_LOAD ++ HC_SPLIT_BODY ++
            \\  return;
            \\}
        else
            "") ++ "\n" ++
            \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
            \\const ushort lane = thread_index_in_simdgroup;
            \\const int l = int(threadgroup_position_in_grid.y), h0 = int(threadgroup_position_in_grid.x) * HB;
            \\const int p0 = meta[0], K = meta[2], window = meta[3], cap = meta[4], nc = meta[5];
            \\const int H = q_shape[1];
            \\const int pos = p0 + l;
            \\const int lo = metal::max(0, pos - window + 1);
            \\const int nw = pos - lo + 1;
            \\const int Ki = meta[6] > 0 ? metal::min(K, (pos + 1) / meta[6]) : K;
            \\const int S = int(threadgroups_per_grid.z), sp_idx = int(threadgroup_position_in_grid.z);
            \\const int total = nw + Ki;
            \\const int chunk = (total > 0) ? (((total + S - 1) / S + 31) & ~31) : 0;
            \\const int t_lo = sp_idx * chunk, t_hi = metal::min(total, t_lo + chunk);
            \\const int DS = D / NSG, QS = DS / 32;
            \\#ifdef SUSHI_METALLIB
            \\constexpr int QS_CAP = 2;
            \\#else
            \\constexpr int QS_CAP = QS;
            \\#endif
            \\const int NG = D / G;
            \\const int d0 = int(sg) * DS;
            \\const uint r = ((uint(lane) >> 2u) & 4u) | ((uint(lane) >> 1u) & 3u);
            \\const uint c = (((uint(lane) >> 2u) & 2u) | (uint(lane) & 1u)) * 4u;
            \\const uint fcol = c * 2u;
            \\const uint kd0 = uint(d0) + fcol, kd1 = uint(d0) + 32u + fcol;
            \\const uint g0 = kd0 / uint(G), g1 = kd1 / uint(G);
            \\const uint h = tid >> 4u, sub = tid & 15u;
            \\constexpr float LOG2E = 1.4426950408889634f;
            \\constexpr float INV_LOG2E = 0.6931471805599453f;
            \\constexpr float V_SHIFT = 128.0f;
        ++ (if (split_k)
            \\float peak = -INFINITY, z = 0.0f;
        else
            \\const float sink_val = sushi_fc_ld(sink, h0 + int(h), ST_DT) * LOG2E;
            \\const bool sink_fin = metal::isfinite(sink_val);
            \\float peak = sink_fin ? sink_val : -INFINITY, z = sink_fin ? 1.0f : 0.0f;
        ) ++ "\n" ++
            \\constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
            \\    16, 32, 32, false, true, true,
            \\    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
            \\constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
            \\    16, 32, 32, false, false, true,
            \\    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
            \\mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
            \\mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
            \\auto qa0 = qk_op.template get_left_input_cooperative_tensor<half, half, float>();
            \\auto qa1 = qk_op.template get_left_input_cooperative_tensor<half, half, float>();
            \\auto kb  = qk_op.template get_right_input_cooperative_tensor<half, half, float>();
            \\auto pa  = pv_op.template get_left_input_cooperative_tensor<half, half, float>();
            \\auto vb  = pv_op.template get_right_input_cooperative_tensor<half, half, float>();
            \\auto of0 = pv_op.template get_destination_cooperative_tensor<
            \\    metal::remove_addrspace_t<decltype(pa)>,
            \\    metal::remove_addrspace_t<decltype(vb)>, float>();
            \\auto of1 = pv_op.template get_destination_cooperative_tensor<
            \\    metal::remove_addrspace_t<decltype(pa)>,
            \\    metal::remove_addrspace_t<decltype(vb)>, float>();
            \\#pragma clang loop unroll(full)
            \\for (uint i = 0u; i < 16u; ++i) { of0[i] = 0.0f; of1[i] = 0.0f; }
            \\float qscale_hh = 1.0f;
            \\{
            \\  const device T* qp0 = q + (size_t(l) * H + h0 + int(r)) * D + kd0;
            \\  const device T* qp1 = q + (size_t(l) * H + h0 + int(r) + 8) * D + kd0;
            \\  const auto a00 = *(const device metal::vec<T, 8>*)(qp0);
            \\  const auto a01 = *(const device metal::vec<T, 8>*)(qp1);
            \\  if (QS > 1) {
            \\    const auto a10 = *(const device metal::vec<T, 8>*)(qp0 + 32);
            \\    const auto a11 = *(const device metal::vec<T, 8>*)(qp1 + 32);
            \\    // QSAFE: per-head finite max across all D (4 lanes/row x NSG simdgroups) in scratch[0..NSG*16-1].
            \\    float qmax0 = 0.0f, qmax1 = 0.0f;
            \\    #pragma clang loop unroll(full)
            \\    for (uint j = 0u; j < 4u; ++j) {
            \\      const float v0a = float(a00[j]), v0b = float(a00[4u + j]);
            \\      const float v1a = float(a01[j]), v1b = float(a01[4u + j]);
            \\      const float w0a = float(a10[j]), w0b = float(a10[4u + j]);
            \\      const float w1a = float(a11[j]), w1b = float(a11[4u + j]);
            \\      if (metal::isfinite(v0a)) qmax0 = metal::max(qmax0, metal::fabs(v0a));
            \\      if (metal::isfinite(v0b)) qmax0 = metal::max(qmax0, metal::fabs(v0b));
            \\      if (metal::isfinite(v1a)) qmax1 = metal::max(qmax1, metal::fabs(v1a));
            \\      if (metal::isfinite(v1b)) qmax1 = metal::max(qmax1, metal::fabs(v1b));
            \\      if (metal::isfinite(w0a)) qmax0 = metal::max(qmax0, metal::fabs(w0a));
            \\      if (metal::isfinite(w0b)) qmax0 = metal::max(qmax0, metal::fabs(w0b));
            \\      if (metal::isfinite(w1a)) qmax1 = metal::max(qmax1, metal::fabs(w1a));
            \\      if (metal::isfinite(w1b)) qmax1 = metal::max(qmax1, metal::fabs(w1b));
            \\    }
            \\    qmax0 = metal::max(qmax0, metal::simd_shuffle_xor(qmax0, ushort(1)));
            \\    qmax0 = metal::max(qmax0, metal::simd_shuffle_xor(qmax0, ushort(8)));
            \\    qmax1 = metal::max(qmax1, metal::simd_shuffle_xor(qmax1, ushort(1)));
            \\    qmax1 = metal::max(qmax1, metal::simd_shuffle_xor(qmax1, ushort(8)));
            \\    if (c == 0u) {
            \\      scratch[sg * 16u + r] = qmax0;
            \\      scratch[sg * 16u + r + 8u] = qmax1;
            \\    }
            \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\    float mh0 = 0.0f, mh1 = 0.0f, mhh = 0.0f;
            \\    #pragma clang loop unroll(full)
            \\    for (uint g = 0u; g < uint(NSG); ++g) {
            \\      mh0 = metal::max(mh0, scratch[g * 16u + r]);
            \\      mh1 = metal::max(mh1, scratch[g * 16u + r + 8u]);
            \\      mhh = metal::max(mhh, scratch[g * 16u + h]);
            \\    }
            \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\    const float inv_qs0 = 1.0f / metal::max(1.0f, mh0 * (1.0f / 16384.0f));
            \\    const float inv_qs1 = 1.0f / metal::max(1.0f, mh1 * (1.0f / 16384.0f));
            \\    qscale_hh = metal::max(1.0f, mhh * (1.0f / 16384.0f));
            \\    #pragma clang loop unroll(full)
            \\    for (uint j = 0u; j < 4u; ++j) {
            \\      qa0[j] = half(float(a00[j]) * inv_qs0);
            \\      qa0[4u + j] = half(float(a01[j]) * inv_qs1);
            \\      qa0[8u + j] = half(float(a00[4u + j]) * inv_qs0);
            \\      qa0[12u + j] = half(float(a01[4u + j]) * inv_qs1);
            \\      qa1[j] = half(float(a10[j]) * inv_qs0);
            \\      qa1[4u + j] = half(float(a11[j]) * inv_qs1);
            \\      qa1[8u + j] = half(float(a10[4u + j]) * inv_qs0);
            \\      qa1[12u + j] = half(float(a11[4u + j]) * inv_qs1);
            \\    }
            \\  } else {
            \\    float qmax0 = 0.0f, qmax1 = 0.0f;
            \\    #pragma clang loop unroll(full)
            \\    for (uint j = 0u; j < 4u; ++j) {
            \\      const float v0a = float(a00[j]), v0b = float(a00[4u + j]);
            \\      const float v1a = float(a01[j]), v1b = float(a01[4u + j]);
            \\      if (metal::isfinite(v0a)) qmax0 = metal::max(qmax0, metal::fabs(v0a));
            \\      if (metal::isfinite(v0b)) qmax0 = metal::max(qmax0, metal::fabs(v0b));
            \\      if (metal::isfinite(v1a)) qmax1 = metal::max(qmax1, metal::fabs(v1a));
            \\      if (metal::isfinite(v1b)) qmax1 = metal::max(qmax1, metal::fabs(v1b));
            \\    }
            \\    qmax0 = metal::max(qmax0, metal::simd_shuffle_xor(qmax0, ushort(1)));
            \\    qmax0 = metal::max(qmax0, metal::simd_shuffle_xor(qmax0, ushort(8)));
            \\    qmax1 = metal::max(qmax1, metal::simd_shuffle_xor(qmax1, ushort(1)));
            \\    qmax1 = metal::max(qmax1, metal::simd_shuffle_xor(qmax1, ushort(8)));
            \\    if (c == 0u) {
            \\      scratch[sg * 16u + r] = qmax0;
            \\      scratch[sg * 16u + r + 8u] = qmax1;
            \\    }
            \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\    float mh0 = 0.0f, mh1 = 0.0f, mhh = 0.0f;
            \\    #pragma clang loop unroll(full)
            \\    for (uint g = 0u; g < uint(NSG); ++g) {
            \\      mh0 = metal::max(mh0, scratch[g * 16u + r]);
            \\      mh1 = metal::max(mh1, scratch[g * 16u + r + 8u]);
            \\      mhh = metal::max(mhh, scratch[g * 16u + h]);
            \\    }
            \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\    const float inv_qs0 = 1.0f / metal::max(1.0f, mh0 * (1.0f / 16384.0f));
            \\    const float inv_qs1 = 1.0f / metal::max(1.0f, mh1 * (1.0f / 16384.0f));
            \\    qscale_hh = metal::max(1.0f, mhh * (1.0f / 16384.0f));
            \\    #pragma clang loop unroll(full)
            \\    for (uint j = 0u; j < 4u; ++j) {
            \\      qa0[j] = half(float(a00[j]) * inv_qs0);
            \\      qa0[4u + j] = half(float(a01[j]) * inv_qs1);
            \\      qa0[8u + j] = half(float(a00[4u + j]) * inv_qs0);
            \\      qa0[12u + j] = half(float(a01[4u + j]) * inv_qs1);
            \\    }
            \\  }
            \\}
            \\const float scale2 = scal[0] * LOG2E * qscale_hh;
            \\const auto z8h = metal::vec<half, 8>(half(0));
            \\for (int t0 = t_lo; t0 < t_hi; t0 += 32) {
            \\  const int tk = t0 + int(lane);
            \\  int src = -1;
            \\  if (tk < t_hi) {
            \\    if (tk < nw) src = (lo + tk) % cap;
            \\    else {
            \\      const int cid = topk[size_t(l) * K + tk - nw];
            \\      if (cid >= 0 && cid < nc) src = -2 - cid;
            \\    }
            \\  }
            \\  if (!metal::simd_any(src != -1)) continue;
            \\  const int r0 = metal::simd_shuffle(src, ushort(r));
            \\  const int r1 = metal::simd_shuffle(src, ushort(r + 8u));
            \\  const int r2 = metal::simd_shuffle(src, ushort(r + 16u));
            \\  const int r3 = metal::simd_shuffle(src, ushort(r + 24u));
            \\  auto ring_amax = [&](int s, uint kd) -> float {
            \\    if (s < 0) return 0.0f;
            \\    const auto v = *(const device metal::vec<T, 8>*)(ring + size_t(s) * D + kd);
            \\    float am = 0.0f;
            \\    #pragma clang loop unroll(full)
            \\    for (uint j = 0u; j < 8u; ++j) {
            \\      const float fv = float(v[j]);
            \\      if (metal::isfinite(fv)) am = metal::max(am, metal::fabs(fv));
            \\    }
            \\    return am;
            \\  };
            \\  float lm0 = metal::max(metal::max(ring_amax(r0, kd0), ring_amax(r1, kd0)),
            \\                         metal::max(ring_amax(r2, kd0), ring_amax(r3, kd0)));
            \\  lm0 = metal::simd_max(lm0);
            \\  const bool k_ov0 = (lm0 > 32768.0f) && metal::isfinite(lm0);
            \\  const float e0 = k_ov0 ? metal::floor(14.0f - metal::log2(lm0)) : 0.0f;
            \\  const float ks0 = k_ov0 ? metal::exp2(e0) : 1.0f;
            \\  const float inv_ks0 = k_ov0 ? metal::exp2(-e0) : 1.0f;
            \\  bool k_ov1 = false;
            \\  float ks1 = 1.0f, inv_ks1 = 1.0f;
            \\  if (QS > 1) {
            \\    float lm1 = metal::max(metal::max(ring_amax(r0, kd1), ring_amax(r1, kd1)),
            \\                           metal::max(ring_amax(r2, kd1), ring_amax(r3, kd1)));
            \\    lm1 = metal::simd_max(lm1);
            \\    k_ov1 = (lm1 > 32768.0f) && metal::isfinite(lm1);
            \\    const float e1 = k_ov1 ? metal::floor(14.0f - metal::log2(lm1)) : 0.0f;
            \\    ks1 = k_ov1 ? metal::exp2(e1) : 1.0f;
            \\    inv_ks1 = k_ov1 ? metal::exp2(-e1) : 1.0f;
            \\  }
            \\  auto ld_h = [&](int s, uint kd, uint g, bool k_ov, float ks) -> metal::vec<half, 8> {
            \\    if (s < -1) {
            \\      const size_t row = size_t(-2 - s);
            \\      const half sc = cscales[row * NG + g];
            \\      const uint2 raw = *reinterpret_cast<const device uint2*>(ccodes + row * D + kd);
            \\      half4 x0 = half4(as_type<char4>(raw.x)) * sc;
            \\      half4 x1 = half4(as_type<char4>(raw.y)) * sc;
            \\      if (k_ov) { x0 = half4(float4(x0) * ks); x1 = half4(float4(x1) * ks); }
            \\      return metal::vec<half, 8>(x0[0], x0[1], x0[2], x0[3], x1[0], x1[1], x1[2], x1[3]);
            \\    } else if (s >= 0) {
            \\      const auto v = *(const device metal::vec<T, 8>*)(ring + size_t(s) * D + kd);
            \\      metal::vec<half, 8> out;
            \\      #pragma clang loop unroll(full)
            \\      for (uint j = 0u; j < 8u; ++j) {
            \\        const float fv = float(v[j]);
            \\        out[j] = metal::isfinite(fv) ? half(k_ov ? (fv * ks) : fv) : half(0);
            \\      }
            \\      return out;
            \\    }
            \\    return z8h;
            \\  };
            \\  const auto u00 = ld_h(r0, kd0, g0, k_ov0, ks0), u01 = ld_h(r1, kd0, g0, k_ov0, ks0), u02 = ld_h(r2, kd0, g0, k_ov0, ks0), u03 = ld_h(r3, kd0, g0, k_ov0, ks0);
            \\  const auto u10 = (QS > 1) ? ld_h(r0, kd1, g1, k_ov1, ks1) : z8h;
            \\  const auto u11 = (QS > 1) ? ld_h(r1, kd1, g1, k_ov1, ks1) : z8h;
            \\  const auto u12 = (QS > 1) ? ld_h(r2, kd1, g1, k_ov1, ks1) : z8h;
            \\  const auto u13 = (QS > 1) ? ld_h(r3, kd1, g1, k_ov1, ks1) : z8h;
            \\  auto s_ct = qk_op.template get_destination_cooperative_tensor<
            \\      metal::remove_addrspace_t<decltype(qa0)>,
            \\      metal::remove_addrspace_t<decltype(kb)>, float>();
            \\  #pragma clang loop unroll(full)
            \\  for (uint i = 0u; i < 16u; ++i) s_ct[i] = 0.0f;
            \\  #pragma clang loop unroll(full)
            \\  for (uint j = 0u; j < 4u; ++j) {
            \\    kb[j] = u00[j]; kb[4u + j] = u01[j]; kb[8u + j] = u02[j]; kb[12u + j] = u03[j];
            \\    kb[16u + j] = u00[4u + j]; kb[20u + j] = u01[4u + j]; kb[24u + j] = u02[4u + j]; kb[28u + j] = u03[4u + j];
            \\  }
            \\  qk_op.run(qa0, kb, s_ct);
            \\  if (k_ov0) {
            \\    #pragma clang loop unroll(full)
            \\    for (uint i = 0u; i < 16u; ++i) s_ct[i] *= inv_ks0;
            \\  }
            \\  if (QS > 1) {
            \\    #pragma clang loop unroll(full)
            \\    for (uint j = 0u; j < 4u; ++j) {
            \\      kb[j] = u10[j]; kb[4u + j] = u11[j]; kb[8u + j] = u12[j]; kb[12u + j] = u13[j];
            \\      kb[16u + j] = u10[4u + j]; kb[20u + j] = u11[4u + j]; kb[24u + j] = u12[4u + j]; kb[28u + j] = u13[4u + j];
            \\    }
            \\    if (k_ov1) {
            \\      auto s_ct1 = qk_op.template get_destination_cooperative_tensor<
            \\          metal::remove_addrspace_t<decltype(qa1)>,
            \\          metal::remove_addrspace_t<decltype(kb)>, float>();
            \\      #pragma clang loop unroll(full)
            \\      for (uint i = 0u; i < 16u; ++i) s_ct1[i] = 0.0f;
            \\      qk_op.run(qa1, kb, s_ct1);
            \\      #pragma clang loop unroll(full)
            \\      for (uint i = 0u; i < 16u; ++i) s_ct[i] += s_ct1[i] * inv_ks1;
            \\    } else {
            \\      qk_op.run(qa1, kb, s_ct);
            \\    }
            \\  }
            \\  float score[2];
            \\  #pragma clang loop unroll(full)
            \\  for (uint aa = 0u; aa < 2u; ++aa) {
            \\    #pragma clang loop unroll(full)
            \\    for (uint i = 0u; i < 2u; ++i) {
            \\      const uint u = aa * 8u + i * 4u;
            \\      *reinterpret_cast<threadgroup float4*>(scratch + sg * 256u + (r + i * 8u) * 16u + c) =
            \\          float4(s_ct[u], s_ct[u + 1u], s_ct[u + 2u], s_ct[u + 3u]);
            \\    }
            \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\    float dot = 0.0f;
            \\    #pragma clang loop unroll(full)
            \\    for (uint i = 0u; i < 8u; ++i) dot += scratch[i * 256u + tid];
            \\    float v = (metal::simd_shuffle(src, ushort(aa * 16u + sub)) != -1) ? (dot * scale2) : -INFINITY;
            \\    if (!metal::isfinite(v)) v = -INFINITY;
            \\    score[aa] = v;
            \\    if (aa == 0u) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\  }
            \\  float next = metal::max(peak, metal::max(score[0], score[1]));
            \\  for (ushort step = 8; step; step >>= 1) next = metal::max(next, metal::simd_shuffle_xor(next, step));
            \\  const float alpha = (peak > -INFINITY) ? metal::exp2(peak - next) : 0.0f;
            \\  float sum = 0.0f;
            \\  #pragma clang loop unroll(full)
            \\  for (uint aa = 0u; aa < 2u; ++aa) {
            \\    const float p = (score[aa] > -INFINITY) ? metal::exp2(score[aa] - next) : 0.0f;
            \\    scratch[aa * 256u + tid] = p;
            \\    sum += p;
            \\  }
            \\  for (ushort step = 8; step; step >>= 1) sum += metal::simd_shuffle_xor(sum, step);
            \\  z = z * alpha + sum;
            \\  peak = next;
            \\  if (sub == h) scratch[512u + tid] = alpha;
            \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\  const float a0 = scratch[512u + r * 17u], a1 = scratch[512u + (r + 8u) * 17u];
            \\  #pragma clang loop unroll(full)
            \\  for (uint i = 0u; i < 16u; ++i) {
            \\    const float a = ((i / 4u) & 1u) ? a1 : a0;
            \\    of0[i] *= a;
            \\    if (QS > 1) of1[i] *= a;
            \\  }
            \\  #pragma clang loop unroll(full)
            \\  for (uint i = 0u; i < 4u; ++i) {
            \\    const float4 p = *reinterpret_cast<threadgroup float4*>(scratch + (i / 2u) * 256u + (r + 8u * (i & 1u)) * 16u + c);
            \\    const half4 ph = half4(p * V_SHIFT);
            \\    #pragma clang loop unroll(full)
            \\    for (uint j = 0u; j < 4u; ++j) pa[i * 4u + j] = ph[j];
            \\  }
            \\  #pragma clang loop unroll(full)
            \\  for (uint j = 0u; j < 4u; ++j) {
            \\    vb[0 + j] = u00[j]; vb[8 + j] = u00[4 + j]; vb[4 + j] = u01[j]; vb[12 + j] = u01[4 + j];
            \\    vb[16 + j] = u02[j]; vb[24 + j] = u02[4 + j]; vb[20 + j] = u03[j]; vb[28 + j] = u03[4 + j];
            \\  }
            \\  if (k_ov0) {
            \\    auto pv_tmp0 = pv_op.template get_destination_cooperative_tensor<
            \\        metal::remove_addrspace_t<decltype(pa)>,
            \\        metal::remove_addrspace_t<decltype(vb)>, float>();
            \\    #pragma clang loop unroll(full)
            \\    for (uint i = 0u; i < 16u; ++i) pv_tmp0[i] = 0.0f;
            \\    pv_op.run(pa, vb, pv_tmp0);
            \\    #pragma clang loop unroll(full)
            \\    for (uint i = 0u; i < 16u; ++i) of0[i] += pv_tmp0[i] * inv_ks0;
            \\  } else {
            \\    pv_op.run(pa, vb, of0);
            \\  }
            \\  if (QS > 1) {
            \\    #pragma clang loop unroll(full)
            \\    for (uint j = 0u; j < 4u; ++j) {
            \\      vb[0 + j] = u10[j]; vb[8 + j] = u10[4 + j]; vb[4 + j] = u11[j]; vb[12 + j] = u11[4 + j];
            \\      vb[16 + j] = u12[j]; vb[24 + j] = u12[4 + j]; vb[20 + j] = u13[j]; vb[28 + j] = u13[4 + j];
            \\    }
            \\    if (k_ov1) {
            \\      auto pv_tmp1 = pv_op.template get_destination_cooperative_tensor<
            \\          metal::remove_addrspace_t<decltype(pa)>,
            \\          metal::remove_addrspace_t<decltype(vb)>, float>();
            \\      #pragma clang loop unroll(full)
            \\      for (uint i = 0u; i < 16u; ++i) pv_tmp1[i] = 0.0f;
            \\      pv_op.run(pa, vb, pv_tmp1);
            \\      #pragma clang loop unroll(full)
            \\      for (uint i = 0u; i < 16u; ++i) of1[i] += pv_tmp1[i] * inv_ks1;
            \\    } else {
            \\      pv_op.run(pa, vb, of1);
            \\    }
            \\  }
            \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\}
        ++ "\n" ++ (if (split_k)
            \\constexpr float INV_V_SHIFT = 1.0f / V_SHIFT;
            \\auto emit_sp = [&](uint ks, const thread auto& acc) {
            \\  #pragma clang loop unroll(full)
            \\  for (uint i = 0u; i < 16u; ++i) {
            \\    const uint head = uint(h0) + r + 8u * ((i / 4u) & 1u);
            \\    pacc[((size_t(l) * H + head) * S + sp_idx) * D + uint(d0) + ks * 32u + fcol + 4u * (i / 8u) + (i & 3u)] = acc[i] * INV_V_SHIFT;
            \\  }
            \\};
            \\emit_sp(0u, of0);
            \\if (QS > 1) emit_sp(1u, of1);
            \\if (sub == 0u) {
            \\  const size_t st_idx = (size_t(l) * H + uint(h0) + h) * S + sp_idx;
            \\  pm[st_idx] = (peak > -INFINITY) ? (peak * INV_LOG2E) : -INFINITY;
            \\  pl[st_idx] = z;
            \\}
        else
            \\if (sub == 0u) scratch[h] = (z > 0.0f) ? (1.0f / (z * V_SHIFT)) : 0.0f;
            \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\const int out_row =
        ++ (if (span) "meta[7] + l;" else "l;") ++ "\n" ++
            \\auto emit_dec = [&](int ks, const thread auto& acc) {
            \\  #pragma clang loop unroll(full)
            \\  for (int hs = 0; hs < 2; ++hs) {
            \\    const int row = int(r) + hs * 8;
            \\    const float inv = scratch[row];
            \\    const int head = h0 + row;
            \\    float v[8];
            \\    #pragma clang loop unroll(full)
            \\    for (int j = 0; j < 4; ++j) {
            \\      v[j] = sushi_fc_round(acc[hs * 4 + j] * inv, OT_DT);
            \\      v[4 + j] = sushi_fc_round(acc[8 + hs * 4 + j] * inv, OT_DT);
            \\    }
            \\    if (RD > 0) {
            \\      #pragma clang fp contract(off)
            \\      #pragma clang loop unroll(full)
            \\      for (int p = 0; p < 4; ++p) {
            \\        const int ch = d0 + ks * 32 + int(fcol) + p * 2;
            \\        if (ch >= D - RD) dsv41_rope_pair_fc(v[p * 2], v[p * 2 + 1], pos, freqs[(ch - (D - RD)) / 2], OT_DT);
            \\      }
            \\    }
            \\    if (QAT) {
            \\      float amax = 0.0f;
            \\      #pragma clang loop unroll(full)
            \\      for (int j = 0; j < 8; ++j) amax = metal::max(amax, metal::abs(v[j]));
            \\      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
            \\      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8)));
            \\      const float sc_q = qat_scale<0>(amax);
            \\      #pragma clang loop unroll(full)
            \\      for (int j = 0; j < 8; ++j) v[j] = sushi_fc_round(qat_round<0>(v[j], sc_q), OT_DT);
            \\    }
            \\    const size_t dst_off = dsv41_head_at(out_row, head, H, meta[1], OG) * D + d0 + ks * 32 + int(fcol);
            \\    sushi_fc_st4(out, dst_off, float4(v[0], v[1], v[2], v[3]), OT_DT);
            \\    sushi_fc_st4(out, dst_off + 4, float4(v[4], v[5], v[6], v[7]), OT_DT);
            \\  }
            \\};
            \\emit_dec(0, of0);
            \\if (QS > 1) emit_dec(1, of1);
        );
    }
    pub const ATTN_DEC_NAX_I8_SOURCE = attnDecNaxI8Source(false, false, false);
    pub const ATTN_DEC_NAX_I8_RIDE_SOURCE = attnDecNaxI8Source(false, true, false);
    pub const ATTN_SPLIT_NAX_I8_SOURCE = attnDecNaxI8Source(true, false, false);
    pub const ATTN_SPLIT_NAX_I8_RIDE_SOURCE = attnDecNaxI8Source(true, true, false);
    pub const ATTN_DEC_NAX_I8_SPAN_SOURCE = attnDecNaxI8Source(false, false, true);
    pub const ATTN_FUSED_LOAD_ROWS =
        \\  metal::simdgroup_matrix<T, 8, 8> kv[KC][DT_CAP];
        \\  metal::simdgroup_matrix<float, 8, 8> s[KC][RT];
        \\  #pragma clang loop unroll(full)
        \\  for (int c = 0; c < KC; ++c) {
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < RT; ++r) s[c][r] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        \\    const int src = source_row(c * 8 + fm);
        \\    const device T* rp = (src >= 0) ? (keys + size_t(src) * D + d0) : ((src < -1) ? (comp + size_t(-2 - src) * D + d0) : nullptr);
        \\    #pragma clang loop unroll(full)
        \\    for (int d = 0; d < DT_CAP; ++d) {
        \\      if (d >= DT) break;
        \\      const metal::vec<T, 2> pair = rp ? *(const device metal::vec<T, 2>*)(rp + d * 8 + fn) : metal::vec<T, 2>(T(0));
        \\      kv[c][d].thread_elements()[0] = pair[0];
        \\      kv[c][d].thread_elements()[1] = pair[1];
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < RT; ++r) metal::simdgroup_multiply_accumulate(s[c][r], kv[c][d], qt[r][d], s[c][r]);
        \\    }
        \\  }
    ;

    /// Direct-to-register tile load + `K * Q^T` scoring from the FP4 compressed store (`ccodes` `[rows, D / 2]`,
    /// `cscales` `[rows, D / G]`): each picked row is decoded bit-exact with `qat_mod.unpackFp4` directly into `kv`.
    pub const ATTN_FUSED_LOAD_FP4 =
        \\  metal::simdgroup_matrix<T, 8, 8> kv[KC][DT_CAP];
        \\  metal::simdgroup_matrix<float, 8, 8> s[KC][RT];
        \\  #pragma clang loop unroll(full)
        \\  for (int c = 0; c < KC; ++c) {
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < RT; ++r) s[c][r] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        \\    const int src = source_row(c * 8 + fm);
        \\    if (src < -1) {
        \\      const size_t row = size_t(-2 - src);
        \\      const device uint8_t* code_row = ccodes + row * (D / 2);
        \\      const device uint8_t* scale_row = cscales + row * (D / G);
        \\      #pragma clang loop unroll(full)
        \\      for (int d = 0; d < DT_CAP; ++d) {
        \\        if (d >= DT) break;
        \\        const int ch = d0 + d * 8 + fn;
        \\        const uint b = uint(code_row[ch / 2]);
        \\        const float sc = scale_of(uint(scale_row[ch / G]), MODE);
        \\        const uint c0n = b & 15u, c1n = b >> 4;
        \\        const float v0 = E2M1[c0n & 7u] * sc;
        \\        const float v1 = E2M1[c1n & 7u] * sc;
        \\        kv[c][d].thread_elements()[0] = static_cast<T>((c0n & 8u) ? -v0 : v0);
        \\        kv[c][d].thread_elements()[1] = static_cast<T>((c1n & 8u) ? -v1 : v1);
        \\      }
        \\    } else {
        \\      const device T* rp = (src >= 0) ? (keys + size_t(src) * D + d0) : nullptr;
        \\      #pragma clang loop unroll(full)
        \\      for (int d = 0; d < DT_CAP; ++d) {
        \\        if (d >= DT) break;
        \\        const metal::vec<T, 2> pair = rp ? *(const device metal::vec<T, 2>*)(rp + d * 8 + fn) : metal::vec<T, 2>(T(0));
        \\        kv[c][d].thread_elements()[0] = pair[0];
        \\        kv[c][d].thread_elements()[1] = pair[1];
        \\      }
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int d = 0; d < DT_CAP; ++d) {
        \\      if (d >= DT) break;
        \\      #pragma clang loop unroll(full)
        \\      for (int r = 0; r < RT; ++r) metal::simdgroup_multiply_accumulate(s[c][r], kv[c][d], qt[r][d], s[c][r]);
        \\    }
        \\  }
    ;
    /// Non-NAX `simdgroup_matrix` MQA decode/verify attention (`HB = 16` heads/TG, `NSG = 8`, `KT = 16`), cutting M4 `G16S`
    /// KV cache DRAM reads and TG count by 16x across `L = 1..16` while keeping FP32 `P * V` accumulation and `dsv41_attn_merge`.
    fn attnDecSmatSource(comptime packed_comp: bool, comptime split_k: bool, comptime ride: bool) [:0]const u8 {
        return
        \\alignas(16) threadgroup float sp[NSG * KT * (HB + 4)];
        ++ "\n" ++ (if (ride)
            \\if (threadgroup_position_in_grid.x == uint(q_shape[1] / HB)) {
            \\#pragma clang fp contract(off)
            \\  if (simdgroup_index_in_threadgroup != 0u || threadgroup_position_in_grid.z != 0u) return;
            \\  const int l = threadgroup_position_in_grid.y;
            \\  threadgroup float* t_zr = sp;
        ++ "\n" ++ HC_SPLIT_LOAD ++ HC_SPLIT_BODY ++
            \\  return;
            \\}
        else
            "") ++ "\n" ++
            \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
            \\const ushort lane = thread_index_in_simdgroup;
            \\const int l = threadgroup_position_in_grid.y, h0 = threadgroup_position_in_grid.x * HB;
            \\const int p0 = meta[0], K = meta[2], window = meta[3], cap = meta[4], nc = meta[5];
            \\const int H = q_shape[1];
            \\const int pos = p0 + l;
            \\const int lo = metal::max(0, pos - window + 1);
            \\const int nw = pos - lo + 1;
            \\const int Ki = meta[6] > 0 ? metal::min(K, (pos + 1) / meta[6]) : K;
            \\const int S = int(threadgroups_per_grid.z), sp_idx = threadgroup_position_in_grid.z;
            \\const int chunk = (nw + Ki + S - 1) / S;
            \\const int t_lo = sp_idx * chunk, t_hi = metal::min(nw + Ki, t_lo + chunk);
            \\const auto keys = ring;
            \\constexpr int RT = HB / 8, KC = KT / 8, NT = NSG * 32, TPH = NT / HB, SP_STRIDE = HB + 4;
            \\static_assert(NSG == 8 && KT == 16 && HB == 16);
            \\const int DS = D / NSG, DT = DS / 8;
            \\#ifdef SUSHI_METALLIB
            \\constexpr int D_CAP = 512, DT_CAP = D_CAP / (NSG * 8);
            \\#else
            \\constexpr int D_CAP = D, DT_CAP = DT;
            \\#endif
            \\const int d0 = int(sg) * DS;
            \\const short qid = short(lane) / 4;
            \\const short fm = (qid & 4) + ((short(lane) / 2) % 4), fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
            \\alignas(16) threadgroup float pf[HB * KT];
            \\threadgroup float cr[HB];
        ++ (if (split_k)
            ""
        else
            "\n" ++
                \\threadgroup float rl[HB];
        ) ++ "\n" ++
            \\const int hh = int(tid) / TPH, sub = int(tid) % TPH;
            \\constexpr float LOG2E = 1.4426950408889634f;
        ++ "\n" ++ (if (split_k)
            \\constexpr float INV_LOG2E = 0.6931471805599453f;
            \\float m = -INFINITY, lsum = 0.0f;
        else
            \\#ifdef SUSHI_METALLIB
            \\const float sink_val = sushi_fc_ld(sink, h0 + hh, ST_DT) * LOG2E;
            \\#else
            \\const float sink_val = float(sink[h0 + hh]) * LOG2E;
            \\#endif
            \\const bool sink_fin = metal::isfinite(sink_val);
            \\float m = sink_fin ? sink_val : -INFINITY, lsum = sink_fin ? 1.0f : 0.0f;
        ) ++ "\n" ++
            \\const float scale = scal[0] * LOG2E;
            \\metal::simdgroup_matrix<T, 8, 8> qt[RT][DT_CAP];
            \\metal::simdgroup_matrix<float, 8, 8> o[RT][DT_CAP];
            \\#pragma clang loop unroll(full)
            \\for (int r = 0; r < RT; ++r)
            \\  #pragma clang loop unroll(full)
            \\  for (int d = 0; d < DT_CAP; ++d) {
            \\    if (d >= DT) break;
            \\    metal::simdgroup_load(qt[r][d], q + (size_t(l) * H + h0 + r * 8) * D + d0 + d * 8, D, metal::ulong2(0, 0), true);
            \\    o[r][d] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            \\  }
            \\for (int t0 = t_lo; t0 < t_hi; t0 += KT) {
            \\  const int t = t0 + int(lane % KT);
            \\  int row_source = -1;
            \\  if (t < t_hi) {
            \\    if (t < nw) row_source = (lo + t) % cap;
            \\    else {
            \\      const int c = topk[size_t(l) * K + t - nw];
            \\      if (c >= 0 && c < nc) row_source = -2 - c;
            \\    }
            \\  }
            \\  if (!metal::simd_any(row_source != -1)) continue;
            \\  auto source_row = [&](int j) { return metal::simd_shuffle(row_source, ushort(j)); };
        ++ "\n" ++ (if (packed_comp) ATTN_FUSED_LOAD_FP4 else ATTN_FUSED_LOAD_ROWS) ++ "\n" ++
            \\  #pragma clang loop unroll(full)
            \\  for (int c = 0; c < KC; ++c)
            \\    #pragma clang loop unroll(full)
            \\    for (int r = 0; r < RT; ++r) {
            \\      const auto e = s[c][r].thread_elements();
            \\      *(threadgroup float2*)(sp + (int(sg) * KT + c * 8 + fm) * SP_STRIDE + r * 8 + fn) = float2(e[0], e[1]);
            \\    }
            \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\  float v = -INFINITY;
            \\  if (row_source != -1) {
            \\    float a_sum = 0.0f;
            \\    #pragma clang loop unroll(full)
            \\    for (int g = 0; g < NSG; ++g) a_sum += sp[(g * KT + sub) * SP_STRIDE + hh];
            \\    v = a_sum * scale;
            \\    if (!metal::isfinite(v)) v = -INFINITY;
            \\  }
            \\  float tmax = v;
            \\  for (int off = TPH / 2; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
            \\  const float mn = metal::max(m, tmax), corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
            \\  const float p = (v > -INFINITY) ? metal::exp2(v - mn) : 0.0f;
            \\  pf[hh * KT + sub] = p;
            \\  float psum = p;
            \\  for (int off = TPH / 2; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
            \\  lsum = lsum * corr + psum;
            \\  m = mn;
            \\  if (sub == 0) cr[hh] = corr;
            \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\  #pragma clang loop unroll(full)
            \\  for (int r = 0; r < RT; ++r) {
            \\    const float c_scale = cr[r * 8 + fm];
            \\    if (metal::simd_any(c_scale != 1.0f)) {
            \\      #pragma clang loop unroll(full)
            \\      for (int d = 0; d < DT_CAP; ++d) {
            \\        if (d >= DT) break;
            \\        o[r][d].thread_elements()[0] *= c_scale;
            \\        o[r][d].thread_elements()[1] *= c_scale;
            \\      }
            \\    }
            \\  }
            \\  #pragma clang loop unroll(full)
            \\  for (int c = 0; c < KC; ++c) {
            \\    metal::simdgroup_matrix<float, 8, 8> af[RT];
            \\    #pragma clang loop unroll(full)
            \\    for (int r = 0; r < RT; ++r) metal::simdgroup_load(af[r], pf + r * 8 * KT + c * 8, KT);
            \\    #pragma clang loop unroll(full)
            \\    for (int d = 0; d < DT_CAP; ++d) {
            \\      if (d >= DT) break;
            \\      metal::simdgroup_matrix<float, 8, 8> vf;
            \\      vf.thread_elements()[0] = float(kv[c][d].thread_elements()[0]);
            \\      vf.thread_elements()[1] = float(kv[c][d].thread_elements()[1]);
            \\      #pragma clang loop unroll(full)
            \\      for (int r = 0; r < RT; ++r) metal::simdgroup_multiply_accumulate(o[r][d], af[r], vf, o[r][d]);
            \\    }
            \\  }
            \\}
        ++ "\n" ++ (if (split_k)
            \\if (sub == 0) {
            \\  const size_t base = (size_t(l) * H + h0 + hh) * S + sp_idx;
            \\  pm[base] = (m > -INFINITY) ? (m * INV_LOG2E) : -INFINITY;
            \\  pl[base] = lsum;
            \\}
            \\#pragma clang loop unroll(full)
            \\for (int r = 0; r < RT; ++r) {
            \\  const int head = h0 + r * 8 + fm;
            \\  const size_t base = (size_t(l) * H + head) * S + sp_idx;
            \\  device float* dst = pacc + base * D + d0 + fn;
            \\  #pragma clang loop unroll(full)
            \\  for (int d = 0; d < DT_CAP; ++d) {
            \\    if (d >= DT) break;
            \\    const auto e = o[r][d].thread_elements();
            \\    *(device float2*)(dst + d * 8) = float2(e[0], e[1]);
            \\  }
            \\}
        else
            \\if (sub == 0) rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
            \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\#pragma clang loop unroll(full)
            \\for (int r = 0; r < RT; ++r) {
            \\  const float inv = rl[r * 8 + fm];
            \\  const int head = h0 + r * 8 + fm;
            \\  float v[DT_CAP][2];
            \\  #pragma clang loop unroll(full)
            \\  for (int d = 0; d < DT_CAP; ++d) {
            \\    if (d >= DT) break;
            \\    const auto e = o[r][d].thread_elements();
            \\#ifdef SUSHI_METALLIB
            \\    v[d][0] = sushi_fc_round(e[0] * inv, OT_DT);
            \\    v[d][1] = sushi_fc_round(e[1] * inv, OT_DT);
            \\    const int c = d0 + d * 8 + fn;
            \\    if (RD > 0 && c >= D - RD) dsv41_rope_pair_fc(v[d][0], v[d][1], pos, freqs[(c - (D - RD)) / 2], OT_DT);
            \\#else
            \\    v[d][0] = float(OT(e[0] * inv));
            \\    v[d][1] = float(OT(e[1] * inv));
            \\    const int c = d0 + d * 8 + fn;
            \\    if (RD > 0 && c >= D - RD) dsv41_rope_pair<OT>(v[d][0], v[d][1], pos, freqs[(c - (D - RD)) / 2]);
            \\#endif
            \\  }
            \\  if (QAT) {
            \\    #pragma clang loop unroll(full)
            \\    for (int g = 0; g < DT_CAP / 4; ++g) {
            \\      if (g >= DT / 4) break;
            \\      float amax = 0.0f;
            \\      #pragma clang loop unroll(full)
            \\      for (int d = g * 4; d < g * 4 + 4; ++d) amax = metal::max(amax, metal::max(metal::abs(v[d][0]), metal::abs(v[d][1])));
            \\      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
            \\      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8)));
            \\      float sc_q, inv_sc;
            \\      dsv41_qat_scale0_pair(amax, sc_q, inv_sc);
            \\      #pragma clang loop unroll(full)
            \\      for (int d = g * 4; d < g * 4 + 4; d += 2) {
            \\        const float4 q4 = dsv41_qat_round0_f4(float4(v[d][0], v[d][1], v[d + 1][0], v[d + 1][1]), sc_q, inv_sc);
            \\#ifdef SUSHI_METALLIB
            \\        v[d][0] = sushi_fc_round(q4[0], OT_DT);
            \\        v[d][1] = sushi_fc_round(q4[1], OT_DT);
            \\        v[d + 1][0] = sushi_fc_round(q4[2], OT_DT);
            \\        v[d + 1][1] = sushi_fc_round(q4[3], OT_DT);
            \\#else
            \\        v[d][0] = float(static_cast<OT>(q4[0]));
            \\        v[d][1] = float(static_cast<OT>(q4[1]));
            \\        v[d + 1][0] = float(static_cast<OT>(q4[2]));
            \\        v[d + 1][1] = float(static_cast<OT>(q4[3]));
            \\#endif
            \\      }
            \\    }
            \\  }
            \\  const size_t dst_off = dsv41_head_at(l, head, H, meta[1], OG) * D + d0 + fn;
            \\  #pragma clang loop unroll(full)
            \\  for (int d = 0; d < DT_CAP; ++d) {
            \\    if (d >= DT) break;
            \\#ifdef SUSHI_METALLIB
            \\    dsv41_fc_st2(out, dst_off + d * 8, v[d][0], v[d][1], OT_DT);
            \\#else
            \\    *(device metal::vec<OT, 2>*)(out + dst_off + d * 8) = metal::vec<OT, 2>(OT(v[d][0]), OT(v[d][1]));
            \\#endif
            \\  }
            \\}
        );
    }

    pub const ATTN_DEC_SMAT_HEADER: [:0]const u8 = VEC_LOAD_HEADER;
    pub const ATTN_DEC_SMAT_EPI_HEADER: [:0]const u8 = VEC_LOAD_HEADER ++ "\n" ++ ATTN_EPI_HEADER ++ "\n" ++ HEAD_AT_HEADER;
    pub const ATTN_DEC_SMAT_SOURCE: [:0]const u8 = attnDecSmatSource(false, false, false);
    pub const ATTN_SPLIT_SMAT_SOURCE: [:0]const u8 = attnDecSmatSource(false, true, false);
    pub const ATTN_DEC_SMAT_RIDE_SOURCE: [:0]const u8 = attnDecSmatSource(false, false, true);
    pub const ATTN_SPLIT_SMAT_RIDE_SOURCE: [:0]const u8 = attnDecSmatSource(false, true, true);
    pub const ATTN_DEC_SMAT_PACKED_SOURCE: [:0]const u8 = attnDecSmatSource(true, false, false);
    pub const ATTN_SPLIT_SMAT_PACKED_SOURCE: [:0]const u8 = attnDecSmatSource(true, true, false);
    pub const ATTN_DEC_SMAT_PACKED_RIDE_SOURCE: [:0]const u8 = attnDecSmatSource(true, false, true);
    pub const ATTN_SPLIT_SMAT_PACKED_RIDE_SOURCE: [:0]const u8 = attnDecSmatSource(true, true, true);
    pub const CAND_KEYS_SOURCE =
        \\const int j = thread_position_in_grid.x, l = thread_position_in_grid.y;
        \\const int k = pos_shape[1];
        \\if (j >= k) return;
        \\const int p = pos[l * k + j];
        \\const int blk = blocks[l * blocks_shape[1] + p / BS];
        \\out[l * k + j] = blk < 0 ? 0x7fffffff : blk * BS + p % BS;
    ;
    pub const IDX_PACKED_HEADER: [:0]const u8 = qat_mod.PACK_HEADER ++
        \\template <typename C, typename S>
        \\inline float dsv41_fp4_at(C codes, S scales, int j, int G, int MODE) {
        \\  const uint byte = uint(codes[j / 2]);
        \\  const uint code = (j & 1) ? byte >> 4 : byte & 15u;
        \\  const float v = E2M1[code & 7u] * scale_of(uint(scales[j / G]), MODE);
        \\  return (code & 8u) ? -v : v;
        \\}
    ;
    pub const IDX_NAX_HEADER = IDX_PACKED_HEADER ++
        \\inline uint dsv41_load_u32(const device uchar* p) { return *(const device uint*)p; }
        \\inline uint dsv41_load_u32(const constant uchar* p) { return *(const constant uint*)p; }
        \\inline ushort dsv41_load_u16(const device uchar* p) { return *(const device ushort*)p; }
        \\inline ushort dsv41_load_u16(const constant uchar* p) { return *(const constant ushort*)p; }
        \\inline half4 dsv41_e2m1x2_half4(ushort p) {
        \\  const ushort4 nib = ushort4(p, p >> 4, p >> 8, p >> 12);
        \\  const ushort4 mag = nib & ushort4(7u);
        \\  const ushort4 lo = metal::select(ushort4(0x3c00u) + (mag << ushort4(9u)), mag * ushort4(0x3c00u), mag < ushort4(2u));
        \\  return as_type<half4>(lo | ((nib & ushort4(8u)) << ushort4(12u)));
        \\}
        \\template <typename Q, typename C, typename S, typename W, typename WS>
        \\inline float dsv41_idx_scalar(Q qf, C codes, S scales, W w, WS wsc, int l, int key) {
        \\  const auto qr = qf + size_t(l) * 32 * 128;
        \\  const auto kc = codes + size_t(key) * 64;
        \\  const auto ks = scales + size_t(key) * 4;
        \\  float dots[32];
        \\  for (int h = 0; h < 32; ++h) dots[h] = 0.0f;
        \\  for (int j = 0; j < 128; j += 4) {
        \\    const float k0 = dsv41_fp4_at(kc, ks, j, 32, 1), k1 = dsv41_fp4_at(kc, ks, j + 1, 32, 1), k2 = dsv41_fp4_at(kc, ks, j + 2, 32, 1), k3 = dsv41_fp4_at(kc, ks, j + 3, 32, 1);
        \\    for (int h = 0; h < 32; ++h) {
        \\      const auto qp = qr + h * 128 + j;
        \\      const float4 qv = float4(qp[0], qp[1], qp[2], qp[3]);
        \\      dots[h] += qv.x * k0;
        \\      dots[h] += qv.y * k1;
        \\      dots[h] += qv.z * k2;
        \\      dots[h] += qv.w * k3;
        \\    }
        \\  }
        \\  float s = 0.0f;
        \\  for (int h = 0; h < 32; ++h) s += (float(w[l * 32 + h]) * wsc[0]) * metal::max(dots[h], 0.0f);
        \\  return s;
        \\}
        \\
    ;
    pub const IDX_NAX_WIDE_SOURCE: [:0]const u8 =
        \\using B4 = metal::vec<bfloat, 4>;
        \\constexpr int KN = 32, KSTR = 128, R_PER_SG = 3, RB = 8 * R_PER_SG;
        \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
        \\const ushort lane = thread_index_in_simdgroup;
        \\const int L = q_shape[0], nb = codes_shape[0];
        \\const int l0 = int(threadgroup_position_in_grid.y) * RB;
        \\const int l_max = metal::min(l0 + RB - 1, L - 1);
        \\const int it_n = meta[3];
        \\const int tile0 = int(threadgroup_position_in_grid.x) * (it_n * KN);
        \\const int max_seen = (meta[0] + l_max + 1) / meta[1] - meta[2];
        \\if (tile0 >= max_seen) {
        \\  const int end = metal::min(nb, tile0 + it_n * KN);
        \\  for (int rr = l0; rr <= l_max; ++rr)
        \\    for (int n = tile0 + int(tid); n < end; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
        \\  return;
        \\}
        \\const short fm = sushi_nax_r(lane, 0), fn = sushi_nax_c(lane, 0);
        \\const float sc = wsc[0];
        \\int lr[R_PER_SG], seen[R_PER_SG];
        \\float w0[R_PER_SG], w1[R_PER_SG], w2[R_PER_SG], w3[R_PER_SG];
        \\#pragma clang loop unroll(full)
        \\for (int rr = 0; rr < R_PER_SG; ++rr) {
        \\  lr[rr] = l0 + int(sg) + rr * 8;
        \\  if (lr[rr] < L) {
        \\    seen[rr] = (meta[0] + lr[rr] + 1) / meta[1] - meta[2];
        \\    const size_t wb = size_t(lr[rr]) * 32;
        \\    w0[rr] = float(w[wb + fm]) * sc;
        \\    w1[rr] = float(w[wb + fm + 8]) * sc;
        \\    w2[rr] = float(w[wb + fm + 16]) * sc;
        \\    w3[rr] = float(w[wb + fm + 24]) * sc;
        \\  } else {
        \\    seen[rr] = 0;
        \\    w0[rr] = 0.0f; w1[rr] = 0.0f; w2[rr] = 0.0f; w3[rr] = 0.0f;
        \\  }
        \\}
        \\constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        \\mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
        \\alignas(16) threadgroup bfloat kt[2][KN * KSTR];
        \\const int k_local = int(tid) >> 3;
        \\const int c_sub = int(tid) & 7;
        \\const int g_sc = c_sub >> 1;
        \\auto load_raw = [&](int n0, thread uint& pk0, thread uint& pk1, thread uint& sb) {
        \\  const int kn = n0 + k_local;
        \\  if (kn < nb) {
        \\    const auto cp = codes + size_t(kn) * 64 + c_sub * 8;
        \\    pk0 = dsv41_ld_u32(cp);
        \\    pk1 = dsv41_ld_u32(cp + 4);
        \\    sb = uint(scales[size_t(kn) * 4 + g_sc]);
        \\  } else {
        \\    pk0 = 0u; pk1 = 0u; sb = 127u;
        \\  }
        \\};
        \\auto store_kt = [&](int buf, uint pk0, uint pk1, uint sb) {
        \\  threadgroup B4* dst = (threadgroup B4*)(kt[buf] + k_local * KSTR + c_sub * 16);
        \\  const float kf = sb == 0u ? 0.0f : as_type<float>(sb << 23);
        \\  dst[0] = B4(float4(dsv41_e2m1_half4(ushort(pk0 & 0xffffu))) * kf);
        \\  dst[1] = B4(float4(dsv41_e2m1_half4(ushort(pk0 >> 16))) * kf);
        \\  dst[2] = B4(float4(dsv41_e2m1_half4(ushort(pk1 & 0xffffu))) * kf);
        \\  dst[3] = B4(float4(dsv41_e2m1_half4(ushort(pk1 >> 16))) * kf);
        \\};
        \\uint npk0 = 0u, npk1 = 0u, nsb = 127u;
        \\if (tile0 < nb) {
        \\  load_raw(tile0, npk0, npk1, nsb);
        \\  store_kt(0, npk0, npk1, nsb);
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\for (int it = 0; it < it_n; ++it) {
        \\  const int n0 = tile0 + it * KN;
        \\  if (n0 >= nb) break;
        \\  if (n0 >= max_seen) {
        \\    const int end = metal::min(nb, tile0 + it_n * KN);
        \\    for (int rr = l0; rr <= l_max; ++rr)
        \\      for (int n = n0 + int(tid); n < end; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
        \\    break;
        \\  }
        \\  const int buf = it & 1;
        \\  const bool has_next = (it + 1 < it_n) && (n0 + KN < nb) && (n0 + KN < max_seen);
        \\  if (has_next) load_raw(n0 + KN, npk0, npk1, nsb);
        \\  auto kt_t = metal::tensor(kt[buf], metal::dextents<int, 2>{128, 32}, metal::array<int, 2>{1, KSTR});
        \\  auto k0 = kt_t.template slice<128, 32>(0, 0);
        \\  #pragma clang loop unroll(full)
        \\  for (int rr = 0; rr < R_PER_SG; ++rr) {
        \\    const int l = lr[rr];
        \\    if (l < L) {
        \\      if (n0 >= seen[rr]) {
        \\        const int n = n0 + int(lane);
        \\        if (n < nb) scores[size_t(l) * nb + n] = -INFINITY;
        \\      } else {
        \\        auto qt_t = metal::tensor((device bfloat*)(q + size_t(l) * 32 * 128), metal::dextents<int, 2>{128, 32}, metal::array<int, 2>{1, 128});
        \\        auto q0 = qt_t.template slice<128, 32>(0, 0);
        \\        auto c = qk_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(q0)>, metal::remove_addrspace_t<decltype(k0)>, float>();
        \\        qk_op.run(q0, k0, c);
        \\        #pragma clang loop unroll(full)
        \\        for (int u = 0; u < 2; ++u) {
        \\          float4 sv;
        \\          #pragma clang loop unroll(full)
        \\          for (int j = 0; j < 4; ++j) {
        \\            float acc = metal::max(c[u * 8 + j], 0.0f) * w0[rr]
        \\                      + metal::max(c[u * 8 + 4 + j], 0.0f) * w1[rr]
        \\                      + metal::max(c[16 + u * 8 + j], 0.0f) * w2[rr]
        \\                      + metal::max(c[16 + u * 8 + 4 + j], 0.0f) * w3[rr];
        \\            acc += metal::simd_shuffle_xor(acc, ushort(2));
        \\            acc += metal::simd_shuffle_xor(acc, ushort(4));
        \\            acc += metal::simd_shuffle_xor(acc, ushort(16));
        \\            sv[j] = acc;
        \\          }
        \\          if (fm == 0) {
        \\            const int base_n = n0 + u * 16 + int(fn);
        \\            const size_t out_off = size_t(l) * nb + base_n;
        \\            if (base_n + 4 <= seen[rr] && base_n + 4 <= nb && (out_off & 3u) == 0u) {
        \\              *(device float4*)(scores + out_off) = sv;
        \\            } else {
        \\              #pragma clang loop unroll(full)
        \\              for (int j = 0; j < 4; ++j) {
        \\                const int n = base_n + j;
        \\                if (n < nb) scores[size_t(l) * nb + n] = n < seen[rr] ? sv[j] : -INFINITY;
        \\              }
        \\            }
        \\          }
        \\        }
        \\      }
        \\    }
        \\  }
        \\  if (has_next) store_kt(buf ^ 1, npk0, npk1, nsb);
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\}
    ;
    pub const IDX_NAX_WIDE_GATHER_SOURCE: [:0]const u8 =
        \\using B4 = metal::vec<bfloat, 4>;
        \\using B8 = metal::vec<bfloat, 8>;
        \\constexpr int KN = 32;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const ushort lane = thread_index_in_simdgroup;
        \\const int L = q_shape[0], nb = codes_shape[0], KB = blocks_shape[1], NC = KB * BS;
        \\const int l = int(threadgroup_position_in_grid.y) * 8 + int(sg);
        \\if (l >= L) return;
        \\const int seen = (meta[0] + l + 1) / meta[1];
        \\const int it_n = meta[2];
        \\const int tile0 = int(threadgroup_position_in_grid.x) * (it_n * KN);
        \\const short fm = sushi_nax_r(lane, 0), fn = sushi_nax_c(lane, 0);
        \\const short fcol = short(fn * 2);
        \\const float sc_w = wsc[0];
        \\const size_t wb = size_t(l) * 32;
        \\const float w0 = float(w[wb + fm]) * sc_w;
        \\const float w1 = float(w[wb + fm + 8]) * sc_w;
        \\const float w2 = float(w[wb + fm + 16]) * sc_w;
        \\const float w3 = float(w[wb + fm + 24]) * sc_w;
        \\const device bfloat* qr = q + size_t(l) * 32 * 128 + int(fcol);
        \\const device bfloat* qh0 = qr + size_t(fm) * 128;
        \\const device bfloat* qh1 = qr + size_t(fm + 8) * 128;
        \\const device bfloat* qh2 = qr + size_t(fm + 16) * 128;
        \\const device bfloat* qh3 = qr + size_t(fm + 24) * 128;
        \\constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        \\mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
        \\auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        \\auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        \\using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
        \\using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
        \\const int byte_off = int(fcol) >> 1;
        \\for (int it = 0; it < it_n; ++it) {
        \\  const int n0 = tile0 + it * KN;
        \\  if (n0 >= NC) break;
        \\  const int n_lane = n0 + int(lane);
        \\  int mykey = 0;
        \\  bool vis = false;
        \\  if (n_lane < NC) {
        \\    const int blk = blocks[size_t(l) * KB + n_lane / BS];
        \\    const int raw_k = blk >= 0 ? blk * BS + n_lane % BS : 0;
        \\    vis = blk >= 0 && raw_k < seen && raw_k < nb;
        \\    mykey = vis ? raw_k : 0;
        \\  }
        \\  const uint vis_mask = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(vis)));
        \\  if (vis_mask == 0u) {
        \\    if (n_lane < NC) scores[size_t(l) * NC + n_lane] = -INFINITY;
        \\    continue;
        \\  }
        \\  const int k0 = metal::simd_shuffle(mykey, ushort(fm));
        \\  const int k1 = metal::simd_shuffle(mykey, ushort(fm + 8));
        \\  const int k2 = metal::simd_shuffle(mykey, ushort(fm + 16));
        \\  const int k3 = metal::simd_shuffle(mykey, ushort(fm + 24));
        \\  const uint sc_w0 = dsv41_ld_u32(scales + size_t(k0) * 4);
        \\  const uint sc_w1 = dsv41_ld_u32(scales + size_t(k1) * 4);
        \\  const uint sc_w2 = dsv41_ld_u32(scales + size_t(k2) * 4);
        \\  const uint sc_w3 = dsv41_ld_u32(scales + size_t(k3) * 4);
        \\  auto c0 = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
        \\  auto c1 = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < 16; ++i) { c0[i] = 0.0f; c1[i] = 0.0f; }
        \\  #pragma clang loop unroll(full)
        \\  for (int g = 0; g < 4; ++g) {
        \\    const int goff = byte_off + g * 16;
        \\    {
        \\      const uint pk0 = dsv41_ld_u32(codes + size_t(k0) * 64 + goff);
        \\      const uint pk1 = dsv41_ld_u32(codes + size_t(k1) * 64 + goff);
        \\      const uint sb0 = (sc_w0 >> uint(g * 8)) & 255u;
        \\      const uint sb1 = (sc_w1 >> uint(g * 8)) & 255u;
        \\      const float kf0 = sb0 == 0u ? 0.0f : as_type<float>(sb0 << 23);
        \\      const float kf1 = sb1 == 0u ? 0.0f : as_type<float>(sb1 << 23);
        \\      const B4 r0a = B4(float4(dsv41_e2m1_half4(ushort(pk0 & 0xffffu))) * kf0);
        \\      const B4 r0b = B4(float4(dsv41_e2m1_half4(ushort(pk0 >> 16))) * kf0);
        \\      const B4 r1a = B4(float4(dsv41_e2m1_half4(ushort(pk1 & 0xffffu))) * kf1);
        \\      const B4 r1b = B4(float4(dsv41_e2m1_half4(ushort(pk1 >> 16))) * kf1);
        \\      #pragma clang loop unroll(full)
        \\      for (int j = 0; j < 4; ++j) {
        \\        kb_ct[j] = r0a[j];      kb_ct[4 + j] = r1a[j];
        \\        kb_ct[16 + j] = r0b[j]; kb_ct[20 + j] = r1b[j];
        \\      }
        \\    }
        \\    {
        \\      const uint pk2 = dsv41_ld_u32(codes + size_t(k2) * 64 + goff);
        \\      const uint pk3 = dsv41_ld_u32(codes + size_t(k3) * 64 + goff);
        \\      const uint sb2 = (sc_w2 >> uint(g * 8)) & 255u;
        \\      const uint sb3 = (sc_w3 >> uint(g * 8)) & 255u;
        \\      const float kf2 = sb2 == 0u ? 0.0f : as_type<float>(sb2 << 23);
        \\      const float kf3 = sb3 == 0u ? 0.0f : as_type<float>(sb3 << 23);
        \\      const B4 r2a = B4(float4(dsv41_e2m1_half4(ushort(pk2 & 0xffffu))) * kf2);
        \\      const B4 r2b = B4(float4(dsv41_e2m1_half4(ushort(pk2 >> 16))) * kf2);
        \\      const B4 r3a = B4(float4(dsv41_e2m1_half4(ushort(pk3 & 0xffffu))) * kf3);
        \\      const B4 r3b = B4(float4(dsv41_e2m1_half4(ushort(pk3 >> 16))) * kf3);
        \\      #pragma clang loop unroll(full)
        \\      for (int j = 0; j < 4; ++j) {
        \\        kb_ct[8 + j] = r2a[j];  kb_ct[12 + j] = r3a[j];
        \\        kb_ct[24 + j] = r2b[j]; kb_ct[28 + j] = r3b[j];
        \\      }
        \\    }
        \\    {
        \\      const B8 v0 = *(const device B8*)(qh0 + g * 32);
        \\      const B8 v1 = *(const device B8*)(qh1 + g * 32);
        \\      qa_ct[0] = v0[0]; qa_ct[1] = v0[1]; qa_ct[2] = v0[2]; qa_ct[3] = v0[3];
        \\      qa_ct[4] = v1[0]; qa_ct[5] = v1[1]; qa_ct[6] = v1[2]; qa_ct[7] = v1[3];
        \\      qa_ct[8] = v0[4]; qa_ct[9] = v0[5]; qa_ct[10] = v0[6]; qa_ct[11] = v0[7];
        \\      qa_ct[12] = v1[4]; qa_ct[13] = v1[5]; qa_ct[14] = v1[6]; qa_ct[15] = v1[7];
        \\      qk_op.run(qa_ct, kb_ct, c0);
        \\    }
        \\    {
        \\      const B8 v0 = *(const device B8*)(qh2 + g * 32);
        \\      const B8 v1 = *(const device B8*)(qh3 + g * 32);
        \\      qa_ct[0] = v0[0]; qa_ct[1] = v0[1]; qa_ct[2] = v0[2]; qa_ct[3] = v0[3];
        \\      qa_ct[4] = v1[0]; qa_ct[5] = v1[1]; qa_ct[6] = v1[2]; qa_ct[7] = v1[3];
        \\      qa_ct[8] = v0[4]; qa_ct[9] = v0[5]; qa_ct[10] = v0[6]; qa_ct[11] = v0[7];
        \\      qa_ct[12] = v1[4]; qa_ct[13] = v1[5]; qa_ct[14] = v1[6]; qa_ct[15] = v1[7];
        \\      qk_op.run(qa_ct, kb_ct, c1);
        \\    }
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int u = 0; u < 2; ++u) {
        \\    float4 sv;
        \\    #pragma clang loop unroll(full)
        \\    for (int j = 0; j < 4; ++j) {
        \\      float acc = metal::max(c0[u * 8 + j], 0.0f) * w0
        \\                + metal::max(c0[u * 8 + 4 + j], 0.0f) * w1
        \\                + metal::max(c1[u * 8 + j], 0.0f) * w2
        \\                + metal::max(c1[u * 8 + 4 + j], 0.0f) * w3;
        \\      acc += metal::simd_shuffle_xor(acc, ushort(2));
        \\      acc += metal::simd_shuffle_xor(acc, ushort(4));
        \\      acc += metal::simd_shuffle_xor(acc, ushort(16));
        \\      sv[j] = acc;
        \\    }
        \\    if (fm == 0) {
        \\      const int base_n = n0 + u * 16 + int(fn);
        \\      const uint nib = (vis_mask >> (u * 16 + int(fn))) & 15u;
        \\      const size_t out_off = size_t(l) * NC + base_n;
        \\      if (nib == 15u && base_n + 4 <= NC && (out_off & 3u) == 0u) {
        \\        *(device float4*)(scores + out_off) = sv;
        \\      } else {
        \\        #pragma clang loop unroll(full)
        \\        for (int j = 0; j < 4; ++j) {
        \\          const int n = base_n + j;
        \\          if (n < NC) scores[size_t(l) * NC + n] = ((nib >> j) & 1u) ? sv[j] : -INFINITY;
        \\        }
        \\      }
        \\    }
        \\  }
        \\}
    ;
    pub const IDX_NAX_WIDE_HEADER: [:0]const u8 = ATTN_NAX_HEADER ++ ATTN_NAX_FP4_HELPER;
    /// Bit-exact `simdgroup_matrix<half, 8, 8>` dyadic integer-mantissa indexer for non-NAX Apple GPUs (`G16S` M4):
    /// uses the exact `qa`/`pq`/`sqr` layout of `dsv41_index_qprep`, producing 0-ULP identical float32 bits to
    /// `dsv41_index_scores_fp4` and `dsv41_index_scores_nax` (verified by `indexNaxTrials` at model load).
    const IDX_SMAT_COMMON =
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const ushort lane = thread_index_in_simdgroup;
        \\const int l0 = threadgroup_position_in_grid.y * RB;
        \\const int L = qf_shape[0];
        \\#ifdef SUSHI_METALLIB
        \\constexpr int NSG_CAP = 6;
        \\#else
        \\constexpr int NSG_CAP = RB * SPR;
        \\#endif
        \\threadgroup float scr[NSG_CAP * 256];
        \\const int rs = int(sg) / SPR, ks = int(sg) % SPR, l = l0 + rs;
        \\if (l >= L) return;
        \\const short qid = short(lane >> 2);
        \\const short fm = (qid & 4) + ((short(lane) >> 1) & 3);
        \\const short fn = (qid & 2) * 2 + (short(lane) & 1) * 2;
        \\#ifdef SUSHI_METALLIB
        \\const float weight = (sushi_fc_ld(w, size_t(l) * 32 + lane, W_DT) * wsc[0]) * pq[size_t(l) * 32 + lane];
        \\#else
        \\const float weight = (float(w[size_t(l) * 32 + lane]) * wsc[0]) * pq[size_t(l) * 32 + lane];
        \\#endif
        \\const int sq = sqr[l];
        \\const int seen = (meta[0] + l + 1) / meta[1];
        \\const int it_n = meta[2];
        \\threadgroup float* sc = scr + sg * 256;
        \\const int tile0 = threadgroup_position_in_grid.x * (SPR * it_n * 32);
        \\for (int it = 0; it < it_n; ++it) {
        \\  const int n0 = tile0 + (it * SPR + ks) * 32;
        \\  if (n0 >= NC) break;
        \\  const int n = n0 + int(lane);
        \\  int mykey;
        \\  bool myvis;
        \\  COLUMN(n, myvis, mykey)
        \\  if (!metal::simd_any(myvis)) {
        \\    if (n < NC) scores[size_t(l) * NC + n] = -INFINITY;
        \\    continue;
        \\  }
        \\  const uint sc_word = dsv41_load_u32(scales + size_t(mykey) * 4);
        \\  const uint bg0 = sc_word & 255u, bg1 = (sc_word >> 8) & 255u, bg2 = (sc_word >> 16) & 255u, bg3 = sc_word >> 24;
        \\  const uint bmin = metal::min(metal::min(bg0, bg1), metal::min(bg2, bg3));
        \\  const uint bmax = metal::max(metal::max(bg0, bg1), metal::max(bg2, bg3));
        \\  const bool slow = sq + int(bmax - bmin) > 9 || bmin < 88u || bmax > 168u;
        \\  const float kscale = as_type<float>((bmax - 1u) << 23);
        \\  const uint ps0 = ((15u - metal::min(bmax - bg0, 14u)) << 10) | ((15u - metal::min(bmax - bg1, 14u)) << 26);
        \\  const uint ps1 = ((15u - metal::min(bmax - bg2, 14u)) << 10) | ((15u - metal::min(bmax - bg3, 14u)) << 26);
        \\  float2 dots[2][4][2];
        \\  #pragma clang loop unroll(full)
        \\  for (int u = 0; u < 2; ++u) {
        \\    int key_p[2][2];
        \\    float kj_p[2][2];
        \\    half sv_p[2][2][4];
        \\    #pragma clang loop unroll(full)
        \\    for (int kb = 0; kb < 2; ++kb) {
        \\      #pragma clang loop unroll(full)
        \\      for (int d = 0; d < 2; ++d) {
        \\        const ushort col = ushort(16 * u + 8 * kb + fn + d);
        \\        key_p[kb][d] = metal::simd_shuffle(mykey, col);
        \\        kj_p[kb][d] = metal::simd_shuffle(kscale, col);
        \\        const uint s0 = metal::simd_shuffle(ps0, col), s1 = metal::simd_shuffle(ps1, col);
        \\        sv_p[kb][d][0] = as_type<half>(ushort(s0 & 0xffffu));
        \\        sv_p[kb][d][1] = as_type<half>(ushort(s0 >> 16));
        \\        sv_p[kb][d][2] = as_type<half>(ushort(s1 & 0xffffu));
        \\        sv_p[kb][d][3] = as_type<half>(ushort(s1 >> 16));
        \\      }
        \\    }
        \\    metal::simdgroup_matrix<float, 8, 8> c[4][2];
        \\    #pragma clang loop unroll(full)
        \\    for (int hb = 0; hb < 4; ++hb)
        \\      #pragma clang loop unroll(full)
        \\      for (int kb = 0; kb < 2; ++kb)
        \\        c[hb][kb] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        \\    #pragma clang loop unroll(full)
        \\    for (int g = 0; g < 4; ++g) {
        \\      metal::simdgroup_matrix<half, 8, 8> b[2][4];
        \\      #pragma clang loop unroll(full)
        \\      for (int kb = 0; kb < 2; ++kb) {
        \\        const ushort pk0 = dsv41_load_u16(codes + size_t(key_p[kb][0]) * 64 + g * 16 + 2 * fm);
        \\        const ushort pk1 = dsv41_load_u16(codes + size_t(key_p[kb][1]) * 64 + g * 16 + 2 * fm);
        \\        const half4 hv0 = dsv41_e2m1x2_half4(pk0) * sv_p[kb][0][g];
        \\        const half4 hv1 = dsv41_e2m1x2_half4(pk1) * sv_p[kb][1][g];
        \\        b[kb][0].thread_elements()[0] = hv0.x; b[kb][0].thread_elements()[1] = hv1.x;
        \\        b[kb][1].thread_elements()[0] = hv0.y; b[kb][1].thread_elements()[1] = hv1.y;
        \\        b[kb][2].thread_elements()[0] = hv0.z; b[kb][2].thread_elements()[1] = hv1.z;
        \\        b[kb][3].thread_elements()[0] = hv0.w; b[kb][3].thread_elements()[1] = hv1.w;
        \\      }
        \\      #pragma clang loop unroll(full)
        \\      for (int hb = 0; hb < 4; ++hb) {
        \\        const device half* qbase = qa + ((size_t(l) * 32 + hb * 8 + fm) * 4 + g) * 32 + fn;
        \\        #pragma clang loop unroll(full)
        \\        for (int kt = 0; kt < 4; ++kt) {
        \\          const half2 qpair = *(const device half2*)(qbase + kt * 8);
        \\          metal::simdgroup_matrix<half, 8, 8> a_mat;
        \\          a_mat.thread_elements()[0] = qpair.x;
        \\          a_mat.thread_elements()[1] = qpair.y;
        \\          metal::simdgroup_multiply_accumulate(c[hb][0], a_mat, b[0][kt], c[hb][0]);
        \\          metal::simdgroup_multiply_accumulate(c[hb][1], a_mat, b[1][kt], c[hb][1]);
        \\        }
        \\      }
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int hb = 0; hb < 4; ++hb)
        \\      #pragma clang loop unroll(full)
        \\      for (int kb = 0; kb < 2; ++kb) {
        \\        const auto e = c[hb][kb].thread_elements();
        \\        dots[u][hb][kb] = float2(metal::max(e[0] * kj_p[kb][0], 0.0f), metal::max(e[1] * kj_p[kb][1], 0.0f));
        \\      }
        \\  }
        \\  float s = 0.0f;
        \\  const int swz_fm = (fm & 3) | ((fm & 4) << 2);
        \\  #pragma clang loop unroll(full)
        \\  for (int hb = 0; hb < 4; ++hb) {
        \\    #pragma clang loop unroll(full)
        \\    for (int u = 0; u < 2; ++u)
        \\      #pragma clang loop unroll(full)
        \\      for (int kb = 0; kb < 2; ++kb) {
        \\        const int col0 = u * 16 + kb * 8 + fn;
        \\        sc[fm * 32 + (col0 ^ swz_fm)] = dots[u][hb][kb].x;
        \\        sc[fm * 32 + ((col0 + 1) ^ swz_fm)] = dots[u][hb][kb].y;
        \\      }
        \\    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    #pragma clang loop unroll(full)
        \\    for (int h = 0; h < 8; ++h)
        \\      s += metal::simd_shuffle(weight, ushort(hb * 8 + h)) * sc[h * 32 + (int(lane) ^ ((h & 3) | ((h & 4) << 2)))];
        \\    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  }
        \\  float res = -INFINITY;
        \\#ifdef SUSHI_METALLIB
        \\  if (myvis) res = slow ? dsv41_idx_scalar_fc(qf, codes, scales, w, wsc, l, mykey, W_DT) : s;
        \\#else
        \\  if (myvis) res = slow ? dsv41_idx_scalar(qf, codes, scales, w, wsc, l, mykey) : s;
        \\#endif
        \\  if (n < NC) scores[size_t(l) * NC + n] = res;
        \\}
    ;

    pub const IDX_SMAT_SOURCE: [:0]const u8 =
        \\const int NC = codes_shape[0];
        \\#define COLUMN(n, vis, key) { vis = (n) < NC && (n) < seen; key = metal::min((n), NC - 1); }
        \\
    ++ IDX_SMAT_COMMON;

    pub const IDX_SMAT_GATHER_SOURCE: [:0]const u8 =
        \\const int NC = blocks_shape[1] * BS;
        \\#define COLUMN(n, vis, key) { const int blk = (n) < NC ? blocks[size_t(l) * blocks_shape[1] + (n) / BS] : -1; const int raw_k = blk >= 0 ? blk * BS + (n) % BS : 0; vis = blk >= 0 && raw_k < seen && raw_k < codes_shape[0]; key = vis ? raw_k : 0; }
        \\
    ++ IDX_SMAT_COMMON;

    pub const IDX_SMAT_HEADER: [:0]const u8 = VEC_LOAD_HEADER ++ "\n" ++ IDX_NAX_HEADER;
    pub const MARKOV_PICK_SOURCE =
        \\const uint tid = thread_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        \\const int n = part_val_shape[0];
        \\float bv = -INFINITY;
        \\int bi = 0x7fffffff;
        \\for (int i = int(tid); i < n; i += 256) {
        \\  const float v = part_val[i];
        \\  const int idx = part_idx[i];
        \\  if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
        \\}
        \\const float smx = metal::simd_max(bv);
        \\const int sbi = metal::simd_min(bv == smx ? bi : 0x7fffffff);
        \\threadgroup float sg_val[8];
        \\threadgroup int sg_idx[8];
        \\if (lane == 0u) { sg_val[sg] = smx; sg_idx[sg] = sbi; }
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (sg == 0u) {
        \\  const float lv = lane < 8u ? sg_val[lane] : -INFINITY;
        \\  const int li = lane < 8u ? sg_idx[lane] : 0x7fffffff;
        \\  const float bmx = metal::simd_max(lv);
        \\  const int bbi = metal::simd_min(lv == bmx ? li : 0x7fffffff);
        \\  if (lane == 0u) pick[0] = (bbi < 0x7fffffff) ? bbi : 0;
        \\}
    ;
    pub const MARKOV_PICK_BATCH_SOURCE =
        \\const uint tid = thread_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        \\const int r = int(threadgroup_position_in_grid.y);
        \\const int n = part_val_shape[1];
        \\const size_t base = size_t(r) * size_t(n);
        \\float bv = -INFINITY;
        \\int bi = 0x7fffffff;
        \\for (int i = int(tid); i < n; i += 256) {
        \\  const float v = part_val[base + i];
        \\  const int idx = part_idx[base + i];
        \\  if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
        \\}
        \\const float smx = metal::simd_max(bv);
        \\const int sbi = metal::simd_min(bv == smx ? bi : 0x7fffffff);
        \\threadgroup float sg_val[8];
        \\threadgroup int sg_idx[8];
        \\if (lane == 0u) { sg_val[sg] = smx; sg_idx[sg] = sbi; }
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (sg == 0u) {
        \\  const float lv = lane < 8u ? sg_val[lane] : -INFINITY;
        \\  const int li = lane < 8u ? sg_idx[lane] : 0x7fffffff;
        \\  const float bmx = metal::simd_max(lv);
        \\  const int bbi = metal::simd_min(lv == bmx ? li : 0x7fffffff);
        \\  if (lane == 0u) pick[r] = (bbi < 0x7fffffff) ? bbi : 0;
        \\}
    ;
    pub const LOCAL_ARGMAX_FAST_SOURCE =
        \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        \\const int bk = int(threadgroup_position_in_grid.x), l = int(threadgroup_position_in_grid.y);
        \\const int V = logits_shape[1];
        \\const device float* xr = logits + size_t(l) * size_t(V);
        \\float bv = -INFINITY; int bi = 0x7fffffff;
        \\for (int i = bk * TG + int(tid); i < V; i += BK * TG) {
        \\  const float v = xr[i];
        \\  if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        \\}
        \\for (ushort off = 16; off > 0; off >>= 1) {
        \\  const float ov = metal::simd_shuffle_down(bv, off);
        \\  const int oi = metal::simd_shuffle_down(bi, off);
        \\  if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        \\}
        \\threadgroup float tv[TG / 32];
        \\threadgroup int ti[TG / 32];
        \\if (lane == 0u) { tv[sg] = bv; ti[sg] = bi; }
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (sg == 0u && lane == 0u) {
        \\  float fv = tv[0]; int fi = ti[0];
        \\  for (int g = 1; g < TG / 32; ++g) if (tv[g] > fv || (tv[g] == fv && ti[g] < fi)) { fv = tv[g]; fi = ti[g]; }
        \\  const int o = (l * BK + bk) * 2;
        \\  out[o + 0] = as_type<uint>(fv);
        \\  out[o + 1] = fi == 0x7fffffff ? 0xffffffffu : uint(fi) + v_off[0];
        \\}
    ;
    pub const LOCAL_ARGMAX_MASK_SOURCE =
        \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        \\const int bk = int(threadgroup_position_in_grid.x), l = int(threadgroup_position_in_grid.y);
        \\const int V = logits_shape[1];
        \\const device float* xr = logits + size_t(l) * size_t(V);
        \\float bv = -INFINITY; int bi = 0x7fffffff;
        \\for (int i = bk * TG + int(tid); i < V; i += BK * TG) {
        \\  if (mask[i] != 0) continue;
        \\  const float v = xr[i];
        \\  if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        \\}
        \\for (ushort off = 16; off > 0; off >>= 1) {
        \\  const float ov = metal::simd_shuffle_down(bv, off);
        \\  const int oi = metal::simd_shuffle_down(bi, off);
        \\  if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        \\}
        \\threadgroup float tv[TG / 32];
        \\threadgroup int ti[TG / 32];
        \\if (lane == 0u) { tv[sg] = bv; ti[sg] = bi; }
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (sg == 0u && lane == 0u) {
        \\  float fv = tv[0]; int fi = ti[0];
        \\  for (int g = 1; g < TG / 32; ++g) if (tv[g] > fv || (tv[g] == fv && ti[g] < fi)) { fv = tv[g]; fi = ti[g]; }
        \\  const int o = (l * BK + bk) * 2;
        \\  out[o + 0] = as_type<uint>(fv);
        \\  out[o + 1] = fi == 0x7fffffff ? 0xffffffffu : uint(fi) + v_off[0];
        \\}
    ;
    pub const MARKOV_PACK_SOURCE =
        \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        \\const int n = part_val_shape[0];
        \\float bv = -INFINITY; int bi = 0x7fffffff;
        \\for (int i = int(tid); i < n; i += 256) {
        \\  const float v = part_val[i];
        \\  const int idx = part_idx[i];
        \\  if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
        \\}
        \\for (ushort off = 16; off > 0; off >>= 1) {
        \\  const float ov = metal::simd_shuffle_down(bv, off);
        \\  const int oi = metal::simd_shuffle_down(bi, off);
        \\  if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        \\}
        \\threadgroup float sv[8]; threadgroup int si[8];
        \\if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (sg == 0u && lane == 0u) {
        \\  float fv = sv[0]; int fi = si[0];
        \\  for (int g = 1; g < 8; ++g) if (sv[g] > fv || (sv[g] == fv && si[g] < fi)) { fv = sv[g]; fi = si[g]; }
        \\  out[0] = as_type<uint>(fv);
        \\  out[1] = fi == 0x7fffffff ? 0xffffffffu : uint(fi) + v_off[0];
        \\}
    ;
    pub const MARKOV_GLOBAL_PICK_SOURCE =
        \\const int n = gathered_shape[0];
        \\float fv = -INFINITY; uint fi = 0xffffffffu;
        \\for (int r = 0; r < n; ++r) {
        \\  const float v = as_type<float>(gathered[r * 2 + 0]);
        \\  const uint idx = gathered[r * 2 + 1];
        \\  if (v > fv || (v == fv && idx < fi)) { fv = v; fi = idx; }
        \\}
        \\pick[0] = (fi == 0xffffffffu) ? 0 : int(fi);
    ;
    pub const GLOBAL_PICK_U32_SOURCE =
        \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        \\const int l = int(threadgroup_position_in_grid.y);
        \\const int L = int(threadgroups_per_grid.y);
        \\const int n = gathered_shape[0];
        \\float fv = -INFINITY; uint fi = 0xffffffffu;
        \\if (L <= 1) {
        \\  for (int r = int(tid); r < n; r += 256) {
        \\    const float v = as_type<float>(gathered[r * 2 + 0]);
        \\    const uint idx = gathered[r * 2 + 1];
        \\    if (v > fv || (v == fv && idx < fi)) { fv = v; fi = idx; }
        \\  }
        \\} else {
        \\  const int bk = 32;
        \\  const int stride = L * bk;
        \\  const int sz = n / stride;
        \\  const int total = sz * bk;
        \\  for (int k = int(tid); k < total; k += 256) {
        \\    const int rk = k / bk;
        \\    const int b = k - rk * bk;
        \\    const int r = (rk * L + l) * bk + b;
        \\    const float v = as_type<float>(gathered[r * 2 + 0]);
        \\    const uint idx = gathered[r * 2 + 1];
        \\    if (v > fv || (v == fv && idx < fi)) { fv = v; fi = idx; }
        \\  }
        \\}
        \\for (ushort off = 16; off > 0; off >>= 1) {
        \\  const float ov = metal::simd_shuffle_down(fv, off);
        \\  const uint oi = metal::simd_shuffle_down(fi, off);
        \\  if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
        \\}
        \\threadgroup float tv[8];
        \\threadgroup uint ti[8];
        \\if (lane == 0u) { tv[sg] = fv; ti[sg] = fi; }
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (sg == 0u && lane == 0u) {
        \\  float bv = tv[0]; uint bi = ti[0];
        \\  for (int g = 1; g < 8; ++g) if (tv[g] > bv || (tv[g] == bv && ti[g] < bi)) { bv = tv[g]; bi = ti[g]; }
        \\  pick[l] = (bi == 0xffffffffu) ? 0u : bi;
        \\}
    ;
    pub const STITCH_VOCAB_SOURCE =
        \\const int idx = int(thread_position_in_grid.x), l = int(thread_position_in_grid.y);
        \\const int total_u4 = HG * U4G;
        \\if (idx >= total_u4) return;
        \\const int L = gathered_shape[0] / SZ;
        \\const int base_g = HG / SZ, extra = HG % SZ;
        \\const int pad_g = base_g + (extra > 0 ? 1 : 0);
        \\const int split_g = extra * (base_g + 1);
        \\const int g = idx / U4G, u = idx % U4G;
        \\const int rk = g < split_g ? g / (base_g + 1) : extra + (g - split_g) / base_g;
        \\const int g_in_rk = g < split_g ? g % (base_g + 1) : (g - split_g) % base_g;
        \\const device metal::uint4* src = (const device metal::uint4*)gathered;
        \\device metal::uint4* dst = (device metal::uint4*)out;
        \\dst[size_t(l) * total_u4 + idx] = src[(size_t(rk) * L + l) * (pad_g * U4G) + g_in_rk * U4G + u];
    ;
    pub const HC_SPLIT_GLOBAL = "threadgroup float t_zr[64];\n" ++ HC_SPLIT_LOAD;
    pub const HC_SPLIT_LOAD =
        \\const int lane = int(thread_index_in_simdgroup);
        \\const int hc_mix = (2 + HC) * HC;
        \\if (z_shape[1] == (hc_mix + 1) * (HC + 1)) {
        \\  const device float* zp = z + size_t(l) * size_t(z_shape[1]);
        \\  const device float* sp_row = zp + hc_mix * (HC + 1);
        \\  float sq = 0.0f;
        \\  for (int i = 0; i < HC; ++i) sq += sp_row[i];
        \\  const float inv_rms = metal::precise::rsqrt(sq * sp_row[HC] + eps[0]);
        \\  for (int m = int(lane); m < hc_mix; m += 32) {
        \\    const device float* mp = zp + m * (HC + 1);
        \\    float a = 0.0f;
        \\    for (int i = 0; i < HC; ++i) a += mp[i];
        \\    t_zr[m] = a * inv_rms + mp[HC];
        \\  }
        \\} else {
        \\  const device float* zp = z + size_t(l) * hc_mix;
        \\  for (int m = int(lane); m < hc_mix; m += 32) t_zr[m] = zp[m];
        \\}
        \\metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const threadgroup float* zr = t_zr;
        \\#define HC_SPLIT_PRE(i, v) pre[l * HC + (i)] = (v)
        \\#define HC_SPLIT_POST(i, v) post[l * HC + (i)] = (v)
        \\#define HC_SPLIT_COMB(i, v) comb[l * HC * HC + (i)] = (v)
        \\
    ;
    pub const HC_SPLIT_BODY = hck.HC_SPLIT_BODY;
    pub const HC_SPLIT_PART_SOURCE: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\const int l = threadgroup_position_in_grid.y;
        \\if (HC == 4) {
        \\  // Assign the first 16 lanes directly to Sinkhorn, then pre and post.
        \\  // Five-float records and 125-float rows only guarantee scalar alignment.
        \\  const uint lane = thread_index_in_simdgroup;
        \\  const device float* zp = z + size_t(l) * 125;
        \\  const float4 sq = *(const device metal::packed_float4*)(zp + 120);
        \\  const float inv = metal::precise::rsqrt((((0.0f + sq.x) + sq.y) + sq.z + sq.w) * zp[124] + eps[0]);
        \\  float v = 0.0f;
        \\  if (lane < 24) {
        \\    const uint m = lane < 16 ? lane + 8 : lane - 16;
        \\    const device float* mp = zp + m * 5;
        \\    const float4 p = *(const device metal::packed_float4*)mp;
        \\    v = (((0.0f + p.x) + p.y) + p.z + p.w) * inv + mp[4];
        \\  }
        \\  const float e = eps[1];
        \\  if (lane >= 16 && lane < 20) pre[l * 4 + lane - 16] = 1.0f / (1.0f + metal::precise::exp(-v)) + e;
        \\  if (lane >= 20 && lane < 24) post[l * 4 + lane - 20] = 2.0f / (1.0f + metal::precise::exp(-v));
        \\  const ushort a = (lane & 15) / 4, b = lane % 4;
        \\  float mx = metal::simd_shuffle(v, a * HC);
        \\  for (ushort k = 1; k < HC; ++k) mx = metal::max(mx, metal::simd_shuffle(v, a * HC + k));
        \\  v = metal::precise::exp(v - mx);
        \\  float sm = 0.0f;
        \\  for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, a * HC + k);
        \\  v = v / sm + e;
        \\  for (int t = 0; t < 2 * ITERS - 1; ++t) {
        \\    const bool rows = t % 2 == 1;
        \\    sm = 0.0f;
        \\    for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, rows ? a * HC + k : k * HC + b);
        \\    v = v / (sm + e);
        \\  }
        \\  if (lane < 16) comb[l * 16 + lane] = v;
        \\  return;
        \\}
    ++ "\n" ++ HC_SPLIT_GLOBAL ++ HC_SPLIT_BODY;
    pub const SEG_FFN_IN_HEADER: [:0]const u8 =
        \\inline void dsv41_seg_release() {
        \\  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
        \\  threadgroup_barrier(metal::mem_flags::mem_device);
        \\}
        \\inline void dsv41_seg_acquire() {
        \\  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
        \\}
        \\#if __METAL_VERSION__ >= 320
        \\inline uint dsv41_seg_read_u32(const device uint* p, uint i) {
        \\  return ((const device coherent(device) uint*)p)[i];
        \\}
        \\inline void dsv41_seg_write_u32(device uint* p, uint i, uint v) {
        \\  ((device coherent(device) uint*)p)[i] = v;
        \\}
        \\#else
        \\inline uint dsv41_seg_read_u32(const device uint* p, uint i) {
        \\  return atomic_load_explicit((device atomic_uint*)(p + i), metal::memory_order_relaxed);
        \\}
        \\inline void dsv41_seg_write_u32(device uint* p, uint i, uint v) {
        \\  atomic_store_explicit((device atomic_uint*)(p + i), v, metal::memory_order_relaxed);
        \\}
        \\#endif
        \\inline float dsv41_seg_read_f32(const device float* p, uint i) {
        \\  return as_type<float>(dsv41_seg_read_u32((const device uint*)p, i));
        \\}
        \\inline void dsv41_seg_write_f32(device float* p, uint i, float v) {
        \\  dsv41_seg_write_u32((device uint*)p, i, as_type<uint>(v));
        \\}
    ;
    pub const SEG_FFN_IN_BODY: [:0]const u8 =
        \\const int MIX = (2 + HC) * HC;
        \\const int PL = MIX + 1;
        \\const int NCH = D / 8;
        \\const int NC = D / 512;
        \\const int W = D / P;
        \\const int tg = int(threadgroup_position_in_grid.x);
        \\#if defined(SEG_RG_CAP)
        \\const int NRT = (E + 7) / 8;
        \\if (tg >= P + NRT) return;
        \\#else
        \\const int NRT = G * ((R + RG - 1) / RG);
        \\#endif
        \\const int TH = RG * NCH * 4;
        \\const int tid = int(thread_index_in_threadgroup);
        \\const uint lane = thread_index_in_simdgroup;
        \\const int sg = int(simdgroup_index_in_threadgroup);
        \\#ifdef SEG_TGM4_CAP
        \\threadgroup float4 tgm4[SEG_TGM4_CAP];
        \\#elif defined(SUSHI_METALLIB)
        \\threadgroup float4 tgm4[2040];
        \\#else
        \\const int T0 = TH + 16 * RG;
        \\const int T1 = R * PL;
        \\const int T2 = 2 * R * E;
        \\const int TGM = (T0 > T1 ? (T0 > T2 ? T0 : T2) : (T1 > T2 ? T1 : T2));
        \\threadgroup float4 tgm4[(TGM + 3) / 4];
        \\#endif
        \\threadgroup float* tgm = (threadgroup float*)tgm4;
        \\threadgroup uint last;
        \\const bool is_mix = tg < P;
        \\
        \\if (is_mix) {
        \\  const int d = tg * W + 4 * int(lane);
        \\  const int m0 = sg * (MIX / 8);
        \\#if defined(SEG_RG_CAP)
        \\#if SEG_EXPAND
        \\  if (sg == 0) {
        \\    const auto po = spost;
        \\    const auto cb = scomb;
        \\    float sv[4][4];
        \\    for (int j = 0; j < 4; ++j) {
        \\      const uint2 v = *(const device uint2*)(x + (size_t)j * D + d);
        \\      sv[j][0] = as_type<float>(v.x << 16);
        \\      sv[j][1] = as_type<float>(v.x & 0xffff0000u);
        \\      sv[j][2] = as_type<float>(v.y << 16);
        \\      sv[j][3] = as_type<float>(v.y & 0xffff0000u);
        \\    }
        \\    const uint2 yw = *(const device uint2*)(y + d);
        \\    const float yv[4] = {as_type<float>(yw.x << 16), as_type<float>(yw.x & 0xffff0000u), as_type<float>(yw.y << 16), as_type<float>(yw.y & 0xffff0000u)};
        \\    uint2 packed[4];
        \\    for (int i = 0; i < 4; ++i) {
        \\      uint bits[4];
        \\      for (int c = 0; c < 4; ++c) {
        \\        float a = 0.0f;
        \\        for (int j = 0; j < 4; ++j) a = metal::fma(cb[j * 4 + i], sv[j][c], a);
        \\        const T o = T(metal::fma(po[i], yv[c], a));
        \\        tgm[(4 * i + c) * 32 + lane] = float(o);
        \\        bits[c] = uint(as_type<ushort>(o));
        \\      }
        \\      packed[i] = uint2(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16));
        \\    }
        \\    for (int i = 0; i < 4; ++i) *(device uint2*)(x1 + (size_t)i * D + d) = packed[i];
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\#endif
        \\  float dd[3] = {0.0f, 0.0f, 0.0f};
        \\  float s2 = 0.0f;
        \\  for (int i = 0; i < 4; ++i) {
        \\#if SEG_EXPAND
        \\    const float x0 = tgm[(4 * i + 0) * 32 + lane];
        \\    const float x1v = tgm[(4 * i + 1) * 32 + lane];
        \\    const float x2 = tgm[(4 * i + 2) * 32 + lane];
        \\    const float x3 = tgm[(4 * i + 3) * 32 + lane];
        \\#else
        \\    const uint2 xv = *(const device uint2*)(x + (size_t)i * D + d);
        \\    const float x0 = as_type<float>(xv.x << 16);
        \\    const float x1v = as_type<float>(xv.x & 0xffff0000u);
        \\    const float x2 = as_type<float>(xv.y << 16);
        \\    const float x3 = as_type<float>(xv.y & 0xffff0000u);
        \\#endif
        \\    if (sg == 0) {
        \\      s2 = metal::fma(x0, x0, s2);
        \\      s2 = metal::fma(x1v, x1v, s2);
        \\      s2 = metal::fma(x2, x2, s2);
        \\      s2 = metal::fma(x3, x3, s2);
        \\    }
        \\    for (int a = 0; a < 3; ++a) {
        \\      const float4 fv = *(const device float4*)(fn + (size_t)(m0 + a) * (4 * D) + i * D + d);
        \\      dd[a] = metal::fma(x0, fv.x, dd[a]);
        \\      dd[a] = metal::fma(x1v, fv.y, dd[a]);
        \\      dd[a] = metal::fma(x2, fv.z, dd[a]);
        \\      dd[a] = metal::fma(x3, fv.w, dd[a]);
        \\    }
        \\  }
        \\  for (int a = 0; a < 3; ++a) {
        \\    const float t = metal::simd_sum(dd[a]);
        \\    if (lane == 0) dsv41_seg_write_f32(parts, uint((size_t)tg * PL + m0 + a), t);
        \\  }
        \\  if (sg == 0) {
        \\    const float t = metal::simd_sum(s2);
        \\    if (lane == 0) dsv41_seg_write_f32(parts, uint((size_t)tg * PL + MIX), t);
        \\  }
        \\#else
        \\#ifdef SUSHI_METALLIB
        \\  float4 f[3][4];
        \\#else
        \\  float4 f[MIX / 8][HC];
        \\#endif
        \\  for (int a = 0; a < MIX / 8; ++a) for (int i = 0; i < HC; ++i)
        \\    f[a][i] = *(const device float4*)(fn + (size_t)(m0 + a) * (HC * D) + i * D + d);
        \\  #pragma clang loop unroll(disable)
        \\  for (int r = 0; r < R; ++r) {
        \\#ifdef SUSHI_METALLIB
        \\    float xs[16];
        \\#else
        \\    float xs[HC * 4];
        \\#endif
        \\#if SEG_EXPAND
        \\    const auto po = spost + r * HC;
        \\    const auto cb = scomb + r * HC * HC;
        \\#ifdef SUSHI_METALLIB
        \\    float sv[4][4];
        \\#else
        \\    float sv[HC][4];
        \\#endif
        \\    for (int j = 0; j < HC; ++j) {
        \\      const uint2 v = *(const device uint2*)(x + ((size_t)r * HC + j) * D + d);
        \\      sv[j][0] = as_type<float>(v.x << 16);
        \\      sv[j][1] = as_type<float>(v.x & 0xffff0000u);
        \\      sv[j][2] = as_type<float>(v.y << 16);
        \\      sv[j][3] = as_type<float>(v.y & 0xffff0000u);
        \\    }
        \\    const uint2 yw = *(const device uint2*)(y + (size_t)r * D + d);
        \\    const float yv[4] = {as_type<float>(yw.x << 16), as_type<float>(yw.x & 0xffff0000u), as_type<float>(yw.y << 16), as_type<float>(yw.y & 0xffff0000u)};
        \\#ifdef SUSHI_METALLIB
        \\    uint2 packed[4];
        \\#else
        \\    uint2 packed[HC];
        \\#endif
        \\    for (int i = 0; i < HC; ++i) {
        \\      uint bits[4];
        \\      for (int c = 0; c < 4; ++c) {
        \\        float a = 0.0f;
        \\        for (int j = 0; j < HC; ++j) a = metal::fma(cb[j * HC + i], sv[j][c], a);
        \\        const T o = T(metal::fma(po[i], yv[c], a));
        \\        xs[4 * i + c] = float(o);
        \\        bits[c] = uint(as_type<ushort>(o));
        \\      }
        \\      packed[i] = uint2(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16));
        \\    }
        \\    if (sg == 0) for (int i = 0; i < HC; ++i) *(device uint2*)(x1 + ((size_t)r * HC + i) * D + d) = packed[i];
        \\#else
        \\    for (int i = 0; i < HC; ++i) {
        \\      const uint2 v = *(const device uint2*)(x + ((size_t)r * HC + i) * D + d);
        \\      xs[4 * i + 0] = as_type<float>(v.x << 16);
        \\      xs[4 * i + 1] = as_type<float>(v.x & 0xffff0000u);
        \\      xs[4 * i + 2] = as_type<float>(v.y << 16);
        \\      xs[4 * i + 3] = as_type<float>(v.y & 0xffff0000u);
        \\    }
        \\#endif
        \\#ifdef SUSHI_METALLIB
        \\    float dd[3] = {0.0f, 0.0f, 0.0f};
        \\#else
        \\    float dd[MIX / 8] = {0.0f, 0.0f, 0.0f};
        \\#endif
        \\    float s2 = 0.0f;
        \\    for (int k = 0; k < HC * 4; ++k) {
        \\      const float v = xs[k];
        \\      s2 = metal::fma(v, v, s2);
        \\      for (int a = 0; a < MIX / 8; ++a) dd[a] = metal::fma(v, f[a][k / 4][k % 4], dd[a]);
        \\    }
        \\    for (int a = 0; a < MIX / 8; ++a) {
        \\      const float t = metal::simd_sum(dd[a]);
        \\      if (lane == 0) dsv41_seg_write_f32(parts, uint(((size_t)r * P + tg) * PL + m0 + a), t);
        \\    }
        \\    if (sg == 0) {
        \\      const float t = metal::simd_sum(s2);
        \\      if (lane == 0) dsv41_seg_write_f32(parts, uint(((size_t)r * P + tg) * PL + MIX), t);
        \\    }
        \\  }
        \\#endif
        \\} else {
        \\  threadgroup uint4* h2s = (threadgroup uint4*)tgm4;
        \\  threadgroup float* red = tgm + TH;
        \\  const int rt = tg - P;
        \\#if defined(SEG_RG_CAP)
        \\  const int gi = rt;
        \\  const int e = gi * 8 + sg;
        \\  float ss0 = 0.0f;
        \\  const float4 pr = *(const device float4*)spre;
        \\#if SEG_EXPAND
        \\  const float4 po = *(const device float4*)spost;
        \\  const float4 cb0 = *(const device float4*)(scomb + 0);
        \\  const float4 cb1 = *(const device float4*)(scomb + 4);
        \\  const float4 cb2 = *(const device float4*)(scomb + 8);
        \\  const float4 cb3 = *(const device float4*)(scomb + 12);
        \\#endif
        \\  for (int j = 0; j < 3; ++j) {
        \\    const int q = tid + 256 * j;
        \\    if (q < NCH) {
        \\      const uint4 x0 = *(const device uint4*)(x + 0 * D + 8 * q);
        \\      const uint4 x1q = *(const device uint4*)(x + 1 * D + 8 * q);
        \\      const uint4 x2q = *(const device uint4*)(x + 2 * D + 8 * q);
        \\      const uint4 x3q = *(const device uint4*)(x + 3 * D + 8 * q);
        \\#if SEG_EXPAND
        \\      const uint4 yq = *(const device uint4*)(y + 8 * q);
        \\      const uint yd[4] = {yq.x, yq.y, yq.z, yq.w};
        \\#endif
        \\      const uint x0w[4] = {x0.x, x0.y, x0.z, x0.w};
        \\      const uint x1w[4] = {x1q.x, x1q.y, x1q.z, x1q.w};
        \\      const uint x2w[4] = {x2q.x, x2q.y, x2q.z, x2q.w};
        \\      const uint x3w[4] = {x3q.x, x3q.y, x3q.z, x3q.w};
        \\      uint hw[4];
        \\      for (int i = 0; i < 4; ++i) {
        \\        const float4 c0 = float4(as_type<float>(x0w[i] << 16), as_type<float>(x1w[i] << 16), as_type<float>(x2w[i] << 16), as_type<float>(x3w[i] << 16));
        \\        const float4 c1 = float4(as_type<float>(x0w[i] & 0xffff0000u), as_type<float>(x1w[i] & 0xffff0000u), as_type<float>(x2w[i] & 0xffff0000u), as_type<float>(x3w[i] & 0xffff0000u));
        \\#if SEG_EXPAND
        \\        const float y0 = as_type<float>(yd[i] << 16), y1 = as_type<float>(yd[i] & 0xffff0000u);
        \\        const float4 o0v = float4(
        \\          float(T(metal::fma(po.x, y0, metal::fma(cb3.x, c0.w, metal::fma(cb2.x, c0.z, metal::fma(cb1.x, c0.y, cb0.x * c0.x)))))),
        \\          float(T(metal::fma(po.y, y0, metal::fma(cb3.y, c0.w, metal::fma(cb2.y, c0.z, metal::fma(cb1.y, c0.y, cb0.y * c0.x)))))),
        \\          float(T(metal::fma(po.z, y0, metal::fma(cb3.z, c0.w, metal::fma(cb2.z, c0.z, metal::fma(cb1.z, c0.y, cb0.z * c0.x)))))),
        \\          float(T(metal::fma(po.w, y0, metal::fma(cb3.w, c0.w, metal::fma(cb2.w, c0.z, metal::fma(cb1.w, c0.y, cb0.w * c0.x))))))
        \\        );
        \\        const float4 o1v = float4(
        \\          float(T(metal::fma(po.x, y1, metal::fma(cb3.x, c1.w, metal::fma(cb2.x, c1.z, metal::fma(cb1.x, c1.y, cb0.x * c1.x)))))),
        \\          float(T(metal::fma(po.y, y1, metal::fma(cb3.y, c1.w, metal::fma(cb2.y, c1.z, metal::fma(cb1.y, c1.y, cb0.y * c1.x)))))),
        \\          float(T(metal::fma(po.z, y1, metal::fma(cb3.z, c1.w, metal::fma(cb2.z, c1.z, metal::fma(cb1.z, c1.y, cb0.z * c1.x)))))),
        \\          float(T(metal::fma(po.w, y1, metal::fma(cb3.w, c1.w, metal::fma(cb2.w, c1.z, metal::fma(cb1.w, c1.y, cb0.w * c1.x))))))
        \\        );
        \\        const T hv0 = T(metal::dot(pr, o0v));
        \\        const T hv1 = T(metal::dot(pr, o1v));
        \\#else
        \\        const T hv0 = T(metal::dot(pr, c0));
        \\        const T hv1 = T(metal::dot(pr, c1));
        \\#endif
        \\        const float hf0 = float(hv0), hf1 = float(hv1);
        \\        ss0 = metal::fma(hf0, hf0, ss0);
        \\        ss0 = metal::fma(hf1, hf1, ss0);
        \\        hw[i] = uint(as_type<ushort>(hv0)) | (uint(as_type<ushort>(hv1)) << 16);
        \\      }
        \\      h2s[q] = uint4(hw[0], hw[1], hw[2], hw[3]);
        \\    }
        \\  }
        \\  {
        \\    const float t = metal::simd_sum(ss0);
        \\    if (lane == 0) red[sg] = t;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  float inv0;
        \\  {
        \\    float tot = 0.0f;
        \\    for (int g = 0; g < 8; ++g) tot += red[g];
        \\    inv0 = metal::precise::rsqrt(tot / float(D) + eps[0]);
        \\  }
        \\  for (int j = 0; j < 3; ++j) {
        \\    const int q = tid + 256 * j;
        \\    if (q < NCH) {
        \\      const uint4 wq = ((const device uint4*)w)[q];
        \\      const uint wn[4] = {wq.x, wq.y, wq.z, wq.w};
        \\      const uint4 h = h2s[q];
        \\      const uint wd[4] = {h.x, h.y, h.z, h.w};
        \\      uint o[4];
        \\      for (int i = 0; i < 4; ++i) {
        \\        const float a = as_type<float>(wd[i] << 16), b = as_type<float>(wd[i] & 0xffff0000u);
        \\        const float wa = as_type<float>(wn[i] << 16), wb = as_type<float>(wn[i] & 0xffff0000u);
        \\        const T ha = T(wa) * T(a * inv0), hb = T(wb) * T(b * inv0);
        \\        o[i] = (uint(as_type<ushort>(hb)) << 16) | uint(as_type<ushort>(ha));
        \\      }
        \\      const uint4 ov = uint4(o[0], o[1], o[2], o[3]);
        \\      h2s[q] = ov;
        \\      if (q % NRT == gi) ((device uint4*)h2)[q] = ov;
        \\    }
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  float acc[2] = {};
        \\  for (int c = 0; c < NC; ++c) {
        \\    #pragma clang loop unroll(full)
        \\    for (int side = 0; side < 2; ++side) {
        \\      const int q = (side * NC + c) * 32 + lane;
        \\      const uint4 gwc = e < E ? ((const device uint4*)(gate_w + (size_t)e * D))[q] : uint4(0u);
        \\      const uint4 hx = h2s[q];
        \\      const uint gv[4] = {gwc.x, gwc.y, gwc.z, gwc.w};
        \\      const uint hw[4] = {hx.x, hx.y, hx.z, hx.w};
        \\      for (int i = 0; i < 4; ++i) {
        \\        acc[side] = metal::fma(as_type<float>(hw[i] << 16), as_type<float>(gv[i] << 16), acc[side]);
        \\        acc[side] = metal::fma(as_type<float>(hw[i] & 0xffff0000u), as_type<float>(gv[i] & 0xffff0000u), acc[side]);
        \\      }
        \\    }
        \\  }
        \\  const float low = metal::simd_sum(acc[0]), high = metal::simd_sum(acc[1]);
        \\  if (lane == 0 && e < E) {
        \\    const float z = low + high;
        \\    const float ey = metal::exp(-metal::abs(z)), yp = 1.0f + ey;
        \\    const float lp = yp == 1.0f ? ey : ey * (metal::log(yp) / (yp - 1.0f));
        \\    dsv41_seg_write_f32(scores, uint(e), metal::sqrt(metal::max(z, 0.0f) + lp));
        \\  }
        \\#else
        \\  const int gi = rt % G;
        \\  const int r0 = (rt / G) * RG;
        \\  const int e = gi * 4 + sg / 2;
        \\  const int half_c = (sg & 1) * NC;
        \\#ifdef SUSHI_METALLIB
        \\  uint4 gw[12];
        \\  float ss[3];
        \\#else
        \\  uint4 gw[NC];
        \\  float ss[RG];
        \\#endif
        \\  for (int c = 0; c < NC; ++c) gw[c] = e < E ? ((const device uint4*)(gate_w + (size_t)e * D))[(half_c + c) * 32 + lane] : uint4(0u);
        \\  for (int rr = 0; rr < RG; ++rr) ss[rr] = 0.0f;
        \\  for (int j = 0; j < 3; ++j) {
        \\    const int q = tid + 256 * j;
        \\    if (q < NCH) for (int rr = 0; rr < RG; ++rr) if (r0 + rr < R) {
        \\      const int r = r0 + rr;
        \\      const auto pr = spre + r * HC;
        \\#ifdef SUSHI_METALLIB
        \\      float sv[4][8];
        \\#else
        \\      float sv[HC][8];
        \\#endif
        \\      for (int s = 0; s < HC; ++s) {
        \\        const uint4 v = *(const device uint4*)(x + ((size_t)r * HC + s) * D + 8 * q);
        \\        const uint wd[4] = {v.x, v.y, v.z, v.w};
        \\        for (int i = 0; i < 4; ++i) {
        \\          sv[s][2 * i] = as_type<float>(wd[i] << 16);
        \\          sv[s][2 * i + 1] = as_type<float>(wd[i] & 0xffff0000u);
        \\        }
        \\      }
        \\#if SEG_EXPAND
        \\      const auto po = spost + r * HC;
        \\      const auto cb = scomb + r * HC * HC;
        \\      const uint4 yq = *(const device uint4*)(y + (size_t)r * D + 8 * q);
        \\      const uint yd[4] = {yq.x, yq.y, yq.z, yq.w};
        \\#endif
        \\      uint hw[4];
        \\      for (int i = 0; i < 4; ++i) {
        \\        uint hb[2];
        \\        for (int c = 0; c < 2; ++c) {
        \\          const int col = 2 * i + c;
        \\          float h = 0.0f;
        \\#if SEG_EXPAND
        \\          const float yv = c == 0 ? as_type<float>(yd[i] << 16) : as_type<float>(yd[i] & 0xffff0000u);
        \\          for (int s = 0; s < HC; ++s) {
        \\            float a = 0.0f;
        \\            for (int k = 0; k < HC; ++k) a = metal::fma(cb[k * HC + s], sv[k][col], a);
        \\            const T o = T(metal::fma(po[s], yv, a));
        \\            h = metal::fma(pr[s], float(o), h);
        \\          }
        \\#else
        \\          for (int s = 0; s < HC; ++s) h = metal::fma(pr[s], sv[s][col], h);
        \\#endif
        \\          const T hv = T(h);
        \\          const float hf = float(hv);
        \\          ss[rr] = metal::fma(hf, hf, ss[rr]);
        \\          hb[c] = uint(as_type<ushort>(hv));
        \\        }
        \\        hw[i] = hb[0] | (hb[1] << 16);
        \\      }
        \\      h2s[rr * NCH + q] = uint4(hw[0], hw[1], hw[2], hw[3]);
        \\    }
        \\  }
        \\  for (int rr = 0; rr < RG; ++rr) {
        \\    const float t = metal::simd_sum(ss[rr]);
        \\    if (lane == 0) red[sg * RG + rr] = t;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\#ifdef SEG_RG_CAP
        \\  float inv[SEG_RG_CAP];
        \\#elif defined(SUSHI_METALLIB)
        \\  float inv[3];
        \\#else
        \\  float inv[RG];
        \\#endif
        \\  for (int rr = 0; rr < RG; ++rr) {
        \\    float tot = 0.0f;
        \\    for (int g = 0; g < 8; ++g) tot += red[g * RG + rr];
        \\    inv[rr] = metal::precise::rsqrt(tot / float(D) + eps[0]);
        \\  }
        \\  for (int j = 0; j < 3; ++j) {
        \\    const int q = tid + 256 * j;
        \\    if (q < NCH) {
        \\      const uint4 wq = ((const device uint4*)w)[q];
        \\      const uint wn[4] = {wq.x, wq.y, wq.z, wq.w};
        \\      for (int rr = 0; rr < RG; ++rr) if (r0 + rr < R) {
        \\        const uint4 h = h2s[rr * NCH + q];
        \\        const uint wd[4] = {h.x, h.y, h.z, h.w};
        \\        uint o[4];
        \\        for (int i = 0; i < 4; ++i) {
        \\          const float a = as_type<float>(wd[i] << 16), b = as_type<float>(wd[i] & 0xffff0000u);
        \\          const float wa = as_type<float>(wn[i] << 16), wb = as_type<float>(wn[i] & 0xffff0000u);
        \\          const T ha = T(wa) * T(a * inv[rr]), hb = T(wb) * T(b * inv[rr]);
        \\          o[i] = (uint(as_type<ushort>(hb)) << 16) | uint(as_type<ushort>(ha));
        \\        }
        \\        const uint4 ov = uint4(o[0], o[1], o[2], o[3]);
        \\        h2s[rr * NCH + q] = ov;
        \\        if (q % G == gi) ((device uint4*)(h2 + (size_t)(r0 + rr) * D))[q] = ov;
        \\      }
        \\    }
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\#ifdef SEG_RG_CAP
        \\  float acc[SEG_RG_CAP];
        \\#elif defined(SUSHI_METALLIB)
        \\  float acc[3];
        \\#else
        \\  float acc[RG];
        \\#endif
        \\  for (int rr = 0; rr < RG; ++rr) acc[rr] = 0.0f;
        \\  for (int c = 0; c < NC; ++c) {
        \\    const uint gv[4] = {gw[c].x, gw[c].y, gw[c].z, gw[c].w};
        \\    for (int rr = 0; rr < RG; ++rr) {
        \\      const uint4 hx = h2s[rr * NCH + (half_c + c) * 32 + lane];
        \\      const uint hw[4] = {hx.x, hx.y, hx.z, hx.w};
        \\      for (int i = 0; i < 4; ++i) {
        \\        acc[rr] = metal::fma(as_type<float>(hw[i] << 16), as_type<float>(gv[i] << 16), acc[rr]);
        \\        acc[rr] = metal::fma(as_type<float>(hw[i] & 0xffff0000u), as_type<float>(gv[i] & 0xffff0000u), acc[rr]);
        \\      }
        \\    }
        \\  }
        \\  for (int rr = 0; rr < RG; ++rr) {
        \\    const float t = metal::simd_sum(acc[rr]);
        \\    if (lane == 0) red[8 * RG + sg * RG + rr] = t;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (lane == 0 && (sg & 1) == 0 && e < E) for (int rr = 0; rr < RG; ++rr) if (r0 + rr < R) {
        \\    const float z = red[8 * RG + sg * RG + rr] + red[8 * RG + (sg + 1) * RG + rr];
        \\    const float ey = metal::exp(-metal::abs(z)), yp = 1.0f + ey;
        \\    const float lp = yp == 1.0f ? ey : ey * (metal::log(yp) / (yp - 1.0f));
        \\    dsv41_seg_write_f32(scores, uint((size_t)(r0 + rr) * E + e), metal::sqrt(metal::max(z, 0.0f) + lp));
        \\  }
        \\#endif
        \\}
        \\
        \\dsv41_seg_release();
        \\if (tid == 0) {
        \\  device atomic_uint* c = (device atomic_uint*)ctr + (is_mix ? 0 : 1);
        \\  const uint prev = atomic_fetch_add_explicit(c, 1u, metal::memory_order_relaxed);
        \\  const uint need = is_mix ? uint(P) : uint(NRT);
        \\  last = (prev + 1u == need) ? 1u : 0u;
        \\  if (last != 0u) atomic_store_explicit(c, 0u, metal::memory_order_relaxed);
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (last == 0u) return;
        \\dsv41_seg_acquire();
        \\
        \\if (is_mix) {
        \\  threadgroup float* zr = tgm;
        \\  #pragma clang loop unroll(disable)
        \\  for (int pair = sg; pair < R * PL; pair += 8) {
        \\    const int r = pair / PL, m = pair % PL;
        \\    float v = 0.0f;
        \\    for (int p = int(lane); p < P; p += 32) v += dsv41_seg_read_f32(parts, uint(((size_t)r * P + p) * PL + m));
        \\    v = metal::simd_sum(v);
        \\    if (lane == 0) zr[pair] = v;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (sg == 0 && int(lane) < 4 * R) {
        \\    const int r = int(lane) / 4, i = int(lane) % 4;
        \\    const threadgroup float* zz = zr + r * PL;
        \\    const float inv = metal::precise::rsqrt(zz[MIX] / float(HC * D) + eps[0]);
        \\    const float e1 = eps[1];
        \\    pre[r * HC + i] = 1.0f / (1.0f + metal::precise::exp(-(zz[i] * inv * scale[0] + base[i]))) + e1;
        \\    post[r * HC + i] = 2.0f / (1.0f + metal::precise::exp(-(zz[HC + i] * inv * scale[1] + base[HC + i])));
        \\#ifdef SUSHI_METALLIB
        \\    float v[4];
        \\#else
        \\    float v[HC];
        \\#endif
        \\    float mx = -INFINITY;
        \\    for (int j = 0; j < HC; ++j) {
        \\      const int m = 2 * HC + i * HC + j;
        \\      v[j] = zz[m] * inv * scale[2] + base[m];
        \\      mx = metal::max(mx, v[j]);
        \\    }
        \\    float sm = 0.0f;
        \\    for (int j = 0; j < HC; ++j) {
        \\      v[j] = metal::precise::exp(v[j] - mx);
        \\      sm += v[j];
        \\    }
        \\    for (int j = 0; j < HC; ++j) v[j] = v[j] / sm + e1;
        \\    #pragma clang loop unroll(disable)
        \\    for (int t = 0; t < 2 * ITERS - 1; ++t) {
        \\      if (t % 2 == 0) {
        \\        for (int j = 0; j < HC; ++j) v[j] = v[j] / (metal::quad_sum(v[j]) + e1);
        \\      } else {
        \\        const float rs = v[0] + v[1] + v[2] + v[3];
        \\        for (int j = 0; j < HC; ++j) v[j] = v[j] / (rs + e1);
        \\      }
        \\    }
        \\    *(device float4*)(comb + (r * HC + i) * HC) = float4(v[0], v[1], v[2], v[3]);
        \\  }
        \\} else {
        \\  for (int i = tid; i < R * E; i += 256) {
        \\    const float s = dsv41_seg_read_f32(scores, uint(i));
        \\    const int rr = i / E, ee = i % E;
        \\    const float b = s + bias[(bias_ndim == 1 || bias_shape[0] == 1 ? 0 : rr) * E + ee];
        \\    tgm[i] = s;
        \\    tgm[R * E + i] = b;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  if (sg < R) {
        \\    const int r = sg;
        \\    threadgroup float* vt = tgm + R * E + r * E;
        \\    float sum = 0.0f, mine_s = 0.0f;
        \\    int mine_e = 0;
        \\    ulong picked0 = 0ul, picked1 = 0ul;
        \\    #pragma clang loop unroll(disable)
        \\    for (int t = 0; t < TOPK; ++t) {
        \\      float bv = -INFINITY;
        \\      int be = 0x7fffffff;
        \\      bool b_ord = false;
        \\      for (int ex = int(lane), slot = 0; ex < E; ex += 32, ++slot) {
        \\        const bool is_picked = slot < 64 ? (((picked0 >> uint(slot)) & 1ul) != 0ul) : (((picked1 >> uint(slot - 64)) & 1ul) != 0ul);
        \\        if (is_picked) continue;
        \\        const float xv = vt[ex];
        \\        const bool x_ord = !metal::isnan(xv);
        \\        bool better = false;
        \\        if (be == 0x7fffffff) {
        \\          better = true;
        \\        } else if (x_ord != b_ord) {
        \\          better = x_ord;
        \\        } else if (x_ord) {
        \\          better = (xv > bv) || (xv == bv && ex < be);
        \\        } else {
        \\          better = (ex < be);
        \\        }
        \\        if (better) { bv = xv; be = ex; b_ord = x_ord; }
        \\      }
        \\      int pick = 0x7fffffff;
        \\      if (metal::simd_any(b_ord)) {
        \\        const float gv = metal::simd_max(b_ord ? bv : -INFINITY);
        \\        pick = metal::simd_min((b_ord && bv == gv) ? be : 0x7fffffff);
        \\      } else if (metal::simd_any(be != 0x7fffffff)) {
        \\        pick = metal::simd_min(be);
        \\      }
        \\      const int pick_s = (pick >= 0 && pick < E) ? pick : 0;
        \\      const float s = (pick >= 0 && pick < E) ? tgm[r * E + pick] : 0.0f;
        \\      if (int(lane) == t) { mine_s = s; mine_e = pick_s; }
        \\      if (pick >= 0 && (pick & 31) == int(lane)) {
        \\        const uint slot = uint(pick >> 5);
        \\        if (slot < 64u) picked0 |= (1ul << slot);
        \\        else picked1 |= (1ul << (slot - 64u));
        \\      }
        \\      sum += s;
        \\    }
        \\    if (int(lane) < TOPK) {
        \\      const float div = NORM ? sum + 1e-20f : 1.0f;
        \\      idx[r * TOPK + lane] = uint(mine_e);
        \\      wts[r * TOPK + lane] = mine_s / div * scal[0];
        \\      local[r * TOPK + lane] = HAS_MAP ? map[mine_e] : mine_e;
        \\    }
        \\  }
        \\}
    ;
    pub const SEG_FFN_IN_EXP_SOURCE: [:0]const u8 = "#define SEG_EXPAND 1\n" ++ SEG_FFN_IN_BODY;
    pub const SEG_FFN_IN_EXP_R1_SOURCE: [:0]const u8 = "#define SEG_EXPAND 1\n#define SEG_TGM4_CAP 644\n#define SEG_RG_CAP 1\n" ++ SEG_FFN_IN_BODY;
    pub const SEG_FFN_IN_PLAIN_SOURCE: [:0]const u8 = "#define SEG_EXPAND 0\n" ++ SEG_FFN_IN_BODY;
    pub const SEG_FFN_IN_PLAIN_R1_SOURCE: [:0]const u8 = "#define SEG_EXPAND 0\n#define SEG_TGM4_CAP 644\n#define SEG_RG_CAP 1\n" ++ SEG_FFN_IN_BODY;
    pub const SEG_GATE_ROUTE_SPLIT_BODY: [:0]const u8 =
        \\const int tg = int(threadgroup_position_in_grid.x);
        \\if (tg < R) {
        \\#pragma clang fp contract(off)
        \\  if (simdgroup_index_in_threadgroup != 0u) return;
        \\  const int l = tg;
    ++ "\n" ++ HC_SPLIT_GLOBAL ++ HC_SPLIT_BODY ++
        \\  return;
        \\}
        \\const int K_SG = (D % 1024 == 0) ? 4 : 2;
        \\const int NC = D / (256 * K_SG);
        \\const int tid = int(thread_index_in_threadgroup);
        \\const uint lane = thread_index_in_simdgroup;
        \\const int sg = int(simdgroup_index_in_threadgroup);
        \\#ifdef SEG_GRS_TGM4_CAP
        \\threadgroup float4 tgm4[SEG_GRS_TGM4_CAP];
        \\#elif defined(SUSHI_METALLIB)
        \\threadgroup float4 tgm4[992];
        \\#else
        \\const int T0 = R * E;
        \\const int TGM = T0 > 64 ? T0 : 64;
        \\threadgroup float4 tgm4[(TGM + 3) / 4];
        \\#endif
        \\threadgroup float* tgm = (threadgroup float*)tgm4;
        \\threadgroup uint last;
        \\const int gi = tg - R;
        \\const int e = gi * (8 / K_SG) + sg / K_SG;
        \\const int part_c = (sg % K_SG) * NC;
        \\float acc[8];
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < 8; ++r) { if (r >= R) break; acc[r] = 0.0f; }
        \\if (e < E) {
        \\  const device uint4* gwp = (const device uint4*)(gate_w + (size_t)e * D);
        \\  for (int c = 0; c < NC; ++c) {
        \\    const int q = (part_c + c) * 32 + int(lane);
        \\    const uint4 gwc = gwp[q];
        \\    const uint gv[4] = {gwc.x, gwc.y, gwc.z, gwc.w};
        \\    #pragma clang loop unroll(full)
        \\    for (int r = 0; r < 8; ++r) {
        \\      if (r >= R) break;
        \\      const uint4 hx = ((const device uint4*)(h2 + (size_t)r * D))[q];
        \\      const uint hw[4] = {hx.x, hx.y, hx.z, hx.w};
        \\      for (int i = 0; i < 4; ++i) {
        \\        acc[r] = metal::fma(as_type<float>(hw[i] << 16), as_type<float>(gv[i] << 16), acc[r]);
        \\        acc[r] = metal::fma(as_type<float>(hw[i] & 0xffff0000u), as_type<float>(gv[i] & 0xffff0000u), acc[r]);
        \\      }
        \\    }
        \\  }
        \\}
        \\#pragma clang loop unroll(full)
        \\for (int r = 0; r < 8; ++r) {
        \\  if (r >= R) break;
        \\  const float t = metal::simd_sum(acc[r]);
        \\  if (lane == 0u) tgm[sg * R + r] = t;
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (lane == 0u && (sg % K_SG) == 0 && e < E) {
        \\  for (int r = 0; r < R; ++r) {
        \\    float z = tgm[sg * R + r] + tgm[(sg + 1) * R + r];
        \\    if (K_SG == 4) z += tgm[(sg + 2) * R + r] + tgm[(sg + 3) * R + r];
        \\    const float ey = metal::exp(-metal::abs(z)), yp = 1.0f + ey;
        \\    const float lp = yp == 1.0f ? ey : ey * (metal::log(yp) / (yp - 1.0f));
        \\    dsv41_seg_write_f32(scores, uint((size_t)r * E + e), metal::sqrt(metal::max(z, 0.0f) + lp));
        \\  }
        \\}
        \\dsv41_seg_release();
        \\if (tid == 0) {
        \\  device atomic_uint* c = (device atomic_uint*)ctr;
        \\  const uint prev = atomic_fetch_add_explicit(c, 1u, metal::memory_order_relaxed);
        \\  last = (prev + 1u == uint(G)) ? 1u : 0u;
        \\  if (last != 0u) atomic_store_explicit(c, 0u, metal::memory_order_relaxed);
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (last == 0u) return;
        \\dsv41_seg_acquire();
        \\for (int i = tid; i < R * E; i += 256) {
        \\  const float s = dsv41_seg_read_f32(scores, uint(i));
        \\  const int rr = i / E, ee = i % E;
        \\  const float b = s + bias[(bias_ndim == 1 || bias_shape[0] == 1 ? 0 : rr) * E + ee];
        \\  tgm[i] = b;
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (sg < R) {
        \\  const int r = sg;
        \\  threadgroup float* vt = tgm + r * E;
        \\  float sum = 0.0f, mine_s = 0.0f;
        \\  int mine_e = 0;
        \\  ulong picked0 = 0ul, picked1 = 0ul;
        \\  #pragma clang loop unroll(disable)
        \\  for (int t = 0; t < TOPK; ++t) {
        \\    float bv = -INFINITY;
        \\    int be = 0x7fffffff;
        \\    bool b_ord = false;
        \\    for (int ex = int(lane), slot = 0; ex < E; ex += 32, ++slot) {
        \\      const bool is_picked = slot < 64 ? (((picked0 >> uint(slot)) & 1ul) != 0ul) : (((picked1 >> uint(slot - 64)) & 1ul) != 0ul);
        \\      if (is_picked) continue;
        \\      const float xv = vt[ex];
        \\      const bool x_ord = !metal::isnan(xv);
        \\      bool better = false;
        \\      if (be == 0x7fffffff) {
        \\        better = true;
        \\      } else if (x_ord != b_ord) {
        \\        better = x_ord;
        \\      } else if (x_ord) {
        \\        better = (xv > bv) || (xv == bv && ex < be);
        \\      } else {
        \\        better = (ex < be);
        \\      }
        \\      if (better) { bv = xv; be = ex; b_ord = x_ord; }
        \\    }
        \\    int pick = 0x7fffffff;
        \\    if (metal::simd_any(b_ord)) {
        \\      const float gv = metal::simd_max(b_ord ? bv : -INFINITY);
        \\      pick = metal::simd_min((b_ord && bv == gv) ? be : 0x7fffffff);
        \\    } else if (metal::simd_any(be != 0x7fffffff)) {
        \\      pick = metal::simd_min(be);
        \\    }
        \\    const int pick_s = (pick >= 0 && pick < E) ? pick : 0;
        \\    const float s = (pick >= 0 && pick < E) ? dsv41_seg_read_f32(scores, uint(r * E + pick)) : 0.0f;
        \\    if (int(lane) == t) { mine_s = s; mine_e = pick_s; }
        \\    if (pick >= 0 && (pick & 31) == int(lane)) {
        \\      const uint slot = uint(pick >> 5);
        \\      if (slot < 64u) picked0 |= (1ul << slot);
        \\      else picked1 |= (1ul << (slot - 64u));
        \\    }
        \\    sum += s;
        \\  }
        \\  if (int(lane) < TOPK) {
        \\    const float div = NORM ? sum + 1e-20f : 1.0f;
        \\    idx[r * TOPK + lane] = uint(mine_e);
        \\    wts[r * TOPK + lane] = mine_s / div * scal[0];
        \\    local[r * TOPK + lane] = HAS_MAP ? map[mine_e] : mine_e;
        \\  }
        \\}
    ;
    pub const SEG_GATE_ROUTE_SPLIT_SOURCE: [:0]const u8 = SEG_GATE_ROUTE_SPLIT_BODY;
    pub const SEG_GATE_ROUTE_SPLIT_R4_SOURCE: [:0]const u8 = "#define SEG_GRS_TGM4_CAP 384\n" ++ SEG_GATE_ROUTE_SPLIT_BODY;
    pub const HC_PRE_NAX_HEADER: [:0]const u8 = metal_def.NAX_HEADER ++ "\n" ++ hck.HC_HEADER ++ "\n" ++ VEC_LOAD_HEADER;
    pub const HC_FN_SPLIT_SOURCE: [:0]const u8 =
        \\const ushort lane = ushort(thread_position_in_grid.x);
        \\const int step = int(thread_position_in_grid.y);
        \\const int MIX = fn_shape[0], NK = fn_shape[1];
        \\if (step >= NK / 16) return;
        \\const short qid = short(lane) >> 2;
        \\const short r_base = (qid & 4) | ((short(lane) >> 1) & 3);
        \\const short c_base = ((qid & 2) | (short(lane) & 1)) * 4;
        \\half bl[16], bh[16];
        \\#pragma clang loop unroll(full)
        \\for (int i = 0; i < 16; ++i) {
        \\  const int mix = (i / 8) * 16 + c_base + (i & 3);
        \\  const int k = step * 16 + r_base + ((i & 4) << 1);
        \\  const float f = mix < MIX ? fn[size_t(mix) * NK + k] * 1024.0f : 0.0f;
        \\  const half hi = half(f);
        \\  bh[i] = hi;
        \\  bl[i] = half(f - float(hi));
        \\}
        \\device uint4* dst = (device uint4*)fnp + size_t(step) * 128 + lane;
        \\dst[0]  = uint4(as_type<uint2>(half4(bl[0], bl[1], bl[2], bl[3])),   as_type<uint2>(half4(bl[4], bl[5], bl[6], bl[7])));
        \\dst[32] = uint4(as_type<uint2>(half4(bl[8], bl[9], bl[10], bl[11])), as_type<uint2>(half4(bl[12], bl[13], bl[14], bl[15])));
        \\dst[64] = uint4(as_type<uint2>(half4(bh[0], bh[1], bh[2], bh[3])),   as_type<uint2>(half4(bh[4], bh[5], bh[6], bh[7])));
        \\dst[96] = uint4(as_type<uint2>(half4(bh[8], bh[9], bh[10], bh[11])), as_type<uint2>(half4(bh[12], bh[13], bh[14], bh[15])));
    ;
    pub fn hcMixCollapseNaxSource(comptime expand: bool, comptime compact: bool) [:0]const u8 {
        return
        \\#pragma clang fp contract(off)
        ++ "\n" ++ (if (compact) "constexpr int NSG = 4, MIX = 24;" else "constexpr int NSG = 8, MIX = 24;") ++ "\n" ++
            \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
            \\const ushort lane = thread_index_in_simdgroup;
            \\const int L = x_shape[0], D = x_shape[2], d_steps = D / 16, NK = 4 * D;
            \\const int l0 = int(threadgroup_position_in_grid.x) * 16;
            \\const int s0 = (d_steps * int(sg)) / NSG;
            \\const int s1 = (d_steps * (int(sg) + 1)) / NSG;
            \\const int col0 = int(sushi_nax_c(lane, 0));
            \\const int rl_a = l0 + int(sushi_nax_r(lane, 0));
            \\const int rl_b = l0 + int(sushi_nax_r(lane, 4));
            \\const bool va = rl_a < L, vb = rl_b < L;
            \\const int ra = metal::min(rl_a, L - 1);
            \\const int rb = metal::min(rl_b, L - 1);
            \\const float4 pra = dsv41_ld4(cpre + size_t(ra) * 4);
            \\const float4 prb = dsv41_ld4(cpre + size_t(rb) * 4);
        ++ "\n" ++ (if (expand)
            \\const float4 poa = dsv41_ld4(spost + size_t(ra) * 4);
            \\const float4 pob = dsv41_ld4(spost + size_t(rb) * 4);
            \\const float4 c0a = dsv41_ld4(scomb + size_t(ra) * 16 + 0);
            \\const float4 c1a = dsv41_ld4(scomb + size_t(ra) * 16 + 4);
            \\const float4 c2a = dsv41_ld4(scomb + size_t(ra) * 16 + 8);
            \\const float4 c3a = dsv41_ld4(scomb + size_t(ra) * 16 + 12);
            \\const float4 c0b = dsv41_ld4(scomb + size_t(rb) * 16 + 0);
            \\const float4 c1b = dsv41_ld4(scomb + size_t(rb) * 16 + 4);
            \\const float4 c2b = dsv41_ld4(scomb + size_t(rb) * 16 + 8);
            \\const float4 c3b = dsv41_ld4(scomb + size_t(rb) * 16 + 12);
        else
            "") ++ "\n" ++
            \\float d[16];
            \\#pragma clang loop unroll(full)
            \\for (int i = 0; i < 16; ++i) d[i] = 0.0f;
            \\float ssa = 0.0f, ssb = 0.0f, sha = 0.0f, shb = 0.0f;
            \\const size_t x_ra = size_t(ra) * 4 * D + col0, x_rb = size_t(rb) * 4 * D + col0;
        ++ "\n" ++ (if (compact) "auto accumulate = [&]() __attribute__((flatten, always_inline)) {\n" else "") ++
            \\for (int ds = s0; ds < s1; ++ds) {
            \\  const int d_off = ds * 16;
            \\  metal::vec<bfloat, 4> x1a[4], x1b[4];
            \\  #pragma clang loop unroll(full)
            \\  for (int k = 0; k < 4; ++k) {
            \\    x1a[k] = dsv41_ld4(x + x_ra + size_t(k) * D + d_off);
            \\    x1b[k] = dsv41_ld4(x + x_rb + size_t(k) * D + d_off);
            \\  }
        ++ "\n" ++ (if (expand)
            \\  const metal::vec<bfloat, 4> ya = dsv41_ld4(y + size_t(ra) * D + d_off + col0);
            \\  const metal::vec<bfloat, 4> yb = dsv41_ld4(y + size_t(rb) * D + d_off + col0);
            \\  const float4 fya = float4(float(ya[0]), float(ya[1]), float(ya[2]), float(ya[3]));
            \\  const float4 fyb = float4(float(yb[0]), float(yb[1]), float(yb[2]), float(yb[3]));
            \\  const float4 fxa0 = float4(float(x1a[0][0]), float(x1a[0][1]), float(x1a[0][2]), float(x1a[0][3]));
            \\  const float4 fxa1 = float4(float(x1a[1][0]), float(x1a[1][1]), float(x1a[1][2]), float(x1a[1][3]));
            \\  const float4 fxa2 = float4(float(x1a[2][0]), float(x1a[2][1]), float(x1a[2][2]), float(x1a[2][3]));
            \\  const float4 fxa3 = float4(float(x1a[3][0]), float(x1a[3][1]), float(x1a[3][2]), float(x1a[3][3]));
            \\  const float4 fxb0 = float4(float(x1b[0][0]), float(x1b[0][1]), float(x1b[0][2]), float(x1b[0][3]));
            \\  const float4 fxb1 = float4(float(x1b[1][0]), float(x1b[1][1]), float(x1b[1][2]), float(x1b[1][3]));
            \\  const float4 fxb2 = float4(float(x1b[2][0]), float(x1b[2][1]), float(x1b[2][2]), float(x1b[2][3]));
            \\  const float4 fxb3 = float4(float(x1b[3][0]), float(x1b[3][1]), float(x1b[3][2]), float(x1b[3][3]));
            \\  #pragma clang loop unroll(full)
            \\  for (int k = 0; k < 4; ++k) {
            \\    const float4 ra_f = poa[k] * fya + ((c0a[k] * fxa0 + c1a[k] * fxa1) + (c2a[k] * fxa2 + c3a[k] * fxa3));
            \\    const float4 rb_f = pob[k] * fyb + ((c0b[k] * fxb0 + c1b[k] * fxb1) + (c2b[k] * fxb2 + c3b[k] * fxb3));
            \\    x1a[k] = metal::vec<bfloat, 4>(bfloat(ra_f.x), bfloat(ra_f.y), bfloat(ra_f.z), bfloat(ra_f.w));
            \\    x1b[k] = metal::vec<bfloat, 4>(bfloat(rb_f.x), bfloat(rb_f.y), bfloat(rb_f.z), bfloat(rb_f.w));
            \\    if (va) *(device metal::vec<bfloat, 4>*)(x1_out + x_ra + size_t(k) * D + d_off) = x1a[k];
            \\    if (vb) *(device metal::vec<bfloat, 4>*)(x1_out + x_rb + size_t(k) * D + d_off) = x1b[k];
            \\  }
        else
            "") ++ "\n" ++
            \\  {
            \\    const float4 fha = (pra.x * float4(float(x1a[0][0]), float(x1a[0][1]), float(x1a[0][2]), float(x1a[0][3])) +
            \\                        pra.y * float4(float(x1a[1][0]), float(x1a[1][1]), float(x1a[1][2]), float(x1a[1][3]))) +
            \\                       (pra.z * float4(float(x1a[2][0]), float(x1a[2][1]), float(x1a[2][2]), float(x1a[2][3])) +
            \\                        pra.w * float4(float(x1a[3][0]), float(x1a[3][1]), float(x1a[3][2]), float(x1a[3][3])));
            \\    const float4 fhb = (prb.x * float4(float(x1b[0][0]), float(x1b[0][1]), float(x1b[0][2]), float(x1b[0][3])) +
            \\                        prb.y * float4(float(x1b[1][0]), float(x1b[1][1]), float(x1b[1][2]), float(x1b[1][3]))) +
            \\                       (prb.z * float4(float(x1b[2][0]), float(x1b[2][1]), float(x1b[2][2]), float(x1b[2][3])) +
            \\                        prb.w * float4(float(x1b[3][0]), float(x1b[3][1]), float(x1b[3][2]), float(x1b[3][3])));
            \\    const metal::vec<bfloat, 4> ha_b = metal::vec<bfloat, 4>(bfloat(fha.x), bfloat(fha.y), bfloat(fha.z), bfloat(fha.w));
            \\    const metal::vec<bfloat, 4> hb_b = metal::vec<bfloat, 4>(bfloat(fhb.x), bfloat(fhb.y), bfloat(fhb.z), bfloat(fhb.w));
            \\    if (va) *(device metal::vec<bfloat, 4>*)(h_tmp + size_t(ra) * D + d_off + col0) = ha_b;
            \\    if (vb) *(device metal::vec<bfloat, 4>*)(h_tmp + size_t(rb) * D + d_off + col0) = hb_b;
            \\    #pragma clang loop unroll(full)
            \\    for (int j = 0; j < 4; ++j) {
            \\      const float fa = float(ha_b[j]), fb = float(hb_b[j]);
            \\      sha = metal::fma(fa, fa, sha);
            \\      shb = metal::fma(fb, fb, shb);
            \\    }
            \\  }
            \\  #pragma clang loop unroll(full)
            \\  for (int k = 0; k < 4; ++k) {
            \\    const bfloat a[8] = { x1a[k][0], x1a[k][1], x1a[k][2], x1a[k][3], x1b[k][0], x1b[k][1], x1b[k][2], x1b[k][3] };
            \\    const size_t fbase = ((size_t(k) * d_steps + ds) * 128 + lane) * 8;
            \\    const uint4 u0 = dsv41_ld_u4(fnp + fbase), u1 = dsv41_ld_u4(fnp + fbase + 32 * 8), u2 = dsv41_ld_u4(fnp + fbase + 64 * 8), u3 = dsv41_ld_u4(fnp + fbase + 96 * 8);
            \\    const half4 l0v = as_type<half4>(u0.xy), l1v = as_type<half4>(u0.zw);
            \\    const half4 l2v = as_type<half4>(u1.xy), l3v = as_type<half4>(u1.zw);
            \\    const half4 h0v = as_type<half4>(u2.xy), h1v = as_type<half4>(u2.zw);
            \\    const half4 h2v = as_type<half4>(u3.xy), h3v = as_type<half4>(u3.zw);
            \\    const half bl[16] = { l0v[0], l0v[1], l0v[2], l0v[3], l1v[0], l1v[1], l1v[2], l1v[3], l2v[0], l2v[1], l2v[2], l2v[3], l3v[0], l3v[1], l3v[2], l3v[3] };
            \\    const half bh[16] = { h0v[0], h0v[1], h0v[2], h0v[3], h1v[0], h1v[1], h1v[2], h1v[3], h2v[0], h2v[1], h2v[2], h2v[3], h3v[0], h3v[1], h3v[2], h3v[3] };
            \\    sushi_nax_mma<32, 16>(d, a, bl);
            \\    sushi_nax_mma<32, 16>(d, a, bh);
            \\    #pragma clang loop unroll(full)
            \\    for (int j = 0; j < 4; ++j) {
            \\      const float fa = float(a[j]), fb = float(a[4 + j]);
            \\      ssa = metal::fma(fa, fa, ssa);
            \\      ssb = metal::fma(fb, fb, ssb);
            \\    }
            \\  }
            \\}
        ++ "\n" ++ (if (compact) "};\naccumulate();\n" else "") ++
            \\ssa += metal::simd_shuffle_xor(ssa, ushort(1)); ssa += metal::simd_shuffle_xor(ssa, ushort(8));
            \\ssb += metal::simd_shuffle_xor(ssb, ushort(1)); ssb += metal::simd_shuffle_xor(ssb, ushort(8));
            \\sha += metal::simd_shuffle_xor(sha, ushort(1)); sha += metal::simd_shuffle_xor(sha, ushort(8));
            \\shb += metal::simd_shuffle_xor(shb, ushort(1)); shb += metal::simd_shuffle_xor(shb, ushort(8));
            \\// Each NAX store spans eight rows and four columns spaced by four. At stride 24,
            \\// row bit 1 separates opposite bank halves. XOR bits 0 and 2 into the low
            \\// column bits to separate the other rows and keep each read quartet together.
            \\threadgroup float t_d[NSG][16][MIX], t_s[NSG][16], t_h[NSG][16];
            \\#pragma clang loop unroll(full)
            \\for (int i = 0; i < 16; ++i) {
            \\  const int col = (i / 8) * 16 + int(sushi_nax_c(lane, i % 8));
            \\  const int r = int(sushi_nax_r(lane, i % 8));
            \\  if (col < MIX) t_d[sg][r][col ^ ((r & 1) | ((r >> 1) & 2))] = d[i];
            \\}
            \\if ((lane & 9) == 0) {
            \\  const int r0 = int(sushi_nax_r(lane, 0)), r1 = int(sushi_nax_r(lane, 4));
            \\  t_s[sg][r0] = ssa; t_s[sg][r1] = ssb;
            \\  t_h[sg][r0] = sha; t_h[sg][r1] = shb;
            \\}
            \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            \\for (int idx = int(tid); idx < 16 * MIX; idx += NSG * 32) {
            \\  const int r = idx / MIX, j = idx % MIX;
            \\  const int l = l0 + r;
            \\  if (l < L) {
            \\    float a = 0.0f, b = 0.0f;
            \\    #pragma clang loop unroll(full)
            \\    for (int g = 0; g < NSG; ++g) { a += t_d[g][r][j ^ ((r & 1) | ((r >> 1) & 2))]; b += t_s[g][r]; }
            \\    z[size_t(l) * MIX + j] = (a * (1.0f / 1024.0f)) * metal::precise::rsqrt(b / float(NK) + eps[0]) * scale[sushi_scale_at(j, 4)] + base[j];
            \\  }
            \\}
            \\if (tid < 16 && l0 + int(tid) < L) {
            \\  float th = 0.0f;
            \\  #pragma clang loop unroll(full)
            \\  for (int g = 0; g < NSG; ++g) th += t_h[g][tid];
            \\  inv_h[l0 + int(tid)] = metal::precise::rsqrt(th / float(D) + eps[0]);
            \\}
        ;
    }
    pub const HC_RMS_SPLIT_SOURCE: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\constexpr int TG = 128, HC = 4;
        \\const int l = int(threadgroup_position_in_grid.y);
        \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
        \\const int D = h_tmp_shape[1];
        \\const float inv = inv_h[l];
        \\const size_t h_off = size_t(l) * D;
        \\device bfloat* ho = h_out + h_off;
        \\for (int d = int(tid) * 8; d < D; d += TG * 8) {
        \\  const uint4 hq = dsv41_ld_u4(h_tmp + h_off + d);
        \\  const uint4 wq = dsv41_ld_u4(w + d);
        \\  const uint hw[4] = { hq.x, hq.y, hq.z, hq.w };
        \\  const uint ww[4] = { wq.x, wq.y, wq.z, wq.w };
        \\  uint ow[4];
        \\  #pragma clang loop unroll(full)
        \\  for (int p = 0; p < 4; ++p) {
        \\    const float a = as_type<float>(hw[p] << 16), bv = as_type<float>(hw[p] & 0xffff0000u);
        \\    const float wa = as_type<float>(ww[p] << 16), wb = as_type<float>(ww[p] & 0xffff0000u);
        \\    const bfloat oa = bfloat(wa) * bfloat(a * inv);
        \\    const bfloat ob = bfloat(wb) * bfloat(bv * inv);
        \\    ow[p] = uint(as_type<ushort>(oa)) | (uint(as_type<ushort>(ob)) << 16);
        \\  }
        \\  *(device uint4*)(ho + d) = uint4(ow[0], ow[1], ow[2], ow[3]);
        \\}
        \\if (sg == 0u) {
    ++ "\n" ++ hck.HC_SPLIT_GLOBAL ++ hck.HC_SPLIT_BODY ++ "\n" ++
        \\}
    ;
    pub const HC_MIX_COLLAPSE_NAX_SOURCE: [:0]const u8 = hcMixCollapseNaxSource(false, false);
    pub const HC_EXPAND_MIX_COLLAPSE_NAX_SOURCE: [:0]const u8 = hcMixCollapseNaxSource(true, true);
    pub const HC_PRE_ALL_EPILOGUE: [:0]const u8 =
        \\{
        \\#pragma clang fp contract(off)
        \\threadgroup_barrier(metal::mem_flags::mem_device);
        \\constexpr int HC = 4;
        \\for (int idx = int(tid); idx < 16 * (D / 8); idx += NSG * 32) {
        \\  const int r = idx / (D / 8);
        \\  const int l = l0 + r;
        \\  if (l >= L) break;
        \\  const int d = (idx % (D / 8)) * 8;
        \\  const float inv = inv_h[l];
        \\  const size_t h_off = size_t(l) * D + d;
        \\  const uint4 hq = dsv41_ld_u4(h_tmp + h_off);
        \\  const uint4 wq = dsv41_ld_u4(w + d);
        \\  const uint hw[4] = { hq.x, hq.y, hq.z, hq.w };
        \\  const uint ww[4] = { wq.x, wq.y, wq.z, wq.w };
        \\  uint ow[4];
        \\  #pragma clang loop unroll(full)
        \\  for (int p = 0; p < 4; ++p) {
        \\    const float a = as_type<float>(hw[p] << 16), bv = as_type<float>(hw[p] & 0xffff0000u);
        \\    const float wa = as_type<float>(ww[p] << 16), wb = as_type<float>(ww[p] & 0xffff0000u);
        \\    const bfloat oa = bfloat(wa) * bfloat(a * inv);
        \\    const bfloat ob = bfloat(wb) * bfloat(bv * inv);
        \\    ow[p] = uint(as_type<ushort>(oa)) | (uint(as_type<ushort>(ob)) << 16);
        \\  }
        \\  *(device uint4*)(h_out + h_off) = uint4(ow[0], ow[1], ow[2], ow[3]);
        \\}
        \\for (int rr = int(sg); rr < 16; rr += NSG) {
        \\  const int l = l0 + rr;
        \\  if (l >= L) break;
        \\  const device float* zr = z + size_t(l) * MIX;
        \\  #define HC_SPLIT_PRE(i, v) pre[size_t(l) * 4 + (i)] = (v)
        \\  #define HC_SPLIT_POST(i, v) post[size_t(l) * 4 + (i)] = (v)
        \\  #define HC_SPLIT_COMB(i, v) comb[size_t(l) * 16 + (i)] = (v)
    ++ "\n" ++ hck.HC_SPLIT_BODY ++ "\n" ++
        \\  #undef HC_SPLIT_PRE
        \\  #undef HC_SPLIT_POST
        \\  #undef HC_SPLIT_COMB
        \\}
        \\}
    ;
    pub const HC_PRE_ALL_NAX_SOURCE: [:0]const u8 = hcMixCollapseNaxSource(false, true) ++ "\n" ++ HC_PRE_ALL_EPILOGUE;
    pub const ENGRAM_ABL_SOURCE =
        \\#pragma clang fp contract(off)
        \\const uint t = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        \\const int TG = threads_per_threadgroup.x, j = threadgroup_position_in_grid.y, l = threadgroup_position_in_grid.z;
        \\const int HC = qk_shape[0], D = qk_shape[1];
        \\const size_t xo = (size_t(l) * HC + j) * D, ko = size_t(l) * (HC + 1) * D + size_t(j) * D, vo = size_t(l) * (HC + 1) * D + size_t(HC) * D;
        \\using KElem = metal::remove_const_t<metal::remove_addrspace_t<metal::remove_reference_t<decltype(kv[0])>>>;
        \\threadgroup float part[4][32];
        \\threadgroup float gate_s, dot_s;
        \\float sh = 0.0f, sk = 0.0f, sd = 0.0f, sv = 0.0f;
        \\const int blocks = D / (TG * 4), extra = D - blocks * TG * 4;
        \\const bool cached = (D <= TG * 8);
        \\metal::vec<OT, 4> h_buf[2];
        \\metal::vec<KElem, 4> v_buf[2];
        \\float4 d_buf[2];
        \\for (int b = 0; b <= blocks; ++b) {
        \\  const int c0 = b * TG * 4 + int(t) * 4;
        \\  const int n = b < blocks ? 4 : metal::clamp(extra - int(t) * 4, 0, 4);
        \\  if (n == 4 && (D & 3) == 0) {
        \\    const metal::vec<OT, 4> xv = dsv41_ld4(x + xo + c0);
        \\    const metal::vec<KElem, 4> kv4 = dsv41_ld4(kv + ko + c0);
        \\    const metal::vec<KElem, 4> vv4 = dsv41_ld4(kv + vo + c0);
        \\    const float4 qv = dsv41_ld4(qk + size_t(j) * D + c0);
        \\    const float4 dv4 = dsv41_ld4(dir + c0);
        \\    if (cached) { h_buf[b] = xv; v_buf[b] = vv4; d_buf[b] = dv4; }
        \\    #pragma clang loop unroll(full)
        \\    for (int i = 0; i < 4; ++i) {
        \\      const float hv = float(xv[i]), kk = float(kv4[i]), vv = float(vv4[i]);
        \\      sh = hv * hv + sh;
        \\      sk = kk * kk + sk;
        \\      sd = (hv * qv[i]) * kk + sd;
        \\      sv = vv * dv4[i] + sv;
        \\    }
        \\  } else {
        \\    for (int i = 0; i < n; ++i) {
        \\      const float hv = float(x[xo + c0 + i]), kk = float(kv[ko + c0 + i]);
        \\      const float vv = float(kv[vo + c0 + i]), dv = dir[c0 + i];
        \\      sh = hv * hv + sh;
        \\      sk = kk * kk + sk;
        \\      sd = (hv * qk[size_t(j) * D + c0 + i]) * kk + sd;
        \\      sv = vv * dv + sv;
        \\    }
        \\  }
        \\}
        \\if (TG > 1) {
        \\  sh = metal::simd_sum(sh);
        \\  sk = metal::simd_sum(sk);
        \\  sd = metal::simd_sum(sd);
        \\  sv = metal::simd_sum(sv);
        \\}
        \\if (TG > 32) {
        \\  if (lane == 0) { part[0][sg] = sh; part[1][sg] = sk; part[2][sg] = sd; part[3][sg] = sv; }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  const bool own = int(t) < TG / 32;
        \\  sh = metal::simd_sum(own ? part[0][t] : 0.0f);
        \\  sk = metal::simd_sum(own ? part[1][t] : 0.0f);
        \\  sd = metal::simd_sum(own ? part[2][t] : 0.0f);
        \\  sv = metal::simd_sum(own ? part[3][t] : 0.0f);
        \\}
        \\if (t == 0) {
        \\  const float mh = sh * cst[0], mk = sk * cst[0];
        \\  const float eh = mh + cst[1], ek = mk + cst[1];
        \\  const float rh = metal::precise::rsqrt(eh), rk = metal::precise::rsqrt(ek);
        \\  const float rr = rh * rk;
        \\  const float d1 = sd * rr;
        \\  const float dot = d1 * cst[2];
        \\  const float ad = metal::abs(dot);
        \\  const float mg = metal::precise::sqrt(metal::isnan(ad) || ad > 1e-6f ? ad : 1e-6f);
        \\  const float s = dot < 0.0f ? -mg : mg;
        \\  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(s)));
        \\  gate_s = s < 0.0f ? y : 1.0f - y;
        \\  dot_s = sv * cst[3];
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const float g = gate_s, ds = dot_s;
        \\if (cached && (D & 3) == 0) {
        \\  for (int b = 0; b <= blocks; ++b) {
        \\    const int c0 = b * TG * 4 + int(t) * 4;
        \\    const int n = b < blocks ? 4 : metal::clamp(extra - int(t) * 4, 0, 4);
        \\    if (n == 4) {
        \\      metal::vec<OT, 4> ov;
        \\      #pragma clang loop unroll(full)
        \\      for (int i = 0; i < 4; ++i) {
        \\        const float v_proj = float(v_buf[b][i]) - ds * d_buf[b][i];
        \\        ov[i] = OT(float(h_buf[b][i]) + g * v_proj);
        \\      }
        \\      *(device metal::vec<OT, 4>*)(out + xo + c0) = ov;
        \\    }
        \\  }
        \\} else {
        \\  for (int c = t; c < D; c += TG) {
        \\    const float v_proj = float(kv[vo + c]) - ds * dir[c];
        \\    out[xo + c] = OT(float(x[xo + c]) + g * v_proj);
        \\  }
        \\}
    ;
    pub const ABL_PROJ_SOURCE =
        \\#pragma clang fp contract(off)
        \\const uint t = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        \\const int TG = threads_per_threadgroup.x, row = threadgroup_position_in_grid.y;
        \\const int D = dir_shape[0];
        \\const size_t base = size_t(row) * size_t(D);
        \\const int blocks = D / (TG * 4);
        \\const int extra = D - blocks * TG * 4;
        \\const int n_iters = blocks + (extra > 0 ? 1 : 0);
        \\const bool cached = n_iters <= 8 && (D & 3) == 0;
        \\float x_buf[8][4];
        \\float d_buf[8][4];
        \\float acc = 0.0f;
        \\if (cached) {
        \\  for (int b = 0; b < n_iters; ++b) {
        \\    const int c0 = b * TG * 4 + int(t) * 4;
        \\    const bool ok = b < blocks || (int(t) * 4 < extra);
        \\    if (ok) {
        \\      const metal::vec<OT, 4> xv = dsv41_ld4(x + base + c0);
        \\      const float4 dv = dsv41_ld4(dir + c0);
        \\      #pragma clang loop unroll(full)
        \\      for (int i = 0; i < 4; ++i) {
        \\        x_buf[b][i] = float(xv[i]);
        \\        d_buf[b][i] = dv[i];
        \\        acc += x_buf[b][i] * d_buf[b][i];
        \\      }
        \\    }
        \\  }
        \\} else {
        \\  for (int c = int(t); c < D; c += TG) acc += float(x[base + c]) * dir[c];
        \\}
        \\acc = metal::simd_sum(acc);
        \\threadgroup float part[32];
        \\threadgroup float coeff_s;
        \\if (TG > 32) {
        \\  if (lane == 0) part[sg] = acc;
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  const bool own = int(t) < TG / 32;
        \\  acc = metal::simd_sum(own ? part[t] : 0.0f);
        \\}
        \\if (t == 0) coeff_s = acc * cst[0];
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const float coeff = coeff_s;
        \\if (cached) {
        \\  for (int b = 0; b < n_iters; ++b) {
        \\    const int c0 = b * TG * 4 + int(t) * 4;
        \\    const bool ok = b < blocks || (int(t) * 4 < extra);
        \\    if (ok) {
        \\      metal::vec<OT, 4> ov;
        \\      #pragma clang loop unroll(full)
        \\      for (int i = 0; i < 4; ++i) ov[i] = OT(x_buf[b][i] - coeff * d_buf[b][i]);
        \\      *(device metal::vec<OT, 4>*)(out + base + c0) = ov;
        \\    }
        \\  }
        \\} else {
        \\  for (int c = int(t); c < D; c += TG) out[base + c] = OT(float(x[base + c]) - coeff * dir[c]);
        \\}
    ;
};

// ── src/dsv41/dsv41_mla_joined.zig ──
pub const mj = struct {
    const kernels = k;
    pub fn replaceExact(comptime haystack: [:0]const u8, comptime needle: []const u8, comptime replacement: []const u8) [:0]const u8 {
        @setEvalBranchQuota(200_000);
        const idx = std.mem.indexOf(u8, haystack, needle) orelse @compileError("dsv41_mla_joined: needle not found in Metal source");
        if (std.mem.indexOfPos(u8, haystack, idx + needle.len, needle) != null) @compileError("dsv41_mla_joined: needle matched more than once in Metal source");
        return haystack[0..idx] ++ replacement ++ haystack[idx + needle.len ..];
    }
    pub const ATTN_SPLIT_NAX_MS4_SOURCE = blk: {
        const joined = replaceExact(kernels.ATTN_SPLIT_NAX_SOURCE, "const int p0 = meta[0],",
            \\const auto meta = rows + l * 9;
            \\const int stream = meta[7] & 3;
            \\const auto ring = stream == 0 ? ring0 : stream == 1 ? ring1 : stream == 2 ? ring2 : ring3;
            \\const auto comp = stream == 0 ? comp0 : stream == 1 ? comp1 : stream == 2 ? comp2 : comp3;
            \\const auto topk = stream == 0 ? topk0 : stream == 1 ? topk1 : stream == 2 ? topk2 : topk3;
            \\const int p0 = meta[0] - l,
        );
        const picks = replaceExact(joined, "topk[size_t(l) * K + t - nw]", "pick_row[t - nw]");
        // Flatten only the tile loop so the NAX helpers inline and AIR can scalarize
        // the address-taken Q, KV, score, probability and output fragments.
        const tiles = replaceExact(picks, "for (int t0 = t_lo;",
            \\const auto pick_row = topk + size_t(meta[8]) * K;
            \\auto run_tiles = [&]() __attribute__((flatten, always_inline)) {
            \\for (int t0 = t_lo;
        );
        break :blk replaceExact(tiles, "if (sub == 0) {",
            \\};
            \\run_tiles();
            \\if (sub == 0) {
        );
    };
    pub fn mergeMs4Source(comptime source: [:0]const u8) [:0]const u8 {
        return replaceExact(replaceExact(source, "meta[0] + i", "meta[i * 9]"), "meta[7] + i", "(meta[7] >> 2) + i");
    }
    pub const ATTN_DEC_SMAT_SPAN_SOURCE: [:0]const u8 = replaceExact(
        kernels.ATTN_DEC_SMAT_SOURCE,
        "const size_t dst_off = dsv41_head_at(l, head, H, meta[1], OG) * D + d0 + fn;",
        "const size_t dst_off = dsv41_head_at(meta[7] + l, head, H, meta[1], OG) * D + d0 + fn;",
    );
    pub const ATTN_DEC_SMAT_PACKED_SPAN_SOURCE: [:0]const u8 = replaceExact(
        kernels.ATTN_DEC_SMAT_PACKED_SOURCE,
        "const size_t dst_off = dsv41_head_at(l, head, H, meta[1], OG) * D + d0 + fn;",
        "const size_t dst_off = dsv41_head_at(meta[7] + l, head, H, meta[1], OG) * D + d0 + fn;",
    );
    pub const TOPK_DEDUP_SOURCE: [:0]const u8 =
        \\const uint tid = thread_index_in_threadgroup;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const ushort lane = thread_index_in_simdgroup;
        \\const int N = topk_shape[0] * topk_shape[1];
        \\const int nc = meta[0];
        \\if (N <= 0) {
        \\  if (tid == 0) u_count[0] = 0;
        \\  return;
        \\}
        \\threadgroup uint tg_kv[4096];
        \\threadgroup uint tg_sg_tot[8];
        \\if (nc <= 65536) {
        \\  const int words = (nc > 0) ? ((nc + 31) >> 5) : 0;
        \\  threadgroup metal::atomic_uint* bits = (threadgroup metal::atomic_uint*)tg_kv;
        \\  threadgroup uint* wbase = tg_kv + 2048;
        \\  for (int w = int(tid); w < words; w += 256) {
        \\    metal::atomic_store_explicit(&bits[w], 0u, metal::memory_order_relaxed);
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  for (int i = int(tid); i < N; i += 256) {
        \\    const int c = topk[i];
        \\    if (c >= 0 && c < nc) {
        \\      metal::atomic_fetch_or_explicit(&bits[c >> 5], 1u << uint(c & 31), metal::memory_order_relaxed);
        \\    } else {
        \\      remap[i] = -1;
        \\    }
        \\    u_ids[i] = -1;
        \\  }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  uint running = 0u;
        \\  for (int base = 0; base < words; base += 256) {
        \\    const int w = base + int(tid);
        \\    const uint mask = (w < words) ? metal::atomic_load_explicit(&bits[w], metal::memory_order_relaxed) : 0u;
        \\    const uint pc = metal::popcount(mask);
        \\    const uint s_incl = metal::simd_prefix_inclusive_sum(pc);
        \\    if (lane == 31) tg_sg_tot[sg] = s_incl;
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    uint sg_off = 0u;
        \\    uint chunk_tot = 0u;
        \\    #pragma clang loop unroll(full)
        \\    for (uint g = 0; g < 8u; ++g) {
        \\      const uint t = tg_sg_tot[g];
        \\      if (g < sg) sg_off += t;
        \\      chunk_tot += t;
        \\    }
        \\    if (w < words) {
        \\      const uint w_off = running + sg_off + s_incl - pc;
        \\      wbase[w] = w_off;
        \\      uint m = mask;
        \\      uint out_u = w_off;
        \\      while (m != 0u) {
        \\        const uint b = metal::ctz(m);
        \\        u_ids[out_u] = (w << 5) | int(b);
        \\        out_u++;
        \\        m &= m - 1u;
        \\      }
        \\    }
        \\    running += chunk_tot;
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  }
        \\  for (int i = int(tid); i < N; i += 256) {
        \\    const int c = topk[i];
        \\    if (c >= 0 && c < nc) {
        \\      const uint w = uint(c) >> 5;
        \\      const uint b = uint(c) & 31u;
        \\      const uint mask = metal::atomic_load_explicit(&bits[w], metal::memory_order_relaxed);
        \\      const uint below = (b == 0u) ? 0u : (mask & ((1u << b) - 1u));
        \\      remap[i] = int(wbase[w] + metal::popcount(below));
        \\    }
        \\  }
        \\  if (tid == 0) u_count[0] = int(running);
        \\  return;
        \\}
        \\int P = 1;
        \\while (P < N) P <<= 1;
        \\for (int i = int(tid); i < P; i += 256) {
        \\  uint v = 0xFFFFFFFFu;
        \\  if (i < N) {
        \\    const int c = topk[i];
        \\    if (c >= 0 && c < nc) {
        \\      v = (uint(c) << 12) | uint(i);
        \\    } else {
        \\      remap[i] = -1;
        \\    }
        \\    u_ids[i] = -1;
        \\  }
        \\  tg_kv[i] = v;
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\for (int k = 2; k <= P; k <<= 1) {
        \\  for (int j = k >> 1; j > 0; j >>= 1) {
        \\    for (int p = int(tid); p < (P >> 1); p += 256) {
        \\      const int i = ((p & ~(j - 1)) << 1) | (p & (j - 1));
        \\      const int ixj = i | j;
        \\      const uint a = tg_kv[i];
        \\      const uint b = tg_kv[ixj];
        \\      const bool asc = ((i & k) == 0);
        \\      if (asc ? (a > b) : (a < b)) {
        \\        tg_kv[i] = b;
        \\        tg_kv[ixj] = a;
        \\      }
        \\    }
        \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  }
        \\}
        \\uint running = 0u;
        \\for (int base = 0; base < N; base += 256) {
        \\  const int i = base + int(tid);
        \\  uint h = 0u;
        \\  if (i < N) {
        \\    const uint kv = tg_kv[i];
        \\    if (kv != 0xFFFFFFFFu) {
        \\      h = (i == 0 || (kv >> 12) != (tg_kv[i - 1] >> 12)) ? 1u : 0u;
        \\    }
        \\  }
        \\  const uint s_incl = metal::simd_prefix_inclusive_sum(h);
        \\  if (lane == 31) tg_sg_tot[sg] = s_incl;
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  uint sg_off = 0u;
        \\  uint chunk_tot = 0u;
        \\  #pragma clang loop unroll(full)
        \\  for (uint g = 0; g < 8u; ++g) {
        \\    const uint t = tg_sg_tot[g];
        \\    if (g < sg) sg_off += t;
        \\    chunk_tot += t;
        \\  }
        \\  if (i < N) {
        \\    const uint kv = tg_kv[i];
        \\    if (kv != 0xFFFFFFFFu) {
        \\      const uint u = running + sg_off + s_incl - 1u;
        \\      if (h != 0u) u_ids[u] = int(kv >> 12);
        \\      remap[kv & 0xFFFu] = int(u);
        \\    }
        \\  }
        \\  running += chunk_tot;
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\}
        \\if (tid == 0) u_count[0] = int(running);
    ;
};

// ── src/dsv41/dsv41_moe.zig ──
pub const moe = struct {
    pub const ENGRAM_PACK_SOURCE =
        \\#pragma clang fp contract(off)
        \\const uint t = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        \\const int TG = int(threads_per_threadgroup.x), j = int(threadgroup_position_in_grid.y), l = int(threadgroup_position_in_grid.z);
        \\const int HC = qk_shape[0], D = qk_shape[1];
        \\const int W = (sizeof(KT) == 2) ? 2 : 1;
        \\const int raw_cols = D + W * HC;
        \\const int P_COLS = ((D & 3) == 0) ? ((raw_cols + 3) & ~3) : raw_cols;
        \\const size_t xo = (size_t(l) * HC + j) * D;
        \\const size_t ko = size_t(l) * (HC + 1) * D + size_t(j) * D;
        \\const size_t vo = size_t(l) * (HC + 1) * D + size_t(HC) * D;
        \\const size_t po = size_t(l) * size_t(P_COLS);
        \\threadgroup float part[3][32];
        \\float sh = 0.0f, sk = 0.0f, sd = 0.0f;
        \\const int blocks = D / (TG * 4), extra = D - blocks * TG * 4;
        \\for (int b = 0; b <= blocks; ++b) {
        \\  const int c0 = b * TG * 4 + int(t) * 4;
        \\  const int n = b < blocks ? 4 : metal::clamp(extra - int(t) * 4, 0, 4);
        \\  if (n == 4 && (D & 3) == 0) {
        \\    const metal::vec<OT, 4> xv = dsv41_ld4(x + xo + c0);
        \\    const metal::vec<KT, 4> kv4 = dsv41_ld4(kv + ko + c0);
        \\    const float4 qv = dsv41_ld4(qk + size_t(j) * D + c0);
        \\    if (j == 0) {
        \\      *(device metal::vec<KT, 4>*)(out + po + c0) = dsv41_ld4(kv + vo + c0);
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int i = 0; i < 4; ++i) {
        \\      const float hv = float(xv[i]), kk = float(kv4[i]);
        \\      const float h2 = hv * hv, k2 = kk * kk, hq = hv * qv[i];
        \\      const float p = hq * kk;
        \\      sh = h2 + sh;
        \\      sk = k2 + sk;
        \\      sd = p + sd;
        \\    }
        \\  } else {
        \\    for (int i = 0; i < n; ++i) {
        \\      const float hv = float(x[xo + c0 + i]), kk = float(kv[ko + c0 + i]);
        \\      if (j == 0) out[po + c0 + i] = kv[vo + c0 + i];
        \\      const float h2 = hv * hv, k2 = kk * kk, hq = hv * qk[size_t(j) * D + c0 + i];
        \\      const float p = hq * kk;
        \\      sh = h2 + sh;
        \\      sk = k2 + sk;
        \\      sd = p + sd;
        \\    }
        \\  }
        \\}
        \\if (TG > 1) {
        \\  sh = metal::simd_sum(sh);
        \\  sk = metal::simd_sum(sk);
        \\  sd = metal::simd_sum(sd);
        \\}
        \\if (TG > 32) {
        \\  if (lane == 0u) { part[0][sg] = sh; part[1][sg] = sk; part[2][sg] = sd; }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  const bool own = int(t) < TG / 32;
        \\  sh = metal::simd_sum(own ? part[0][t] : 0.0f);
        \\  sk = metal::simd_sum(own ? part[1][t] : 0.0f);
        \\  sd = metal::simd_sum(own ? part[2][t] : 0.0f);
        \\}
        \\if (t == 0u) {
        \\  const float mh = sh * cst[0], mk = sk * cst[0];
        \\  const float eh = mh + cst[1], ek = mk + cst[1];
        \\  const float rh = metal::precise::rsqrt(eh), rk = metal::precise::rsqrt(ek);
        \\  const float rr = rh * rk;
        \\  const float d1 = sd * rr;
        \\  const float dot = d1 * cst[2];
        \\  const float ad = metal::abs(dot);
        \\  const float mg = metal::precise::sqrt(metal::isnan(ad) || ad > 1e-6f ? ad : 1e-6f);
        \\  const float s = dot < 0.0f ? -mg : mg;
        \\  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(s)));
        \\  const float g = s < 0.0f ? y : 1.0f - y;
        \\  if constexpr (sizeof(KT) == 2) {
        \\    const uint bits = as_type<uint>(g);
        \\    device ushort* dst = (device ushort*)(out + po + D) + size_t(j) * 2u;
        \\    dst[0] = ushort(bits & 0xFFFFu);
        \\    dst[1] = ushort(bits >> 16u);
        \\  } else {
        \\    out[po + D + j] = KT(g);
        \\  }
        \\  if (j == 0) {
        \\    for (int p = raw_cols; p < P_COLS; ++p) out[po + p] = KT(0);
        \\  }
        \\}
    ;
    pub const ENGRAM_PACK_ABL_SOURCE =
        \\#pragma clang fp contract(off)
        \\const uint t = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        \\const int TG = int(threads_per_threadgroup.x), j = int(threadgroup_position_in_grid.y), l = int(threadgroup_position_in_grid.z);
        \\const int HC = qk_shape[0], D = qk_shape[1];
        \\const int W = (sizeof(KT) == 2) ? 2 : 1;
        \\const int raw_cols = D + W * (HC + 1);
        \\const int P_COLS = ((D & 3) == 0) ? ((raw_cols + 3) & ~3) : raw_cols;
        \\const size_t xo = (size_t(l) * HC + j) * D;
        \\const size_t ko = size_t(l) * (HC + 1) * D + size_t(j) * D;
        \\const size_t vo = size_t(l) * (HC + 1) * D + size_t(HC) * D;
        \\const size_t po = size_t(l) * size_t(P_COLS);
        \\threadgroup float part[4][32];
        \\float sh = 0.0f, sk = 0.0f, sd = 0.0f, sv = 0.0f;
        \\const int blocks = D / (TG * 4), extra = D - blocks * TG * 4;
        \\for (int b = 0; b <= blocks; ++b) {
        \\  const int c0 = b * TG * 4 + int(t) * 4;
        \\  const int n = b < blocks ? 4 : metal::clamp(extra - int(t) * 4, 0, 4);
        \\  if (n == 4 && (D & 3) == 0) {
        \\    const metal::vec<OT, 4> xv = dsv41_ld4(x + xo + c0);
        \\    const metal::vec<KT, 4> kv4 = dsv41_ld4(kv + ko + c0);
        \\    const float4 qv = dsv41_ld4(qk + size_t(j) * D + c0);
        \\    if (j == 0) {
        \\      const metal::vec<KT, 4> vv4 = dsv41_ld4(kv + vo + c0);
        \\      const float4 dv4 = dsv41_ld4(dir + c0);
        \\      *(device metal::vec<KT, 4>*)(out + po + c0) = vv4;
        \\      #pragma clang loop unroll(full)
        \\      for (int i = 0; i < 4; ++i) sv = float(vv4[i]) * dv4[i] + sv;
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (int i = 0; i < 4; ++i) {
        \\      const float hv = float(xv[i]), kk = float(kv4[i]);
        \\      sh = hv * hv + sh;
        \\      sk = kk * kk + sk;
        \\      sd = (hv * qv[i]) * kk + sd;
        \\    }
        \\  } else {
        \\    for (int i = 0; i < n; ++i) {
        \\      const float hv = float(x[xo + c0 + i]), kk = float(kv[ko + c0 + i]);
        \\      if (j == 0) {
        \\        const KT vv_raw = kv[vo + c0 + i];
        \\        out[po + c0 + i] = vv_raw;
        \\        sv = float(vv_raw) * dir[c0 + i] + sv;
        \\      }
        \\      sh = hv * hv + sh;
        \\      sk = kk * kk + sk;
        \\      sd = (hv * qk[size_t(j) * D + c0 + i]) * kk + sd;
        \\    }
        \\  }
        \\}
        \\if (TG > 1) {
        \\  sh = metal::simd_sum(sh);
        \\  sk = metal::simd_sum(sk);
        \\  sd = metal::simd_sum(sd);
        \\  if (j == 0) sv = metal::simd_sum(sv);
        \\}
        \\if (TG > 32) {
        \\  if (lane == 0u) { part[0][sg] = sh; part[1][sg] = sk; part[2][sg] = sd; part[3][sg] = sv; }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  const bool own = int(t) < TG / 32;
        \\  sh = metal::simd_sum(own ? part[0][t] : 0.0f);
        \\  sk = metal::simd_sum(own ? part[1][t] : 0.0f);
        \\  sd = metal::simd_sum(own ? part[2][t] : 0.0f);
        \\  if (j == 0) sv = metal::simd_sum(own ? part[3][t] : 0.0f);
        \\}
        \\if (t == 0u) {
        \\  const float mh = sh * cst[0], mk = sk * cst[0];
        \\  const float eh = mh + cst[1], ek = mk + cst[1];
        \\  const float rh = metal::precise::rsqrt(eh), rk = metal::precise::rsqrt(ek);
        \\  const float rr = rh * rk;
        \\  const float d1 = sd * rr;
        \\  const float dot = d1 * cst[2];
        \\  const float ad = metal::abs(dot);
        \\  const float mg = metal::precise::sqrt(metal::isnan(ad) || ad > 1e-6f ? ad : 1e-6f);
        \\  const float s = dot < 0.0f ? -mg : mg;
        \\  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(s)));
        \\  const float g = s < 0.0f ? y : 1.0f - y;
        \\  if constexpr (sizeof(KT) == 2) {
        \\    const uint bits = as_type<uint>(g);
        \\    device ushort* dst = (device ushort*)(out + po + D) + size_t(j) * 2u;
        \\    dst[0] = ushort(bits & 0xFFFFu);
        \\    dst[1] = ushort(bits >> 16u);
        \\  } else {
        \\    out[po + D + j] = KT(g);
        \\  }
        \\  if (j == 0) {
        \\    const float ds = sv * cst[3];
        \\    if constexpr (sizeof(KT) == 2) {
        \\      const uint dbits = as_type<uint>(ds);
        \\      device ushort* ddst = (device ushort*)(out + po + D) + size_t(HC) * 2u;
        \\      ddst[0] = ushort(dbits & 0xFFFFu);
        \\      ddst[1] = ushort(dbits >> 16u);
        \\    } else {
        \\      out[po + D + HC] = KT(ds);
        \\    }
        \\    for (int p = raw_cols; p < P_COLS; ++p) out[po + p] = KT(0);
        \\  }
        \\}
    ;
    pub const ENGRAM_APPLY_PACKED_SOURCE =
        \\#pragma clang fp contract(off)
        \\const int l = int(thread_position_in_grid.y);
        \\const int c0 = int(thread_position_in_grid.x) * 4;
        \\const int HC = x_shape[1], D = x_shape[2];
        \\if (c0 >= D) return;
        \\const int P_COLS = packed_shape[1];
        \\const size_t po = size_t(l) * size_t(P_COLS);
        \\const int n = metal::min(4, D - c0);
        \\if (n == 4 && (D & 3) == 0) {
        \\  const metal::vec<KT, 4> vv = dsv41_ld4(packed + po + c0);
        \\  float vf[4];
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < 4; ++i) vf[i] = float(vv[i]);
        \\  for (int j = 0; j < HC; ++j) {
        \\    float g;
        \\    if constexpr (sizeof(KT) == 2) {
        \\      const size_t go = size_t(j) * 2u;
        \\      g = as_type<float>(uint(dsv41_ld_u16_at(packed + po + D, go)) | (uint(dsv41_ld_u16_at(packed + po + D, go + 1u)) << 16u));
        \\    } else {
        \\      g = float(packed[po + D + j]);
        \\    }
        \\    const size_t xo = (size_t(l) * HC + j) * D + c0;
        \\    const metal::vec<OT, 4> xv = dsv41_ld4(x + xo);
        \\    metal::vec<OT, 4> ov;
        \\    #pragma clang loop unroll(full)
        \\    for (int i = 0; i < 4; ++i) ov[i] = OT(float(xv[i]) + g * vf[i]);
        \\    *(device metal::vec<OT, 4>*)(out + xo) = ov;
        \\  }
        \\} else {
        \\  for (int j = 0; j < HC; ++j) {
        \\    float g;
        \\    if constexpr (sizeof(KT) == 2) {
        \\      const size_t go = size_t(j) * 2u;
        \\      g = as_type<float>(uint(dsv41_ld_u16_at(packed + po + D, go)) | (uint(dsv41_ld_u16_at(packed + po + D, go + 1u)) << 16u));
        \\    } else {
        \\      g = float(packed[po + D + j]);
        \\    }
        \\    const size_t xo = (size_t(l) * HC + j) * D + c0;
        \\    for (int i = 0; i < n; ++i) {
        \\      const float gv = g * float(packed[po + c0 + i]);
        \\      out[xo + i] = OT(float(x[xo + i]) + gv);
        \\    }
        \\  }
        \\}
    ;
    pub const ENGRAM_APPLY_PACKED_ABL_SOURCE =
        \\#pragma clang fp contract(off)
        \\const int l = int(thread_position_in_grid.y);
        \\const int c0 = int(thread_position_in_grid.x) * 4;
        \\const int HC = x_shape[1], D = x_shape[2];
        \\if (c0 >= D) return;
        \\const int P_COLS = packed_shape[1];
        \\const size_t po = size_t(l) * size_t(P_COLS);
        \\float ds;
        \\if constexpr (sizeof(KT) == 2) {
        \\  const size_t doff = size_t(HC) * 2u;
        \\  ds = as_type<float>(uint(dsv41_ld_u16_at(packed + po + D, doff)) | (uint(dsv41_ld_u16_at(packed + po + D, doff + 1u)) << 16u));
        \\} else {
        \\  ds = float(packed[po + D + HC]);
        \\}
        \\const int n = metal::min(4, D - c0);
        \\if (n == 4 && (D & 3) == 0) {
        \\  const metal::vec<KT, 4> vv = dsv41_ld4(packed + po + c0);
        \\  const float4 dv = dsv41_ld4(dir + c0);
        \\  float vp[4];
        \\  #pragma clang loop unroll(full)
        \\  for (int i = 0; i < 4; ++i) vp[i] = float(vv[i]) - ds * dv[i];
        \\  for (int j = 0; j < HC; ++j) {
        \\    float g;
        \\    if constexpr (sizeof(KT) == 2) {
        \\      const size_t go = size_t(j) * 2u;
        \\      g = as_type<float>(uint(dsv41_ld_u16_at(packed + po + D, go)) | (uint(dsv41_ld_u16_at(packed + po + D, go + 1u)) << 16u));
        \\    } else {
        \\      g = float(packed[po + D + j]);
        \\    }
        \\    const size_t xo = (size_t(l) * HC + j) * D + c0;
        \\    const metal::vec<OT, 4> xv = dsv41_ld4(x + xo);
        \\    metal::vec<OT, 4> ov;
        \\    #pragma clang loop unroll(full)
        \\    for (int i = 0; i < 4; ++i) ov[i] = OT(float(xv[i]) + g * vp[i]);
        \\    *(device metal::vec<OT, 4>*)(out + xo) = ov;
        \\  }
        \\} else {
        \\  for (int j = 0; j < HC; ++j) {
        \\    float g;
        \\    if constexpr (sizeof(KT) == 2) {
        \\      const size_t go = size_t(j) * 2u;
        \\      g = as_type<float>(uint(dsv41_ld_u16_at(packed + po + D, go)) | (uint(dsv41_ld_u16_at(packed + po + D, go + 1u)) << 16u));
        \\    } else {
        \\      g = float(packed[po + D + j]);
        \\    }
        \\    const size_t xo = (size_t(l) * HC + j) * D + c0;
        \\    for (int i = 0; i < n; ++i) {
        \\      const float vp = float(packed[po + c0 + i]) - ds * dir[c0 + i];
        \\      out[xo + i] = OT(float(x[xo + i]) + g * vp);
        \\    }
        \\  }
        \\}
    ;
};

// ── src/dsv41/dsv41_qat.zig ──
pub const qat = struct {
    pub const QAT_HEADER: [:0]const u8 =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\inline float round_scale(float v) {
        \\  uint b = as_type<uint>(v);
        \\  int e = int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
        \\  return as_type<float>(uint(clamp(e + 127, 1, 254)) << 23);
        \\}
        \\inline float round_e4m3(float v) {
        \\  if (v == 0.0f) return 0.0f;
        \\  int e = max(int((as_type<uint>(v) >> 23) & 0xFFu) - 127, -6);
        \\  float step = as_type<float>(uint(e - 3 + 127) << 23);
        \\  return min(rint(v / step) * step, 448.0f);
        \\}
        \\inline float round_e2m1(float a) {
        \\  float step = a < 2.0f ? 0.5f : (a < 4.0f ? 1.0f : 2.0f);
        \\  return min(rint(a / step) * step, 6.0f);
        \\}
        \\inline float qat_scale_m(float amax, int mode) {
        \\  if (mode == 0) return round_scale(max(amax, 1e-4f) * (1.0f / 448.0f));
        \\  if (mode == 1) return round_scale(max(amax, 6.0f * 1.1754943508222875e-38f) * (1.0f / 6.0f));
        \\  return round_e4m3(max(amax, 6.0f * 0.001953125f) / 6.0f);
        \\}
        \\template <int MODE>
        \\inline float qat_scale(float amax) { return qat_scale_m(amax, MODE); }
        \\inline float qat_round_m(float v, float s, int mode) {
        \\  if (mode == 0) {
        \\    const float t = clamp(precise::divide(v, s), -448.0f, 448.0f);
        \\    return copysign(round_e4m3(fabs(t)), t) * s;
        \\  }
        \\  const float t = clamp(precise::divide(v, s), -6.0f, 6.0f);
        \\  return copysign(round_e2m1(fabs(t)), t) * s;
        \\}
        \\template <int MODE>
        \\inline float qat_round(float v, float s) { return qat_round_m(v, s, MODE); }
    ;
    pub const PACK_HEADER: [:0]const u8 =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\constant float E2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        \\inline float scale_of(uint b, int MODE) {
        \\  if (MODE == 1) return as_type<float>(clamp(b, 1u, 254u) << 23);
        \\  const uint e = (b >> 3) & 15u, m = b & 7u;
        \\  return e == 0u ? float(m) * 0.001953125f : as_type<float>((e + 120u) << 23 | m << 20);
        \\}
        \\// The scale byte that holds `s` exactly, or 256.
        \\inline uint scale_byte(float s, int MODE) {
        \\  const uint bits = as_type<uint>(s);
        \\  const int e = int((bits >> 23) & 0xFFu) - 127;
        \\  if (MODE == 1) return ((bits & 0x807FFFFFu) == 0u && e >= -126 && e <= 127) ? uint(e + 127) : 256u;
        \\  if (s <= 0.0f || s > 448.0f) return 256u;
        \\  if (e >= -6) {
        \\    if ((bits & 0xFFFFFu) != 0u) return 256u;
        \\    return uint(e + 7) << 3 | ((bits >> 20) & 7u);
        \\  }
        \\  const float k = s * 512.0f;
        \\  return (k == rint(k) && k >= 1.0f && k <= 7.0f) ? uint(k) : 256u;
        \\}
        \\// The E2M1 code of `t`, or 16 when `t` is not one.
        \\inline uint code_of(float t) {
        \\  const float a = fabs(t);
        \\  for (uint i = 0; i < 8u; ++i) if (a == E2M1[i]) return i | (signbit(t) ? 8u : 0u);
        \\  return 16u;
        \\}
    ;
    pub const HC_SPLIT_SOURCE: [:0]const u8 =
        \\#pragma clang fp contract(off)
        \\#pragma clang fp reassociate(off)
        \\const uint row = thread_position_in_grid.x;
        \\if (row >= threads_per_grid.x) return;
        \\const float e = eps[0];
        \\float m[16];
        \\for (uint j = 0; j < 4; ++j) {
        \\  float z = mixes[row * 24 + j] * scale[0] + base[j];
        \\  pre[row * 4 + j] = 1.0f / (1.0f + precise::exp(-z)) + e;
        \\  z = mixes[row * 24 + 4 + j] * scale[1] + base[4 + j];
        \\  post[row * 4 + j] = 2.0f / (1.0f + precise::exp(-z));
        \\}
        \\for (uint j = 0; j < 4; ++j) {
        \\  float mx = -INFINITY;
        \\  for (uint k = 0; k < 4; ++k) {
        \\    m[j * 4 + k] = mixes[row * 24 + 8 + j * 4 + k] * scale[2] + base[8 + j * 4 + k];
        \\    mx = max(mx, m[j * 4 + k]);
        \\  }
        \\  float sum = 0.0f;
        \\  for (uint k = 0; k < 4; ++k) { m[j * 4 + k] = precise::exp(m[j * 4 + k] - mx); sum += m[j * 4 + k]; }
        \\  for (uint k = 0; k < 4; ++k) m[j * 4 + k] = m[j * 4 + k] / sum + e;
        \\}
        \\for (uint it = 0; it < uint(ITERS); ++it) {
        \\  if (it != 0) {
        \\    for (uint j = 0; j < 4; ++j) {
        \\      float sum = 0.0f;
        \\      for (uint k = 0; k < 4; ++k) sum += m[j * 4 + k];
        \\      for (uint k = 0; k < 4; ++k) m[j * 4 + k] /= sum + e;
        \\    }
        \\  }
        \\  for (uint k = 0; k < 4; ++k) {
        \\    float sum = 0.0f;
        \\    for (uint j = 0; j < 4; ++j) sum += m[j * 4 + k];
        \\    for (uint j = 0; j < 4; ++j) m[j * 4 + k] /= sum + e;
        \\  }
        \\}
        \\for (uint i = 0; i < 16; ++i) comb[row * 16 + i] = m[i];
    ;
};

// ── src/dsv41/ubench.zig ──
pub const ub = struct {
    pub const LINK_SOURCE: [:0]const u8 =
        \\const uint i = thread_position_in_grid.x;
        \\if (i >= uint(topk_shape[0]) * uint(topk_shape[1])) return;
        \\out[i] = topk[i];
        \\if (i == 0u && float(rows[0]) == 1.5e30f) out[0] = ids[0];
        \\if (i == 0u && ids[0] == -7) out[0] = topk[1];
    ;
    pub const FUSION_LINK_SOURCE: [:0]const u8 =
        \\const uint i = thread_position_in_grid.x;
        \\if (i >= uint(N)) return;
        \\out[i] = base[i];
        \\if (i == 0u && float(dep_a[0]) == 1.5e30f) out[0] = T(float(dep_b[0]));
        \\if (i == 0u && float(dep_b[1]) == 1.5e30f) out[0] = T(float(dep_a[1]));
    ;
};
