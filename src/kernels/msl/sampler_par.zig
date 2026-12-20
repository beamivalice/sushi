//! Five-pass 64-threadgroup parallel GPU sampler draw (SD1) & rejection (REJ_PAR) MSL sources (src/sampler_draw.zig).
//! Pure MSL leaf — zero runtime Metal, MLX, or architecture imports.
const HEADER = @import("sampler.zig").HEADER;

pub const SD1_HEADER = HEADER ++ "\n" ++
    \\#define SD1_G 64u
    \\#define SD1_TG 256u
    \\#define SD1_NB 64u
    \\#define SD1_SUB 256u
    \\#define SD1_SCALE 16384.0f
    \\#define SD1_INV_SCALE (1.0f / 16384.0f)
    \\static inline uint sd1_bin(float m, float v) { return uint(metal::clamp((m - v) * 2.0f, 0.0f, 63.0f)); }
    \\static inline uint sd1_sub(float m, float v, uint cut) {
    \\  return uint(metal::clamp(((m - v) - float(cut) * 0.5f) * 512.0f, 0.0f, 255.0f));
    \\}
    \\#define SD_BASE_P(out, expr) { uint c_ = 0u; for (uint j_ = 0u; j_ < n; ++j_) { const uint k = sushi_draw_key(SD_VAL(j_)); c_ += (expr) ? 1u : 0u; } \
    \\  const uint pre_ = metal::simd_prefix_exclusive_sum(c_); const uint tot_ = metal::simd_sum(c_); if (lane == 0u) pu[sg][32] = tot_; SD_BARRIER; \
    \\  uint b_ = pre_; for (uint g_ = 0u; g_ < sg; ++g_) b_ += pu[g_][32]; out = b_; SD_BARRIER; }
    \\#define SD1_ARGMAX_REDUCE(best_, bi_, sm_, si_, nsg_, fb_, fi_) do { \
    \\  const float sb_ = metal::simd_max(best_); \
    \\  const uint cand_ = metal::simd_min((best_) == sb_ ? (bi_) : 0xFFFFFFFFu); \
    \\  if (lane == 0u) { (sm_)[sg] = sb_; (si_)[sg] = cand_; } \
    \\  SD_BARRIER; \
    \\  if (tid == 0u) { \
    \\    (fb_) = -INFINITY; (fi_) = 0xFFFFFFFFu; \
    \\    for (uint g_ = 0u; g_ < (nsg_); ++g_) { \
    \\      const uint cg_ = (si_)[g_]; \
    \\      if (cg_ != 0xFFFFFFFFu && ((fi_) == 0xFFFFFFFFu || (sm_)[g_] > (fb_) || ((sm_)[g_] == (fb_) && cg_ < (fi_)))) { \
    \\        (fb_) = (sm_)[g_]; (fi_) = cg_; \
    \\      } \
    \\    } \
    \\  } \
    \\} while (false)
    \\#define SD1_NUCLEUS_DESCENT(row_x_, ps_b_, ps_i_, fb_, fi_) do { \
    \\  threadgroup float (*pfc_)[32] = (threadgroup float (*)[32])ce2; \
    \\  uint tau = 0u; \
    \\  float above_s = 0.0f, above_c = 0.0f; \
    \\  for (uint r = 0u; r < 7u; ++r) { \
    \\    const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r); \
    \\    sushi_draw_masses bins = {}; \
    \\    sushi_draw_masses bins_c = {}; \
    \\    SD_FOREACH_V4((row_x_), V, tid, uint(TG), v4, v, id_, { \
    \\      const uint k = sushi_draw_key(v); \
    \\      if (r == 0u || (k >> up) == (tau >> up)) { \
    \\        const uint b_ = (k >> shift) & (nb - 1u); \
    \\        float bs_ = bins[b_]; float bc_ = bins_c[b_]; \
    \\        sushi_neumaier_add(bs_, bc_, metal::precise::exp(v - m)); \
    \\        bins[b_] = bs_; bins_c[b_] = bc_; \
    \\      } \
    \\    }); \
    \\    for (uint d = 0u; d < nb; ++d) { \
    \\      float bs_ = bins[d], bc_ = bins_c[d]; \
    \\      sushi_neumaier_simd(bs_, bc_); \
    \\      if (lane == 0u) { pf[sg][d] = bs_; pfc_[sg][d] = bc_; } \
    \\    } \
    \\    SD_BARRIER; \
    \\    if (sg == 0u) { \
    \\      float t_s = 0.0f, t_c = 0.0f; \
    \\      if (lane < nb) for (uint g = 0u; g < NSG; ++g) { \
    \\        sushi_neumaier_add(t_s, t_c, pf[g][nb - 1u - lane]); \
    \\        sushi_neumaier_add(t_s, t_c, pfc_[g][nb - 1u - lane]); \
    \\      } \
    \\      float exc_s = above_s, exc_c = above_c; \
    \\      for (uint q = 0u; q < nb; ++q) { \
    \\        const float qs = metal::simd_shuffle(t_s, q); \
    \\        const float qc = metal::simd_shuffle(t_c, q); \
    \\        if (q < lane) { \
    \\          sushi_neumaier_add(exc_s, exc_c, qs); \
    \\          sushi_neumaier_add(exc_s, exc_c, qc); \
    \\        } \
    \\      } \
    \\      float inc_s = exc_s, inc_c = exc_c; \
    \\      sushi_neumaier_add(inc_s, inc_c, t_s); \
    \\      sushi_neumaier_add(inc_s, inc_c, t_c); \
    \\      const uint sel = metal::min(metal::simd_min((lane < nb && (inc_s + inc_c) >= pz) ? lane : 0xFFu), nb - 1u); \
    \\      above_s = metal::simd_shuffle(exc_s, sel); \
    \\      above_c = metal::simd_shuffle(exc_c, sel); \
    \\      if (lane == 0u) { su[0] = nb - 1u - sel; sf[0] = above_s + above_c; } \
    \\    } \
    \\    SD_BARRIER; \
    \\    tau |= su[0] << shift; \
    \\  } \
    \\  const float s_gt = sf[0]; \
    \\  const float e_tau = metal::precise::exp(sushi_draw_unkey(tau) - m); \
    \\  const uint STRIPE = (uint(V) + uint(TG) - 1u) / uint(TG); \
    \\  const uint i0 = tid * STRIPE; \
    \\  const uint n = i0 < uint(V) ? metal::min(STRIPE, uint(V) - i0) : 0u; \
    \\  const device T* x = (row_x_) + i0; \
    \\  uint base_p = 0u; \
    \\  SD_BASE_P(base_p, k == tau); \
    \\  uint po = 0u; \
    \\  float best = -INFINITY; uint bi = 0xFFFFFFFFu; \
    \\  for (uint j = 0u; j < n; ++j) { \
    \\    const float v = SD_VAL(j); \
    \\    const uint k = sushi_draw_key(v); \
    \\    const bool keep = (k > tau || (k == tau && s_gt + float(base_p + po++) * e_tau < pz)) && (!do_m || v - m >= lmp); \
    \\    if (keep && v > -INFINITY) { \
    \\      const float s = v + sushi_draw_gumbel(i0 + j, key0, key1); \
    \\      if (s > best) { best = s; bi = i0 + j; } \
    \\    } \
    \\  } \
    \\  SD1_ARGMAX_REDUCE(best, bi, (ps_b_), (ps_i_), NSG, (fb_), (fi_)); \
    \\} while (false)
;

pub const SD1_P1_SOURCE =
    \\const uint gid = threadgroup_position_in_grid.x;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\const float inv_t = fparams[0];
    \\const float top_p = fparams[1];
    \\const uint top_k = uparams[0];
    \\const bool do_m = uparams[1] != 0u;
    \\const bool do_k = top_k > 0u && top_k < uint(V);
    \\const bool do_p = top_p < 1.0f;
    \\const bool filtered = do_k || do_p || do_m;
    \\const uint key0 = keys[0], key1 = keys[1];
    \\const bool v4 = ((ulong(logits) & (ulong(sizeof(vec<T, 4>)) - 1u)) == 0u);
    \\const uint gtid = gid * SD1_TG + tid;
    \\const uint gstep = SD1_G * SD1_TG;
    \\float best = -INFINITY;
    \\uint bi = 0xFFFFFFFFu;
    \\if (!filtered) {
    \\  SD_FOREACH_V4(logits, V, gtid, gstep, v4, v, id_, {
    \\    if (v > -INFINITY) {
    \\      const float s = v + sushi_draw_gumbel(id_, key0, key1);
    \\      if (s > best || (s == best && id_ < bi)) { best = s; bi = id_; }
    \\    }
    \\  });
    \\  threadgroup float sm[8];
    \\  threadgroup uint si[8];
    \\  float fb = -INFINITY; uint fi = 0xFFFFFFFFu;
    \\  SD1_ARGMAX_REDUCE(best, bi, sm, si, 8u, fb, fi);
    \\  if (tid == 0u) { pm[gid] = fb; pi[gid] = fi; }
    \\} else {
    \\  SD_FOREACH_V4(logits, V, gtid, gstep, v4, v, id_, { best = metal::max(best, v); });
    \\  best = metal::simd_max(best);
    \\  threadgroup float sm[8];
    \\  if (lane == 0u) sm[sg] = best;
    \\  SD_BARRIER;
    \\  if (tid == 0u) {
    \\    float fb = sm[0];
    \\    for (uint g = 1u; g < 8u; ++g) fb = metal::max(fb, sm[g]);
    \\    pm[gid] = fb; pi[gid] = 0u;
    \\  }
    \\}
;

pub const SD1_P2_SOURCE =
    \\const uint gid = threadgroup_position_in_grid.x;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\const float inv_t = fparams[0];
    \\const float top_p = fparams[1];
    \\const uint top_k = uparams[0];
    \\const bool do_k = top_k > 0u && top_k < uint(V);
    \\const bool do_p = top_p < 1.0f;
    \\if (!do_k && !do_p) return;
    \\float m = -INFINITY;
    \\for (uint g = 0u; g < SD1_G; ++g) m = metal::max(m, pm[g]);
    \\if (!(m > -INFINITY)) return;
    \\threadgroup atomic_uint th[SD1_NB];
    \\threadgroup atomic_uint tm[SD1_NB];
    \\if (tid < SD1_NB) {
    \\  atomic_store_explicit(&th[tid], 0u, memory_order_relaxed);
    \\  atomic_store_explicit(&tm[tid], 0u, memory_order_relaxed);
    \\}
    \\SD_BARRIER;
    \\const bool want_m = !do_k && do_p;
    \\float z_sum = 0.0f, z_comp = 0.0f;
    \\const bool v4 = ((ulong(logits) & (ulong(sizeof(vec<T, 4>)) - 1u)) == 0u);
    \\SD_FOREACH_V4(logits, V, gid * SD1_TG + tid, SD1_G * SD1_TG, v4, v, id_, {
    \\  if (v > -INFINITY) {
    \\    const uint b = sd1_bin(m, v);
    \\    atomic_fetch_add_explicit(&th[b], 1u, memory_order_relaxed);
    \\    if (want_m) {
    \\      const float e = metal::precise::exp(v - m);
    \\      sushi_neumaier_add(z_sum, z_comp, e);
    \\      const float bs = (b < 63u) ? metal::precise::exp(float(b) * 0.5f) : 1.0f;
    \\      atomic_fetch_add_explicit(&tm[b], uint(metal::min(e * bs * SD1_SCALE, SD1_SCALE)), memory_order_relaxed);
    \\    }
    \\  }
    \\});
    \\if (want_m) {
    \\  sushi_neumaier_simd(z_sum, z_comp);
    \\  if (lane == 0u) {
    \\    gz[gid * 16u + sg * 2u + 0u] = z_sum;
    \\    gz[gid * 16u + sg * 2u + 1u] = z_comp;
    \\  }
    \\}
    \\SD_BARRIER;
    \\if (tid < SD1_NB) {
    \\  gh[gid * SD1_NB + tid] = atomic_load_explicit(&th[tid], memory_order_relaxed);
    \\  if (want_m) gm[gid * SD1_NB + tid] = atomic_load_explicit(&tm[tid], memory_order_relaxed);
    \\}
;

pub const SD1_P3_SOURCE =
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\const uint NSG = uint(TG) / 32u;
    \\const float inv_t = fparams[0];
    \\const float top_p = fparams[1];
    \\const float lmp = fparams[2];
    \\const uint top_k = uparams[0];
    \\const bool do_m = uparams[1] != 0u;
    \\const bool do_k = top_k > 0u && top_k < uint(V);
    \\const bool do_p = top_p < 1.0f;
    \\const uint key0 = keys[0], key1 = keys[1];
    \\const device T* row_x = logits;
    \\const bool v4 = ((ulong(row_x) & (ulong(sizeof(vec<T, 4>)) - 1u)) == 0u);
    \\if (!do_k && !do_p && !do_m) {
    \\  if (tid == 0u) {
    \\    float fb = -INFINITY; uint fi = 0xFFFFFFFFu;
    \\    for (uint g = 0u; g < SD1_G; ++g) {
    \\      const uint cg = pi[g];
    \\      if (cg != 0xFFFFFFFFu && (fi == 0xFFFFFFFFu || pm[g] > fb || (pm[g] == fb && cg < fi))) { fb = pm[g]; fi = cg; }
    \\    }
    \\    if (fi == 0xFFFFFFFFu) { SD_FALLBACK(fi, row_x); }
    \\    tok[0] = fi; route_of[0] = 0u; meta[0] = 0u;
    \\  }
    \\  return;
    \\}
    \\float m = -INFINITY;
    \\for (uint g = 0u; g < SD1_G; ++g) m = metal::max(m, pm[g]);
    \\if (!(m > -INFINITY)) {
    \\  if (tid == 0u) { uint fi = 0u; SD_FALLBACK(fi, row_x); tok[0] = fi; route_of[0] = 0u; meta[0] = 0u; }
    \\  return;
    \\}
    \\threadgroup uint sd_p[1056];
    \\threadgroup uint (*pu)[33] = (threadgroup uint (*)[33])sd_p;
    \\threadgroup float (*pf)[33] = (threadgroup float (*)[33])sd_p;
    \\threadgroup uint su[3];
    \\threadgroup float sf[2];
    \\threadgroup uint* ci2 = sd_p;
    \\threadgroup uint ck[1024];
    \\threadgroup float ce2[1024];
    \\threadgroup float ps_z2[32];
    \\threadgroup float ps_c[32];
    \\threadgroup uint p_id[32];
    \\if (do_k || do_p) {
    \\  if (tid < SD1_NB) {
    \\    uint c = 0u; ulong sum_m = 0ul;
    \\    for (uint g = 0u; g < SD1_G; ++g) {
    \\      c += gh[g * SD1_NB + tid];
    \\      if (!do_k) sum_m += ulong(gm[g * SD1_NB + tid]);
    \\    }
    \\    ci2[tid] = c;
    \\    if (!do_k) {
    \\      const float lo = float(sum_m) * SD1_INV_SCALE;
    \\      const float inv_bs = (tid < 63u) ? metal::precise::exp(-float(tid) * 0.5f) : 1.0f;
    \\      ce2[tid] = lo * inv_bs;
    \\      ce2[SD1_NB + tid] = (lo + float(c) * SD1_INV_SCALE) * inv_bs;
    \\    }
    \\  }
    \\  SD_BARRIER;
    \\  if (tid == 0u) {
    \\    uint cut_lo = 63u, cut_hi = 63u, total = 0u;
    \\    float pz = 0.0f;
    \\    uint run_c = 0u;
    \\    if (do_k) {
    \\      for (uint b = 0u; b < SD1_NB; ++b) {
    \\        run_c += ci2[b];
    \\        if (run_c >= top_k) { cut_hi = b; total = run_c; break; }
    \\      }
    \\    } else {
    \\      float z_sum = 0.0f, z_comp = 0.0f;
    \\      for (uint g = 0u; g < SD1_G * 8u; ++g) {
    \\        sushi_neumaier_add(z_sum, z_comp, gz[g * 2u + 0u]);
    \\        sushi_neumaier_add(z_sum, z_comp, gz[g * 2u + 1u]);
    \\      }
    \\      const float total_z = z_sum + z_comp;
    \\      pz = metal::max(top_p, 1.17549435e-38f) * total_z;
    \\      const float pad = total_z * 1e-4f;
    \\      float s_lo_s = 0.0f, s_lo_c = 0.0f;
    \\      float s_hi_s = 0.0f, s_hi_c = 0.0f;
    \\      for (uint b = 0u; b < SD1_NB; ++b) {
    \\        sushi_neumaier_add(s_lo_s, s_lo_c, ce2[b]);
    \\        sushi_neumaier_add(s_hi_s, s_hi_c, ce2[SD1_NB + b]);
    \\        run_c += ci2[b];
    \\        if (cut_lo == 63u && (s_hi_s + s_hi_c) + pad >= pz) cut_lo = b;
    \\        if (cut_hi == 63u && (s_lo_s + s_lo_c) - pad >= pz) { cut_hi = b; total = run_c; break; }
    \\      }
    \\    }
    \\    su[0] = cut_lo; su[1] = cut_hi; su[2] = total;
    \\    sf[1] = pz;
    \\  }
    \\  SD_BARRIER;
    \\  const uint cut_lo = su[0], cut_hi = su[1], total = su[2];
    \\  const float pz = sf[1];
    \\  if ((do_k || cut_hi < 63u) && total > 0u && total <= uint(TG)) {
    \\    uint mine = 0u;
    \\    SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
    \\      if (v > -INFINITY && sd1_bin(m, v) <= cut_hi) ++mine;
    \\    });
    \\    const uint pre = metal::simd_prefix_exclusive_sum(mine);
    \\    const uint tot = metal::simd_sum(mine);
    \\    if (lane == 0u) pu[sg][32] = tot;
    \\    SD_BARRIER;
    \\    uint at = pre;
    \\    for (uint g = 0u; g < sg; ++g) at += pu[g][32];
    \\    SD_BARRIER;
    \\    SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
    \\      if (v > -INFINITY && sd1_bin(m, v) <= cut_hi) {
    \\        ci2[at] = id_; ck[at] = sushi_draw_key(v); ce2[at] = metal::precise::exp(v - m); ++at;
    \\      }
    \\    });
    \\    SD_BARRIER;
    \\    const bool have = tid < total;
    \\    const uint it = have ? ci2[tid] : 0u;
    \\    const uint kt = have ? ck[tid] : 0u;
    \\    uint rank = 0u;
    \\    uint tie_before = 0u;
    \\    float s_gt = 0.0f, s_gt_c = 0.0f;
    \\    if (have) for (uint q = 0u; q < total; ++q) {
    \\      const uint kq = ck[q];
    \\      if (kq > kt) {
    \\        if (do_k) ++rank;
    \\        if (do_p) sushi_neumaier_add(s_gt, s_gt_c, ce2[q]);
    \\      } else if (kq == kt && ci2[q] < it) {
    \\        if (do_k) ++rank;
    \\        if (do_p) ++tie_before;
    \\      }
    \\    }
    \\    const float above = (have && do_p) ? ((s_gt + s_gt_c) + float(tie_before) * ce2[tid]) : 0.0f;
    \\    const bool ink = have && (!do_k || rank < top_k);
    \\    float lim = pz;
    \\    if (do_k && do_p) {
    \\      float ss = ink ? ce2[tid] : 0.0f, sc = 0.0f;
    \\      sushi_neumaier_simd(ss, sc);
    \\      if (lane == 0u) { ps_z2[sg] = ss; ps_c[sg] = sc; }
    \\      SD_BARRIER;
    \\      float z_sum = 0.0f, z_comp = 0.0f;
    \\      for (uint g = 0u; g < NSG; ++g) {
    \\        sushi_neumaier_add(z_sum, z_comp, ps_z2[g]);
    \\        sushi_neumaier_add(z_sum, z_comp, ps_c[g]);
    \\      }
    \\      lim = metal::max(top_p, 1.17549435e-38f) * (z_sum + z_comp);
    \\      SD_BARRIER;
    \\    }
    \\    float best = -INFINITY; uint bi = 0xFFFFFFFFu;
    \\    if (ink && (!do_p || above < lim) && (!do_m || sushi_draw_unkey(kt) - m >= lmp)) {
    \\      best = sushi_draw_unkey(kt) + sushi_draw_gumbel(it, key0, key1);
    \\      bi = it;
    \\    }
    \\    float fb = -INFINITY; uint fi = 0xFFFFFFFFu;
    \\    SD1_ARGMAX_REDUCE(best, bi, ps_z2, p_id, NSG, fb, fi);
    \\    if (tid == 0u) {
    \\      if (fi == 0xFFFFFFFFu) { SD_FALLBACK(fi, row_x); }
    \\      tok[0] = fi; route_of[0] = 1u; meta[0] = 0u;
    \\    }
    \\    return;
    \\  }
    \\  if (!do_k) {
    \\    if (cut_lo == cut_hi && cut_lo < 63u) {
    \\      if (tid == 0u) {
    \\        route_of[0] = 2u;
    \\        meta[0] = 2u; meta[1] = cut_lo; meta[2] = as_type<uint>(m); meta[3] = as_type<uint>(pz);
    \\      }
    \\      return;
    \\    }
    \\    // Boundary spans >1 bin or bin 63: exact coalesced radix descent inside p3.
    \\    float fb = -INFINITY; uint fi = 0xFFFFFFFFu;
    \\    SD1_NUCLEUS_DESCENT(row_x, ps_z2, p_id, fb, fi);
    \\    if (tid == 0u) {
    \\      if (fi == 0xFFFFFFFFu) { SD_FALLBACK(fi, row_x); }
    \\      tok[0] = fi; route_of[0] = 2u; meta[0] = 0u;
    \\    }
    \\    return;
    \\  }
    \\}
    \\// Rare do_k or do_m-only path (kept inside SD1 so dry-plan envelopes match live draws).
    \\const uint STRIPE = (uint(V) + uint(TG) - 1u) / uint(TG);
    \\const uint i0 = tid * STRIPE;
    \\const uint n = i0 < uint(V) ? metal::min(STRIPE, uint(V) - i0) : 0u;
    \\const device T* x = row_x + i0;
    \\float best = -INFINITY; uint bi = 0xFFFFFFFFu;
    \\uint kth = 0u, tk = 0u, base_k = 0u;
    \\if (do_k) {
    \\  uint above = 0u;
    \\  for (uint r = 0u; r < 7u; ++r) {
    \\    const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r);
    \\    sushi_draw_counts bins = {};
    \\    SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
    \\      const uint k = sushi_draw_key(v);
    \\      if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u;
    \\    });
    \\    for (uint d = 0u; d < nb; ++d) { const uint c = metal::simd_sum(bins[d]); if (lane == 0u) pu[sg][d] = c; }
    \\    SD_BARRIER;
    \\    if (sg == 0u) {
    \\      uint t = 0u;
    \\      if (lane < nb) for (uint g = 0u; g < NSG; ++g) t += pu[g][nb - 1u - lane];
    \\      const uint exc = above + metal::simd_prefix_exclusive_sum(t);
    \\      const uint sel = metal::min(metal::simd_min((lane < nb && exc + t >= top_k) ? lane : 0xFFu), nb - 1u);
    \\      above = metal::simd_sum(lane == sel ? exc : 0u);
    \\      const uint eq = metal::simd_sum(lane == sel ? t : 0u);
    \\      if (lane == 0u) { su[0] = nb - 1u - sel; su[1] = above; su[2] = eq; }
    \\    }
    \\    SD_BARRIER;
    \\    kth |= su[0] << shift;
    \\  }
    \\  tk = top_k - su[1];
    \\  if (tk < su[2]) SD_BASE(base_k, k == kth, false);
    \\}
    \\uint tau = 0u, base_p = 0u;
    \\float s_gt = 0.0f, e_tau = 0.0f, pz = 0.0f;
    \\if (do_p) {
    \\  threadgroup float (*pfc_)[32] = (threadgroup float (*)[32])ce2;
    \\  float above_s = 0.0f, above_c = 0.0f, lim = 0.0f;
    \\  for (uint r = 0u; r < 7u; ++r) {
    \\    const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r);
    \\    sushi_draw_masses bins = {};
    \\    sushi_draw_masses bins_c = {};
    \\    float zr_s = 0.0f, zr_c = 0.0f;
    \\    uint ko = 0u;
    \\    for (uint j = 0u; j < n; ++j) {
    \\      const float v = SD_VAL(j); const uint k = sushi_draw_key(v); const bool ink = SD_INK;
    \\      if (ink && (r == 0u || (k >> up) == (tau >> up))) {
    \\        const float e = metal::precise::exp(v - m);
    \\        const uint b_ = (k >> shift) & (nb - 1u);
    \\        float bs_ = bins[b_]; float bc_ = bins_c[b_];
    \\        sushi_neumaier_add(bs_, bc_, e);
    \\        bins[b_] = bs_; bins_c[b_] = bc_;
    \\        if (r == 0u) sushi_neumaier_add(zr_s, zr_c, e);
    \\      }
    \\    }
    \\    if (r == 0u) {
    \\      sushi_neumaier_simd(zr_s, zr_c);
    \\      if (lane == 0u) { ps_z2[sg] = zr_s; ps_c[sg] = zr_c; }
    \\    }
    \\    for (uint d = 0u; d < nb; ++d) {
    \\      float bs_ = bins[d], bc_ = bins_c[d];
    \\      sushi_neumaier_simd(bs_, bc_);
    \\      if (lane == 0u) { pf[sg][d] = bs_; pfc_[sg][d] = bc_; }
    \\    }
    \\    SD_BARRIER;
    \\    if (sg == 0u) {
    \\      float t_s = 0.0f, t_c = 0.0f;
    \\      if (lane < nb) for (uint g = 0u; g < NSG; ++g) {
    \\        sushi_neumaier_add(t_s, t_c, pf[g][nb - 1u - lane]);
    \\        sushi_neumaier_add(t_s, t_c, pfc_[g][nb - 1u - lane]);
    \\      }
    \\      if (r == 0u) {
    \\        if (lane == 0u) {
    \\          float zs = 0.0f, zc = 0.0f;
    \\          for (uint g = 0u; g < NSG; ++g) {
    \\            sushi_neumaier_add(zs, zc, ps_z2[g]);
    \\            sushi_neumaier_add(zs, zc, ps_c[g]);
    \\          }
    \\          lim = metal::max(top_p, 1.17549435e-38f) * (zs + zc);
    \\        }
    \\        lim = metal::simd_shuffle(lim, 0u);
    \\      }
    \\      float exc_s = above_s, exc_c = above_c;
    \\      for (uint q = 0u; q < nb; ++q) {
    \\        const float qs = metal::simd_shuffle(t_s, q);
    \\        const float qc = metal::simd_shuffle(t_c, q);
    \\        if (q < lane) {
    \\          sushi_neumaier_add(exc_s, exc_c, qs);
    \\          sushi_neumaier_add(exc_s, exc_c, qc);
    \\        }
    \\      }
    \\      float inc_s = exc_s, inc_c = exc_c;
    \\      sushi_neumaier_add(inc_s, inc_c, t_s);
    \\      sushi_neumaier_add(inc_s, inc_c, t_c);
    \\      const uint sel = metal::min(metal::simd_min((lane < nb && (inc_s + inc_c) >= lim) ? lane : 0xFFu), nb - 1u);
    \\      above_s = metal::simd_shuffle(exc_s, sel);
    \\      above_c = metal::simd_shuffle(exc_c, sel);
    \\      if (lane == 0u) { su[0] = nb - 1u - sel; sf[0] = above_s + above_c; sf[1] = lim; }
    \\    }
    \\    SD_BARRIER;
    \\    tau |= su[0] << shift;
    \\  }
    \\  s_gt = sf[0]; pz = sf[1]; e_tau = metal::precise::exp(sushi_draw_unkey(tau) - m);
    \\  SD_BASE(base_p, ink && k == tau, true);
    \\}
    \\uint ko = 0u, po = 0u;
    \\for (uint j = 0u; j < n; ++j) {
    \\  const float v = SD_VAL(j); const uint k = sushi_draw_key(v); const bool ink = SD_INK;
    \\  const bool keep = ink && (!do_p || k > tau || (k == tau && s_gt + float(base_p + po++) * e_tau < pz)) && (!do_m || v - m >= lmp);
    \\  if (keep && v > -INFINITY) { const float s = v + sushi_draw_gumbel(i0 + j, key0, key1); if (s > best) { best = s; bi = i0 + j; } }
    \\}
    \\float fb = -INFINITY; uint fi = 0xFFFFFFFFu;
    \\SD1_ARGMAX_REDUCE(best, bi, ps_z2, p_id, NSG, fb, fi);
    \\if (tid == 0u) {
    \\  if (fi == 0xFFFFFFFFu) { SD_FALLBACK(fi, row_x); }
    \\  tok[0] = fi; route_of[0] = 2u; meta[0] = 0u;
    \\}
;

pub const SD1_P4_SOURCE =
    \\if (meta[0] != 2u) return;
    \\const uint gid = threadgroup_position_in_grid.x;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\const uint cut = meta[1];
    \\const float m = as_type<float>(meta[2]);
    \\const float inv_t = fparams[0];
    \\const float lmp = fparams[2];
    \\const bool do_m = uparams[1] != 0u;
    \\const uint key0 = keys[0], key1 = keys[1];
    \\threadgroup atomic_uint th[SD1_SUB];
    \\threadgroup atomic_uint tm[SD1_SUB];
    \\atomic_store_explicit(&th[tid], 0u, memory_order_relaxed);
    \\atomic_store_explicit(&tm[tid], 0u, memory_order_relaxed);
    \\SD_BARRIER;
    \\float s_ab = 0.0f, s_ab_c = 0.0f;
    \\float best = -INFINITY;
    \\uint bi = 0xFFFFFFFFu;
    \\const float b_scale = metal::precise::exp(float(cut) * 0.5f);
    \\const bool v4 = ((ulong(logits) & (ulong(sizeof(vec<T, 4>)) - 1u)) == 0u);
    \\SD_FOREACH_V4(logits, V, gid * SD1_TG + tid, SD1_G * SD1_TG, v4, v, id_, {
    \\  if (v > -INFINITY) {
    \\    const uint b = sd1_bin(m, v);
    \\    if (b < cut) {
    \\      sushi_neumaier_add(s_ab, s_ab_c, metal::precise::exp(v - m));
    \\      if (!do_m || v - m >= lmp) {
    \\        const float s = v + sushi_draw_gumbel(id_, key0, key1);
    \\        if (s > best || (s == best && id_ < bi)) { best = s; bi = id_; }
    \\      }
    \\    } else if (b == cut) {
    \\      const uint sb = sd1_sub(m, v, cut);
    \\      const float e = metal::precise::exp(v - m);
    \\      atomic_fetch_add_explicit(&th[sb], 1u, memory_order_relaxed);
    \\      atomic_fetch_add_explicit(&tm[sb], uint(metal::min(e * b_scale * SD1_SCALE, SD1_SCALE)), memory_order_relaxed);
    \\    }
    \\  }
    \\});
    \\sushi_neumaier_simd(s_ab, s_ab_c);
    \\const float sg_b = metal::simd_max(best);
    \\const uint sg_i = metal::simd_min(best == sg_b ? bi : 0xFFFFFFFFu);
    \\threadgroup float sf_s[8]; threadgroup float sf_sc[8]; threadgroup float sf_b[8]; threadgroup uint su_i[8];
    \\if (lane == 0u) { sf_s[sg] = s_ab; sf_sc[sg] = s_ab_c; sf_b[sg] = sg_b; su_i[sg] = sg_i; }
    \\SD_BARRIER;
    \\sub_c[gid * SD1_SUB + tid] = atomic_load_explicit(&th[tid], memory_order_relaxed);
    \\sub_f[gid * SD1_SUB + tid] = atomic_load_explicit(&tm[tid], memory_order_relaxed);
    \\if (tid == 0u) {
    \\  float tot_s = 0.0f, tot_c = 0.0f; float fb = -INFINITY; uint fi = 0xFFFFFFFFu;
    \\  for (uint g = 0u; g < 8u; ++g) {
    \\    sushi_neumaier_add(tot_s, tot_c, sf_s[g]);
    \\    sushi_neumaier_add(tot_s, tot_c, sf_sc[g]);
    \\    const uint cg = su_i[g];
    \\    if (cg != 0xFFFFFFFFu && (fi == 0xFFFFFFFFu || sf_b[g] > fb || (sf_b[g] == fb && cg < fi))) { fb = sf_b[g]; fi = cg; }
    \\  }
    \\  s_above[gid * 2u + 0u] = tot_s; s_above[gid * 2u + 1u] = tot_c; pm_a[gid] = fb; pi_a[gid] = fi;
    \\}
;

pub const SD1_P5_SOURCE =
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\const uint NSG = uint(TG) / 32u;
    \\if (meta[0] != 2u) { if (tid == 0u) tok_out[0] = tok_in[0]; return; }
    \\const uint cut = meta[1];
    \\const float m = as_type<float>(meta[2]);
    \\const float pz = as_type<float>(meta[3]);
    \\const float inv_t = fparams[0];
    \\const float lmp = fparams[2];
    \\const bool do_m = uparams[1] != 0u;
    \\const uint key0 = keys[0], key1 = keys[1];
    \\const device T* row_x = logits;
    \\const bool v4 = ((ulong(row_x) & (ulong(sizeof(vec<T, 4>)) - 1u)) == 0u);
    \\threadgroup uint sd_p[1056];
    \\threadgroup uint (*pu)[33] = (threadgroup uint (*)[33])sd_p;
    \\threadgroup float (*pf)[33] = (threadgroup float (*)[33])sd_p;
    \\threadgroup uint su[4];
    \\threadgroup float sf[3];
    \\threadgroup uint* ci2 = sd_p;
    \\threadgroup uint ck[1024];
    \\threadgroup float ce2[1024];
    \\threadgroup float ps_b[32];
    \\threadgroup uint ps_i[32];
    \\threadgroup float ps_s[32];
    \\threadgroup float ps_sc[32];
    \\uint c_sub = 0u; ulong sum_sub = 0ul;
    \\if (tid < SD1_SUB) {
    \\  for (uint g = 0u; g < SD1_G; ++g) {
    \\    c_sub += sub_c[g * SD1_SUB + tid];
    \\    sum_sub += ulong(sub_f[g * SD1_SUB + tid]);
    \\  }
    \\  const float lo_sub = float(sum_sub) * SD1_INV_SCALE;
    \\  const float inv_bs = metal::precise::exp(-float(cut) * 0.5f);
    \\  ci2[tid] = c_sub;
    \\  ce2[tid] = lo_sub * inv_bs;
    \\  ce2[SD1_SUB + tid] = (lo_sub + float(c_sub) * SD1_INV_SCALE) * inv_bs;
    \\}
    \\SD_BARRIER;
    \\if (tid == 0u) {
    \\  float ab_s = 0.0f, ab_c = 0.0f;
    \\  float fb = -INFINITY; uint fi = 0xFFFFFFFFu;
    \\  for (uint g = 0u; g < SD1_G; ++g) {
    \\    sushi_neumaier_add(ab_s, ab_c, s_above[g * 2u + 0u]);
    \\    sushi_neumaier_add(ab_s, ab_c, s_above[g * 2u + 1u]);
    \\    const uint cg = pi_a[g];
    \\    if (cg != 0xFFFFFFFFu && (fi == 0xFFFFFFFFu || pm_a[g] > fb || (pm_a[g] == fb && cg < fi))) { fb = pm_a[g]; fi = cg; }
    \\  }
    \\  const float ab = ab_s + ab_c;
    \\  const float rem_need = pz - ab;
    \\  const float pad = pz * 1e-4f;
    \\  uint sub_lo = 255u, sub_hi = 255u;
    \\  float sl_s = 0.0f, sl_c = 0.0f;
    \\  float sh_s = 0.0f, sh_c = 0.0f;
    \\  for (uint s = 0u; s < SD1_SUB; ++s) {
    \\    sushi_neumaier_add(sl_s, sl_c, ce2[s]);
    \\    sushi_neumaier_add(sh_s, sh_c, ce2[SD1_SUB + s]);
    \\    if (sub_lo == 255u && (sh_s + sh_c) + pad >= rem_need) sub_lo = s;
    \\    if (sub_hi == 255u && (sl_s + sl_c) - pad >= rem_need) { sub_hi = s; break; }
    \\  }
    \\  uint span_cnt = 0u;
    \\  if (rem_need <= 0.0f || (sh_s + sh_c) + pad < rem_need) {
    \\    // P4's `b < cut` either already reached/exceeded `pz` (pm_a/pi_a could include excluded tokens)
    \\    // or `b <= cut` failed to reach `pz`: discard P4 state and fall back to exact radix descent.
    \\    span_cnt = uint(TG) + 1u;
    \\  } else {
    \\    for (uint s = sub_lo; s <= sub_hi; ++s) span_cnt += ci2[s];
    \\  }
    \\  su[0] = sub_lo; su[1] = sub_hi; su[2] = span_cnt; su[3] = fi;
    \\  sf[0] = ab_s; sf[1] = fb; sf[2] = ab_c;
    \\}
    \\SD_BARRIER;
    \\const uint sub_lo = su[0], sub_hi = su[1], span_cnt = su[2];
    \\const float ab_s = sf[0], ab_c = sf[2];
    \\float best = sf[1]; uint bi = su[3];
    \\if (span_cnt <= uint(TG)) {
    \\  uint mine = 0u; float s_below = 0.0f, s_below_c = 0.0f;
    \\  SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
    \\    if (v > -INFINITY && sd1_bin(m, v) == cut) {
    \\      const uint sb = sd1_sub(m, v, cut);
    \\      if (sb < sub_lo) {
    \\        sushi_neumaier_add(s_below, s_below_c, metal::precise::exp(v - m));
    \\        if (!do_m || v - m >= lmp) {
    \\          const float s = v + sushi_draw_gumbel(id_, key0, key1);
    \\          if (s > best || (s == best && id_ < bi)) { best = s; bi = id_; }
    \\        }
    \\      } else if (sb <= sub_hi) ++mine;
    \\    }
    \\  });
    \\  sushi_neumaier_simd(s_below, s_below_c);
    \\  const uint pre = metal::simd_prefix_exclusive_sum(mine);
    \\  const uint tot = metal::simd_sum(mine);
    \\  if (lane == 0u) { ps_s[sg] = s_below; ps_sc[sg] = s_below_c; pu[sg][32] = tot; }
    \\  SD_BARRIER;
    \\  uint at = pre; for (uint g = 0u; g < sg; ++g) at += pu[g][32];
    \\  float s_bel_s = ab_s, s_bel_c = ab_c;
    \\  for (uint g = 0u; g < NSG; ++g) {
    \\    sushi_neumaier_add(s_bel_s, s_bel_c, ps_s[g]);
    \\    sushi_neumaier_add(s_bel_s, s_bel_c, ps_sc[g]);
    \\  }
    \\  SD_BARRIER;
    \\  SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
    \\    if (v > -INFINITY && sd1_bin(m, v) == cut) {
    \\      const uint sb = sd1_sub(m, v, cut);
    \\      if (sb >= sub_lo && sb <= sub_hi) {
    \\        ci2[at] = id_; ck[at] = sushi_draw_key(v); ce2[at] = metal::precise::exp(v - m); ++at;
    \\      }
    \\    }
    \\  });
    \\  SD_BARRIER;
    \\  const bool have = tid < span_cnt;
    \\  const uint it = have ? ci2[tid] : 0u;
    \\  const uint kt = have ? ck[tid] : 0u;
    \\  uint tie_before = 0u;
    \\  float s_gt = 0.0f, s_gt_c = 0.0f;
    \\  if (have) for (uint q = 0u; q < span_cnt; ++q) {
    \\    const uint kq = ck[q];
    \\    if (kq > kt) {
    \\      sushi_neumaier_add(s_gt, s_gt_c, ce2[q]);
    \\    } else if (kq == kt && ci2[q] < it) {
    \\      ++tie_before;
    \\    }
    \\  }
    \\  float pre_s = s_bel_s, pre_c = s_bel_c;
    \\  sushi_neumaier_add(pre_s, pre_c, s_gt);
    \\  sushi_neumaier_add(pre_s, pre_c, s_gt_c);
    \\  const float above = have ? ((pre_s + pre_c) + float(tie_before) * ce2[tid]) : 0.0f;
    \\  if (have && above < pz && (!do_m || sushi_draw_unkey(kt) - m >= lmp)) {
    \\    const float s = sushi_draw_unkey(kt) + sushi_draw_gumbel(it, key0, key1);
    \\    if (s > best || (s == best && it < bi)) { best = s; bi = it; }
    \\  }
    \\  float fb = -INFINITY; uint fi = 0xFFFFFFFFu;
    \\  SD1_ARGMAX_REDUCE(best, bi, ps_b, ps_i, NSG, fb, fi);
    \\  if (tid == 0u) {
    \\    if (fi == 0xFFFFFFFFu) { SD_FALLBACK(fi, row_x); }
    \\    tok_out[0] = fi;
    \\  }
    \\  return;
    \\}
    \\// More than TG items across sub_lo..sub_hi: exact coalesced tau radix fallback.
    \\float fb = -INFINITY; uint fi = 0xFFFFFFFFu;
    \\SD1_NUCLEUS_DESCENT(row_x, ps_b, ps_i, fb, fi);
    \\if (tid == 0u) {
    \\  if (fi == 0xFFFFFFFFu) { SD_FALLBACK(fi, row_x); }
    \\  tok_out[0] = fi;
    \\}
;

pub const REJ_PAR_HEADER = SD1_HEADER ++ "\n" ++
    \\#define REJ_G 16u
    \\#define REJ_TG 256u
    \\#define REJ_NB 64u
    \\#define REJ_SUB 256u
    \\#define REJ_SCALE 16384.0f
    \\#define REJ_INV_SCALE (1.0f / 16384.0f)
    \\#define REJ_CE2 1024u
    \\static_assert(2u * REJ_SUB <= REJ_CE2, "ce2 must hold 2 * REJ_SUB");
    \\static_assert(32u * 32u <= REJ_CE2, "ce2 must hold 32x32 pfc_");
    \\static inline uint rej_side_row(uint sid, uint total_rows) { return (sid < total_rows) ? sid : (sid - total_rows); }
    \\static inline bool rej_is_v4(uint r, uint v, ulong addr, ulong sz4) { return ((size_t(r) * v) & 3u) == 0u && ((addr & (sz4 - 1u)) == 0u); }
    \\#define REJ_SIDE_PTR(vp_, dp_, sid_, rows_) (((sid_) < (rows_)) ? ((vp_) + size_t(sid_) * V) : ((dp_) + size_t((sid_) - (rows_)) * V))
    \\#define REJ_NEUMAIER_DESCENT(row_x_, ps_z_, ps_zc_, m_, pz_, do_m_, lmp_, f_inv_z_, f_lk_, f_li_) do { \
    \\  threadgroup float (*pfc_)[32] = (threadgroup float (*)[32])ce2; \
    \\  uint tau_ = 0u; \
    \\  float above_s_ = 0.0f, above_c_ = 0.0f; \
    \\  for (uint r_ = 0u; r_ < 7u; ++r_) { \
    \\    const uint shift_ = SD_SHIFT(r_), nb_ = SD_BINS(r_), up_ = SD_UP(r_); \
    \\    sushi_draw_masses bins_ = {}; \
    \\    sushi_draw_masses bins_c_ = {}; \
    \\    SD_FOREACH_V4((row_x_), V, tid, uint(TG), v4, v, id_, { \
    \\      const uint k_ = sushi_draw_key(v); \
    \\      if (v > -INFINITY && (r_ == 0u || (k_ >> up_) == (tau_ >> up_))) { \
    \\        const float e_ = metal::precise::exp(v - (m_)); \
    \\        const uint b_ = (k_ >> shift_) & (nb_ - 1u); \
    \\        float bs_ = bins_[b_]; float bc_ = bins_c_[b_]; \
    \\        sushi_neumaier_add(bs_, bc_, e_); \
    \\        bins_[b_] = bs_; bins_c_[b_] = bc_; \
    \\      } \
    \\    }); \
    \\    for (uint d_ = 0u; d_ < nb_; ++d_) { \
    \\      float bs_ = bins_[d_], bc_ = bins_c_[d_]; \
    \\      sushi_neumaier_simd(bs_, bc_); \
    \\      if (lane == 0u) { pf[sg][d_] = bs_; pfc_[sg][d_] = bc_; } \
    \\    } \
    \\    SD_BARRIER; \
    \\    if (sg == 0u) { \
    \\      float t_s_ = 0.0f, t_c_ = 0.0f; \
    \\      if (lane < nb_) for (uint g_ = 0u; g_ < NSG; ++g_) { \
    \\        sushi_neumaier_add(t_s_, t_c_, pf[g_][nb_ - 1u - lane]); \
    \\        sushi_neumaier_add(t_s_, t_c_, pfc_[g_][nb_ - 1u - lane]); \
    \\      } \
    \\      float exc_s_ = above_s_, exc_c_ = above_c_; \
    \\      for (uint q_ = 0u; q_ < nb_; ++q_) { \
    \\        const float qs_ = metal::simd_shuffle(t_s_, q_); \
    \\        const float qc_ = metal::simd_shuffle(t_c_, q_); \
    \\        if (q_ < lane) { sushi_neumaier_add(exc_s_, exc_c_, qs_); sushi_neumaier_add(exc_s_, exc_c_, qc_); } \
    \\      } \
    \\      float inc_s_ = exc_s_, inc_c_ = exc_c_; \
    \\      sushi_neumaier_add(inc_s_, inc_c_, t_s_); sushi_neumaier_add(inc_s_, inc_c_, t_c_); \
    \\      const uint sel_ = metal::min(metal::simd_min((lane < nb_ && (inc_s_ + inc_c_) >= (pz_)) ? lane : 0xFFu), nb_ - 1u); \
    \\      above_s_ = metal::simd_shuffle(exc_s_, sel_); above_c_ = metal::simd_shuffle(exc_c_, sel_); \
    \\      if (lane == 0u) { su[0] = nb_ - 1u - sel_; sf[0] = above_s_ + above_c_; } \
    \\    } \
    \\    SD_BARRIER; \
    \\    tau_ |= su[0] << shift_; \
    \\  } \
    \\  const float s_gt_ = sf[0]; \
    \\  const float e_tau_ = metal::precise::exp(sushi_draw_unkey(tau_) - (m_)); \
    \\  const uint STRIPE_ = (uint(V) + uint(TG) - 1u) / uint(TG); \
    \\  const uint i0_ = tid * STRIPE_; \
    \\  const uint n_ = i0_ < uint(V) ? metal::min(STRIPE_, uint(V) - i0_) : 0u; \
    \\  const device T* x = (row_x_) + i0_; \
    \\  uint base_p_ = 0u; \
    \\  { uint c_ = 0u; for (uint j_ = 0u; j_ < n_; ++j_) { const uint k_ = sushi_draw_key(SD_VAL(j_)); c_ += (k_ == tau_) ? 1u : 0u; } \
    \\    const uint pre_ = metal::simd_prefix_exclusive_sum(c_); const uint tot_ = metal::simd_sum(c_); if (lane == 0u) pu[sg][32] = tot_; SD_BARRIER; \
    \\    uint b_ = pre_; for (uint g_ = 0u; g_ < sg; ++g_) b_ += pu[g_][32]; base_p_ = b_; SD_BARRIER; } \
    \\  uint po_ = 0u; \
    \\  float lz_s_ = 0.0f, lz_c_ = 0.0f; \
    \\  uint lk_ = 0xFFFFFFFFu; uint li_ = 0u; \
    \\  for (uint j_ = 0u; j_ < n_; ++j_) { \
    \\    const float v = SD_VAL(j_); const uint k_ = sushi_draw_key(v); \
    \\    const bool keep_ = (k_ > tau_ || (k_ == tau_ && s_gt_ + float(base_p_ + po_++) * e_tau_ < (pz_))) && (!(do_m_) || v - (m_) >= (lmp_)); \
    \\    if (keep_ && v > -INFINITY) { \
    \\      sushi_neumaier_add(lz_s_, lz_c_, metal::precise::exp(v - (m_))); \
    \\      const uint id_ = i0_ + j_; \
    \\      if (k_ < lk_ || (k_ == lk_ && id_ > li_)) { lk_ = k_; li_ = id_; } \
    \\    } \
    \\  } \
    \\  sushi_neumaier_simd(lz_s_, lz_c_); \
    \\  const uint sk_ = metal::simd_min(lk_); \
    \\  const uint si_ = metal::simd_max(lk_ == sk_ ? li_ : 0u); \
    \\  if (lane == 0u) { (ps_z_)[sg] = lz_s_; (ps_zc_)[sg] = lz_c_; pu[sg][32] = sk_; pi[sg] = si_; } \
    \\  SD_BARRIER; \
    \\  float zs_ = 0.0f, zc_ = 0.0f; uint bk_ = 0xFFFFFFFFu; uint bi_l_ = 0u; \
    \\  for (uint g_ = 0u; g_ < NSG; ++g_) { \
    \\    sushi_neumaier_add(zs_, zc_, (ps_z_)[g_]); sushi_neumaier_add(zs_, zc_, (ps_zc_)[g_]); \
    \\    const uint gk_ = pu[g_][32]; const uint gi_ = pi[g_]; \
    \\    if (gk_ < bk_ || (gk_ == bk_ && gi_ > bi_l_)) { bk_ = gk_; bi_l_ = gi_; } \
    \\  } \
    \\  SD_BARRIER; \
    \\  const float z_tot_ = zs_ + zc_; \
    \\  (f_inv_z_) = (z_tot_ > 0.0f) ? (1.0f / z_tot_) : 0.0f; \
    \\  (f_lk_) = bk_; (f_li_) = bi_l_; \
    \\} while (false)
;

pub const REJ_P1_SOURCE =
    \\const uint gid = threadgroup_position_in_grid.x;
    \\const uint sid = threadgroup_position_in_grid.y;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\const uint total_rows = uparams[3];
    \\const float inv_t = fparams[0];
    \\const device T* row_x = REJ_SIDE_PTR(v_logits, d_logits, sid, total_rows);
    \\const bool v4 = rej_is_v4(rej_side_row(sid, total_rows), uint(V), ulong(row_x), ulong(sizeof(vec<T, 4>)));
    \\float mx = -INFINITY;
    \\SD_FOREACH_V4(row_x, V, gid * REJ_TG + tid, REJ_G * REJ_TG, v4, v, id_, { mx = metal::max(mx, v); });
    \\mx = metal::simd_max(mx);
    \\threadgroup float sm[8];
    \\if (lane == 0u) sm[sg] = mx;
    \\SD_BARRIER;
    \\if (tid == 0u) {
    \\  float fb = sm[0];
    \\  for (uint g = 1u; g < 8u; ++g) fb = metal::max(fb, sm[g]);
    \\  pm[sid * REJ_G + gid] = fb;
    \\}
;

pub const REJ_P2_SOURCE =
    \\const uint gid = threadgroup_position_in_grid.x;
    \\const uint sid = threadgroup_position_in_grid.y;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\const float inv_t = fparams[0];
    \\const float top_p = fparams[1];
    \\const uint top_k = uparams[0];
    \\const bool do_m = uparams[1] != 0u;
    \\const uint total_rows = uparams[3];
    \\const bool do_k = top_k > 0u && top_k < uint(V);
    \\const bool do_p = top_p < 1.0f;
    \\if (!do_k && !do_p && do_m) return;
    \\float m = -INFINITY;
    \\for (uint g = 0u; g < REJ_G; ++g) m = metal::max(m, pm[sid * REJ_G + g]);
    \\if (!(m > -INFINITY)) return;
    \\const device T* row_x = REJ_SIDE_PTR(v_logits, d_logits, sid, total_rows);
    \\const bool v4 = rej_is_v4(rej_side_row(sid, total_rows), uint(V), ulong(row_x), ulong(sizeof(vec<T, 4>)));
    \\const bool want_h = do_k || do_p;
    \\const bool want_m = !do_k && do_p;
    \\const bool want_z = !do_k;
    \\threadgroup atomic_uint th[REJ_NB];
    \\threadgroup atomic_uint tm[REJ_NB];
    \\if (want_h && tid < REJ_NB) {
    \\  atomic_store_explicit(&th[tid], 0u, memory_order_relaxed);
    \\  if (want_m) atomic_store_explicit(&tm[tid], 0u, memory_order_relaxed);
    \\}
    \\if (want_h) SD_BARRIER;
    \\float zs = 0.0f, zc = 0.0f;
    \\SD_FOREACH_V4(row_x, V, gid * REJ_TG + tid, REJ_G * REJ_TG, v4, v, id_, {
    \\  if (v > -INFINITY) {
    \\    const uint b = sd1_bin(m, v);
    \\    if (want_h) atomic_fetch_add_explicit(&th[b], 1u, memory_order_relaxed);
    \\    if (want_z) {
    \\      const float e = metal::precise::exp(v - m);
    \\      sushi_neumaier_add(zs, zc, e);
    \\      if (want_m) {
    \\        const float bs = (b < 63u) ? metal::precise::exp(float(b) * 0.5f) : 1.0f;
    \\        atomic_fetch_add_explicit(&tm[b], uint(metal::min(e * bs * REJ_SCALE, REJ_SCALE)), memory_order_relaxed);
    \\      }
    \\    }
    \\  }
    \\});
    \\if (want_z) {
    \\  sushi_neumaier_simd(zs, zc);
    \\  if (lane == 0u) {
    \\    gz[(sid * REJ_G + gid) * 16u + sg * 2u + 0u] = zs;
    \\    gz[(sid * REJ_G + gid) * 16u + sg * 2u + 1u] = zc;
    \\  }
    \\}
    \\if (want_h) {
    \\  SD_BARRIER;
    \\  if (tid < REJ_NB) {
    \\    gh[(sid * REJ_G + gid) * REJ_NB + tid] = atomic_load_explicit(&th[tid], memory_order_relaxed);
    \\    if (want_m) gm[(sid * REJ_G + gid) * REJ_NB + tid] = atomic_load_explicit(&tm[tid], memory_order_relaxed);
    \\  }
    \\}
;

pub const REJ_P3_SOURCE =
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\const uint sid = threadgroup_position_in_grid.y;
    \\const uint NSG = uint(TG) / 32u;
    \\const float inv_t = fparams[0];
    \\const float top_p = fparams[1];
    \\const float lmp = fparams[2];
    \\const uint top_k = uparams[0];
    \\const bool do_m = uparams[1] != 0u;
    \\const uint total_rows = uparams[3];
    \\const bool do_k = top_k > 0u && top_k < uint(V);
    \\const bool do_p = top_p < 1.0f;
    \\const device T* row_x = REJ_SIDE_PTR(v_logits, d_logits, sid, total_rows);
    \\const bool v4 = rej_is_v4(rej_side_row(sid, total_rows), uint(V), ulong(row_x), ulong(sizeof(vec<T, 4>)));
    \\threadgroup uint sd_p[1056];
    \\threadgroup uint (*pu)[33] = (threadgroup uint (*)[33])sd_p;
    \\threadgroup float (*pf)[33] = (threadgroup float (*)[33])sd_p;
    \\threadgroup uint su[3];
    \\threadgroup float sf[2];
    \\threadgroup float psf[64];
    \\threadgroup uint* pi = (threadgroup uint*)psf;
    \\threadgroup float* ps_z = psf + 32u;
    \\threadgroup float ps_zc[32];
    \\threadgroup float ps_z2[32];
    \\threadgroup float ps_z2c[32];
    \\threadgroup uint* ci2 = sd_p;
    \\threadgroup uint ck[SD_CACHE];
    \\threadgroup float ce2[REJ_CE2];
    \\
    \\float m = -INFINITY;
    \\for (uint g = 0u; g < REJ_G; ++g) m = metal::max(m, pm[sid * REJ_G + g]);
    \\if (!(m > -INFINITY)) {
    \\  if (tid == 0u) {
    \\    uint fb_id = 0u;
    \\    SD_FALLBACK(fb_id, row_x);
    \\    stats[sid * 4u + 0u] = as_type<uint>(-INFINITY);
    \\    stats[sid * 4u + 1u] = 0u;
    \\    stats[sid * 4u + 2u] = 0u;
    \\    stats[sid * 4u + 3u] = fb_id;
    \\    sub_meta[sid * 4u + 0u] = 0u;
    \\  }
    \\  return;
    \\}
    \\if (!do_k && !do_p && !do_m) {
    \\  if (tid == 0u) {
    \\    float zs = 0.0f, zc = 0.0f;
    \\    for (uint i = 0u; i < REJ_G * 8u; ++i) {
    \\      sushi_neumaier_add(zs, zc, gz[sid * REJ_G * 16u + i * 2u + 0u]);
    \\      sushi_neumaier_add(zs, zc, gz[sid * REJ_G * 16u + i * 2u + 1u]);
    \\    }
    \\    const float z_tot = zs + zc;
    \\    stats[sid * 4u + 0u] = as_type<uint>(m);
    \\    stats[sid * 4u + 1u] = as_type<uint>((z_tot > 0.0f) ? (1.0f / z_tot) : 0.0f);
    \\    stats[sid * 4u + 2u] = 0u;
    \\    stats[sid * 4u + 3u] = 0xFFFFFFFFu;
    \\    sub_meta[sid * 4u + 0u] = 0u;
    \\  }
    \\  return;
    \\}
    \\uint cut = 63u, total = 0u;
    \\float pz = 0.0f;
    \\bool go_sub = false;
    \\if (do_k || do_p) {
    \\  threadgroup uint h_cnt[REJ_NB];
    \\  threadgroup float h_lo[REJ_NB], h_hi[REJ_NB];
    \\  if (tid < REJ_NB) {
    \\    uint c = 0u; ulong sm = 0ul;
    \\    for (uint g = 0u; g < REJ_G; ++g) {
    \\      c += gh[(sid * REJ_G + g) * REJ_NB + tid];
    \\      if (!do_k && do_p) sm += ulong(gm[(sid * REJ_G + g) * REJ_NB + tid]);
    \\    }
    \\    h_cnt[tid] = c;
    \\    if (!do_k && do_p) {
    \\      const float inv_bs = (tid < 63u) ? metal::precise::exp(-float(tid) * 0.5f) : 1.0f;
    \\      const float lm = float(sm) * REJ_INV_SCALE;
    \\      h_lo[tid] = lm * inv_bs;
    \\      h_hi[tid] = (lm + float(c) * REJ_INV_SCALE) * inv_bs;
    \\    }
    \\  }
    \\  SD_BARRIER;
    \\  if (tid == 0u) {
    \\    uint c_cut = 63u, c_tot = 0u, sub_flag = 0u;
    \\    float c_pz = 0.0f;
    \\    if (do_k) {
    \\      uint cc = 0u;
    \\      for (uint b = 0u; b < REJ_NB; ++b) {
    \\        cc += h_cnt[b];
    \\        if (cc >= top_k) { c_cut = b; c_tot = cc; break; }
    \\      }
    \\    } else {
    \\      float zs = 0.0f, zc = 0.0f;
    \\      for (uint i = 0u; i < REJ_G * 8u; ++i) {
    \\        sushi_neumaier_add(zs, zc, gz[sid * REJ_G * 16u + i * 2u + 0u]);
    \\        sushi_neumaier_add(zs, zc, gz[sid * REJ_G * 16u + i * 2u + 1u]);
    \\      }
    \\      const float z_full = zs + zc;
    \\      c_pz = metal::max(top_p, 1.17549435e-38f) * z_full;
    \\      const float pad = c_pz * 1e-4f;
    \\      float sl_s = 0.0f, sl_c = 0.0f, sh_s = 0.0f, sh_c = 0.0f;
    \\      uint cut_lo = 63u, cut_hi = 63u, cc = 0u;
    \\      for (uint b = 0u; b < REJ_NB; ++b) {
    \\        cc += h_cnt[b];
    \\        sushi_neumaier_add(sl_s, sl_c, h_lo[b]);
    \\        sushi_neumaier_add(sh_s, sh_c, h_hi[b]);
    \\        if (cut_lo == 63u && (sh_s + sh_c) + pad >= c_pz) { cut_lo = b; c_tot = cc; }
    \\        if (cut_hi == 63u && (sl_s + sl_c) - pad >= c_pz) { cut_hi = b; break; }
    \\      }
    \\      c_cut = (cut_lo == cut_hi) ? cut_lo : 63u;
    \\      if (!do_m && c_cut < 63u && c_tot > SD_CAP) sub_flag = 2u;
    \\    }
    \\    su[0] = c_cut; su[1] = c_tot; su[2] = sub_flag; sf[0] = c_pz;
    \\  }
    \\  SD_BARRIER;
    \\  cut = su[0]; total = su[1]; go_sub = su[2] == 2u; pz = sf[0];
    \\  if (go_sub) {
    \\    if (tid == 0u) {
    \\      sub_meta[sid * 4u + 0u] = 2u;
    \\      sub_meta[sid * 4u + 1u] = cut;
    \\      sub_meta[sid * 4u + 2u] = as_type<uint>(m);
    \\      sub_meta[sid * 4u + 3u] = as_type<uint>(pz);
    \\    }
    \\    return;
    \\  }
    \\  if (cut < 63u && total > 0u && total <= SD_CAP) {
    \\    uint mine = 0u;
    \\    SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
    \\      if (v > -INFINITY && sd1_bin(m, v) <= cut) mine += 1u;
    \\    });
    \\    const uint pre = metal::simd_prefix_exclusive_sum(mine);
    \\    const uint tot = metal::simd_sum(mine);
    \\    if (lane == 0u) pu[sg][32] = tot;
    \\    SD_BARRIER;
    \\    uint at = pre;
    \\    for (uint g = 0u; g < sg; ++g) at += pu[g][32];
    \\    SD_BARRIER;
    \\    float rest_s = 0.0f, rest_c = 0.0f;
    \\    SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
    \\      if (v > -INFINITY) {
    \\        if (sd1_bin(m, v) <= cut) { SD_APPEND(id_); }
    \\        else if (!do_k && do_p) sushi_neumaier_add(rest_s, rest_c, metal::precise::exp(v - m));
    \\      }
    \\    });
    \\    sushi_neumaier_simd(rest_s, rest_c);
    \\    if (lane == 0u) { ps_z[sg] = rest_s; ps_zc[sg] = rest_c; }
    \\    SD_BARRIER;
    \\    const uint t = tid;
    \\    const bool have = t < total;
    \\    const uint it = have ? ci2[t] : 0u;
    \\    const uint kt = have ? SD_KEY(t, it) : 0u;
    \\    uint rank = 0u, tie_before = 0u;
    \\    float gt_s = 0.0f, gt_c = 0.0f;
    \\    if (have) for (uint q = 0u; q < total; ++q) {
    \\      const uint kq = SD_KEY(q, ci2[q]);
    \\      if (kq > kt) { rank += 1u; if (do_p) sushi_neumaier_add(gt_s, gt_c, SD_MASS(q, ci2[q])); }
    \\      else if (kq == kt && ci2[q] < it) { rank += 1u; tie_before += 1u; }
    \\    }
    \\    const float above = (have && do_p) ? ((gt_s + gt_c) + float(tie_before) * SD_MASS(t, it)) : 0.0f;
    \\    const bool ink = have && (!do_k || rank < top_k);
    \\    float zs = 0.0f;
    \\    if (do_p) {
    \\      float ss = ink ? SD_MASS(t, it) : 0.0f, sc = 0.0f;
    \\      sushi_neumaier_simd(ss, sc);
    \\      if (lane == 0u) { ps_z2[sg] = ss; ps_z2c[sg] = sc; }
    \\      SD_BARRIER;
    \\      float z_sum = 0.0f, z_comp = 0.0f;
    \\      for (uint g = 0u; g < NSG; ++g) {
    \\        sushi_neumaier_add(z_sum, z_comp, ps_z2[g]);
    \\        sushi_neumaier_add(z_sum, z_comp, ps_z2c[g]);
    \\      }
    \\      if (!do_k) for (uint g = 0u; g < NSG; ++g) {
    \\        sushi_neumaier_add(z_sum, z_comp, ps_z[g]);
    \\        sushi_neumaier_add(z_sum, z_comp, ps_zc[g]);
    \\      }
    \\      zs = z_sum + z_comp;
    \\    }
    \\    SD_BARRIER;
    \\    const bool keep = ink && (!do_p || above < metal::max(top_p, 1.17549435e-38f) * zs) && (!do_m || sushi_draw_unkey(kt) - m >= lmp);
    \\    const float kz = metal::simd_sum(keep ? SD_MASS(t, it) : 0.0f);
    \\    const uint mr1 = metal::simd_max(keep ? (rank + 1u) : 0u);
    \\    if (lane == 0u) { pf[sg][32] = kz; pi[sg] = mr1; }
    \\    SD_BARRIER;
    \\    float z_tot = 0.0f; uint max_r1 = 0u;
    \\    for (uint g = 0u; g < NSG; ++g) { z_tot += pf[g][32]; max_r1 = metal::max(max_r1, pi[g]); }
    \\    if (tid == 0u) { su[0] = 0xFFFFFFFFu; su[1] = 0u; }
    \\    SD_BARRIER;
    \\    if (keep && (rank + 1u) == max_r1) { su[0] = kt; su[1] = it; }
    \\    SD_BARRIER;
    \\    if (tid == 0u) {
    \\      stats[sid * 4u + 0u] = as_type<uint>(m);
    \\      stats[sid * 4u + 1u] = as_type<uint>((z_tot > 0.0f) ? (1.0f / z_tot) : 0.0f);
    \\      stats[sid * 4u + 2u] = su[0];
    \\      stats[sid * 4u + 3u] = su[1];
    \\      sub_meta[sid * 4u + 0u] = 0u;
    \\    }
    \\    return;
    \\  }
    \\}
    \\// Fallback: exact coalesced radix descent (all S sides still run in parallel).
    \\const uint STRIPE = (uint(V) + uint(TG) - 1u) / uint(TG);
    \\const uint i0 = tid * STRIPE;
    \\const uint n = i0 < uint(V) ? metal::min(STRIPE, uint(V) - i0) : 0u;
    \\const device T* x = row_x + i0;
    \\uint kth = 0u, tk = 0u, base_k = 0u;
    \\if (do_k) {
    \\  uint above = 0u;
    \\  for (uint r = 0u; r < 7u; ++r) {
    \\    const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r);
    \\    sushi_draw_counts bins = {};
    \\    SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
    \\      const uint k = sushi_draw_key(v);
    \\      if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u;
    \\    });
    \\    for (uint d = 0u; d < nb; ++d) { const uint c = metal::simd_sum(bins[d]); if (lane == 0u) pu[sg][d] = c; }
    \\    SD_BARRIER;
    \\    if (sg == 0u) {
    \\      uint t = 0u;
    \\      if (lane < nb) for (uint g = 0u; g < NSG; ++g) t += pu[g][nb - 1u - lane];
    \\      const uint exc = above + metal::simd_prefix_exclusive_sum(t);
    \\      const uint sel = metal::min(metal::simd_min((lane < nb && exc + t >= top_k) ? lane : 0xFFu), nb - 1u);
    \\      above = metal::simd_sum(lane == sel ? exc : 0u);
    \\      const uint eq = metal::simd_sum(lane == sel ? t : 0u);
    \\      if (lane == 0u) { su[0] = nb - 1u - sel; su[1] = above; su[2] = eq; }
    \\    }
    \\    SD_BARRIER;
    \\    kth |= su[0] << shift;
    \\  }
    \\  tk = top_k - su[1];
    \\  if (tk < su[2]) SD_BASE(base_k, k == kth, false);
    \\}
    \\if (!do_k && do_p) {
    \\  float f_inv_z = 0.0f; uint f_lk = 0u, f_li = 0u;
    \\  REJ_NEUMAIER_DESCENT(row_x, ps_z, ps_zc, m, pz, do_m, lmp, f_inv_z, f_lk, f_li);
    \\  if (tid == 0u) {
    \\    stats[sid * 4u + 0u] = as_type<uint>(m);
    \\    stats[sid * 4u + 1u] = as_type<uint>(f_inv_z);
    \\    stats[sid * 4u + 2u] = f_lk;
    \\    stats[sid * 4u + 3u] = f_li;
    \\    sub_meta[sid * 4u + 0u] = 0u;
    \\  }
    \\  return;
    \\}
    \\uint tau = 0u, base_p = 0u;
    \\float s_gt = 0.0f, e_tau = 0.0f, pz_k = 0.0f;
    \\if (do_p) {
    \\  threadgroup float (*pfc_)[32] = (threadgroup float (*)[32])ce2;
    \\  float above_s = 0.0f, above_c = 0.0f, lim = 0.0f;
    \\  for (uint r = 0u; r < 7u; ++r) {
    \\    const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r);
    \\    sushi_draw_masses bins = {}; sushi_draw_masses bins_c = {};
    \\    float zr_s = 0.0f, zr_c = 0.0f;
    \\    uint ko = 0u;
    \\    for (uint j = 0u; j < n; ++j) {
    \\      const float v = SD_VAL(j); const uint k = sushi_draw_key(v); const bool ink = SD_INK;
    \\      if (ink && v > -INFINITY && (r == 0u || (k >> up) == (tau >> up))) {
    \\        const float e = metal::precise::exp(v - m);
    \\        const uint b_ = (k >> shift) & (nb - 1u);
    \\        float bs_ = bins[b_]; float bc_ = bins_c[b_];
    \\        sushi_neumaier_add(bs_, bc_, e);
    \\        bins[b_] = bs_; bins_c[b_] = bc_;
    \\        if (r == 0u) sushi_neumaier_add(zr_s, zr_c, e);
    \\      }
    \\    }
    \\    if (r == 0u) {
    \\      sushi_neumaier_simd(zr_s, zr_c);
    \\      if (lane == 0u) { ps_z[sg] = zr_s; ps_zc[sg] = zr_c; }
    \\    }
    \\    for (uint d = 0u; d < nb; ++d) {
    \\      float bs_ = bins[d], bc_ = bins_c[d];
    \\      sushi_neumaier_simd(bs_, bc_);
    \\      if (lane == 0u) { pf[sg][d] = bs_; pfc_[sg][d] = bc_; }
    \\    }
    \\    SD_BARRIER;
    \\    if (sg == 0u) {
    \\      float t_s = 0.0f, t_c = 0.0f;
    \\      if (lane < nb) for (uint g = 0u; g < NSG; ++g) {
    \\        sushi_neumaier_add(t_s, t_c, pf[g][nb - 1u - lane]);
    \\        sushi_neumaier_add(t_s, t_c, pfc_[g][nb - 1u - lane]);
    \\      }
    \\      if (r == 0u) {
    \\        if (lane == 0u) {
    \\          float zs = 0.0f, zc = 0.0f;
    \\          for (uint g = 0u; g < NSG; ++g) { sushi_neumaier_add(zs, zc, ps_z[g]); sushi_neumaier_add(zs, zc, ps_zc[g]); }
    \\          lim = metal::max(top_p, 1.17549435e-38f) * (zs + zc);
    \\        }
    \\        lim = metal::simd_shuffle(lim, 0u);
    \\      }
    \\      float exc_s = above_s, exc_c = above_c;
    \\      for (uint q = 0u; q < nb; ++q) {
    \\        const float qs = metal::simd_shuffle(t_s, q);
    \\        const float qc = metal::simd_shuffle(t_c, q);
    \\        if (q < lane) { sushi_neumaier_add(exc_s, exc_c, qs); sushi_neumaier_add(exc_s, exc_c, qc); }
    \\      }
    \\      float inc_s = exc_s, inc_c = exc_c;
    \\      sushi_neumaier_add(inc_s, inc_c, t_s); sushi_neumaier_add(inc_s, inc_c, t_c);
    \\      const uint sel = metal::min(metal::simd_min((lane < nb && (inc_s + inc_c) >= lim) ? lane : 0xFFu), nb - 1u);
    \\      above_s = metal::simd_shuffle(exc_s, sel); above_c = metal::simd_shuffle(exc_c, sel);
    \\      if (lane == 0u) { su[0] = nb - 1u - sel; sf[0] = above_s + above_c; sf[1] = lim; }
    \\    }
    \\    SD_BARRIER;
    \\    tau |= su[0] << shift;
    \\  }
    \\  s_gt = sf[0]; pz_k = sf[1]; e_tau = metal::precise::exp(sushi_draw_unkey(tau) - m);
    \\  SD_BASE(base_p, ink && k == tau, true);
    \\}
    \\uint ko = 0u, po = 0u;
    \\float lz_s = 0.0f, lz_c = 0.0f;
    \\uint lk = 0xFFFFFFFFu, li = 0u;
    \\for (uint j = 0u; j < n; ++j) {
    \\  const float v = SD_VAL(j); const uint k = sushi_draw_key(v); const bool ink = SD_INK;
    \\  const bool keep = ink && (!do_p || k > tau || (k == tau && s_gt + float(base_p + po++) * e_tau < pz_k)) && (!do_m || v - m >= lmp);
    \\  if (keep && v > -INFINITY) {
    \\    sushi_neumaier_add(lz_s, lz_c, metal::precise::exp(v - m));
    \\    const uint id = i0 + j;
    \\    if (k < lk || (k == lk && id > li)) { lk = k; li = id; }
    \\  }
    \\}
    \\sushi_neumaier_simd(lz_s, lz_c);
    \\const uint sk = metal::simd_min(lk);
    \\const uint si = metal::simd_max(lk == sk ? li : 0u);
    \\if (lane == 0u) { ps_z[sg] = lz_s; ps_zc[sg] = lz_c; pu[sg][32] = sk; pi[sg] = si; }
    \\SD_BARRIER;
    \\if (tid == 0u) {
    \\  float zs = 0.0f, zc = 0.0f; uint bk = 0xFFFFFFFFu; uint bi_l = 0u;
    \\  for (uint g = 0u; g < NSG; ++g) {
    \\    sushi_neumaier_add(zs, zc, ps_z[g]); sushi_neumaier_add(zs, zc, ps_zc[g]);
    \\    const uint gk = pu[g][32]; const uint gi = pi[g];
    \\    if (gk < bk || (gk == bk && gi > bi_l)) { bk = gk; bi_l = gi; }
    \\  }
    \\  const float z_tot = zs + zc;
    \\  stats[sid * 4u + 0u] = as_type<uint>(m);
    \\  stats[sid * 4u + 1u] = as_type<uint>((z_tot > 0.0f) ? (1.0f / z_tot) : 0.0f);
    \\  stats[sid * 4u + 2u] = bk;
    \\  stats[sid * 4u + 3u] = bi_l;
    \\  sub_meta[sid * 4u + 0u] = 0u;
    \\}
;

pub const REJ_P4_SOURCE =
    \\const uint sid = threadgroup_position_in_grid.y;
    \\if (sub_meta[sid * 4u + 0u] != 2u) return;
    \\const uint gid = threadgroup_position_in_grid.x;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\const uint cut = sub_meta[sid * 4u + 1u];
    \\const float m = as_type<float>(sub_meta[sid * 4u + 2u]);
    \\const float inv_t = fparams[0];
    \\const uint total_rows = uparams[3];
    \\const device T* row_x = REJ_SIDE_PTR(v_logits, d_logits, sid, total_rows);
    \\const bool v4 = rej_is_v4(rej_side_row(sid, total_rows), uint(V), ulong(row_x), ulong(sizeof(vec<T, 4>)));
    \\threadgroup atomic_uint th[REJ_SUB];
    \\threadgroup atomic_uint tm[REJ_SUB];
    \\atomic_store_explicit(&th[tid], 0u, memory_order_relaxed);
    \\atomic_store_explicit(&tm[tid], 0u, memory_order_relaxed);
    \\SD_BARRIER;
    \\float s_ab = 0.0f, s_ab_c = 0.0f;
    \\const float b_scale = metal::precise::exp(float(cut) * 0.5f);
    \\SD_FOREACH_V4(row_x, V, gid * REJ_TG + tid, REJ_G * REJ_TG, v4, v, id_, {
    \\  if (v > -INFINITY) {
    \\    const uint b = sd1_bin(m, v);
    \\    if (b < cut) sushi_neumaier_add(s_ab, s_ab_c, metal::precise::exp(v - m));
    \\    else if (b == cut) {
    \\      const uint sb = sd1_sub(m, v, cut);
    \\      const float e = metal::precise::exp(v - m);
    \\      atomic_fetch_add_explicit(&th[sb], 1u, memory_order_relaxed);
    \\      atomic_fetch_add_explicit(&tm[sb], uint(metal::min(e * b_scale * REJ_SCALE, REJ_SCALE)), memory_order_relaxed);
    \\    }
    \\  }
    \\});
    \\sushi_neumaier_simd(s_ab, s_ab_c);
    \\threadgroup float sf_s[8]; threadgroup float sf_sc[8];
    \\if (lane == 0u) { sf_s[sg] = s_ab; sf_sc[sg] = s_ab_c; }
    \\SD_BARRIER;
    \\sub_c[(sid * REJ_G + gid) * REJ_SUB + tid] = atomic_load_explicit(&th[tid], memory_order_relaxed);
    \\sub_f[(sid * REJ_G + gid) * REJ_SUB + tid] = atomic_load_explicit(&tm[tid], memory_order_relaxed);
    \\if (tid == 0u) {
    \\  float tot_s = 0.0f, tot_c = 0.0f;
    \\  for (uint g = 0u; g < 8u; ++g) { sushi_neumaier_add(tot_s, tot_c, sf_s[g]); sushi_neumaier_add(tot_s, tot_c, sf_sc[g]); }
    \\  s_above[(sid * REJ_G + gid) * 2u + 0u] = tot_s;
    \\  s_above[(sid * REJ_G + gid) * 2u + 1u] = tot_c;
    \\}
;

pub const REJ_P5_SOURCE =
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = sg * 32u + lane;
    \\const uint row = threadgroup_position_in_grid.x;
    \\const uint NSG = uint(TG) / 32u;
    \\const float inv_t = fparams[0];
    \\const float lmp = fparams[2];
    \\const bool do_m = uparams[1] != 0u;
    \\const uint draft_q_rows = uparams[2];
    \\const uint total_rows = uparams[3];
    \\const bool is_stoch = row < draft_q_rows;
    \\const device T* v_row = v_logits + size_t(row) * V;
    \\const device T* d_row = is_stoch ? (d_logits + size_t(row) * V) : v_row;
    \\const bool v4v = rej_is_v4(row, uint(V), ulong(v_row), ulong(sizeof(vec<T, 4>)));
    \\const bool v4d = is_stoch && rej_is_v4(row, uint(V), ulong(d_row), ulong(sizeof(vec<T, 4>)));
    \\const uint d_id = draft_ids[row];
    \\const uint ak0 = keys[row * 6u + 0u], ak1 = keys[row * 6u + 1u];
    \\const uint rk0 = keys[row * 6u + 2u], rk1 = keys[row * 6u + 3u];
    \\const uint bk0 = keys[row * 6u + 4u], bk1 = keys[row * 6u + 5u];
    \\threadgroup uint sd_p[1056];
    \\threadgroup uint (*pu)[33] = (threadgroup uint (*)[33])sd_p;
    \\threadgroup float (*pf)[33] = (threadgroup float (*)[33])sd_p;
    \\threadgroup uint su[2];
    \\threadgroup float sf[2];
    \\threadgroup float psf[64];
    \\threadgroup uint* pi = (threadgroup uint*)psf;
    \\threadgroup float* ps_z = psf + 32u;
    \\threadgroup float psr[32];
    \\threadgroup float ps_zc[32];
    \\threadgroup uint* ci2 = sd_p;
    \\threadgroup uint ck[SD_CACHE];
    \\threadgroup float ce2[REJ_CE2];
    \\
    \\float m_p = -INFINITY, inv_z_p = 0.0f; uint last_k_p = 0u, last_i_p = 0u;
    \\float m_q = -INFINITY, inv_z_q = 0.0f; uint last_k_q = 0u, last_i_q = 0u;
    \\const uint n_sides = is_stoch ? 2u : 1u;
    \\for (uint side = 0u; side < n_sides; ++side) {
    \\  const uint sid = (side == 0u) ? row : (total_rows + row);
    \\  float fm = 0.0f, fiz = 0.0f; uint flk = 0u, fli = 0u;
    \\  if (sub_meta[sid * 4u + 0u] != 2u) {
    \\    fm = as_type<float>(stats[sid * 4u + 0u]);
    \\    fiz = as_type<float>(stats[sid * 4u + 1u]);
    \\    flk = stats[sid * 4u + 2u];
    \\    fli = stats[sid * 4u + 3u];
    \\  } else {
    \\    const uint cut = sub_meta[sid * 4u + 1u];
    \\    fm = as_type<float>(sub_meta[sid * 4u + 2u]);
    \\    const float pz = as_type<float>(sub_meta[sid * 4u + 3u]);
    \\    const device T* row_x = (side == 0u) ? v_row : d_row;
    \\    const bool v4 = (side == 0u) ? v4v : v4d;
    \\    if (tid < REJ_SUB) {
    \\      uint c_s = 0u; ulong sm_s = 0ul;
    \\      for (uint g = 0u; g < REJ_G; ++g) {
    \\        c_s += sub_c[(sid * REJ_G + g) * REJ_SUB + tid];
    \\        sm_s += ulong(sub_f[(sid * REJ_G + g) * REJ_SUB + tid]);
    \\      }
    \\      const float lo_s = float(sm_s) * REJ_INV_SCALE;
    \\      const float inv_bs = metal::precise::exp(-float(cut) * 0.5f);
    \\      ci2[tid] = c_s;
    \\      ce2[tid] = lo_s * inv_bs;
    \\      ce2[REJ_SUB + tid] = (lo_s + float(c_s) * REJ_INV_SCALE) * inv_bs;
    \\    }
    \\    SD_BARRIER;
    \\    if (tid == 0u) {
    \\      float ab_s = 0.0f, ab_c = 0.0f;
    \\      for (uint g = 0u; g < REJ_G; ++g) {
    \\        sushi_neumaier_add(ab_s, ab_c, s_above[(sid * REJ_G + g) * 2u + 0u]);
    \\        sushi_neumaier_add(ab_s, ab_c, s_above[(sid * REJ_G + g) * 2u + 1u]);
    \\      }
    \\      const float rem = pz - (ab_s + ab_c);
    \\      const float pad = pz * 1e-4f;
    \\      uint sub_lo = 255u, sub_hi = 255u;
    \\      float sl_s = 0.0f, sl_c = 0.0f, sh_s = 0.0f, sh_c = 0.0f;
    \\      for (uint s = 0u; s < REJ_SUB; ++s) {
    \\        sushi_neumaier_add(sl_s, sl_c, ce2[s]);
    \\        sushi_neumaier_add(sh_s, sh_c, ce2[REJ_SUB + s]);
    \\        if (sub_lo == 255u && (sh_s + sh_c) + pad >= rem) sub_lo = s;
    \\        if (sub_hi == 255u && (sl_s + sl_c) - pad >= rem) { sub_hi = s; break; }
    \\      }
    \\      const uint cnt = (rem > 0.0f && sub_lo == sub_hi && sub_lo < 255u && (sh_s + sh_c) + pad >= rem) ? ci2[sub_lo] : (SD_CAP + 1u);
    \\      su[0] = sub_lo; su[1] = cnt; sf[0] = ab_s; sf[1] = ab_c;
    \\    }
    \\    SD_BARRIER;
    \\    const uint sub_lo = su[0];
    \\    const uint total = su[1];
    \\    const float ab_s0 = sf[0], ab_c0 = sf[1];
    \\    bool done = false;
    \\    if (total > 0u && total <= SD_CAP) {
    \\      const float m = fm;
    \\      uint mine = 0u;
    \\      float sa_s = 0.0f, sa_c = 0.0f;
    \\      SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
    \\        if (v > -INFINITY && sd1_bin(fm, v) == cut) {
    \\          const uint sb = sd1_sub(fm, v, cut);
    \\          if (sb < sub_lo) sushi_neumaier_add(sa_s, sa_c, metal::precise::exp(v - fm));
    \\          else if (sb == sub_lo) mine += 1u;
    \\        }
    \\      });
    \\      sushi_neumaier_simd(sa_s, sa_c);
    \\      const uint pre = metal::simd_prefix_exclusive_sum(mine);
    \\      const uint tot = metal::simd_sum(mine);
    \\      if (lane == 0u) { pu[sg][32] = tot; ps_z[sg] = sa_s; ps_zc[sg] = sa_c; }
    \\      SD_BARRIER;
    \\      uint at = pre;
    \\      for (uint g = 0u; g < sg; ++g) at += pu[g][32];
    \\      float p_s = ab_s0, p_c = ab_c0;
    \\      for (uint g = 0u; g < NSG; ++g) { sushi_neumaier_add(p_s, p_c, ps_z[g]); sushi_neumaier_add(p_s, p_c, ps_zc[g]); }
    \\      SD_BARRIER;
    \\      SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
    \\        if (v > -INFINITY && sd1_bin(fm, v) == cut && sd1_sub(fm, v, cut) == sub_lo) { SD_APPEND(id_); }
    \\      });
    \\      SD_BARRIER;
    \\      const uint t = tid;
    \\      const bool have = t < total;
    \\      const uint it = have ? ci2[t] : 0u;
    \\      const uint kt = have ? SD_KEY(t, it) : 0u;
    \\      uint rank = 0u, tie_before = 0u;
    \\      float gt_s = p_s, gt_c = p_c;
    \\      if (have) for (uint q = 0u; q < total; ++q) {
    \\        const uint kq = SD_KEY(q, ci2[q]);
    \\        if (kq > kt) { rank += 1u; sushi_neumaier_add(gt_s, gt_c, SD_MASS(q, ci2[q])); }
    \\        else if (kq == kt && ci2[q] < it) { rank += 1u; tie_before += 1u; }
    \\      }
    \\      const float above = have ? ((gt_s + gt_c) + float(tie_before) * SD_MASS(t, it)) : 0.0f;
    \\      const bool keep = have && (above < pz);
    \\      float ks = keep ? SD_MASS(t, it) : 0.0f, kc = 0.0f;
    \\      sushi_neumaier_simd(ks, kc);
    \\      const uint mr1 = metal::simd_max(keep ? (rank + 1u) : 0u);
    \\      if (lane == 0u) { ps_z[sg] = ks; ps_zc[sg] = kc; pi[sg] = mr1; }
    \\      SD_BARRIER;
    \\      float z_s = p_s, z_c = p_c; uint max_r1 = 0u;
    \\      for (uint g = 0u; g < NSG; ++g) {
    \\        sushi_neumaier_add(z_s, z_c, ps_z[g]); sushi_neumaier_add(z_s, z_c, ps_zc[g]);
    \\        max_r1 = metal::max(max_r1, pi[g]);
    \\      }
    \\      if (tid == 0u) { su[0] = 0xFFFFFFFFu; su[1] = 0u; }
    \\      SD_BARRIER;
    \\      if (keep && (rank + 1u) == max_r1) { su[0] = kt; su[1] = it; }
    \\      SD_BARRIER;
    \\      if (max_r1 > 0u) {
    \\        const float z_tot = z_s + z_c;
    \\        fiz = (z_tot > 0.0f) ? (1.0f / z_tot) : 0.0f;
    \\        flk = su[0]; fli = su[1];
    \\        done = true;
    \\      }
    \\    }
    \\    if (!done) {
    \\      REJ_NEUMAIER_DESCENT(row_x, ps_z, ps_zc, fm, pz, do_m, lmp, fiz, flk, fli);
    \\    }
    \\  }
    \\  if (side == 0u) { m_p = fm; inv_z_p = fiz; last_k_p = flk; last_i_p = fli; }
    \\  else { m_q = fm; inv_z_q = fiz; last_k_q = flk; last_i_q = fli; }
    \\  SD_BARRIER;
    \\}
    \\if (!is_stoch) {
    \\  float best_p = -INFINITY; uint bi_p = 0xFFFFFFFFu;
    \\  if (m_p > -INFINITY) {
    \\    SD_FOREACH_V4(v_row, V, tid, uint(TG), v4v, v, id, {
    \\      if (v > -INFINITY) {
    \\        const uint k = sushi_draw_key(v);
    \\        if (k > last_k_p || (k == last_k_p && id <= last_i_p)) {
    \\          const float sp = v + sushi_draw_gumbel(id, bk0, bk1);
    \\          if (sp > best_p || (sp == best_p && id < bi_p)) { best_p = sp; bi_p = id; }
    \\        }
    \\      }
    \\    });
    \\  }
    \\  const float sb = metal::simd_max(best_p);
    \\  const uint cand = metal::simd_min(best_p == sb ? bi_p : 0xFFFFFFFFu);
    \\  if (lane == 0u) { pf[sg][32] = sb; pi[sg] = cand; }
    \\  SD_BARRIER;
    \\  if (tid == 0u) {
    \\    float fb = -INFINITY; uint fi = 0xFFFFFFFFu;
    \\    for (uint g = 0u; g < NSG; ++g) {
    \\      const float s = pf[g][32]; const uint c = pi[g];
    \\      if (c != 0xFFFFFFFFu && (fi == 0xFFFFFFFFu || s > fb || (s == fb && c < fi))) { fb = s; fi = c; }
    \\    }
    \\    const uint tok = (fi == 0xFFFFFFFFu) ? last_i_p : fi;
    \\    const bool is_pm = (row + 1u < total_rows);
    \\    out[row * 2u + 0u] = (is_pm && tok == d_id) ? 1u : 0u;
    \\    out[row * 2u + 1u] = tok;
    \\  }
    \\  return;
    \\}
    \\if (tid == 0u) {
    \\  const float p_d = (d_id < uint(V)) ? sushi_filter_prob(float(v_row[d_id]), d_id, inv_t, m_p, inv_z_p, last_k_p, last_i_p) : 0.0f;
    \\  const float q_d = (d_id < uint(V)) ? sushi_filter_prob(float(d_row[d_id]), d_id, inv_t, m_q, inv_z_q, last_k_q, last_i_q) : 0.0f;
    \\  const float u_acc = sushi_draw_unif(ak0, ak1);
    \\  su[0] = ((p_d > 0.0f) && (q_d <= 0.0f || u_acc * q_d <= p_d)) ? 1u : 0u;
    \\}
    \\SD_BARRIER;
    \\if (su[0] != 0u) {
    \\  if (tid == 0u) { out[row * 2u + 0u] = 1u; out[row * 2u + 1u] = d_id; }
    \\  return;
    \\}
    \\SD_REJECT_RESIDUAL_AND_FALLBACK(v_row, d_row, v4v, v4d, m_p, inv_z_p, last_k_p, last_i_p, m_q, inv_z_q, last_k_q, last_i_q);
;
