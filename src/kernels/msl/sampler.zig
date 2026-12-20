//! Single-threadgroup GPU sampler draw & rejection MSL kernel sources (src/sampler_draw.zig).
//! Pure MSL leaf — zero runtime Metal, MLX, or architecture imports.
const metal_keys = @import("../../metal_keys.zig");

pub const HEADER = metal_keys.HEADER ++
    \\static inline uint sushi_draw_key(float x) { return sushi_float_key(x); }
    \\static inline float sushi_draw_unkey(uint k) {
    \\  return as_type<float>((k & 0x80000000u) ? (k ^ 0x80000000u) : ~k);
    \\}
    \\static inline float sushi_draw_val(float x) { return x == x ? metal::min(x, FLT_MAX) : -INFINITY; }
    \\static inline uint sushi_draw_mix(uint h) {
    \\  h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; h ^= h >> 16;
    \\  return h;
    \\}
    \\static inline float sushi_draw_gumbel(uint id, uint k0, uint k1) {
    \\  const uint h = sushi_draw_mix(sushi_draw_mix(id * 0x9E3779B1u + k0) + k1);
    \\  // 23 bits: the half step is then exact in a float, so u is inside (0, 1) and the noise is finite.
    \\  const float u = (float(h >> 9) + 0.5f) * 1.1920928955078125e-7f;
    \\  return -metal::precise::log(-metal::precise::log(u));
    \\}
    \\static inline float sushi_draw_unif(uint k0, uint k1) {
    \\  const uint h = sushi_draw_mix(sushi_draw_mix(k0) + k1);
    \\  return (float(h >> 9) + 0.5f) * 1.1920928955078125e-7f;
    \\}
    \\static inline float sushi_filter_prob(float raw_logit, uint id, float inv_t, float m, float inv_z, uint last_k, uint last_i) {
    \\  if (!(m > -INFINITY)) return (id == last_i) ? 1.0f : 0.0f;
    \\  const float v = sushi_draw_val(raw_logit * inv_t);
    \\  if (!(v > -INFINITY)) return 0.0f;
    \\  const uint k = sushi_draw_key(v);
    \\  if (k > last_k || (k == last_k && id <= last_i)) {
    \\    return metal::precise::exp(v - m) * inv_z;
    \\  }
    \\  return 0.0f;
    \\}
    \\// Whole nats below the row's top value, the last bin taking everything from 31 down.
    \\static inline uint sushi_draw_bin(float m, float v) { return uint(metal::min(m - v, 31.0f)); }
    \\// Vector indexing lowers to AIR extract/insert operations instead of private array allocas.
    \\typedef uint sushi_draw_counts __attribute__((ext_vector_type(32)));
    \\typedef float sushi_draw_masses __attribute__((ext_vector_type(32)));
    \\// Keep every id in the retired histogram. Cache keys and masses for the common short
    \\// lists only. Longer lists reload the same logits without changing rank or sum order.
    \\#define SD_CACHE 440u
    \\#define SD_APPEND(id) do { \
    \\  ci2[at] = (id); \
    \\  if (at < SD_CACHE) { ck[at] = sushi_draw_key(v); ce2[at] = metal::precise::exp(v - m); } \
    \\  ++at; \
    \\} while (false)
    \\#define SD_LOGIT(id) sushi_draw_val(float(row_x[id]) * inv_t)
    \\#define SD_KEY(q, id) ((q) < SD_CACHE ? ck[q] : sushi_draw_key(SD_LOGIT(id)))
    \\#define SD_MASS(q, id) ((q) < SD_CACHE ? ce2[q] : metal::precise::exp(SD_LOGIT(id) - m))
    \\#define SD_CAP uint(TG)
    \\#define SD_VAL(j) sushi_draw_val(float(x[j]) * inv_t)
    \\#define SD_INK ((!do_k) || k > kth || (k == kth && (base_k + ko++) < tk))
    \\#define SD_BARRIER threadgroup_barrier(metal::mem_flags::mem_threadgroup)
    \\#define SD_SHIFT(r) ((r) < 6u ? 27u - 5u * (r) : 0u)
    \\#define SD_BINS(r) ((r) < 6u ? 32u : 4u)
    \\#define SD_UP(r) ((r) < 6u ? 32u - 5u * (r) : 2u)
    \\static inline void sushi_neumaier_add(thread float& sum, thread float& comp, float x) {
    \\  const float t = sum + x;
    \\  comp += (metal::fabs(sum) >= metal::fabs(x)) ? ((sum - t) + x) : ((x - t) + sum);
    \\  sum = t;
    \\}
    \\static inline void sushi_neumaier_simd(thread float& sum, thread float& comp) {
    \\  for (uint off = 16u; off > 0u; off >>= 1u) {
    \\    const float os = metal::simd_shuffle_down(sum, off);
    \\    const float oc = metal::simd_shuffle_down(comp, off);
    \\    sushi_neumaier_add(sum, comp, os);
    \\    sushi_neumaier_add(sum, comp, oc);
    \\  }
    \\}
    \\#define SD_FOREACH_V4(ptr_, V_, start_, step_, v4_, var_v, var_id, body_) do { \
    \\  if (v4_) { \
    \\    for (uint j_ = (start_) * 4u; j_ + 3u < uint(V_); j_ += (step_) * 4u) { \
    \\      const vec<T, 4> q_ = *(const device vec<T, 4>*)((ptr_) + j_); \
    \\      for (uint c_ = 0u; c_ < 4u; ++c_) { const uint var_id = j_ + c_; (void)var_id; const float var_v = sushi_draw_val(float(q_[c_]) * inv_t); body_ } \
    \\    } \
    \\    for (uint j_ = (uint(V_) & ~3u) + (start_); j_ < uint(V_); j_ += (step_)) { \
    \\      const uint var_id = j_; (void)var_id; const float var_v = sushi_draw_val(float((ptr_)[j_]) * inv_t); body_ \
    \\    } \
    \\  } else { \
    \\    for (uint j_ = (start_); j_ < uint(V_); j_ += (step_)) { \
    \\      const uint var_id = j_; (void)var_id; const float var_v = sushi_draw_val(float((ptr_)[j_]) * inv_t); body_ \
    \\    } \
    \\  } \
    \\} while (false)
    \\#define SD_BASE(out, expr, with_ink) { uint c_ = 0u; uint ko = 0u; for (uint j = 0u; j < n; ++j) { const uint k = sushi_draw_key(SD_VAL(j)); const bool ink = with_ink && SD_INK; c_ += (expr) ? 1u : 0u; } \
    \\  const uint pre_ = metal::simd_prefix_exclusive_sum(c_); const uint tot_ = metal::simd_sum(c_); if (lane == 0u) pu[sg][32] = tot_; SD_BARRIER; \
    \\  uint b_ = pre_; for (uint g = 0u; g < sg; ++g) b_ += pu[g][32]; out = b_; SD_BARRIER; }
    \\// Fallback when every scaled value is -inf/NaN: highest raw finite logit (low-id tie),
    \\// else lowest non-`-inf` id (so suppressed `-inf` id 0 is not chosen over an unsuppressed token), else 0.
    \\#define SD_FALLBACK(out_id, ptr) do { \
    \\  float rb_ = -INFINITY; \
    \\  uint rfi_ = 0xFFFFFFFFu, rni_ = 0xFFFFFFFFu; \
    \\  for (uint j_ = 0u; j_ < uint(V); ++j_) { \
    \\    const float raw_ = float((ptr)[j_]); \
    \\    if (raw_ == raw_) { \
    \\      if (raw_ > -INFINITY && (rfi_ == 0xFFFFFFFFu || raw_ > rb_)) { rb_ = raw_; rfi_ = j_; } \
    \\    } else if (rni_ == 0xFFFFFFFFu) { rni_ = j_; } \
    \\  } \
    \\  (out_id) = (rfi_ != 0xFFFFFFFFu) ? rfi_ : ((rni_ != 0xFFFFFFFFu) ? rni_ : 0u); \
    \\} while (false)
    \\// Shared rejected-row residual Gumbel-max scan with deferred P_r fallback when residual mass is empty.
    \\#define SD_REJECT_RESIDUAL_AND_FALLBACK(v_row_, d_row_, v4v_, v4d_, m_p_, iz_p_, lk_p_, li_p_, m_q_, iz_q_, lk_q_, li_q_) do { \
    \\  float best_r_ = -INFINITY; uint bi_r_ = 0xFFFFFFFFu; \
    \\  if ((v4v_) && (v4d_)) { \
    \\    for (uint j_ = tid * 4u; j_ + 3u < uint(V); j_ += uint(TG) * 4u) { \
    \\      const vec<T, 4> qv_ = *(const device vec<T, 4>*)((v_row_) + j_); \
    \\      const vec<T, 4> qd_ = *(const device vec<T, 4>*)((d_row_) + j_); \
    \\      for (uint c_ = 0u; c_ < 4u; ++c_) { \
    \\        const float p_i_ = sushi_filter_prob(float(qv_[c_]), j_ + c_, inv_t, (m_p_), (iz_p_), (lk_p_), (li_p_)); \
    \\        if (p_i_ > 0.0f) { \
    \\          const float q_i_ = sushi_filter_prob(float(qd_[c_]), j_ + c_, inv_t, (m_q_), (iz_q_), (lk_q_), (li_q_)); \
    \\          const float w_ = p_i_ - q_i_; \
    \\          if (w_ > 0.0f) { \
    \\            const float sr_ = metal::precise::log(w_) + sushi_draw_gumbel(j_ + c_, rk0, rk1); \
    \\            if (sr_ > best_r_ || (sr_ == best_r_ && (j_ + c_) < bi_r_)) { best_r_ = sr_; bi_r_ = j_ + c_; } \
    \\          } \
    \\        } \
    \\      } \
    \\    } \
    \\    for (uint j_ = (uint(V) & ~3u) + tid; j_ < uint(V); j_ += uint(TG)) { \
    \\      const float p_i_ = sushi_filter_prob(float((v_row_)[j_]), j_, inv_t, (m_p_), (iz_p_), (lk_p_), (li_p_)); \
    \\      if (p_i_ > 0.0f) { \
    \\        const float q_i_ = sushi_filter_prob(float((d_row_)[j_]), j_, inv_t, (m_q_), (iz_q_), (lk_q_), (li_q_)); \
    \\        const float w_ = p_i_ - q_i_; \
    \\        if (w_ > 0.0f) { \
    \\          const float sr_ = metal::precise::log(w_) + sushi_draw_gumbel(j_, rk0, rk1); \
    \\          if (sr_ > best_r_ || (sr_ == best_r_ && j_ < bi_r_)) { best_r_ = sr_; bi_r_ = j_; } \
    \\        } \
    \\      } \
    \\    } \
    \\  } else { \
    \\    for (uint j_ = tid; j_ < uint(V); j_ += uint(TG)) { \
    \\      const float p_i_ = sushi_filter_prob(float((v_row_)[j_]), j_, inv_t, (m_p_), (iz_p_), (lk_p_), (li_p_)); \
    \\      if (p_i_ > 0.0f) { \
    \\        const float q_i_ = sushi_filter_prob(float((d_row_)[j_]), j_, inv_t, (m_q_), (iz_q_), (lk_q_), (li_q_)); \
    \\        const float w_ = p_i_ - q_i_; \
    \\        if (w_ > 0.0f) { \
    \\          const float sr_ = metal::precise::log(w_) + sushi_draw_gumbel(j_, rk0, rk1); \
    \\          if (sr_ > best_r_ || (sr_ == best_r_ && j_ < bi_r_)) { best_r_ = sr_; bi_r_ = j_; } \
    \\        } \
    \\      } \
    \\    } \
    \\  } \
    \\  const float sbr_ = metal::simd_max(best_r_); \
    \\  const uint cand_r_ = metal::simd_min(best_r_ == sbr_ ? bi_r_ : 0xFFFFFFFFu); \
    \\  threadgroup uint* pu_r_ = (threadgroup uint*)psr; \
    \\  if (lane == 0u) { pf[sg][32] = sbr_; pu_r_[sg] = cand_r_; } \
    \\  SD_BARRIER; \
    \\  uint fir_ = 0xFFFFFFFFu; \
    \\  if (sg == 0u && lane == 0u) { \
    \\    float fbr_ = -INFINITY; \
    \\    for (uint g_ = 0u; g_ < NSG; ++g_) { \
    \\      const float sr_ = pf[g_][32]; const uint cr_ = pu_r_[g_]; \
    \\      if (cr_ != 0xFFFFFFFFu && (fir_ == 0xFFFFFFFFu || sr_ > fbr_ || (sr_ == fbr_ && cr_ < fir_))) { fbr_ = sr_; fir_ = cr_; } \
    \\    } \
    \\    su[0] = fir_; \
    \\  } \
    \\  SD_BARRIER; \
    \\  fir_ = su[0]; \
    \\  if (fir_ != 0xFFFFFFFFu) { \
    \\    if (sg == 0u && lane == 0u) { out[row * 2u + 0u] = 0u; out[row * 2u + 1u] = fir_; } \
    \\    return; \
    \\  } \
    \\  float best_p_ = -INFINITY; uint bi_p_ = 0xFFFFFFFFu; \
    \\  if (v4v_) { \
    \\    for (uint j_ = tid * 4u; j_ + 3u < uint(V); j_ += uint(TG) * 4u) { \
    \\      const vec<T, 4> qv_ = *(const device vec<T, 4>*)((v_row_) + j_); \
    \\      for (uint c_ = 0u; c_ < 4u; ++c_) { \
    \\        const float p_i_ = sushi_filter_prob(float(qv_[c_]), j_ + c_, inv_t, (m_p_), (iz_p_), (lk_p_), (li_p_)); \
    \\        if (p_i_ > 0.0f) { \
    \\          const float sp_ = metal::precise::log(p_i_) + sushi_draw_gumbel(j_ + c_, bk0, bk1); \
    \\          if (sp_ > best_p_ || (sp_ == best_p_ && (j_ + c_) < bi_p_)) { best_p_ = sp_; bi_p_ = j_ + c_; } \
    \\        } \
    \\      } \
    \\    } \
    \\    for (uint j_ = (uint(V) & ~3u) + tid; j_ < uint(V); j_ += uint(TG)) { \
    \\      const float p_i_ = sushi_filter_prob(float((v_row_)[j_]), j_, inv_t, (m_p_), (iz_p_), (lk_p_), (li_p_)); \
    \\      if (p_i_ > 0.0f) { \
    \\        const float sp_ = metal::precise::log(p_i_) + sushi_draw_gumbel(j_, bk0, bk1); \
    \\        if (sp_ > best_p_ || (sp_ == best_p_ && j_ < bi_p_)) { best_p_ = sp_; bi_p_ = j_; } \
    \\      } \
    \\    } \
    \\  } else { \
    \\    for (uint j_ = tid; j_ < uint(V); j_ += uint(TG)) { \
    \\      const float p_i_ = sushi_filter_prob(float((v_row_)[j_]), j_, inv_t, (m_p_), (iz_p_), (lk_p_), (li_p_)); \
    \\      if (p_i_ > 0.0f) { \
    \\        const float sp_ = metal::precise::log(p_i_) + sushi_draw_gumbel(j_, bk0, bk1); \
    \\        if (sp_ > best_p_ || (sp_ == best_p_ && j_ < bi_p_)) { best_p_ = sp_; bi_p_ = j_; } \
    \\      } \
    \\    } \
    \\  } \
    \\  const float sbp_ = metal::simd_max(best_p_); \
    \\  const uint cand_p_ = metal::simd_min(best_p_ == sbp_ ? bi_p_ : 0xFFFFFFFFu); \
    \\  if (lane == 0u) { ps_z[sg] = sbp_; pi[sg] = cand_p_; } \
    \\  SD_BARRIER; \
    \\  if (sg == 0u && lane == 0u) { \
    \\    float fbp_ = -INFINITY; uint fip_ = 0xFFFFFFFFu; \
    \\    for (uint g_ = 0u; g_ < NSG; ++g_) { \
    \\      const float sp_ = ps_z[g_]; const uint cp_ = pi[g_]; \
    \\      if (cp_ != 0xFFFFFFFFu && (fip_ == 0xFFFFFFFFu || sp_ > fbp_ || (sp_ == fbp_ && cp_ < fip_))) { fbp_ = sp_; fip_ = cp_; } \
    \\    } \
    \\    out[row * 2u + 0u] = 0u; \
    \\    out[row * 2u + 1u] = (fip_ != 0xFFFFFFFFu) ? fip_ : (li_p_); \
    \\  } \
    \\} while (false)
;

/// A threadgroup of `TG` threads, `TG / 32` simdgroups. One thread owns `STRIPE` consecutive ids, in simdgroup then lane
/// order, so "lower id first" is "earlier thread first". A filtered row takes one of two routes to the same rule:
/// - the shortlist: one walk counts the ids by whole nats below the row's top value, the bins from the top that hold
///   the top-k's count (or, by the bins' bounds, surely the nucleus's mass) are collected in id order, at most
///   `SD_CAP` (one a thread) ids, and every thread ranks one of them against the rest;
/// - the descents, when the shortlist would not fit: a level (the top-k's last key, the nucleus's last key) is found
///   five key bits a round, every thread binning its ids of the live bucket.
/// A barrier follows every shared write and every shared read.
pub const SOURCE =
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint row = threadgroup_position_in_grid.x;
    \\const uint NSG = uint(TG) / 32u;
    \\const uint STRIPE = (uint(V) + uint(TG) - 1u) / uint(TG);
    \\const uint i0 = (sg * 32u + lane) * STRIPE;
    \\const uint n = i0 < uint(V) ? metal::min(STRIPE, uint(V) - i0) : 0u;
    \\const uint tid = sg * 32u + lane;
    \\const device T* row_x = logits + size_t(row) * V;
    \\const bool v4 = ((size_t(row) * uint(V)) & 3u) == 0u && ((ulong(row_x) & (ulong(sizeof(vec<T, 4>)) - 1u)) == 0u);
    \\const device T* x = row_x + i0;
    \\const float inv_t = fparams[0];
    \\const float top_p = fparams[1];
    \\const uint top_k = uparams[0];
    \\const float lmp = fparams[2];
    \\const bool do_m = uparams[1] != 0u;
    \\const uint key0 = keys[row * 2u], key1 = keys[row * 2u + 1u];
    \\threadgroup uint sd_p[1056];
    \\threadgroup uint (*pu)[33] = (threadgroup uint (*)[33])sd_p;
    \\threadgroup float (*pf)[33] = (threadgroup float (*)[33])sd_p;
    \\threadgroup uint su[3];
    \\threadgroup float sf[2];
    \\threadgroup float psf[64];
    \\threadgroup uint* pi = (threadgroup uint*)psf;
    \\threadgroup float* ps_z = psf + 32u;
    \\threadgroup float psr[32];
    \\threadgroup float* ps_z2 = psr;
    \\threadgroup float ps_zc[32];
    \\threadgroup float ps_z2c[32];
    \\threadgroup uint* ci2 = sd_p;
    \\threadgroup uint ck[SD_CACHE];
    \\threadgroup float ce2[SD_CACHE];
    \\threadgroup float pfc[32][32];
    \\const bool do_k = top_k > 0u && top_k < uint(V);
    \\const bool do_p = top_p < 1.0f;
    \\
    \\// The row's top value, which only a filter reads.
    \\float m = -INFINITY;
    \\if (do_k || do_p || do_m) {
    \\  float s = -INFINITY;
    \\  if (v4) {
    \\    for (uint j = tid * 4u; j + 3u < uint(V); j += uint(TG) * 4u) {
    \\      const vec<T, 4> q = *(const device vec<T, 4>*)(row_x + j);
    \\      s = metal::max(s, sushi_draw_val(float(q.x) * inv_t));
    \\      s = metal::max(s, sushi_draw_val(float(q.y) * inv_t));
    \\      s = metal::max(s, sushi_draw_val(float(q.z) * inv_t));
    \\      s = metal::max(s, sushi_draw_val(float(q.w) * inv_t));
    \\    }
    \\    for (uint j = (uint(V) & ~3u) + tid; j < uint(V); j += uint(TG)) s = metal::max(s, sushi_draw_val(float(row_x[j]) * inv_t));
    \\  } else {
    \\    for (uint j = tid; j < uint(V); j += uint(TG)) s = metal::max(s, sushi_draw_val(float(row_x[j]) * inv_t));
    \\  }
    \\  s = metal::simd_max(s);
    \\  if (lane == 0u) pf[sg][32] = s;
    \\  SD_BARRIER;
    \\  for (uint g = 0u; g < NSG; ++g) m = metal::max(m, pf[g][32]);
    \\  SD_BARRIER;
    \\}
    \\
    \\float best = -INFINITY;
    \\uint bi = 0xFFFFFFFFu;
    \\uint route = 0u;
    \\if (m > -INFINITY) {
    \\  sushi_draw_counts lc = {};
    \\  if (v4) {
    \\    for (uint j = tid * 4u; j + 3u < uint(V); j += uint(TG) * 4u) {
    \\      const vec<T, 4> q = *(const device vec<T, 4>*)(row_x + j);
    \\      lc[sushi_draw_bin(m, sushi_draw_val(float(q.x) * inv_t))] += 1u;
    \\      lc[sushi_draw_bin(m, sushi_draw_val(float(q.y) * inv_t))] += 1u;
    \\      lc[sushi_draw_bin(m, sushi_draw_val(float(q.z) * inv_t))] += 1u;
    \\      lc[sushi_draw_bin(m, sushi_draw_val(float(q.w) * inv_t))] += 1u;
    \\    }
    \\    for (uint j = (uint(V) & ~3u) + tid; j < uint(V); j += uint(TG)) lc[sushi_draw_bin(m, sushi_draw_val(float(row_x[j]) * inv_t))] += 1u;
    \\  } else {
    \\    for (uint j = tid; j < uint(V); j += uint(TG)) lc[sushi_draw_bin(m, sushi_draw_val(float(row_x[j]) * inv_t))] += 1u;
    \\  }
    \\  for (uint d = 0u; d < 32u; ++d) { const uint c = metal::simd_sum(lc[d]); if (lane == 0u) pu[sg][d] = c; }
    \\  SD_BARRIER;
    \\  if (sg == 0u) {
    \\    // Lane d holds bin d. Top-k cuts at the first bin down to which the count is the k. A nucleus cuts where the
    \\    // bins above surely hold its mass: an id of bin d weighs between e^-(d+1) and e^-d of the top one.
    \\    uint c = 0u;
    \\    for (uint g = 0u; g < NSG; ++g) c += pu[g][lane];
    \\    const uint cc = metal::simd_prefix_exclusive_sum(c) + c;
    \\    const float lo = lane < 31u ? float(c) * metal::precise::exp(-float(lane + 1u)) : 0.0f;
    \\    const float up = float(c) * metal::precise::exp(-float(lane));
    \\    const float head = metal::simd_prefix_exclusive_sum(lo) + lo;
    \\    const float all = metal::simd_sum(up);
    \\    const float tail = all - (metal::simd_prefix_exclusive_sum(up) + up);
    \\    const float p = metal::max(top_p, 1.17549435e-38f);
    \\    const bool enough = do_k ? cc >= top_k : head * (1.0f - p) >= p * (tail * 1.001f + all * 1e-6f);
    \\    const uint cut = metal::simd_min(enough ? lane : 0xFFu);
    \\    const uint total = metal::simd_sum(lane == cut ? cc : 0u);
    \\    if (lane == 0u) { su[0] = cut; su[1] = total; }
    \\  }
    \\  SD_BARRIER;
    \\  const uint cut = su[0];
    \\  const uint total = su[1];
    \\  route = (cut < 31u && total <= SD_CAP) ? 1u : 2u;
    \\  if (route == 1u) {
    \\    uint mine = 0u;
    \\    for (uint d = 0u; d <= cut; ++d) mine += lc[d];
    \\    const uint pre = metal::simd_prefix_exclusive_sum(mine);
    \\    const uint tot = metal::simd_sum(mine);
    \\    if (lane == 0u) pu[sg][32] = tot;
    \\    SD_BARRIER;
    \\    uint at = pre;
    \\    for (uint g = 0u; g < sg; ++g) at += pu[g][32];
    \\    SD_BARRIER;
    \\    // The shortlist (order-independent: ties rank by ci2[q] < ci2[t] below), and for a nucleus alone the mass
    \\    // of every id left out of it.
    \\    float rest_s = 0.0f, rest_c = 0.0f;
    \\    SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
    \\      if (sushi_draw_bin(m, v) <= cut) { SD_APPEND(id_); }
    \\      else if (!do_k) sushi_neumaier_add(rest_s, rest_c, metal::precise::exp(v - m));
    \\    });
    \\    sushi_neumaier_simd(rest_s, rest_c);
    \\    if (lane == 0u) { ps_z[sg] = rest_s; ps_zc[sg] = rest_c; }
    \\    SD_BARRIER;
    \\    // Thread t ranks the shortlist's t-th id: how many come before it, and their mass.
    \\    const uint t = sg * 32u + lane;
    \\    const bool have = t < total;
    \\    const uint it = have ? ci2[t] : 0u;
    \\    const uint kt = have ? SD_KEY(t, it) : 0u;
    \\    uint rank = 0u;
    \\    uint tie_before = 0u;
    \\    float s_gt = 0.0f, s_gt_c = 0.0f;
    \\    if (have) for (uint q = 0u; q < total; ++q) {
    \\      const uint kq = SD_KEY(q, ci2[q]);
    \\      if (kq > kt) {
    \\        ++rank;
    \\        if (do_p) sushi_neumaier_add(s_gt, s_gt_c, SD_MASS(q, ci2[q]));
    \\      } else if (kq == kt && ci2[q] < it) {
    \\        ++rank;
    \\        if (do_p) ++tie_before;
    \\      }
    \\    }
    \\    const float above = (have && do_p) ? ((s_gt + s_gt_c) + float(tie_before) * SD_MASS(t, it)) : 0.0f;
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
    \\    } else { SD_BARRIER; }
    \\    if (ink && (!do_p || above < metal::max(top_p, 1.17549435e-38f) * zs) && (!do_m || sushi_draw_unkey(kt) - m >= lmp)) {
    \\      best = sushi_draw_unkey(kt) + sushi_draw_gumbel(it, key0, key1);
    \\      bi = it;
    \\    }
    \\  }
    \\}
    \\
    \\if (route != 1u) {
    \\  // Top-k: the key of the k-th value, how many ids sit above it, and how many of its ties the k takes.
    \\  uint kth = 0u, tk = 0u, base_k = 0u;
    \\  if (do_k) {
    \\    uint above = 0u;
    \\    for (uint r = 0u; r < 7u; ++r) {
    \\      const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r);
    \\      sushi_draw_counts bins = {};
    \\      if (v4) {
    \\        for (uint j = tid * 4u; j + 3u < uint(V); j += uint(TG) * 4u) {
    \\          const vec<T, 4> q = *(const device vec<T, 4>*)(row_x + j);
    \\          { const uint k = sushi_draw_key(sushi_draw_val(float(q.x) * inv_t));
    \\            if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u; }
    \\          { const uint k = sushi_draw_key(sushi_draw_val(float(q.y) * inv_t));
    \\            if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u; }
    \\          { const uint k = sushi_draw_key(sushi_draw_val(float(q.z) * inv_t));
    \\            if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u; }
    \\          { const uint k = sushi_draw_key(sushi_draw_val(float(q.w) * inv_t));
    \\            if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u; }
    \\        }
    \\        for (uint j = (uint(V) & ~3u) + tid; j < uint(V); j += uint(TG)) {
    \\          const uint k = sushi_draw_key(sushi_draw_val(float(row_x[j]) * inv_t));
    \\          if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u;
    \\        }
    \\      } else {
    \\        for (uint j = tid; j < uint(V); j += uint(TG)) {
    \\          const uint k = sushi_draw_key(sushi_draw_val(float(row_x[j]) * inv_t));
    \\          if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u;
    \\        }
    \\      }
    \\      for (uint d = 0u; d < nb; ++d) { const uint c = metal::simd_sum(bins[d]); if (lane == 0u) pu[sg][d] = c; }
    \\      SD_BARRIER;
    \\      if (sg == 0u) {
    \\        uint t = 0u;
    \\        if (lane < nb) for (uint g = 0u; g < NSG; ++g) t += pu[g][nb - 1u - lane];
    \\        const uint exc = above + metal::simd_prefix_exclusive_sum(t);
    \\        const uint sel = metal::min(metal::simd_min((lane < nb && exc + t >= top_k) ? lane : 0xFFu), nb - 1u);
    \\        above = metal::simd_sum(lane == sel ? exc : 0u);
    \\        const uint eq = metal::simd_sum(lane == sel ? t : 0u);
    \\        if (lane == 0u) { su[0] = nb - 1u - sel; su[1] = above; su[2] = eq; }
    \\      }
    \\      SD_BARRIER;
    \\      kth |= su[0] << shift;
    \\    }
    \\    tk = top_k - su[1];
    \\    if (tk < su[2]) SD_BASE(base_k, k == kth, false);
    \\  }
    \\
    \\  // Nucleus: the last key whose ids, with all above them, hold the threshold's mass; its ties are kept one by
    \\  // one while the mass above each stays under.
    \\  const bool nuc = do_p && m > -INFINITY;
    \\  uint tau = 0u, base_p = 0u;
    \\  float s_gt = 0.0f, e_tau = 0.0f, pz = 0.0f;
    \\  if (nuc) {
    \\    float above_s = 0.0f, above_c = 0.0f, lim = 0.0f;
    \\    for (uint r = 0u; r < 7u; ++r) {
    \\      const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r);
    \\      sushi_draw_masses bins = {};
    \\      sushi_draw_masses bins_c = {};
    \\      float zr_s = 0.0f, zr_c = 0.0f;
    \\      if (!do_k && v4) {
    \\        SD_FOREACH_V4(row_x, V, tid, uint(TG), true, v, id_, {
    \\          const uint k = sushi_draw_key(v);
    \\          if (r == 0u || (k >> up) == (tau >> up)) {
    \\            const float e = metal::precise::exp(v - m);
    \\            const uint b_ = (k >> shift) & (nb - 1u);
    \\            float bs_ = bins[b_]; float bc_ = bins_c[b_];
    \\            sushi_neumaier_add(bs_, bc_, e);
    \\            bins[b_] = bs_; bins_c[b_] = bc_;
    \\            if (r == 0u) sushi_neumaier_add(zr_s, zr_c, e);
    \\          }
    \\        });
    \\      } else {
    \\        uint ko = 0u;
    \\        for (uint j = 0u; j < n; ++j) {
    \\          const float v = SD_VAL(j);
    \\          const uint k = sushi_draw_key(v);
    \\          const bool ink = SD_INK;
    \\          if (ink && (r == 0u || (k >> up) == (tau >> up))) {
    \\            const float e = metal::precise::exp(v - m);
    \\            const uint b_ = (k >> shift) & (nb - 1u);
    \\            float bs_ = bins[b_]; float bc_ = bins_c[b_];
    \\            sushi_neumaier_add(bs_, bc_, e);
    \\            bins[b_] = bs_; bins_c[b_] = bc_;
    \\            if (r == 0u) sushi_neumaier_add(zr_s, zr_c, e);
    \\          }
    \\        }
    \\      }
    \\      if (r == 0u) {
    \\        sushi_neumaier_simd(zr_s, zr_c);
    \\        if (lane == 0u) { ps_z[sg] = zr_s; ps_zc[sg] = zr_c; }
    \\      }
    \\      for (uint d = 0u; d < nb; ++d) {
    \\        float bs_ = bins[d], bc_ = bins_c[d];
    \\        sushi_neumaier_simd(bs_, bc_);
    \\        if (lane == 0u) { pf[sg][d] = bs_; pfc[sg][d] = bc_; }
    \\      }
    \\      SD_BARRIER;
    \\      if (sg == 0u) {
    \\        float t_s = 0.0f, t_c = 0.0f;
    \\        if (lane < nb) for (uint g = 0u; g < NSG; ++g) {
    \\          sushi_neumaier_add(t_s, t_c, pf[g][nb - 1u - lane]);
    \\          sushi_neumaier_add(t_s, t_c, pfc[g][nb - 1u - lane]);
    \\        }
    \\        if (r == 0u) {
    \\          if (lane == 0u) {
    \\            float zs = 0.0f, zc = 0.0f;
    \\            for (uint g = 0u; g < NSG; ++g) {
    \\              sushi_neumaier_add(zs, zc, ps_z[g]);
    \\              sushi_neumaier_add(zs, zc, ps_zc[g]);
    \\            }
    \\            lim = metal::max(top_p, 1.17549435e-38f) * (zs + zc);
    \\          }
    \\          lim = metal::simd_shuffle(lim, 0u);
    \\        }
    \\        float exc_s = above_s, exc_c = above_c;
    \\        for (uint q = 0u; q < nb; ++q) {
    \\          const float qs = metal::simd_shuffle(t_s, q);
    \\          const float qc = metal::simd_shuffle(t_c, q);
    \\          if (q < lane) {
    \\            sushi_neumaier_add(exc_s, exc_c, qs);
    \\            sushi_neumaier_add(exc_s, exc_c, qc);
    \\          }
    \\        }
    \\        float inc_s = exc_s, inc_c = exc_c;
    \\        sushi_neumaier_add(inc_s, inc_c, t_s);
    \\        sushi_neumaier_add(inc_s, inc_c, t_c);
    \\        const uint sel = metal::min(metal::simd_min((lane < nb && (inc_s + inc_c) >= lim) ? lane : 0xFFu), nb - 1u);
    \\        above_s = metal::simd_shuffle(exc_s, sel);
    \\        above_c = metal::simd_shuffle(exc_c, sel);
    \\        if (lane == 0u) { su[0] = nb - 1u - sel; sf[0] = above_s + above_c; sf[1] = lim; }
    \\      }
    \\      SD_BARRIER;
    \\      tau |= su[0] << shift;
    \\    }
    \\    s_gt = sf[0];
    \\    pz = sf[1];
    \\    e_tau = metal::precise::exp(sushi_draw_unkey(tau) - m);
    \\    SD_BASE(base_p, ink && k == tau, true);
    \\  }
    \\
    \\  if (!do_k && !nuc && !do_m && v4) {
    \\    SD_FOREACH_V4(row_x, V, tid, uint(TG), true, v, id_, {
    \\      if (v > -INFINITY) {
    \\        const float s = v + sushi_draw_gumbel(id_, key0, key1);
    \\        if (s > best || (s == best && id_ < bi)) { best = s; bi = id_; }
    \\      }
    \\    });
    \\  } else {
    \\    uint ko = 0u, po = 0u;
    \\    for (uint j = 0u; j < n; ++j) {
    \\      const float v = SD_VAL(j);
    \\      const uint k = sushi_draw_key(v);
    \\      const bool ink = SD_INK;
    \\      const bool keep = ink && (!nuc || k > tau || (k == tau && s_gt + float(base_p + po++) * e_tau < pz)) && (!do_m || v - m >= lmp);
    \\      if (keep && v > -INFINITY) {
    \\        const float s = v + sushi_draw_gumbel(i0 + j, key0, key1);
    \\        if (s > best) { best = s; bi = i0 + j; }
    \\      }
    \\    }
    \\  }
    \\}
    \\
    \\const float sb = metal::simd_max(best);
    \\const uint cand = metal::simd_min(best == sb ? bi : 0xFFFFFFFFu);
    \\if (lane == 0u) { pf[sg][32] = sb; pi[sg] = cand; }
    \\SD_BARRIER;
    \\if (sg == 0u && lane == 0u) {
    \\  float fb = -INFINITY;
    \\  uint fi = 0xFFFFFFFFu;
    \\  for (uint g = 0u; g < NSG; ++g) {
    \\    const float s = pf[g][32];
    \\    const uint c = pi[g];
    \\    if (c != 0xFFFFFFFFu && (fi == 0xFFFFFFFFu || s > fb || (s == fb && c < fi))) { fb = s; fi = c; }
    \\  }
    \\  if (fi == 0xFFFFFFFFu) { SD_FALLBACK(fi, row_x); }
    \\  tok[row] = fi;
    \\  route_of[row] = route;
    \\}
;

pub const REJECT_SOURCE =
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint row = threadgroup_position_in_grid.x;
    \\const uint NSG = uint(TG) / 32u;
    \\const uint STRIPE = (uint(V) + uint(TG) - 1u) / uint(TG);
    \\const uint i0 = (sg * 32u + lane) * STRIPE;
    \\const uint n = i0 < uint(V) ? metal::min(STRIPE, uint(V) - i0) : 0u;
    \\const float inv_t = fparams[0];
    \\const float top_p = fparams[1];
    \\const float lmp = fparams[2];
    \\const uint top_k = uparams[0];
    \\const bool do_m = uparams[1] != 0u;
    \\const uint draft_q_rows = uparams[2];
    \\const uint total_rows = uparams[3];
    \\const bool do_k = top_k > 0u && top_k < uint(V);
    \\const bool do_p = top_p < 1.0f;
    \\const bool is_stoch = row < draft_q_rows;
    \\const uint tid = sg * 32u + lane;
    \\const device T* v_row = v_logits + size_t(row) * V;
    \\const device T* d_row = is_stoch ? (d_logits + size_t(row) * V) : v_row;
    \\const bool v4v = ((size_t(row) * uint(V)) & 3u) == 0u && ((ulong(v_row) & (ulong(sizeof(vec<T, 4>)) - 1u)) == 0u);
    \\const bool v4d = is_stoch && ((size_t(row) * uint(V)) & 3u) == 0u && ((ulong(d_row) & (ulong(sizeof(vec<T, 4>)) - 1u)) == 0u);
    \\const device T* vx = v_row + i0;
    \\const device T* dx = is_stoch ? (d_row + i0) : vx;
    \\const uint d_id = draft_ids[row];
    \\const uint ak0 = keys[row * 6u + 0u], ak1 = keys[row * 6u + 1u];
    \\const uint rk0 = keys[row * 6u + 2u], rk1 = keys[row * 6u + 3u];
    \\const uint bk0 = keys[row * 6u + 4u], bk1 = keys[row * 6u + 5u];
    \\threadgroup uint sd_p[1056];
    \\threadgroup uint (*pu)[33] = (threadgroup uint (*)[33])sd_p;
    \\threadgroup float (*pf)[33] = (threadgroup float (*)[33])sd_p;
    \\threadgroup uint su[4];
    \\threadgroup float sf[2];
    \\threadgroup float psf[64];
    \\threadgroup uint* pi = (threadgroup uint*)psf;
    \\threadgroup float* ps_z = psf + 32u;
    \\threadgroup float psr[32];
    \\threadgroup float* ps_z2 = psr;
    \\threadgroup float ps_zc[32];
    \\threadgroup float ps_z2c[32];
    \\threadgroup uint* ci2 = sd_p;
    \\threadgroup uint ck[SD_CACHE];
    \\threadgroup float ce2[SD_CACHE];
    \\threadgroup float pfc[32][32];
    \\
    \\float m_p = -INFINITY, inv_z_p = 0.0f;
    \\uint last_k_p = 0u, last_i_p = 0u;
    \\float m_q = -INFINITY, inv_z_q = 0.0f;
    \\uint last_k_q = 0u, last_i_q = 0u;
    \\
    \\const uint n_sides = is_stoch ? 2u : 1u;
    \\for (uint side = 0u; side < n_sides; ++side) {
    \\  const device T* x = (side == 0u) ? vx : dx;
    \\  const device T* row_x = (side == 0u) ? v_row : d_row;
    \\  const bool v4 = (side == 0u) ? v4v : v4d;
    \\  float m = -INFINITY;
    \\  {
    \\    float s = -INFINITY;
    \\    if (v4) {
    \\      for (uint j = tid * 4u; j + 3u < uint(V); j += uint(TG) * 4u) {
    \\        const vec<T, 4> q = *(const device vec<T, 4>*)(row_x + j);
    \\        s = metal::max(s, sushi_draw_val(float(q.x) * inv_t));
    \\        s = metal::max(s, sushi_draw_val(float(q.y) * inv_t));
    \\        s = metal::max(s, sushi_draw_val(float(q.z) * inv_t));
    \\        s = metal::max(s, sushi_draw_val(float(q.w) * inv_t));
    \\      }
    \\      for (uint j = (uint(V) & ~3u) + tid; j < uint(V); j += uint(TG)) s = metal::max(s, sushi_draw_val(float(row_x[j]) * inv_t));
    \\    } else {
    \\      for (uint j = tid; j < uint(V); j += uint(TG)) s = metal::max(s, sushi_draw_val(float(row_x[j]) * inv_t));
    \\    }
    \\    s = metal::simd_max(s);
    \\    if (lane == 0u) pf[sg][32] = s;
    \\    SD_BARRIER;
    \\    for (uint g = 0u; g < NSG; ++g) m = metal::max(m, pf[g][32]);
    \\    SD_BARRIER;
    \\  }
    \\  float f_m = -INFINITY, f_inv_z = 0.0f;
    \\  uint f_last_k = 0u, f_last_i = 0u;
    \\  if (m > -INFINITY) {
    \\    if (!do_k && !do_p && !do_m) {
    \\      float lz_s = 0.0f, lz_c = 0.0f;
    \\      SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
    \\        if (v > -INFINITY) sushi_neumaier_add(lz_s, lz_c, metal::precise::exp(v - m));
    \\      });
    \\      sushi_neumaier_simd(lz_s, lz_c);
    \\      if (lane == 0u) { ps_z[sg] = lz_s; ps_zc[sg] = lz_c; }
    \\      SD_BARRIER;
    \\      float z_s = 0.0f, z_c = 0.0f;
    \\      for (uint g = 0u; g < NSG; ++g) {
    \\        sushi_neumaier_add(z_s, z_c, ps_z[g]);
    \\        sushi_neumaier_add(z_s, z_c, ps_zc[g]);
    \\      }
    \\      const float z_tot = z_s + z_c;
    \\      SD_BARRIER;
    \\      f_m = m;
    \\      f_inv_z = (z_tot > 0.0f) ? (1.0f / z_tot) : 0.0f;
    \\      f_last_k = 0u;
    \\      f_last_i = 0xFFFFFFFFu;
    \\    } else {
    \\      uint route = 2u;
    \\      if (do_k || do_p) {
    \\        sushi_draw_counts lc = {};
    \\        if (v4) {
    \\          for (uint j = tid * 4u; j + 3u < uint(V); j += uint(TG) * 4u) {
    \\            const vec<T, 4> q = *(const device vec<T, 4>*)(row_x + j);
    \\            { const float v = sushi_draw_val(float(q.x) * inv_t); if (v > -INFINITY) lc[sushi_draw_bin(m, v)] += 1u; }
    \\            { const float v = sushi_draw_val(float(q.y) * inv_t); if (v > -INFINITY) lc[sushi_draw_bin(m, v)] += 1u; }
    \\            { const float v = sushi_draw_val(float(q.z) * inv_t); if (v > -INFINITY) lc[sushi_draw_bin(m, v)] += 1u; }
    \\            { const float v = sushi_draw_val(float(q.w) * inv_t); if (v > -INFINITY) lc[sushi_draw_bin(m, v)] += 1u; }
    \\          }
    \\          for (uint j = (uint(V) & ~3u) + tid; j < uint(V); j += uint(TG)) {
    \\            const float v = sushi_draw_val(float(row_x[j]) * inv_t);
    \\            if (v > -INFINITY) lc[sushi_draw_bin(m, v)] += 1u;
    \\          }
    \\        } else {
    \\          for (uint j = tid; j < uint(V); j += uint(TG)) {
    \\            const float v = sushi_draw_val(float(row_x[j]) * inv_t);
    \\            if (v > -INFINITY) lc[sushi_draw_bin(m, v)] += 1u;
    \\          }
    \\        }
    \\        for (uint d = 0u; d < 32u; ++d) { const uint c = metal::simd_sum(lc[d]); if (lane == 0u) pu[sg][d] = c; }
    \\        SD_BARRIER;
    \\        if (sg == 0u) {
    \\          uint c = 0u;
    \\          for (uint g = 0u; g < NSG; ++g) c += pu[g][lane];
    \\          const uint cc = metal::simd_prefix_exclusive_sum(c) + c;
    \\          const float lo = lane < 31u ? float(c) * metal::precise::exp(-float(lane + 1u)) : 0.0f;
    \\          const float up = float(c) * metal::precise::exp(-float(lane));
    \\          const float head = metal::simd_prefix_exclusive_sum(lo) + lo;
    \\          const float all = metal::simd_sum(up);
    \\          const float tail = all - (metal::simd_prefix_exclusive_sum(up) + up);
    \\          const float p = metal::max(top_p, 1.17549435e-38f);
    \\          const bool enough = do_k ? cc >= top_k : head * (1.0f - p) >= p * (tail * 1.001f + all * 1e-6f);
    \\          const uint cut = metal::simd_min(enough ? lane : 0xFFu);
    \\          const uint total = metal::simd_sum(lane == cut ? cc : 0u);
    \\          if (lane == 0u) { su[0] = cut; su[1] = total; }
    \\        }
    \\        SD_BARRIER;
    \\        const uint cut = su[0];
    \\        const uint total = su[1];
    \\        route = (cut < 31u && total > 0u && total <= SD_CAP) ? 1u : 2u;
    \\        if (route == 1u) {
    \\          uint mine = 0u;
    \\          for (uint d = 0u; d <= cut; ++d) mine += lc[d];
    \\          const uint pre = metal::simd_prefix_exclusive_sum(mine);
    \\          const uint tot = metal::simd_sum(mine);
    \\          if (lane == 0u) pu[sg][32] = tot;
    \\          SD_BARRIER;
    \\          uint at = pre;
    \\          for (uint g = 0u; g < sg; ++g) at += pu[g][32];
    \\          SD_BARRIER;
    \\          float rest_s = 0.0f, rest_c = 0.0f;
    \\          SD_FOREACH_V4(row_x, V, tid, uint(TG), v4, v, id_, {
    \\            if (v > -INFINITY) {
    \\              if (sushi_draw_bin(m, v) <= cut) { SD_APPEND(id_); }
    \\              else if (!do_k) sushi_neumaier_add(rest_s, rest_c, metal::precise::exp(v - m));
    \\            }
    \\          });
    \\          sushi_neumaier_simd(rest_s, rest_c);
    \\          if (lane == 0u) { ps_z[sg] = rest_s; ps_zc[sg] = rest_c; }
    \\          SD_BARRIER;
    \\          const uint t = sg * 32u + lane;
    \\          const bool have = t < total;
    \\          const uint it = have ? ci2[t] : 0u;
    \\          const uint kt = have ? SD_KEY(t, it) : 0u;
    \\          uint rank = 0u;
    \\          uint tie_before = 0u;
    \\          float s_gt = 0.0f, s_gt_c = 0.0f;
    \\          if (have) for (uint q = 0u; q < total; ++q) {
    \\            const uint kq = SD_KEY(q, ci2[q]);
    \\            if (kq > kt) {
    \\              ++rank;
    \\              if (do_p) sushi_neumaier_add(s_gt, s_gt_c, SD_MASS(q, ci2[q]));
    \\            } else if (kq == kt && ci2[q] < it) {
    \\              ++rank;
    \\              if (do_p) ++tie_before;
    \\            }
    \\          }
    \\          const float above = (have && do_p) ? ((s_gt + s_gt_c) + float(tie_before) * SD_MASS(t, it)) : 0.0f;
    \\          const bool ink = have && (!do_k || rank < top_k);
    \\          float zs = 0.0f;
    \\          if (do_p) {
    \\            float ss = ink ? SD_MASS(t, it) : 0.0f, sc = 0.0f;
    \\            sushi_neumaier_simd(ss, sc);
    \\            if (lane == 0u) { ps_z2[sg] = ss; ps_z2c[sg] = sc; }
    \\            SD_BARRIER;
    \\            float z_sum = 0.0f, z_comp = 0.0f;
    \\            for (uint g = 0u; g < NSG; ++g) {
    \\              sushi_neumaier_add(z_sum, z_comp, ps_z2[g]);
    \\              sushi_neumaier_add(z_sum, z_comp, ps_z2c[g]);
    \\            }
    \\            if (!do_k) for (uint g = 0u; g < NSG; ++g) {
    \\              sushi_neumaier_add(z_sum, z_comp, ps_z[g]);
    \\              sushi_neumaier_add(z_sum, z_comp, ps_zc[g]);
    \\            }
    \\            zs = z_sum + z_comp;
    \\          }
    \\          SD_BARRIER;
    \\          const bool keep = ink && (!do_p || above < metal::max(top_p, 1.17549435e-38f) * zs) && (!do_m || sushi_draw_unkey(kt) - m >= lmp);
    \\          const float kz = metal::simd_sum(keep ? SD_MASS(t, it) : 0.0f);
    \\          const uint mr1 = metal::simd_max(keep ? (rank + 1u) : 0u);
    \\          if (lane == 0u) { pf[sg][32] = kz; pi[sg] = mr1; }
    \\          SD_BARRIER;
    \\          float z_tot = 0.0f;
    \\          uint max_r1 = 0u;
    \\          for (uint g = 0u; g < NSG; ++g) {
    \\            z_tot += pf[g][32];
    \\            max_r1 = metal::max(max_r1, pi[g]);
    \\          }
    \\          if (sg == 0u && lane == 0u) { su[0] = 0xFFFFFFFFu; su[1] = 0u; }
    \\          SD_BARRIER;
    \\          if (keep && (rank + 1u) == max_r1) { su[0] = kt; su[1] = it; }
    \\          SD_BARRIER;
    \\          f_m = m;
    \\          f_inv_z = (z_tot > 0.0f) ? (1.0f / z_tot) : 0.0f;
    \\          f_last_k = su[0];
    \\          f_last_i = su[1];
    \\        }
    \\      }
    \\      if (route != 1u) {
    \\        uint kth = 0u, tk = 0u, base_k = 0u;
    \\        if (do_k) {
    \\          uint above = 0u;
    \\          for (uint r = 0u; r < 7u; ++r) {
    \\            const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r);
    \\            sushi_draw_counts bins = {};
    \\            if (v4) {
    \\              for (uint j = tid * 4u; j + 3u < uint(V); j += uint(TG) * 4u) {
    \\                const vec<T, 4> q = *(const device vec<T, 4>*)(row_x + j);
    \\                { const uint k = sushi_draw_key(sushi_draw_val(float(q.x) * inv_t));
    \\                  if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u; }
    \\                { const uint k = sushi_draw_key(sushi_draw_val(float(q.y) * inv_t));
    \\                  if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u; }
    \\                { const uint k = sushi_draw_key(sushi_draw_val(float(q.z) * inv_t));
    \\                  if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u; }
    \\                { const uint k = sushi_draw_key(sushi_draw_val(float(q.w) * inv_t));
    \\                  if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u; }
    \\              }
    \\              for (uint j = (uint(V) & ~3u) + tid; j < uint(V); j += uint(TG)) {
    \\                const uint k = sushi_draw_key(sushi_draw_val(float(row_x[j]) * inv_t));
    \\                if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u;
    \\              }
    \\            } else {
    \\              for (uint j = tid; j < uint(V); j += uint(TG)) {
    \\                const uint k = sushi_draw_key(sushi_draw_val(float(row_x[j]) * inv_t));
    \\                if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u;
    \\              }
    \\            }
    \\            for (uint d = 0u; d < nb; ++d) { const uint c = metal::simd_sum(bins[d]); if (lane == 0u) pu[sg][d] = c; }
    \\            SD_BARRIER;
    \\            if (sg == 0u) {
    \\              uint t = 0u;
    \\              if (lane < nb) for (uint g = 0u; g < NSG; ++g) t += pu[g][nb - 1u - lane];
    \\              const uint exc = above + metal::simd_prefix_exclusive_sum(t);
    \\              const uint sel = metal::min(metal::simd_min((lane < nb && exc + t >= top_k) ? lane : 0xFFu), nb - 1u);
    \\              above = metal::simd_sum(lane == sel ? exc : 0u);
    \\              const uint eq = metal::simd_sum(lane == sel ? t : 0u);
    \\              if (lane == 0u) { su[0] = nb - 1u - sel; su[1] = above; su[2] = eq; }
    \\            }
    \\            SD_BARRIER;
    \\            kth |= su[0] << shift;
    \\          }
    \\          tk = top_k - su[1];
    \\          if (tk < su[2]) SD_BASE(base_k, k == kth, false);
    \\        }
    \\        const bool nuc = do_p;
    \\        uint tau = 0u, base_p = 0u;
    \\        float s_gt = 0.0f, e_tau = 0.0f, pz = 0.0f;
    \\        if (nuc) {
    \\          float above_s = 0.0f, above_c = 0.0f, lim = 0.0f;
    \\          for (uint r = 0u; r < 7u; ++r) {
    \\            const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r);
    \\            sushi_draw_masses bins = {};
    \\            sushi_draw_masses bins_c = {};
    \\            float zr_s = 0.0f, zr_c = 0.0f;
    \\            if (!do_k && v4) {
    \\              SD_FOREACH_V4(row_x, V, tid, uint(TG), true, v, id_, {
    \\                const uint k = sushi_draw_key(v);
    \\                if (v > -INFINITY && (r == 0u || (k >> up) == (tau >> up))) {
    \\                  const float e = metal::precise::exp(v - m);
    \\                  const uint b_ = (k >> shift) & (nb - 1u);
    \\                  float bs_ = bins[b_]; float bc_ = bins_c[b_];
    \\                  sushi_neumaier_add(bs_, bc_, e);
    \\                  bins[b_] = bs_; bins_c[b_] = bc_;
    \\                  if (r == 0u) sushi_neumaier_add(zr_s, zr_c, e);
    \\                }
    \\              });
    \\            } else {
    \\              uint ko = 0u;
    \\              for (uint j = 0u; j < n; ++j) {
    \\                const float v = SD_VAL(j);
    \\                const uint k = sushi_draw_key(v);
    \\                const bool ink = SD_INK;
    \\                if (ink && v > -INFINITY && (r == 0u || (k >> up) == (tau >> up))) {
    \\                  const float e = metal::precise::exp(v - m);
    \\                  const uint b_ = (k >> shift) & (nb - 1u);
    \\                  float bs_ = bins[b_]; float bc_ = bins_c[b_];
    \\                  sushi_neumaier_add(bs_, bc_, e);
    \\                  bins[b_] = bs_; bins_c[b_] = bc_;
    \\                  if (r == 0u) sushi_neumaier_add(zr_s, zr_c, e);
    \\                }
    \\              }
    \\            }
    \\            if (r == 0u) {
    \\              sushi_neumaier_simd(zr_s, zr_c);
    \\              if (lane == 0u) { ps_z[sg] = zr_s; ps_zc[sg] = zr_c; }
    \\            }
    \\            for (uint d = 0u; d < nb; ++d) {
    \\              float bs_ = bins[d], bc_ = bins_c[d];
    \\              sushi_neumaier_simd(bs_, bc_);
    \\              if (lane == 0u) { pf[sg][d] = bs_; pfc[sg][d] = bc_; }
    \\            }
    \\            SD_BARRIER;
    \\            if (sg == 0u) {
    \\              float t_s = 0.0f, t_c = 0.0f;
    \\              if (lane < nb) for (uint g = 0u; g < NSG; ++g) {
    \\                sushi_neumaier_add(t_s, t_c, pf[g][nb - 1u - lane]);
    \\                sushi_neumaier_add(t_s, t_c, pfc[g][nb - 1u - lane]);
    \\              }
    \\              if (r == 0u) {
    \\                if (lane == 0u) {
    \\                  float zs = 0.0f, zc = 0.0f;
    \\                  for (uint g = 0u; g < NSG; ++g) {
    \\                    sushi_neumaier_add(zs, zc, ps_z[g]);
    \\                    sushi_neumaier_add(zs, zc, ps_zc[g]);
    \\                  }
    \\                  lim = metal::max(top_p, 1.17549435e-38f) * (zs + zc);
    \\                }
    \\                lim = metal::simd_shuffle(lim, 0u);
    \\              }
    \\              float exc_s = above_s, exc_c = above_c;
    \\              for (uint q = 0u; q < nb; ++q) {
    \\                const float qs = metal::simd_shuffle(t_s, q);
    \\                const float qc = metal::simd_shuffle(t_c, q);
    \\                if (q < lane) {
    \\                  sushi_neumaier_add(exc_s, exc_c, qs);
    \\                  sushi_neumaier_add(exc_s, exc_c, qc);
    \\                }
    \\              }
    \\              float inc_s = exc_s, inc_c = exc_c;
    \\              sushi_neumaier_add(inc_s, inc_c, t_s);
    \\              sushi_neumaier_add(inc_s, inc_c, t_c);
    \\              const uint sel = metal::min(metal::simd_min((lane < nb && (inc_s + inc_c) >= lim) ? lane : 0xFFu), nb - 1u);
    \\              above_s = metal::simd_shuffle(exc_s, sel);
    \\              above_c = metal::simd_shuffle(exc_c, sel);
    \\              if (lane == 0u) { su[0] = nb - 1u - sel; sf[0] = above_s + above_c; sf[1] = lim; }
    \\            }
    \\            SD_BARRIER;
    \\            tau |= su[0] << shift;
    \\          }
    \\          s_gt = sf[0];
    \\          pz = sf[1];
    \\          e_tau = metal::precise::exp(sushi_draw_unkey(tau) - m);
    \\          SD_BASE(base_p, ink && k == tau, true);
    \\        }
    \\        uint ko = 0u, po = 0u;
    \\        float lz = 0.0f;
    \\        uint lk = 0xFFFFFFFFu;
    \\        uint li = 0u;
    \\        for (uint j = 0u; j < n; ++j) {
    \\          const float v = SD_VAL(j);
    \\          const uint k = sushi_draw_key(v);
    \\          const bool ink = SD_INK;
    \\          const bool keep = ink && (!nuc || k > tau || (k == tau && s_gt + float(base_p + po++) * e_tau < pz)) && (!do_m || v - m >= lmp);
    \\          if (keep && v > -INFINITY) {
    \\            lz += metal::precise::exp(v - m);
    \\            const uint id = i0 + j;
    \\            if (k < lk || (k == lk && id > li)) { lk = k; li = id; }
    \\          }
    \\        }
    \\        const float sz = metal::simd_sum(lz);
    \\        const uint sk = metal::simd_min(lk);
    \\        const uint si = metal::simd_max(lk == sk ? li : 0u);
    \\        if (lane == 0u) { ps_z[sg] = sz; pu[sg][32] = sk; pi[sg] = si; }
    \\        SD_BARRIER;
    \\        float z_tot = 0.0f;
    \\        uint bk = 0xFFFFFFFFu;
    \\        uint bi_l = 0u;
    \\        for (uint g = 0u; g < NSG; ++g) {
    \\          z_tot += ps_z[g];
    \\          const uint gk = pu[g][32];
    \\          const uint gi = pi[g];
    \\          if (gk < bk || (gk == bk && gi > bi_l)) { bk = gk; bi_l = gi; }
    \\        }
    \\        SD_BARRIER;
    \\        f_m = m;
    \\        f_inv_z = (z_tot > 0.0f) ? (1.0f / z_tot) : 0.0f;
    \\        f_last_k = bk;
    \\        f_last_i = bi_l;
    \\      }
    \\    }
    \\  } else {
    \\    if (sg == 0u && lane == 0u) { SD_FALLBACK(su[0], row_x); }
    \\    SD_BARRIER;
    \\    f_last_i = su[0];
    \\  }
    \\  if (side == 0u) {
    \\    m_p = f_m; inv_z_p = f_inv_z; last_k_p = f_last_k; last_i_p = f_last_i;
    \\  } else {
    \\    m_q = f_m; inv_z_q = f_inv_z; last_k_q = f_last_k; last_i_q = f_last_i;
    \\  }
    \\  SD_BARRIER;
    \\}
    \\
    \\if (!is_stoch) {
    \\  float best_p = -INFINITY;
    \\  uint bi_p = 0xFFFFFFFFu;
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
    \\  if (sg == 0u && lane == 0u) {
    \\    float fb = -INFINITY;
    \\    uint fi = 0xFFFFFFFFu;
    \\    for (uint g = 0u; g < NSG; ++g) {
    \\      const float s = pf[g][32];
    \\      const uint c = pi[g];
    \\      if (c != 0xFFFFFFFFu && (fi == 0xFFFFFFFFu || s > fb || (s == fb && c < fi))) { fb = s; fi = c; }
    \\    }
    \\    const uint tok = (fi == 0xFFFFFFFFu) ? last_i_p : fi;
    \\    const bool is_pm = (row >= draft_q_rows) && (row + 1u < total_rows);
    \\    out[row * 2u + 0u] = (is_pm && tok == d_id) ? 1u : 0u;
    \\    out[row * 2u + 1u] = tok;
    \\  }
    \\  return;
    \\}
    \\
    \\if (sg == 0u && lane == 0u) {
    \\  const float p_d = (d_id < uint(V)) ? sushi_filter_prob(float(v_logits[size_t(row) * V + d_id]), d_id, inv_t, m_p, inv_z_p, last_k_p, last_i_p) : 0.0f;
    \\  const float q_d = (d_id < uint(V)) ? sushi_filter_prob(float(d_logits[size_t(row) * V + d_id]), d_id, inv_t, m_q, inv_z_q, last_k_q, last_i_q) : 0.0f;
    \\  const float u_acc = sushi_draw_unif(ak0, ak1);
    \\  const bool acc = (p_d > 0.0f) && (q_d <= 0.0f || u_acc * q_d <= p_d);
    \\  su[0] = acc ? 1u : 0u;
    \\}
    \\SD_BARRIER;
    \\if (su[0] != 0u) {
    \\  if (sg == 0u && lane == 0u) {
    \\    out[row * 2u + 0u] = 1u;
    \\    out[row * 2u + 1u] = d_id;
    \\  }
    \\  return;
    \\}
    \\
    \\// Rejected row: exact Gumbel-max sample from norm(max(0, P_r - Q_r)); defer P_r fallback scan unless residual is empty.
    \\SD_REJECT_RESIDUAL_AND_FALLBACK(v_row, d_row, v4v, v4d, m_p, inv_z_p, last_k_p, last_i_p, m_q, inv_z_q, last_k_q, last_i_q);
;
