const uint lane = thread_index_in_simdgroup;
const int h = thread_position_in_grid.x / 32, l = thread_position_in_grid.y;
const int H = sink_shape[1];
const int wp = meta[0], window = meta[1], Wk = meta[2], K = meta[3];
const int N = Wk + K;
const float scale = scal[0];
const size_t rw = size_t(l) * H + h;
#ifdef SUSHI_METALLIB
constexpr int NJ_CAP = 32;
#else
constexpr int NJ_CAP = NJ;
#endif
float s[NJ_CAP];
float mx = -INFINITY;
#pragma clang loop unroll(full)
for (int j = 0; j < NJ_CAP; ++j) {
  if (j >= NJ) break;
  const int c = lane + 32 * j;
  float v = -INFINITY;
  if (c < Wk) { if (c <= wp + l && c + window > wp + l) v = scale * float(lw[rw * Wk + c]); }
  else if (c < N) { if (topk[size_t(l) * K + c - Wk] >= 0) v = scale * float(lc[rw * K + c - Wk]); }
  s[j] = v;
  mx = metal::max(mx, v);
}
mx = metal::simd_max(mx);
const float sk_raw = sushi_fc_ld(sink, h, ST_DT);
const bool sk_fin = metal::isfinite(sk_raw);
const float sk = sk_fin ? sk_raw : -INFINITY;
const float M = metal::max(mx, sk);
const bool m_fin = metal::isfinite(M);
float den = 0.0f;
#pragma clang loop unroll(full)
for (int j = 0; j < NJ_CAP; ++j) {
  if (j >= NJ) break;
  const float p = (m_fin && metal::isfinite(s[j])) ? metal::precise::exp(s[j] - M) : 0.0f;
  s[j] = p;
  den += p;
}
den = metal::simd_sum(den) + ((sk_fin && m_fin) ? metal::precise::exp(sk - M) : 0.0f);
const float inv = (den > 0.0f) ? (1.0f / den) : 0.0f;
#pragma clang loop unroll(full)
for (int j = 0; j < NJ_CAP; ++j) {
  if (j >= NJ) break;
  const int c = lane + 32 * j;
  if (c < Wk) pw[rw * Wk + c] = OT(s[j] * inv);
  else if (c < N) pc[rw * K + c - Wk] = OT(s[j] * inv);
}