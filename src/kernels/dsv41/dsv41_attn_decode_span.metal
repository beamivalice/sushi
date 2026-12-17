const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int i = threadgroup_position_in_grid.y, h = threadgroup_position_in_grid.x;
const int p0 = meta[0], K = meta[2], window = meta[3], cap = meta[4], nc = meta[5];
const int H = q_shape[1];
const int V = D / 32;
#ifdef SUSHI_METALLIB
constexpr int D_CAP = 512, V_CAP = D_CAP / 32;
#else
constexpr int D_CAP = D, V_CAP = V;
#endif
const int pos = p0 + i;
const int lo = metal::max(0, pos - window + 1);
const int nw = pos - lo + 1;
float qv[V_CAP], acc[V_CAP];
#pragma clang loop unroll(full)
for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; qv[v] = sushi_fc_ld(q, (size_t(i) * H + h) * D + lane * V + v, QT_DT); acc[v] = 0.0f; }
float mx = -INFINITY, den = 0.0f;
const float scale = scal[0];
const int Ki = meta[6] > 0 ? metal::min(K, (pos + 1) / meta[6]) : K;
const int S = int(threadgroups_per_grid.z), sp = threadgroup_position_in_grid.z, chunk = (nw + Ki + S - 1) / S;
const int t_lo = sp * chunk, t_hi = metal::min(nw + Ki, t_lo + chunk);
for (int t = t_lo + sg; t < t_hi; t += NSG) {
  float kv[V_CAP], dot = 0.0f;  const device uint8_t* row_buf = (t < nw) ? ring : comp;
  size_t row_off;
  if (t < nw) row_off = size_t((lo + t) % cap) * D;
  else {
    const int c = topk[i * K + t - nw];
    if (c < 0 || c >= nc) continue;
    row_off = size_t(c) * D;
  }
  const size_t rp_off = row_off + lane * V;
  if (V % 4 == 0) {
    #pragma clang loop unroll(full)
    for (int v = 0; v + 4 <= V_CAP; v += 4) {
      if (v + 4 > V) break;
      const float4 u = sushi_fc_ld4(row_buf, rp_off + v, KT_DT);
      kv[v] = u.x; kv[v + 1] = u.y; kv[v + 2] = u.z; kv[v + 3] = u.w;
    }
  } else {
    #pragma clang loop unroll(full)
    for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; kv[v] = sushi_fc_ld(row_buf, rp_off + v, KT_DT); }
  }
  #pragma clang loop unroll(full)
  for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; dot += qv[v] * kv[v]; }
  const float s = metal::simd_sum(dot) * scale;
  if (!metal::isfinite(s)) continue;
  const float nm = metal::max(mx, s);
  const float corr = metal::precise::exp(mx - nm), p = metal::precise::exp(s - nm);
  den = den * corr + p;
  #pragma clang loop unroll(full)
  for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; acc[v] = acc[v] * corr + p * kv[v]; }
  mx = nm;
}
threadgroup float t_acc[NSG * D_CAP];
threadgroup float t_mx[NSG], t_den[NSG];
#pragma clang loop unroll(full)
for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; t_acc[sg * D + lane * V + v] = acc[v]; }
if (lane == 0) { t_mx[sg] = mx; t_den[sg] = den; }
threadgroup_barrier(metal::mem_flags::mem_threadgroup);const float sk_raw = sushi_fc_ld(sink, h, ST_DT);
const bool sk_fin = metal::isfinite(sk_raw);
float M = sk_fin ? sk_raw : -INFINITY;
for (int g = 0; g < NSG; ++g) if (t_den[g] > 0.0f && metal::isfinite(t_mx[g])) M = metal::max(M, t_mx[g]);
const bool m_fin = metal::isfinite(M);
float total = (sk_fin && m_fin) ? metal::precise::exp(sk_raw - M) : 0.0f;
float w[NSG];
for (int g = 0; g < NSG; ++g) {
  w[g] = (t_den[g] > 0.0f && m_fin && metal::isfinite(t_mx[g])) ? metal::precise::exp(t_mx[g] - M) : 0.0f;
  if (w[g] > 0.0f) total += t_den[g] * w[g];
}
for (int d = sg * 32 + lane; d < D; d += NSG * 32) {
  float o = 0.0f;
  for (int g = 0; g < NSG; ++g) if (w[g] > 0.0f) o += t_acc[g * D + d] * w[g];
  float ov = dsv41_unrope_fc(sushi_fc_round((total > 0.0f) ? (o / total) : 0.0f, OT_DT), d, p0 + i, freqs, RD, D, OT_DT);
  if (QAT != 0) ov = dsv41_fp8_store_fc(ov, OT_DT);
  sushi_fc_st(out, dsv41_head_at(meta[7] + i, h, H, meta[1], OG) * D + d, ov, OT_DT);
}