if (threadgroup_position_in_grid.x == uint(q_shape[1])) {
#pragma clang fp contract(off)
  if (simdgroup_index_in_threadgroup != 0u || threadgroup_position_in_grid.z != 0u) return;
  const int l = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const int hc_mix = (2 + HC) * HC;
threadgroup float t_zr[64];
if (z_shape[1] == (hc_mix + 1) * (HC + 1)) {
  const device float* zp = z + size_t(l) * size_t(z_shape[1]);
  const device float* sp_row = zp + hc_mix * (HC + 1);
  float sq = 0.0f;
  for (int i = 0; i < HC; ++i) sq += sp_row[i];
  const float inv_rms = metal::precise::rsqrt(sq * sp_row[HC] + eps[0]);
  for (int m = int(lane); m < hc_mix; m += 32) {
    const device float* mp = zp + m * (HC + 1);
    float a = 0.0f;
    for (int i = 0; i < HC; ++i) a += mp[i];
    t_zr[m] = a * inv_rms + mp[HC];
  }
} else {
  const device float* zp = z + size_t(l) * hc_mix;
  for (int m = int(lane); m < hc_mix; m += 32) t_zr[m] = zp[m];
}
metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
const threadgroup float* zr = t_zr;
#define HC_SPLIT_PRE(i, v) pre[l * HC + (i)] = (v)
#define HC_SPLIT_POST(i, v) post[l * HC + (i)] = (v)
#define HC_SPLIT_COMB(i, v) comb[l * HC * HC + (i)] = (v)
const float e = eps[1];
if (lane < HC) {
  HC_SPLIT_PRE(lane, 1.0f / (1.0f + metal::precise::exp(-zr[lane])) + e);
  HC_SPLIT_POST(lane, 2.0f / (1.0f + metal::precise::exp(-zr[HC + lane])));
}
const bool act = lane < HC * HC;
const ushort a = act ? lane / HC : 0, b = act ? lane % HC : 0;
float v = zr[2 * HC + a * HC + b];
float mx = metal::simd_shuffle(v, a * HC);
for (ushort k = 1; k < HC; ++k) mx = metal::max(mx, metal::simd_shuffle(v, a * HC + k));
v = metal::precise::exp(v - mx);
float sm = 0.0f;
for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, a * HC + k);
v = v / sm + e;
for (int t = 0; t < 2 * ITERS - 1; ++t) {
  const bool rows = t % 2 == 1;
  sm = 0.0f;
  for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, rows ? a * HC + k : k * HC + b);
  v = v / (sm + e);
}
if (act) HC_SPLIT_COMB(lane, v);  return;
}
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
  float kv[V_CAP], dot = 0.0f;  if (t < nw) {
    const size_t rp_off = size_t((lo + t) % cap) * D + lane * V;
    if (V % 4 == 0) {
      #pragma clang loop unroll(full)
      for (int v = 0; v + 4 <= V_CAP; v += 4) {
        if (v + 4 > V) break;
        const float4 u = sushi_fc_ld4(ring, rp_off + v, KT_DT);
        kv[v] = u.x; kv[v + 1] = u.y; kv[v + 2] = u.z; kv[v + 3] = u.w;
      }
    } else {
      #pragma clang loop unroll(full)
      for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; kv[v] = sushi_fc_ld(ring, rp_off + v, KT_DT); }
    }
    #pragma clang loop unroll(full)
    for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; dot += qv[v] * kv[v]; }
  } else {
    const int c = topk[i * K + t - nw];
    if (c < 0 || c >= nc) continue;
    const device uchar* cp = ccodes + size_t(c) * (D / 2) + lane * (V / 2);
    const device uchar* sc_row = cscales + size_t(c) * (D / G);
    const float sc0 = (G >= V) ? scale_of(uint(sc_row[(lane * V) / G]), MODE) : 0.0f;
    if (V % 8 == 0) {
      #pragma clang loop unroll(full)
      for (int b = 0; b + 4 <= V_CAP / 2; b += 4) {
        if (b + 4 > V / 2) break;
        const uint word = *(const device uint*)(cp + b);
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          const int bi = b + j;
          const float sv = (G >= V) ? sc0 : scale_of(uint(sc_row[(lane * V + bi * 2) / G]), MODE);
          const uint byte = (word >> (j * 8)) & 0xffu;
          const float lv = E2M1[byte & 7u] * sv;
          const float hv = E2M1[(byte >> 4) & 7u] * sv;
          kv[2 * bi] = sushi_fc_round((byte & 8u) ? -lv : lv, KT_DT);
          kv[2 * bi + 1] = sushi_fc_round((byte & 128u) ? -hv : hv, KT_DT);
        }
      }
    } else {
      #pragma clang loop unroll(full)
      for (int b = 0; b < V_CAP / 2; ++b) {
        if (b >= V / 2) break;
        const float sv = (G >= V) ? sc0 : scale_of(uint(sc_row[(lane * V + b * 2) / G]), MODE);
        const uint byte = uint(cp[b]);
        const float lv = E2M1[byte & 7u] * sv;
        const float hv = E2M1[(byte >> 4) & 7u] * sv;
        kv[2 * b] = sushi_fc_round((byte & 8u) ? -lv : lv, KT_DT);
        kv[2 * b + 1] = sushi_fc_round((byte & 128u) ? -hv : hv, KT_DT);
      }
    }
    #pragma clang loop unroll(full)
    for (int v = 0; v < V_CAP; ++v) { if (v >= V) break; dot += qv[v] * kv[v]; }
  }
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
  sushi_fc_st(out, dsv41_head_at(i, h, H, meta[1], OG) * D + d, ov, OT_DT);
}