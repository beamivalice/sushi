#pragma clang fp contract(off)
const uint role = threadgroup_position_in_grid.x;
const int l = threadgroup_position_in_grid.y;
const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int D = x_shape[2], N = fn_shape[1];
#ifdef SUSHI_METALLIB
constexpr int HC_CAP = 4;
constexpr int ND_CAP = 32;
#else
constexpr int HC_CAP = HC;
constexpr int ND_CAP = ND;
#endif
threadgroup float t_a[32], t_b[32];
const size_t x_row = size_t(l) * HC * D;
float v[HC_CAP][ND_CAP];
threadgroup float t_pre[HC_CAP], t_post[HC_CAP], t_comb[HC_CAP * HC_CAP];
#define HC_PRE(j) t_pre[(j)]
#define HC_POST(i) t_post[(i)]
#define HC_COMB(j, i) t_comb[(j) * HC + (i)]
#define HC_SPLIT_PRE(i, v) t_pre[(i)] = (v)
#define HC_SPLIT_POST(i, v) t_post[(i)] = (v)
#define HC_SPLIT_COMB(i, v) t_comb[(i)] = (v)
if (sg == 0) {
  const device float* zr = za + l * ((2 + HC) * HC);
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
if (act) HC_SPLIT_COMB(lane, v);}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
for (int c = 0; c < ND_CAP; ++c) {
  if (c >= ND) break;
  const int d = int(tid) + c * TG;
  #pragma clang loop unroll(full)
  for (int i = 0; i < HC_CAP; ++i) { if (i >= HC) break; v[i][c] = 0.0f; }  if (d < D) {
    float sv[HC_CAP];
    #pragma clang loop unroll(full)
    for (int j = 0; j < HC_CAP; ++j) { if (j >= HC) break; sv[j] = sushi_fc_ld(x, x_row + size_t(j) * D + d, T_DT); }
    const float yv = sushi_fc_ld(y, size_t(l) * D + d, T_DT);
    #pragma clang loop unroll(full)
    for (int i = 0; i < HC_CAP; ++i) {
      if (i >= HC) break;
      float acc = 0.0f;
      #pragma clang loop unroll(full)
      for (int j = 0; j < HC_CAP; ++j) { if (j >= HC) break; acc = metal::fma(HC_COMB(j, i), sv[j], acc); }
      const float o = sushi_fc_round(metal::fma(HC_POST(i), yv, acc), T_DT);
      v[i][c] = o;
      if (role == 0) sushi_fc_st(x1, (size_t(l) * HC + i) * D + d, o, T_DT);
    }
  }
}if (role == 0) {
  float cp[HC_CAP];
  #pragma clang loop unroll(full)
  for (int j = 0; j < HC_CAP; ++j) { if (j >= HC) break; cp[j] = HC_PRE(j); }
  float ss = 0.0f;
  float hv[ND_CAP];
  #pragma clang loop unroll(full)
  for (int c = 0; c < ND_CAP; ++c) {
    if (c >= ND) break;
    float h = 0.0f;
    #pragma clang loop unroll(full)
    for (int j = 0; j < HC_CAP; ++j) { if (j >= HC) break; h += cp[j] * v[j][c]; }
    hv[c] = sushi_fc_round(h, T_DT);
    ss += hv[c] * hv[c];
  }
  ss = metal::simd_sum(ss);
  if (lane == 0) t_a[sg] = ss;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int g = 0; g < TG / 32; ++g) tot += t_a[g];
  const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
  #pragma clang loop unroll(full)
  for (int c = 0; c < ND_CAP; ++c) {
    if (c >= ND) break;
    const int d = int(tid) + c * TG;
    if (d < D) sushi_fc_st(h_out, size_t(l) * D + d, dsv41_fc_mul(sushi_fc_ld(w, d, T_DT), sushi_fc_round(hv[c] * inv, T_DT), T_DT), T_DT);
  }
  return;
}
const int m = int(role) - 1;
const device float* fr = fn + size_t(m) * N;
float dd = 0.0f, sq = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < HC_CAP; ++i) {
  if (i >= HC) break;
  #pragma clang loop unroll(full)
  for (int c = 0; c < ND_CAP; ++c) {
    if (c >= ND) break;
    const int d = int(tid) + c * TG;
    const float u = v[i][c];
    if (d < D) dd = metal::fma(u, fr[i * D + d], dd);
    sq = metal::fma(u, u, sq);
  }
}
dd = metal::simd_sum(dd); sq = metal::simd_sum(sq);
if (lane == 0) { t_a[sg] = dd; t_b[sg] = sq; }
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (tid == 0) {
  float a = 0.0f, b = 0.0f;
  for (int g = 0; g < TG / 32; ++g) { a += t_a[g]; b += t_b[g]; }
  z[l * ((2 + HC) * HC) + m] = a * metal::precise::rsqrt(b / float(N) + eps[0]) * scale[sushi_scale_at(m, HC)] + base[m];
}