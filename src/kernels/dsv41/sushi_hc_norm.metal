#pragma clang fp contract(off)
const int l = threadgroup_position_in_grid.y;
const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const int D = x_shape[2];
if (sg == 0) {
const uint lane = thread_index_in_simdgroup;
const device float* zr = z + l * ((2 + HC) * HC);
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
if (act) HC_SPLIT_COMB(lane, v);}
float cp[8];
for (int j = 0; j < HC; ++j) cp[j] = cpre[l * HC + j];
float ss = 0.0f;
for (int d = tid; d < D; d += TG) {
  float h = 0.0f;
  for (int j = 0; j < HC; ++j) h += cp[j] * sushi_fc_ld(x, (size_t(l) * HC + j) * D + d, T_DT);
  const float hb = sushi_fc_round(h, T_DT);
  sushi_fc_st(h_out, size_t(l) * D + d, hb, T_DT);
  ss += hb * hb;
}
threadgroup float t_s[32];
ss = metal::simd_sum(ss);
if (thread_index_in_simdgroup == 0) t_s[sg] = ss;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
float tot = 0.0f;
for (int g = 0; g < TG / 32; ++g) tot += t_s[g];
const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
for (int d = tid; d < D; d += TG) {
  const size_t o = size_t(l) * D + d;
  sushi_fc_st(h_out, o, dsv41_fc_mul(sushi_fc_ld(w, d, T_DT), sushi_fc_round(sushi_fc_ld(h_out, o, T_DT) * inv, T_DT), T_DT), T_DT);
}