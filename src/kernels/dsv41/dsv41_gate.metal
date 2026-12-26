const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int e0 = int(threadgroup_position_in_grid.x);
const int n_tgs = int(threadgroups_per_grid.x);
const int L = x_shape[0], E = w_shape[0], D = w_shape[1];
if (e0 >= E || L <= 0) return;
// The SGS simdgroups split K so D=5120 needs only ceil(D / (32*SGS*8)) vector steps per
// lane (5 at SGS=4). For L > 1, each TG caps grid width <= 384 (grid-stride over experts)
// and walks all L rows in 8-row register tiles so w[e] is fetched once from DRAM instead of
// ceil(L/8) times. Double-buffered t_part lets consecutive tiles share 1 barrier per tile.
const int k0 = int(sg) * 256;
threadgroup float t_part[2][4][8];
// Keep the original bfloat4 alignment for views while loading eight elements.
auto load8 = [](const device uint8_t* p, size_t i, int dt, thread float4& lo, thread float4& hi) {
  if (dt == SUSHI_DT_BF16) {
    typedef uint4 Load __attribute__((aligned(8)));
    const uint4 v = *(const device Load*)(p + i * 2);
    lo = float4(as_type<metal::vec<bfloat16_t, 4>>(v.xy));
    hi = float4(as_type<metal::vec<bfloat16_t, 4>>(v.zw));
  } else {
    lo = sushi_fc_ld4(p, i, dt);
    hi = sushi_fc_ld4(p, i + 4, dt);
  }
};
auto fma8 = [](float acc, float4 x0, float4 x1, float4 w0, float4 w1) {
  acc = metal::fma(x0.x, w0.x, acc);
  acc = metal::fma(x0.y, w0.y, acc);
  acc = metal::fma(x0.z, w0.z, acc);
  acc = metal::fma(x0.w, w0.w, acc);
  acc = metal::fma(x1.x, w1.x, acc);
  acc = metal::fma(x1.y, w1.y, acc);
  acc = metal::fma(x1.z, w1.z, acc);
  acc = metal::fma(x1.w, w1.w, acc);
  return acc;
};
int tile = 0;
if (L == 1) {
  for (int e = e0; e < E; e += n_tgs) {
    const int buf = tile & 1;
    ++tile;
    const size_t w_row = size_t(e) * D;
    float acc = 0.0f;
    for (int k = k0 + int(lane) * 8; k < D; k += SGS * 256) {
      float4 x0, x1, w0, w1;
      load8(x, size_t(k), XT_DT, x0, x1);
      load8(w, w_row + size_t(k), WT_DT, w0, w1);
      acc = fma8(acc, x0, x1, w0, w1);
    }
    acc = metal::simd_sum(acc);
    if (lane == 0u) t_part[buf][sg][0] = acc;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
      logits[e] = t_part[buf][0][0] + t_part[buf][1][0] + t_part[buf][2][0] + t_part[buf][3][0];
    }
  }
  return;
}
const size_t D_sz = size_t(D);
for (int e = e0; e < E; e += n_tgs) {
  const size_t w_row = size_t(e) * D_sz;
  for (int l0 = 0; l0 < L; l0 += 8) {
    const int nr = metal::min(8, L - l0);
    const int buf = tile & 1;
    ++tile;
    const size_t x_tile = size_t(l0) * D_sz;
    if (nr == 8) {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
      for (int k = k0 + int(lane) * 8; k < D; k += SGS * 256) {
        float4 w0, w1, x0, x1;
        load8(w, w_row + size_t(k), WT_DT, w0, w1);
        size_t xo = x_tile + size_t(k);
        load8(x, xo, XT_DT, x0, x1); a0 = fma8(a0, x0, x1, w0, w1); xo += D_sz;
        load8(x, xo, XT_DT, x0, x1); a1 = fma8(a1, x0, x1, w0, w1); xo += D_sz;
        load8(x, xo, XT_DT, x0, x1); a2 = fma8(a2, x0, x1, w0, w1); xo += D_sz;
        load8(x, xo, XT_DT, x0, x1); a3 = fma8(a3, x0, x1, w0, w1); xo += D_sz;
        load8(x, xo, XT_DT, x0, x1); a4 = fma8(a4, x0, x1, w0, w1); xo += D_sz;
        load8(x, xo, XT_DT, x0, x1); a5 = fma8(a5, x0, x1, w0, w1); xo += D_sz;
        load8(x, xo, XT_DT, x0, x1); a6 = fma8(a6, x0, x1, w0, w1); xo += D_sz;
        load8(x, xo, XT_DT, x0, x1); a7 = fma8(a7, x0, x1, w0, w1);
      }
      { const float v = metal::simd_sum(a0); if (lane == 0u) t_part[buf][sg][0] = v; }
      { const float v = metal::simd_sum(a1); if (lane == 0u) t_part[buf][sg][1] = v; }
      { const float v = metal::simd_sum(a2); if (lane == 0u) t_part[buf][sg][2] = v; }
      { const float v = metal::simd_sum(a3); if (lane == 0u) t_part[buf][sg][3] = v; }
      { const float v = metal::simd_sum(a4); if (lane == 0u) t_part[buf][sg][4] = v; }
      { const float v = metal::simd_sum(a5); if (lane == 0u) t_part[buf][sg][5] = v; }
      { const float v = metal::simd_sum(a6); if (lane == 0u) t_part[buf][sg][6] = v; }
      { const float v = metal::simd_sum(a7); if (lane == 0u) t_part[buf][sg][7] = v; }
    } else if (nr == 1) {
      float a0 = 0.0f;
      for (int k = k0 + int(lane) * 8; k < D; k += SGS * 256) {
        float4 w0, w1, x0, x1;
        load8(w, w_row + size_t(k), WT_DT, w0, w1);
        load8(x, x_tile + size_t(k), XT_DT, x0, x1);
        a0 = fma8(a0, x0, x1, w0, w1);
      }
      { const float v = metal::simd_sum(a0); if (lane == 0u) t_part[buf][sg][0] = v; }
    } else if (nr <= 4) {
      const size_t s2 = nr > 2 ? D_sz : 0;
      const size_t s3 = nr > 3 ? D_sz : 0;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      for (int k = k0 + int(lane) * 8; k < D; k += SGS * 256) {
        float4 w0, w1, x0, x1;
        load8(w, w_row + size_t(k), WT_DT, w0, w1);
        size_t xo = x_tile + size_t(k);
        load8(x, xo, XT_DT, x0, x1); a0 = fma8(a0, x0, x1, w0, w1); xo += D_sz;
        load8(x, xo, XT_DT, x0, x1); a1 = fma8(a1, x0, x1, w0, w1); xo += s2;
        load8(x, xo, XT_DT, x0, x1); a2 = fma8(a2, x0, x1, w0, w1); xo += s3;
        load8(x, xo, XT_DT, x0, x1); a3 = fma8(a3, x0, x1, w0, w1);
      }
      { const float v = metal::simd_sum(a0); if (lane == 0u) t_part[buf][sg][0] = v; }
      { const float v = metal::simd_sum(a1); if (lane == 0u) t_part[buf][sg][1] = v; }
      { const float v = metal::simd_sum(a2); if (lane == 0u) t_part[buf][sg][2] = v; }
      { const float v = metal::simd_sum(a3); if (lane == 0u) t_part[buf][sg][3] = v; }
    } else {
      const size_t s5 = nr > 5 ? D_sz : 0;
      const size_t s6 = nr > 6 ? D_sz : 0;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f;
      for (int k = k0 + int(lane) * 8; k < D; k += SGS * 256) {
        float4 w0, w1, x0, x1;
        load8(w, w_row + size_t(k), WT_DT, w0, w1);
        size_t xo = x_tile + size_t(k);
        load8(x, xo, XT_DT, x0, x1); a0 = fma8(a0, x0, x1, w0, w1); xo += D_sz;
        load8(x, xo, XT_DT, x0, x1); a1 = fma8(a1, x0, x1, w0, w1); xo += D_sz;
        load8(x, xo, XT_DT, x0, x1); a2 = fma8(a2, x0, x1, w0, w1); xo += D_sz;
        load8(x, xo, XT_DT, x0, x1); a3 = fma8(a3, x0, x1, w0, w1); xo += D_sz;
        load8(x, xo, XT_DT, x0, x1); a4 = fma8(a4, x0, x1, w0, w1); xo += s5;
        load8(x, xo, XT_DT, x0, x1); a5 = fma8(a5, x0, x1, w0, w1); xo += s6;
        load8(x, xo, XT_DT, x0, x1); a6 = fma8(a6, x0, x1, w0, w1);
      }
      { const float v = metal::simd_sum(a0); if (lane == 0u) t_part[buf][sg][0] = v; }
      { const float v = metal::simd_sum(a1); if (lane == 0u) t_part[buf][sg][1] = v; }
      { const float v = metal::simd_sum(a2); if (lane == 0u) t_part[buf][sg][2] = v; }
      { const float v = metal::simd_sum(a3); if (lane == 0u) t_part[buf][sg][3] = v; }
      { const float v = metal::simd_sum(a4); if (lane == 0u) t_part[buf][sg][4] = v; }
      { const float v = metal::simd_sum(a5); if (lane == 0u) t_part[buf][sg][5] = v; }
      { const float v = metal::simd_sum(a6); if (lane == 0u) t_part[buf][sg][6] = v; }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (sg == 0u && lane < uint(nr)) {
      logits[size_t(l0 + int(lane)) * E + e] = t_part[buf][0][lane] + t_part[buf][1][lane] + t_part[buf][2][lane] + t_part[buf][3][lane];
    }
  }
}
