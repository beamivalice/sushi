const int n = thread_position_in_grid.x, l = thread_position_in_grid.y;
const uint tid = thread_index_in_threadgroup, tgn = threads_per_threadgroup.x;
const int nb = codes_shape[0];
#ifdef SUSHI_METALLIB
constexpr int IH_CAP = 32;
constexpr int K_HALF = 64;
threadgroup float4 qs[IH_CAP * (K_HALF / 4)];
#else
constexpr int IH_CAP = IH;
constexpr int K_HALF = IHD < 64 ? IHD : 64;
threadgroup float4 qs[IH * (K_HALF / 4)];
#endif
const auto q_row = q + size_t(l) * IH * IHD;
const int k_len0 = IHD < K_HALF ? IHD : K_HALF;
const int k_vec0 = k_len0 >> 2;
for (uint k = tid; k < uint(IH * k_vec0); k += tgn) {
  const uint h = k / uint(k_vec0);
  const uint v = k % uint(k_vec0);
  qs[k] = dsv41_load_f4(q_row + size_t(h) * uint(IHD) + (v << 2));
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
const bool active = n < nb;
if (IHD <= K_HALF && !active) return;
float dots[IH_CAP];
#pragma clang loop unroll(full)
for (int h = 0; h < IH_CAP; ++h) { if (h >= IH) break; dots[h] = 0.0f; }
const auto kc = codes + size_t(n) * (IHD >> 1);
const auto ks = scales + size_t(n) * (IHD / G);
if (active) {
  const float sc0 = (G == 32 || G >= K_HALF) ? scale_of(uint(ks[0]), MODE) : 0.0f;
  const float sc1 = (G == 32 && k_len0 > 32) ? scale_of(uint(ks[1]), MODE) : sc0;
  for (int vj = 0; vj < k_vec0; ++vj) {
    const int j = vj << 2;
    const ushort p = dsv41_load_u16(kc + (vj << 1));
    const ushort4 nib = ushort4(p, ushort(p >> 4), ushort(p >> 8), ushort(p >> 12));
    const ushort4 mag = nib & ushort4(7u);
    const ushort4 lo = metal::select(ushort4(0x3800u) + (mag << ushort4(9u)), mag * ushort4(0x3800u), mag < ushort4(2u));
    const float4 e2m1 = float4(as_type<half4>(lo | ((nib & ushort4(8u)) << ushort4(12u))));
    float4 kv;
    if (G == 32) {
      kv = e2m1 * (vj < 8 ? sc0 : sc1);
    } else if (G >= K_HALF) {
      kv = e2m1 * sc0;
    } else if ((G & 3) == 0) {
      kv = e2m1 * scale_of(uint(ks[j / G]), MODE);
    } else {
      const float s01 = scale_of(uint(ks[j / G]), MODE);
      const float s23 = scale_of(uint(ks[(j + 2) / G]), MODE);
      kv = e2m1 * float4(s01, s01, s23, s23);
    }
    #pragma clang loop unroll(full)
    for (int h = 0; h < IH_CAP; ++h) {
      if (h >= IH) break;
      const float4 qv = qs[h * k_vec0 + vj];
      float d = dots[h];
      d = metal::fma(qv.x, kv.x, d);
      d = metal::fma(qv.y, kv.y, d);
      d = metal::fma(qv.z, kv.z, d);
      d = metal::fma(qv.w, kv.w, d);
      dots[h] = d;
    }
  }
}
if (IHD > K_HALF) {
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const int k_len1 = IHD - K_HALF;
  const int k_vec1 = k_len1 >> 2;
  for (uint k = tid; k < uint(IH * k_vec1); k += tgn) {
    const uint h = k / uint(k_vec1);
    const uint v = k % uint(k_vec1);
    qs[k] = dsv41_load_f4(q_row + size_t(h) * uint(IHD) + uint(K_HALF) + (v << 2));
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (!active) return;
  const float sc2 = (G == 32 || G >= K_HALF) ? scale_of(uint(ks[K_HALF / G]), MODE) : 0.0f;
  const float sc3 = (G == 32 && k_len1 > 32) ? scale_of(uint(ks[K_HALF / G + 1]), MODE) : sc2;
  for (int vj = 0; vj < k_vec1; ++vj) {
    const int j = K_HALF + (vj << 2);
    const ushort p = dsv41_load_u16(kc + (K_HALF >> 1) + (vj << 1));
    const ushort4 nib = ushort4(p, ushort(p >> 4), ushort(p >> 8), ushort(p >> 12));
    const ushort4 mag = nib & ushort4(7u);
    const ushort4 lo = metal::select(ushort4(0x3800u) + (mag << ushort4(9u)), mag * ushort4(0x3800u), mag < ushort4(2u));
    const float4 e2m1 = float4(as_type<half4>(lo | ((nib & ushort4(8u)) << ushort4(12u))));
    float4 kv;
    if (G == 32) {
      kv = e2m1 * (vj < 8 ? sc2 : sc3);
    } else if (G >= K_HALF) {
      kv = e2m1 * sc2;
    } else if ((G & 3) == 0) {
      kv = e2m1 * scale_of(uint(ks[j / G]), MODE);
    } else {
      const float s01 = scale_of(uint(ks[j / G]), MODE);
      const float s23 = scale_of(uint(ks[(j + 2) / G]), MODE);
      kv = e2m1 * float4(s01, s01, s23, s23);
    }
    #pragma clang loop unroll(full)
    for (int h = 0; h < IH_CAP; ++h) {
      if (h >= IH) break;
      const float4 qv = qs[h * k_vec1 + vj];
      float d = dots[h];
      d = metal::fma(qv.x, kv.x, d);
      d = metal::fma(qv.y, kv.y, d);
      d = metal::fma(qv.z, kv.z, d);
      d = metal::fma(qv.w, kv.w, d);
      dots[h] = d;
    }
  }
}
const float ws = wsc[0];
float s = 0.0f;
#pragma clang loop unroll(full)
#ifdef SUSHI_METALLIB
for (int h = 0; h < IH_CAP; ++h) { if (h >= IH) break; s = metal::fma(sushi_fc_ld(w, size_t(l) * IH + h, W_DT) * ws, metal::max(dots[h], 0.0f), s); }
#else
for (int h = 0; h < IH_CAP; ++h) { if (h >= IH) break; s = metal::fma(float(w[size_t(l) * IH + h]) * ws, metal::max(dots[h], 0.0f), s); }
#endif
const int seen = (meta[0] + l + 1) / meta[1];
scores[size_t(l) * nb + n] = n < seen ? s : -INFINITY;
