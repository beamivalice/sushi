const int n = thread_position_in_grid.x, l = thread_position_in_grid.y;
const uint tid = thread_index_in_threadgroup, tgn = threads_per_threadgroup.x;const int nb = blocks_shape[1] * BS;
#ifdef SUSHI_METALLIB
constexpr int IH_CAP = 32;
threadgroup float4 qs[1024];
#else
constexpr int IH_CAP = IH;
threadgroup float4 qs[IH * IHD / 4];
#endif
for (uint k = tid; k < uint(IH * IHD / 4); k += tgn) {
  const device float* qp = q + size_t(l) * IH * IHD + 4 * k;
  qs[k] = float4(qp[0], qp[1], qp[2], qp[3]);
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (n >= nb) return;
float dots[IH_CAP];
#pragma clang loop unroll(full)
for (int h = 0; h < IH_CAP; ++h) { if (h >= IH) break; dots[h] = 0.0f; }const int blk = blocks[l * blocks_shape[1] + n / BS];
const int key = blk * BS + n % BS;
if (blk < 0 || key >= (meta[0] + l + 1) / meta[1] || key >= codes_shape[0]) {
  scores[size_t(l) * nb + n] = -INFINITY;
  return;
}
const auto kc = codes + size_t(key) * (IHD / 2);
const auto ks = scales + size_t(key) * (IHD / G);
#define KEY(j) dsv41_fp4_at(kc, ks, j, G, MODE)
for (int j = 0; j < IHD; j += 4) {
  const float k0 = KEY(j), k1 = KEY(j + 1), k2 = KEY(j + 2), k3 = KEY(j + 3);
  #pragma clang loop unroll(full)
  for (int h = 0; h < IH_CAP; ++h) {
    if (h >= IH) break;
    const float4 qv = qs[(h * IHD + j) / 4];
    dots[h] += qv.x * k0;
    dots[h] += qv.y * k1;
    dots[h] += qv.z * k2;
    dots[h] += qv.w * k3;
  }
}
float s = 0.0f;
#pragma clang loop unroll(full)
for (int h = 0; h < IH_CAP; ++h) { if (h >= IH) break; s += (sushi_fc_ld(w, size_t(l) * IH + h, W_DT) * wsc[0]) * metal::max(dots[h], 0.0f); }scores[size_t(l) * nb + n] = s;