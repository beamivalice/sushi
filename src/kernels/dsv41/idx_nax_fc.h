template <typename Q, typename C, typename S, typename WS>
inline float dsv41_idx_scalar_fc(Q qf, C codes, S scales, const device uint8_t* w, WS wsc, int l, int key, int w_dt) {
  const auto qr = qf + size_t(l) * 32 * 128;
  const auto kc = codes + size_t(key) * 64;
  const auto ks = scales + size_t(key) * 4;
  float dots[32];
  for (int h = 0; h < 32; ++h) dots[h] = 0.0f;
  for (int j = 0; j < 128; j += 4) {
    const float k0 = dsv41_fp4_at(kc, ks, j, 32, 1), k1 = dsv41_fp4_at(kc, ks, j + 1, 32, 1), k2 = dsv41_fp4_at(kc, ks, j + 2, 32, 1), k3 = dsv41_fp4_at(kc, ks, j + 3, 32, 1);
    for (int h = 0; h < 32; ++h) {
      const auto qp = qr + h * 128 + j;
      const float4 qv = float4(qp[0], qp[1], qp[2], qp[3]);
      dots[h] += qv.x * k0;
      dots[h] += qv.y * k1;
      dots[h] += qv.z * k2;
      dots[h] += qv.w * k3;
    }
  }
  float s = 0.0f;
  for (int h = 0; h < 32; ++h) s += (sushi_fc_ld(w, size_t(l) * 32 + h, w_dt) * wsc[0]) * metal::max(dots[h], 0.0f);
  return s;
}
