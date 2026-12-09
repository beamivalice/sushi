template <int R, int NB, bool FP4>
inline void dsv41_dots_fc(const device uint32_t* w0, const device uint8_t* s0, const device uint32_t* w1, const device uint8_t* s1,
                          thread const size_t* rows, const device uint8_t* x, size_t x_off, int x_dt, int K, uint lane, thread float* acc) {
  constexpr int VPW = FP4 ? 8 : 4;
  const int KP = K / VPW, KG = K / 32, KW = K / VPW;
  for (int i = 0; i < NB * R; ++i) acc[i] = 0.0f;
  for (int pk = int(lane); pk < KP; pk += 32) {
    const int kb = pk * VPW, gi = kb / 32;
    float xp[VPW];
    for (int i = 0; i < VPW; ++i) xp[i] = sushi_fc_ld(x, x_off + size_t(kb + i), x_dt);
    for (int b = 0; b < NB; ++b) {
      const device uint32_t* w = b == 0 ? w0 : w1;
      const device uint8_t* sc = b == 0 ? s0 : s1;
      for (int r = 0; r < R; ++r) {
        const uint32_t q = w[rows[r] * KW + pk];
        float d = 0.0f;
        for (int i = 0; i < VPW; ++i) d += xp[i] * (FP4 ? dsv41_e2m1((q >> (4 * i)) & 15u) : dsv41_e4m3((q >> (8 * i)) & 255u));
        acc[b * R + r] += dsv41_e8m0(uint(sc[rows[r] * KG + gi])) * d;
      }
    }
  }
  for (int i = 0; i < NB * R; ++i) acc[i] = metal::simd_sum(acc[i]);
}
