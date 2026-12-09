static inline int dsv41_fc_elem_bytes(int dt) { return dt == SUSHI_DT_F32 ? 4 : 2; }
static inline float dsv41_fc_mul(float a, float b, int dt) {
  if (dt == SUSHI_DT_BF16) return float(bfloat16_t(a) * bfloat16_t(b));
  if (dt == SUSHI_DT_F16) return float(float16_t(a) * float16_t(b));
  return a * b;
}
static inline void dsv41_fc_st2(device uint8_t* p, size_t elem_idx, float v0, float v1, int dt) {
  if (dt == SUSHI_DT_BF16) {
    *reinterpret_cast<device metal::vec<bfloat16_t, 2>*>(reinterpret_cast<device bfloat16_t*>(p) + elem_idx) = metal::vec<bfloat16_t, 2>(bfloat16_t(v0), bfloat16_t(v1));
  } else if (dt == SUSHI_DT_F16) {
    *reinterpret_cast<device metal::vec<float16_t, 2>*>(reinterpret_cast<device float16_t*>(p) + elem_idx) = metal::vec<float16_t, 2>(float16_t(v0), float16_t(v1));
  } else {
    *reinterpret_cast<device float2*>(reinterpret_cast<device float*>(p) + elem_idx) = float2(v0, v1);
  }
}
