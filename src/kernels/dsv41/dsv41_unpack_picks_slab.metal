#pragma clang fp contract(off)
const uint n_slabs = uint(meta[0]);
const uint page_bytes = uint(meta[1]);
const uint row_bytes = uint(meta[2]);
const uint rows_per_slab = uint(meta[3]);
const uint hw = uint(meta[4]);
const uint scales_off = uint(meta[5]);
const uint nc = uint(meta[6]);
const int use_lut = meta[7];
const uint lut_off = uint(meta[8]);
const uint max_pages = uint(meta[9]);
const uint w = hw * 2u;
const uint per_row = hw / 4u;
const uint n = uint(topk_shape[0]) * uint(topk_shape[1]);
const uint i = thread_position_in_grid.x;
if (i >= n * per_row) return;
const uint r = i / per_row, q = i - r * per_row;
const int t = topk[r];
int slab = -1;
uint sub = 0u;
bool valid = false;
if (use_lut != 0) {
  if (t >= 0 && uint(t) < nc) {
    const uint page = uint(t) / rows_per_slab;
    sub = uint(t) - page * rows_per_slab;
    if (page < max_pages) {
      slab = lut[size_t(lut_off) + size_t(page)];
      valid = (slab >= 0 && uint(slab) < n_slabs);
    }
  }
} else if (t >= 0) {
  slab = int(uint(t) >> 6u);
  sub = uint(t) & 0x3Fu;
  valid = (uint(slab) < n_slabs && sub < rows_per_slab);
}
const uint c0 = q * 8u;
const size_t y_base = size_t(r) * size_t(w) + size_t(c0);
if (!valid) {
  if (q == 0u) ids[r] = -1;
  for (uint j = 0u; j < 8u; ++j) sushi_fc_st(y, y_base + j, 0.0f, T_DT);
  return;
}
if (q == 0u) ids[r] = int(r);
const size_t row_base = size_t(uint(slab)) * size_t(page_bytes) + size_t(sub) * size_t(row_bytes);
const float s = scale_of(uint(slab_pool[row_base + size_t(scales_off) + size_t(c0 / uint(G))]), MODE);
const device uchar* cp = slab_pool + row_base + size_t(q * 4u);
for (uint j = 0u; j < 4u; ++j) {
  const uint byte = uint(cp[j]);
  const float lo = E2M1[byte & 7u] * s, hi = E2M1[(byte >> 4) & 7u] * s;
  sushi_fc_st(y, y_base + 2u * j, (byte & 8u) ? -lo : lo, T_DT);
  sushi_fc_st(y, y_base + 2u * j + 1u, (byte & 128u) ? -hi : hi, T_DT);
}
