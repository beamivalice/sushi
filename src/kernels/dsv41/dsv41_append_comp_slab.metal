#pragma clang fp contract(off)
const uint start_row = uint(meta[0]);
const uint n_rows = uint(meta[1]);
const uint page_bytes = uint(meta[2]);
const uint row_bytes = uint(meta[3]);
const uint rows_per_slab = uint(meta[4]);
const uint codes_bytes = uint(meta[5]);
const uint scales_off = uint(meta[6]);
const uint scales_bytes = uint(meta[7]);
const uint n_slabs = uint(meta[8]);
const uint total_b = codes_bytes + scales_bytes;
const uint i = thread_position_in_grid.x;
if (i >= n_rows * total_b) return;
const uint row_i = i / total_b;
const uint b = i - row_i * total_b;
const uint abs_row = start_row + row_i;
const uint first_page = start_row / rows_per_slab;
const uint page = abs_row / rows_per_slab;
const uint sub = abs_row - page * rows_per_slab;
const int slab = phys_pages[page - first_page];
if (slab < 0 || uint(slab) >= n_slabs) return;
const size_t row_base = size_t(uint(slab)) * size_t(page_bytes) + size_t(sub) * size_t(row_bytes);
if (b < codes_bytes) {
  slab_pool[row_base + b] = codes[size_t(row_i) * size_t(codes_bytes) + b];
} else {
  const uint sb = b - codes_bytes;
  slab_pool[row_base + size_t(scales_off) + sb] = scales[size_t(row_i) * size_t(scales_bytes) + sb];
}
