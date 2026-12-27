//! MoE grouped quantized matvec MSL kernel sources (src/moe_gqmv.zig).
//! Pure MSL leaf — zero runtime Metal, MLX, or architecture imports.
const std = @import("std");

pub fn gatherQmvSource(comptime x_per_expert: bool) [:0]const u8 {
    // Everything is indexed off the raw buffer names rather than through
    // explicitly address-spaced pointers: MLX generates the signature from each
    // input's ACTUAL dtype and puts arrays with fewer than 8 elements in
    // `constant` instead of `device` (backend/common/metal_kernel.cpp), so a
    // hand-declared `const device T*` would mismatch on both counts. `x` in
    // particular can arrive as float32 while scales/biases are bf16.
    //
    // A uint4 (128-bit) load variant was measured and is NOT kept: 38.9 us vs
    // 37.3 for the scalar form. At ~5 ALU ops per dequantized value this loop
    // is ALU-bound, not load-width bound, so widening the loads only adds code.
    return std.fmt.comptimePrint(
        \\auto lane = thread_index_in_simdgroup;
        \\uint n = thread_position_in_grid.y;      // output row within the expert
        \\uint e = thread_position_in_grid.z;      // top-K slot
        \\
        \\int K = int(K_size);
        \\int N = int(N_size);
        \\const int VPW = (BITS == 3) ? 8 : 32 / BITS;  // values per pack: a word, or 3 bytes at 3-bit
        \\int K_by_p = K / VPW;                    // packs per row
        \\int K_by_w = K * BITS / 32;              // words per row
        \\int K_by_gs = K / GS;                    // quant groups per row
        \\uint mask = (1u << BITS) - 1u;
        \\
        \\uint eid = inds[e];                      // bank row for this slot
        \\size_t wbase = (size_t)eid * (size_t)N * (size_t)K_by_w + (size_t)n * (size_t)K_by_w;
        \\size_t gbase = (size_t)eid * (size_t)N * (size_t)K_by_gs + (size_t)n * (size_t)K_by_gs;
        \\size_t xoff = {s};
        \\
        \\// Four independent accumulators so the per-lane FMA chain is not one
        \\// serial dependency; VPW is 16/8/4 for bits 2/4/8, always a multiple of 4.
        \\float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        \\for (int pack = int(lane); pack < K_by_p; pack += 32) {{
        \\  uint32_t packed = sushi_qpack(w_q, wbase, pack, BITS);
        \\  int k_base = pack * VPW;
        \\  int gi = k_base / GS;                  // GS >= VPW, so one group per word
        \\{s}
        \\}}
        \\float acc = simd_sum((a0 + a1) + (a2 + a3));
        \\if (lane == 0) {{
        \\  y[(size_t)e * (size_t)N + (size_t)n] = T(acc);
        \\}}
    , .{
        if (x_per_expert) "(size_t)e * (size_t)K" else "0",
        GQMV_BODY_AFFINE,
    });
}
pub const GQMV_BODY_AFFINE =
    \\  float sj = float(scales[gbase + (size_t)gi]);
    \\  float bj = float(biases[gbase + (size_t)gi]);
    \\  #pragma clang loop unroll(full)
    \\  for (int ki = 0; ki < 16; ki += 4) {
    \\    if (ki >= VPW) break;
    \\    size_t xi = xoff + (size_t)(k_base + ki);
    \\    uint32_t q = packed >> (ki * BITS);
    \\    a0 += float(x[xi + 0]) * (float((q >> (0 * BITS)) & mask) * sj + bj);
    \\    a1 += float(x[xi + 1]) * (float((q >> (1 * BITS)) & mask) * sj + bj);
    \\    a2 += float(x[xi + 2]) * (float((q >> (2 * BITS)) & mask) * sj + bj);
    \\    a3 += float(x[xi + 3]) * (float((q >> (3 * BITS)) & mask) * sj + bj);
    \\  }
;
pub const GQMV_AFFINE_HEADER =
    \\inline uint32_t sushi_qpack(const device uint32_t* w, size_t wbase_words, int pack, int bits) {
    \\  if (bits == 3) {
    \\    const device uchar* wb = (const device uchar*)w + wbase_words * 4 + (size_t)pack * 3;
    \\    return uint32_t(wb[0]) | (uint32_t(wb[1]) << 8) | (uint32_t(wb[2]) << 16);
    \\  }
    \\  return w[wbase_words + (size_t)pack];
    \\}
;
pub fn gatherQmvGateUpSource() [:0]const u8 {
    return std.fmt.comptimePrint(
        \\auto lane = thread_index_in_simdgroup;
        \\uint n = thread_position_in_grid.y;      // output row within the expert
        \\uint e = thread_position_in_grid.z;      // top-K slot
        \\
        \\int K = int(K_size);
        \\int N = int(N_size);
        \\const int VPW = (BITS == 3) ? 8 : 32 / BITS;
        \\int K_by_p = K / VPW;
        \\int K_by_w = K * BITS / 32;
        \\int K_by_gs = K / GS;
        \\uint mask = (1u << BITS) - 1u;
        \\
        \\uint eid = inds[e];
        \\size_t wbase = (size_t)eid * (size_t)N * (size_t)K_by_w + (size_t)n * (size_t)K_by_w;
        \\size_t gbase = (size_t)eid * (size_t)N * (size_t)K_by_gs + (size_t)n * (size_t)K_by_gs;
        \\size_t xrow = 0;
        \\
        \\// Every lane's packed words are issued up front (KP = K_by_p is a
        \\// template constant): −0.7% per forward in idle same-boot pairs vs
        \\// the runtime-count loop. Same per-lane accumulation order.
        \\const int IT = (KP + 31) / 32;
        \\uint32_t pg[64];
        \\uint32_t pu[64];
        \\for (int i = 0; i < IT; ++i) {{
        \\  int pack = int(lane) + 32 * i;
        \\  pg[i] = (pack < KP) ? sushi_qpack(wg_q, wbase, pack, BITS) : 0u;
        \\  pu[i] = (pack < KP) ? sushi_qpack(wu_q, wbase, pack, BITS) : 0u;
        \\}}
        \\// Two independent 4-way accumulator sets: the gate chain and the up
        \\// chain never wait on each other.
        \\float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        \\float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        \\for (int i = 0; i < IT; ++i) {{
        \\  int pack = int(lane) + 32 * i;
        \\  if (pack >= KP) break;
        \\  uint32_t packed_g = pg[i];
        \\  uint32_t packed_u = pu[i];
        \\  int k_base = pack * VPW;
        \\  int gi = k_base / GS;
        \\{s}
        \\}}
        \\float acc_g = simd_sum((g0 + g1) + (g2 + g3));
        \\float acc_u = simd_sum((u0 + u1) + (u2 + u3));
        \\if (lane == 0) {{
        \\  // Round exactly where the unfused path's two kernels wrote T(acc),
        \\  // then the same table-lookup SwiGLU.
        \\  T gt = T(acc_g);
        \\  T ut = T(acc_u);
        \\  T sig = sigtab[as_type<ushort>(gt)];
        \\  y[(size_t)e * (size_t)N + (size_t)n] = (gt * sig) * ut;
        \\}}
    , .{
        GQMV_GATEUP_BODY_AFFINE,
    });
}
pub const GQMV_GATEUP_BODY_AFFINE =
    \\  float sjg = float(g_scales[gbase + (size_t)gi]);
    \\  float bjg = float(g_biases[gbase + (size_t)gi]);
    \\  float sju = float(u_scales[gbase + (size_t)gi]);
    \\  float bju = float(u_biases[gbase + (size_t)gi]);
    \\  #pragma clang loop unroll(full)
    \\  for (int ki = 0; ki < 16; ki += 4) {
    \\    if (ki >= VPW) break;
    \\    size_t xi = xrow + (size_t)(k_base + ki);
    \\    uint32_t qg = packed_g >> (ki * BITS);
    \\    uint32_t qu = packed_u >> (ki * BITS);
    \\    float x0 = float(x[xi + 0]);
    \\    float x1 = float(x[xi + 1]);
    \\    float x2 = float(x[xi + 2]);
    \\    float x3 = float(x[xi + 3]);
    \\    g0 += x0 * (float((qg >> (0 * BITS)) & mask) * sjg + bjg);
    \\    g1 += x1 * (float((qg >> (1 * BITS)) & mask) * sjg + bjg);
    \\    g2 += x2 * (float((qg >> (2 * BITS)) & mask) * sjg + bjg);
    \\    g3 += x3 * (float((qg >> (3 * BITS)) & mask) * sjg + bjg);
    \\    u0 += x0 * (float((qu >> (0 * BITS)) & mask) * sju + bju);
    \\    u1 += x1 * (float((qu >> (1 * BITS)) & mask) * sju + bju);
    \\    u2 += x2 * (float((qu >> (2 * BITS)) & mask) * sju + bju);
    \\    u3 += x3 * (float((qu >> (3 * BITS)) & mask) * sju + bju);
    \\  }
;
pub const GQMV_GATEUP_SOURCE = gatherQmvGateUpSource();
pub fn gatherQmvGateUpRowsSource() [:0]const u8 {
    return std.fmt.comptimePrint(
        \\auto lane = thread_index_in_simdgroup;
        \\uint n = thread_position_in_grid.y;
        \\uint combo = thread_position_in_grid.z;
        \\uint e = combo % uint(TOPK);
        \\uint row = combo / uint(TOPK);
        \\
        \\int K = int(K_size);
        \\int N = int(N_size);
        \\const int VPW = (BITS == 3) ? 8 : 32 / BITS;
        \\int K_by_p = K / VPW;
        \\int K_by_w = K * BITS / 32;
        \\int K_by_gs = K / GS;
        \\uint mask = (1u << BITS) - 1u;
        \\
        \\uint eid = inds[(size_t)row * (size_t)TOPK + e];
        \\size_t wbase = (size_t)eid * (size_t)N * (size_t)K_by_w + (size_t)n * (size_t)K_by_w;
        \\size_t gbase = (size_t)eid * (size_t)N * (size_t)K_by_gs + (size_t)n * (size_t)K_by_gs;
        \\size_t xrow = (size_t)row * (size_t)K;
        \\
        \\const int IT = (KP + 31) / 32;
        \\uint32_t pg[64];
        \\uint32_t pu[64];
        \\for (int i = 0; i < IT; ++i) {{
        \\  int pack = int(lane) + 32 * i;
        \\  pg[i] = (pack < KP) ? sushi_qpack(wg_q, wbase, pack, BITS) : 0u;
        \\  pu[i] = (pack < KP) ? sushi_qpack(wu_q, wbase, pack, BITS) : 0u;
        \\}}
        \\float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        \\float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        \\for (int i = 0; i < IT; ++i) {{
        \\  int pack = int(lane) + 32 * i;
        \\  if (pack >= KP) break;
        \\  uint32_t packed_g = pg[i];
        \\  uint32_t packed_u = pu[i];
        \\  int k_base = pack * VPW;
        \\  int gi = k_base / GS;
        \\{s}
        \\}}
        \\float acc_g = simd_sum((g0 + g1) + (g2 + g3));
        \\float acc_u = simd_sum((u0 + u1) + (u2 + u3));
        \\if (lane == 0) {{
        \\  T gt = T(acc_g);
        \\  T ut = T(acc_u);
        \\  T sig = sigtab[as_type<ushort>(gt)];
        \\  y[(((size_t)row * (size_t)TOPK) + e) * (size_t)N + (size_t)n] = (gt * sig) * ut;
        \\}}
    , .{
        GQMV_GATEUP_BODY_AFFINE,
    });
}
pub const GQMV_GATEUP_ROWS_SOURCE = gatherQmvGateUpRowsSource();
pub const GQMV_SOURCES = [2][:0]const u8{ gatherQmvSource(false), gatherQmvSource(true) };
pub fn gatherQmvDownReduceSource() [:0]const u8 {
    // LPR lanes share one output row and ROWS = 32 / LPR rows ride one simdgroup
    // in parallel: K is short (the MoE intermediate), so one 32-lane reduction
    // per row cost more than the dot product it reduced, and K/8 packs over 32
    // lanes left a third of them idle. Every row's packs split exactly over LPR
    // lanes, and one log2(LPR)-step shuffle reduces all ROWS rows at once.
    return std.fmt.comptimePrint(
        \\auto lane = thread_index_in_simdgroup;
        \\uint slot = simdgroup_index_in_threadgroup;   // top-K slot
        \\uint tile = threadgroup_position_in_grid.x;   // block of ROWS output rows
        \\
        \\int K = int(K_size);
        \\int N = int(N_size);
        \\const int VPW = (BITS == 3) ? 8 : 32 / BITS;
        \\int K_by_w = K * BITS / 32;
        \\int K_by_gs = K / GS;
        \\uint mask = (1u << BITS) - 1u;
        \\
        \\uint eid = inds[slot];
        \\size_t xoff = (size_t)slot * (size_t)K;
        \\threadgroup T slot_vals[32 * 4];
        \\uint r = lane / uint(LPR);
        \\uint sub = lane % uint(LPR);
        \\uint n = tile * uint(ROWS) + r;
        \\size_t wbase = (size_t)eid * (size_t)N * (size_t)K_by_w + (size_t)n * (size_t)K_by_w;
        \\size_t gbase = (size_t)eid * (size_t)N * (size_t)K_by_gs + (size_t)n * (size_t)K_by_gs;
        \\float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        \\const int IT = (KP + LPR - 1) / LPR;
        \\uint32_t pw[64];
        \\for (int i = 0; i < IT; ++i) {{
        \\  int pack = int(sub) + LPR * i;
        \\  pw[i] = (pack < KP) ? sushi_qpack(w_q, wbase, pack, BITS) : 0u;
        \\}}
        \\for (int i = 0; i < IT; ++i) {{
        \\  int pack = int(sub) + LPR * i;
        \\  if (pack >= KP) break;
        \\  uint32_t packed = pw[i];
        \\  int k_base = pack * VPW;
        \\  int gi = k_base / GS;
        \\{s}
        \\}}
        \\float acc = (a0 + a1) + (a2 + a3);
        \\for (uint d = uint(LPR) / 2u; d >= 1u; d >>= 1u) acc += simd_shuffle_xor(acc, ushort(d));
        \\if (sub == 0u) {{
        \\  slot_vals[slot * uint(ROWS) + r] = T(acc);
        \\}}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\// Composed-pair replica: T-rounded per-slot product, ascending T sum.
        \\if (slot == 0 && lane < uint(ROWS)) {{
        \\  T total = T(0.0f);
        \\  for (uint s2 = 0; s2 < uint(TOPK); ++s2) {{
        \\    T p = slot_vals[s2 * uint(ROWS) + lane] * scores[s2];
        \\    total = total + p;
        \\  }}
        \\  y[(size_t)tile * (size_t)ROWS + (size_t)lane] = total;
        \\}}
    , .{
        GQMV_BODY_AFFINE,
    });
}
pub const GQMV_DOWNRED_SOURCE = gatherQmvDownReduceSource();
pub fn gatherQmvDownReduceRowsSource() [:0]const u8 {
    // The solo kernel's layout with a batch row on grid.y; per-row output must
    // stay bit-identical to the solo call (the rows-vs-solo test pins it).
    return std.fmt.comptimePrint(
        \\auto lane = thread_index_in_simdgroup;
        \\uint slot = simdgroup_index_in_threadgroup;
        \\uint tile = threadgroup_position_in_grid.x;
        \\uint row = threadgroup_position_in_grid.y;
        \\
        \\int K = int(K_size);
        \\int N = int(N_size);
        \\const int VPW = (BITS == 3) ? 8 : 32 / BITS;
        \\int K_by_w = K * BITS / 32;
        \\int K_by_gs = K / GS;
        \\uint mask = (1u << BITS) - 1u;
        \\
        \\uint eid = inds[(size_t)row * (size_t)TOPK + slot];
        \\size_t xoff = ((size_t)row * (size_t)TOPK + (size_t)slot) * (size_t)K;
        \\threadgroup T slot_vals[32 * 4];
        \\uint r = lane / uint(LPR);
        \\uint sub = lane % uint(LPR);
        \\uint n = tile * uint(ROWS) + r;
        \\size_t wbase = (size_t)eid * (size_t)N * (size_t)K_by_w + (size_t)n * (size_t)K_by_w;
        \\size_t gbase = (size_t)eid * (size_t)N * (size_t)K_by_gs + (size_t)n * (size_t)K_by_gs;
        \\float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        \\const int IT = (KP + LPR - 1) / LPR;
        \\uint32_t pw[64];
        \\for (int i = 0; i < IT; ++i) {{
        \\  int pack = int(sub) + LPR * i;
        \\  pw[i] = (pack < KP) ? sushi_qpack(w_q, wbase, pack, BITS) : 0u;
        \\}}
        \\for (int i = 0; i < IT; ++i) {{
        \\  int pack = int(sub) + LPR * i;
        \\  if (pack >= KP) break;
        \\  uint32_t packed = pw[i];
        \\  int k_base = pack * VPW;
        \\  int gi = k_base / GS;
        \\{s}
        \\}}
        \\float acc = (a0 + a1) + (a2 + a3);
        \\for (uint d = uint(LPR) / 2u; d >= 1u; d >>= 1u) acc += simd_shuffle_xor(acc, ushort(d));
        \\if (sub == 0u) {{
        \\  slot_vals[slot * uint(ROWS) + r] = T(acc);
        \\}}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (slot == 0 && lane < uint(ROWS)) {{
        \\  T total = T(0.0f);
        \\  for (uint s2 = 0; s2 < uint(TOPK); ++s2) {{
        \\    T p = slot_vals[s2 * uint(ROWS) + lane] * scores[(size_t)row * (size_t)TOPK + s2];
        \\    total = total + p;
        \\  }}
        \\  y[(size_t)row * (size_t)N + (size_t)tile * (size_t)ROWS + (size_t)lane] = total;
        \\}}
    , .{
        GQMV_BODY_AFFINE,
    });
}
pub const GQMV_DOWNRED_ROWS_SOURCE = gatherQmvDownReduceRowsSource();
pub const SUSHI_QMV_ROWS_SOURCE =
    \\using U = float;
    \\auto simd_lid = thread_position_in_threadgroup.x;
    \\auto simd_gid = thread_position_in_threadgroup.y;
    \\auto tg = threadgroup_position_in_grid;
    \\const int in_vec_size = int(K_size);
    \\const int out_vec_size = int(N_size);
    \\constexpr int packs_per_thread = 2;
    \\const int pack_factor = BITS == 3 ? 8 : 32 / BITS;
    \\const int bytes_per_pack = BITS == 3 ? 3 : 4;
    \\const int values_per_thread = pack_factor * packs_per_thread;
    \\const int block_size = values_per_thread * 32;
    \\const int scale_step_per_thread = GS / values_per_thread;
    \\const device uint8_t* ws = (const device uint8_t*)w_q;
    \\const int in_vec_size_w = (in_vec_size / pack_factor) * bytes_per_pack;
    \\const int in_vec_size_g = in_vec_size / GS;
    \\const int out_row = int(tg.y) * 8 + int(simd_gid) * 4;
    \\ws += size_t(out_row) * size_t(in_vec_size_w) + size_t(simd_lid) * packs_per_thread * bytes_per_pack;
    \\const device T* scales_p = scales + size_t(out_row) * size_t(in_vec_size_g) + int(simd_lid) / scale_step_per_thread;
    \\const device T* biases_p = biases + size_t(out_row) * size_t(in_vec_size_g) + int(simd_lid) / scale_step_per_thread;
    \\const int nrows = x_shape[0];
    \\const int row0 = int(tg.z) * RPT;
    \\const bool x_aligned = (ulong(x) & 7u) == 0u;
    \\const bool w_aligned = (ulong(w_q) & 7u) == 0u;
    \\const device T* xp_base = x + size_t(row0) * size_t(in_vec_size) + int(simd_lid) * values_per_thread;
    \\device T* yp = y + size_t(row0) * size_t(out_vec_size) + out_row;
    \\thread U result[4][4];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < 4; r++) {
    \\  if (r >= RPT) break;
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < 4; c++) result[r][c] = 0;
    \\}
    \\if (BITS == 3) {
    \\  if (RPT == 2) {
    \\    for (int k = 0; k < in_vec_size; k += block_size) {
    \\      thread U x_thread[2][16];
    \\      thread U sumv[2];
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < 2; r++) {
    \\        const device T* xp = xp_base + size_t((row0 + r < nrows) ? r : 0) * size_t(in_vec_size);
    \\        U sum = 0;
    \\        #pragma clang loop unroll(full)
    \\        for (int i = 0; i < 2; i++) {
    \\          const device T* xi = xp + 8 * i;
    \\          const vec<T, 4> x0 = x_aligned ? *(const device vec<T, 4>*)(xi) : vec<T, 4>(xi[0], xi[1], xi[2], xi[3]);
    \\          const vec<T, 4> x1 = x_aligned ? *(const device vec<T, 4>*)(xi + 4) : vec<T, 4>(xi[4], xi[5], xi[6], xi[7]);
    \\          sum += x0[0] + x0[1] + x0[2] + x0[3] + x1[0] + x1[1] + x1[2] + x1[3];
    \\          x_thread[r][8 * i]     = U(x0[0]);
    \\          x_thread[r][8 * i + 1] = U(x0[1]) / 8.0f;
    \\          x_thread[r][8 * i + 2] = U(x0[2]) / 64.0f;
    \\          x_thread[r][8 * i + 3] = U(x0[3]) / 2.0f;
    \\          x_thread[r][8 * i + 4] = U(x1[0]) / 16.0f;
    \\          x_thread[r][8 * i + 5] = U(x1[1]) / 128.0f;
    \\          x_thread[r][8 * i + 6] = U(x1[2]) / 4.0f;
    \\          x_thread[r][8 * i + 7] = U(x1[3]) / 32.0f;
    \\        }
    \\        sumv[r] = sum;
    \\      }
    \\      for (int rr = 0; rr < 4; rr++) {
    \\        const device uint8_t* wl = ws + size_t(rr) * size_t(in_vec_size_w);
    \\        const device uint16_t* w16p = (const device uint16_t*)wl;
    \\        const uint w0 = w16p[0], w1 = w16p[1], w2 = w16p[2];
    \\        const uint wb[6] = { w0 & 0xffu, w0 >> 8, w1 & 0xffu, w1 >> 8, w2 & 0xffu, w2 >> 8 };
    \\        const U scv = scales_p[size_t(rr) * size_t(in_vec_size_g)];
    \\        const U biv = biases_p[size_t(rr) * size_t(in_vec_size_g)];
    \\        #pragma clang loop unroll(full)
    \\        for (int r = 0; r < 2; r++) {
    \\          U accum = 0;
    \\          #pragma clang loop unroll(full)
    \\          for (int i = 0; i < 2; i++) {
    \\            const U t2 = x_thread[r][8 * i + 2];
    \\            const U t5 = x_thread[r][8 * i + 5];
    \\            accum += (wb[3 * i] & 0x07u) * x_thread[r][8 * i];
    \\            accum += (wb[3 * i] & 0x38u) * x_thread[r][8 * i + 1];
    \\            accum += (wb[3 * i] & 0xc0u) * t2;
    \\            accum += (wb[3 * i + 1] & 0x01u) * (t2 * 256.0f);
    \\            accum += (wb[3 * i + 1] & 0x0eu) * x_thread[r][8 * i + 3];
    \\            accum += (wb[3 * i + 1] & 0x70u) * x_thread[r][8 * i + 4];
    \\            accum += (wb[3 * i + 1] & 0x80u) * t5;
    \\            accum += (wb[3 * i + 2] & 0x03u) * (t5 * 256.0f);
    \\            accum += (wb[3 * i + 2] & 0x1cu) * x_thread[r][8 * i + 6];
    \\            accum += (wb[3 * i + 2] & 0xe0u) * x_thread[r][8 * i + 7];
    \\          }
    \\          result[r][rr] += scv * accum + sumv[r] * biv;
    \\        }
    \\      }
    \\      ws += (block_size / pack_factor) * bytes_per_pack;
    \\      scales_p += block_size / GS;
    \\      biases_p += block_size / GS;
    \\      xp_base += block_size;
    \\    }
    \\  } else {
    \\    for (int k = 0; k < in_vec_size; k += block_size) {
    \\      thread vec<T, 4> x_raw[4][4];
    \\      thread U sumv[4];
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < 4; r++) {
    \\        const device T* xp = xp_base + size_t((row0 + r < nrows) ? r : 0) * size_t(in_vec_size);
    \\        U sum = 0;
    \\        #pragma clang loop unroll(full)
    \\        for (int i = 0; i < 2; i++) {
    \\          const device T* xi = xp + 8 * i;
    \\          const vec<T, 4> x0 = x_aligned ? *(const device vec<T, 4>*)(xi) : vec<T, 4>(xi[0], xi[1], xi[2], xi[3]);
    \\          const vec<T, 4> x1 = x_aligned ? *(const device vec<T, 4>*)(xi + 4) : vec<T, 4>(xi[4], xi[5], xi[6], xi[7]);
    \\          sum += x0[0] + x0[1] + x0[2] + x0[3] + x1[0] + x1[1] + x1[2] + x1[3];
    \\          x_raw[r][2 * i] = x0;
    \\          x_raw[r][2 * i + 1] = x1;
    \\        }
    \\        sumv[r] = sum;
    \\      }
    \\      #pragma clang loop unroll(disable)
    \\      for (int rr = 0; rr < 4; rr++) {
    \\        const device uint8_t* wl = ws + size_t(rr) * size_t(in_vec_size_w);
    \\        const device uint16_t* w16p = (const device uint16_t*)wl;
    \\        const uint w0 = w16p[0], w1 = w16p[1], w2 = w16p[2];
    \\        const uint wb[6] = { w0 & 0xffu, w0 >> 8, w1 & 0xffu, w1 >> 8, w2 & 0xffu, w2 >> 8 };
    \\        const U scv = scales_p[size_t(rr) * size_t(in_vec_size_g)];
    \\        const U biv = biases_p[size_t(rr) * size_t(in_vec_size_g)];
    \\        #pragma clang loop unroll(full)
    \\        for (int r = 0; r < 4; r++) {
    \\          U accum = 0;
    \\          #pragma clang loop unroll(full)
    \\          for (int i = 0; i < 2; i++) {
    \\            const vec<T, 4> x0 = x_raw[r][2 * i];
    \\            const vec<T, 4> x1 = x_raw[r][2 * i + 1];
    \\            const U t2 = U(x0[2]) / 64.0f;
    \\            const U t5 = U(x1[1]) / 128.0f;
    \\            accum += (wb[3 * i] & 0x07u) * U(x0[0]);
    \\            accum += (wb[3 * i] & 0x38u) * (U(x0[1]) / 8.0f);
    \\            accum += (wb[3 * i] & 0xc0u) * t2;
    \\            accum += (wb[3 * i + 1] & 0x01u) * (t2 * 256.0f);
    \\            accum += (wb[3 * i + 1] & 0x0eu) * (U(x0[3]) / 2.0f);
    \\            accum += (wb[3 * i + 1] & 0x70u) * (U(x1[0]) / 16.0f);
    \\            accum += (wb[3 * i + 1] & 0x80u) * t5;
    \\            accum += (wb[3 * i + 2] & 0x03u) * (t5 * 256.0f);
    \\            accum += (wb[3 * i + 2] & 0x1cu) * (U(x1[2]) / 4.0f);
    \\            accum += (wb[3 * i + 2] & 0xe0u) * (U(x1[3]) / 32.0f);
    \\          }
    \\          result[r][rr] += scv * accum + sumv[r] * biv;
    \\        }
    \\      }
    \\      ws += (block_size / pack_factor) * bytes_per_pack;
    \\      scales_p += block_size / GS;
    \\      biases_p += block_size / GS;
    \\      xp_base += block_size;
    \\    }
    \\  }
    \\} else if (BITS == 4) {
    \\  for (int k = 0; k < in_vec_size; k += block_size) {
    \\    thread U x_thread[4][16];
    \\    thread U sumv[4];
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < 4; r++) {
    \\      if (r >= RPT) break;
    \\      const device T* xp = xp_base + size_t((row0 + r < nrows) ? r : 0) * size_t(in_vec_size);
    \\      U sum = 0;
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < 16; i += 4) {
    \\        sum += xp[i] + xp[i + 1] + xp[i + 2] + xp[i + 3];
    \\        x_thread[r][i] = xp[i];
    \\        x_thread[r][i + 1] = xp[i + 1] / 16.0f;
    \\        x_thread[r][i + 2] = xp[i + 2] / 256.0f;
    \\        x_thread[r][i + 3] = xp[i + 3] / 4096.0f;
    \\      }
    \\      sumv[r] = sum;
    \\    }
    \\    for (int rr = 0; rr < 4; rr++) {
    \\      const device uint8_t* wl = ws + size_t(rr) * size_t(in_vec_size_w);
    \\      const device uint16_t* w16p = (const device uint16_t*)wl;
    \\      thread uint16_t w16[4];
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < 4; i++) w16[i] = w16p[i];
    \\      const U scv = scales_p[size_t(rr) * size_t(in_vec_size_g)];
    \\      const U biv = biases_p[size_t(rr) * size_t(in_vec_size_g)];
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < 4; r++) {
    \\        if (r >= RPT) break;
    \\        U accum = 0;
    \\        #pragma clang loop unroll(full)
    \\        for (int i = 0; i < 4; i++) {
    \\          accum += (x_thread[r][4 * i] * (w16[i] & 0x000f) + x_thread[r][4 * i + 1] * (w16[i] & 0x00f0) + x_thread[r][4 * i + 2] * (w16[i] & 0x0f00) + x_thread[r][4 * i + 3] * (w16[i] & 0xf000));
    \\        }
    \\        result[r][rr] += scv * accum + sumv[r] * biv;
    \\      }
    \\    }
    \\    ws += (block_size / pack_factor) * bytes_per_pack;
    \\    scales_p += block_size / GS;
    \\    biases_p += block_size / GS;
    \\    xp_base += block_size;
    \\  }
    \\} else {
    \\  for (int k = 0; k < in_vec_size; k += block_size) {
    \\    thread U x_thread[4][8];
    \\    thread U sumv[4];
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < 4; r++) {
    \\      if (r >= RPT) break;
    \\      const device T* xp = xp_base + size_t((row0 + r < nrows) ? r : 0) * size_t(in_vec_size);
    \\      const vec<T, 4> x0 = x_aligned ? *(const device vec<T, 4>*)(xp) : vec<T, 4>(xp[0], xp[1], xp[2], xp[3]);
    \\      const vec<T, 4> x1 = x_aligned ? *(const device vec<T, 4>*)(xp + 4) : vec<T, 4>(xp[4], xp[5], xp[6], xp[7]);
    \\      U sum = 0;
    \\      sum += x0[0]; sum += x0[1]; sum += x0[2]; sum += x0[3];
    \\      sum += x1[0]; sum += x1[1]; sum += x1[2]; sum += x1[3];
    \\      x_thread[r][0] = x0[0]; x_thread[r][1] = x0[1]; x_thread[r][2] = x0[2]; x_thread[r][3] = x0[3];
    \\      x_thread[r][4] = x1[0]; x_thread[r][5] = x1[1]; x_thread[r][6] = x1[2]; x_thread[r][7] = x1[3];
    \\      sumv[r] = sum;
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int rr = 0; rr < 4; rr++) {
    \\      const device uint8_t* wl = ws + size_t(rr) * size_t(in_vec_size_w);
    \\      const uint2 wp = w_aligned ? *(const device uint2*)wl : uint2(((const device uint32_t*)wl)[0], ((const device uint32_t*)wl)[1]);
    \\      const uint8_t w8[8] = {
    \\        uint8_t(wp.x & 0xffu), uint8_t((wp.x >> 8) & 0xffu), uint8_t((wp.x >> 16) & 0xffu), uint8_t((wp.x >> 24) & 0xffu),
    \\        uint8_t(wp.y & 0xffu), uint8_t((wp.y >> 8) & 0xffu), uint8_t((wp.y >> 16) & 0xffu), uint8_t((wp.y >> 24) & 0xffu),
    \\      };
    \\      const U scv = scales_p[size_t(rr) * size_t(in_vec_size_g)];
    \\      const U biv = biases_p[size_t(rr) * size_t(in_vec_size_g)];
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < 4; r++) {
    \\        if (r >= RPT) break;
    \\        U accum = 0;
    \\        #pragma clang loop unroll(full)
    \\        for (int i = 0; i < 8; i++) accum += x_thread[r][i] * w8[i];
    \\        result[r][rr] += scv * accum + sumv[r] * biv;
    \\      }
    \\    }
    \\    ws += (block_size / pack_factor) * bytes_per_pack;
    \\    scales_p += block_size / GS;
    \\    biases_p += block_size / GS;
    \\    xp_base += block_size;
    \\  }
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < 4; r++) {
    \\  if (r >= RPT) break;
    \\  const bool valid = row0 + r < nrows;
    \\  #pragma clang loop unroll(full)
    \\  for (int rr = 0; rr < 4; rr++) {
    \\    U v = simd_sum(result[r][rr]);
    \\    if (valid && simd_lid == 0) {
    \\      yp[size_t(r) * size_t(out_vec_size) + rr] = static_cast<T>(v);
    \\    }
    \\  }
    \\}
;
