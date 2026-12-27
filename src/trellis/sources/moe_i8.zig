//! Pure Metal source templates for `moe_i8_bm32.zig`, `moe_i8_bn64.zig`, and `moe_i8_bn128.zig`.
//! Zero `tensor_host` imports.
const src_f16 = @import("kernels_source_f16.zig");
const rg_kernels = @import("rate_groups_kernels.zig");

// ── BM=32, BN=64 (4 SGs) ──────────────────────────────────────────────────────────────────────────────────────
pub const MOE_GEMM_I8_BM32_PACK_SOURCE: [:0]const u8 =
    \\const bool grid_yx = WIN >= 65536;
    \\const uint win = grid_yx ? uint(threadgroup_position_in_grid.x) : uint(threadgroup_position_in_grid.y);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_HW = N;
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint KB = uint(IDIM) / 128u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\const uint n = wnlive[win];
    \\if (n == 0u || n > uint(WIN & 65535)) return;
    \\const half inv_sw_h = as_type<half>(ushort(uint(INV_SW_H)));
    \\const short2 origin = nax_origin(lane);
    \\const uint output_base = (grid_yx ? uint(threadgroup_position_in_grid.y) : uint(threadgroup_position_in_grid.x)) * 64u + sg * 16u;
    \\const uint last_row = uint(x_shape[0]) - 1u;
    \\const size_t col_offset = (size_t)(output_base / TILE) * PACKED_W;
    \\const size_t k_step = (size_t)OT * PACKED_W;
    \\constexpr auto desc_mul = matmul2d_descriptor(32, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    \\constexpr auto desc_acc = matmul2d_descriptor(32, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc_mul, execution_simdgroup> op_mul;
    \\matmul2d<desc_acc, execution_simdgroup> op_acc;
    \\uint row = wstarts[win];
    \\const uint end = row + n;
    \\while (row < end) {
    \\  const uint run0 = row;
    \\  const uint eid = uint(eids[row]);
    \\  uint run_end = row + 1u;
    \\  while (run_end < end && uint(eids[run_end]) == eid) run_end++;
    \\  const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW);
    \\  for (uint base_r = run0; base_r < run_end; base_r += 32u) {
    \\    if (base_r > last_row) break;
    \\    const uint rem = last_row - base_r;
    \\    const device int8_t *x_run = x + (size_t)base_r * (size_t)IDIM;
    \\    const device uint *wp = trellis_e + col_offset;
    \\    float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    \\    for (uint kb = 0u; kb < KB; kb++) {
    \\      auto left = op_mul.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\      auto right = op_mul.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\      auto cT = op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, int32_t>();
    \\      thread uint *ap = (thread uint *)&left;
    \\      thread uint *bp = (thread uint *)&right;
    \\      const device int8_t *xb = x_run + (size_t)kb * 128u;
    \\      #pragma clang loop unroll(disable)
    \\      for (uint sub = 0u; sub < 4u; sub++) {
    \\        const uint2 t0 = nax_wfrag_i8_k<N>(wp, lane, inv_sw_h);
    \\        const uint2 t1 = nax_wfrag_i8_k<N>(wp + k_step, lane, inv_sw_h);
    \\        wp += 2u * k_step;
    \\        bp[0] = t0.x; bp[1] = t0.y;
    \\        bp[2] = t1.x; bp[3] = t1.y;
    \\        const device int8_t *xk = xb + sub * 32u + uint(origin.x);
    \\        const uint r0o = min(uint(origin.y), rem) * uint(IDIM);
    \\        const uint r1o = min(uint(origin.y) + 8u, rem) * uint(IDIM);
    \\        ap[0] = *(const device uint *)(xk + r0o);
    \\        ap[1] = *(const device uint *)(xk + r1o);
    \\        ap[2] = *(const device uint *)(xk + r0o + 16u);
    \\        ap[3] = *(const device uint *)(xk + r1o + 16u);
    \\        const uint r2o = min(uint(origin.y) + 16u, rem) * uint(IDIM);
    \\        const uint r3o = min(uint(origin.y) + 24u, rem) * uint(IDIM);
    \\        ap[4] = *(const device uint *)(xk + r2o);
    \\        ap[5] = *(const device uint *)(xk + r3o);
    \\        ap[6] = *(const device uint *)(xk + r2o + 16u);
    \\        ap[7] = *(const device uint *)(xk + r3o + 16u);
    \\        if (sub == 0u) op_mul.run(left, right, cT);
    \\        else op_acc.run(left, right, cT);
    \\      }
    \\      const float s0 = xs[(size_t)(base_r + min(uint(origin.y), rem)) * (size_t)KB + kb];
    \\      if (__builtin_expect(s0 < 0.0f, 0)) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) acc0[c] = nax_i8_deq(cT[c], s0, acc0[c]);
    \\      } else {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) acc0[c] = metal::fma(float(cT[c]), s0, acc0[c]);
    \\      }
    \\      const float s1 = xs[(size_t)(base_r + min(uint(origin.y) + 8u, rem)) * (size_t)KB + kb];
    \\      if (__builtin_expect(s1 < 0.0f, 0)) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) acc1[c] = nax_i8_deq(cT[4u + c], s1, acc1[c]);
    \\      } else {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) acc1[c] = metal::fma(float(cT[4u + c]), s1, acc1[c]);
    \\      }
    \\      const float s2 = xs[(size_t)(base_r + min(uint(origin.y) + 16u, rem)) * (size_t)KB + kb];
    \\      if (__builtin_expect(s2 < 0.0f, 0)) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) acc2[c] = nax_i8_deq(cT[8u + c], s2, acc2[c]);
    \\      } else {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) acc2[c] = metal::fma(float(cT[8u + c]), s2, acc2[c]);
    \\      }
    \\      const float s3 = xs[(size_t)(base_r + min(uint(origin.y) + 24u, rem)) * (size_t)KB + kb];
    \\      if (__builtin_expect(s3 < 0.0f, 0)) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) acc3[c] = nax_i8_deq(cT[12u + c], s3, acc3[c]);
    \\      } else {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) acc3[c] = metal::fma(float(cT[12u + c]), s3, acc3[c]);
    \\      }
    \\    }
    \\    const float sw_f32 = 1.0f / float(inv_sw_h);
    \\    const uint sg_nlive = min(32u, run_end - base_r);
    \\    const size_t o0 = (size_t)(base_r + uint(origin.y)) * (size_t)ODIM + output_base + uint(origin.x);
    \\    if (uint(origin.y) < sg_nlive) *(device half4 *)(y + o0) = half4(acc0 * sw_f32);
    \\    if (uint(origin.y) + 8u < sg_nlive) *(device half4 *)(y + o0 + 8u * (size_t)ODIM) = half4(acc1 * sw_f32);
    \\    if (uint(origin.y) + 16u < sg_nlive) *(device half4 *)(y + o0 + 16u * (size_t)ODIM) = half4(acc2 * sw_f32);
    \\    if (uint(origin.y) + 24u < sg_nlive) *(device half4 *)(y + o0 + 24u * (size_t)ODIM) = half4(acc3 * sw_f32);
    \\  }
    \\  row = run_end;
    \\}
;

pub const MOE_GEMM_I8_BM32_TM_SOURCE = src_f16.metalReplaceFound(
    src_f16.metalReplaceFound(MOE_GEMM_I8_BM32_PACK_SOURCE, "(size_t)(output_base / TILE) * PACKED_W", "((size_t)(output_base / 32u) * (size_t)IT * 2u + (size_t)(sg & 1u)) * PACKED_W"),
    "(size_t)OT * PACKED_W",
    "2u * PACKED_W",
);
pub const BM32_RESIDENT_PACK_SOURCE = src_f16.residentGemm(MOE_GEMM_I8_BM32_PACK_SOURCE, false);
pub const BM32_RESIDENT_TM_SOURCE = src_f16.residentGemm(MOE_GEMM_I8_BM32_TM_SOURCE, true);

// ── BM=64, BN=64 (8 SGs) ──────────────────────────────────────────────────────────────────────────────────────
pub const MOE_GEMM_I8_BN64_PACK_SOURCE: [:0]const u8 =
    \\const bool grid_yx = (WIN >= 65536);
    \\const uint max_win = uint(WIN & 65535);
    \\const uint win = grid_yx ? uint(threadgroup_position_in_grid.x) : uint(threadgroup_position_in_grid.y);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_HW = N;
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint KB = uint(IDIM) / 128u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\const uint start = wstarts[win];
    \\const uint n = wnlive[win];
    \\if (n == 0u || n > max_win) return;
    \\const half inv_sw_h = as_type<half>(ushort(uint(INV_SW_H)));
    \\const short2 origin = nax_origin(lane);
    \\const uint output_base = (grid_yx ? uint(threadgroup_position_in_grid.y) : uint(threadgroup_position_in_grid.x)) * 64u;
    \\const uint last_row = uint(x_shape[0]) - 1u;
    \\const uint sg_m = (sg >> 1u) * 16u;
    \\const uint sg_n = (sg & 1u) * 2u;
    \\const uint d_sub = sg >> 1u;
    \\const uint d_kh = sg & 1u;
    \\threadgroup uint bT_tg[2][4][2][4][2][32];
    \\constexpr auto desc_mul = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    \\constexpr auto desc_acc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc_mul, execution_simdgroup> op_mul;
    \\matmul2d<desc_acc, execution_simdgroup> op_acc;
    \\uint row = start;
    \\const uint end = start + n;
    \\while (row < end) {
    \\  const uint run0 = row;
    \\  const uint eid = uint(eids[row]);
    \\  uint run_end = row + 1u;
    \\  while (run_end < end && uint(eids[run_end]) == eid) run_end++;
    \\  const uint nlive = run_end - row;
    \\  const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW);
    \\  const device uint *p0 = trellis_e + ((size_t)sg * (size_t)OT + (size_t)(output_base / TILE)) * PACKED_W;
    \\  const bool active = sg_m < nlive;
    \\  const uint row0 = run0 + sg_m;
    \\  const uint r0 = min(row0 + uint(origin.y), last_row);
    \\  const uint r1 = min(row0 + uint(origin.y) + 8u, last_row);
    \\  float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    \\  {
    \\    const uint2 t0 = nax_wfrag_i8_k<N>(p0, lane, inv_sw_h);
    \\    const uint2 t1 = nax_wfrag_i8_k<N>(p0 + PACKED_W, lane, inv_sw_h);
    \\    const uint2 t2 = nax_wfrag_i8_k<N>(p0 + 2u * PACKED_W, lane, inv_sw_h);
    \\    const uint2 t3 = nax_wfrag_i8_k<N>(p0 + 3u * PACKED_W, lane, inv_sw_h);
    \\    p0 += 8u * (size_t)OT * PACKED_W;
    \\    bT_tg[0][d_sub][d_kh][0][0][lane] = t0.x; bT_tg[0][d_sub][d_kh][0][1][lane] = t0.y;
    \\    bT_tg[0][d_sub][d_kh][1][0][lane] = t1.x; bT_tg[0][d_sub][d_kh][1][1][lane] = t1.y;
    \\    bT_tg[0][d_sub][d_kh][2][0][lane] = t2.x; bT_tg[0][d_sub][d_kh][2][1][lane] = t2.y;
    \\    bT_tg[0][d_sub][d_kh][3][0][lane] = t3.x; bT_tg[0][d_sub][d_kh][3][1][lane] = t3.y;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint kb = 0u; kb < KB; kb++) {
    \\    const uint buf = kb & 1u;
    \\    const uint nxt = buf ^ 1u;
    \\    if (kb + 1u < KB) {
    \\      const uint2 t0 = nax_wfrag_i8_k<N>(p0, lane, inv_sw_h);
    \\      const uint2 t1 = nax_wfrag_i8_k<N>(p0 + PACKED_W, lane, inv_sw_h);
    \\      const uint2 t2 = nax_wfrag_i8_k<N>(p0 + 2u * PACKED_W, lane, inv_sw_h);
    \\      const uint2 t3 = nax_wfrag_i8_k<N>(p0 + 3u * PACKED_W, lane, inv_sw_h);
    \\      p0 += 8u * (size_t)OT * PACKED_W;
    \\      bT_tg[nxt][d_sub][d_kh][0][0][lane] = t0.x; bT_tg[nxt][d_sub][d_kh][0][1][lane] = t0.y;
    \\      bT_tg[nxt][d_sub][d_kh][1][0][lane] = t1.x; bT_tg[nxt][d_sub][d_kh][1][1][lane] = t1.y;
    \\      bT_tg[nxt][d_sub][d_kh][2][0][lane] = t2.x; bT_tg[nxt][d_sub][d_kh][2][1][lane] = t2.y;
    \\      bT_tg[nxt][d_sub][d_kh][3][0][lane] = t3.x; bT_tg[nxt][d_sub][d_kh][3][1][lane] = t3.y;
    \\    }
    \\    if (active) {
    \\      auto left = op_mul.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\      auto right = op_mul.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\      auto cT = op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, int32_t>();
    \\      thread uint *ap = (thread uint *)&left;
    \\      thread uint *bp = (thread uint *)&right;
    \\      const device int8_t *x0 = x + (size_t)r0 * (size_t)IDIM + kb * 128u + uint(origin.x);
    \\      const device int8_t *x1 = x + (size_t)r1 * (size_t)IDIM + kb * 128u + uint(origin.x);
    \\      #pragma clang loop unroll(full)
    \\      for (uint sub = 0u; sub < 4u; sub++) {
    \\        const uint k_off = sub * 32u;
    \\        ap[0] = *(const device uint *)(x0 + k_off);
    \\        ap[1] = *(const device uint *)(x1 + k_off);
    \\        ap[2] = *(const device uint *)(x0 + k_off + 16u);
    \\        ap[3] = *(const device uint *)(x1 + k_off + 16u);
    \\        bp[0] = bT_tg[buf][sub][0][sg_n][0][lane];      bp[1] = bT_tg[buf][sub][0][sg_n][1][lane];
    \\        bp[2] = bT_tg[buf][sub][0][sg_n + 1u][0][lane]; bp[3] = bT_tg[buf][sub][0][sg_n + 1u][1][lane];
    \\        bp[4] = bT_tg[buf][sub][1][sg_n][0][lane];      bp[5] = bT_tg[buf][sub][1][sg_n][1][lane];
    \\        bp[6] = bT_tg[buf][sub][1][sg_n + 1u][0][lane]; bp[7] = bT_tg[buf][sub][1][sg_n + 1u][1][lane];
    \\        if (sub == 0u) op_mul.run(left, right, cT);
    \\        else op_acc.run(left, right, cT);
    \\      }
    \\      const float s0 = xs[(size_t)r0 * (size_t)KB + kb];
    \\      if (__builtin_expect(s0 < 0.0f, 0)) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) {
    \\          acc0[c] = nax_i8_deq(cT[c], s0, acc0[c]);
    \\          acc2[c] = nax_i8_deq(cT[8u + c], s0, acc2[c]);
    \\        }
    \\      } else {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) {
    \\          acc0[c] = metal::fma(float(cT[c]), s0, acc0[c]);
    \\          acc2[c] = metal::fma(float(cT[8u + c]), s0, acc2[c]);
    \\        }
    \\      }
    \\      const float s1 = xs[(size_t)r1 * (size_t)KB + kb];
    \\      if (__builtin_expect(s1 < 0.0f, 0)) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) {
    \\          acc1[c] = nax_i8_deq(cT[4u + c], s1, acc1[c]);
    \\          acc3[c] = nax_i8_deq(cT[12u + c], s1, acc3[c]);
    \\        }
    \\      } else {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) {
    \\          acc1[c] = metal::fma(float(cT[4u + c]), s1, acc1[c]);
    \\          acc3[c] = metal::fma(float(cT[12u + c]), s1, acc3[c]);
    \\        }
    \\      }
    \\    }
    \\    if (kb + 1u < KB) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  if (active) {
    \\    const float sw_f32 = 1.0f / float(inv_sw_h);
    \\    const uint sg_nlive = min(16u, nlive - sg_m);
    \\    const size_t o0 = (size_t)(row0 + uint(origin.y)) * (size_t)ODIM + output_base + sg_n * 16u + uint(origin.x);
    \\    const size_t o1 = o0 + 8u * (size_t)ODIM;
    \\    if (uint(origin.y) < sg_nlive) {
    \\      *(device half4 *)(y + o0) = half4(acc0 * sw_f32);
    \\      *(device half4 *)(y + o0 + 16u) = half4(acc2 * sw_f32);
    \\    }
    \\    if (uint(origin.y) + 8u < sg_nlive) {
    \\      *(device half4 *)(y + o1) = half4(acc1 * sw_f32);
    \\      *(device half4 *)(y + o1 + 16u) = half4(acc3 * sw_f32);
    \\    }
    \\  }
    \\  if (run_end < end) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  row = run_end;
    \\}
;

pub const MOE_GEMM_I8_BN64_TM_SOURCE: [:0]const u8 =
    \\const bool grid_yx = (WIN >= 65536);
    \\const uint max_win = uint(WIN & 65535);
    \\const uint win = grid_yx ? uint(threadgroup_position_in_grid.x) : uint(threadgroup_position_in_grid.y);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_HW = N;
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint KB = uint(IDIM) / 128u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\const uint start = wstarts[win];
    \\const uint n = wnlive[win];
    \\if (n == 0u || n > max_win) return;
    \\const half inv_sw_h = as_type<half>(ushort(uint(INV_SW_H)));
    \\const short2 origin = nax_origin(lane);
    \\const uint output_base = (grid_yx ? uint(threadgroup_position_in_grid.y) : uint(threadgroup_position_in_grid.x)) * 64u;
    \\const uint last_row = uint(x_shape[0]) - 1u;
    \\const uint sg_m = (sg >> 1u) * 16u;
    \\const uint sg_n = (sg & 1u) * 2u;
    \\const uint d_sub = sg >> 1u;
    \\const uint d_kh = sg & 1u;
    \\const uint strip_stride = uint((size_t)IT * 2u * PACKED_W);
    \\threadgroup uint bT_tg[2][4][2][4][2][32];
    \\constexpr auto desc_mul = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    \\constexpr auto desc_acc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc_mul, execution_simdgroup> op_mul;
    \\matmul2d<desc_acc, execution_simdgroup> op_acc;
    \\uint row = start;
    \\const uint end = start + n;
    \\while (row < end) {
    \\  const uint run0 = row;
    \\  const uint eid = uint(eids[row]);
    \\  uint run_end = row + 1u;
    \\  while (run_end < end && uint(eids[run_end]) == eid) run_end++;
    \\  const uint nlive = run_end - row;
    \\  const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW);
    \\  const device uint *p0 = trellis_e + (size_t)(output_base / (2u * TILE)) * (size_t)strip_stride + (size_t)sg * 2u * PACKED_W;
    \\  const bool active = sg_m < nlive;
    \\  float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    \\  {
    \\    const device uint *p1 = p0 + strip_stride;
    \\    const uint2 t0 = nax_wfrag_i8_k<N>(p0, lane, inv_sw_h);
    \\    const uint2 t1 = nax_wfrag_i8_k<N>(p0 + PACKED_W, lane, inv_sw_h);
    \\    const uint2 t2 = nax_wfrag_i8_k<N>(p1, lane, inv_sw_h);
    \\    const uint2 t3 = nax_wfrag_i8_k<N>(p1 + PACKED_W, lane, inv_sw_h);
    \\    p0 += 16u * PACKED_W;
    \\    bT_tg[0][d_sub][d_kh][0][0][lane] = t0.x; bT_tg[0][d_sub][d_kh][0][1][lane] = t0.y;
    \\    bT_tg[0][d_sub][d_kh][1][0][lane] = t1.x; bT_tg[0][d_sub][d_kh][1][1][lane] = t1.y;
    \\    bT_tg[0][d_sub][d_kh][2][0][lane] = t2.x; bT_tg[0][d_sub][d_kh][2][1][lane] = t2.y;
    \\    bT_tg[0][d_sub][d_kh][3][0][lane] = t3.x; bT_tg[0][d_sub][d_kh][3][1][lane] = t3.y;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint kb = 0u; kb < KB; kb++) {
    \\    const uint buf = kb & 1u;
    \\    const uint nxt = buf ^ 1u;
    \\    if (kb + 1u < KB) {
    \\      const device uint *p1 = p0 + strip_stride;
    \\      const uint2 t0 = nax_wfrag_i8_k<N>(p0, lane, inv_sw_h);
    \\      const uint2 t1 = nax_wfrag_i8_k<N>(p0 + PACKED_W, lane, inv_sw_h);
    \\      const uint2 t2 = nax_wfrag_i8_k<N>(p1, lane, inv_sw_h);
    \\      const uint2 t3 = nax_wfrag_i8_k<N>(p1 + PACKED_W, lane, inv_sw_h);
    \\      p0 += 16u * PACKED_W;
    \\      bT_tg[nxt][d_sub][d_kh][0][0][lane] = t0.x; bT_tg[nxt][d_sub][d_kh][0][1][lane] = t0.y;
    \\      bT_tg[nxt][d_sub][d_kh][1][0][lane] = t1.x; bT_tg[nxt][d_sub][d_kh][1][1][lane] = t1.y;
    \\      bT_tg[nxt][d_sub][d_kh][2][0][lane] = t2.x; bT_tg[nxt][d_sub][d_kh][2][1][lane] = t2.y;
    \\      bT_tg[nxt][d_sub][d_kh][3][0][lane] = t3.x; bT_tg[nxt][d_sub][d_kh][3][1][lane] = t3.y;
    \\    }
    \\    if (active) {
    \\      const uint r0 = min(run0 + sg_m + uint(origin.y), last_row);
    \\      const uint r1 = min(run0 + sg_m + uint(origin.y) + 8u, last_row);
    \\      auto left = op_mul.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\      auto right = op_mul.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\      auto cT = op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, int32_t>();
    \\      thread uint *ap = (thread uint *)&left;
    \\      thread uint *bp = (thread uint *)&right;
    \\      const device int8_t *x0 = x + (size_t)r0 * (size_t)IDIM + kb * 128u + uint(origin.x);
    \\      const device int8_t *x1 = x + (size_t)r1 * (size_t)IDIM + kb * 128u + uint(origin.x);
    \\      #pragma clang loop unroll(full)
    \\      for (uint sub = 0u; sub < 4u; sub++) {
    \\        const uint k_off = sub * 32u;
    \\        ap[0] = *(const device uint *)(x0 + k_off);
    \\        ap[1] = *(const device uint *)(x1 + k_off);
    \\        ap[2] = *(const device uint *)(x0 + k_off + 16u);
    \\        ap[3] = *(const device uint *)(x1 + k_off + 16u);
    \\        bp[0] = bT_tg[buf][sub][0][sg_n][0][lane];      bp[1] = bT_tg[buf][sub][0][sg_n][1][lane];
    \\        bp[2] = bT_tg[buf][sub][0][sg_n + 1u][0][lane]; bp[3] = bT_tg[buf][sub][0][sg_n + 1u][1][lane];
    \\        bp[4] = bT_tg[buf][sub][1][sg_n][0][lane];      bp[5] = bT_tg[buf][sub][1][sg_n][1][lane];
    \\        bp[6] = bT_tg[buf][sub][1][sg_n + 1u][0][lane]; bp[7] = bT_tg[buf][sub][1][sg_n + 1u][1][lane];
    \\        if (sub == 0u) op_mul.run(left, right, cT);
    \\        else op_acc.run(left, right, cT);
    \\      }
    \\      const float s0 = xs[(size_t)r0 * (size_t)KB + kb];
    \\      if (__builtin_expect(s0 < 0.0f, 0)) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) {
    \\          acc0[c] = nax_i8_deq(cT[c], s0, acc0[c]);
    \\          acc2[c] = nax_i8_deq(cT[8u + c], s0, acc2[c]);
    \\        }
    \\      } else {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) {
    \\          acc0[c] = metal::fma(float(cT[c]), s0, acc0[c]);
    \\          acc2[c] = metal::fma(float(cT[8u + c]), s0, acc2[c]);
    \\        }
    \\      }
    \\      const float s1 = xs[(size_t)r1 * (size_t)KB + kb];
    \\      if (__builtin_expect(s1 < 0.0f, 0)) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) {
    \\          acc1[c] = nax_i8_deq(cT[4u + c], s1, acc1[c]);
    \\          acc3[c] = nax_i8_deq(cT[12u + c], s1, acc3[c]);
    \\        }
    \\      } else {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) {
    \\          acc1[c] = metal::fma(float(cT[4u + c]), s1, acc1[c]);
    \\          acc3[c] = metal::fma(float(cT[12u + c]), s1, acc3[c]);
    \\        }
    \\      }
    \\    }
    \\    if (kb + 1u < KB) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  if (active) {
    \\    const float sw_f32 = 1.0f / float(inv_sw_h);
    \\    const uint sg_nlive = min(16u, nlive - sg_m);
    \\    const size_t o0 = (size_t)(run0 + sg_m + uint(origin.y)) * (size_t)ODIM + output_base + sg_n * 16u + uint(origin.x);
    \\    const size_t o1 = o0 + 8u * (size_t)ODIM;
    \\    if (uint(origin.y) < sg_nlive) {
    \\      *(device half4 *)(y + o0) = half4(acc0 * sw_f32);
    \\      *(device half4 *)(y + o0 + 16u) = half4(acc2 * sw_f32);
    \\    }
    \\    if (uint(origin.y) + 8u < sg_nlive) {
    \\      *(device half4 *)(y + o1) = half4(acc1 * sw_f32);
    \\      *(device half4 *)(y + o1 + 16u) = half4(acc3 * sw_f32);
    \\    }
    \\  }
    \\  if (run_end < end) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  row = run_end;
    \\}
;

pub const BN64_RESIDENT_PACK_SOURCE: [:0]const u8 = src_f16.residentGemm(MOE_GEMM_I8_BN64_PACK_SOURCE, false);
pub const BN64_RESIDENT_TM_SOURCE: [:0]const u8 = src_f16.residentGemm(MOE_GEMM_I8_BN64_TM_SOURCE, true);
pub const BN64_RESIDENT_4SG_SOURCE: [:0]const u8 = src_f16.residentGemm(rg_kernels.MOE_GEMM_I8_BN64_SOURCE, true);

// ── BM=16, BN=128 (4 SGs) ─────────────────────────────────────────────────────────────────────────────────────
// The four 32-wide products form one 128-weight scale block. Keep their
// arithmetic and operand order identical in the two scheduling variants.
const bn128_substeps =
    \\      for (uint sub = 0u; sub < 4u; sub++) {
    \\        const uint2 t00 = nax_wfrag_i8_k<N>(wp, lane, inv_sw_h);
    \\        const uint2 t01 = nax_wfrag_i8_k<N>(wp + PACKED_W, lane, inv_sw_h);
    \\        const uint2 t10 = nax_wfrag_i8_k<N>(wp + k_step, lane, inv_sw_h);
    \\        const uint2 t11 = nax_wfrag_i8_k<N>(wp + k_step + PACKED_W, lane, inv_sw_h);
    \\        wp += 2u * k_step;
    \\        bp[0] = t00.x; bp[1] = t00.y; bp[2] = t01.x; bp[3] = t01.y;
    \\        bp[4] = t10.x; bp[5] = t10.y; bp[6] = t11.x; bp[7] = t11.y;
    \\        const device int8_t *xk = xb + sub * 32u + uint(origin.x);
    \\        const uint r0o = min(uint(origin.y), rem) * uint(IDIM);
    \\        const uint r1o = min(uint(origin.y) + 8u, rem) * uint(IDIM);
    \\        ap[0] = *(const device uint *)(xk + r0o);
    \\        ap[1] = *(const device uint *)(xk + r1o);
    \\        ap[2] = *(const device uint *)(xk + r0o + 16u);
    \\        ap[3] = *(const device uint *)(xk + r1o + 16u);
    \\        if (sub == 0u) op_mul.run(left, right, cT);
    \\        else op_acc.run(left, right, cT);
    \\      }
    \\
;
const bn128_rolled = "      #pragma clang loop unroll(disable)\n" ++ bn128_substeps;

pub const MOE_GEMM_I8_BN128_PACK_SOURCE: [:0]const u8 =
    \\const bool grid_yx = WIN >= 65536;
    \\const uint win = grid_yx ? uint(threadgroup_position_in_grid.x) : uint(threadgroup_position_in_grid.y);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_HW = N;
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint KB = uint(IDIM) / 128u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\const uint n = wnlive[win];
    \\if (n == 0u || n > uint(WIN & 65535)) return;
    \\const half inv_sw_h = as_type<half>(ushort(uint(INV_SW_H)));
    \\const short2 origin = nax_origin(lane);
    \\const uint output_base = (grid_yx ? uint(threadgroup_position_in_grid.y) : uint(threadgroup_position_in_grid.x)) * 128u + sg * 32u;
    \\const uint last_row = uint(x_shape[0]) - 1u;
    \\const size_t col_offset = (size_t)(output_base / TILE) * PACKED_W;
    \\const size_t k_step = (size_t)OT * PACKED_W;
    \\constexpr auto desc_mul = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    \\constexpr auto desc_acc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc_mul, execution_simdgroup> op_mul;
    \\matmul2d<desc_acc, execution_simdgroup> op_acc;
    \\uint row = wstarts[win];
    \\const uint end = row + n;
    \\while (row < end) {
    \\  const uint run0 = row;
    \\  const uint eid = uint(eids[row]);
    \\  uint run_end = row + 1u;
    \\  while (run_end < end && uint(eids[run_end]) == eid) run_end++;
    \\  const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW);
    \\  for (uint base_r = run0; base_r < run_end; base_r += 16u) {
    \\    if (base_r > last_row) break;
    \\    const uint rem = last_row - base_r;
    \\    const device int8_t *x_run = x + (size_t)base_r * (size_t)IDIM;
    \\    const device uint *wp = trellis_e + col_offset;
    \\    float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    \\    for (uint kb = 0u; kb < KB; kb++) {
    \\      auto left = op_mul.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\      auto right = op_mul.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\      auto cT = op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, int32_t>();
    \\      thread uint *ap = (thread uint *)&left;
    \\      thread uint *bp = (thread uint *)&right;
    \\      const device int8_t *xb = x_run + (size_t)kb * 128u;
    \\
++ bn128_rolled ++
    \\      // Finish one row before branching on the next scale so only two float4s cross each merge.
    \\      const float s0 = xs[(size_t)(base_r + min(uint(origin.y), rem)) * (size_t)KB + kb];
    \\      if (__builtin_expect(s0 < 0.0f, 0)) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) {
    \\          acc0[c] = nax_i8_deq(cT[c], s0, acc0[c]);
    \\          acc2[c] = nax_i8_deq(cT[8u + c], s0, acc2[c]);
    \\        }
    \\      } else {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) {
    \\          acc0[c] = fma(float(cT[c]), s0, acc0[c]);
    \\          acc2[c] = fma(float(cT[8u + c]), s0, acc2[c]);
    \\        }
    \\      }
    \\      const float s1 = xs[(size_t)(base_r + min(uint(origin.y) + 8u, rem)) * (size_t)KB + kb];
    \\      if (__builtin_expect(s1 < 0.0f, 0)) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) {
    \\          acc1[c] = nax_i8_deq(cT[4u + c], s1, acc1[c]);
    \\          acc3[c] = nax_i8_deq(cT[12u + c], s1, acc3[c]);
    \\        }
    \\      } else {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) {
    \\          acc1[c] = fma(float(cT[4u + c]), s1, acc1[c]);
    \\          acc3[c] = fma(float(cT[12u + c]), s1, acc3[c]);
    \\        }
    \\      }
    \\    }
    \\    const float sw_f32 = 1.0f / float(inv_sw_h);
    \\    const uint sg_nlive = min(16u, run_end - base_r);
    \\    const size_t o0 = (size_t)(base_r + uint(origin.y)) * ODIM + output_base + uint(origin.x);
    \\    const size_t o1 = o0 + 8u * uint(ODIM);
    \\    if (uint(origin.y) < sg_nlive) {
    \\      *(device half4 *)(y + o0) = half4(acc0 * sw_f32);
    \\      *(device half4 *)(y + o0 + 16u) = half4(acc2 * sw_f32);
    \\    }
    \\    if (uint(origin.y) + 8u < sg_nlive) {
    \\      *(device half4 *)(y + o1) = half4(acc1 * sw_f32);
    \\      *(device half4 *)(y + o1 + 16u) = half4(acc3 * sw_f32);
    \\    }
    \\  }
    \\  row = run_end;
    \\}
;

const bn128_tm = src_f16.metalReplaceFound(
    src_f16.metalReplaceFound(MOE_GEMM_I8_BN128_PACK_SOURCE, "(size_t)(output_base / TILE) * PACKED_W", "(size_t)(output_base / 32u) * (size_t)IT * 2u * PACKED_W"),
    "(size_t)OT * PACKED_W",
    "2u * PACKED_W",
);
// TRELLIS_LANE_FIRST selects PAIR1 at pipeline creation. Keep the
// existing loop for scalar codebooks and pack-order weights.
pub const MOE_GEMM_I8_BN128_TM_SOURCE = src_f16.metalReplaceFound(
    bn128_tm,
    bn128_rolled,
    "      if (TRELLIS_LANE_FIRST == 1u) {\n      #pragma clang loop unroll_count(4)\n" ++ bn128_substeps ++
        "      } else {\n" ++ bn128_rolled ++ "      }\n",
);
pub const BN128_RESIDENT_PACK_SOURCE = src_f16.residentGemm(MOE_GEMM_I8_BN128_PACK_SOURCE, false);
pub const BN128_RESIDENT_TM_SOURCE = src_f16.residentGemm(MOE_GEMM_I8_BN128_TM_SOURCE, true);
