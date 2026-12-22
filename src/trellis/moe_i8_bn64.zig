//! Routed-MoE INT8 NAX GEMM at `BM=64, BN=64` with `8` simdgroups (`256` threads = `4M x 2N`):
//! Each SG owns only `16x32` (`16` accumulators + `16` `cT` regs -> <= 95 GPRs, 0 B spill),
//! while all 8 SGs collaboratively decode all 32 trellis tiles of a `K=128` block (4 tiles/SG)
//! into a 16 KiB zero-bank-conflict double-buffered threadgroup buffer `bT_tg[2][4][2][4][2][32]`.
//! Serves high-M expert runs (`M_expert >= 65`) in both `.pack` and `.tile_major` (`pair_major`)
//! orders and resident tile slices (`IT_STRIDE`, `OT_STRIDE`, `IT_LO`, `OT_LO`).
const std = @import("std");
const mlx = @import("tensor_host").tensor;
const host_side = @import("host_side.zig");
const exl3 = @import("expert_trellis.zig");
const kernels = @import("expert_trellis_kernels.zig");
const kernel_src = @import("kernel_source.zig");
const src_f16 = @import("kernels_source_f16.zig");
const rg_kernels = @import("rate_groups_kernels.zig");

/// Output columns one threadgroup owns (2 column halves x 32 columns).
pub const BN: c_int = 64;

/// Threads per threadgroup (8 simdgroups = 4M x 2N).
pub const THREADS: c_int = 256;

/// Test telemetry counter for `8-SG 64x64` dispatches.
pub var calls: u64 = 0;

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

pub const RESIDENT_PACK_SOURCE: [:0]const u8 = src_f16.residentGemm(MOE_GEMM_I8_BN64_PACK_SOURCE, false);
pub const RESIDENT_TM_SOURCE: [:0]const u8 = src_f16.residentGemm(MOE_GEMM_I8_BN64_TM_SOURCE, true);
/// Legacy alias for pair-major resident source.
pub const RESIDENT_SOURCE: [:0]const u8 = RESIDENT_TM_SOURCE;
/// 4-SG (`128` threads) pair-major `BM=64, BN=64` resident source, retained for wide 64-core M5 Ultra (`Class.d`).
pub const RESIDENT_4SG_SOURCE: [:0]const u8 = src_f16.residentGemm(rg_kernels.MOE_GEMM_I8_BN64_SOURCE, true);

const Key = struct {
    tiles: kernels.TileView,
    it_stride: c_int,
    ot_stride: c_int,
    n: u32,
    rows: c_int,
    win: c_int,
    inv_sw: u16,
};

var cfgs: kernel_src.CfgCache(Key, 64) = .{};
var cfgs_4sg: kernel_src.CfgCache(Key, 64) = .{};

var kernel_slots: [2]kernel_src.KernelSlots = @splat(kernel_src.no_kernels);
var kernel_slots_4sg: kernel_src.KernelSlots = kernel_src.no_kernels;

pub const pack_name = "sushi_trellis_resident_gemm_i8_bn64";
pub const tm_name = "sushi_trellis_resident_gemm_i8_pm_bn64";
pub const tm_4sg_name = "sushi_trellis_resident_gemm_i8_pm_bn64_4sg";
pub const kernel_name = tm_name;

/// Whether the 4-SG (`128`t) pair-major `BM=64, BN=64` kernel can run this GEMM.
pub fn serves4Sg(tiles: kernels.TileView, order: kernels.TileOrder) bool {
    return kernels.gemmNaxOn() and order == .tile_major and tiles.ot > 0 and @rem(tiles.ot * 16, BN) == 0 and @rem(tiles.ot_lo, 4) == 0;
}

/// Whether the `8-SG 64x64` kernel can run this GEMM: NAX active, a whole number of 64-column threadgroups,
/// and even `ot_lo` for pair-major tile views.
pub fn serves(tiles: kernels.TileView, order: kernels.TileOrder) bool {
    return kernels.gemmNaxOn() and tiles.ot > 0 and @rem(tiles.ot * 16, BN) == 0 and
        (order == .pack or @rem(tiles.ot_lo, 2) == 0);
}

pub fn grid(out_dim: c_int, nwin: c_int, yx: bool) ![2]c_int {
    if (out_dim <= 0 or @rem(out_dim, BN) != 0 or nwin <= 0) return error.BadTrellisShape;
    const col_tgs = @divExact(out_dim, BN);
    const gx = std.math.mul(c_int, if (yx) nwin else col_tgs, THREADS) catch return error.BadTrellisShape;
    return .{ gx, if (yx) col_tgs else nwin };
}

pub fn kernel(dec: exl3.Decode, order: kernels.TileOrder) !mlx.mlx_fast_metal_kernel {
    const pm = order == .tile_major;
    const ins = [_][*:0]const u8{ "x", "xs", "trellis", "eids", "wstarts", "wnlive" };
    return kernel_src.codebookKernelWith(&kernel_slots[@intFromBool(pm)], dec, if (pm) tm_name else pack_name, &ins, &.{"y"}, if (pm) RESIDENT_TM_SOURCE else RESIDENT_PACK_SOURCE, src_f16.GEMM_NAX_INCLUDES ++ src_f16.GEMM_NAX_FRAGS);
}

/// Pair-major compatibility entry point (`gemmSortedOrdered` with `.tile_major`).
pub fn gemmSorted(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    xs: mlx.mlx_array,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
    tab: kernels.WindowTable,
    tiles: kernels.TileView,
    into: ?mlx.mlx_array,
) !mlx.mlx_array {
    return gemmSortedOrdered(s, x, xs, trellis, eids, win, tab, .tile_major, tiles, into, kernels.activeDecode());
}

/// One `8-SG 64x64` GEMM of `x` (int8 rows with per-128 scales) against the expert trellises named by `eids`,
/// over window table `tab` in `.pack` or `.tile_major` order, written over `into` where given.
pub fn gemmSortedOrdered(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    xs: mlx.mlx_array,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
    tab: kernels.WindowTable,
    order: kernels.TileOrder,
    tiles: kernels.TileView,
    into: ?mlx.mlx_array,
    dec: exl3.Decode,
) !mlx.mlx_array {
    const scope = host_side.enter(s);
    defer scope.end();
    const ts = mlx.getShape(trellis);
    const sh = mlx.getShape(x);
    const ss = mlx.getShape(xs);
    if (ts.len != 4 or sh.len != 2 or ss.len != 2 or !tiles.fits(ts[1], ts[2]) or sh[1] != tiles.it * 16 or sh[0] <= 0 or
        @rem(tiles.it, 8) != 0 or mlx.mlx_array_dtype(trellis) != .uint16 or mlx.mlx_array_dtype(x) != .int8 or mlx.mlx_array_dtype(xs) != .float32 or
        ss[0] != sh[0] or ss[1] != @divExact(tiles.it, 8) or !kernels.gemmNaxOn() or tab.nwin <= 0 or win <= 0 or
        win > kernels.GEMM_I8_WINDOW_MAX_ROWS or !serves(tiles, order)) return error.BadTrellisShape;
    const rate = try kernels.packedRate(ts[3]);
    const eff_dec = dec.effectiveForRate(rate);
    const ws = exl3.int8WeightScale(eff_dec, rate) orelse return error.BadTrellisShape;
    const out_dim = tiles.ot * 16;
    const yx = kernels.gemmGridYx(sh[1], out_dim, tab.nwin, win);
    const eff_win: c_int = if (yx) win + 65536 else win;
    const key: Key = .{ .tiles = tiles, .it_stride = ts[1], .ot_stride = ts[2], .rows = sh[0], .n = rate.n, .win = eff_win, .inv_sw = ws.inv_sw_h_bits };
    const cfg = cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ sh[0], out_dim }, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, THREADS, 1, 1));
        inline for (.{ "NHW", "IDIM", "ODIM", "WIN", "IT_STRIDE", "OT_STRIDE", "IT_LO", "OT_LO", "INV_SW_H" }, .{ @as(c_int, @intCast(rate.n)), sh[1], out_dim, eff_win, ts[1], ts[2], tiles.it_lo, tiles.ot_lo, @as(c_int, ws.inv_sw_h_bits) }) |name, value|
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, value));
        cfgs.put(key, c);
        break :blk c;
    };
    const dims = try grid(out_dim, tab.nwin, yx);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, dims[0], dims[1], 1));
    const k = try kernel(eff_dec, order);
    const inputs = [_]mlx.mlx_array{ x, xs, trellis, eids, tab.starts, tab.nlives };
    const ov = if (into) |t|
        try kernels.applyOutsInto(s, k, &inputs, cfg, 1, t)
    else
        try kernels.applyOuts(s, k, &inputs, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    if (@import("builtin").is_test) {
        calls += 1;
        if (order == .pack and into != null) kernels.pack_i8_into_windows += @intCast(tab.nwin);
    }
    kernels.noteNaxI8Dispatch(rate.n);
    return out;
}

/// 4-SG (`128`t) pair-major `BM=64, BN=64` GEMM for wide `Class.d` (M5 Ultra) prefill.
pub fn gemmSorted4Sg(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    xs: mlx.mlx_array,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
    tab: kernels.WindowTable,
    tiles: kernels.TileView,
    into: ?mlx.mlx_array,
    dec: exl3.Decode,
) !mlx.mlx_array {
    const scope = host_side.enter(s);
    defer scope.end();
    const ts = mlx.getShape(trellis);
    const sh = mlx.getShape(x);
    const ss = mlx.getShape(xs);
    if (ts.len != 4 or sh.len != 2 or ss.len != 2 or !tiles.fits(ts[1], ts[2]) or sh[1] != tiles.it * 16 or sh[0] <= 0 or
        @rem(tiles.it, 8) != 0 or mlx.mlx_array_dtype(trellis) != .uint16 or mlx.mlx_array_dtype(x) != .int8 or mlx.mlx_array_dtype(xs) != .float32 or
        ss[0] != sh[0] or ss[1] != @divExact(tiles.it, 8) or !kernels.gemmNaxOn() or tab.nwin <= 0 or win <= 0 or
        win > kernels.GEMM_I8_WINDOW_MAX_ROWS or !serves4Sg(tiles, .tile_major)) return error.BadTrellisShape;
    const rate = try kernels.packedRate(ts[3]);
    const eff_dec = dec.effectiveForRate(rate);
    const ws = exl3.int8WeightScale(eff_dec, rate) orelse return error.BadTrellisShape;
    const out_dim = tiles.ot * 16;
    const yx = kernels.gemmGridYx(sh[1], out_dim, tab.nwin, win);
    const eff_win: c_int = if (yx) win + 65536 else win;
    const key: Key = .{ .tiles = tiles, .it_stride = ts[1], .ot_stride = ts[2], .rows = sh[0], .n = rate.n, .win = eff_win, .inv_sw = ws.inv_sw_h_bits };
    const cfg = cfgs_4sg.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ sh[0], out_dim }, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        inline for (.{ "NHW", "IDIM", "ODIM", "WIN", "IT_STRIDE", "OT_STRIDE", "IT_LO", "OT_LO", "INV_SW_H" }, .{ @as(c_int, @intCast(rate.n)), sh[1], out_dim, eff_win, ts[1], ts[2], tiles.it_lo, tiles.ot_lo, @as(c_int, ws.inv_sw_h_bits) }) |name, value|
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, value));
        cfgs_4sg.put(key, c);
        break :blk c;
    };
    const col_tgs = @divExact(out_dim, BN);
    const gx = std.math.mul(c_int, if (yx) tab.nwin else col_tgs, 128) catch return error.BadTrellisShape;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, if (yx) col_tgs else tab.nwin, 1));
    const ins = [_][*:0]const u8{ "x", "xs", "trellis", "eids", "wstarts", "wnlive" };
    const k = try kernel_src.codebookKernelWith(&kernel_slots_4sg, eff_dec, tm_4sg_name, &ins, &.{"y"}, RESIDENT_4SG_SOURCE, src_f16.GEMM_NAX_INCLUDES ++ src_f16.GEMM_NAX_FRAGS);
    const inputs = [_]mlx.mlx_array{ x, xs, trellis, eids, tab.starts, tab.nlives };
    const ov = if (into) |t|
        try kernels.applyOutsInto(s, k, &inputs, cfg, 1, t)
    else
        try kernels.applyOuts(s, k, &inputs, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    kernels.noteNaxI8Dispatch(rate.n);
    return out;
}
