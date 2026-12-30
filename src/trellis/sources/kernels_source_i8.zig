//! Pure Metal source templates for EXL3 INT8 NAX prefill GEMM (MoE & dense) and per-128-block
//! Hadamard -> INT8 activation quantization. Imports only `kernels_source_f16.zig`.
const std = @import("std");
const src_f16 = @import("kernels_source_f16.zig");

/// Direct `int8 x int8 -> int32` NAX MoE GEMM (`BM=64, BN=32`, 4 SGs collaboratively decoding 16 trellis
/// tiles per `K=128` into double-buffered 8 KiB `uint4 bT_tg[2][4][2][32]` with 128-bit TG loads/stores,
/// `grid_yx` support via `WIN >= 65536`, and 16 rows/SG `16x32x32` MMA with separated register phases).
pub const GEMM_NAX_I8_SOURCE: [:0]const u8 =
    \\const bool grid_yx = (WIN >= 65536);
    \\const uint max_win = uint(WIN & 65535);
    \\uint win = grid_yx ? uint(threadgroup_position_in_grid.x) : uint(threadgroup_position_in_grid.y);
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\uint lane = uint(thread_index_in_simdgroup);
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
    \\const float sw_f32 = 1.0f / float(inv_sw_h);
    \\const short2 origin = nax_origin(lane);
    \\const uint output_base = (grid_yx ? uint(threadgroup_position_in_grid.y) : uint(threadgroup_position_in_grid.x)) * 32u;
    \\const uint last_row = uint(x_shape[0]) - 1u;
    \\const uint d_sub = sg >> 1u;
    \\const uint d_kh = sg & 1u;
    \\threadgroup uint4 bT_tg[2][4][2][32];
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
    \\  const device uint *wp = trellis_e + ((size_t)sg * (size_t)OT + (size_t)(output_base / TILE)) * PACKED_W;
    \\  const uint sg_row = sg * 16u;
    \\  const bool active = sg_row < nlive;
    \\  const uint sg_nlive = active ? min(16u, nlive - sg_row) : 0u;
    \\  const uint row0 = run0 + sg_row;
    \\  const uint r0 = min(row0 + uint(origin.y), last_row);
    \\  const uint r1 = min(row0 + uint(origin.y) + 8u, last_row);
    \\  float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    \\  #pragma clang loop unroll(disable)
    \\  for (uint kb = 0u; kb < KB; kb++) {
    \\    const uint buf = kb & 1u;
    \\    #pragma clang loop unroll(disable)
    \\    for (uint i = 0u; i < 2u; i++) {
    \\      const uint2 t0 = nax_wfrag_i8_k<N>(wp, lane, inv_sw_h);
    \\      const uint2 t1 = nax_wfrag_i8_k<N>(wp + PACKED_W, lane, inv_sw_h);
    \\      wp += 4u * (size_t)OT * PACKED_W;
    \\      bT_tg[buf][d_sub + 2u * i][d_kh][lane] = uint4(t0.x, t0.y, t1.x, t1.y);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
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
    \\        const uint4 lo = bT_tg[buf][sub][0][lane];
    \\        const uint4 hi = bT_tg[buf][sub][1][lane];
    \\        bp[0] = lo.x; bp[1] = lo.y; bp[2] = lo.z; bp[3] = lo.w;
    \\        bp[4] = hi.x; bp[5] = hi.y; bp[6] = hi.z; bp[7] = hi.w;
    \\        if (sub == 0u) op_mul.run(left, right, cT);
    \\        else op_acc.run(left, right, cT);
    \\      }
    \\      const float s0 = xs[(size_t)r0 * (size_t)KB + kb];
    \\      const float s1 = xs[(size_t)r1 * (size_t)KB + kb];
    \\      const float4 v0 = float4(cT[0], cT[1], cT[2], cT[3]);
    \\      const float4 v1 = float4(cT[4], cT[5], cT[6], cT[7]);
    \\      const float4 v2 = float4(cT[8], cT[9], cT[10], cT[11]);
    \\      const float4 v3 = float4(cT[12], cT[13], cT[14], cT[15]);
    \\      if (__builtin_expect((s0 < 0.0f) || (s1 < 0.0f), 0)) {
    \\        acc0 = s0 < 0.0f ? acc0 + ldexp(v0 * (-s0), int4(-64)) : metal::fma(v0, float4(s0), acc0);
    \\        acc1 = s1 < 0.0f ? acc1 + ldexp(v1 * (-s1), int4(-64)) : metal::fma(v1, float4(s1), acc1);
    \\        acc2 = s0 < 0.0f ? acc2 + ldexp(v2 * (-s0), int4(-64)) : metal::fma(v2, float4(s0), acc2);
    \\        acc3 = s1 < 0.0f ? acc3 + ldexp(v3 * (-s1), int4(-64)) : metal::fma(v3, float4(s1), acc3);
    \\      } else {
    \\        acc0 = metal::fma(v0, float4(s0), acc0);
    \\        acc1 = metal::fma(v1, float4(s1), acc1);
    \\        acc2 = metal::fma(v2, float4(s0), acc2);
    \\        acc3 = metal::fma(v3, float4(s1), acc3);
    \\      }
    \\    }
    \\  }
    \\  if (active) {
    \\    const uint col = output_base + uint(origin.x);
    \\    const size_t off = (size_t)(row0 + uint(origin.y)) * (size_t)ODIM + col;
    \\    const bool l0 = uint(origin.y) < sg_nlive;
    \\    const bool l1 = uint(origin.y) + 8u < sg_nlive;
    \\    if (col < uint(ODIM)) {
    \\      if (uint(ODIM) - col >= 4u) {
    \\        if (l0) *(device half4 *)(y + off) = half4(acc0 * sw_f32);
    \\        if (l1) *(device half4 *)(y + off + (size_t)ODIM * 8u) = half4(acc1 * sw_f32);
    \\      } else {
    \\        const uint tail = uint(ODIM) - col;
    \\        if (l0) {
    \\          const half4 h0 = half4(acc0 * sw_f32);
    \\          y[off] = h0.x;
    \\          if (tail > 1u) y[off + 1u] = h0.y;
    \\          if (tail > 2u) y[off + 2u] = h0.z;
    \\        }
    \\        if (l1) {
    \\          const half4 h1 = half4(acc1 * sw_f32);
    \\          const size_t off1 = off + (size_t)ODIM * 8u;
    \\          y[off1] = h1.x;
    \\          if (tail > 1u) y[off1 + 1u] = h1.y;
    \\          if (tail > 2u) y[off1 + 2u] = h1.z;
    \\        }
    \\      }
    \\      if (col + 16u < uint(ODIM)) {
    \\        if (uint(ODIM) - (col + 16u) >= 4u) {
    \\          if (l0) *(device half4 *)(y + off + 16u) = half4(acc2 * sw_f32);
    \\          if (l1) *(device half4 *)(y + off + (size_t)ODIM * 8u + 16u) = half4(acc3 * sw_f32);
    \\        } else {
    \\          const uint tail2 = uint(ODIM) - (col + 16u);
    \\          if (l0) {
    \\            const half4 h2 = half4(acc2 * sw_f32);
    \\            y[off + 16u] = h2.x;
    \\            if (tail2 > 1u) y[off + 16u + 1u] = h2.y;
    \\            if (tail2 > 2u) y[off + 16u + 2u] = h2.z;
    \\          }
    \\          if (l1) {
    \\            const half4 h3 = half4(acc3 * sw_f32);
    \\            const size_t off3 = off + (size_t)ODIM * 8u + 16u;
    \\            y[off3] = h3.x;
    \\            if (tail2 > 1u) y[off3 + 1u] = h3.y;
    \\            if (tail2 > 2u) y[off3 + 2u] = h3.z;
    \\          }
    \\        }
    \\      }
    \\    }
    \\  }
    \\  if (run_end < end) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  row = run_end;
    \\}
;

pub const GEMM_NAX_I8_TM_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(
    src_f16.metalReplaceFound(
        GEMM_NAX_I8_SOURCE,
        "const device uint *wp = trellis_e + ((size_t)sg * (size_t)OT + (size_t)(output_base / TILE)) * PACKED_W;",
        "const device uint *wp = trellis_e + ((size_t)(output_base / (2u * TILE)) * (size_t)IT * 2u + (size_t)sg * 2u) * PACKED_W;",
    ),
    "wp += 4u * (size_t)OT * PACKED_W;",
    "wp += 8u * PACKED_W;",
);

pub const GEMM_NAX_I8_DENSE_SOURCE: [:0]const u8 =
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\uint lane = uint(thread_index_in_simdgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint KB = uint(IDIM) / 128u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\const half inv_sw_h = as_type<half>(ushort(uint(INV_SW_H)));
    \\const float sw_f32 = 1.0f / float(inv_sw_h);
    \\const short2 origin = nax_origin(lane);
    \\const uint grp = uint(threadgroup_position_in_grid.z);
    \\const uint groups = uint(threadgroups_per_grid.z);
    \\const uint rows = uint(x_shape[0]) / groups;
    \\const uint row_base = grp * rows;
    \\const uint last_row = row_base + rows - 1u;
    \\const uint output_base = uint(threadgroup_position_in_grid.x) * 32u;
    \\const uint row_in_grp = uint(threadgroup_position_in_grid.y) * 128u + sg * 32u;
    \\const bool active = row_in_grp < rows;
    \\const uint nlive = active ? min(32u, rows - row_in_grp) : 0u;
    \\const uint row0 = row_base + row_in_grp;
    \\const device uint *trellis_g = (const device uint *)trellis + (size_t)grp * (size_t)IT * (size_t)OT * PACKED_W;
    \\const uint sg_k = sg >> 1u;
    \\const uint sg_n = sg & 1u;
    \\const device uint *wp = trellis_g + ((size_t)sg_k * (size_t)OT + (size_t)(output_base / TILE + sg_n)) * PACKED_W;
    \\threadgroup uint bT_tg[2][4][4][2][32];
    \\constexpr auto desc_mul = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    \\constexpr auto desc_acc = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc_mul, execution_simdgroup> op_mul;
    \\matmul2d<desc_acc, execution_simdgroup> op_acc;
    \\float acc[32];
    \\for (uint s = 0u; s < 32u; s++) acc[s] = 0.0f;
    \\const uint r0 = min(row0 + uint(origin.y), last_row);
    \\const uint r1 = min(row0 + uint(origin.y) + 8u, last_row);
    \\const uint r2 = min(row0 + 16u + uint(origin.y), last_row);
    \\const uint r3 = min(row0 + 16u + uint(origin.y) + 8u, last_row);
    \\const device int8_t *x0 = x + (size_t)r0 * (size_t)IDIM + uint(origin.x);
    \\const device int8_t *x1 = x + (size_t)r1 * (size_t)IDIM + uint(origin.x);
    \\const device int8_t *x2 = x + (size_t)r2 * (size_t)IDIM + uint(origin.x);
    \\const device int8_t *x3 = x + (size_t)r3 * (size_t)IDIM + uint(origin.x);
    \\const size_t xsb0 = (size_t)r0 * (size_t)KB;
    \\const size_t xsb1 = (size_t)r1 * (size_t)KB;
    \\const size_t xsb2 = (size_t)r2 * (size_t)KB;
    \\const size_t xsb3 = (size_t)r3 * (size_t)KB;
    \\#pragma clang loop unroll(full)
    \\for (uint sub = 0u; sub < 4u; sub++) {
    \\  const uint2 t = nax_wfrag_i8_k<N>(wp, lane, inv_sw_h);
    \\  wp += 2u * (size_t)OT * PACKED_W;
    \\  bT_tg[0][sub][sg][0][lane] = t.x;
    \\  bT_tg[0][sub][sg][1][lane] = t.y;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (uint kb = 0u; kb < KB; kb++) {
    \\  const uint buf = kb & 1u;
    \\  const uint nxt = buf ^ 1u;
    \\  if (active) {
    \\    auto left = op_mul.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\    auto right = op_mul.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\    auto cT = op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, int32_t>();
    \\    thread uint *ap = (thread uint *)&left;
    \\    thread uint *bp = (thread uint *)&right;
    \\    #pragma clang loop unroll(full)
    \\    for (uint sub = 0u; sub < 4u; sub++) {
    \\      const uint k_off = kb * 128u + sub * 32u;
    \\      ap[0] = *(const device uint *)(x0 + k_off);
    \\      ap[1] = *(const device uint *)(x1 + k_off);
    \\      ap[2] = *(const device uint *)(x0 + k_off + 16u);
    \\      ap[3] = *(const device uint *)(x1 + k_off + 16u);
    \\      ap[4] = *(const device uint *)(x2 + k_off);
    \\      ap[5] = *(const device uint *)(x3 + k_off);
    \\      ap[6] = *(const device uint *)(x2 + k_off + 16u);
    \\      ap[7] = *(const device uint *)(x3 + k_off + 16u);
    \\      bp[0] = bT_tg[buf][sub][0][0][lane]; bp[1] = bT_tg[buf][sub][0][1][lane];
    \\      bp[2] = bT_tg[buf][sub][1][0][lane]; bp[3] = bT_tg[buf][sub][1][1][lane];
    \\      bp[4] = bT_tg[buf][sub][2][0][lane]; bp[5] = bT_tg[buf][sub][2][1][lane];
    \\      bp[6] = bT_tg[buf][sub][3][0][lane]; bp[7] = bT_tg[buf][sub][3][1][lane];
    \\      if (sub == 0u) op_mul.run(left, right, cT);
    \\      else op_acc.run(left, right, cT);
    \\    }
    \\    const float s0 = xs[xsb0 + kb], s1 = xs[xsb1 + kb], s2 = xs[xsb2 + kb], s3 = xs[xsb3 + kb];
    \\    if (__builtin_expect((s0 < 0.0f) || (s1 < 0.0f) || (s2 < 0.0f) || (s3 < 0.0f), 0)) {
    \\      for (uint c = 0u; c < 4u; c++) {
    \\        acc[0u + c] = nax_i8_deq(cT[0u + c], s0, acc[0u + c]);
    \\        acc[4u + c] = nax_i8_deq(cT[4u + c], s1, acc[4u + c]);
    \\        acc[8u + c] = nax_i8_deq(cT[8u + c], s0, acc[8u + c]);
    \\        acc[12u + c] = nax_i8_deq(cT[12u + c], s1, acc[12u + c]);
    \\        acc[16u + c] = nax_i8_deq(cT[16u + c], s2, acc[16u + c]);
    \\        acc[20u + c] = nax_i8_deq(cT[20u + c], s3, acc[20u + c]);
    \\        acc[24u + c] = nax_i8_deq(cT[24u + c], s2, acc[24u + c]);
    \\        acc[28u + c] = nax_i8_deq(cT[28u + c], s3, acc[28u + c]);
    \\      }
    \\    } else {
    \\      #pragma clang loop unroll(full)
    \\      for (uint c = 0u; c < 4u; c++) {
    \\        acc[0u + c] = fma(float(cT[0u + c]), s0, acc[0u + c]);
    \\        acc[4u + c] = fma(float(cT[4u + c]), s1, acc[4u + c]);
    \\        acc[8u + c] = fma(float(cT[8u + c]), s0, acc[8u + c]);
    \\        acc[12u + c] = fma(float(cT[12u + c]), s1, acc[12u + c]);
    \\        acc[16u + c] = fma(float(cT[16u + c]), s2, acc[16u + c]);
    \\        acc[20u + c] = fma(float(cT[20u + c]), s3, acc[20u + c]);
    \\        acc[24u + c] = fma(float(cT[24u + c]), s2, acc[24u + c]);
    \\        acc[28u + c] = fma(float(cT[28u + c]), s3, acc[28u + c]);
    \\      }
    \\    }
    \\  }
    \\  if (kb + 1u < KB) {
    \\    #pragma clang loop unroll(full)
    \\    for (uint sub = 0u; sub < 4u; sub++) {
    \\      const uint2 t = nax_wfrag_i8_k<N>(wp, lane, inv_sw_h);
    \\      wp += 2u * (size_t)OT * PACKED_W;
    \\      bT_tg[nxt][sub][sg][0][lane] = t.x;
    \\      bT_tg[nxt][sub][sg][1][lane] = t.y;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\if (active) nax_i8_store32(acc, y, row0, uint(ODIM), output_base, origin, nlive, sw_f32);
;

/// Loads `[xb + lane + {0,32,64,96}]` into `float x0..x3` without Metal fast-math FTZ losing BF16 subnormals
/// or tiny normals (`max_ab < 0x0E00u`), setting `pre_var` true when scaled up by `2^64`.
pub fn i8Load4Block(comptime pre_var: []const u8) []const u8 {
    return "  float x0, x1, x2, x3;\n" ++
        "  bool " ++ pre_var ++ " = false;\n" ++
        "  if constexpr (sizeof(x[0]) == 2) {\n" ++
        "    auto x_val = x[0];\n" ++
        "    if constexpr (float(decltype(x_val)(1.00390625f)) == 1.0f) {\n" ++
        "      const device ushort *xp = (const device ushort *)x;\n" ++
        "      const uint u0 = xp[xb + lane];\n" ++
        "      const uint u1 = xp[xb + lane + 32u];\n" ++
        "      const uint u2 = xp[xb + lane + 64u];\n" ++
        "      const uint u3 = xp[xb + lane + 96u];\n" ++
        "      const uint a0 = u0 & 0x7FFFu, a1 = u1 & 0x7FFFu, a2 = u2 & 0x7FFFu, a3 = u3 & 0x7FFFu;\n" ++
        "      const uint max_ab = simd_max(max(max(a0, a1), max(a2, a3)));\n" ++
        "      " ++ pre_var ++ " = (max_ab > 0u) && (max_ab < 0x0E00u);\n" ++
        "      if (" ++ pre_var ++ ") {\n" ++
        "        x0 = (a0 == 0u) ? 0.0f : ((a0 < 0x0080u) ? (((u0 & 0x8000u) ? -1.0f : 1.0f) * float(a0) * 0x1.0p-69f) : as_type<float>((u0 + 0x2000u) << 16u));\n" ++
        "        x1 = (a1 == 0u) ? 0.0f : ((a1 < 0x0080u) ? (((u1 & 0x8000u) ? -1.0f : 1.0f) * float(a1) * 0x1.0p-69f) : as_type<float>((u1 + 0x2000u) << 16u));\n" ++
        "        x2 = (a2 == 0u) ? 0.0f : ((a2 < 0x0080u) ? (((u2 & 0x8000u) ? -1.0f : 1.0f) * float(a2) * 0x1.0p-69f) : as_type<float>((u2 + 0x2000u) << 16u));\n" ++
        "        x3 = (a3 == 0u) ? 0.0f : ((a3 < 0x0080u) ? (((u3 & 0x8000u) ? -1.0f : 1.0f) * float(a3) * 0x1.0p-69f) : as_type<float>((u3 + 0x2000u) << 16u));\n" ++
        "      } else {\n" ++
        "        x0 = float(x[xb + lane]); x1 = float(x[xb + lane + 32u]); x2 = float(x[xb + lane + 64u]); x3 = float(x[xb + lane + 96u]);\n" ++
        "      }\n" ++
        "    } else {\n" ++
        "      x0 = float(x[xb + lane]); x1 = float(x[xb + lane + 32u]); x2 = float(x[xb + lane + 64u]); x3 = float(x[xb + lane + 96u]);\n" ++
        "    }\n" ++
        "  } else {\n" ++
        "    x0 = float(x[xb + lane]); x1 = float(x[xb + lane + 32u]); x2 = float(x[xb + lane + 64u]); x3 = float(x[xb + lane + 96u]);\n" ++
        "  }";
}

/// Shared per-128-element Hadamard -> INT8 quantization snippet (tiny normal overflow safe, clamped, NaN/Inf safe).
pub fn i8QuantBlock(
    comptime out_name: []const u8,
    comptime scale_name: []const u8,
    comptime prefix: []const u8,
    comptime dim: []const u8,
    comptime base_var: []const u8,
    comptime pre_scaled_expr: []const u8,
) []const u8 {
    return "  const float " ++ prefix ++ "0 = s0 + s2, " ++ prefix ++ "1 = s1 + s3, " ++ prefix ++ "2 = s0 - s2, " ++ prefix ++ "3 = s1 - s3;\n" ++
        "  const float " ++ prefix ++ "a = max(max(metal::abs(" ++ prefix ++ "0), metal::abs(" ++ prefix ++ "1)), max(metal::abs(" ++ prefix ++ "2), metal::abs(" ++ prefix ++ "3)));\n" ++
        "  const bool " ++ prefix ++ "fin = (simd_sum(uint(!metal::isfinite(" ++ prefix ++ "a))) == 0u);\n" ++
        "  const float " ++ prefix ++ "m = simd_max(" ++ prefix ++ "a);\n" ++
        "  const bool " ++ prefix ++ "pre = " ++ pre_scaled_expr ++ ";\n" ++
        "  const bool " ++ prefix ++ "tiny = " ++ prefix ++ "fin && !" ++ prefix ++ "pre && (" ++ prefix ++ "m > 0.0f) && (" ++ prefix ++ "m < 0x1.0p-110f);\n" ++
        "  const float " ++ prefix ++ "mu = " ++ prefix ++ "tiny ? ldexp(" ++ prefix ++ "m, 64) : " ++ prefix ++ "m;\n" ++
        "  const float " ++ prefix ++ "i = (" ++ prefix ++ "fin && " ++ prefix ++ "mu > 0.0f) ? (127.0f / " ++ prefix ++ "mu) : 0.0f;\n" ++
        "  " ++ out_name ++ "[" ++ base_var ++ " + lane] = char(clamp(int(metal::rint((" ++ prefix ++ "tiny ? ldexp(" ++ prefix ++ "0, 64) : " ++ prefix ++ "0) * " ++ prefix ++ "i)), -127, 127));\n" ++
        "  " ++ out_name ++ "[" ++ base_var ++ " + lane + 32u] = char(clamp(int(metal::rint((" ++ prefix ++ "tiny ? ldexp(" ++ prefix ++ "1, 64) : " ++ prefix ++ "1) * " ++ prefix ++ "i)), -127, 127));\n" ++
        "  " ++ out_name ++ "[" ++ base_var ++ " + lane + 64u] = char(clamp(int(metal::rint((" ++ prefix ++ "tiny ? ldexp(" ++ prefix ++ "2, 64) : " ++ prefix ++ "2) * " ++ prefix ++ "i)), -127, 127));\n" ++
        "  " ++ out_name ++ "[" ++ base_var ++ " + lane + 96u] = char(clamp(int(metal::rint((" ++ prefix ++ "tiny ? ldexp(" ++ prefix ++ "3, 64) : " ++ prefix ++ "3) * " ++ prefix ++ "i)), -127, 127));\n" ++
        "  if (lane == 0u) {\n" ++
        "    const float " ++ prefix ++ "st = " ++ prefix ++ "mu * (sc / 127.0f);\n" ++
        "    " ++ scale_name ++ "[(size_t)slot * (size_t)(uint(" ++ dim ++ ") / 128u) + block] = " ++ prefix ++ "fin ? ((" ++ prefix ++ "mu > 0.0f && (" ++ prefix ++ "pre || " ++ prefix ++ "tiny)) ? -" ++ prefix ++ "st : " ++ prefix ++ "st) : NAN;\n" ++
        "  }";
}

/// Dual-branch (`suhg`/`suhu` -> `yg`/`yg_s` + `yu`/`yu_s`) coalesced `H_32 x H_4` INT8 token-pair
/// prepare matching `PREPARE_I8_SOURCE`'s vectorized `half4`/`ushort4`/`char4` path and scale semantics.
pub const TOKEN_PAIR_PREPARE_MULTI_I8_SOURCE: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint nslots = uint(slots_shape[0]);
    \\const uint base = block * 128u;
    \\const uint slot0 = uint(threadgroup_position_in_grid.y) * 32u + sg * 8u;
    \\const float sc = 0.08838834764831845f;
    \\uint prev_eid = 0xffffffffu;
    \\half4 shg = 0.0h;
    \\half4 shu = 0.0h;
    \\for (uint r = 0u; r < 8u; r++) {
    \\  const uint slot = slot0 + r;
    \\  if (slot >= nslots) break;
    \\  const uint eid = uint(slots[slot]);
    \\  if (eid >= uint(suhg_shape[0])) continue;
    \\  if (eid != prev_eid) {
    \\    prev_eid = eid;
    \\    const size_t sb = (size_t)eid * (size_t)(IDIM) + base + (size_t)lane * 4u;
    \\    shg = *(const device half4 *)(suhg + sb);
    \\    shu = *(const device half4 *)(suhu + sb);
    \\  }
    \\  const uint orig = uint(order[slot]);
    \\  const uint row = orig / uint(TOPK);
    \\  const size_t xb = (size_t)row * (size_t)(IDIM) + base + (size_t)lane * 4u;
    \\  const size_t yb = (size_t)slot * (size_t)(IDIM) + base + (size_t)lane * 4u;
    \\  float4 x4;
    \\  bool x_pre = false;
    \\  if constexpr (sizeof(x[0]) == 2) {
    \\    auto x_val = x[0];
    \\    if constexpr (float(decltype(x_val)(1.00390625f)) == 1.0f) {
    \\      const ushort4 u = *(const device ushort4 *)((const device ushort *)x + xb);
    \\      const uint4 uu = uint4(u);
    \\      const uint4 a = uu & 0x7FFFu;
    \\      const uint max_ab = simd_max(max(max(a.x, a.y), max(a.z, a.w)));
    \\      x_pre = (max_ab > 0u) && (max_ab < 0x0E00u);
    \\      if (x_pre) {
    \\        x4.x = (a.x == 0u) ? 0.0f : ((a.x < 0x0080u) ? (((uu.x & 0x8000u) ? -1.0f : 1.0f) * float(a.x) * 0x1.0p-69f) : as_type<float>((uu.x + 0x2000u) << 16u));
    \\        x4.y = (a.y == 0u) ? 0.0f : ((a.y < 0x0080u) ? (((uu.y & 0x8000u) ? -1.0f : 1.0f) * float(a.y) * 0x1.0p-69f) : as_type<float>((uu.y + 0x2000u) << 16u));
    \\        x4.z = (a.z == 0u) ? 0.0f : ((a.z < 0x0080u) ? (((uu.z & 0x8000u) ? -1.0f : 1.0f) * float(a.z) * 0x1.0p-69f) : as_type<float>((uu.z + 0x2000u) << 16u));
    \\        x4.w = (a.w == 0u) ? 0.0f : ((a.w < 0x0080u) ? (((uu.w & 0x8000u) ? -1.0f : 1.0f) * float(a.w) * 0x1.0p-69f) : as_type<float>((uu.w + 0x2000u) << 16u));
    \\      } else {
    \\        x4 = as_type<float4>(uu << 16u);
    \\      }
    \\    } else {
    \\      x4 = float4(*(const device half4 *)(x + xb));
    \\    }
    \\  } else {
    \\    x4 = float4(*(const device float4 *)(x + xb));
    \\  }
    \\  float4 v = x4 * float4(shg);
    \\  const float s0 = v.x + v.y, s1 = v.x - v.y, s2 = v.z + v.w, s3 = v.z - v.w;
    \\  v = float4(s0 + s2, s1 + s3, s0 - s2, s1 - s3);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float4 p = simd_shuffle_xor(v, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v = lower ? (v + p) : (p - v);
    \\  }
    \\  {
    \\    const float4 va = metal::abs(v);
    \\    const float ga = max(max(va.x, va.y), max(va.z, va.w));
    \\    const uint gbits = simd_max(as_type<uint>(ga));
    \\    const bool gfin = gbits < 0x7f800000u;
    \\    const float gm = as_type<float>(gbits);
    \\    const bool gtiny = gfin && !x_pre && (gm > 0.0f) && (gm < 0x1.0p-110f);
    \\    const float gmu = gtiny ? ldexp(gm, 64) : gm;
    \\    const float gi = (gfin && gmu > 0.0f) ? (127.0f / gmu) : 0.0f;
    \\    float4 vq = v;
    \\    if (gtiny) vq = float4(ldexp(v.x, 64), ldexp(v.y, 64), ldexp(v.z, 64), ldexp(v.w, 64));
    \\    *(device char4 *)(yg + yb) = char4(clamp(int4(metal::rint(vq * gi)), int4(-127), int4(127)));
    \\    if (lane == 0u) {
    \\      const float gst = gmu * (sc / 127.0f);
    \\      yg_s[(size_t)slot * (size_t)(uint(IDIM) / 128u) + block] = gfin ? ((gmu > 0.0f && (x_pre || gtiny)) ? -gst : gst) : NAN;
    \\    }
    \\  }
    \\  v = x4 * float4(shu);
    \\  const float t0 = v.x + v.y, t1 = v.x - v.y, t2 = v.z + v.w, t3 = v.z - v.w;
    \\  v = float4(t0 + t2, t1 + t3, t0 - t2, t1 - t3);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float4 p = simd_shuffle_xor(v, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v = lower ? (v + p) : (p - v);
    \\  }
    \\  {
    \\    const float4 va = metal::abs(v);
    \\    const float ua = max(max(va.x, va.y), max(va.z, va.w));
    \\    const uint ubits = simd_max(as_type<uint>(ua));
    \\    const bool ufin = ubits < 0x7f800000u;
    \\    const float um = as_type<float>(ubits);
    \\    const bool utiny = ufin && !x_pre && (um > 0.0f) && (um < 0x1.0p-110f);
    \\    const float umu = utiny ? ldexp(um, 64) : um;
    \\    const float ui = (ufin && umu > 0.0f) ? (127.0f / umu) : 0.0f;
    \\    float4 vq = v;
    \\    if (utiny) vq = float4(ldexp(v.x, 64), ldexp(v.y, 64), ldexp(v.z, 64), ldexp(v.w, 64));
    \\    *(device char4 *)(yu + yb) = char4(clamp(int4(metal::rint(vq * ui)), int4(-127), int4(127)));
    \\    if (lane == 0u) {
    \\      const float ust = umu * (sc / 127.0f);
    \\      yu_s[(size_t)slot * (size_t)(uint(IDIM) / 128u) + block] = ufin ? ((umu > 0.0f && (x_pre || utiny)) ? -ust : ust) : NAN;
    \\    }
    \\  }
    \\}
;

/// Give each SIMD group one row for short batches. Longer runs reuse suh across eight rounds.
pub fn prepareI8GridY(rows: c_int) c_int {
    const tile: c_int = if (rows <= 32) 4 else 32;
    return 1 + @divFloor(rows - 1, tile);
}

/// `PREPARE_SOURCE` emitting row-major `int8_t` (`y`) + per-128-block `float` scale (`scales`) with `HAD_SCALE` deferred into `scales`,
/// using coalesced `H_32 x H_4` (`bf4`/`half4`/`float4` loads, single-pass `as_type<float>(u << 16)`, `fscale` multiply, `char4` store).
pub const PREPARE_I8_SOURCE: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint nslots = uint(slots_shape[0]);
    \\const uint base = block * 128u;
    \\const uint tile = nslots <= 32u ? 4u : 32u;
    \\const uint slot0 = uint(threadgroup_position_in_grid.y) * tile + sg;
    \\const float sc = 0.08838834764831845f;
    \\uint prev_eid = 0xffffffffu;
    \\float4 sh = 0.0f;
    \\const uint end = min(nslots, slot0 + tile);
    \\for (uint slot = slot0; slot < end; slot += 4u) {
    \\  const uint eid = uint(slots[slot]);
    \\  if (eid != prev_eid) {
    \\    prev_eid = eid;
    \\    const size_t sb = (size_t)eid * (size_t)(IDIM) + base + (size_t)lane * 4u;
    \\    sh = float4(*(const device half4 *)(suh + sb));
    \\  }
    \\  const size_t xb = (size_t)slot * (size_t)(IDIM) + base + (size_t)lane * 4u;
    \\  float4 x4;
    \\  bool x_pre = false;
    \\  if constexpr (sizeof(x[0]) == 2) {
    \\    auto x_val = x[0];
    \\    if constexpr (float(decltype(x_val)(1.00390625f)) == 1.0f) {
    \\      const ushort4 u = *(const device ushort4 *)((const device ushort *)x + xb);
    \\      const uint4 uu = uint4(u);
    \\      const uint4 a = uu & 0x7FFFu;
    \\      const uint max_ab = simd_max(max(max(a.x, a.y), max(a.z, a.w)));
    \\      x_pre = (max_ab > 0u) && (max_ab < 0x0E00u);
    \\      if (x_pre) {
    \\        x4.x = (a.x == 0u) ? 0.0f : ((a.x < 0x0080u) ? (((uu.x & 0x8000u) ? -1.0f : 1.0f) * float(a.x) * 0x1.0p-69f) : as_type<float>((uu.x + 0x2000u) << 16u));
    \\        x4.y = (a.y == 0u) ? 0.0f : ((a.y < 0x0080u) ? (((uu.y & 0x8000u) ? -1.0f : 1.0f) * float(a.y) * 0x1.0p-69f) : as_type<float>((uu.y + 0x2000u) << 16u));
    \\        x4.z = (a.z == 0u) ? 0.0f : ((a.z < 0x0080u) ? (((uu.z & 0x8000u) ? -1.0f : 1.0f) * float(a.z) * 0x1.0p-69f) : as_type<float>((uu.z + 0x2000u) << 16u));
    \\        x4.w = (a.w == 0u) ? 0.0f : ((a.w < 0x0080u) ? (((uu.w & 0x8000u) ? -1.0f : 1.0f) * float(a.w) * 0x1.0p-69f) : as_type<float>((uu.w + 0x2000u) << 16u));
    \\      } else {
    \\        x4 = as_type<float4>(uu << 16u);
    \\      }
    \\    } else {
    \\      x4 = float4(*(const device half4 *)(x + xb));
    \\    }
    \\  } else {
    \\    x4 = float4(*(const device float4 *)(x + xb));
    \\  }
    \\  float4 v = x4 * sh;
    \\  const float s0 = v.x + v.y, s1 = v.x - v.y, s2 = v.z + v.w, s3 = v.z - v.w;
    \\  v = float4(s0 + s2, s1 + s3, s0 - s2, s1 - s3);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float4 p = simd_shuffle_xor(v, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v = lower ? (v + p) : (p - v);
    \\  }
    \\  const float4 va = metal::abs(v);
    \\  const float oa = max(max(va.x, va.y), max(va.z, va.w));
    \\  const bool ofin = (simd_sum(uint(!metal::isfinite(oa))) == 0u);
    \\  const float om = simd_max(oa);
    \\  const bool otiny = ofin && !x_pre && (om > 0.0f) && (om < 0x1.0p-110f);
    \\  const float omu = otiny ? ldexp(om, 64) : om;
    \\  const float oi = (ofin && omu > 0.0f) ? (127.0f / omu) : 0.0f;
    \\  float4 vq = v;
    \\  if (otiny) vq = float4(ldexp(v.x, 64), ldexp(v.y, 64), ldexp(v.z, 64), ldexp(v.w, 64));
    \\  *(device char4 *)(y + xb) = char4(clamp(int4(metal::rint(vq * oi)), int4(-127), int4(127)));
    \\  if (lane == 0u) {
    \\    const float ost = omu * (sc / 127.0f);
    \\    scales[xb >> 7u] = ofin ? ((omu > 0.0f && (x_pre || otiny)) ? -ost : ost) : NAN;
    \\  }
    \\}
;

pub const MID_MULTI_I8_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(
    src_f16.metalReplaceFound(src_f16.metalReplaceFound(src_f16.MID_MULTI_SOURCE,
        \\float4 shg = 0.0f;
        \\float4 shu = 0.0f;
        \\float4 shd = 0.0f;
    ,
        \\half4 hg = 0.0h, hu = 0.0h, hd = 0.0h;
    ),
        \\    // Resident views can offset the scale row in half elements.
        \\    shg = float4(*(const device packed_half4 *)(svhg + sb));
        \\    shu = float4(*(const device packed_half4 *)(svhu + sb));
        \\    shd = float4(*(const device packed_half4 *)(suhd + sb));
        \\  }
    ,
        \\    // Copy a vector without requiring eight-byte alignment on resident views.
        \\    __builtin_memcpy(&hg, svhg + sb, sizeof(hg));
        \\    __builtin_memcpy(&hu, svhu + sb, sizeof(hu));
        \\    __builtin_memcpy(&hd, suhd + sb, sizeof(hd));
        \\  }
        \\  const float4 shg = float4(hg), shu = float4(hu), shd = float4(hd);
    ),
    \\  *(device half4 *)(yd + xb) = half4(v * sc);
,
    \\  const float4 va = metal::abs(v);
    \\  const float oa = max(max(va.x, va.y), max(va.z, va.w));
    \\  const uint obits = simd_max(as_type<uint>(oa));
    \\  const bool ofin = obits < 0x7f800000u;
    \\  const float om = as_type<float>(obits);
    \\  const bool otiny = ofin && (om > 0.0f) && (om < 0x1.0p-110f);
    \\  const float omu = otiny ? ldexp(om, 64) : om;
    \\  const float oi = (ofin && omu > 0.0f) ? (127.0f / omu) : 0.0f;
    \\  float4 vq = v;
    \\  if (otiny) vq = float4(ldexp(v.x, 64), ldexp(v.y, 64), ldexp(v.z, 64), ldexp(v.w, 64));
    \\  *(device char4 *)(yd + xb) = char4(clamp(int4(metal::rint(vq * oi)), int4(-127), int4(127)));
    \\  if (lane == 0u) {
    \\    const float ost = omu * (sc / 127.0f);
    \\    yd_s[(size_t)slot * (size_t)(uint(ODIM) / 128u) + block] = ofin ? ((omu > 0.0f && otiny) ? -ost : ost) : NAN;
    \\  }
    ,
);

/// Row-1..32 dense INT8 NAX projection reading L2-resident pre-quantized `(x, xs)` from `PREPARE_I8_SOURCE`,
/// using 8 simdgroups (`BN=128`, 16 cols/SG) with dual M-tile (`16x16x32` for `ROWS <= 16`, `32x16x32` for
/// `ROWS = 17..32`), zero threadgroup barriers in the K loop, 8 KB epilogue TG memory, and fused `H128 * svh`
/// output store when `FOLD != 0` (`NSPLIT == 1`) or `ROWS_FINISH_SOURCE`-compatible f32 partials when `FOLD == 0`.
pub const DENSE_ROW32_I8_SOURCE: [:0]const u8 =
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\const uint IT = uint(IDIM) / TILE;
    \\const uint OT = uint(ODIM) / TILE;
    \\const uint KB_TOT = uint(IDIM) / 128u;
    \\const uint ob = uint(threadgroup_position_in_grid.x);
    \\const uint split = uint(threadgroup_position_in_grid.y);
    \\const uint grp = uint(threadgroup_position_in_grid.z);
    \\const uint kb0 = (split * KB_TOT) / uint(NSPLIT);
    \\const uint kb1 = ((split + 1u) * KB_TOT) / uint(NSPLIT);
    \\const half inv_sw_h = as_type<half>(ushort(uint(INV_SW_H)));
    \\const float sw_f32 = 1.0f / float(inv_sw_h);
    \\const float psc = 0.08838834764831845f;
    \\const short2 origin = nax_origin(lane);
    \\const uint row_base = grp * uint(ROWS);
    \\const uint last_r = uint(ROWS) - 1u;
    \\const uint col_off = sg * 16u + uint(origin.x);
    \\const device uint *trellis_g = (const device uint *)trellis + (size_t)grp * (size_t)IT * (size_t)OT * PACKED_W;
    \\const device uint *wp = trellis_g + ((size_t)(kb0 * 8u) * (size_t)OT + (size_t)(ob * 8u + sg)) * PACKED_W;
    \\// Split outputs are always f32 and origin.x starts an aligned four-column fragment.
    \\threadgroup float ep[16 * 128];
    \\if (uint(ROWS) <= 16u) {
    \\  constexpr auto desc_mul = matmul2d_descriptor(16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  constexpr auto desc_acc = matmul2d_descriptor(16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<desc_mul, execution_simdgroup> op_mul;
    \\  matmul2d<desc_acc, execution_simdgroup> op_acc;
    \\  float4 acc0 = 0.0f, acc1 = 0.0f;
    \\  const uint r0 = min(uint(origin.y), last_r);
    \\  const uint r1 = min(uint(origin.y) + 8u, last_r);
    \\  const device int8_t *x0 = x + (size_t)(row_base + r0) * (size_t)IDIM + uint(origin.x);
    \\  const device int8_t *x1 = x + (size_t)(row_base + r1) * (size_t)IDIM + uint(origin.x);
    \\  const size_t xsb0 = (size_t)(row_base + r0) * (size_t)KB_TOT;
    \\  const size_t xsb1 = (size_t)(row_base + r1) * (size_t)KB_TOT;
    \\  for (uint kb = kb0; kb < kb1; kb++) {
    \\    auto left = op_mul.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\    auto right = op_mul.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\    auto cT = op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, int32_t>();
    \\    thread uint *ap = (thread uint *)&left;
    \\    thread uint *bp = (thread uint *)&right;
    \\    #pragma clang loop unroll(full)
    \\    for (uint sub = 0u; sub < 4u; sub++) {
    \\      const uint k_off = kb * 128u + sub * 32u;
    \\      ap[0] = *(const device uint *)(x0 + k_off);
    \\      ap[1] = uint(ROWS) > 8u ? *(const device uint *)(x1 + k_off) : 0u;
    \\      ap[2] = *(const device uint *)(x0 + k_off + 16u);
    \\      ap[3] = uint(ROWS) > 8u ? *(const device uint *)(x1 + k_off + 16u) : 0u;
    \\      const uint2 t0 = nax_wfrag_i8_k<N>(wp, lane, inv_sw_h);
    \\      const uint2 t1 = nax_wfrag_i8_k<N>(wp + (size_t)OT * PACKED_W, lane, inv_sw_h);
    \\      wp += 2u * (size_t)OT * PACKED_W;
    \\      bp[0] = t0.x; bp[1] = t0.y; bp[2] = t1.x; bp[3] = t1.y;
    \\      if (sub == 0u) op_mul.run(left, right, cT);
    \\      else op_acc.run(left, right, cT);
    \\    }
    \\    const float s0 = xs[xsb0 + kb];
    \\    const float s1 = uint(ROWS) > 8u ? xs[xsb1 + kb] : 0.0f;
    \\    const float4 v0 = float4(cT[0], cT[1], cT[2], cT[3]);
    \\    const float4 v1 = float4(cT[4], cT[5], cT[6], cT[7]);
    \\    if (__builtin_expect((s0 < 0.0f) || (s1 < 0.0f), 0)) {
    \\      acc0 = s0 < 0.0f ? acc0 + ldexp(v0 * (-s0), int4(-64)) : metal::fma(v0, float4(s0), acc0);
    \\      acc1 = s1 < 0.0f ? acc1 + ldexp(v1 * (-s1), int4(-64)) : metal::fma(v1, float4(s1), acc1);
    \\    } else {
    \\      acc0 = metal::fma(v0, float4(s0), acc0);
    \\      acc1 = metal::fma(v1, float4(s1), acc1);
    \\    }
    \\  }
    \\  if (FOLD != 0) {
    \\    if (uint(origin.y) < uint(ROWS))
    \\      *(threadgroup float4 *)(ep + uint(origin.y) * 128u + col_off) = acc0 * sw_f32;
    \\    if (uint(origin.y) + 8u < uint(ROWS))
    \\      *(threadgroup float4 *)(ep + (uint(origin.y) + 8u) * 128u + col_off) = acc1 * sw_f32;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const uint ob_col = ob * 128u + lane;
    \\    const device half *sv_g = svh + (size_t)grp * (size_t)ODIM + ob_col;
    \\    const float4 sv = float4(float(sv_g[0]), float(sv_g[32]), float(sv_g[64]), float(sv_g[96]));
    \\    for (uint lr = sg; lr < uint(ROWS); lr += 8u) {
    \\      const threadgroup float *pr = ep + lr * 128u + lane;
    \\      const float4 v = trellis_h128(float4(pr[0], pr[32], pr[64], pr[96]), lane);
    \\      const size_t yoff = (size_t)(row_base + lr) * (size_t)ODIM + ob_col;
    \\      trellis_store(y + yoff, v.x * psc * sv.x);
    \\      trellis_store(y + yoff + 32u, v.y * psc * sv.y);
    \\      trellis_store(y + yoff + 64u, v.z * psc * sv.z);
    \\      trellis_store(y + yoff + 96u, v.w * psc * sv.w);
    \\    }
    \\  } else {
    \\    if (uint(origin.y) < uint(ROWS)) {
    \\      const size_t y0 = (size_t)((row_base + uint(origin.y)) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\      const float4 s0v = acc0 * sw_f32;
    \\      *((device float4 *)y + (y0 >> 2u)) = s0v;
    \\    }
    \\    if (uint(origin.y) + 8u < uint(ROWS)) {
    \\      const size_t y1 = (size_t)((row_base + uint(origin.y) + 8u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\      const float4 s1v = acc1 * sw_f32;
    \\      *((device float4 *)y + (y1 >> 2u)) = s1v;
    \\    }
    \\  }
    \\} else {
    \\  constexpr auto desc_mul = matmul2d_descriptor(32, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  constexpr auto desc_acc = matmul2d_descriptor(32, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<desc_mul, execution_simdgroup> op_mul;
    \\  matmul2d<desc_acc, execution_simdgroup> op_acc;
    \\  float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    \\  const uint r0 = min(uint(origin.y), last_r);
    \\  const uint r1 = min(uint(origin.y) + 8u, last_r);
    \\  const uint r2 = min(uint(origin.y) + 16u, last_r);
    \\  const uint r3 = min(uint(origin.y) + 24u, last_r);
    \\  const device int8_t *x0 = x + (size_t)(row_base + r0) * (size_t)IDIM + uint(origin.x);
    \\  const device int8_t *x1 = x + (size_t)(row_base + r1) * (size_t)IDIM + uint(origin.x);
    \\  const device int8_t *x2 = x + (size_t)(row_base + r2) * (size_t)IDIM + uint(origin.x);
    \\  const device int8_t *x3 = x + (size_t)(row_base + r3) * (size_t)IDIM + uint(origin.x);
    \\  // Four lanes share each NAX row. Fetch one scale per lane and broadcast by fragment row.
    \\  const size_t scale_base = (size_t)(row_base + min(lane, last_r)) * (size_t)KB_TOT;
    \\  for (uint kb = kb0; kb < kb1; kb++) {
    \\    const float lane_scale = xs[scale_base + kb];
    \\    auto left = op_mul.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\    auto right = op_mul.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\    auto cT = op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, int32_t>();
    \\    thread uint *ap = (thread uint *)&left;
    \\    thread uint *bp = (thread uint *)&right;
    \\    #pragma clang loop unroll(full)
    \\    for (uint sub = 0u; sub < 4u; sub++) {
    \\      const uint k_off = kb * 128u + sub * 32u;
    \\      ap[0] = *(const device uint *)(x0 + k_off);
    \\      ap[1] = *(const device uint *)(x1 + k_off);
    \\      ap[2] = *(const device uint *)(x0 + k_off + 16u);
    \\      ap[3] = *(const device uint *)(x1 + k_off + 16u);
    \\      ap[4] = *(const device uint *)(x2 + k_off);
    \\      ap[5] = uint(ROWS) > 24u ? *(const device uint *)(x3 + k_off) : 0u;
    \\      ap[6] = *(const device uint *)(x2 + k_off + 16u);
    \\      ap[7] = uint(ROWS) > 24u ? *(const device uint *)(x3 + k_off + 16u) : 0u;
    \\      const uint2 t0 = nax_wfrag_i8_k<N>(wp, lane, inv_sw_h);
    \\      const uint2 t1 = nax_wfrag_i8_k<N>(wp + (size_t)OT * PACKED_W, lane, inv_sw_h);
    \\      wp += 2u * (size_t)OT * PACKED_W;
    \\      bp[0] = t0.x; bp[1] = t0.y; bp[2] = t1.x; bp[3] = t1.y;
    \\      if (sub == 0u) op_mul.run(left, right, cT);
    \\      else op_acc.run(left, right, cT);
    \\    }
    \\    // Consume each fragment with its scale to shorten their live ranges in the 32-row path.
    \\    const float s0 = simd_shuffle(lane_scale, ushort(origin.y));
    \\    const float4 v0 = float4(cT[0], cT[1], cT[2], cT[3]);
    \\    acc0 = __builtin_expect(s0 < 0.0f, 0) ? acc0 + ldexp(v0 * (-s0), int4(-64)) : metal::fma(v0, float4(s0), acc0);
    \\    const float s1 = simd_shuffle(lane_scale, ushort(origin.y + 8));
    \\    const float4 v1 = float4(cT[4], cT[5], cT[6], cT[7]);
    \\    acc1 = __builtin_expect(s1 < 0.0f, 0) ? acc1 + ldexp(v1 * (-s1), int4(-64)) : metal::fma(v1, float4(s1), acc1);
    \\    const float s2 = simd_shuffle(lane_scale, ushort(origin.y + 16));
    \\    const float4 v2 = float4(cT[8], cT[9], cT[10], cT[11]);
    \\    acc2 = __builtin_expect(s2 < 0.0f, 0) ? acc2 + ldexp(v2 * (-s2), int4(-64)) : metal::fma(v2, float4(s2), acc2);
    \\    const float s3 = uint(ROWS) > 24u ? simd_shuffle(lane_scale, ushort(origin.y + 24)) : 0.0f;
    \\    const float4 v3 = float4(cT[12], cT[13], cT[14], cT[15]);
    \\    acc3 = __builtin_expect(s3 < 0.0f, 0) ? acc3 + ldexp(v3 * (-s3), int4(-64)) : metal::fma(v3, float4(s3), acc3);
    \\  }
    \\  if (FOLD != 0) {
    \\    const uint ob_col = ob * 128u + lane;
    \\    const device half *sv_g = svh + (size_t)grp * (size_t)ODIM + ob_col;
    \\    const float4 sv = float4(float(sv_g[0]), float(sv_g[32]), float(sv_g[64]), float(sv_g[96]));
    \\    for (uint pass = 0u; pass < 2u; pass++) {
    \\      const uint r_base = pass * 16u;
    \\      if (r_base >= uint(ROWS)) break;
    \\      const uint pass_rows = min(16u, uint(ROWS) - r_base);
    \\      if (pass > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      if (uint(origin.y) < pass_rows)
    \\        *(threadgroup float4 *)(ep + uint(origin.y) * 128u + col_off) = (pass == 0u ? acc0 : acc2) * sw_f32;
    \\      if (uint(origin.y) + 8u < pass_rows)
    \\        *(threadgroup float4 *)(ep + (uint(origin.y) + 8u) * 128u + col_off) = (pass == 0u ? acc1 : acc3) * sw_f32;
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      for (uint lr = sg; lr < pass_rows; lr += 8u) {
    \\        const threadgroup float *pr = ep + lr * 128u + lane;
    \\        const float4 v = trellis_h128(float4(pr[0], pr[32], pr[64], pr[96]), lane);
    \\        const size_t yoff = (size_t)(row_base + r_base + lr) * (size_t)ODIM + ob_col;
    \\        trellis_store(y + yoff, v.x * psc * sv.x);
    \\        trellis_store(y + yoff + 32u, v.y * psc * sv.y);
    \\        trellis_store(y + yoff + 64u, v.z * psc * sv.z);
    \\        trellis_store(y + yoff + 96u, v.w * psc * sv.w);
    \\      }
    \\    }
    \\  } else {
    \\    if (uint(origin.y) < uint(ROWS)) {
    \\      const size_t y0 = (size_t)((row_base + uint(origin.y)) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\      const float4 s0v = acc0 * sw_f32;
    \\      *((device float4 *)y + (y0 >> 2u)) = s0v;
    \\    }
    \\    if (uint(origin.y) + 8u < uint(ROWS)) {
    \\      const size_t y1 = (size_t)((row_base + uint(origin.y) + 8u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\      const float4 s1v = acc1 * sw_f32;
    \\      *((device float4 *)y + (y1 >> 2u)) = s1v;
    \\    }
    \\    if (uint(origin.y) + 16u < uint(ROWS)) {
    \\      const size_t y2 = (size_t)((row_base + uint(origin.y) + 16u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\      const float4 s2v = acc2 * sw_f32;
    \\      *((device float4 *)y + (y2 >> 2u)) = s2v;
    \\    }
    \\    if (uint(origin.y) + 24u < uint(ROWS)) {
    \\      const size_t y3 = (size_t)((row_base + uint(origin.y) + 24u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\      const float4 s3v = acc3 * sw_f32;
    \\      *((device float4 *)y + (y3 >> 2u)) = s3v;
    \\    }
    \\  }
    \\}
;

/// Single-pass fused row-1..32 INT8 NAX projection (`suh * H128 -> int8` in TG memory overlaid with `ep[16*128]`
/// for 8 KB total TG mem, 8 SGs `BN=128`, `32x16x32` MMA, fused `H128 * svh` epilogue when `FOLD != 0`).
/// Kept alongside `DENSE_ROW32_I8_SOURCE` for direct M5 Ultra microbench comparison of fused vs L2-prequant input prep.
pub const ROWS_NAX_I8_SINGLE_SOURCE: [:0]const u8 =
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint XQ_STRIDE = 144u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\const uint IT = uint(IDIM) / TILE;
    \\const uint OT = uint(ODIM) / TILE;
    \\const uint KB_TOT = uint(IDIM) / 128u;
    \\const uint ob = uint(threadgroup_position_in_grid.x);
    \\const uint split = uint(threadgroup_position_in_grid.y);
    \\const uint grp = uint(threadgroup_position_in_grid.z);
    \\const uint kb0 = (split * KB_TOT) / uint(NSPLIT);
    \\const uint kb1 = ((split + 1u) * KB_TOT) / uint(NSPLIT);
    \\const half inv_sw_h = as_type<half>(ushort(uint(INV_SW_H)));
    \\const float sw_f32 = 1.0f / float(inv_sw_h);
    \\const float psc = 0.08838834764831845f;
    \\const short2 origin = nax_origin(lane);
    \\const uint row_base = grp * uint(ROWS);
    \\const uint last_r = uint(ROWS) - 1u;
    \\const uint col_off = sg * 16u + uint(origin.x);
    \\const device uint *trellis_g = (const device uint *)trellis + (size_t)grp * (size_t)IT * (size_t)OT * PACKED_W;
    \\const device uint *wp = trellis_g + ((size_t)(kb0 * 8u) * (size_t)OT + (size_t)(ob * 8u + sg)) * PACKED_W;
    \\const device half *suh_g = suh + (size_t)grp * (size_t)IDIM;
    \\threadgroup union {
    \\  struct { int8_t xq[32 * XQ_STRIDE]; float xs[32]; } prep;
    \\  float ep[16 * 128];
    \\} tgm;
    \\constexpr auto desc_mul = matmul2d_descriptor(32, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    \\constexpr auto desc_acc = matmul2d_descriptor(32, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc_mul, execution_simdgroup> op_mul;
    \\matmul2d<desc_acc, execution_simdgroup> op_acc;
    \\float acc[16];
    \\for (uint i = 0u; i < 16u; i++) acc[i] = 0.0f;
    \\const uint r0 = min(uint(origin.y), last_r);
    \\const uint r1 = min(uint(origin.y) + 8u, last_r);
    \\const uint r2 = min(uint(origin.y) + 16u, last_r);
    \\const uint r3 = min(uint(origin.y) + 24u, last_r);
    \\const threadgroup int8_t *xq0 = tgm.prep.xq + r0 * XQ_STRIDE + uint(origin.x);
    \\const threadgroup int8_t *xq1 = tgm.prep.xq + r1 * XQ_STRIDE + uint(origin.x);
    \\const threadgroup int8_t *xq2 = tgm.prep.xq + r2 * XQ_STRIDE + uint(origin.x);
    \\const threadgroup int8_t *xq3 = tgm.prep.xq + r3 * XQ_STRIDE + uint(origin.x);
    \\for (uint kb = kb0; kb < kb1; kb++) {
    \\  if (kb > kb0) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const uint k = kb * 128u;
    \\  const float4 sh = float4(float(suh_g[k + lane]), float(suh_g[k + lane + 32u]), float(suh_g[k + lane + 64u]), float(suh_g[k + lane + 96u]));
    \\  for (uint r = sg; r < uint(ROWS); r += 8u) {
    \\    const size_t xb = (size_t)(row_base + r) * (size_t)IDIM + k;
    \\
++ i8Load4Block("x_pre") ++
    \\
    \\    const float4 v = trellis_h128(float4(x0 * sh.x, x1 * sh.y, x2 * sh.z, x3 * sh.w), lane);
    \\    const float va = max(max(metal::abs(v.x), metal::abs(v.y)), max(metal::abs(v.z), metal::abs(v.w)));
    \\    const bool fin = (simd_sum(uint(!metal::isfinite(va))) == 0u);
    \\    const float vm = simd_max(va);
    \\    const bool tiny = fin && !x_pre && (vm > 0.0f) && (vm < 0x1.0p-110f);
    \\    const float vmu = tiny ? ldexp(vm, 64) : vm;
    \\    const float vi = (fin && vmu > 0.0f) ? (127.0f / vmu) : 0.0f;
    \\    threadgroup int8_t *qr = tgm.prep.xq + r * XQ_STRIDE;
    \\    qr[lane] = char(clamp(int(metal::rint((tiny ? ldexp(v.x, 64) : v.x) * vi)), -127, 127));
    \\    qr[lane + 32u] = char(clamp(int(metal::rint((tiny ? ldexp(v.y, 64) : v.y) * vi)), -127, 127));
    \\    qr[lane + 64u] = char(clamp(int(metal::rint((tiny ? ldexp(v.z, 64) : v.z) * vi)), -127, 127));
    \\    qr[lane + 96u] = char(clamp(int(metal::rint((tiny ? ldexp(v.w, 64) : v.w) * vi)), -127, 127));
    \\    if (lane == 0u) {
    \\      const float vst = vmu * (psc / 127.0f);
    \\      tgm.prep.xs[r] = fin ? ((vmu > 0.0f && (x_pre || tiny)) ? -vst : vst) : NAN;
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  {
    \\    auto left = op_mul.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\    auto right = op_mul.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\    auto cT = op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, int32_t>();
    \\    thread uint *ap = (thread uint *)&left;
    \\    thread uint *bp = (thread uint *)&right;
    \\    #pragma clang loop unroll(full)
    \\    for (uint sub = 0u; sub < 4u; sub++) {
    \\      const uint k_off = sub * 32u;
    \\      ap[0] = *(const threadgroup uint *)(xq0 + k_off);
    \\      ap[1] = *(const threadgroup uint *)(xq1 + k_off);
    \\      ap[2] = *(const threadgroup uint *)(xq0 + k_off + 16u);
    \\      ap[3] = *(const threadgroup uint *)(xq1 + k_off + 16u);
    \\      ap[4] = *(const threadgroup uint *)(xq2 + k_off);
    \\      ap[5] = *(const threadgroup uint *)(xq3 + k_off);
    \\      ap[6] = *(const threadgroup uint *)(xq2 + k_off + 16u);
    \\      ap[7] = *(const threadgroup uint *)(xq3 + k_off + 16u);
    \\      const uint2 t0 = nax_wfrag_i8_k<N>(wp, lane, inv_sw_h);
    \\      const uint2 t1 = nax_wfrag_i8_k<N>(wp + (size_t)OT * PACKED_W, lane, inv_sw_h);
    \\      wp += 2u * (size_t)OT * PACKED_W;
    \\      bp[0] = t0.x; bp[1] = t0.y; bp[2] = t1.x; bp[3] = t1.y;
    \\      if (sub == 0u) op_mul.run(left, right, cT);
    \\      else op_acc.run(left, right, cT);
    \\    }
    \\    const float s0 = tgm.prep.xs[r0], s1 = tgm.prep.xs[r1], s2 = tgm.prep.xs[r2], s3 = tgm.prep.xs[r3];
    \\    if (__builtin_expect((s0 < 0.0f) || (s1 < 0.0f) || (s2 < 0.0f) || (s3 < 0.0f), 0)) {
    \\      for (uint c = 0u; c < 4u; c++) {
    \\        acc[0u + c] = nax_i8_deq(cT[0u + c], s0, acc[0u + c]);
    \\        acc[4u + c] = nax_i8_deq(cT[4u + c], s1, acc[4u + c]);
    \\        acc[8u + c] = nax_i8_deq(cT[8u + c], s2, acc[8u + c]);
    \\        acc[12u + c] = nax_i8_deq(cT[12u + c], s3, acc[12u + c]);
    \\      }
    \\    } else {
    \\      #pragma clang loop unroll(full)
    \\      for (uint c = 0u; c < 4u; c++) {
    \\        acc[0u + c] = metal::fma(float(cT[0u + c]), s0, acc[0u + c]);
    \\        acc[4u + c] = metal::fma(float(cT[4u + c]), s1, acc[4u + c]);
    \\        acc[8u + c] = metal::fma(float(cT[8u + c]), s2, acc[8u + c]);
    \\        acc[12u + c] = metal::fma(float(cT[12u + c]), s3, acc[12u + c]);
    \\      }
    \\    }
    \\  }
    \\}
    \\if (FOLD != 0) {
    \\  const uint ob_col = ob * 128u + lane;
    \\  const device half *sv_g = svh + (size_t)grp * (size_t)ODIM + ob_col;
    \\  const float4 sv = float4(float(sv_g[0]), float(sv_g[32]), float(sv_g[64]), float(sv_g[96]));
    \\  for (uint pass = 0u; pass < 2u; pass++) {
    \\    const uint r_base = pass * 16u;
    \\    if (r_base >= uint(ROWS)) break;
    \\    const uint pass_rows = min(16u, uint(ROWS) - r_base);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const thread float *ap_f = acc + pass * 8u;
    \\    if (uint(origin.y) < pass_rows)
    \\      *(threadgroup float4 *)(tgm.ep + uint(origin.y) * 128u + col_off) = float4(ap_f[0], ap_f[1], ap_f[2], ap_f[3]) * sw_f32;
    \\    if (uint(origin.y) + 8u < pass_rows)
    \\      *(threadgroup float4 *)(tgm.ep + (uint(origin.y) + 8u) * 128u + col_off) = float4(ap_f[4], ap_f[5], ap_f[6], ap_f[7]) * sw_f32;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint lr = sg; lr < pass_rows; lr += 8u) {
    \\      const threadgroup float *pr = tgm.ep + lr * 128u + lane;
    \\      const float4 v = trellis_h128(float4(pr[0], pr[32], pr[64], pr[96]), lane);
    \\      const size_t yoff = (size_t)(row_base + r_base + lr) * (size_t)ODIM + ob_col;
    \\      trellis_store(y + yoff, v.x * psc * sv.x);
    \\      trellis_store(y + yoff + 32u, v.y * psc * sv.y);
    \\      trellis_store(y + yoff + 64u, v.z * psc * sv.z);
    \\      trellis_store(y + yoff + 96u, v.w * psc * sv.w);
    \\    }
    \\  }
    \\} else {
    \\  if (uint(origin.y) < uint(ROWS)) {
    \\    const size_t y0 = (size_t)((row_base + uint(origin.y)) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) trellis_store(y + y0 + c, acc[c] * sw_f32);
    \\  }
    \\  if (uint(origin.y) + 8u < uint(ROWS)) {
    \\    const size_t y1 = (size_t)((row_base + uint(origin.y) + 8u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) trellis_store(y + y1 + c, acc[4u + c] * sw_f32);
    \\  }
    \\  if (uint(origin.y) + 16u < uint(ROWS)) {
    \\    const size_t y2 = (size_t)((row_base + uint(origin.y) + 16u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) trellis_store(y + y2 + c, acc[8u + c] * sw_f32);
    \\  }
    \\  if (uint(origin.y) + 24u < uint(ROWS)) {
    \\    const size_t y3 = (size_t)((row_base + uint(origin.y) + 24u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) trellis_store(y + y3 + c, acc[12u + c] * sw_f32);
    \\  }
    \\}
;

pub fn denseColumns(comptime source: []const u8) [:0]const u8 {
    return comptime src_f16.metalReplaceFound(
        src_f16.metalReplaceFound(source, "(size_t)OT", "(size_t)OT_STRIDE"),
        "wp = trellis_g + ",
        "wp = trellis_g + (size_t)OT_LO * PACKED_W + ",
    );
}

pub fn foldDenseColumns(comptime source: []const u8) [:0]const u8 {
    return comptime src_f16.metalReplaceFound(
        src_f16.metalReplaceFound(source, "(size_t)OT", "(OT_STRIDE != 0 ? (size_t)OT_STRIDE : (size_t)(OT))"),
        "wp = trellis_g + ",
        "wp = trellis_g + (size_t)OT_LO * PACKED_W + ",
    );
}

pub const DENSE_ROW32_I8_COLUMNS = denseColumns(DENSE_ROW32_I8_SOURCE);
pub const DENSE_I8_COLUMNS = denseColumns(GEMM_NAX_I8_DENSE_SOURCE);
pub const DENSE_ROW32_I8_FOLD_COLUMNS = foldDenseColumns(DENSE_ROW32_I8_SOURCE);
pub const DENSE_I8_FOLD_COLUMNS = foldDenseColumns(GEMM_NAX_I8_DENSE_SOURCE);

/// Minimal NAX header for pre-decoded INT8 GEMMs (no codebook/trellis helpers needed).
pub const GEMM_NAX_I8_HEADER: [:0]const u8 = src_f16.GEMM_NAX_INCLUDES ++
    \\__attribute__((always_inline)) static inline short2 nax_origin(uint lane) {
    \\  const short qid = short(lane >> 2u);
    \\  return short2(short(((qid & 2) | short(lane & 1u)) * 4), short((qid & 4) | short((lane >> 1u) & 3u)));
    \\}
    \\__attribute__((always_inline)) static inline float4 nax_i8_deq(float4 c, float s, float4 acc) {
    \\  return (s < 0.0f) ? (acc + ldexp(c * (-s), int4(-64))) : fma(c, float4(s), acc);
    \\}
    \\template <typename Y>
    \\__attribute__((always_inline)) static inline void nax_i8_store16(const thread float4 *acc, device Y *y, uint row, uint odim, uint obase, short2 origin, uint rem, float sw) {
    \\  const size_t o0 = (size_t)(row + uint(origin.y)) * (size_t)odim;
    \\  const size_t o1 = o0 + 8u * (size_t)odim;
    \\  const bool l0 = uint(origin.y) < rem;
    \\  const bool l1 = uint(origin.y) + 8u < rem;
    \\  using y4 = vec<Y, 4>;
    \\  for (uint ct = 0u; ct < 2u; ct++) {
    \\    const uint col0 = obase + ct * 16u + uint(origin.x);
    \\    if (col0 >= odim) continue;
    \\    const uint tail = odim - col0;
    \\    if (tail >= 4u) {
    \\      if (l0) *(device y4 *)(y + o0 + col0) = y4(acc[ct * 2u + 0u] * sw);
    \\      if (l1) *(device y4 *)(y + o1 + col0) = y4(acc[ct * 2u + 1u] * sw);
    \\    } else {
    \\      if (l0) {
    \\        const float4 v0 = acc[ct * 2u + 0u] * sw;
    \\        y[o0 + col0] = Y(v0.x);
    \\        if (tail > 1u) y[o0 + col0 + 1u] = Y(v0.y);
    \\        if (tail > 2u) y[o0 + col0 + 2u] = Y(v0.z);
    \\      }
    \\      if (l1) {
    \\        const float4 v1 = acc[ct * 2u + 1u] * sw;
    \\        y[o1 + col0] = Y(v1.x);
    \\        if (tail > 1u) y[o1 + col0 + 1u] = Y(v1.y);
    \\        if (tail > 2u) y[o1 + col0 + 2u] = Y(v1.z);
    \\      }
    \\    }
    \\  }
    \\}
;

/// Decodes STQ trellis `[G, IDIM/16, OT_STRIDE, NHW]` once into NAX-swizzled `int8_t` weights
/// `[G, ODIM/32, IDIM/32, 32 lane, 2 half, 16 B]` (same byte count as `[G, ODIM, IDIM]`): the `32 x 32` tile one SG's
/// `16x32x32` MMA reads as its `right` fragment is one contiguous 1 KiB (`uint4` x 2 per lane). Each SG decodes two
/// 16-wide K tiles, so a lane stores 32 contiguous bytes. Bit-exact with `nax_wfrag_i8_k<N>` in `GEMM_NAX_I8_DENSE_SOURCE`.
pub const DENSE_I8_DECODE_SOURCE: [:0]const u8 =
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\const uint OT_S = (OT_STRIDE != 0) ? uint(OT_STRIDE) : (uint(ODIM) / 16u);
    \\const half inv_sw_h = as_type<half>(ushort(uint(INV_SW_H)));
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint pair = uint(threadgroup_position_in_grid.x) * 4u + uint(simdgroup_index_in_threadgroup);
    \\if (pair >= uint(ODIM) / 32u) return;
    \\const uint ks = uint(threadgroup_position_in_grid.y);
    \\const size_t grp = size_t(threadgroup_position_in_grid.z);
    \\const size_t bank_t = grp * (size_t(IDIM) / 16u) * (size_t)OT_S * PACKED_W;
    \\uint4 tl[2];
    \\for (uint h = 0u; h < 2u; h++) {
    \\  const size_t tk = (size_t)ks * 2u + h;
    \\  const device uint *words = (const device uint *)trellis + bank_t + (tk * (size_t)OT_S + uint(OT_LO) + pair * 2u) * PACKED_W;
    \\  const uint2 t0 = nax_wfrag_i8_k<N>(words, lane, inv_sw_h);
    \\  const uint2 t1 = nax_wfrag_i8_k<N>(words + PACKED_W, lane, inv_sw_h);
    \\  tl[h] = uint4(t0.x, t0.y, t1.x, t1.y);
    \\}
    \\const size_t tile = ((grp * (size_t(ODIM) / 32u) + pair) * (size_t(IDIM) / 32u) + ks) * 1024u + (size_t)lane * 32u;
    \\*(device uint4 *)(y + tile) = tl[0];
    \\*(device uint4 *)(y + tile + 16u) = tl[1];
;

/// Tiling of the decode-once dense INT8 GEMM: `sgm x sgn` simdgroups, each owning `rps` rows (16 or 32) x 32 columns.
/// Use the same 32-row fragment order as GEMM_NAX_I8_DENSE_SOURCE: both 16-row halves
/// share one B load per K slice, at the cost of keeping 32 integer results live per lane.
pub const DenseI8Tile = struct {
    sgm: u32,
    sgn: u32,
    rps: u32,

    pub fn bm(t: DenseI8Tile) u32 {
        return t.sgm * t.rps;
    }
    pub fn bn(t: DenseI8Tile) u32 {
        return t.sgn * 32;
    }
    pub fn threads(t: DenseI8Tile) u32 {
        return t.sgm * t.sgn * 32;
    }
};

fn denseI8FastBody(comptime t: DenseI8Tile, comptime epilogue: []const u8) [:0]const u8 {
    const defs = std.fmt.comptimePrint(
        \\constexpr uint SGM = {d}u;
        \\constexpr uint SGN = {d}u;
        \\constexpr uint RPS = {d}u;
        \\constexpr uint NP = RPS / 16u;
        \\constexpr uint BM = SGM * RPS;
        \\constexpr uint BN = SGN * 32u;
        \\constexpr uint NSG = SGM * SGN;
        \\
    , .{ t.sgm, t.sgn, t.rps });
    return defs ++
        \\const uint sg = uint(simdgroup_index_in_threadgroup);
        \\const uint lane = uint(thread_index_in_simdgroup);
        \\const uint KB = uint(IDIM) / 128u;
        \\const half inv_sw_h = as_type<half>(ushort(uint(INV_SW_H)));
        \\const float sw_f32 = 1.0f / float(inv_sw_h);
        \\const short2 origin = nax_origin(lane);
        \\const uint grp = uint(threadgroup_position_in_grid.z);
        \\const uint groups = uint(threadgroups_per_grid.z);
        \\const uint rows = uint(x_shape[0]) / groups;
        \\const bool row_x = ROWS_X != 0;
        \\const uint output_base = uint(row_x ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x) * BN;
        \\const uint row_in_grp = uint(row_x ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y) * BM;
        \\const uint sg_m = sg / SGN;
        \\const uint sg_n = sg % SGN;
        \\const uint sg_row_in_grp = row_in_grp + sg_m * RPS;
        \\const bool active = sg_row_in_grp < rows;
        \\const uint row0 = grp * rows + sg_row_in_grp;
        \\const uint rem_rows = active ? (rows - 1u - sg_row_in_grp) : 0u;
        \\uint x_off[2u * NP];
        \\#pragma clang loop unroll(full)
        \\for (uint j = 0u; j < 2u * NP; j++) {
        \\  x_off[j] = min(uint(origin.y) + j * 8u, rem_rows) * uint(IDIM);
        \\}
        \\const device int8_t *w_lane = w + (((size_t)grp * ((size_t)ODIM / 32u) + (size_t)(output_base / 32u + sg_n)) * ((size_t)IDIM / 32u)) * 1024u + (size_t)lane * 32u;
        \\constexpr auto desc_mul = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
        \\constexpr auto desc_acc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        \\matmul2d<desc_mul, execution_simdgroup> op_mul;
        \\matmul2d<desc_acc, execution_simdgroup> op_acc;
        \\float4 acc[4u * NP] = {};
        \\if (active) {
        \\  const device int8_t *x_base = x + (size_t)row0 * (size_t)IDIM + (size_t)uint(origin.x);
        \\  const size_t xsb = (size_t)row0 * KB;
        \\  for (uint kb = 0u; kb < KB; kb++) {
        \\    auto left = op_mul.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        \\    auto right = op_mul.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        \\    auto cT0 = op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, int32_t>();
        \\
    ++ (if (t.rps == 32)
        \\    auto cT1 = op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, int32_t>();
        \\
    else
        "") ++
        \\    // Widen once per block so the unrolled slices use constant byte offsets.
        \\    const device int8_t *x_block = x_base + (size_t)kb * 128u;
        \\    const device int8_t *w_block = w_lane + (size_t)kb * 4096u;
        \\    thread uint *ap = (thread uint *)&left;
        \\    thread uint *bp = (thread uint *)&right;
        \\    #pragma clang loop unroll(full)
        \\    for (uint sub = 0u; sub < 4u; sub++) {
        \\      const uint k_off = sub * 32u;
        \\      const device int8_t *wk = w_block + sub * 1024u;
        \\      const uint4 b0 = *(const device uint4 *)(wk);
        \\      const uint4 b1 = *(const device uint4 *)(wk + 16u);
        \\      bp[0] = b0.x; bp[1] = b0.y; bp[2] = b0.z; bp[3] = b0.w;
        \\      bp[4] = b1.x; bp[5] = b1.y; bp[6] = b1.z; bp[7] = b1.w;
        \\      ap[0] = *(const device uint *)(x_block + x_off[0] + k_off);
        \\      ap[1] = *(const device uint *)(x_block + x_off[1] + k_off);
        \\      ap[2] = *(const device uint *)(x_block + x_off[0] + k_off + 16u);
        \\      ap[3] = *(const device uint *)(x_block + x_off[1] + k_off + 16u);
        \\      if (sub == 0u) op_mul.run(left, right, cT0);
        \\      else op_acc.run(left, right, cT0);
        \\
    ++ (if (t.rps == 32)
        \\      ap[0] = *(const device uint *)(x_block + x_off[2] + k_off);
        \\      ap[1] = *(const device uint *)(x_block + x_off[3] + k_off);
        \\      ap[2] = *(const device uint *)(x_block + x_off[2] + k_off + 16u);
        \\      ap[3] = *(const device uint *)(x_block + x_off[3] + k_off + 16u);
        \\      if (sub == 0u) op_mul.run(left, right, cT1);
        \\      else op_acc.run(left, right, cT1);
        \\
    else
        "") ++
        \\    }
        \\    {
        \\      const float s0 = xs[xsb + (x_off[0] >> 7u) + kb];
        \\      const float s1 = xs[xsb + (x_off[1] >> 7u) + kb];
        \\      acc[0] = nax_i8_deq(float4(cT0[0], cT0[1], cT0[2], cT0[3]), s0, acc[0]);
        \\      acc[1] = nax_i8_deq(float4(cT0[4], cT0[5], cT0[6], cT0[7]), s1, acc[1]);
        \\      acc[2] = nax_i8_deq(float4(cT0[8], cT0[9], cT0[10], cT0[11]), s0, acc[2]);
        \\      acc[3] = nax_i8_deq(float4(cT0[12], cT0[13], cT0[14], cT0[15]), s1, acc[3]);
        \\    }
        \\
    ++ (if (t.rps == 32)
        \\    {
        \\      const float s2 = xs[xsb + (x_off[2] >> 7u) + kb];
        \\      const float s3 = xs[xsb + (x_off[3] >> 7u) + kb];
        \\      acc[4] = nax_i8_deq(float4(cT1[0], cT1[1], cT1[2], cT1[3]), s2, acc[4]);
        \\      acc[5] = nax_i8_deq(float4(cT1[4], cT1[5], cT1[6], cT1[7]), s3, acc[5]);
        \\      acc[6] = nax_i8_deq(float4(cT1[8], cT1[9], cT1[10], cT1[11]), s2, acc[6]);
        \\      acc[7] = nax_i8_deq(float4(cT1[12], cT1[13], cT1[14], cT1[15]), s3, acc[7]);
        \\    }
        \\
    else
        "") ++
        \\  }
        \\}
    ++ "\n" ++ epilogue;
}

/// Decode-once INT8 NAX GEMM reading `DENSE_I8_DECODE_SOURCE`'s swizzled weights, storing `inner: half [G*ROWS, ODIM]`
/// (exact replacement for `GEMM_NAX_I8_DENSE_SOURCE`).
pub fn denseI8FastSource(comptime t: DenseI8Tile) [:0]const u8 {
    return denseI8FastBody(t,
        \\if (active) {
        \\  const uint nlive = min(RPS, rows - sg_row_in_grp);
        \\  #pragma clang loop unroll(full)
        \\  for (uint h = 0u; h < NP; h++) {
        \\    if (nlive > 16u * h) nax_i8_store16(acc + 4u * h, y, row0 + 16u * h, uint(ODIM), output_base + sg_n * 32u, origin, nlive - 16u * h, sw_f32);
        \\  }
        \\}
    );
}

/// Stage one 32-row stripe at a time so both halves share 8 KiB. The half4 XOR swizzle
/// spreads fragment stores across banks and cancels on read before the 2-row/SG H16 x H8 butterfly.
/// Keeps live registers below the Apple10 64-GPR occupancy cliff (`~57` EstRegs, `0` in-loop shuffles):
/// - Full-tile fast path (`rem_rows >= 31`) eliminates 4 hoisted `x`/`xs` offset pairs via compile-time
///   `8/16/24 * IDIM` & `KB` strides and pointer increments, with 1 cold branch per scale (`4` vs `8`).
/// - Accumulators convert to compact `half4 hacc[8]` (`16` vs `32` GPRs) before phase 0 so `sg_m == 1`
///   holds half the live state across phase 0's butterfly.
/// - Each half-warp (16 lanes) owns 1 row and processes two 64-elem halves (`H16` via 4 unrolled
///   `simd_shuffle_xor`s + final in-register `v0 ± v1` `H2`), cutting dynamic shuffles by 20%,
///   eliminating all in-loop shuffles, preserving exact bit-order `0..6` FP32 H128, exact 2w-optimal
///   TG bank balance, and full 128 B cache-line coalesced output stores.
pub fn denseI8FastFusedSource(comptime t: DenseI8Tile) [:0]const u8 {
    if (t.bn() != 128) @compileError("fused dense INT8 epilogue needs BN == 128");
    if (t.rps != 32) @compileError("fused dense INT8 epilogue needs 32 rows per SIMD group");
    if (t.sgm != 2 or t.sgn != 4) @compileError("fused dense INT8 epilogue needs 2x4 SGs (BM=64, BN=128)");
    const defs = std.fmt.comptimePrint(
        \\constexpr uint SGM = {d}u;
        \\constexpr uint SGN = {d}u;
        \\constexpr uint RPS = {d}u;
        \\constexpr uint NP = RPS / 16u;
        \\constexpr uint BM = SGM * RPS;
        \\constexpr uint BN = SGN * 32u;
        \\
    , .{ t.sgm, t.sgn, t.rps });
    return defs ++
        \\const uint sg = uint(simdgroup_index_in_threadgroup);
        \\const uint lane = uint(thread_index_in_simdgroup);
        \\const uint KB = uint(IDIM) / 128u;
        \\const uint grp = uint(threadgroup_position_in_grid.z);
        \\const uint groups = uint(threadgroups_per_grid.z);
        \\const uint rows = uint(x_shape[0]) / groups;
        \\const uint row_in_grp = uint((ROWS_X != 0) ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y) * BM;
        \\const uint sg_m = sg / SGN;
        \\const uint sg_n = sg % SGN;
        \\const uint sg_row_in_grp = row_in_grp + sg_m * RPS;
        \\const bool active = sg_row_in_grp < rows;
        \\constexpr auto desc_mul = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
        \\constexpr auto desc_acc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        \\matmul2d<desc_mul, execution_simdgroup> op_mul;
        \\matmul2d<desc_acc, execution_simdgroup> op_acc;
        \\float4 acc[4u * NP] = {};
        \\if (active) {
        \\  const short2 origin = nax_origin(lane);
        \\  const uint output_base = uint((ROWS_X != 0) ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x) * BN;
        \\  const uint row0 = grp * rows + sg_row_in_grp;
        \\  const uint rem_rows = rows - 1u - sg_row_in_grp;
        \\  const device int8_t *wb = w + (((size_t)grp * ((size_t)ODIM / 32u) + (size_t)(output_base / 32u + sg_n)) * ((size_t)IDIM / 32u)) * 1024u + (size_t)lane * 32u;
        \\  if (__builtin_expect(rem_rows >= 31u, 1)) {
        \\    const device int8_t *xb = x + (size_t)(row0 + uint(origin.y)) * (size_t)IDIM + (size_t)uint(origin.x);
        \\    const device float *xs0 = xs + (size_t)(row0 + uint(origin.y)) * (size_t)KB;
        \\    for (uint kb = 0u; kb < KB; kb++) {
        \\      auto left = op_mul.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        \\      auto right = op_mul.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        \\      auto cT0 = op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, int32_t>();
        \\      auto cT1 = op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, int32_t>();
        \\      thread uint *ap = (thread uint *)&left;
        \\      thread uint *bp = (thread uint *)&right;
        \\      #pragma clang loop unroll(full)
        \\      for (uint sub = 0u; sub < 4u; sub++) {
        \\        const uint k_off = sub * 32u;
        \\        const device int8_t *wk = wb + sub * 1024u;
        \\        const uint4 b0 = *(const device uint4 *)(wk);
        \\        const uint4 b1 = *(const device uint4 *)(wk + 16u);
        \\        bp[0] = b0.x; bp[1] = b0.y; bp[2] = b0.z; bp[3] = b0.w;
        \\        bp[4] = b1.x; bp[5] = b1.y; bp[6] = b1.z; bp[7] = b1.w;
        \\        ap[0] = *(const device uint *)(xb + k_off);
        \\        ap[1] = *(const device uint *)(xb + 8u * (size_t)IDIM + k_off);
        \\        ap[2] = *(const device uint *)(xb + k_off + 16u);
        \\        ap[3] = *(const device uint *)(xb + 8u * (size_t)IDIM + k_off + 16u);
        \\        if (sub == 0u) op_mul.run(left, right, cT0);
        \\        else op_acc.run(left, right, cT0);
        \\        ap[0] = *(const device uint *)(xb + 16u * (size_t)IDIM + k_off);
        \\        ap[1] = *(const device uint *)(xb + 24u * (size_t)IDIM + k_off);
        \\        ap[2] = *(const device uint *)(xb + 16u * (size_t)IDIM + k_off + 16u);
        \\        ap[3] = *(const device uint *)(xb + 24u * (size_t)IDIM + k_off + 16u);
        \\        if (sub == 0u) op_mul.run(left, right, cT1);
        \\        else op_acc.run(left, right, cT1);
        \\      }
        \\      xb += 128u;
        \\      wb += 4096u;
        \\      {
        \\        const float s0 = xs0[0];
        \\        if (__builtin_expect(s0 < 0.0f, 0)) {
        \\          acc[0] += ldexp(float4(cT0[0], cT0[1], cT0[2], cT0[3]) * (-s0), int4(-64));
        \\          acc[2] += ldexp(float4(cT0[8], cT0[9], cT0[10], cT0[11]) * (-s0), int4(-64));
        \\        } else {
        \\          acc[0] = fma(float4(cT0[0], cT0[1], cT0[2], cT0[3]), float4(s0), acc[0]);
        \\          acc[2] = fma(float4(cT0[8], cT0[9], cT0[10], cT0[11]), float4(s0), acc[2]);
        \\        }
        \\        const float s1 = xs0[8u * KB];
        \\        if (__builtin_expect(s1 < 0.0f, 0)) {
        \\          acc[1] += ldexp(float4(cT0[4], cT0[5], cT0[6], cT0[7]) * (-s1), int4(-64));
        \\          acc[3] += ldexp(float4(cT0[12], cT0[13], cT0[14], cT0[15]) * (-s1), int4(-64));
        \\        } else {
        \\          acc[1] = fma(float4(cT0[4], cT0[5], cT0[6], cT0[7]), float4(s1), acc[1]);
        \\          acc[3] = fma(float4(cT0[12], cT0[13], cT0[14], cT0[15]), float4(s1), acc[3]);
        \\        }
        \\      }
        \\      {
        \\        const float s2 = xs0[16u * KB];
        \\        if (__builtin_expect(s2 < 0.0f, 0)) {
        \\          acc[4] += ldexp(float4(cT1[0], cT1[1], cT1[2], cT1[3]) * (-s2), int4(-64));
        \\          acc[6] += ldexp(float4(cT1[8], cT1[9], cT1[10], cT1[11]) * (-s2), int4(-64));
        \\        } else {
        \\          acc[4] = fma(float4(cT1[0], cT1[1], cT1[2], cT1[3]), float4(s2), acc[4]);
        \\          acc[6] = fma(float4(cT1[8], cT1[9], cT1[10], cT1[11]), float4(s2), acc[6]);
        \\        }
        \\        const float s3 = xs0[24u * KB];
        \\        if (__builtin_expect(s3 < 0.0f, 0)) {
        \\          acc[5] += ldexp(float4(cT1[4], cT1[5], cT1[6], cT1[7]) * (-s3), int4(-64));
        \\          acc[7] += ldexp(float4(cT1[12], cT1[13], cT1[14], cT1[15]) * (-s3), int4(-64));
        \\        } else {
        \\          acc[5] = fma(float4(cT1[4], cT1[5], cT1[6], cT1[7]), float4(s3), acc[5]);
        \\          acc[7] = fma(float4(cT1[12], cT1[13], cT1[14], cT1[15]), float4(s3), acc[7]);
        \\        }
        \\      }
        \\      xs0 += 1u;
        \\    }
        \\  } else {
        \\    const uint r_pack = min(uint(origin.y), rem_rows)
        \\                      | (min(uint(origin.y) + 8u, rem_rows) << 8u)
        \\                      | (min(uint(origin.y) + 16u, rem_rows) << 16u)
        \\                      | (min(uint(origin.y) + 24u, rem_rows) << 24u);
        \\    const device int8_t *xb = x + (size_t)row0 * (size_t)IDIM + (size_t)uint(origin.x);
        \\    const device float *xs_base = xs + (size_t)row0 * (size_t)KB;
        \\    for (uint kb = 0u; kb < KB; kb++) {
        \\      auto left = op_mul.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        \\      auto right = op_mul.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        \\      auto cT0 = op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, int32_t>();
        \\      auto cT1 = op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, int32_t>();
        \\      thread uint *ap = (thread uint *)&left;
        \\      thread uint *bp = (thread uint *)&right;
        \\      #pragma clang loop unroll(full)
        \\      for (uint sub = 0u; sub < 4u; sub++) {
        \\        const uint k_off = sub * 32u;
        \\        const device int8_t *wk = wb + sub * 1024u;
        \\        const uint4 b0 = *(const device uint4 *)(wk);
        \\        const uint4 b1 = *(const device uint4 *)(wk + 16u);
        \\        bp[0] = b0.x; bp[1] = b0.y; bp[2] = b0.z; bp[3] = b0.w;
        \\        bp[4] = b1.x; bp[5] = b1.y; bp[6] = b1.z; bp[7] = b1.w;
        \\        ap[0] = *(const device uint *)(xb + (r_pack & 31u) * (size_t)IDIM + k_off);
        \\        ap[1] = *(const device uint *)(xb + ((r_pack >> 8u) & 31u) * (size_t)IDIM + k_off);
        \\        ap[2] = *(const device uint *)(xb + (r_pack & 31u) * (size_t)IDIM + k_off + 16u);
        \\        ap[3] = *(const device uint *)(xb + ((r_pack >> 8u) & 31u) * (size_t)IDIM + k_off + 16u);
        \\        if (sub == 0u) op_mul.run(left, right, cT0);
        \\        else op_acc.run(left, right, cT0);
        \\        ap[0] = *(const device uint *)(xb + ((r_pack >> 16u) & 31u) * (size_t)IDIM + k_off);
        \\        ap[1] = *(const device uint *)(xb + ((r_pack >> 24u) & 31u) * (size_t)IDIM + k_off);
        \\        ap[2] = *(const device uint *)(xb + ((r_pack >> 16u) & 31u) * (size_t)IDIM + k_off + 16u);
        \\        ap[3] = *(const device uint *)(xb + ((r_pack >> 24u) & 31u) * (size_t)IDIM + k_off + 16u);
        \\        if (sub == 0u) op_mul.run(left, right, cT1);
        \\        else op_acc.run(left, right, cT1);
        \\      }
        \\      xb += 128u;
        \\      wb += 4096u;
        \\      {
        \\        const float s0 = xs_base[(r_pack & 31u) * KB];
        \\        acc[0] = nax_i8_deq(float4(cT0[0], cT0[1], cT0[2], cT0[3]), s0, acc[0]);
        \\        acc[2] = nax_i8_deq(float4(cT0[8], cT0[9], cT0[10], cT0[11]), s0, acc[2]);
        \\        const float s1 = xs_base[((r_pack >> 8u) & 31u) * KB];
        \\        acc[1] = nax_i8_deq(float4(cT0[4], cT0[5], cT0[6], cT0[7]), s1, acc[1]);
        \\        acc[3] = nax_i8_deq(float4(cT0[12], cT0[13], cT0[14], cT0[15]), s1, acc[3]);
        \\      }
        \\      {
        \\        const float s2 = xs_base[((r_pack >> 16u) & 31u) * KB];
        \\        acc[4] = nax_i8_deq(float4(cT1[0], cT1[1], cT1[2], cT1[3]), s2, acc[4]);
        \\        acc[6] = nax_i8_deq(float4(cT1[8], cT1[9], cT1[10], cT1[11]), s2, acc[6]);
        \\        const float s3 = xs_base[((r_pack >> 24u) & 31u) * KB];
        \\        acc[5] = nax_i8_deq(float4(cT1[4], cT1[5], cT1[6], cT1[7]), s3, acc[5]);
        \\        acc[7] = nax_i8_deq(float4(cT1[12], cT1[13], cT1[14], cT1[15]), s3, acc[7]);
        \\      }
        \\      xs_base += 1u;
        \\    }
        \\  }
        \\}
        \\alignas(16) threadgroup half4 ep_tg[RPS][32];
        \\const half inv_sw_h = as_type<half>(ushort(uint(INV_SW_H)));
        \\const float sw_f32 = 1.0f / float(inv_sw_h);
        \\half4 hacc[4u * NP];
        \\#pragma clang loop unroll(full)
        \\for (uint i = 0u; i < 4u * NP; i++) hacc[i] = half4(acc[i] * sw_f32);
        \\const short2 origin = nax_origin(lane);
        \\const uint output_base = uint((ROWS_X != 0) ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x) * BN;
        \\const float sc = 0.08838834764831845f;
        \\const uint row_sub = lane >> 4u;
        \\const uint sub_lane = lane & 15u;
        \\const uint r_base = (sg & 3u) + ((sg >> 2u) << 3u) + (row_sub << 2u);
        \\const uint r_swz = (r_base & 7u) << 2u;
        \\using Out4 = vec<OutT, 4>;
        \\#pragma clang loop unroll(full)
        \\for (uint phase = 0u; phase < SGM; phase++) {
        \\  const uint stripe = row_in_grp + phase * RPS;
        \\  if (stripe < rows) {
        \\    if (phase != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if (sg_m == phase) {
        \\      #pragma clang loop unroll(full)
        \\      for (uint h = 0u; h < NP; h++) {
        \\        const uint wr = h * 16u + uint(origin.y);
        \\        #pragma clang loop unroll(full)
        \\        for (uint ct = 0u; ct < 2u; ct++) {
        \\          const uint chunk = sg_n * 8u + ct * 4u + (uint(origin.x) >> 2u);
        \\          const uint swz = chunk ^ ((wr & 7u) << 2u);
        \\          const uint aoff = h * 4u + ct * 2u;
        \\          ep_tg[wr][swz] = hacc[aoff];
        \\          ep_tg[wr + 8u][swz] = hacc[aoff + 1u];
        \\        }
        \\      }
        \\    }
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    const uint m_live = min(RPS, rows - stripe);
        \\    const device half4 *svh4 = (const device half4 *)(svh + (size_t)grp * (size_t)ODIM + output_base) + sub_lane;
        \\    const half4 sh0_h = svh4[0];
        \\    const half4 sh1_h = svh4[16];
        \\    #pragma clang loop unroll(full)
        \\    for (uint p2 = 0u; p2 < 2u; p2++) {
        \\      const uint r = r_base + p2 * 16u;
        \\      float4 v0, v1;
        \\      {
        \\        float4 t = float4(ep_tg[r][sub_lane ^ r_swz]);
        \\        const float s0 = t.x + t.y, s1 = t.x - t.y, s2 = t.z + t.w, s3 = t.z - t.w;
        \\        t = float4(s0 + s2, s1 + s3, s0 - s2, s1 - s3);
        \\        #pragma clang loop unroll(full)
        \\        for (ushort bit = 1u; bit <= 8u; bit <<= 1u) {
        \\          const float4 p = simd_shuffle_xor(t, bit);
        \\          t = ((lane & bit) == 0u) ? (t + p) : (p - t);
        \\        }
        \\        v0 = t;
        \\      }
        \\      {
        \\        float4 t = float4(ep_tg[r][(16u | sub_lane) ^ r_swz]);
        \\        const float s0 = t.x + t.y, s1 = t.x - t.y, s2 = t.z + t.w, s3 = t.z - t.w;
        \\        t = float4(s0 + s2, s1 + s3, s0 - s2, s1 - s3);
        \\        #pragma clang loop unroll(full)
        \\        for (ushort bit = 1u; bit <= 8u; bit <<= 1u) {
        \\          const float4 p = simd_shuffle_xor(t, bit);
        \\          t = ((lane & bit) == 0u) ? (t + p) : (p - t);
        \\        }
        \\        v1 = t;
        \\      }
        \\      if (r < m_live) {
        \\        const uint out_stride = (ROW_MAJOR_OUT != 0) ? (groups * uint(ODIM)) : uint(ODIM);
        \\        const uint out_row = (ROW_MAJOR_OUT != 0) ? (stripe + r) : (grp * rows + stripe + r);
        \\        const uint y_col = ((ROW_MAJOR_OUT != 0) ? (grp * uint(ODIM)) : 0u) + output_base + sub_lane * 4u;
        \\        const size_t y_row_off = (size_t)out_row * (size_t)out_stride + (size_t)y_col;
        \\        *(device Out4 *)(y + y_row_off) = Out4(((v0 + v1) * sc) * float4(sh0_h));
        \\        *(device Out4 *)(y + y_row_off + 64u) = Out4(((v0 - v1) * sc) * float4(sh1_h));
        \\      }
        \\    }
        \\  }
        \\}
    ;
}

pub const dense_i8_tile: DenseI8Tile = .{ .sgm = 2, .sgn = 4, .rps = 32 };
pub const dense_i8_fused_tile = dense_i8_tile;

pub const GEMM_NAX_I8_FAST_SOURCE: [:0]const u8 = denseI8FastSource(dense_i8_tile);
pub const GEMM_NAX_I8_FAST_FUSED_SOURCE: [:0]const u8 = denseI8FastFusedSource(dense_i8_fused_tile);

test "prepare i8 spreads small batches across four SIMD groups per threadgroup" {
    for (1..33) |n| {
        const rows: c_int = @intCast(n);
        try std.testing.expectEqual(@divFloor(rows + 3, 4), prepareI8GridY(rows));
    }
    try std.testing.expectEqual(2, prepareI8GridY(33));
    try std.testing.expectEqual(2, prepareI8GridY(64));
    try std.testing.expectEqual(67108864, prepareI8GridY(std.math.maxInt(c_int)));
}

test "dense i8 fused BM64 preserves every half4 entering H128 across scratch reuse" {
    const t = dense_i8_fused_tile;
    try std.testing.expectEqual(64, t.bm());
    try std.testing.expectEqual(128, t.bn());
    try std.testing.expectEqual(256, t.threads());

    // Verify exact 2w-optimal TG bank balance on both fragment writes and E2-128B reads,
    // plus complete bijective coverage across scratch reuse for all M in 1..64.
    var scratch: [t.rps][32]u64 = undefined;
    try std.testing.expectEqual(8192, @sizeOf(@TypeOf(scratch)));
    const nsg = t.threads() / 32;
    for (0..nsg) |sg| {
        for (0..2) |p2| {
            for ([_]usize{ 0, 16 }) |k16| {
                var banks: [32]u32 = @splat(0);
                for (0..32) |lane| {
                    const row_sub = lane >> 4;
                    const sub_lane = lane & 15;
                    const r_base = (sg & 3) + ((sg >> 2) << 3) + (row_sub << 2);
                    const swz = (k16 | sub_lane) ^ ((r_base & 7) << 2);
                    _ = p2;
                    banks[(2 * swz) % 32] += 1;
                    banks[(2 * swz + 1) % 32] += 1;
                }
                for (banks) |cnt| try std.testing.expectEqual(@as(u32, 2), cnt);
            }
        }
    }
    for (1..65) |rows| {
        var flushed: usize = 0;
        for (0..t.sgm) |phase| {
            const base = phase * t.rps;
            if (base >= rows) continue;
            for (0..t.sgn) |n| {
                for (0..32) |lane| {
                    const x = ((lane >> 2) & 2) | (lane & 1);
                    const y = ((lane >> 2) & 4) | ((lane >> 1) & 3);
                    for (0..4) |j| {
                        const r = y + j * 8;
                        for (0..2) |ct| {
                            const chunk = n * 8 + ct * 4 + x;
                            scratch[r][chunk ^ ((r & 7) << 2)] = (base + r) * 32 + chunk;
                        }
                    }
                }
            }
            const m_live = @min(t.rps, rows - base);
            for (0..nsg) |sg| {
                for (0..2) |p2| {
                    for (0..2) |row_sub| {
                        const r = (sg & 3) + ((sg >> 2) << 3) + (row_sub << 2) + p2 * 16;
                        if (r >= m_live) continue;
                        const r_swz = (r & 7) << 2;
                        for (0..16) |sub_lane| {
                            try std.testing.expectEqual((base + r) * 32 + sub_lane, scratch[r][sub_lane ^ r_swz]);
                            try std.testing.expectEqual((base + r) * 32 + (16 | sub_lane), scratch[r][(16 | sub_lane) ^ r_swz]);
                        }
                        flushed += 1;
                    }
                }
            }
        }
        try std.testing.expectEqual(rows, flushed);
    }
}
