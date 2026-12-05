//! Pure Metal source templates for EXL3 INT8 NAX prefill GEMM (MoE & dense) and per-128-block
//! Hadamard -> INT8 activation quantization. Imports only `kernels_source_f16.zig`.
const src_f16 = @import("kernels_source_f16.zig");

/// Direct `int8 x int8 -> int32` NAX MoE GEMM (`BM=64, BN=32`, 4 SGs collaboratively decoding 16 trellis
/// tiles per `K=128` into double-buffered 8 KB `bT_tg[2]`, 16 rows/SG `16x32x32` MMA with separated register
/// phases so `cT[16]` dies before trellis decode and `mode::multiply` avoids zeroing `cT`).
pub const GEMM_NAX_I8_SOURCE: [:0]const u8 =
    \\uint win = uint(threadgroup_position_in_grid.y);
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
    \\if (n == 0u || n > uint(WIN)) return;
    \\const half inv_sw_h = as_type<half>(ushort(uint(INV_SW_H)));
    \\const float sw_f32 = 1.0f / float(inv_sw_h);
    \\const short2 origin = nax_origin(lane);
    \\const uint output_base = uint(threadgroup_position_in_grid.x) * 32u;
    \\const uint last_row = uint(x_shape[0]) - 1u;
    \\const uint sg_k = sg >> 1u;
    \\const uint sg_n = sg & 1u;
    \\threadgroup uint bT_tg[2][4][4][2][32];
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
    \\  const device uint *wp = trellis_e + ((size_t)sg_k * (size_t)OT + (size_t)(output_base / TILE + sg_n)) * PACKED_W;
    \\  const uint sg_row = sg * 16u;
    \\  const bool active = sg_row < nlive;
    \\  const uint sg_nlive = active ? min(16u, nlive - sg_row) : 0u;
    \\  const uint row0 = run0 + sg_row;
    \\  const uint r0 = min(row0 + uint(origin.y), last_row);
    \\  const uint r1 = min(row0 + uint(origin.y) + 8u, last_row);
    \\  const device int8_t *x0 = x + (size_t)r0 * (size_t)IDIM + uint(origin.x);
    \\  const device int8_t *x1 = x + (size_t)r1 * (size_t)IDIM + uint(origin.x);
    \\  const size_t xsb0 = (size_t)r0 * (size_t)KB;
    \\  const size_t xsb1 = (size_t)r1 * (size_t)KB;
    \\  float acc[16];
    \\  for (uint s = 0u; s < 16u; s++) acc[s] = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (uint sub = 0u; sub < 4u; sub++) {
    \\    const uint2 t = nax_wfrag_i8_k<N>(wp, lane, inv_sw_h);
    \\    wp += 2u * (size_t)OT * PACKED_W;
    \\    bT_tg[0][sub][sg][0][lane] = t.x;
    \\    bT_tg[0][sub][sg][1][lane] = t.y;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint kb = 0u; kb < KB; kb++) {
    \\    const uint buf = kb & 1u;
    \\    const uint nxt = buf ^ 1u;
    \\    if (active) {
    \\      auto left = op_mul.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\      auto right = op_mul.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\      auto cT = op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, int32_t>();
    \\      thread uint *ap = (thread uint *)&left;
    \\      thread uint *bp = (thread uint *)&right;
    \\      #pragma clang loop unroll(full)
    \\      for (uint sub = 0u; sub < 4u; sub++) {
    \\        const uint k_off = kb * 128u + sub * 32u;
    \\        ap[0] = *(const device uint *)(x0 + k_off);
    \\        ap[1] = *(const device uint *)(x1 + k_off);
    \\        ap[2] = *(const device uint *)(x0 + k_off + 16u);
    \\        ap[3] = *(const device uint *)(x1 + k_off + 16u);
    \\        bp[0] = bT_tg[buf][sub][0][0][lane]; bp[1] = bT_tg[buf][sub][0][1][lane];
    \\        bp[2] = bT_tg[buf][sub][1][0][lane]; bp[3] = bT_tg[buf][sub][1][1][lane];
    \\        bp[4] = bT_tg[buf][sub][2][0][lane]; bp[5] = bT_tg[buf][sub][2][1][lane];
    \\        bp[6] = bT_tg[buf][sub][3][0][lane]; bp[7] = bT_tg[buf][sub][3][1][lane];
    \\        if (sub == 0u) op_mul.run(left, right, cT);
    \\        else op_acc.run(left, right, cT);
    \\      }
    \\      const float s0 = xs[xsb0 + kb], s1 = xs[xsb1 + kb];
    \\      if (__builtin_expect((s0 < 0.0f) || (s1 < 0.0f), 0)) {
    \\        for (uint c = 0u; c < 4u; c++) {
    \\          acc[0u + c] = nax_i8_deq(cT[0u + c], s0, acc[0u + c]);
    \\          acc[4u + c] = nax_i8_deq(cT[4u + c], s1, acc[4u + c]);
    \\          acc[8u + c] = nax_i8_deq(cT[8u + c], s0, acc[8u + c]);
    \\          acc[12u + c] = nax_i8_deq(cT[12u + c], s1, acc[12u + c]);
    \\        }
    \\      } else {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) {
    \\          acc[0u + c] = fma(float(cT[0u + c]), s0, acc[0u + c]);
    \\          acc[4u + c] = fma(float(cT[4u + c]), s1, acc[4u + c]);
    \\          acc[8u + c] = fma(float(cT[8u + c]), s0, acc[8u + c]);
    \\          acc[12u + c] = fma(float(cT[12u + c]), s1, acc[12u + c]);
    \\        }
    \\      }
    \\    }
    \\    if (kb + 1u < KB) {
    \\      #pragma clang loop unroll(full)
    \\      for (uint sub = 0u; sub < 4u; sub++) {
    \\        const uint2 t = nax_wfrag_i8_k<N>(wp, lane, inv_sw_h);
    \\        wp += 2u * (size_t)OT * PACKED_W;
    \\        bT_tg[nxt][sub][sg][0][lane] = t.x;
    \\        bT_tg[nxt][sub][sg][1][lane] = t.y;
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\  }
    \\  if (active) nax_i8_store16(acc, y, row0, uint(ODIM), output_base, origin, sg_nlive, sw_f32);
    \\  if (run_end < end) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  row = run_end;
    \\}
;

pub const GEMM_NAX_I8_TM_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(
    src_f16.metalReplaceFound(
        GEMM_NAX_I8_SOURCE,
        "const device uint *wp = trellis_e + ((size_t)sg_k * (size_t)OT + (size_t)(output_base / TILE + sg_n)) * PACKED_W;",
        "const device uint *wp = trellis_e + ((size_t)(output_base / (2u * TILE)) * (size_t)IT * 2u + (size_t)sg_k * 2u + (size_t)sg_n) * PACKED_W;",
    ),
    "wp += 2u * (size_t)OT * PACKED_W;",
    "wp += 4u * PACKED_W;",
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
        "        x0 = (a0 == 0u) ? 0.0f : ((a0 < 0x0080u) ? (((u0 & 0x8000u) ? -1.0f : 1.0f) * float(a0) * 0x1.0p-69f) : as_type<float>(((u0 & 0x8000u) << 16u) | ((a0 + 0x2000u) << 16u)));\n" ++
        "        x1 = (a1 == 0u) ? 0.0f : ((a1 < 0x0080u) ? (((u1 & 0x8000u) ? -1.0f : 1.0f) * float(a1) * 0x1.0p-69f) : as_type<float>(((u1 & 0x8000u) << 16u) | ((a1 + 0x2000u) << 16u)));\n" ++
        "        x2 = (a2 == 0u) ? 0.0f : ((a2 < 0x0080u) ? (((u2 & 0x8000u) ? -1.0f : 1.0f) * float(a2) * 0x1.0p-69f) : as_type<float>(((u2 & 0x8000u) << 16u) | ((a2 + 0x2000u) << 16u)));\n" ++
        "        x3 = (a3 == 0u) ? 0.0f : ((a3 < 0x0080u) ? (((u3 & 0x8000u) ? -1.0f : 1.0f) * float(a3) * 0x1.0p-69f) : as_type<float>(((u3 & 0x8000u) << 16u) | ((a3 + 0x2000u) << 16u)));\n" ++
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

pub const TOKEN_PAIR_PREPARE_MULTI_I8_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(
    src_f16.metalReplaceFound(
        src_f16.metalReplaceFound(
            src_f16.TOKEN_PAIR_PREPARE_MULTI_SOURCE,
            \\  const float x0 = float(x[xb + lane]);
            \\  const float x1 = float(x[xb + lane + 32u]);
            \\  const float x2 = float(x[xb + lane + 64u]);
            \\  const float x3 = float(x[xb + lane + 96u]);
        ,
            i8Load4Block("x_pre"),
        ),
        \\  yg[yb + lane] = half((s0 + s2) * sc);
        \\  yg[yb + lane + 32u] = half((s1 + s3) * sc);
        \\  yg[yb + lane + 64u] = half((s0 - s2) * sc);
        \\  yg[yb + lane + 96u] = half((s1 - s3) * sc);
    ,
        i8QuantBlock("yg", "yg_s", "g", "IDIM", "yb", "x_pre"),
    ),
    \\  yu[yb + lane] = half((s0 + s2) * sc);
    \\  yu[yb + lane + 32u] = half((s1 + s3) * sc);
    \\  yu[yb + lane + 64u] = half((s0 - s2) * sc);
    \\  yu[yb + lane + 96u] = half((s1 - s3) * sc);
,
    i8QuantBlock("yu", "yu_s", "u", "IDIM", "yb", "x_pre"),
);

/// `PREPARE_SOURCE` emitting row-major `int8_t` (`y`) + per-128-block `float` scale (`scales`) with `HAD_SCALE` deferred into `scales`.
pub const PREPARE_I8_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(
    src_f16.metalReplaceFound(
        src_f16.PREPARE_SOURCE,
        \\  float4 v = float4(
        \\    float(x[xb + lane]) * sh.x,
        \\    float(x[xb + lane + 32u]) * sh.y,
        \\    float(x[xb + lane + 64u]) * sh.z,
        \\    float(x[xb + lane + 96u]) * sh.w);
    ,
        i8Load4Block("x_pre") ++ "\n  float4 v = float4(x0 * sh.x, x1 * sh.y, x2 * sh.z, x3 * sh.w);",
    ),
    \\  y[xb + lane] = half((s0 + s2) * sc);
    \\  y[xb + lane + 32u] = half((s1 + s3) * sc);
    \\  y[xb + lane + 64u] = half((s0 - s2) * sc);
    \\  y[xb + lane + 96u] = half((s1 - s3) * sc);
,
    i8QuantBlock("y", "scales", "o", "IDIM", "xb", "x_pre"),
);

pub const MID_MULTI_I8_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(
    src_f16.MID_MULTI_SOURCE,
    \\  yd[xb + lane] = half((s0 + s2) * sc);
    \\  yd[xb + lane + 32u] = half((s1 + s3) * sc);
    \\  yd[xb + lane + 64u] = half((s0 - s2) * sc);
    \\  yd[xb + lane + 96u] = half((s1 - s3) * sc);
,
    i8QuantBlock("yd", "yd_s", "d", "ODIM", "xb", "false"),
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
    \\threadgroup float ep[16 * 128];
    \\if (uint(ROWS) <= 16u) {
    \\  constexpr auto desc_mul = matmul2d_descriptor(16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  constexpr auto desc_acc = matmul2d_descriptor(16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<desc_mul, execution_simdgroup> op_mul;
    \\  matmul2d<desc_acc, execution_simdgroup> op_acc;
    \\  float acc[8];
    \\  for (uint i = 0u; i < 8u; i++) acc[i] = 0.0f;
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
    \\      ap[1] = *(const device uint *)(x1 + k_off);
    \\      ap[2] = *(const device uint *)(x0 + k_off + 16u);
    \\      ap[3] = *(const device uint *)(x1 + k_off + 16u);
    \\      const uint2 t0 = nax_wfrag_i8_k<N>(wp, lane, inv_sw_h);
    \\      const uint2 t1 = nax_wfrag_i8_k<N>(wp + (size_t)OT * PACKED_W, lane, inv_sw_h);
    \\      wp += 2u * (size_t)OT * PACKED_W;
    \\      bp[0] = t0.x; bp[1] = t0.y; bp[2] = t1.x; bp[3] = t1.y;
    \\      if (sub == 0u) op_mul.run(left, right, cT);
    \\      else op_acc.run(left, right, cT);
    \\    }
    \\    const float s0 = xs[xsb0 + kb], s1 = xs[xsb1 + kb];
    \\    if (__builtin_expect((s0 < 0.0f) || (s1 < 0.0f), 0)) {
    \\      for (uint c = 0u; c < 4u; c++) {
    \\        acc[0u + c] = nax_i8_deq(cT[0u + c], s0, acc[0u + c]);
    \\        acc[4u + c] = nax_i8_deq(cT[4u + c], s1, acc[4u + c]);
    \\      }
    \\    } else {
    \\      #pragma clang loop unroll(full)
    \\      for (uint c = 0u; c < 4u; c++) {
    \\        acc[0u + c] = metal::fma(float(cT[0u + c]), s0, acc[0u + c]);
    \\        acc[4u + c] = metal::fma(float(cT[4u + c]), s1, acc[4u + c]);
    \\      }
    \\    }
    \\  }
    \\  if (FOLD != 0) {
    \\    if (uint(origin.y) < uint(ROWS))
    \\      *(threadgroup float4 *)(ep + uint(origin.y) * 128u + col_off) = float4(acc[0], acc[1], acc[2], acc[3]) * sw_f32;
    \\    if (uint(origin.y) + 8u < uint(ROWS))
    \\      *(threadgroup float4 *)(ep + (uint(origin.y) + 8u) * 128u + col_off) = float4(acc[4], acc[5], acc[6], acc[7]) * sw_f32;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const uint ob_col = ob * 128u + lane;
    \\    const device half *sv_g = svh + (size_t)grp * (size_t)ODIM + ob_col;
    \\    const float4 sv = float4(float(sv_g[0]), float(sv_g[32]), float(sv_g[64]), float(sv_g[96]));
    \\    for (uint lr = sg; lr < uint(ROWS); lr += 8u) {
    \\      const threadgroup float *pr = ep + lr * 128u + lane;
    \\      const float4 v = exl3_h128(float4(pr[0], pr[32], pr[64], pr[96]), lane);
    \\      const size_t yoff = (size_t)(row_base + lr) * (size_t)ODIM + ob_col;
    \\      exl3_store(y + yoff, v.x * psc * sv.x);
    \\      exl3_store(y + yoff + 32u, v.y * psc * sv.y);
    \\      exl3_store(y + yoff + 64u, v.z * psc * sv.z);
    \\      exl3_store(y + yoff + 96u, v.w * psc * sv.w);
    \\    }
    \\  } else {
    \\    if (uint(origin.y) < uint(ROWS)) {
    \\      const size_t y0 = (size_t)((row_base + uint(origin.y)) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\      for (uint c = 0u; c < 4u; c++) exl3_store(y + y0 + c, acc[c] * sw_f32);
    \\    }
    \\    if (uint(origin.y) + 8u < uint(ROWS)) {
    \\      const size_t y1 = (size_t)((row_base + uint(origin.y) + 8u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\      for (uint c = 0u; c < 4u; c++) exl3_store(y + y1 + c, acc[4u + c] * sw_f32);
    \\    }
    \\  }
    \\} else {
    \\  constexpr auto desc_mul = matmul2d_descriptor(32, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  constexpr auto desc_acc = matmul2d_descriptor(32, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<desc_mul, execution_simdgroup> op_mul;
    \\  matmul2d<desc_acc, execution_simdgroup> op_acc;
    \\  float acc[16];
    \\  for (uint i = 0u; i < 16u; i++) acc[i] = 0.0f;
    \\  const uint r0 = min(uint(origin.y), last_r);
    \\  const uint r1 = min(uint(origin.y) + 8u, last_r);
    \\  const uint r2 = min(uint(origin.y) + 16u, last_r);
    \\  const uint r3 = min(uint(origin.y) + 24u, last_r);
    \\  const device int8_t *x0 = x + (size_t)(row_base + r0) * (size_t)IDIM + uint(origin.x);
    \\  const device int8_t *x1 = x + (size_t)(row_base + r1) * (size_t)IDIM + uint(origin.x);
    \\  const device int8_t *x2 = x + (size_t)(row_base + r2) * (size_t)IDIM + uint(origin.x);
    \\  const device int8_t *x3 = x + (size_t)(row_base + r3) * (size_t)IDIM + uint(origin.x);
    \\  const size_t xsb0 = (size_t)(row_base + r0) * (size_t)KB_TOT;
    \\  const size_t xsb1 = (size_t)(row_base + r1) * (size_t)KB_TOT;
    \\  const size_t xsb2 = (size_t)(row_base + r2) * (size_t)KB_TOT;
    \\  const size_t xsb3 = (size_t)(row_base + r3) * (size_t)KB_TOT;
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
    \\      ap[1] = *(const device uint *)(x1 + k_off);
    \\      ap[2] = *(const device uint *)(x0 + k_off + 16u);
    \\      ap[3] = *(const device uint *)(x1 + k_off + 16u);
    \\      ap[4] = *(const device uint *)(x2 + k_off);
    \\      ap[5] = *(const device uint *)(x3 + k_off);
    \\      ap[6] = *(const device uint *)(x2 + k_off + 16u);
    \\      ap[7] = *(const device uint *)(x3 + k_off + 16u);
    \\      const uint2 t0 = nax_wfrag_i8_k<N>(wp, lane, inv_sw_h);
    \\      const uint2 t1 = nax_wfrag_i8_k<N>(wp + (size_t)OT * PACKED_W, lane, inv_sw_h);
    \\      wp += 2u * (size_t)OT * PACKED_W;
    \\      bp[0] = t0.x; bp[1] = t0.y; bp[2] = t1.x; bp[3] = t1.y;
    \\      if (sub == 0u) op_mul.run(left, right, cT);
    \\      else op_acc.run(left, right, cT);
    \\    }
    \\    const float s0 = xs[xsb0 + kb], s1 = xs[xsb1 + kb], s2 = xs[xsb2 + kb], s3 = xs[xsb3 + kb];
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
    \\  if (FOLD != 0) {
    \\    const uint ob_col = ob * 128u + lane;
    \\    const device half *sv_g = svh + (size_t)grp * (size_t)ODIM + ob_col;
    \\    const float4 sv = float4(float(sv_g[0]), float(sv_g[32]), float(sv_g[64]), float(sv_g[96]));
    \\    for (uint pass = 0u; pass < 2u; pass++) {
    \\      const uint r_base = pass * 16u;
    \\      if (r_base >= uint(ROWS)) break;
    \\      const uint pass_rows = min(16u, uint(ROWS) - r_base);
    \\      if (pass > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      const thread float *ap_f = acc + pass * 8u;
    \\      if (uint(origin.y) < pass_rows)
    \\        *(threadgroup float4 *)(ep + uint(origin.y) * 128u + col_off) = float4(ap_f[0], ap_f[1], ap_f[2], ap_f[3]) * sw_f32;
    \\      if (uint(origin.y) + 8u < pass_rows)
    \\        *(threadgroup float4 *)(ep + (uint(origin.y) + 8u) * 128u + col_off) = float4(ap_f[4], ap_f[5], ap_f[6], ap_f[7]) * sw_f32;
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      for (uint lr = sg; lr < pass_rows; lr += 8u) {
    \\        const threadgroup float *pr = ep + lr * 128u + lane;
    \\        const float4 v = exl3_h128(float4(pr[0], pr[32], pr[64], pr[96]), lane);
    \\        const size_t yoff = (size_t)(row_base + r_base + lr) * (size_t)ODIM + ob_col;
    \\        exl3_store(y + yoff, v.x * psc * sv.x);
    \\        exl3_store(y + yoff + 32u, v.y * psc * sv.y);
    \\        exl3_store(y + yoff + 64u, v.z * psc * sv.z);
    \\        exl3_store(y + yoff + 96u, v.w * psc * sv.w);
    \\      }
    \\    }
    \\  } else {
    \\    if (uint(origin.y) < uint(ROWS)) {
    \\      const size_t y0 = (size_t)((row_base + uint(origin.y)) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\      for (uint c = 0u; c < 4u; c++) exl3_store(y + y0 + c, acc[c] * sw_f32);
    \\    }
    \\    if (uint(origin.y) + 8u < uint(ROWS)) {
    \\      const size_t y1 = (size_t)((row_base + uint(origin.y) + 8u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\      for (uint c = 0u; c < 4u; c++) exl3_store(y + y1 + c, acc[4u + c] * sw_f32);
    \\    }
    \\    if (uint(origin.y) + 16u < uint(ROWS)) {
    \\      const size_t y2 = (size_t)((row_base + uint(origin.y) + 16u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\      for (uint c = 0u; c < 4u; c++) exl3_store(y + y2 + c, acc[8u + c] * sw_f32);
    \\    }
    \\    if (uint(origin.y) + 24u < uint(ROWS)) {
    \\      const size_t y3 = (size_t)((row_base + uint(origin.y) + 24u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\      for (uint c = 0u; c < 4u; c++) exl3_store(y + y3 + c, acc[12u + c] * sw_f32);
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
    \\    const float4 v = exl3_h128(float4(x0 * sh.x, x1 * sh.y, x2 * sh.z, x3 * sh.w), lane);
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
    \\      const float4 v = exl3_h128(float4(pr[0], pr[32], pr[64], pr[96]), lane);
    \\      const size_t yoff = (size_t)(row_base + r_base + lr) * (size_t)ODIM + ob_col;
    \\      exl3_store(y + yoff, v.x * psc * sv.x);
    \\      exl3_store(y + yoff + 32u, v.y * psc * sv.y);
    \\      exl3_store(y + yoff + 64u, v.z * psc * sv.z);
    \\      exl3_store(y + yoff + 96u, v.w * psc * sv.w);
    \\    }
    \\  }
    \\} else {
    \\  if (uint(origin.y) < uint(ROWS)) {
    \\    const size_t y0 = (size_t)((row_base + uint(origin.y)) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) exl3_store(y + y0 + c, acc[c] * sw_f32);
    \\  }
    \\  if (uint(origin.y) + 8u < uint(ROWS)) {
    \\    const size_t y1 = (size_t)((row_base + uint(origin.y) + 8u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) exl3_store(y + y1 + c, acc[4u + c] * sw_f32);
    \\  }
    \\  if (uint(origin.y) + 16u < uint(ROWS)) {
    \\    const size_t y2 = (size_t)((row_base + uint(origin.y) + 16u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) exl3_store(y + y2 + c, acc[8u + c] * sw_f32);
    \\  }
    \\  if (uint(origin.y) + 24u < uint(ROWS)) {
    \\    const size_t y3 = (size_t)((row_base + uint(origin.y) + 24u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) exl3_store(y + y3 + c, acc[12u + c] * sw_f32);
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
