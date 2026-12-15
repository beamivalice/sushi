//! Sparse sorted INT8 MoE. Each simdgroup owns one column pair for every run in the window.
const std = @import("std");
const mlx = @import("mlx_host").mlx;
const exl3 = @import("expert_exl3.zig");
const kernels = @import("expert_exl3_kernels.zig");
const kernel_src = @import("kernel_source.zig");
const src_f16 = @import("kernels_source_f16.zig");

pub const BN: c_int = 128;
pub var moe_i8_bn128_force: ?bool = null;
pub var calls: u64 = 0;

pub fn preferFor(rows: c_int, experts: u32, topk: c_int, order: kernels.TileOrder) bool {
    if (rows <= 16 or rows > 64 or experts == 0 or topk <= 0) return false;
    if (@import("builtin").is_test) if (moe_i8_bn128_force) |force| return force;
    const limit: i64 = if (order == .pack) 4 else 2;
    return @as(i64, rows) * topk <= limit * experts;
}

pub fn serves(tiles: kernels.TileView, order: kernels.TileOrder) bool {
    return tiles.ot > 0 and @rem(tiles.ot, BN / 16) == 0 and
        (order == .pack or @rem(tiles.ot_lo, 2) == 0) and kernels.gemmNaxOn();
}

pub fn grid(out_dim: c_int, nwin: c_int, yx: bool) ![2]c_int {
    if (out_dim <= 0 or @rem(out_dim, BN) != 0 or nwin <= 0) return error.BadExl3Shape;
    const cols = @divExact(out_dim, BN);
    const gx = std.math.mul(c_int, if (yx) nwin else cols, 128) catch return error.BadExl3Shape;
    return .{ gx, if (yx) cols else nwin };
}

// Keep the stride expressions in residentGemm's canonical spelling for both physical orders.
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
    \\      #pragma clang loop unroll(disable)
    \\      for (uint sub = 0u; sub < 4u; sub++) {
    \\        uint2 b0 = uint2(0u), b1 = uint2(0u), b2 = uint2(0u), b3 = uint2(0u);
    \\        #pragma clang loop unroll(disable)
    \\        for (uint kh = 0u; kh < 2u; kh++) {
    \\          const uint2 t0 = nax_wfrag_i8_k<N>(wp, lane, inv_sw_h);
    \\          const uint2 t1 = nax_wfrag_i8_k<N>(wp + PACKED_W, lane, inv_sw_h);
    \\          wp += k_step;
    \\          if (kh == 0u) { b0 = t0; b1 = t1; }
    \\          else { b2 = t0; b3 = t1; }
    \\        }
    \\        bp[0] = b0.x; bp[1] = b0.y; bp[2] = b1.x; bp[3] = b1.y;
    \\        bp[4] = b2.x; bp[5] = b2.y; bp[6] = b3.x; bp[7] = b3.y;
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

pub const MOE_GEMM_I8_BN128_TM_SOURCE = src_f16.metalReplaceFound(
    src_f16.metalReplaceFound(MOE_GEMM_I8_BN128_PACK_SOURCE, "(size_t)(output_base / TILE) * PACKED_W", "(size_t)(output_base / 32u) * (size_t)IT * 2u * PACKED_W"),
    "(size_t)OT * PACKED_W",
    "2u * PACKED_W",
);
pub const RESIDENT_PACK_SOURCE = src_f16.residentGemm(MOE_GEMM_I8_BN128_PACK_SOURCE, false);
pub const RESIDENT_TM_SOURCE = src_f16.residentGemm(MOE_GEMM_I8_BN128_TM_SOURCE, true);

pub const pack_name = "sushi_exl3_moe_i8_bn128";
pub const tm_name = "sushi_exl3_moe_i8_bn128_tm";
var slots: [2]kernel_src.KernelSlots = @splat(kernel_src.no_kernels);

pub fn kernel(dec: exl3.Decode, order: kernels.TileOrder) !mlx.mlx_fast_metal_kernel {
    const pm = order == .tile_major;
    const ins = [_][*:0]const u8{ "x", "xs", "trellis", "eids", "wstarts", "wnlive" };
    return kernel_src.codebookKernelWith(&slots[@intFromBool(pm)], dec, if (pm) tm_name else pack_name, &ins, &.{"y"}, if (pm) RESIDENT_TM_SOURCE else RESIDENT_PACK_SOURCE, src_f16.GEMM_NAX_INCLUDES ++ src_f16.GEMM_NAX_FRAGS);
}
