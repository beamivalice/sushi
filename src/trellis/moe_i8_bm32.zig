//! Register-direct `BM=32, BN=64` (`32x16x32`, 4 SGs, 0 B TG, 0 barriers, 0 B spill) routed INT8 MoE NAX GEMM.
//! Serves mid-M expert runs (`M_expert in [17..64]`) across both `.pack` and `.tile_major` (`pair_major`) layouts
//! and resident tile slices (`IT_STRIDE`, `OT_STRIDE`, `IT_LO`, `OT_LO`).
const std = @import("std");
const mlx = @import("tensor_host").tensor;
const host_side = @import("host_side.zig");
const exl3 = @import("expert_trellis.zig");
const kernels = @import("expert_trellis_kernels.zig");
const kernel_src = @import("kernel_source.zig");
const src_f16 = @import("kernels_source_f16.zig");

/// Output columns one threadgroup owns (4 simdgroups x 16 columns).
pub const BN: c_int = 64;

/// Test seam: force `BM=32, BN=64` on or off (`null` = follow policy).
pub var force: ?bool = null;

/// Test telemetry counter for `BM=32, BN=64` dispatches.
pub var calls: u64 = 0;

/// Whether `BM=32, BN=64` serves `tiles` in `order`: NAX active, whole 64-column threadgroups,
/// and even `ot_lo` for pair-major tile views.
pub fn serves(tiles: kernels.TileView, order: kernels.TileOrder) bool {
    return tiles.ot > 0 and @rem(tiles.ot, BN / 16) == 0 and
        (order == .pack or @rem(tiles.ot_lo, 2) == 0) and kernels.gemmNaxOn();
}

pub fn grid(out_dim: c_int, nwin: c_int, yx: bool) ![2]c_int {
    if (out_dim <= 0 or @rem(out_dim, BN) != 0 or nwin <= 0) return error.BadTrellisShape;
    const cols = @divExact(out_dim, BN);
    const gx = std.math.mul(c_int, if (yx) nwin else cols, 128) catch return error.BadTrellisShape;
    return .{ gx, if (yx) cols else nwin };
}

// Keep the stride expressions in residentGemm's canonical spelling for both physical orders.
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
pub const RESIDENT_PACK_SOURCE = src_f16.residentGemm(MOE_GEMM_I8_BM32_PACK_SOURCE, false);
pub const RESIDENT_TM_SOURCE = src_f16.residentGemm(MOE_GEMM_I8_BM32_TM_SOURCE, true);

pub const pack_name = "sushi_trellis_moe_i8_bm32";
pub const tm_name = "sushi_trellis_moe_i8_bm32_tm";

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
var slots: [2]kernel_src.KernelSlots = @splat(kernel_src.no_kernels);

pub fn kernel(dec: exl3.Decode, order: kernels.TileOrder) !mlx.mlx_fast_metal_kernel {
    const pm = order == .tile_major;
    const ins = [_][*:0]const u8{ "x", "xs", "trellis", "eids", "wstarts", "wnlive" };
    return kernel_src.codebookKernelWith(&slots[@intFromBool(pm)], dec, if (pm) tm_name else pack_name, &ins, &.{"y"}, if (pm) RESIDENT_TM_SOURCE else RESIDENT_PACK_SOURCE, src_f16.GEMM_NAX_INCLUDES ++ src_f16.GEMM_NAX_FRAGS);
}

pub fn gemmSorted(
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
) !mlx.mlx_array {
    return gemmSortedFor(s, x, xs, trellis, eids, win, tab, order, tiles, into, kernels.activeDecode());
}

pub fn gemmSortedFor(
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
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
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
