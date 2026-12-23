//! Sparse sorted INT8 MoE. Each simdgroup owns one column pair for every run in the window.
const std = @import("std");
const mlx = @import("tensor_host").tensor;
const sources = @import("sushi_trellis_sources");
const exl3 = sources.format;
const kernels = @import("expert_trellis_kernels.zig");
const kernel_src = @import("kernel_source.zig");
const src_f16 = sources.kernels_source_f16;

pub const BN: c_int = 128;
pub var moe_i8_bn128_force: ?bool = null;
pub var calls: u64 = 0;

pub fn preferFor(rows: c_int, experts: u32, topk: c_int, order: kernels.TileOrder) bool {
    if (rows <= 16 or rows > 64 or experts == 0 or topk <= 0) return false;
    if (@import("build_options").test_seams) if (moe_i8_bn128_force) |force| return force;
    const limit: i64 = if (order == .pack) 4 else 2;
    return @as(i64, rows) * topk <= limit * experts;
}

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

pub const MOE_GEMM_I8_BN128_PACK_SOURCE = sources.moe_i8.MOE_GEMM_I8_BN128_PACK_SOURCE;
pub const MOE_GEMM_I8_BN128_TM_SOURCE = sources.moe_i8.MOE_GEMM_I8_BN128_TM_SOURCE;
pub const RESIDENT_PACK_SOURCE = sources.moe_i8.BN128_RESIDENT_PACK_SOURCE;
pub const RESIDENT_TM_SOURCE = sources.moe_i8.BN128_RESIDENT_TM_SOURCE;

pub const pack_name = "sushi_trellis_moe_i8_bn128";
pub const tm_name = "sushi_trellis_moe_i8_bn128_tm";
var slots: [2]kernel_src.KernelSlots = @splat(kernel_src.no_kernels);

pub fn kernel(dec: exl3.Decode, order: kernels.TileOrder) !mlx.mlx_fast_metal_kernel {
    const pm = order == .tile_major;
    const ins = [_][*:0]const u8{ "x", "xs", "trellis", "eids", "wstarts", "wnlive" };
    return kernel_src.codebookKernelWith(&slots[@intFromBool(pm)], dec, if (pm) tm_name else pack_name, &ins, &.{"y"}, if (pm) RESIDENT_TM_SOURCE else RESIDENT_PACK_SOURCE, src_f16.GEMM_NAX_INCLUDES ++ src_f16.GEMM_NAX_FRAGS);
}
