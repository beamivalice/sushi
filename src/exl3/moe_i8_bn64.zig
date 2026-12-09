//! Routed-MoE INT8 NAX GEMM at `BM=64, BN=64`: the pair-major (`tile_major`) `int8 x int8 -> int32` window GEMM of
//! `kernels_source_i8.GEMM_NAX_I8_TM_SOURCE` with each threadgroup owning two 32-column pairs. Four simdgroups decode
//! the 32 tiles of a 128-wide K block together (two each per K step) into one threadgroup buffer; every simdgroup then
//! runs its 16 rows over all 64 columns, so a row's activation fragments and dequant scales are read once per 64
//! columns and the K-block barrier is paid once per 64.
const std = @import("std");
const mlx = @import("mlx_host").mlx;
const host_side = @import("host_side.zig");
const exl3 = @import("expert_exl3.zig");
const kernels = @import("expert_exl3_kernels.zig");
const kernel_src = @import("kernel_source.zig");
const src_f16 = @import("kernels_source_f16.zig");
const rg_kernels = @import("rate_groups_kernels.zig");

/// Output columns one threadgroup owns.
pub const BN: c_int = 64;

/// `MOE_GEMM_I8_BN64_SOURCE` over a bank that is a tile slice (`IT_STRIDE`, `OT_STRIDE`, `IT_LO`, `OT_LO`), as the resident NAX GEMMs read one.
pub const RESIDENT_SOURCE: [:0]const u8 = src_f16.residentGemm(rg_kernels.MOE_GEMM_I8_BN64_SOURCE, true);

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

var kernel_slots: kernel_src.KernelSlots = kernel_src.no_kernels;

pub const kernel_name = "sushi_exl3_resident_gemm_i8_pm_bn64";

/// Whether the BN=64 kernel can run this GEMM: NAX active, a whole number of 64-column threadgroups over a tile-major bank.
pub fn serves(tiles: kernels.TileView, order: kernels.TileOrder) bool {
    return kernels.gemmNaxOn() and order == .tile_major and @rem(tiles.ot * 16, BN) == 0 and @rem(tiles.ot_lo, 4) == 0;
}

/// One GEMM of `x` (int8 rows with their per-128 scales) against the expert trellises named by `eids`, over the window
/// table `tab`, written over `into` where one is given. `tiles` is the slice of the bank's tile grid the GEMM reads.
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
    const scope = host_side.enter(s);
    defer scope.end();
    const ts = mlx.getShape(trellis);
    const sh = mlx.getShape(x);
    const ss = mlx.getShape(xs);
    if (ts.len != 4 or sh.len != 2 or ss.len != 2 or !tiles.fits(ts[1], ts[2]) or sh[1] != tiles.it * 16 or sh[0] <= 0 or
        @rem(tiles.it, 8) != 0 or mlx.mlx_array_dtype(trellis) != .uint16 or mlx.mlx_array_dtype(x) != .int8 or mlx.mlx_array_dtype(xs) != .float32 or
        ss[0] != sh[0] or ss[1] != @divExact(tiles.it, 8) or !kernels.gemmNaxOn() or tab.nwin <= 0 or win <= 0 or
        win > kernels.GEMM_I8_WINDOW_MAX_ROWS or !serves(tiles, .tile_major)) return error.BadExl3Shape;
    const dec = kernels.activeDecode();
    const rate = try kernels.packedRate(ts[3]);
    const ws = exl3.int8WeightScale(dec, rate) orelse return error.BadExl3Shape;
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
    const col_tgs = @divExact(out_dim, BN);
    const gx = std.math.mul(c_int, if (yx) tab.nwin else col_tgs, 128) catch return error.BadExl3Shape;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, if (yx) col_tgs else tab.nwin, 1));
    const ins = [_][*:0]const u8{ "x", "xs", "trellis", "eids", "wstarts", "wnlive" };
    const k = try kernel_src.codebookKernelWith(&kernel_slots, dec, kernel_name, &ins, &.{"y"}, RESIDENT_SOURCE, src_f16.GEMM_NAX_INCLUDES ++ src_f16.GEMM_NAX_FRAGS);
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
