//! Register-direct `BM=32, BN=64` (`32x16x32`, 4 SGs, 0 B TG, 0 barriers, 0 B spill) routed INT8 MoE NAX GEMM.
//! Serves mid-M expert runs (`M_expert in [17..64]`) across both `.pack` and `.tile_major` (`pair_major`) layouts
//! and resident tile slices (`IT_STRIDE`, `OT_STRIDE`, `IT_LO`, `OT_LO`).
const std = @import("std");
const mlx = @import("tensor_host").tensor;
const host_side = @import("host_side.zig");
const sources = @import("sushi_trellis_sources");
const exl3 = sources.format;
const kernels = @import("expert_trellis_kernels.zig");
const kernel_src = @import("kernel_source.zig");
const src_f16 = sources.kernels_source_f16;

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

pub const MOE_GEMM_I8_BM32_PACK_SOURCE = sources.moe_i8.MOE_GEMM_I8_BM32_PACK_SOURCE;
pub const MOE_GEMM_I8_BM32_TM_SOURCE = sources.moe_i8.MOE_GEMM_I8_BM32_TM_SOURCE;
pub const RESIDENT_PACK_SOURCE = sources.moe_i8.BM32_RESIDENT_PACK_SOURCE;
pub const RESIDENT_TM_SOURCE = sources.moe_i8.BM32_RESIDENT_TM_SOURCE;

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
    if (@import("build_options").test_seams) {
        calls += 1;
        if (order == .pack and into != null) kernels.pack_i8_into_windows += @intCast(tab.nwin);
    }
    kernels.noteNaxI8Dispatch(rate.n);
    return out;
}
