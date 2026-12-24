//! Routed-MoE INT8 NAX GEMM at `BM=64, BN=64` with `8` simdgroups (`256` threads = `4M x 2N`):
//! Each SG owns only `16x32` (`16` accumulators + `16` `cT` regs -> <= 95 GPRs, 0 B spill),
//! while all 8 SGs collaboratively decode all 32 trellis tiles of a `K=128` block (4 tiles/SG)
//! into a 16 KiB zero-bank-conflict double-buffered threadgroup buffer `bT_tg[2][4][2][4][2][32]`.
//! Serves high-M expert runs (`M_expert >= 65`) in both `.pack` and `.tile_major` (`pair_major`)
//! orders and resident tile slices (`IT_STRIDE`, `OT_STRIDE`, `IT_LO`, `OT_LO`).
const std = @import("std");
const mlx = @import("tensor_host").tensor;
const host_side = @import("host_side.zig");
const sources = @import("sushi_trellis_sources");
const exl3 = sources.format;
const kernels = @import("expert_trellis_kernels.zig");
const kernel_src = @import("kernel_source.zig");
const src_f16 = sources.kernels_source_f16;

/// Output columns one threadgroup owns (2 column halves x 32 columns).
pub const BN: c_int = 64;

/// Threads per threadgroup (8 simdgroups = 4M x 2N).
pub const THREADS: c_int = 256;

/// Test telemetry counter for `8-SG 64x64` dispatches.
pub var calls: u64 = 0;

pub const MOE_GEMM_I8_BN64_PACK_SOURCE = sources.moe_i8.MOE_GEMM_I8_BN64_PACK_SOURCE;
pub const MOE_GEMM_I8_BN64_TM_SOURCE = sources.moe_i8.MOE_GEMM_I8_BN64_TM_SOURCE;
pub const RESIDENT_PACK_SOURCE = sources.moe_i8.BN64_RESIDENT_PACK_SOURCE;
pub const RESIDENT_TM_SOURCE = sources.moe_i8.BN64_RESIDENT_TM_SOURCE;
/// Legacy alias for pair-major resident source.
pub const RESIDENT_SOURCE: [:0]const u8 = RESIDENT_TM_SOURCE;
/// 4-SG (`128` threads) pair-major `BM=64, BN=64` resident source, retained for wide 64-core M5 Ultra (`Class.d`).
pub const RESIDENT_4SG_SOURCE = sources.moe_i8.BN64_RESIDENT_4SG_SOURCE;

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
    if (@import("build_options").test_seams) {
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
    const eff_win = kernels.WindowTable.encodedWin(win, yx, tab.group_grid != null);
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
    const width = tab.group_grid orelse tab.nwin;
    const gx = std.math.mul(c_int, if (yx) width else col_tgs, 128) catch return error.BadTrellisShape;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, if (yx) col_tgs else width, 1));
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
