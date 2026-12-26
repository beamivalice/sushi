//! EXL3 multi-row SIMD, SMAT, and NAX projection launchers, column slices, counted/pending/thru/dyn/RoPE paths.
const std = @import("std");
const types = @import("types.zig");
const device = @import("sushi_device");
const sources = @import("sushi_trellis_sources");
const policy = sources.policy;
const exl3 = sources.format;
const kernel_src = @import("kernel_source.zig");
const mlx = @import("tensor_host").tensor;
const host_side = @import("host_side.zig");
const kernels = @import("expert_trellis_kernels.zig");
const src_f16 = sources.kernels_source_f16;
const src = sources.project_rows_source;
const finish = @import("project_rows_finish.zig");
const row32_i8 = @import("project_rows_i8.zig");
const facade = @import("project_rows.zig");

const Mode = policy.RowsMode;
const RowsGeom = policy.RowsGeom;
const Pending = facade.Pending;
const RowsLaunch = facade.RowsLaunch;
const PROJECT_ROWS_MAX = policy.PROJECT_ROWS_MAX;
const ROWS_NAX_BF16_MAX = policy.ROWS_NAX_BF16_MAX;
const NAX_ROWS_MAX = policy.NAX_ROWS_MAX;
const geomRowsMax = facade.geomRowsMax;
const rowsMax = facade.rowsMax;
const rowsFolds = policy.rowsFolds;
const rowsChunk = policy.rowsChunk;
const rowsGeometry = facade.rowsGeometry;

const ROWS_HELPERS = src.ROWS_HELPERS;
const ROWS_SOURCE = src.ROWS_SOURCE;
const COLUMN_ADDRESS = src.COLUMN_ADDRESS;
const ROWS_SMAT_SOURCE = src.ROWS_SMAT_SOURCE;
const ROWS_NAX_SOURCE = src.ROWS_NAX_SOURCE;
const ROWS_NAX_ROPE_SOURCE = src.ROWS_NAX_ROPE_SOURCE;
const ROWS_NAX_DYN_SOURCE = src.ROWS_NAX_DYN_SOURCE;
const ROWS_SMAT_DYN_SOURCE = src.ROWS_SMAT_DYN_SOURCE;
const ROWS_ROPE_INS = src.ROWS_ROPE_INS;
const ROWS_INS = src.ROWS_INS;
const ROWS_NAX_FRAGS = src.ROWS_NAX_FRAGS;
const ROWS_SMAT_FRAGS = src.ROWS_SMAT_FRAGS;
const ROWS_PEND_INS = src.ROWS_PEND_INS;
const ROWS_PEND_SOURCE = src.ROWS_PEND_SOURCE;
const ROWS_SMAT_PEND_SOURCE = src.ROWS_SMAT_PEND_SOURCE;
const ROWS_NAX_PEND_SOURCE = src.ROWS_NAX_PEND_SOURCE;
const ROWS_THRU_SOURCE = src.ROWS_THRU_SOURCE;
const ROWS_SMAT_THRU_SOURCE = src.ROWS_SMAT_THRU_SOURCE;
const ROWS_NAX_THRU_SOURCE = src.ROWS_NAX_THRU_SOURCE;
const COUNTED_STORE = src.COUNTED_STORE;
const ROWS_THRU_COUNTED_SOURCE = src.ROWS_THRU_COUNTED_SOURCE;
const ROWS_SMAT_THRU_COUNTED_SOURCE = src.ROWS_SMAT_THRU_COUNTED_SOURCE;
const ROWS_NAX_THRU_COUNTED_SOURCE = src.ROWS_NAX_THRU_COUNTED_SOURCE;
const ROWS_THRU_COUNTED_RMS_SOURCE = src.ROWS_THRU_COUNTED_RMS_SOURCE;
const ROWS_SMAT_THRU_COUNTED_RMS_SOURCE = src.ROWS_SMAT_THRU_COUNTED_RMS_SOURCE;
const ROWS_NAX_THRU_COUNTED_RMS_SOURCE = src.ROWS_NAX_THRU_COUNTED_RMS_SOURCE;
const ROWS_THRU_COUNTED_PAIR_SOURCE = src.ROWS_THRU_COUNTED_PAIR_SOURCE;
const ROWS_SMAT_THRU_COUNTED_PAIR_SOURCE = src.ROWS_SMAT_THRU_COUNTED_PAIR_SOURCE;
const ROWS_NAX_THRU_COUNTED_PAIR_SOURCE = src.ROWS_NAX_THRU_COUNTED_PAIR_SOURCE;
const ROWS_COUNTED_OUTS = src.ROWS_COUNTED_OUTS;

const Norm = finish.Norm;
const normedFits = finish.normedFits;
const rowsFinishRms = finish.rowsFinishRms;
const Rope = finish.Rope;
const KvRing = finish.KvRing;
const NormedRingOut = finish.NormedRingOut;
const NormedRingPlan = finish.NormedRingPlan;
const fitNormedRing = finish.fitNormedRing;
const ropeDimsFit = finish.ropeDimsFit;
const rowsFinishRope = finish.rowsFinishRope;
const Fitted = finish.Fitted;
const rowsFinishExpand = finish.rowsFinishExpand;
const buildFinishCfg = finish.buildFinishCfg;
const rowsFinish = finish.rowsFinish;

const projectColumnsI8Serves = row32_i8.projectColumnsI8Serves;
const projectRowsI8PreparedView = row32_i8.projectRowsI8PreparedView;
const projectRowsI8As = row32_i8.projectRowsI8As;
const projectRowsSegmentedI8Outs = row32_i8.projectRowsSegmentedI8Outs;
const getRow32Slots = row32_i8.getRow32Slots;

pub const RowsKey = struct { in_dim: c_int, out_dim: c_int, rows: c_int, groups: c_int, n: u32, in_dt: mlx.mlx_dtype = .bfloat16, out_dt: mlx.mlx_dtype, bounds: [3]c_int, geom: RowsGeom, pend: Pending = .{}, thru: bool = false, ot_stride: c_int = 0, ot_lo: c_int = 0 };

/// DeepSeek's trunk alone holds a dozen shapes at each of a decode and a verify width, so a smaller cache thrashes.
var rows_cfgs: kernel_src.CfgCache(RowsKey, 64) = .{};
var rows_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var rows_smat_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var rows_nax_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var rows_pend_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var rows_smat_pend_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var rows_nax_pend_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var rows_smat_dyn_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var rows_nax_dyn_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var rows_dyn_cfgs: kernel_src.CfgCache(RowsKey, 64) = .{};
var rows_thru_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var rows_smat_thru_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var rows_nax_thru_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
const RowsNaxRopeKey = struct { base: RowsKey, hd: c_int, rd: c_int };
var rows_nax_rope_cfgs: kernel_src.CfgCache(RowsNaxRopeKey, 128) = .{};
var rows_nax_rope_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var column_kernel_slots: [2]kernel_src.KernelSlots = @splat(kernel_src.no_kernels);
var column_rope_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

pub fn columnVariant(comptime nax: bool) struct { slots: *kernel_src.KernelSlots, name: [:0]const u8 } {
    const name = "sushi_trellis_rows" ++ (if (nax) "_nax" else "") ++ "_columns";
    return .{ .slots = &column_kernel_slots[@intFromBool(nax)], .name = name };
}

fn columnKernel(dec: exl3.Decode, comptime nax: bool) !mlx.mlx_fast_metal_kernel {
    const body = if (nax) ROWS_NAX_SOURCE else ROWS_SOURCE;
    const variant = columnVariant(nax);
    return kernel_src.codebookKernelWith(variant.slots, dec, variant.name, &ROWS_INS, &.{"y"}, src_f16.metalReplaceFound(body, "constexpr uint OT = uint(ODIM) / TILE;", COLUMN_ADDRESS), if (nax) ROWS_NAX_FRAGS else ROWS_HELPERS);
}

fn columnRopeKernel(dec: exl3.Decode) !mlx.mlx_fast_metal_kernel {
    return kernel_src.codebookKernelWith(&column_rope_kernel, dec, "sushi_trellis_rows_nax_rope_columns", &ROWS_ROPE_INS, &.{"y"}, src_f16.metalReplaceFound(ROWS_NAX_ROPE_SOURCE, "constexpr uint OT = uint(ODIM) / TILE;", COLUMN_ADDRESS), ROWS_NAX_FRAGS);
}

pub fn columnRowsGeometry(in_dim: c_int, out_dim: c_int, rows: c_int, n: c_int, mode: Mode) RowsGeom {
    return policy.rowsGeometry(in_dim, out_dim, rows, 1, n, mode, device.current(), facade.naxForcePtr().*, facade.naxGeomForcePtr().*, .{ .gemm_nax_failed = kernels.gemmNaxFailedPtr().*, .smat_force = false });
}

pub fn projectColumns(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, tiles: kernels.TileView, mode: Mode) !mlx.mlx_array {
    return projectColumnsFor(s, x, trellis, suh, svh, tiles, mode, kernels.activeDecode());
}

pub fn projectColumnsFor(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, tiles: kernels.TileView, mode: Mode, dec: exl3.Decode) !mlx.mlx_array {
    const ts = mlx.getShape(trellis);
    const sh = mlx.getShape(x);
    if (ts.len != 4 or sh.len != 2 or ts[0] != 1 or !tiles.fits(ts[1], ts[2]) or tiles.it_lo != 0 or tiles.it != ts[1] or
        sh[1] != tiles.it * 16 or @rem(sh[1], 128) != 0 or @rem(tiles.ot, 8) != 0 or
        mlx.mlx_array_dtype(trellis) != .uint16 or
        mlx.mlx_array_size(svh) != @as(usize, @intCast(tiles.ot)) * 16) return error.BadTrellisShape;
    switch (mlx.mlx_array_dtype(x)) {
        .float16, .bfloat16, .float32 => {},
        else => return error.BadTrellisShape,
    }
    if (sh[0] <= 0 or sh[0] > rowsMax(mode)) return error.BadTrellisShape;
    if (mode.thru_bf16) {
        var inner_mode = mode;
        inner_mode.thru_bf16 = false;
        inner_mode.i8_row32 = false;
        inner_mode.out_f32 = false;
        var xb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xb);
        try mlx.check(mlx.mlx_astype(&xb, x, .bfloat16, s));
        const y = try projectColumnsFor(s, xb, trellis, suh, svh, tiles, inner_mode, dec);
        defer _ = mlx.mlx_array_free(y);
        var y_f32 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y_f32);
        try mlx.check(mlx.mlx_astype(&y_f32, y, .float32, s));
        return y_f32;
    }
    const out = tiles.ot * 16;
    if (sh[0] > ROWS_NAX_BF16_MAX) {
        const prev_dec = kernels.activeDecode();
        kernels.setDecodeParams(dec); // legacy sibling project_rows_i8 boundary
        defer kernels.setDecodeParams(prev_dec);
        if (projectColumnsI8Serves(x, trellis, suh, svh, tiles, mode)) {
            const slots = try getRow32Slots(s, 1, sh[0]);
            defer if (slots.owned) {
                _ = mlx.mlx_array_free(slots.arr);
            };
            var prepared = try kernels.prepareIndexedI8(s, x, suh, slots.arr);
            defer prepared.deinit();
            const out_dt: mlx.mlx_dtype = if (mode.out_f32) .float32 else mlx.mlx_array_dtype(x);
            return projectRowsI8PreparedView(s, prepared, trellis, svh, out_dt, null, tiles);
        }
    }
    const g = columnRowsGeometry(sh[1], out, sh[0], ts[3], mode);
    const cap = geomRowsMax(g);
    if (sh[0] > cap) return projectRowsChunked(s, x, trellis, suh, svh, 1, sh[0], sh[1], out, ts[3], cap, mode, tiles, dec);
    return launchColumns(s, x, trellis, suh, svh, tiles, mode, g, dec);
}

fn launchColumns(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, tiles: kernels.TileView, mode: Mode, g: RowsGeom, dec: exl3.Decode) !mlx.mlx_array {
    const ts = mlx.getShape(trellis);
    const sh = mlx.getShape(x);
    const out = tiles.ot * 16;
    const x_dt = mlx.mlx_array_dtype(x);
    const out_dt: mlx.mlx_dtype = if (mode.out_f32) .float32 else x_dt;
    std.debug.assert(!g.smat);
    const l: RowsLaunch = .{
        .in_dim = sh[1],
        .out_dim = out,
        .rows = sh[0],
        .groups = 1,
        .n = (try kernels.packedRate(ts[3])).n,
        .out_dt = out_dt,
        .in_dt = if (out_dt == x_dt) null else x_dt,
        .ot_stride = ts[2],
        .ot_lo = tiles.ot_lo,
    };
    const eff = dec.effectiveForRate(.{ .n = l.n });
    const kernel = if (g.nax) try columnKernel(eff, true) else try columnKernel(eff, false);
    return launchRowsFor(s, x, trellis, suh, svh, l, g, kernel, null, null, dec);
}

/// The k walk of a chunk: each k-tile's weights decode once, into registers, and every row multiplies them. A row
/// The rows a dynamic-rows launch of `rows` compiles at: eight or the 16-row BF16 NAX cap, so a small total keeps a wide chunk.
pub fn dynCap(rows: c_int) c_int {
    return if (rows <= 8) 8 else ROWS_NAX_BF16_MAX;
}

/// The geometry a dynamic-rows launch compiles at: `g`'s, staged at its cap's chunk.
pub fn dynGeom(l: RowsLaunch, g: RowsGeom) RowsGeom {
    var d = g;
    d.chunk = rowsChunk(l.in_dim, dynCap(l.rows), g.nsplit);
    return d;
}

/// A witnessed dynamic-rows launch plan (`launchRowsDyn`); only `fitDynRows` constructs one.
pub const DynRowsPlan = struct {
    l: RowsLaunch,
    d: RowsGeom,
    bounds: [3]c_int,
    cap: c_int,
    dec: exl3.Decode,
};

/// Validates `l`, `g`, `bounds`, and `dec` for `launchRowsDyn`, returning a witnessed `DynRowsPlan`
/// or null if `sushi_trellis_rows_{nax,smat}_dyn` cannot serve them.
pub fn fitDynRows(l: RowsLaunch, g: RowsGeom, bounds: [3]c_int, dec: exl3.Decode) ?DynRowsPlan {
    if (l.thru or l.ot_stride != 0 or dec.codebook == .pair1) return null;
    if (l.groups < 1 or l.rows < 1 or l.rows > ROWS_NAX_BF16_MAX) return null;
    if (l.out_dim <= 0 or @rem(l.out_dim, 128) != 0) return null;
    if (g.nsplit <= 0 or l.in_dim <= 0 or @rem(l.in_dim, g.nsplit * 128) != 0) return null;
    const unsegmented = std.mem.eql(c_int, &bounds, &@as([3]c_int, @splat(l.out_dim)));
    if (!unsegmented) {
        if (l.groups != 1) return null;
        _ = parseSegBounds(l.out_dim, bounds) catch return null;
    }
    const fold = rowsFolds(g);
    if (l.xDt() == .float32 or (fold and l.out_dt == .float32)) return null;
    const arm_ok = if (g.nax)
        g.tgrp == 4 and g.unr == 2 and (g.kph == 1 or g.kph == 2 or g.kph == 4)
    else if (g.smat)
        g.tgrp == 4 and g.kph == 1
    else
        false;
    if (!arm_ok) return null;
    const cap = dynCap(l.rows);
    const d = dynGeom(l, g);
    if (d.chunk <= 0 or @rem(d.chunk, 32) != 0 or @as(i64, cap) * @as(i64, d.chunk) > policy.ROWS_TG_BYTES / 2) return null;
    return .{
        .l = l,
        .d = d,
        .bounds = bounds,
        .cap = cap,
        .dec = dec.effectiveForRate(.{ .n = l.n }),
    };
}

/// Whether `launchRowsDyn` serves `l` under `g` on codebook `cb` (`sushi_trellis_rows_{nax,smat}_dyn_scalar`).
pub fn dynRowsFits(l: RowsLaunch, g: RowsGeom, cb: exl3.Codebook) bool {
    return fitDynRows(l, g, @splat(l.out_dim), .{ .codebook = cb }) != null;
}

fn launchRowsDyn(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, plan: DynRowsPlan) !mlx.mlx_array {
    const l = plan.l;
    const d = plan.d;
    const bounds = plan.bounds;
    const key = RowsKey{ .in_dim = l.in_dim, .out_dim = l.out_dim, .rows = l.rows, .groups = l.groups, .n = l.n, .in_dt = l.xDt(), .out_dt = l.out_dt, .bounds = bounds, .geom = d };
    const cfg = rows_dyn_cfgs.get(key) orelse blk: {
        const c = try buildRowsCfg(l, d, bounds, .{}, plan.cap, false);
        rows_dyn_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = if (d.nax)
        try kernel_src.codebookKernelWith(&rows_nax_dyn_kernel, plan.dec, "sushi_trellis_rows_nax_dyn", &ROWS_INS, &.{"y"}, ROWS_NAX_DYN_SOURCE, ROWS_NAX_FRAGS)
    else
        try kernel_src.codebookKernelWith(&rows_smat_dyn_kernel, plan.dec, "sushi_trellis_rows_smat_dyn", &ROWS_INS, &.{"y"}, ROWS_SMAT_DYN_SOURCE, ROWS_SMAT_FRAGS);
    const ov = try kernels.applyOuts(s, kernel, &.{ x, trellis, suh, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    if (rowsFolds(d)) {
        const whole = y;
        y = mlx.mlx_array_new();
        return whole;
    }

    return finish.rowsFinishDyn(s, y, svh, l, d.nsplit, bounds, plan.cap);
}

/// `rowsKernel` for a launch whose input is another launch's partials (`Pending`).
pub fn rowsPendKernel(g: RowsGeom) !mlx.mlx_fast_metal_kernel {
    return rowsPendKernelFor(g, kernels.activeDecode());
}

pub fn rowsPendKernelFor(g: RowsGeom, dec: exl3.Decode) !mlx.mlx_fast_metal_kernel {
    if (g.nax) return kernel_src.codebookKernelWith(&rows_nax_pend_kernel, dec, "sushi_trellis_rows_nax_pend", &ROWS_PEND_INS, &.{"y"}, ROWS_NAX_PEND_SOURCE, ROWS_NAX_FRAGS);
    if (g.smat) return kernel_src.codebookKernelWith(&rows_smat_pend_kernel, dec, "sushi_trellis_rows_smat_pend", &ROWS_PEND_INS, &.{"y"}, ROWS_SMAT_PEND_SOURCE, ROWS_SMAT_FRAGS);
    return kernel_src.codebookKernelWith(&rows_pend_kernel, dec, "sushi_trellis_rows_pend", &ROWS_PEND_INS, &.{"y"}, ROWS_PEND_SOURCE, ROWS_HELPERS);
}

/// `rowsKernel` for a launch through bf16 (`Mode.thru_bf16`): f32 rows rounded where they are read. A folding launch
/// stores its outputs as OutT, bf16, into its f32 rows.
pub fn rowsThruKernel(g: RowsGeom) !mlx.mlx_fast_metal_kernel {
    return rowsThruKernelFor(g, kernels.activeDecode());
}

pub fn rowsThruKernelFor(g: RowsGeom, dec: exl3.Decode) !mlx.mlx_fast_metal_kernel {
    if (g.nax) return kernel_src.codebookKernelWith(&rows_nax_thru_kernel, dec, "sushi_trellis_rows_nax_thru", &ROWS_INS, &.{"y"}, ROWS_NAX_THRU_SOURCE, ROWS_NAX_FRAGS);
    if (g.smat) return kernel_src.codebookKernelWith(&rows_smat_thru_kernel, dec, "sushi_trellis_rows_smat_thru", &ROWS_INS, &.{"y"}, ROWS_SMAT_THRU_SOURCE, ROWS_SMAT_FRAGS);
    return kernel_src.codebookKernelWith(&rows_thru_kernel, dec, "sushi_trellis_rows_thru", &ROWS_INS, &.{"y"}, ROWS_THRU_SOURCE, ROWS_HELPERS);
}

/// A counted launch's kernels: [SIMD, SMAT, NAX] of the one-bank, the normed and the pair's.
var rows_counted_kernels: [3][3]kernel_src.KernelSlots = @splat(@splat(kernel_src.no_kernels));

/// The most rows a trunk launch finishes its own partials for (`trunk`): a block's last threadgroup finishes every row
/// alone, a tail that past three rows outweighs the finish launch it saves.
pub const COUNTED_ROWS_MAX: c_int = 3;

/// `COUNTED_ROWS_MAX` for a launch leaving `c`: a normed launch's last block norms every row of the output alone, a
/// tail that past one row outweighs the finish it saves.
pub fn countedRowsMax(c: Counted) c_int {
    return if (c == .normed) 1 else COUNTED_ROWS_MAX;
}

/// What a counted launch's finisher leaves (`launchRowsCounted`).
pub const Counted = types.Counted;

/// Maximum rows served by direct-BF16 counted kernels (`X = .bfloat16`, `ROW_CAP = 4` in `sushi.metallib`).
pub const COUNTED_BF16_ROWS_MAX: c_int = types.COUNTED_BF16_ROWS_MAX;

pub const CountedKind = types.CountedKind;
const CountedKey = struct { rows: RowsKey, kind: CountedKind };

var rows_counted_cfgs: kernel_src.CfgCache(CountedKey, 128) = .{};

/// Pure geometry, dtype, arm, and codebook contract matching `sushi.metallib`'s precompiled counted kernels
/// (excludes stream counter-page capacity and `Norm` array checks, which `countedFits` enforces on top).
pub fn countedKernelFits(l: RowsLaunch, g: RowsGeom, kind: CountedKind, cb: exl3.Codebook) bool {
    if (l.rows < 1 or l.rows > PROJECT_ROWS_MAX) return false;
    if (cb == .pair1 or l.groups < 1 or rowsFolds(g) or l.out_dim <= 0 or @rem(l.out_dim, 128) != 0) return false;
    if (g.nsplit <= 0 or l.in_dim <= 0 or @rem(l.in_dim, g.nsplit * 128) != 0) return false;
    if (g.chunk < 128 or @rem(g.chunk, 128) != 0 or @as(i64, l.rows) * @as(i64, g.chunk) > policy.ROWS_TG_BYTES / 2) return false;
    if (g.nax) {
        if (g.tgrp != 4 or g.unr != 2 or (g.kph != 1 and g.kph != 2 and g.kph != 4)) return false;
    } else if (g.smat) {
        if (g.tgrp != 4 or g.kph != 1) return false;
    } else {
        const k4_ok = g.kph == 4 and ((g.tgrp == 1 and l.rows == 1) or g.tgrp == 2);
        const k2_ok = g.kph == 2 and g.tgrp == 4;
        if (!k4_ok and !k2_ok) return false;
    }
    const thru_ok = l.thru and l.xDt() == .float32 and !g.smat and kind != .f32_out;
    const direct_bf16_ok = !l.thru and l.xDt() == .bfloat16 and l.rows <= COUNTED_BF16_ROWS_MAX and
        ((kind == .stored and l.out_dt == .bfloat16) or (kind == .f32_out and l.out_dt == .float32));
    if (!thru_ok and !direct_bf16_ok) return false;
    // Banks (`groups > 1`, grid z) finish into their own `[rows, out]` rows and counters: direct BF16 only.
    if (l.groups != 1 and !direct_bf16_ok) return false;
    if (kind == .normed and l.out_dim > 4096) return false;
    return true;
}

/// A witnessed counted launch plan (`launchRowsCountedPlanned`); only `fitCounted` constructs one.
pub const CountedPlan = struct {
    l: RowsLaunch,
    g: RowsGeom,
    bounds: [3]c_int,
    counted: Counted,
    dec: exl3.Decode,
};

/// A witnessed fused gate+up counted pair launch plan (`launchRowsPairPlanned`); only `fitCountedPair` constructs one.
pub const CountedPairPlan = struct {
    l: RowsLaunch,
    g: RowsGeom,
    dec: exl3.Decode,
};

/// Validates `l`, `g`, `bounds`, `c`, `dec`, and stream `s`'s counter-page capacity,
/// returning a witnessed `CountedPlan` or null if a counted launch cannot serve them.
pub fn fitCounted(s: mlx.mlx_stream, l: RowsLaunch, g: RowsGeom, bounds: [3]c_int, c: Counted, dec: exl3.Decode) ?CountedPlan {
    const kind: CountedKind = switch (c) {
        .thru => .thru,
        .stored => .stored,
        .f32_out => .f32_out,
        .normed => .normed,
    };
    if (!countedKernelFits(l, g, kind, dec.codebook)) return null;
    const unsegmented = std.mem.eql(c_int, &bounds, &@as([3]c_int, @splat(l.out_dim)));
    if ((c == .normed or l.groups != 1) and !unsegmented) return null;
    if (!unsegmented) _ = parseSegBounds(l.out_dim, bounds) catch return null;
    const blocks = @as(usize, @intCast(l.groups)) * @as(usize, @intCast(@divFloor(l.out_dim, 128))) + @intFromBool(c == .normed);
    if (host_side.counters(s) < blocks) return null;
    switch (c) {
        .normed => |n| if (!normedFits(l, g, bounds, n)) return null,
        else => {},
    }
    return .{
        .l = l,
        .g = g,
        .bounds = bounds,
        .counted = c,
        .dec = dec.effectiveForRate(.{ .n = l.n }),
    };
}

/// Validates a fused gate+up counted pair launch (`launchRowsPairPlanned`), returning a witnessed `CountedPairPlan`
/// or null if the pair cannot be served.
pub fn fitCountedPair(s: mlx.mlx_stream, l: RowsLaunch, g: RowsGeom, dec: exl3.Decode) ?CountedPairPlan {
    const base = fitCounted(s, l, g, @splat(l.out_dim), .thru, dec) orelse return null;
    var lp = base.l;
    lp.groups = 2;
    return .{
        .l = lp,
        .g = base.g,
        .dec = base.dec,
    };
}

/// Whether `launchRowsCounted` serves `l` under `g` on stream `s` leaving `c` under explicit `dec`.
pub fn countedFitsFor(s: mlx.mlx_stream, l: RowsLaunch, g: RowsGeom, c: Counted, dec: exl3.Decode) bool {
    return fitCounted(s, l, g, @splat(l.out_dim), c, dec) != null;
}

/// Whether `launchRowsCounted` serves `l` under `g` on stream `s` leaving `c`: a one-bank through launch
/// (or a direct BF16 `.stored` / `.f32_out` launch of one or more banks) that leaves partials, on a stream whose counter
/// page holds a counter for each bank's 128-wide output block (and, normed, one more).
pub fn countedFits(s: mlx.mlx_stream, l: RowsLaunch, g: RowsGeom, c: Counted) bool {
    return countedFitsFor(s, l, g, c, kernels.activeDecode());
}

pub fn pairFitsFor(s: mlx.mlx_stream, l: RowsLaunch, g: RowsGeom, dec: exl3.Decode) bool {
    return fitCountedPair(s, l, g, dec) != null;
}

/// Whether `launchRowsPair` serves a gate and up pair of one shape `l` (one bank's launch) under `g` on stream `s`:
/// as `countedFits` serves one bank's.
pub fn pairFits(s: mlx.mlx_stream, l: RowsLaunch, g: RowsGeom) bool {
    return pairFitsFor(s, l, g, kernels.activeDecode());
}

fn buildCountedCfg(key: CountedKey, l: RowsLaunch, g: RowsGeom, fin_dt: mlx.mlx_dtype) !mlx.mlx_fast_metal_kernel_config {
    const c = try buildRowsCfg(l, g, key.rows.bounds, .{}, null, true);
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    // A pair's two banks finish into one `[rows, out]`; every other bank finishes its own rows.
    const fin_rows = if (key.kind == .pair) l.rows else l.groups * l.rows;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ fin_rows, l.out_dim }, 2, fin_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{host_side.counter_page_words}, 1, .uint32));
    return c;
}

fn countedCfg(key: CountedKey, l: RowsLaunch, g: RowsGeom, fin_dt: mlx.mlx_dtype) !mlx.mlx_fast_metal_kernel_config {
    if (rows_counted_cfgs.get(key)) |c| return c;
    const c = try buildCountedCfg(key, l, g, fin_dt);
    rows_counted_cfgs.put(key, c);
    return c;
}

/// Process-lifetime pinned counted configs for one-bank BF16 decode launches (`Geo.Row`), never evicted.
pub const PinnedCounted = types.PinnedCounted;

var pinned_counted: std.ArrayList(struct { key: CountedKey, cfg: mlx.mlx_fast_metal_kernel_config }) = .empty;

/// Diagnostic counter incremented whenever `tryPinnedCountedBf16` dispatches through a pre-pinned config.
pub var pinned_counted_hits: usize = 0;

fn pinOneCountedCfg(key: CountedKey, l: RowsLaunch, g: RowsGeom, fin_dt: mlx.mlx_dtype) !mlx.mlx_fast_metal_kernel_config {
    for (pinned_counted.items) |p| if (std.meta.eql(p.key, key)) return p.cfg;
    const c = try buildCountedCfg(key, l, g, fin_dt);
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try pinned_counted.append(std.heap.page_allocator, .{ .key = key, .cfg = c });
    return c;
}

/// Pre-pins the counted `.stored` (bf16) and `.f32_out` (f32) configs for a one-bank BF16 launch at `Geo.init` time
/// so `linearGeo` / `linearSharedGeo` bypass `countedFits` and `rows_counted_cfgs` on decode rows `1..COUNTED_ROWS_MAX`.
pub fn pinCountedCfg(l_bf16: RowsLaunch, g: RowsGeom, seg_bounds: ?[3]c_int) !PinnedCounted {
    if (l_bf16.groups != 1 or l_bf16.rows < 1 or l_bf16.rows > COUNTED_ROWS_MAX) return .{};
    const bounds: [3]c_int = seg_bounds orelse @splat(l_bf16.out_dim);
    var res: PinnedCounted = .{};
    // Probe with a non-`.pair1` codebook; `tryPinnedCountedBf16` checks `dec.codebook != .pair1` at launch time.
    if (countedKernelFits(l_bf16, g, .stored, .mul1)) {
        const rk = RowsKey{ .in_dim = l_bf16.in_dim, .out_dim = l_bf16.out_dim, .rows = l_bf16.rows, .groups = 1, .n = l_bf16.n, .in_dt = .bfloat16, .out_dt = .bfloat16, .bounds = bounds, .geom = g, .thru = false };
        res.stored_cfg = try pinOneCountedCfg(.{ .rows = rk, .kind = .stored }, l_bf16, g, .bfloat16);
        res.blocks = @intCast(@divFloor(l_bf16.out_dim, 128));
    }
    var l_f32 = l_bf16;
    l_f32.in_dt = .bfloat16;
    l_f32.out_dt = .float32;
    if (countedKernelFits(l_f32, g, .f32_out, .mul1)) {
        const rk = RowsKey{ .in_dim = l_f32.in_dim, .out_dim = l_f32.out_dim, .rows = l_f32.rows, .groups = 1, .n = l_f32.n, .in_dt = .bfloat16, .out_dt = .float32, .bounds = bounds, .geom = g, .thru = false };
        res.f32_cfg = try pinOneCountedCfg(.{ .rows = rk, .kind = .f32_out }, l_f32, g, .float32);
        res.blocks = @intCast(@divFloor(l_f32.out_dim, 128));
    }
    return res;
}

fn countedBaseKernel(g: RowsGeom, dec: exl3.Decode) !mlx.mlx_fast_metal_kernel {
    const arm = countedArm(g);
    if (g.nax)
        return kernel_src.codebookKernelWith(&rows_counted_kernels[0][arm], dec, "sushi_trellis_rows_nax_thru_counted", &ROWS_INS, &ROWS_COUNTED_OUTS, ROWS_NAX_THRU_COUNTED_SOURCE, ROWS_NAX_FRAGS ++ COUNTED_STORE);
    if (g.smat)
        return kernel_src.codebookKernelWith(&rows_counted_kernels[0][arm], dec, "sushi_trellis_rows_smat_thru_counted", &ROWS_INS, &ROWS_COUNTED_OUTS, ROWS_SMAT_THRU_COUNTED_SOURCE, ROWS_SMAT_FRAGS ++ COUNTED_STORE);
    return kernel_src.codebookKernelWith(&rows_counted_kernels[0][arm], dec, "sushi_trellis_rows_thru_counted", &ROWS_INS, &ROWS_COUNTED_OUTS, ROWS_THRU_COUNTED_SOURCE, ROWS_HELPERS ++ COUNTED_STORE);
}

/// Fast-path counted BF16 launch using configs pre-pinned in `Geo.Row`, skipping `countedFits` and `rows_counted_cfgs`.
pub fn tryPinnedCountedBf16(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    g: RowsGeom,
    dec: exl3.Decode,
    pinned_c: PinnedCounted,
    out_f32: bool,
) !?mlx.mlx_array {
    if (facade.dyn_rows or dec.codebook == .pair1) return null;
    const cfg = (if (out_f32) pinned_c.f32_cfg else pinned_c.stored_cfg) orelse return null;
    if (host_side.counters(s) < pinned_c.blocks) return null;
    const kernel = try countedBaseKernel(g, dec);
    const y = try applyCountedRows(s, kernel, &.{ x, trellis, suh, svh }, cfg);
    if (y != null) pinned_counted_hits += 1;
    return y;
}

/// The counted launch of `kernel` over `inputs`: its finished rows, or null, with nothing launched, where the stream
/// has no page.
fn applyCountedRows(s: mlx.mlx_stream, kernel: mlx.mlx_fast_metal_kernel, inputs: []const mlx.mlx_array, cfg: mlx.mlx_fast_metal_kernel_config) !?mlx.mlx_array {
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(host_side.applyCounted(&ov, kernel, iv, cfg, s) orelse return null);
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 1));
    return y;
}

fn countedArm(g: RowsGeom) usize {
    return if (g.nax) 2 else if (g.smat) 1 else 0;
}

/// Launches a witnessed `CountedPlan` produced by `fitCounted`.
pub fn launchRowsCountedPlanned(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, plan: CountedPlan) !?mlx.mlx_array {
    return launchRowsCountedChecked(s, x, trellis, suh, svh, plan);
}

/// `launchRowsCounted` with explicit segment bounds `bounds` and explicit `dec`.
pub fn launchRowsCountedBoundedFor(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, g: RowsGeom, bounds: [3]c_int, c: Counted, dec: exl3.Decode) !?mlx.mlx_array {
    const plan = fitCounted(s, l, g, bounds, c, dec) orelse return error.BadTrellisShape;
    return launchRowsCountedChecked(s, x, trellis, suh, svh, plan);
}

/// `launchRowsCounted` with explicit segment bounds `bounds` (`SB1..SB3`, each a multiple of 128; `@splat(l.out_dim)`
/// for unsegmented projections). Supports F32 `thru`, direct BF16 `.stored`, and BF16-in -> unrounded F32-out `.f32_out`;
/// a bank of `l.groups > 1` (direct BF16, unsegmented) leaves `[groups * rows, out]` as `launchRows` does.
pub fn launchRowsCountedBounded(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, g: RowsGeom, bounds: [3]c_int, c: Counted) !?mlx.mlx_array {
    return launchRowsCountedBoundedFor(s, x, trellis, suh, svh, l, g, bounds, c, kernels.activeDecode());
}

fn launchRowsCountedChecked(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, plan: CountedPlan) !?mlx.mlx_array {
    const l = plan.l;
    const g = plan.g;
    const bounds = plan.bounds;
    const c = plan.counted;
    const rk = RowsKey{ .in_dim = l.in_dim, .out_dim = l.out_dim, .rows = l.rows, .groups = l.groups, .n = l.n, .in_dt = l.xDt(), .out_dt = l.out_dt, .bounds = bounds, .geom = g, .thru = l.thru };
    const dec = plan.dec;
    const arm = countedArm(g);
    switch (c) {
        .thru, .stored, .f32_out => {
            const kind: CountedKind = switch (c) {
                .thru => .thru,
                .stored => .stored,
                .f32_out => .f32_out,
                .normed => unreachable,
            };
            const fin_dt: mlx.mlx_dtype = if (c == .stored) .bfloat16 else .float32;
            const cfg = try countedCfg(.{ .rows = rk, .kind = kind }, l, g, fin_dt);
            const kernel = try countedBaseKernel(g, dec);
            return applyCountedRows(s, kernel, &.{ x, trellis, suh, svh }, cfg);
        },
        .normed => |n| {
            const cfg = try countedCfg(.{ .rows = rk, .kind = .normed }, l, g, .float32);
            const ins = ROWS_INS ++ [_][*:0]const u8{ "w", "eps" };
            const kernel = if (g.nax)
                try kernel_src.codebookKernelWith(&rows_counted_kernels[1][arm], dec, "sushi_trellis_rows_nax_thru_counted_rms", &ins, &ROWS_COUNTED_OUTS, ROWS_NAX_THRU_COUNTED_RMS_SOURCE, ROWS_NAX_FRAGS ++ COUNTED_STORE)
            else if (g.smat)
                try kernel_src.codebookKernelWith(&rows_counted_kernels[1][arm], dec, "sushi_trellis_rows_smat_thru_counted_rms", &ins, &ROWS_COUNTED_OUTS, ROWS_SMAT_THRU_COUNTED_RMS_SOURCE, ROWS_SMAT_FRAGS ++ COUNTED_STORE)
            else
                try kernel_src.codebookKernelWith(&rows_counted_kernels[1][arm], dec, "sushi_trellis_rows_thru_counted_rms", &ins, &ROWS_COUNTED_OUTS, ROWS_THRU_COUNTED_RMS_SOURCE, ROWS_HELPERS ++ COUNTED_STORE);
            return applyCountedRows(s, kernel, &.{ x, trellis, suh, svh, n.w, n.eps }, cfg);
        },
    }
}

/// `launchRows` of a through or BF16 `.stored` launch (`countedFits`) whose finish rides it: the k-split partials leave
/// by device atomics and each output block's last threadgroup to count in finishes it, so the rows `[rows, out]` (f32,
/// or bf16 when `stored`) are the bytes of the launch and its finish (and, `normed`, its rms norm) in one dispatch.
/// Null, with nothing launched, where the stream has no page.
pub fn launchRowsCounted(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, g: RowsGeom, c: Counted) !?mlx.mlx_array {
    return launchRowsCountedBounded(s, x, trellis, suh, svh, l, g, @splat(l.out_dim), c);
}

/// Launches a witnessed `CountedPairPlan` produced by `fitCountedPair`.
pub fn launchRowsPairPlanned(s: mlx.mlx_stream, x: mlx.mlx_array, a: [3]mlx.mlx_array, b: [3]mlx.mlx_array, plan: CountedPairPlan) !?mlx.mlx_array {
    return launchRowsPairChecked(s, x, a, b, plan);
}

fn launchRowsPairChecked(s: mlx.mlx_stream, x: mlx.mlx_array, a: [3]mlx.mlx_array, b: [3]mlx.mlx_array, plan: CountedPairPlan) !?mlx.mlx_array {
    const lp = plan.l;
    const g = plan.g;
    const rk = RowsKey{ .in_dim = lp.in_dim, .out_dim = lp.out_dim, .rows = lp.rows, .groups = 2, .n = lp.n, .in_dt = lp.xDt(), .out_dt = lp.out_dt, .bounds = @splat(lp.out_dim), .geom = g, .thru = true };
    const cfg = try countedCfg(.{ .rows = rk, .kind = .pair }, lp, g, .float32);
    const ins = ROWS_INS ++ [_][*:0]const u8{ "trellis2", "suh2", "svh2" };
    const dec = plan.dec;
    const arm = countedArm(g);
    const kernel = if (g.nax)
        try kernel_src.codebookKernelWith(&rows_counted_kernels[2][arm], dec, "sushi_trellis_rows_nax_thru_counted_pair", &ins, &ROWS_COUNTED_OUTS, ROWS_NAX_THRU_COUNTED_PAIR_SOURCE, ROWS_NAX_FRAGS ++ COUNTED_STORE)
    else if (g.smat)
        try kernel_src.codebookKernelWith(&rows_counted_kernels[2][arm], dec, "sushi_trellis_rows_smat_thru_counted_pair", &ins, &ROWS_COUNTED_OUTS, ROWS_SMAT_THRU_COUNTED_PAIR_SOURCE, ROWS_SMAT_FRAGS ++ COUNTED_STORE)
    else
        try kernel_src.codebookKernelWith(&rows_counted_kernels[2][arm], dec, "sushi_trellis_rows_thru_counted_pair", &ins, &ROWS_COUNTED_OUTS, ROWS_THRU_COUNTED_PAIR_SOURCE, ROWS_HELPERS ++ COUNTED_STORE);
    return applyCountedRows(s, kernel, &.{ x, a[0], a[1], a[2], b[0], b[1], b[2] }, cfg);
}

pub fn launchRowsPairFor(s: mlx.mlx_stream, x: mlx.mlx_array, a: [3]mlx.mlx_array, b: [3]mlx.mlx_array, l: RowsLaunch, g: RowsGeom, dec: exl3.Decode) !?mlx.mlx_array {
    const plan = fitCountedPair(s, l, g, dec) orelse return error.BadTrellisShape;
    return launchRowsPairChecked(s, x, a, b, plan);
}

/// A gate bank `a` and an up bank `b` of one shape over the same f32 rows `x` in one counted launch (`pairFits`, `l`
/// one bank's): each bank's threadgroups run its own launch's sums and the last of a block's to count in finishes both
/// as `rows_finish_thru` does, leaving `silu(gate) · up` `[rows, out]` f32 as MLX's Sigmoid and Multiply give it over
/// the two finished rows. Null, with nothing launched, where the stream has no page.
pub fn launchRowsPair(s: mlx.mlx_stream, x: mlx.mlx_array, a: [3]mlx.mlx_array, b: [3]mlx.mlx_array, l: RowsLaunch, g: RowsGeom) !?mlx.mlx_array {
    return launchRowsPairFor(s, x, a, b, l, g, kernels.activeDecode());
}

pub fn rowsKernel(g: RowsGeom) anyerror!mlx.mlx_fast_metal_kernel {
    return rowsKernelFor(g, kernels.activeDecode());
}

pub fn rowsKernelFor(g: RowsGeom, dec: exl3.Decode) !mlx.mlx_fast_metal_kernel {
    if (g.nax) return kernel_src.codebookKernelWith(&rows_nax_kernel, dec, "sushi_trellis_rows_nax", &ROWS_INS, &.{"y"}, ROWS_NAX_SOURCE, ROWS_NAX_FRAGS);
    if (g.smat) return kernel_src.codebookKernelWith(&rows_smat_kernel, dec, "sushi_trellis_rows_smat", &ROWS_INS, &.{"y"}, ROWS_SMAT_SOURCE, ROWS_SMAT_FRAGS);
    return kernel_src.codebookKernelWith(&rows_kernel, dec, "sushi_trellis_rows", &ROWS_INS, &.{"y"}, ROWS_SOURCE, ROWS_HELPERS);
}

/// Parsed segment column ranges `[starts[i], ends[i])` for `projectRowsSegmented`.
pub const SegPlan = struct {
    count: usize,
    starts: [4]c_int,
    ends: [4]c_int,
};

/// Parses `bounds` over `out` columns (each a multiple of 128) into contiguous segment ranges.
pub fn parseSegBounds(out: c_int, bounds: [3]c_int) error{BadTrellisShape}!SegPlan {
    if (out <= 0 or @rem(out, 128) != 0) return error.BadTrellisShape;
    var segs: usize = 1;
    var seg_starts: [4]c_int = .{ 0, out, out, out };
    var seg_ends: [4]c_int = .{ out, out, out, out };
    var prev: c_int = 0;
    for (bounds) |b| {
        if (b < prev or b > out or @rem(b, 128) != 0) return error.BadTrellisShape;
        if (b > prev and b < out) {
            seg_ends[segs - 1] = b;
            seg_starts[segs] = b;
            seg_ends[segs] = out;
            segs += 1;
        }
        prev = b;
    }
    return .{ .count = segs, .starts = seg_starts, .ends = seg_ends };
}

fn projectRowsChunked(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    groups: c_int,
    rows: c_int,
    in_dim: c_int,
    out_dim: c_int,
    rate_w: c_int,
    chunk_cap: c_int,
    mode: Mode,
    columns: ?kernels.TileView,
    dec: exl3.Decode,
) !mlx.mlx_array {
    const max_chunks = @divExact(NAX_ROWS_MAX, PROJECT_ROWS_MAX);
    const n_chunks: usize = @intCast(@divFloor(rows + chunk_cap - 1, chunk_cap));
    if (n_chunks < 2 or n_chunks > max_chunks) return error.BadTrellisShape;
    const base = @divFloor(rows, @as(c_int, @intCast(n_chunks)));
    const rem = @rem(rows, @as(c_int, @intCast(n_chunks)));

    var x3: mlx.mlx_array = .{};
    defer _ = mlx.mlx_array_free(x3);
    if (groups > 1) try mlx.check(mlx.mlx_reshape(&x3, x, &[_]c_int{ groups, rows, in_dim }, 3, s));

    var parts: [max_chunks]mlx.mlx_array = @splat(.{});
    defer for (parts[0..n_chunks]) |part| {
        _ = mlx.mlx_array_free(part);
    };
    var start: c_int = 0;
    for (0..n_chunks) |ci| {
        const len: c_int = base + @as(c_int, @intFromBool(@as(c_int, @intCast(ci)) < rem));
        const stop = start + len;
        var xp: mlx.mlx_array = .{};
        defer _ = mlx.mlx_array_free(xp);
        if (groups == 1) {
            try mlx.check(mlx.mlx_slice(&xp, x, &[_]c_int{ start, 0 }, 2, &[_]c_int{ stop, in_dim }, 2, &[_]c_int{ 1, 1 }, 2, s));
        } else {
            var x_sl: mlx.mlx_array = .{};
            defer _ = mlx.mlx_array_free(x_sl);
            try mlx.check(mlx.mlx_slice(&x_sl, x3, &[_]c_int{ 0, start, 0 }, 3, &[_]c_int{ groups, stop, in_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_reshape(&xp, x_sl, &[_]c_int{ groups * len, in_dim }, 2, s));
        }
        const gp = if (columns != null) columnRowsGeometry(in_dim, out_dim, len, rate_w, mode) else rowsGeometry(in_dim, out_dim, len, groups, rate_w, mode);
        const yp = if (columns) |tiles| try launchColumns(s, xp, trellis, suh, svh, tiles, mode, gp, dec) else try projectRowsThruFor(s, xp, trellis, suh, svh, gp, null, mode.thru_bf16, mode.out_f32, dec);
        if (groups == 1) {
            parts[ci] = yp;
        } else {
            defer _ = mlx.mlx_array_free(yp);
            try mlx.check(mlx.mlx_reshape(&parts[ci], yp, &[_]c_int{ groups, len, out_dim }, 3, s));
        }
        start = stop;
    }
    const joined = mlx.mlx_vector_array_new_data(&parts, n_chunks);
    defer _ = mlx.mlx_vector_array_free(joined);
    var cat: mlx.mlx_array = .{};
    if (groups == 1) {
        errdefer _ = mlx.mlx_array_free(cat);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, joined, 0, s));
        return cat;
    }
    defer _ = mlx.mlx_array_free(cat);
    try mlx.check(mlx.mlx_concatenate_axis(&cat, joined, 1, s));
    var y: mlx.mlx_array = .{};
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_reshape(&y, cat, &[_]c_int{ groups * rows, out_dim }, 2, s));
    return y;
}

/// Attempts a single-dispatch counted BF16 launch (`.stored` for bf16 output, `.f32_out` for exact unrounded f32 output)
/// for `1..COUNTED_ROWS_MAX` rows when the stream holds a counter page and `dyn_rows` is off; returns null otherwise.
pub fn tryCountedBf16(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, g: RowsGeom, bounds: [3]c_int) !?mlx.mlx_array {
    return tryCountedBf16For(s, x, trellis, suh, svh, l, g, bounds, kernels.activeDecode());
}

pub fn tryCountedBf16For(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, g: RowsGeom, bounds: [3]c_int, dec: exl3.Decode) !?mlx.mlx_array {
    if (facade.dyn_rows or l.thru or l.groups < 1 or l.xDt() != .bfloat16 or l.rows < 1 or l.rows > COUNTED_ROWS_MAX) return null;
    const kind: Counted = switch (l.out_dt) {
        .bfloat16 => .stored,
        .float32 => .f32_out,
        else => return null,
    };
    const plan = fitCounted(s, l, g, bounds, kind, dec) orelse return null;
    return launchRowsCountedChecked(s, x, trellis, suh, svh, plan);
}

/// `y[r] = svh * H128(W . H128(suh * x[r]))` for every row of `x` (`[rows, in]` f16, bf16 or f32, rows 1 to `rowsMax(mode)`), over one
/// trellis `[in/16, out/16, n]` (or a one-matrix bank), its `suh [in]` and `svh [out]`: `projectIndexed`'s
/// numbers, each weight decoded once for all rows. Returns `[rows, out]` in x's dtype, rounded once from the f32 sum. A bank `[G, in/16, out/16, n]` takes
/// `x` `[G * rows, in]`, group g's rows contiguous, `suh [G, in]` and `svh [G, out]`, and returns `[G * rows, out]`.
pub fn projectRows(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, mode: Mode) anyerror!mlx.mlx_array {
    return projectRowsFor(s, x, trellis, suh, svh, mode, kernels.activeDecode());
}

pub fn projectRowsFor(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, mode: Mode, dec: exl3.Decode) anyerror!mlx.mlx_array {
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or ts.len < 3) return error.BadTrellisShape;
    const groups: c_int = if (ts.len == 4) ts[0] else 1;
    if (groups < 1 or @rem(xs[0], groups) != 0) return error.BadTrellisShape;
    const rows = @divExact(xs[0], groups);
    const out = ts[ts.len - 2] * 16;
    if (mode.thru_bf16 and (dec.codebook == .pair1 or mlx.mlx_array_dtype(x) == .float16)) {
        var inner_mode = mode;
        inner_mode.thru_bf16 = false;
        inner_mode.i8_row32 = false;
        inner_mode.out_f32 = false;
        var xb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xb);
        try mlx.check(mlx.mlx_astype(&xb, x, .bfloat16, s));
        const y = try projectRowsFor(s, xb, trellis, suh, svh, inner_mode, dec);
        defer _ = mlx.mlx_array_free(y);
        var y_f32 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y_f32);
        try mlx.check(mlx.mlx_astype(&y_f32, y, .float32, s));
        return y_f32;
    }
    if (rows > ROWS_NAX_BF16_MAX and rows <= rowsMax(mode) and row32_i8.projectRowsI8ServesFor(x, trellis, suh, svh, mode, dec)) {
        const prev_dec = kernels.activeDecode();
        kernels.setDecodeParams(dec); // legacy sibling project_rows_i8 boundary
        defer kernels.setDecodeParams(prev_dec);
        return projectRowsI8As(s, x, trellis, suh, svh, null, if (mode.out_f32) .float32 else null);
    }
    const g = rowsGeometry(xs[1], out, rows, groups, ts[ts.len - 1], mode);
    const chunk_cap = geomRowsMax(g);
    if (rows <= chunk_cap or rows > rowsMax(mode)) {
        return projectRowsThruFor(s, x, trellis, suh, svh, g, null, mode.thru_bf16, mode.out_f32, dec);
    }
    return projectRowsChunked(s, x, trellis, suh, svh, groups, rows, xs[1], out, ts[ts.len - 1], chunk_cap, mode, null, dec);
}

/// `projectRows` over linears that share their input, stacked along the output (one trellis `[1, in/16, out/16, n]`,
/// `suh [S, in]` one row per linear, `svh [out]`): linear s owns the columns from `bounds[s - 1]` (0 for s = 0) to
/// `bounds[s]` (`out` past the last), every bound a multiple of 128. Returns `[rows * out]`, each linear's
/// `[rows, width]` contiguous at `start * rows`.
pub fn projectRowsSegmented(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, bounds: [3]c_int, mode: Mode) !mlx.mlx_array {
    return projectRowsSegmentedFor(s, x, trellis, suh, svh, bounds, mode, kernels.activeDecode());
}

pub fn projectRowsSegmentedFor(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, bounds: [3]c_int, mode: Mode, dec: exl3.Decode) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or ts.len != 4 or ts[0] != 1) return error.BadTrellisShape;
    const out = ts[2] * 16;
    const plan = try parseSegBounds(out, bounds);
    const segs = plan.count;
    const seg_starts = plan.starts;
    const seg_ends = plan.ends;
    if (mlx.mlx_array_size(suh) != segs * @as(usize, @intCast(xs[1]))) return error.BadTrellisShape;
    const rows = xs[0];
    if (rows > ROWS_NAX_BF16_MAX and rows <= rowsMax(mode) and row32_i8.projectRowsSegmentedI8ServesFor(x, trellis, suh, svh, bounds, mode, dec)) {
        const prev_dec = kernels.activeDecode();
        kernels.setDecodeParams(dec); // legacy sibling project_rows_i8 boundary
        defer kernels.setDecodeParams(prev_dec);
        const out_dt: mlx.mlx_dtype = if (mode.out_f32) .float32 else mlx.mlx_array_dtype(x);
        var seg_outs_i8: [4]mlx.mlx_array = @splat(.{});
        defer for (seg_outs_i8[0..segs]) |a| {
            _ = mlx.mlx_array_free(a);
        };
        try projectRowsSegmentedI8Outs(s, x, trellis, suh, svh, bounds, out_dt, null, seg_outs_i8[0..segs]);
        if (segs == 1) {
            var flat = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(flat);
            try mlx.check(mlx.mlx_reshape(&flat, seg_outs_i8[0], &[_]c_int{rows * out}, 1, s));
            return flat;
        }
        var seg_flats: [4]mlx.mlx_array = @splat(.{});
        defer for (seg_flats[0..segs]) |a| {
            _ = mlx.mlx_array_free(a);
        };
        for (0..segs) |si| {
            const seg_w = seg_ends[si] - seg_starts[si];
            try mlx.check(mlx.mlx_reshape(&seg_flats[si], seg_outs_i8[si], &[_]c_int{rows * seg_w}, 1, s));
        }
        const all_v = mlx.mlx_vector_array_new_data(&seg_flats, segs);
        defer _ = mlx.mlx_vector_array_free(all_v);
        var flat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_concatenate_axis(&flat, all_v, 0, s));
        return flat;
    }
    const g = rowsGeometry(xs[1], out, rows, 1, ts[3], mode);
    const chunk_cap = geomRowsMax(g);
    if (rows <= chunk_cap or rows > rowsMax(mode)) {
        const y = try projectRowsThruFor(s, x, trellis, suh, svh, g, bounds, false, mode.out_f32, dec);
        defer _ = mlx.mlx_array_free(y);
        var flat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, y, &[_]c_int{rows * out}, 1, s));
        return flat;
    }
    // Chunk along rows (`<= 16` NAX or `<= 8` SIMD) and reassemble each segment's contiguous `[rows, width]` block.
    const max_chunks = @divExact(NAX_ROWS_MAX, PROJECT_ROWS_MAX);
    const n_chunks: usize = @intCast(@divFloor(rows + chunk_cap - 1, chunk_cap));
    if (n_chunks < 2 or n_chunks > max_chunks) return error.BadTrellisShape;
    const base = @divFloor(rows, @as(c_int, @intCast(n_chunks)));
    const rem = @rem(rows, @as(c_int, @intCast(n_chunks)));
    var chunk_flats: [max_chunks]mlx.mlx_array = @splat(.{});
    var chunk_lens: [max_chunks]c_int = undefined;
    defer for (chunk_flats[0..n_chunks]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var start: c_int = 0;
    for (0..n_chunks) |ci| {
        const len: c_int = base + @as(c_int, @intFromBool(@as(c_int, @intCast(ci)) < rem));
        const stop = start + len;
        chunk_lens[ci] = len;
        var xp: mlx.mlx_array = .{};
        defer _ = mlx.mlx_array_free(xp);
        try mlx.check(mlx.mlx_slice(&xp, x, &[_]c_int{ start, 0 }, 2, &[_]c_int{ stop, xs[1] }, 2, &[_]c_int{ 1, 1 }, 2, s));
        const gp = rowsGeometry(xs[1], out, len, 1, ts[3], mode);
        const eff = dec.effectiveForRate(try kernels.packedRate(ts[3]));
        const yp = try projectRowsKernelFor(s, xp, trellis, suh, svh, gp, try rowsKernelFor(gp, eff), bounds, false, mode.out_f32, false, dec);
        defer _ = mlx.mlx_array_free(yp);
        try mlx.check(mlx.mlx_reshape(&chunk_flats[ci], yp, &[_]c_int{len * out}, 1, s));
        start = stop;
    }
    var seg_outs: [4]mlx.mlx_array = @splat(.{});
    defer for (seg_outs[0..segs]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (0..segs) |si| {
        const lo = seg_starts[si];
        const hi = seg_ends[si];
        var seg_parts: [max_chunks]mlx.mlx_array = @splat(.{});
        defer for (seg_parts[0..n_chunks]) |a| {
            _ = mlx.mlx_array_free(a);
        };
        for (0..n_chunks) |ci| {
            const clen = chunk_lens[ci];
            try mlx.check(mlx.mlx_slice(&seg_parts[ci], chunk_flats[ci], &[_]c_int{lo * clen}, 1, &[_]c_int{hi * clen}, 1, &[_]c_int{1}, 1, s));
        }
        const sv = mlx.mlx_vector_array_new_data(&seg_parts, n_chunks);
        defer _ = mlx.mlx_vector_array_free(sv);
        try mlx.check(mlx.mlx_concatenate_axis(&seg_outs[si], sv, 0, s));
    }
    if (segs == 1) {
        const only = seg_outs[0];
        seg_outs[0] = .{};
        return only;
    }
    const all_v = mlx.mlx_vector_array_new_data(&seg_outs, segs);
    defer _ = mlx.mlx_vector_array_free(all_v);
    var flat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_concatenate_axis(&flat, all_v, 0, s));
    return flat;
}

pub fn projectRowsWith(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, g: RowsGeom, kernel: mlx.mlx_fast_metal_kernel, seg_bounds: ?[3]c_int) anyerror!mlx.mlx_array {
    return projectRowsKernel(s, x, trellis, suh, svh, g, kernel, seg_bounds, false, false, false);
}

/// `projectRowsWith` on `g`'s own kernel, through bf16 when `thru` (`Mode.thru_bf16`) or outputting exact f32 when `out_f32`.
pub fn projectRowsThru(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, g: RowsGeom, seg_bounds: ?[3]c_int, thru: bool, out_f32: bool) !mlx.mlx_array {
    return projectRowsThruFor(s, x, trellis, suh, svh, g, seg_bounds, thru, out_f32, kernels.activeDecode());
}

pub fn projectRowsThruFor(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, g: RowsGeom, seg_bounds: ?[3]c_int, thru: bool, out_f32: bool, dec: exl3.Decode) !mlx.mlx_array {
    return projectRowsKernelFor(s, x, trellis, suh, svh, g, null, seg_bounds, thru, out_f32, !thru, dec);
}

pub fn projectRowsKernel(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, g: RowsGeom, kernel: ?mlx.mlx_fast_metal_kernel, seg_bounds: ?[3]c_int, thru: bool, out_f32: bool, try_counted: bool) !mlx.mlx_array {
    return projectRowsKernelFor(s, x, trellis, suh, svh, g, kernel, seg_bounds, thru, out_f32, try_counted, kernels.activeDecode());
}

pub fn projectRowsKernelFor(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, g: RowsGeom, kernel: ?mlx.mlx_fast_metal_kernel, seg_bounds: ?[3]c_int, thru: bool, out_f32: bool, try_counted: bool, dec: exl3.Decode) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or !(ts.len == 3 or ts.len == 4)) return error.BadTrellisShape;
    const groups: c_int = if (ts.len == 4) ts[0] else 1;
    const rows = @divExact(xs[0], groups);
    const in_dim = xs[1];
    const out_tiles = ts[ts.len - 2];
    if (rows < 1 or rows > geomRowsMax(g) or @rem(in_dim, 128) != 0 or ts[ts.len - 3] * 16 != in_dim or @rem(out_tiles, 8) != 0) return error.BadTrellisShape;
    const x_dt = mlx.mlx_array_dtype(x);
    switch (x_dt) {
        .float16, .bfloat16, .float32 => {},
        else => return error.BadTrellisShape,
    }
    if (mlx.mlx_array_dtype(trellis) != .uint16) return error.BadTrellisShape;
    const rate = try kernels.packedRate(ts[ts.len - 1]);
    const out_dt: mlx.mlx_dtype = if (thru or out_f32) .float32 else x_dt;
    const launch: RowsLaunch = .{
        .in_dim = in_dim,
        .out_dim = out_tiles * 16,
        .rows = rows,
        .groups = groups,
        .n = rate.n,
        .out_dt = out_dt,
        .in_dt = if (out_dt == x_dt) null else x_dt,
        .thru = thru,
    };
    if (try_counted) {
        if (try tryCountedBf16For(s, x, trellis, suh, svh, launch, g, seg_bounds orelse @splat(launch.out_dim), dec)) |y| return y;
    }
    const k = kernel orelse blk: {
        const eff = dec.effectiveForRate(rate);
        break :blk if (thru) try rowsThruKernelFor(g, eff) else try rowsKernelFor(g, eff);
    };
    return launchRowsFor(s, x, trellis, suh, svh, launch, g, k, seg_bounds, null, dec);
}

/// The configs of a launch, kept for good so a call looks neither up: the kernel's and, when its k split needs a
/// finish, the finish kernel's.
pub const PinnedCfg = types.PinnedCfg;

var pinned: std.ArrayList(struct { key: RowsKey, cfgs: PinnedCfg }) = .empty;

/// `l`'s configs under `g`, built on first ask and never freed: one set per distinct launch, which the model's shapes
/// bound. For a load to call, not a forward.
pub fn pinCfg(l: RowsLaunch, g: RowsGeom, seg_bounds: ?[3]c_int) !PinnedCfg {
    const bounds = seg_bounds orelse @as([3]c_int, @splat(l.out_dim));
    const key = RowsKey{ .in_dim = l.in_dim, .out_dim = l.out_dim, .rows = l.rows, .groups = l.groups, .n = l.n, .in_dt = l.xDt(), .out_dt = l.out_dt, .bounds = bounds, .geom = g, .thru = l.thru };
    for (pinned.items) |p| if (std.meta.eql(p.key, key)) return p.cfgs;
    const cfg = try buildRowsCfg(l, g, bounds, .{}, null, false);
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const finish_cfg: ?mlx.mlx_fast_metal_kernel_config = if (rowsFolds(g)) null else try buildFinishCfg(l, g.nsplit, bounds, null);
    errdefer if (finish_cfg) |f| {
        _ = mlx.mlx_fast_metal_kernel_config_free(f);
    };
    try pinned.append(std.heap.page_allocator, .{ .key = key, .cfgs = .{ .cfg = cfg, .finish = finish_cfg } });
    return pinned.items[pinned.items.len - 1].cfgs;
}

/// `tmpl_rows`: the ROWS the kernel is compiled at (null: `l.rows`); a dynamic-rows kernel takes the cap's.
fn buildRowsCfg(l: RowsLaunch, g: RowsGeom, bounds: [3]c_int, pend: Pending, tmpl_rows: ?c_int, counted: bool) !mlx.mlx_fast_metal_kernel_config {
    const fold = rowsFolds(g);
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const sgs = g.tgrp * g.kph;
    const out_shape = [_]c_int{ l.groups * if (fold) l.rows else l.rows * g.nsplit, l.out_dim };
    if (l.ot_stride != 0) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_STRIDE", l.ot_stride));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_LO", l.ot_lo));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, 2, if (fold) l.out_dt else .float32));
    // Non-folded, non-counted rows kernels only produce f32 partials (`OutT` is unused) and their precompiled
    // metallib binds `dtype(x) == OutT`; bind `OutT = l.xDt()` so `bf16`-in -> `f32`-out hits the precompiled
    // partials kernel while `rowsFinish` writes `l.out_dt` (`.float32`).
    const out_t: mlx.mlx_dtype = if (l.thru) .bfloat16 else if (!fold and !counted) l.xDt() else l.out_dt;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", out_t));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(@divExact(l.out_dim, 16), 2 * g.tgrp) * sgs * 32, g.nsplit, l.groups));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, sgs * 32, 1, 1));
    inline for (.{ "IDIM", "ODIM", "ROWS", "GROUPS", "TGRP", "KPH", "NSPLIT", "CHUNK", "FOLD" }, .{ l.in_dim, l.out_dim, tmpl_rows orelse l.rows, l.groups, g.tgrp, g.kph, g.nsplit, g.chunk, @as(c_int, @intFromBool(fold)) }) |name, v|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, v));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NHW", @intCast(l.n)));
    if (g.nax) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "UNR", g.unr));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "R32", @intFromBool(g.r32)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SW", @intFromBool(g.sw)));
    }
    inline for (.{ "SB1", "SB2", "SB3" }, 0..) |name, i| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, bounds[i]));
    if (pend.xsplit > 0) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "XSPLIT", pend.xsplit));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "XODIM", pend.xodim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", pend.xdt));
    }
    return c;
}

/// `projectRowsWith` for operands whose shapes the caller holds already (`l`), with configs it may have pinned.
pub fn launchRows(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, g: RowsGeom, kernel: mlx.mlx_fast_metal_kernel, seg_bounds: ?[3]c_int, pin: ?PinnedCfg) !mlx.mlx_array {
    return launchRowsFor(s, x, trellis, suh, svh, l, g, kernel, seg_bounds, pin, kernels.activeDecode());
}

pub fn launchRowsFor(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, g: RowsGeom, kernel: mlx.mlx_fast_metal_kernel, seg_bounds: ?[3]c_int, pin: ?PinnedCfg, dec: exl3.Decode) !mlx.mlx_array {
    const fold = rowsFolds(g);
    const bounds = seg_bounds orelse @as([3]c_int, @splat(l.out_dim));
    // Folded launches (`nsplit == 1`, e.g. `in_dim == 128` or vocab heads) write final outputs in the rows kernel
    // itself, whose precompiled metallib binds `dtype(x) == OutT`; widen `x` only on this rare path so zero late
    // Metal pipelines compile while all k-split trunk shapes keep 0-cast bit-exactness.
    var x_cast = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_cast);
    var x_in = x;
    var la = l;
    if (fold and !l.thru and l.xDt() != l.out_dt) {
        try mlx.check(mlx.mlx_astype(&x_cast, x, l.out_dt, s));
        x_in = x_cast;
        la.in_dt = null;
    }
    if (facade.dyn_rows) {
        if (fitDynRows(la, g, bounds, dec)) |plan| return launchRowsDyn(s, x_in, trellis, suh, svh, plan);
    }
    const key = RowsKey{ .in_dim = la.in_dim, .out_dim = la.out_dim, .rows = la.rows, .groups = la.groups, .n = la.n, .in_dt = la.xDt(), .out_dt = la.out_dt, .bounds = bounds, .geom = g, .thru = la.thru, .ot_stride = la.ot_stride, .ot_lo = la.ot_lo };
    const cfg = if (pin) |p| p.cfg else rows_cfgs.get(key) orelse blk: {
        const c = try buildRowsCfg(la, g, bounds, .{}, null, false);
        rows_cfgs.put(key, c);
        break :blk c;
    };
    const ov = try kernels.applyOuts(s, kernel, &.{ x_in, trellis, suh, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    // One owner: the fold hands `y` out and leaves the defer an empty handle.
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    if (fold) {
        const whole = y;
        y = mlx.mlx_array_new();
        return whole;
    }
    return rowsFinish(s, y, svh, la, g.nsplit, bounds, if (pin) |p| p.finish else null);
}

/// `launchRows` of a stacked launch with `mlx_fast_rms_norm(first segment, norm.w, eps)` in place of the first
/// segment: the bytes of the launch, its finish and the norm, in one dispatch fewer.
pub fn launchRowsNormed(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, g: RowsGeom, kernel: mlx.mlx_fast_metal_kernel, bounds: [3]c_int, pin: ?PinnedCfg, norm: Norm) !mlx.mlx_array {
    if (!normedFits(l, g, bounds, norm)) return error.BadTrellisShape;
    const key = RowsKey{ .in_dim = l.in_dim, .out_dim = l.out_dim, .rows = l.rows, .groups = 1, .n = l.n, .in_dt = l.xDt(), .out_dt = l.out_dt, .bounds = bounds, .geom = g, .thru = l.thru };
    const cfg = if (pin) |p| p.cfg else rows_cfgs.get(key) orelse blk: {
        const c = try buildRowsCfg(l, g, bounds, .{}, null, false);
        rows_cfgs.put(key, c);
        break :blk c;
    };
    const pv = try kernels.applyOuts(s, kernel, &.{ x, trellis, suh, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(pv);
    var part = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(part);
    try mlx.check(mlx.mlx_vector_array_get(&part, pv, 0));
    return rowsFinishRms(s, part, svh, l, g.nsplit, bounds, norm);
}

fn launchRowsNormedRingPart(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, plan: NormedRingPlan, kernel: mlx.mlx_fast_metal_kernel, pin: ?PinnedCfg) !mlx.mlx_array {
    const l = plan.l;
    const g = plan.g;
    const bounds = plan.bounds;
    const key = RowsKey{ .in_dim = l.in_dim, .out_dim = l.out_dim, .rows = l.rows, .groups = 1, .n = l.n, .in_dt = l.xDt(), .out_dt = l.out_dt, .bounds = bounds, .geom = g, .thru = l.thru };
    const cfg = if (pin) |p| p.cfg else rows_cfgs.get(key) orelse blk: {
        const c = try buildRowsCfg(l, g, bounds, .{}, null, false);
        rows_cfgs.put(key, c);
        break :blk c;
    };
    const pv = try kernels.applyOuts(s, kernel, &.{ x, trellis, suh, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(pv);
    var part = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(part);
    try mlx.check(mlx.mlx_vector_array_get(&part, pv, 0));
    return part;
}

/// Launches a witnessed `NormedRingPlan` produced by `fitNormedRing`.
pub fn launchRowsNormedRingPlanned(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, plan: NormedRingPlan, kernel: mlx.mlx_fast_metal_kernel, pin: ?PinnedCfg) !NormedRingOut {
    const part = try launchRowsNormedRingPart(s, x, trellis, suh, svh, plan, kernel, pin);
    defer _ = mlx.mlx_array_free(part);
    return finish.rowsFinishRmsRing(s, part, svh, plan);
}

/// `launchRowsNormed` for a 2-segment `[q_lora, kv_row]` attention input that writes the normed query `[rows, norm.cols]`
/// and the updated KV ring `[cap, kv_dim]` in one finish dispatch, eliminating `ropeKvRing`.
pub fn launchRowsNormedRing(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, g: RowsGeom, kernel: mlx.mlx_fast_metal_kernel, bounds: [3]c_int, pin: ?PinnedCfg, norm: Norm, kr: KvRing) !NormedRingOut {
    const plan = fitNormedRing(l, g, bounds, norm, kr) orelse return error.BadTrellisShape;
    return launchRowsNormedRingPlanned(s, x, trellis, suh, svh, plan, kernel, pin);
}

/// Pure geometry, dtype, and codebook contract for `launchRowsRope` (`sushi_trellis_rows_nax_rope_{scalar,pair1}` when folded).
pub fn ropeKernelFits(l: RowsLaunch, g: RowsGeom, cb: exl3.Codebook) bool {
    if (l.groups != 1 or l.thru or l.rows < 1 or l.rows > geomRowsMax(g)) return false;
    if (l.ot_stride != 0 and g.smat) return false;
    if (rowsFolds(g)) return g.nax and g.tgrp == 4 and (g.kph == 1 or g.kph == 2 or g.kph == 4) and
        (g.unr == 2 or (g.unr == 1 and g.kph == 1 and cb != .pair1)) and
        l.xDt() == l.out_dt;
    return true;
}

pub fn ropeFitsFor(l: RowsLaunch, g: RowsGeom, rp: Rope, dec: exl3.Decode) bool {
    if (facade.dyn_rows or !ropeKernelFits(l, g, dec.codebook)) return false;
    return ropeDimsFit(l.out_dim, rp);
}

pub fn ropeFits(l: RowsLaunch, g: RowsGeom, rp: Rope) bool {
    return ropeFitsFor(l, g, rp, kernels.activeDecode());
}

/// `rowsFinish` with tail RoPE folded into the output store (`sushi_trellis_rows_finish_rope`).
/// `launchRows` with tail RoPE folded into the output store (in `ROWS_NAX_ROPE_SOURCE` when folded, or in
/// `ROWS_FINISH_ROPE_SOURCE` when k-split), eliminating the full-query DRAM roundtrip in `ropeKvRing`.
pub fn launchRowsRope(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, g: RowsGeom, rp: Rope) !mlx.mlx_array {
    return launchRowsRopeFor(s, x, trellis, suh, svh, l, g, rp, kernels.activeDecode());
}

pub fn launchRowsRopeFor(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, g: RowsGeom, rp: Rope, dec: exl3.Decode) !mlx.mlx_array {
    if (!ropeFitsFor(l, g, rp, dec)) return error.BadTrellisShape;
    const bounds: [3]c_int = @splat(l.out_dim);
    if (rowsFolds(g)) {
        const key = RowsNaxRopeKey{ .base = .{ .in_dim = l.in_dim, .out_dim = l.out_dim, .rows = l.rows, .groups = 1, .n = l.n, .in_dt = l.xDt(), .out_dt = l.out_dt, .bounds = bounds, .geom = g, .thru = l.thru, .ot_stride = l.ot_stride, .ot_lo = l.ot_lo }, .hd = rp.hd, .rd = rp.rd };
        const cfg = rows_nax_rope_cfgs.get(key) orelse blk: {
            const c = try buildRowsCfg(l, g, bounds, .{}, null, false);
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HD", rp.hd));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "RD", rp.rd));
            rows_nax_rope_cfgs.put(key, c);
            break :blk c;
        };
        const eff = dec.effectiveForRate(.{ .n = l.n });
        const kernel = if (l.ot_stride != 0)
            try columnRopeKernel(eff)
        else
            try kernel_src.codebookKernelWith(&rows_nax_rope_kernel, eff, "sushi_trellis_rows_nax_rope", &ROWS_ROPE_INS, &.{"y"}, ROWS_NAX_ROPE_SOURCE, ROWS_NAX_FRAGS);
        const ov = try kernels.applyOuts(s, kernel, &.{ x, trellis, suh, svh, rp.freqs, rp.pos }, cfg, 1);
        defer _ = mlx.mlx_vector_array_free(ov);
        var y = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
        return y;
    }
    const part = try launchRowsPartsFor(s, x, trellis, suh, svh, l, g, dec);
    defer _ = mlx.mlx_array_free(part);
    return rowsFinishRope(s, part, svh, l, g.nsplit, rp);
}

pub const NAX_WIDE_CHUNK = 512;

pub fn widenedNaxGeometry(s: mlx.mlx_stream, l: RowsLaunch, g: RowsGeom) RowsGeom {
    return widenedNaxGeometryFor(s, l, g, kernels.activeDecode());
}

pub fn widenedNaxGeometryFor(s: mlx.mlx_stream, l: RowsLaunch, g: RowsGeom, dec: exl3.Decode) RowsGeom {
    if (!g.nax or g.tgrp != 4 or g.kph != 1 or g.unr != 2 or g.nsplit <= 1 or g.chunk > NAX_WIDE_CHUNK or
        l.rows != 1 or l.groups != 1 or l.n != 80 or l.out_dt != .bfloat16 or l.thru or
        !mlx.engine.isStream(s) or !dec.codebook.isHashMask()) return g;
    const gpu = device.current();
    if (!gpu.has(.matrix_g17) or (gpu.class != .s and gpu.class != .d)) return g;
    if (gpu.class == .d and l.in_dim == 1280 and l.out_dim == 8192) return g;
    var wide = g;
    wide.tgrp = 8;
    return wide;
}

/// `launchRows` without its finish, for a launch that has one (`g` does not fold): the k-split partials
/// `[groups * rows * nsplit, out]` in f32, which `launchRowsFrom` reads.
pub fn launchRowsParts(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, geom: RowsGeom) !mlx.mlx_array {
    return launchRowsPartsFor(s, x, trellis, suh, svh, l, geom, kernels.activeDecode());
}

pub fn launchRowsPartsFor(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, geom: RowsGeom, dec: exl3.Decode) !mlx.mlx_array {
    const g = if (l.ot_stride == 0 and l.in_dim == 1280 and (l.out_dim == 8192 or l.out_dim == 16384) and geom.nsplit == 5)
        widenedNaxGeometryFor(s, l, geom, dec)
    else
        geom;
    if (rowsFolds(g)) return error.BadTrellisShape;
    if (l.ot_stride != 0 and (g.smat or l.thru or l.groups != 1)) return error.BadTrellisShape;
    const bounds: [3]c_int = @splat(l.out_dim);
    const key = RowsKey{ .in_dim = l.in_dim, .out_dim = l.out_dim, .rows = l.rows, .groups = l.groups, .n = l.n, .in_dt = l.xDt(), .out_dt = l.out_dt, .bounds = bounds, .geom = g, .thru = l.thru, .ot_stride = l.ot_stride, .ot_lo = l.ot_lo };
    const cfg = rows_cfgs.get(key) orelse blk: {
        const c = try buildRowsCfg(l, g, bounds, .{}, null, false);
        rows_cfgs.put(key, c);
        break :blk c;
    };
    const eff = dec.effectiveForRate(.{ .n = l.n });
    const k = if (l.ot_stride != 0)
        (if (g.nax) try columnKernel(eff, true) else try columnKernel(eff, false))
    else if (l.thru)
        try rowsThruKernelFor(g, eff)
    else
        try rowsKernelFor(g, eff);
    const ov = try kernels.applyOuts(s, k, &.{ x, trellis, suh, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var part = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(part);
    try mlx.check(mlx.mlx_vector_array_get(&part, ov, 0));
    return part;
}

/// `launchRows` whose input rows are `part`, the partials `launchRowsParts` made under `pend` (`xsvh` that launch's
/// svh): input column `g * pend.xodim + c` of row r is that launch's finished `[g, r, c]`. The bytes of the two launches
/// with a finish between them, one dispatch fewer. With `expand` (fitted to `l` and `g`) the finish expands the rows into it.
pub fn launchRowsFrom(s: mlx.mlx_stream, part: mlx.mlx_array, xsvh: mlx.mlx_array, pend: Pending, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, geom: RowsGeom, expand: ?Fitted) !mlx.mlx_array {
    return launchRowsFromFor(s, part, xsvh, pend, trellis, suh, svh, l, geom, expand, kernels.activeDecode());
}

pub fn launchRowsFromFor(s: mlx.mlx_stream, part: mlx.mlx_array, xsvh: mlx.mlx_array, pend: Pending, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, geom: RowsGeom, expand: ?Fitted, dec: exl3.Decode) !mlx.mlx_array {
    const g = if (l.out_dim == 5120 and pend.xodim == 1024 and pend.xdt == .bfloat16 and geom.nsplit == 8 and
        ((l.in_dim == 2048 and pend.xsplit == 32) or (l.in_dim == 4096 and pend.xsplit == 16)))
        widenedNaxGeometryFor(s, l, geom, dec)
    else
        geom;
    if (pend.xsplit < 1 or l.groups != 1 or @rem(pend.xodim, 128) != 0 or @rem(l.in_dim, pend.xodim) != 0) return error.BadTrellisShape;
    const fold = rowsFolds(g);
    const bounds: [3]c_int = @splat(l.out_dim);
    const key = RowsKey{ .in_dim = l.in_dim, .out_dim = l.out_dim, .rows = l.rows, .groups = 1, .n = l.n, .in_dt = l.xDt(), .out_dt = l.out_dt, .bounds = bounds, .geom = g, .pend = pend };
    const cfg = rows_cfgs.get(key) orelse blk: {
        const c = try buildRowsCfg(l, g, bounds, pend, null, false);
        rows_cfgs.put(key, c);
        break :blk c;
    };
    const eff = dec.effectiveForRate(.{ .n = l.n });
    const ov = try kernels.applyOuts(s, try rowsPendKernelFor(g, eff), &.{ part, trellis, suh, svh, xsvh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    if (fold) {
        const whole = y;
        y = mlx.mlx_array_new();
        return whole;
    }
    if (expand) |e| return rowsFinishExpand(s, y, svh, l, g.nsplit, e);
    return rowsFinish(s, y, svh, l, g.nsplit, bounds, null);
}

/// Whether `g`'s launch leaves partials a finish sums (`launchRowsParts` serves it).
pub fn hasFinish(g: RowsGeom) bool {
    return !rowsFolds(g);
}
