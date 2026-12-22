//! EXL3 INT8 and FP16/BF16 NAX multi-row projection dispatch, routing policy, and slot scopes.
const std = @import("std");
const trellis_call = @import("call.zig");
const device = @import("sushi_device");
const exl3 = @import("expert_trellis.zig");
const kernel_src = @import("kernel_source.zig");
const mlx = @import("tensor_host").tensor;
const host_side = @import("host_side.zig");
const side_cache = @import("side_cache.zig");
const kernels = @import("expert_trellis_kernels.zig");
const src_i8 = @import("kernels_source_i8.zig");
const policy = @import("policy.zig");
const src = @import("project_rows_source.zig");
const finish = @import("project_rows_finish.zig");
const facade = @import("project_rows.zig");

const Mode = policy.RowsMode;
const RowsLaunch = facade.RowsLaunch;
const ROWS_NAX_BF16_MAX = policy.ROWS_NAX_BF16_MAX;
const ROWS_INS = src.ROWS_INS;
const ROWS_NAX_FRAGS = src.ROWS_NAX_FRAGS;
const ROWS_NAX_32_SOURCE = src.ROWS_NAX_32_SOURCE;
const ROWS_NAX_32_PREPARED_SOURCE = src.ROWS_NAX_32_PREPARED_SOURCE;
const parseSegBounds = facade.parseSegBounds;
const rowsFinish = finish.rowsFinish;
const rowsFinishRms = finish.rowsFinishRms;
const Norm = finish.Norm;

/// Physical row capacity of one INT8/FP16 NAX launch.
pub const ROW32_I8_MAX: c_int = 32;

/// Pure host-verifiable check that a column-slice `TileView` fits a `[1, it_stride, ot_stride, n]` bank for
/// `sushi_trellis_dense_row32_i8_columns` (full input range, valid 128-col-aligned output slice within `ot_stride`).
pub fn tileViewFitsRow32(tiles: kernels.TileView, it_stride: c_int, ot_stride: c_int) bool {
    return tiles.fits(it_stride, ot_stride) and tiles.it_lo == 0 and tiles.it == it_stride;
}

pub fn projectColumnsI8Serves(x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, tiles: kernels.TileView, mode: Mode) bool {
    if (!mode.i8_row32 or mode.thru_bf16 or facade.dyn_rows or facade.nax_geom_force != null) return false;
    if (facade.nax_force) |f| if (!f) return false;
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or ts.len != 4 or ts[0] != 1) return false;
    if (!tileViewFitsRow32(tiles, ts[1], ts[2])) return false;
    if (mlx.mlx_array_dtype(trellis) != .uint16) return false;
    switch (mlx.mlx_array_dtype(x)) {
        .float16, .bfloat16, .float32 => {},
        else => return false,
    }
    const rows = xs[0];
    const in_dim = xs[1];
    if (rows <= ROWS_NAX_BF16_MAX or rows > ROW32_I8_MAX or in_dim <= 0 or @rem(in_dim, 128) != 0 or ts[1] * 16 != in_dim or tiles.ot <= 0 or @rem(tiles.ot, 8) != 0) return false;
    const out_dim = tiles.ot * 16;
    if (mlx.mlx_array_dtype(suh) != .float16 or mlx.mlx_array_size(suh) != @as(usize, @intCast(in_dim))) return false;
    if (mlx.mlx_array_dtype(svh) != .float16 or mlx.mlx_array_size(svh) != @as(usize, @intCast(out_dim))) return false;
    const rate = kernels.packedRate(ts[3]) catch return false;
    return kernels.int8NaxServes(kernels.activeDecode(), rate, out_dim);
}

/// Dispatch classification for a `17..64`-row INT8 NAX projection.
pub const Row32Route = enum {
    below_row32,
    row32_i8_folded,
    row32_i8_split,
    fallback,
};

/// Finish-kernel epilogue that requests split partials (`NSPLIT > 1`).
pub const Row32Epilogue = enum {
    none,
    q_norm,
    rope,
    row_major,
    hc_expand,
};

/// Pure host-verifiable check for whether `(in_dim, out_dim, rows, groups, rate_n, x_dt)` routes through
/// precompiled `sushi_trellis_dense_row32_i8` (either folded or k-split for finish epilogues).
pub fn row32I8Route(
    in_dim: c_int,
    out_dim: c_int,
    rows: c_int,
    groups: c_int,
    rate_n: c_int,
    x_dt: mlx.mlx_dtype,
    mode: Mode,
    dec: exl3.Decode,
    int8_nax_on: bool,
) Row32Route {
    if (rows <= ROWS_NAX_BF16_MAX) return .below_row32;
    if (!mode.i8_row32 or mode.thru_bf16 or facade.nax_geom_force != null or !int8_nax_on) return .fallback;
    if (facade.nax_force) |f| if (!f) return .fallback;
    if (groups < 1 or rows > policy.NAX_ROWS_MAX or ((facade.dyn_rows or rows > ROW32_I8_MAX) and groups != 1)) return .fallback;
    if (in_dim <= 0 or @rem(in_dim, 128) != 0 or out_dim <= 0 or @rem(out_dim, 128) != 0) return .fallback;
    switch (x_dt) {
        .float16, .bfloat16, .float32 => {},
        else => return .fallback,
    }
    const rate = kernels.packedRate(rate_n) catch return .fallback;
    if (exl3.int8WeightScale(dec, rate) == null) return .fallback;
    return if (denseI8Nsplit(in_dim, out_dim, groups) > 1) .row32_i8_split else .row32_i8_folded;
}

/// Pure host-verifiable check for whether a row-32 INT8 launch can fuse `epilogue` into its precompiled
/// `sushi_trellis_rows_finish_*` dispatch (requires an explicit split launch).
pub fn row32EpilogueFits(
    epilogue: Row32Epilogue,
    in_dim: c_int,
    out_dim: c_int,
    rows: c_int,
    groups: c_int,
    rate_n: c_int,
    x_dt: mlx.mlx_dtype,
    mode: Mode,
    dec: exl3.Decode,
    int8_nax_on: bool,
) bool {
    if (facade.dyn_rows or rows > ROW32_I8_MAX) return false;
    const r = row32I8Route(in_dim, out_dim, rows, groups, rate_n, x_dt, mode, dec, int8_nax_on);
    if (epilogue == .none) return r == .row32_i8_folded or r == .row32_i8_split;
    // linear.zig requests partials explicitly for these epilogues, even when
    // an ordinary dense launch of the same shape would fold.
    if (r != .row32_i8_split and r != .row32_i8_folded) return false;
    if (row32AutoNsplit(in_dim, out_dim, groups) <= 1) return false;
    return switch (epilogue) {
        .none => true,
        .q_norm => groups == 1 and out_dim <= 4096,
        .rope => groups == 1,
        .row_major => groups >= 1,
        .hc_expand => groups == 1,
    };
}

/// Pure host-verifiable check for whether `projectRowsSegmented` takes the INT8 row-32 path.
pub fn segmentedRow32I8Fits(
    in_dim: c_int,
    out_dim: c_int,
    bounds: [3]c_int,
    rows: c_int,
    rate_n: c_int,
    x_dt: mlx.mlx_dtype,
    mode: Mode,
    dec: exl3.Decode,
    int8_nax_on: bool,
) bool {
    const plan = parseSegBounds(out_dim, bounds) catch return false;
    for (0..plan.count) |si| {
        const sw = plan.ends[si] - plan.starts[si];
        const r = row32I8Route(in_dim, sw, rows, 1, rate_n, x_dt, mode, dec, int8_nax_on);
        if (r != .row32_i8_folded and r != .row32_i8_split) return false;
    }
    return true;
}

/// Whether a `17..64`-row projection can route through the precompiled `sushi_trellis_dense_row32_i8` kernel.
pub fn projectRowsI8Serves(x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, mode: Mode) bool {
    return projectRowsI8ServesFor(x, trellis, suh, svh, mode, kernels.activeDecode());
}

pub fn projectRowsI8ServesFor(x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, mode: Mode, dec: exl3.Decode) bool {
    if (comptime trellis_call.remote) return trellis_call.call("project_rows_i8_projectRowsI8ServesFor", .{x, trellis, suh, svh, mode, dec});
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or !(ts.len == 3 or ts.len == 4)) return false;
    if (mlx.mlx_array_dtype(trellis) != .uint16) return false;
    const groups: c_int = if (ts.len == 4) ts[0] else 1;
    if (groups < 1 or @rem(xs[0], groups) != 0) return false;
    const rows = @divExact(xs[0], groups);
    const in_dim = xs[1];
    const out_tiles = ts[ts.len - 2];
    if (ts[ts.len - 3] * 16 != in_dim or out_tiles <= 0 or @rem(out_tiles, 8) != 0) return false;
    const out_dim = out_tiles * 16;
    const route = row32I8Route(in_dim, out_dim, rows, groups, ts[ts.len - 1], mlx.mlx_array_dtype(x), mode, dec, kernels.int8PrefillActive());
    if (route != .row32_i8_folded and route != .row32_i8_split) return false;
    if (mlx.mlx_array_dtype(suh) != .float16 or mlx.mlx_array_size(suh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(in_dim))) return false;
    if (mlx.mlx_array_dtype(svh) != .float16 or mlx.mlx_array_size(svh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(out_dim))) return false;
    return true;
}

/// Whether a stacked `projectRowsSegmented` launch at `17..64` rows can route through INT8 NAX.
pub fn projectRowsSegmentedI8Serves(x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, bounds: [3]c_int, mode: Mode) bool {
    return projectRowsSegmentedI8ServesFor(x, trellis, suh, svh, bounds, mode, kernels.activeDecode());
}

pub fn projectRowsSegmentedI8ServesFor(x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, bounds: [3]c_int, mode: Mode, dec: exl3.Decode) bool {
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or ts.len != 4 or ts[0] != 1) return false;
    if (mlx.mlx_array_dtype(trellis) != .uint16) return false;
    const rows = xs[0];
    const in_dim = xs[1];
    const out_tiles = ts[2];
    if (ts[1] * 16 != in_dim or out_tiles <= 0 or @rem(out_tiles, 8) != 0) return false;
    const out_dim = out_tiles * 16;
    const plan = parseSegBounds(out_dim, bounds) catch return false;
    if (!segmentedRow32I8Fits(in_dim, out_dim, bounds, rows, ts[3], mlx.mlx_array_dtype(x), mode, dec, kernels.int8PrefillActive())) return false;
    if (mlx.mlx_array_dtype(suh) != .float16 or mlx.mlx_array_size(suh) != plan.count * @as(usize, @intCast(in_dim))) return false;
    if (mlx.mlx_array_dtype(svh) != .float16 or mlx.mlx_array_size(svh) != @as(usize, @intCast(out_dim))) return false;
    return true;
}

/// Whether two independent one-bank projections `(a, b)` over the same `17..32`-row input `x` can share one
/// `sushi_trellis_token_pair_unsorted_i8` activation-quantization dispatch instead of two `prepareIndexedI8` dispatches.
pub fn projectRowsPairI8Serves(
    x: mlx.mlx_array,
    a_trellis: mlx.mlx_array,
    a_suh: mlx.mlx_array,
    a_svh: mlx.mlx_array,
    a_columns: ?kernels.TileView,
    b_trellis: mlx.mlx_array,
    b_suh: mlx.mlx_array,
    b_svh: mlx.mlx_array,
    b_columns: ?kernels.TileView,
    mode: Mode,
) bool {
    const xs = mlx.getShape(x);
    if (facade.dyn_rows or xs.len != 2 or xs[0] > ROW32_I8_MAX) return false;
    const a_ok = if (a_columns) |col| projectColumnsI8Serves(x, a_trellis, a_suh, a_svh, col, mode) else projectRowsI8Serves(x, a_trellis, a_suh, a_svh, mode);
    if (!a_ok) return false;
    const b_ok = if (b_columns) |col| projectColumnsI8Serves(x, b_trellis, b_suh, b_svh, col, mode) else projectRowsI8Serves(x, b_trellis, b_suh, b_svh, mode);
    if (!b_ok) return false;
    const ta = mlx.getShape(a_trellis);
    const tb = mlx.getShape(b_trellis);
    if ((ta.len == 4 and ta[0] != 1) or (tb.len == 4 and tb[0] != 1)) return false;
    return true;
}

const Row32I8Key = struct {
    stride: c_int = 0,
    lo: c_int = 0,
    in_dim: c_int,
    out_dim: c_int,
    rows: c_int,
    groups: c_int,
    nsplit: c_int,
    n: u32,
    out_dt: mlx.mlx_dtype,
    inv_sw_h_bits: u16,
};

const Row32F16Key = struct {
    in_dim: c_int,
    out_dim: c_int,
    rows: c_int,
    groups: c_int,
    nsplit: c_int,
    n: u32,
    out_dt: mlx.mlx_dtype,
};

var columns_row32_i8_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var dense_row32_i8_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var rows_nax_i8_single_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var rows_nax_32_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var rows_nax_32_prep_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var dense_row32_i8_cfgs: kernel_src.CfgCache(Row32I8Key, 256) = .{};
var rows_nax_i8_single_cfgs: kernel_src.CfgCache(Row32I8Key, 64) = .{};
var rows_nax_32_cfgs: kernel_src.CfgCache(Row32F16Key, 64) = .{};
var rows_nax_32_prep_cfgs: kernel_src.CfgCache(Row32F16Key, 64) = .{};

const Row32SlotsKey = struct { groups: c_int, rows: c_int };
var row32_slots_cache: side_cache.SideCache(Row32SlotsKey, 64) = .{};

pub const Row32ScopeList = std.ArrayList(struct { key: Row32SlotsKey, arr: mlx.mlx_array });

/// Per-execution `projectRowsI8` slot-index table scope (mirrors `linear.GemmScope`): built once per `(groups, rows)`
/// on the active Cooler arena so dry recording and live narrow execution share identical traces with zero `PlanEscape`.
var row32_scope: ?Row32ScopeList = null;

pub fn beginRow32Scope() void {
    std.debug.assert(row32_scope == null);
    row32_scope = .empty;
}

pub fn endRow32Scope() void {
    var list = row32_scope.?;
    for (list.items) |e| _ = mlx.mlx_array_free(e.arr);
    list.deinit(std.heap.page_allocator);
    row32_scope = null;
}

pub fn suspendRow32Scope() ?Row32ScopeList {
    const saved = row32_scope;
    row32_scope = null;
    return saved;
}

pub fn resumeRow32Scope(saved: ?Row32ScopeList) void {
    std.debug.assert(row32_scope == null);
    row32_scope = saved;
}

fn buildRow32Slots(groups: c_int, rows: c_int) !mlx.mlx_array {
    const total: usize = @intCast(groups * rows);
    const buf = try std.heap.page_allocator.alloc(u32, total);
    defer std.heap.page_allocator.free(buf);
    for (0..@as(usize, @intCast(groups))) |g| {
        const base = g * @as(usize, @intCast(rows));
        @memset(buf[base .. base + @as(usize, @intCast(rows))], @intCast(g));
    }
    return host_side.made(mlx.mlx_array_new_data(buf.ptr, &[_]c_int{@intCast(total)}, 1, .uint32));
}

pub fn getRow32Slots(s: mlx.mlx_stream, groups: c_int, rows: c_int) !struct { arr: mlx.mlx_array, owned: bool } {
    const key = Row32SlotsKey{ .groups = groups, .rows = rows };
    if (row32_scope) |*list| {
        for (list.items) |e| if (std.meta.eql(e.key, key)) return .{ .arr = e.arr, .owned = false };
        const scope = host_side.enter(s);
        defer scope.end();
        const made = try buildRow32Slots(groups, rows);
        list.append(std.heap.page_allocator, .{ .key = key, .arr = made }) catch {
            _ = mlx.mlx_array_free(made);
            return error.OutOfMemory;
        };
        return .{ .arr = made, .owned = false };
    }
    const side = host_side.of(s);
    if (row32_slots_cache.get(side, key)) |hit| return .{ .arr = hit, .owned = false };
    const scope = host_side.enter(s);
    defer scope.end();
    const made = try buildRow32Slots(groups, rows);
    const kept = try row32_slots_cache.put(side, key, made);
    return .{ .arr = kept, .owned = false };
}

/// Shared by the explicit finish callers in linear.zig and the FP16/BF16
/// kernels. Preserve their 256-group budget and partial-buffer contract.
pub fn row32AutoNsplit(in_dim: c_int, out_dim: c_int, groups: c_int) c_int {
    return row32AutoNsplitForCores(in_dim, out_dim, groups, 0);
}

fn denseI8Nsplit(in_dim: c_int, out_dim: c_int, groups: c_int) c_int {
    return row32AutoNsplitForCores(in_dim, out_dim, groups, device.current().gpu_cores);
}

/// Eight SIMD groups per output block. Fold at one block per core and
/// aim for two when splitting. Unknown devices retain the Ultra policy.
pub fn row32AutoNsplitForCores(in_dim: c_int, out_dim: c_int, groups: c_int, gpu_cores: u32) c_int {
    if (in_dim < 128 or out_dim < 128 or groups <= 0) return 1;
    const scaled = gpu_cores > 0 and gpu_cores < 60;
    const fold_at: c_int = if (scaled) @intCast(gpu_cores) else 256;
    const target: c_int = if (scaled) @max(64, fold_at * 2) else 256;
    const ob_total = @divFloor(out_dim, 128) *| groups;
    const kb_tot = @divFloor(in_dim, 128);
    if (ob_total >= fold_at or kb_tot <= 1) return 1;
    const want = @divFloor(target + ob_total - 1, ob_total);
    const min_kb: c_int = if (ob_total <= 8) 1 else 2;
    const cap = @min(@as(c_int, 20), @max(@as(c_int, 1), @divFloor(kb_tot, min_kb)));
    const clamped = @min(want, cap);
    // Prefer an exact divisor of `kb_tot` within [clamped, min(cap, clamped + 2)] for balanced splits.
    var cand = clamped;
    const hi = @min(cap, clamped + 2);
    while (cand <= hi) : (cand += 1) {
        if (@rem(kb_tot, cand) == 0) return cand;
    }
    return clamped;
}

fn buildRow32I8Cfg(key: Row32I8Key) !mlx.mlx_fast_metal_kernel_config {
    const fold = key.nsplit == 1;
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const out_shape = [_]c_int{ key.groups * if (fold) key.rows else key.rows * key.nsplit, key.out_dim };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, 2, if (fold) key.out_dt else .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(key.out_dim, 128) * 256, key.nsplit, key.groups));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
    inline for (
        .{ "IDIM", "ODIM", "ROWS", "GROUPS", "NSPLIT", "FOLD", "NHW", "INV_SW_H" },
        .{ key.in_dim, key.out_dim, key.rows, key.groups, key.nsplit, @as(c_int, @intFromBool(fold)), @as(c_int, @intCast(key.n)), @as(c_int, @intCast(key.inv_sw_h_bits)) },
    ) |name, v| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, v));
    if (key.stride != 0) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_STRIDE", key.stride));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_LO", key.lo));
    }
    return c;
}

fn buildRow32F16Cfg(key: Row32F16Key) !mlx.mlx_fast_metal_kernel_config {
    const fold = key.nsplit == 1;
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const out_shape = [_]c_int{ key.groups * if (fold) key.rows else key.rows * key.nsplit, key.out_dim };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, 2, if (fold) key.out_dt else .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(key.out_dim, 128) * 256, key.nsplit, key.groups));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
    inline for (
        .{ "IDIM", "ODIM", "ROWS", "GROUPS", "NSPLIT", "FOLD", "NHW" },
        .{ key.in_dim, key.out_dim, key.rows, key.groups, key.nsplit, @as(c_int, @intFromBool(fold)), @as(c_int, @intCast(key.n)) },
    ) |name, v| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, v));
    return c;
}

/// Projects L2-resident pre-quantized `PreparedI8` (`[groups * rows, in_dim]`, `1 <= rows <= 32`) via the
/// precompiled `sushi_trellis_dense_row32_i8` kernel with fused `H128 * svh` epilogue when `nsplit == 1`, or
/// `rowsFinish` when `nsplit > 1`.
pub fn projectRowsI8Prepared(
    s: mlx.mlx_stream,
    prepared: kernels.PreparedI8,
    trellis: mlx.mlx_array,
    svh: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    nsplit_opt: ?c_int,
) !mlx.mlx_array {
    return projectRowsI8PreparedView(s, prepared, trellis, svh, out_dt, nsplit_opt, null);
}

/// Raw `sushi_trellis_dense_row32_i8[_columns]` dispatch: returns finished `[groups * rows, out_dim]` in `out_dt`
/// when `nsplit == 1` (`FOLD = 1`), or f32 partials `[groups * rows * nsplit, out_dim]` when `nsplit > 1` (`FOLD = 0`).
fn launchDenseRow32I8(
    s: mlx.mlx_stream,
    prepared: kernels.PreparedI8,
    trellis: mlx.mlx_array,
    svh: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    nsplit: c_int,
    columns: ?kernels.TileView,
) !struct { arr: mlx.mlx_array, launch: RowsLaunch } {
    const xsh = mlx.getShape(prepared.q);
    const xssh = mlx.getShape(prepared.scales);
    const ts = mlx.getShape(trellis);
    if (xsh.len != 2 or xssh.len != 2 or !(ts.len == 3 or ts.len == 4)) return error.BadTrellisShape;
    if (mlx.mlx_array_dtype(prepared.q) != .int8 or mlx.mlx_array_dtype(prepared.scales) != .float32) return error.BadTrellisShape;
    if (mlx.mlx_array_dtype(trellis) != .uint16) return error.BadTrellisShape;
    switch (out_dt) {
        .float16, .bfloat16, .float32 => {},
        else => return error.BadTrellisShape,
    }
    const groups: c_int = if (ts.len == 4) ts[0] else 1;
    if (groups < 1 or @rem(xsh[0], groups) != 0) return error.BadTrellisShape;
    if (columns) |col| {
        if (groups != 1 or !tileViewFitsRow32(col, ts[ts.len - 3], ts[ts.len - 2])) return error.BadTrellisShape;
    }
    const rows = @divExact(xsh[0], groups);
    const in_dim = xsh[1];
    const out_tiles = if (columns) |col| col.ot else ts[ts.len - 2];
    if (rows < 1 or rows > ROW32_I8_MAX or in_dim <= 0 or @rem(in_dim, 128) != 0 or ts[ts.len - 3] * 16 != in_dim or out_tiles <= 0 or @rem(out_tiles, 8) != 0) return error.BadTrellisShape;
    const out_dim = out_tiles * 16;
    if (xssh[0] != xsh[0] or xssh[1] * 128 != in_dim) return error.BadTrellisShape;
    if (mlx.mlx_array_dtype(svh) != .float16 or mlx.mlx_array_size(svh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(out_dim))) return error.BadTrellisShape;
    const rate = try kernels.packedRate(ts[ts.len - 1]);
    const dec = kernels.activeDecode().effectiveForRate(rate);
    if (!kernels.int8NaxServes(dec, rate, out_dim)) return error.BadTrellisShape;
    const ws = exl3.int8WeightScale(dec, rate) orelse return error.BadTrellisShape;
    const kb_tot = @divExact(in_dim, 128);
    if (nsplit < 1 or nsplit > kb_tot) return error.BadTrellisShape;
    const key = Row32I8Key{
        .stride = if (columns != null) ts[ts.len - 2] else 0,
        .lo = if (columns) |col| col.ot_lo else 0,
        .in_dim = in_dim,
        .out_dim = out_dim,
        .rows = rows,
        .groups = groups,
        .nsplit = nsplit,
        .n = rate.n,
        .out_dt = if (nsplit == 1) out_dt else .float32,
        .inv_sw_h_bits = ws.inv_sw_h_bits,
    };
    const cfg = dense_row32_i8_cfgs.get(key) orelse blk: {
        const c = try buildRow32I8Cfg(key);
        dense_row32_i8_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = try kernel_src.codebookKernelWith(
        if (columns != null) &columns_row32_i8_kernel else &dense_row32_i8_kernel,
        dec,
        if (columns != null) "sushi_trellis_dense_row32_i8_columns" else "sushi_trellis_dense_row32_i8",
        &.{ "x", "xs", "trellis", "svh" },
        &.{"y"},
        if (columns != null) src_i8.DENSE_ROW32_I8_COLUMNS else src_i8.DENSE_ROW32_I8_SOURCE,
        ROWS_NAX_FRAGS,
    );
    const ov = try kernels.applyOuts(s, kernel, &.{ prepared.q, prepared.scales, trellis, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return .{
        .arr = y,
        .launch = .{ .in_dim = in_dim, .out_dim = out_dim, .rows = rows, .groups = groups, .n = rate.n, .out_dt = out_dt },
    };
}

/// Launches `prepareIndexedI8` + `sushi_trellis_dense_row32_i8[_columns]` leaving f32 k-split partials
/// `[groups * rows * nsplit, out_dim]` for `rowsFinishRowMajor`, `rowsFinishExpand`, `rowsFinishRope`, or `rowsFinishRms`.
pub fn launchRowsI8Parts(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    nsplit: c_int,
    columns: ?kernels.TileView,
) !mlx.mlx_array {
    if (nsplit <= 1) return error.BadTrellisShape;
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or !(ts.len == 3 or ts.len == 4)) return error.BadTrellisShape;
    const groups: c_int = if (ts.len == 4) ts[0] else 1;
    if (groups < 1 or @rem(xs[0], groups) != 0) return error.BadTrellisShape;
    const rows = @divExact(xs[0], groups);
    const sl = try getRow32Slots(s, groups, rows);
    defer if (sl.owned) {
        _ = mlx.mlx_array_free(sl.arr);
    };
    var prepared = try kernels.prepareIndexedI8(s, x, suh, sl.arr);
    defer prepared.deinit();
    const res = try launchDenseRow32I8(s, prepared, trellis, svh, out_dt, nsplit, columns);
    return res.arr;
}

pub fn projectRowsI8PreparedView(
    s: mlx.mlx_stream,
    prepared: kernels.PreparedI8,
    trellis: mlx.mlx_array,
    svh: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    nsplit_opt: ?c_int,
    columns: ?kernels.TileView,
) !mlx.mlx_array {
    const xsh = mlx.getShape(prepared.q);
    const ts = mlx.getShape(trellis);
    if (xsh.len != 2 or !(ts.len == 3 or ts.len == 4)) return error.BadTrellisShape;
    const groups: c_int = if (ts.len == 4) ts[0] else 1;
    const in_dim = xsh[1];
    const out_tiles = if (columns) |col| col.ot else ts[ts.len - 2];
    const out_dim = out_tiles * 16;
    const nsplit = nsplit_opt orelse denseI8Nsplit(in_dim, out_dim, groups);
    const res = try launchDenseRow32I8(s, prepared, trellis, svh, out_dt, nsplit, columns);
    if (nsplit == 1) return res.arr;
    defer _ = mlx.mlx_array_free(res.arr);
    return rowsFinish(s, res.arr, svh, res.launch, nsplit, @splat(out_dim), null);
}

/// Frees every array handle in `outs` and clears each slot to `.{}` so an outer `defer` free is safe.
pub fn freeZeroedArrays(outs: []mlx.mlx_array) void {
    for (outs) |*o| {
        _ = mlx.mlx_array_free(o.*);
        o.* = .{};
    }
}

/// Keep the two output ranges balanced. At 33 rows the second has 16 rows, still
/// part of the INT8 projection even though a standalone 16-row call stays exact.
fn projectTiles(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    bounds: ?[3]c_int,
    out_dt: mlx.mlx_dtype,
    nsplit: ?c_int,
    norm: ?Norm,
    outs: []mlx.mlx_array,
) !void {
    const xs = mlx.getShape(x);
    const rows = xs[0];
    if (rows > policy.NAX_ROWS_MAX or outs.len > 4) return error.BadTrellisShape;
    const count: usize = if (rows > ROW32_I8_MAX) 2 else 1;
    const mid = if (count == 2) @divFloor(rows + 1, 2) else rows;
    var parts: [2][4]mlx.mlx_array = @splat(@splat(.{}));
    defer for (&parts) |*part| freeZeroedArrays(part[0..outs.len]);

    // ROWS specializes both the dense and finish pipelines. Joined Cooler calls use
    // one 32-row specialization. Borrow adjacent rows as padding via views when
    // possible, and discard the overlap before assembling each segment.
    const fixed = facade.dyn_rows and host_side.of(s) == 1;
    for (0..count) |i| {
        const lo = if (i == 0) 0 else mid;
        const hi = if (i == 0) mid else rows;
        const start = if (fixed and i == 1) rows - ROW32_I8_MAX else lo;
        const stop = if (fixed and i == 0) @min(rows, ROW32_I8_MAX) else hi;
        var tile: mlx.mlx_array = .{};
        defer _ = mlx.mlx_array_free(tile);
        if (fixed and rows < ROW32_I8_MAX) {
            const pad = try sliceRows(s, x, 0, ROW32_I8_MAX - rows);
            defer _ = mlx.mlx_array_free(pad);
            tile = try joinRows(s, x, pad);
        } else {
            tile = try sliceRows(s, x, start, stop);
        }
        const part = parts[i][0..outs.len];
        if (bounds) |b| {
            try segmentedTile(s, tile, trellis, suh, svh, b, out_dt, norm, part);
        } else {
            part[0] = try denseTile(s, tile, trellis, suh, svh, nsplit, out_dt);
        }
        if (fixed and hi - lo < ROW32_I8_MAX) {
            for (part) |*a| {
                const view = try sliceRows(s, a.*, lo - start, hi - start);
                _ = mlx.mlx_array_free(a.*);
                a.* = view;
            }
        }
    }
    var made: usize = 0;
    errdefer freeZeroedArrays(outs[0..made]);
    for (outs, 0..) |*o, i| {
        if (count == 1) {
            o.* = parts[0][i];
            parts[0][i] = .{};
        } else {
            o.* = try joinRows(s, parts[0][i], parts[1][i]);
        }
        made += 1;
    }
}

fn sliceRows(s: mlx.mlx_stream, x: mlx.mlx_array, lo: c_int, hi: c_int) !mlx.mlx_array {
    var y: mlx.mlx_array = .{};
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_slice(&y, x, &.{ lo, 0 }, 2, &.{ hi, mlx.getShape(x)[1] }, 2, &.{ 1, 1 }, 2, s));
    return y;
}

fn joinRows(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    const pair = mlx.mlx_vector_array_new_data(&.{ a, b }, 2);
    defer _ = mlx.mlx_vector_array_free(pair);
    var y: mlx.mlx_array = .{};
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_concatenate_axis(&y, pair, 0, s));
    return y;
}

fn needsTiles(s: mlx.mlx_stream, rows: c_int) bool {
    return rows > ROW32_I8_MAX or (rows > ROWS_NAX_BF16_MAX and rows < ROW32_I8_MAX and facade.dyn_rows and host_side.of(s) == 1);
}

/// Keep each segment contiguous across both tiles without packing a temporary flat bank.
pub fn projectRowsSegmentedI8Outs(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    bounds: [3]c_int,
    out_dt: mlx.mlx_dtype,
    norm_opt: ?Norm,
    outs: []mlx.mlx_array,
) !void {
    const xs = mlx.getShape(x);
    if (xs.len == 2 and needsTiles(s, xs[0])) {
        return projectTiles(s, x, trellis, suh, svh, bounds, out_dt, null, norm_opt, outs);
    }
    return segmentedTile(s, x, trellis, suh, svh, bounds, out_dt, norm_opt, outs);
}

/// Projects `x` `[rows, in_dim]` (`1..32` rows) through a stacked segmented bank in a single read of each
/// weight column (`sushi_trellis_dense_row32_i8[_columns]`), pairing `prepareIndexedI8` across adjacent segments
/// via `sushi_trellis_token_pair_unsorted_i8` and optionally fusing `norm_opt` (`q_norm`) into segment 0's finish.
fn segmentedTile(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    bounds: [3]c_int,
    out_dt: mlx.mlx_dtype,
    norm_opt: ?Norm,
    outs: []mlx.mlx_array,
) !void {
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or ts.len != 4 or ts[0] != 1) return error.BadTrellisShape;
    const rows = xs[0];
    const in_dim = xs[1];
    const out = ts[2] * 16;
    const plan = try parseSegBounds(out, bounds);
    if (outs.len != plan.count) return error.BadTrellisShape;
    if (rows < 1 or rows > ROW32_I8_MAX or in_dim <= 0 or @rem(in_dim, 128) != 0 or ts[1] * 16 != in_dim) return error.BadTrellisShape;
    if (mlx.mlx_array_dtype(suh) != .float16 or mlx.mlx_array_size(suh) != plan.count * @as(usize, @intCast(in_dim))) return error.BadTrellisShape;
    if (mlx.mlx_array_dtype(svh) != .float16 or mlx.mlx_array_size(svh) != @as(usize, @intCast(out))) return error.BadTrellisShape;

    const suh_sh = mlx.getShape(suh);
    var suh_2d_owned = false;
    var suh_2d = suh;
    if (!(suh_sh.len == 2 and suh_sh[0] == @as(c_int, @intCast(plan.count)) and suh_sh[1] == in_dim)) {
        suh_2d = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&suh_2d, suh, &[_]c_int{ @intCast(plan.count), in_dim }, 2, s));
        suh_2d_owned = true;
    }
    defer if (suh_2d_owned) {
        _ = mlx.mlx_array_free(suh_2d);
    };

    const svh_sh = mlx.getShape(svh);
    var svh_1d_owned = false;
    var svh_1d = svh;
    if (!(svh_sh.len == 1 and svh_sh[0] == out)) {
        svh_1d = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&svh_1d, svh, &[_]c_int{out}, 1, s));
        svh_1d_owned = true;
    }
    defer if (svh_1d_owned) {
        _ = mlx.mlx_array_free(svh_1d);
    };

    var suh_segs: [4]mlx.mlx_array = @splat(.{});
    defer for (suh_segs[0..plan.count]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var svh_segs: [4]mlx.mlx_array = @splat(.{});
    defer for (svh_segs[0..plan.count]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (0..plan.count) |si| {
        try mlx.check(mlx.mlx_slice(&suh_segs[si], suh_2d, &[_]c_int{ @intCast(si), 0 }, 2, &[_]c_int{ @intCast(si + 1), in_dim }, 2, &[_]c_int{ 1, 1 }, 2, s));
        try mlx.check(mlx.mlx_slice(&svh_segs[si], svh_1d, &[_]c_int{plan.starts[si]}, 1, &[_]c_int{plan.ends[si]}, 1, &[_]c_int{1}, 1, s));
    }

    const sl = try getRow32Slots(s, 1, rows);
    defer if (sl.owned) {
        _ = mlx.mlx_array_free(sl.arr);
    };

    var preps: [4]kernels.PreparedI8 = @splat(.{ .q = .{}, .scales = .{} });
    var prep_n: usize = 0;
    defer for (preps[0..prep_n]) |*p| p.deinit();

    var si_prep: usize = 0;
    while (si_prep < plan.count) {
        if (si_prep + 1 < plan.count) {
            const pair = try kernels.pairPrepareFromTokensI8(s, x, suh_segs[si_prep], suh_segs[si_prep + 1], sl.arr, null, in_dim, rows, 1);
            preps[si_prep] = pair.gate;
            preps[si_prep + 1] = pair.up;
            prep_n = si_prep + 2;
            si_prep += 2;
        } else {
            preps[si_prep] = try kernels.prepareIndexedI8(s, x, suh_segs[si_prep], sl.arr);
            prep_n = si_prep + 1;
            si_prep += 1;
        }
    }

    var made: usize = 0;
    errdefer freeZeroedArrays(outs[0..made]);
    for (0..plan.count) |si| {
        const lo = plan.starts[si];
        const hi = plan.ends[si];
        const seg_w = hi - lo;
        const col_view: ?kernels.TileView = if (plan.count == 1) null else .{
            .it_lo = 0,
            .it = ts[1],
            .ot_lo = @divExact(lo, 16),
            .ot = @divExact(seg_w, 16),
        };
        if (si == 0 and norm_opt != null) {
            const norm = norm_opt.?;
            const nsplit = row32AutoNsplit(in_dim, seg_w, 1);
            if (nsplit <= 1 or norm.cols != seg_w or seg_w > 4096) return error.BadTrellisShape;
            const res = try launchDenseRow32I8(s, preps[0], trellis, svh_segs[0], out_dt, nsplit, col_view);
            defer _ = mlx.mlx_array_free(res.arr);
            outs[0] = try rowsFinishRms(s, res.arr, svh_segs[0], res.launch, nsplit, @splat(seg_w), norm);
        } else {
            outs[si] = try projectRowsI8PreparedView(s, preps[si], trellis, svh_segs[si], out_dt, null, col_view);
        }
        made = si + 1;
    }
}

/// Projects `x` `[rows, in_dim]` (`17..32` rows) through two independent one-bank weights `(a, b)` using a single
/// `sushi_trellis_token_pair_unsorted_i8` activation quantization dispatch (reading `x` once) followed by two
/// `sushi_trellis_dense_row32_i8[_columns]` runs.
pub fn projectRowsPairI8(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    a_trellis: mlx.mlx_array,
    a_suh: mlx.mlx_array,
    a_svh: mlx.mlx_array,
    a_columns: ?kernels.TileView,
    b_trellis: mlx.mlx_array,
    b_suh: mlx.mlx_array,
    b_svh: mlx.mlx_array,
    b_columns: ?kernels.TileView,
    out_dt: mlx.mlx_dtype,
) ![2]mlx.mlx_array {
    const xs = mlx.getShape(x);
    if (xs.len != 2) return error.BadTrellisShape;
    const rows = xs[0];
    const in_dim = xs[1];
    if (rows < 1 or rows > ROW32_I8_MAX or in_dim <= 0 or @rem(in_dim, 128) != 0) return error.BadTrellisShape;
    const sl = try getRow32Slots(s, 1, rows);
    defer if (sl.owned) {
        _ = mlx.mlx_array_free(sl.arr);
    };
    var pair = try kernels.pairPrepareFromTokensI8(s, x, a_suh, b_suh, sl.arr, null, in_dim, rows, 1);
    defer {
        pair.gate.deinit();
        pair.up.deinit();
    }
    const y0 = try projectRowsI8PreparedView(s, pair.gate, a_trellis, a_svh, out_dt, null, a_columns);
    errdefer _ = mlx.mlx_array_free(y0);
    const y1 = try projectRowsI8PreparedView(s, pair.up, b_trellis, b_svh, out_dt, null, b_columns);
    return .{ y0, y1 };
}

/// Single-bank 1..64 or grouped 1..32 INT8 NAX projection (`prepareIndexedI8` -> `sushi_trellis_dense_row32_i8` [-> `rowsFinish` if `nsplit > 1`]).
pub fn projectRowsI8(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    nsplit_opt: ?c_int,
) anyerror!mlx.mlx_array {
    if (comptime trellis_call.remote) return trellis_call.call("project_rows_i8_projectRowsI8", .{s, x, trellis, suh, svh, nsplit_opt});
    return projectRowsI8As(s, x, trellis, suh, svh, nsplit_opt, null);
}

/// `projectRowsI8` with an optional output dtype override (`out_dt_opt`, e.g. `.float32` for `Mode.out_f32`).
pub fn projectRowsI8As(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    nsplit_opt: ?c_int,
    out_dt_opt: ?mlx.mlx_dtype,
) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len == 2 and (ts.len == 3 or (ts.len == 4 and ts[0] == 1)) and needsTiles(s, xs[0])) {
        var out: [1]mlx.mlx_array = undefined;
        try projectTiles(s, x, trellis, suh, svh, null, out_dt_opt orelse mlx.mlx_array_dtype(x), nsplit_opt, null, &out);
        return out[0];
    }
    return denseTile(s, x, trellis, suh, svh, nsplit_opt, out_dt_opt);
}

fn denseTile(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    nsplit_opt: ?c_int,
    out_dt_opt: ?mlx.mlx_dtype,
) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or !(ts.len == 3 or ts.len == 4)) return error.BadTrellisShape;
    if (mlx.mlx_array_dtype(trellis) != .uint16) return error.BadTrellisShape;
    const out_dt = out_dt_opt orelse mlx.mlx_array_dtype(x);
    switch (out_dt) {
        .float16, .bfloat16, .float32 => {},
        else => return error.BadTrellisShape,
    }
    const groups: c_int = if (ts.len == 4) ts[0] else 1;
    if (groups < 1 or @rem(xs[0], groups) != 0) return error.BadTrellisShape;
    const rows = @divExact(xs[0], groups);
    const in_dim = xs[1];
    const out_tiles = ts[ts.len - 2];
    if (rows < 1 or rows > ROW32_I8_MAX or in_dim <= 0 or @rem(in_dim, 128) != 0 or ts[ts.len - 3] * 16 != in_dim or out_tiles <= 0 or @rem(out_tiles, 8) != 0) return error.BadTrellisShape;
    const out_dim = out_tiles * 16;
    if (mlx.mlx_array_dtype(suh) != .float16 or mlx.mlx_array_size(suh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(in_dim))) return error.BadTrellisShape;
    if (mlx.mlx_array_dtype(svh) != .float16 or mlx.mlx_array_size(svh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(out_dim))) return error.BadTrellisShape;
    const rate = try kernels.packedRate(ts[ts.len - 1]);
    const dec = kernels.activeDecode().effectiveForRate(rate);
    if (!kernels.int8NaxServes(dec, rate, out_dim)) return error.BadTrellisShape;
    if (exl3.int8WeightScale(dec, rate) == null) return error.BadTrellisShape;
    const kb_tot = @divExact(in_dim, 128);
    const nsplit = nsplit_opt orelse denseI8Nsplit(in_dim, out_dim, groups);
    if (nsplit < 1 or nsplit > kb_tot) return error.BadTrellisShape;
    const sl = try getRow32Slots(s, groups, rows);
    defer if (sl.owned) {
        _ = mlx.mlx_array_free(sl.arr);
    };
    var prepared = try kernels.prepareIndexedI8(s, x, suh, sl.arr);
    defer prepared.deinit();
    return projectRowsI8Prepared(s, prepared, trellis, svh, out_dt, nsplit);
}

/// True single-pass fused row-1..32 INT8 NAX projection (in-TG `suh * H128 -> int8` + INT8 NAX + fused epilogue).
/// Provided alongside `projectRowsI8` for M5 Ultra microbench ablation of per-TG prep vs L2-prequant.
pub fn projectRowsI8SinglePass(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    nsplit_opt: ?c_int,
) anyerror!mlx.mlx_array {
    if (comptime trellis_call.remote) return trellis_call.call("project_rows_i8_projectRowsI8SinglePass", .{s, x, trellis, suh, svh, nsplit_opt});
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or !(ts.len == 3 or ts.len == 4)) return error.BadTrellisShape;
    if (mlx.mlx_array_dtype(trellis) != .uint16) return error.BadTrellisShape;
    const out_dt = mlx.mlx_array_dtype(x);
    switch (out_dt) {
        .float16, .bfloat16, .float32 => {},
        else => return error.BadTrellisShape,
    }
    const groups: c_int = if (ts.len == 4) ts[0] else 1;
    if (groups < 1 or @rem(xs[0], groups) != 0) return error.BadTrellisShape;
    const rows = @divExact(xs[0], groups);
    const in_dim = xs[1];
    const out_tiles = ts[ts.len - 2];
    if (rows < 1 or rows > ROW32_I8_MAX or in_dim <= 0 or @rem(in_dim, 128) != 0 or ts[ts.len - 3] * 16 != in_dim or out_tiles <= 0 or @rem(out_tiles, 8) != 0) return error.BadTrellisShape;
    const out_dim = out_tiles * 16;
    if (mlx.mlx_array_dtype(suh) != .float16 or mlx.mlx_array_size(suh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(in_dim))) return error.BadTrellisShape;
    if (mlx.mlx_array_dtype(svh) != .float16 or mlx.mlx_array_size(svh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(out_dim))) return error.BadTrellisShape;
    const rate = try kernels.packedRate(ts[ts.len - 1]);
    const dec = kernels.activeDecode().effectiveForRate(rate);
    if (!kernels.int8NaxServes(dec, rate, out_dim)) return error.BadTrellisShape;
    const ws = exl3.int8WeightScale(dec, rate) orelse return error.BadTrellisShape;
    const kb_tot = @divExact(in_dim, 128);
    const nsplit = nsplit_opt orelse denseI8Nsplit(in_dim, out_dim, groups);
    if (nsplit < 1 or nsplit > kb_tot) return error.BadTrellisShape;
    const key = Row32I8Key{ .in_dim = in_dim, .out_dim = out_dim, .rows = rows, .groups = groups, .nsplit = nsplit, .n = rate.n, .out_dt = out_dt, .inv_sw_h_bits = ws.inv_sw_h_bits };
    const cfg = rows_nax_i8_single_cfgs.get(key) orelse blk: {
        const c = try buildRow32I8Cfg(key);
        rows_nax_i8_single_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = try kernel_src.codebookKernelWith(
        &rows_nax_i8_single_kernel,
        dec,
        "sushi_trellis_rows_nax_i8_single",
        &ROWS_INS,
        &.{"y"},
        src_i8.ROWS_NAX_I8_SINGLE_SOURCE,
        ROWS_NAX_FRAGS,
    );
    const ov = try kernels.applyOuts(s, kernel, &.{ x, trellis, suh, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    if (nsplit == 1) {
        const whole = y;
        y = mlx.mlx_array_new();
        return whole;
    }
    const l: RowsLaunch = .{ .in_dim = in_dim, .out_dim = out_dim, .rows = rows, .groups = groups, .n = rate.n, .out_dt = out_dt };
    return rowsFinish(s, y, svh, l, nsplit, @splat(out_dim), null);
}

/// Fused single-pass row-1..32 FP16/BF16 NAX baseline (`8` SGs `32x16x16`) to separate 2x weight reuse from INT8 NAX.
pub fn projectRowsNax32(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    nsplit_opt: ?c_int,
) anyerror!mlx.mlx_array {
    if (comptime trellis_call.remote) return trellis_call.call("project_rows_i8_projectRowsNax32", .{s, x, trellis, suh, svh, nsplit_opt});
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or !(ts.len == 3 or ts.len == 4)) return error.BadTrellisShape;
    if (mlx.mlx_array_dtype(trellis) != .uint16 or !kernels.gemmNaxOn()) return error.BadTrellisShape;
    const out_dt = mlx.mlx_array_dtype(x);
    switch (out_dt) {
        .float16, .bfloat16, .float32 => {},
        else => return error.BadTrellisShape,
    }
    const groups: c_int = if (ts.len == 4) ts[0] else 1;
    if (groups < 1 or @rem(xs[0], groups) != 0) return error.BadTrellisShape;
    const rows = @divExact(xs[0], groups);
    const in_dim = xs[1];
    const out_tiles = ts[ts.len - 2];
    if (rows < 1 or rows > ROW32_I8_MAX or in_dim <= 0 or @rem(in_dim, 128) != 0 or ts[ts.len - 3] * 16 != in_dim or out_tiles <= 0 or @rem(out_tiles, 8) != 0) return error.BadTrellisShape;
    const out_dim = out_tiles * 16;
    if (mlx.mlx_array_dtype(suh) != .float16 or mlx.mlx_array_size(suh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(in_dim))) return error.BadTrellisShape;
    if (mlx.mlx_array_dtype(svh) != .float16 or mlx.mlx_array_size(svh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(out_dim))) return error.BadTrellisShape;
    const rate = try kernels.packedRate(ts[ts.len - 1]);
    const kb_tot = @divExact(in_dim, 128);
    const nsplit = nsplit_opt orelse row32AutoNsplit(in_dim, out_dim, groups);
    if (nsplit < 1 or nsplit > kb_tot) return error.BadTrellisShape;
    const key = Row32F16Key{ .in_dim = in_dim, .out_dim = out_dim, .rows = rows, .groups = groups, .nsplit = nsplit, .n = rate.n, .out_dt = out_dt };
    const cfg = rows_nax_32_cfgs.get(key) orelse blk: {
        const c = try buildRow32F16Cfg(key);
        rows_nax_32_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = try kernel_src.codebookKernelWith(
        &rows_nax_32_kernel,
        kernels.activeDecode().effectiveForRate(rate),
        "sushi_trellis_rows_nax_32",
        &ROWS_INS,
        &.{"y"},
        ROWS_NAX_32_SOURCE,
        ROWS_NAX_FRAGS,
    );
    const ov = try kernels.applyOuts(s, kernel, &.{ x, trellis, suh, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    if (nsplit == 1) {
        const whole = y;
        y = mlx.mlx_array_new();
        return whole;
    }
    const l: RowsLaunch = .{ .in_dim = in_dim, .out_dim = out_dim, .rows = rows, .groups = groups, .n = rate.n, .out_dt = out_dt };
    return rowsFinish(s, y, svh, l, nsplit, @splat(out_dim), null);
}

/// Pre-prepared row-1..32 FP16/BF16 NAX baseline (`prepareIndexed` -> `8` SGs `32x16x16` + fused epilogue).
pub fn projectRowsNax32Prepared(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    nsplit_opt: ?c_int,
) anyerror!mlx.mlx_array {
    if (comptime trellis_call.remote) return trellis_call.call("project_rows_i8_projectRowsNax32Prepared", .{s, x, trellis, suh, svh, nsplit_opt});
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or !(ts.len == 3 or ts.len == 4)) return error.BadTrellisShape;
    if (mlx.mlx_array_dtype(trellis) != .uint16 or !kernels.gemmNaxOn()) return error.BadTrellisShape;
    const out_dt = mlx.mlx_array_dtype(x);
    switch (out_dt) {
        .float16, .bfloat16, .float32 => {},
        else => return error.BadTrellisShape,
    }
    const groups: c_int = if (ts.len == 4) ts[0] else 1;
    if (groups < 1 or @rem(xs[0], groups) != 0) return error.BadTrellisShape;
    const rows = @divExact(xs[0], groups);
    const in_dim = xs[1];
    const out_tiles = ts[ts.len - 2];
    if (rows < 1 or rows > ROW32_I8_MAX or in_dim <= 0 or @rem(in_dim, 128) != 0 or ts[ts.len - 3] * 16 != in_dim or out_tiles <= 0 or @rem(out_tiles, 8) != 0) return error.BadTrellisShape;
    const out_dim = out_tiles * 16;
    if (mlx.mlx_array_dtype(suh) != .float16 or mlx.mlx_array_size(suh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(in_dim))) return error.BadTrellisShape;
    if (mlx.mlx_array_dtype(svh) != .float16 or mlx.mlx_array_size(svh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(out_dim))) return error.BadTrellisShape;
    const rate = try kernels.packedRate(ts[ts.len - 1]);
    const kb_tot = @divExact(in_dim, 128);
    const nsplit = nsplit_opt orelse row32AutoNsplit(in_dim, out_dim, groups);
    if (nsplit < 1 or nsplit > kb_tot) return error.BadTrellisShape;
    const sl = try getRow32Slots(s, groups, rows);
    defer if (sl.owned) {
        _ = mlx.mlx_array_free(sl.arr);
    };
    const prep = try kernels.prepareIndexed(s, x, suh, sl.arr);
    defer _ = mlx.mlx_array_free(prep);
    const key = Row32F16Key{ .in_dim = in_dim, .out_dim = out_dim, .rows = rows, .groups = groups, .nsplit = nsplit, .n = rate.n, .out_dt = out_dt };
    const cfg = rows_nax_32_prep_cfgs.get(key) orelse blk: {
        const c = try buildRow32F16Cfg(key);
        rows_nax_32_prep_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = try kernel_src.codebookKernelWith(
        &rows_nax_32_prep_kernel,
        kernels.activeDecode().effectiveForRate(rate),
        "sushi_trellis_rows_nax_32_prep",
        &.{ "x", "trellis", "svh" },
        &.{"y"},
        ROWS_NAX_32_PREPARED_SOURCE,
        ROWS_NAX_FRAGS,
    );
    const ov = try kernels.applyOuts(s, kernel, &.{ prep, trellis, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    if (nsplit == 1) {
        const whole = y;
        y = mlx.mlx_array_new();
        return whole;
    }
    const l: RowsLaunch = .{ .in_dim = in_dim, .out_dim = out_dim, .rows = rows, .groups = groups, .n = rate.n, .out_dt = out_dt };
    return rowsFinish(s, y, svh, l, nsplit, @splat(out_dim), null);
}
