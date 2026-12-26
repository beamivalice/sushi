//! EXL3 multi-row finish-stage kernels and caches (plain, dynamic, RMS, RMS+KV-ring, RoPE, row-major, HC expand).
const mlx = @import("tensor_host").tensor;
const host_side = @import("host_side.zig");
const kernel_src = @import("kernel_source.zig");
const kernels = @import("expert_trellis_kernels.zig");
const sources = @import("sushi_trellis_sources");
const policy = sources.policy;
const src = sources.project_rows_source;
const types = @import("types.zig");

const RowsGeom = policy.RowsGeom;
const RowsLaunch = types.RowsLaunch;
const rowsFolds = policy.rowsFolds;

const ROWS_HELPERS = src.ROWS_HELPERS;
const ROWS_RING_HELPERS = src.ROWS_RING_HELPERS;
const ROWS_FINISH_SOURCE = src.ROWS_FINISH_SOURCE;
const ROWS_FINISH_THRU_SOURCE = src.ROWS_FINISH_THRU_SOURCE;
const ROWS_FINISH_DYN_SOURCE = src.ROWS_FINISH_DYN_SOURCE;
const ROWS_FINISH_RMS_SOURCE = src.ROWS_FINISH_RMS_SOURCE;
const ROWS_FINISH_RMS_THRU_SOURCE = src.ROWS_FINISH_RMS_THRU_SOURCE;
const ROWS_FINISH_RMS_RING_SOURCE = src.ROWS_FINISH_RMS_RING_SOURCE;
const ROWS_FINISH_RMS_RING_IP_SOURCE = src.ROWS_FINISH_RMS_RING_IP_SOURCE;
const ROWS_FINISH_ROPE_SOURCE = src.ROWS_FINISH_ROPE_SOURCE;
const ROWS_FINISH_ROW_MAJOR_SOURCE = src.ROWS_FINISH_ROW_MAJOR_SOURCE;
const ROWS_FINISH_EXPAND_SOURCE = src.ROWS_FINISH_EXPAND_SOURCE;

pub const RowsFinishKey = struct { out_dim: c_int, rows: c_int, groups: c_int, nsplit: c_int, out_dt: mlx.mlx_dtype, bounds: [3]c_int, thru: bool = false };

var rows_finish_cfgs: kernel_src.CfgCache(RowsFinishKey, 256) = .{};
var rows_finish_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rows_finish_thru_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rows_finish_dyn_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rows_finish_dyn_cfgs: kernel_src.CfgCache(RowsFinishKey, 64) = .{};

const RowsFinishRmsKey = struct { out_dim: c_int, rows: c_int, nsplit: c_int, out_dt: mlx.mlx_dtype, bounds: [3]c_int, norm: c_int, thru: bool = false };

/// A stacked shape at each of its decode widths.
var rows_finish_rms_cfgs: kernel_src.CfgCache(RowsFinishRmsKey, 64) = .{};

var rows_finish_rms_kernel: ?mlx.mlx_fast_metal_kernel = null;

var rows_finish_rms_thru_kernel: ?mlx.mlx_fast_metal_kernel = null;

const RowsFinishRmsRingKey = struct { out_dim: c_int, rows: c_int, nsplit: c_int, out_dt: mlx.mlx_dtype, norm: c_int, kv_dim: c_int, rd: c_int, qat: bool, cap: c_int };

var rows_finish_rms_ring_cfgs: kernel_src.CfgCache(RowsFinishRmsRingKey, 32) = .{};

var rows_finish_rms_ring_kernel: ?mlx.mlx_fast_metal_kernel = null;

var rows_finish_rms_ring_ip_cfgs: kernel_src.CfgCache(RowsFinishRmsRingKey, 32) = .{};

var rows_finish_rms_ring_ip_kernel: ?mlx.mlx_fast_metal_kernel = null;

const RowsFinishRopeKey = struct { out_dim: c_int, rows: c_int, nsplit: c_int, out_dt: mlx.mlx_dtype, hd: c_int, rd: c_int };

var rows_finish_rope_cfgs: kernel_src.CfgCache(RowsFinishRopeKey, 64) = .{};

var rows_finish_rope_kernel: ?mlx.mlx_fast_metal_kernel = null;

const RowsFinishExpandKey = struct { out_dim: c_int, rows: c_int, nsplit: c_int, out_dt: mlx.mlx_dtype, hc: c_int };

var rows_finish_expand_cfgs: kernel_src.CfgCache(RowsFinishExpandKey, 64) = .{};

var rows_finish_expand_kernel: ?mlx.mlx_fast_metal_kernel = null;

var rows_finish_row_major_cfgs: kernel_src.CfgCache(RowsFinishKey, 64) = .{};

var rows_finish_row_major_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// The first columns of a stacked launch's output to leave rms-normed: `w` `[cols]` in the output's dtype, `eps` an
/// f32 array whose first value is the norm's epsilon.
pub const Norm = types.Norm;

/// Whether `launchRowsNormed` serves `l` under `g` with `bounds` and `norm`: a one-bank launch with a finish, its row
/// one threadgroup wide, the normed columns its first segment, in `w`'s dtype.
pub fn normedFits(l: RowsLaunch, g: RowsGeom, bounds: [3]c_int, norm: Norm) bool {
    const wdt = mlx.mlx_array_dtype(norm.w);
    const w_ok = if (l.thru) wdt == .bfloat16 or wdt == .float32 else wdt == l.out_dt;
    return l.groups == 1 and !rowsFolds(g) and l.out_dim <= 4096 and norm.cols >= 128 and @rem(norm.cols, 128) == 0 and norm.cols <= bounds[0] and
        w_ok and mlx.mlx_array_size(norm.w) == @as(usize, @intCast(norm.cols)) and norm.cols == @min(bounds[0], l.out_dim);
}

/// `rowsFinish` with rms-norm folded into the first `norm.cols` columns (`sushi_trellis_rows_finish_rms[_thru]`).
pub fn rowsFinishRms(s: mlx.mlx_stream, part: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, nsplit: c_int, bounds: [3]c_int, norm: Norm) !mlx.mlx_array {
    const fkey = RowsFinishRmsKey{ .out_dim = l.out_dim, .rows = l.rows, .nsplit = nsplit, .out_dt = l.out_dt, .bounds = bounds, .norm = norm.cols, .thru = l.thru };
    const fcfg = rows_finish_rms_cfgs.get(fkey) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const threads = @divExact(l.out_dim, 4);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ l.rows, l.out_dim }, 2, l.out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", l.out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, threads, l.rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, threads, 1, 1));
        inline for (.{ "ODIM", "ROWS", "NSPLIT", "NORM" }, .{ l.out_dim, l.rows, nsplit, norm.cols }) |name, v| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, v));
        inline for (.{ "SB1", "SB2", "SB3" }, 0..) |name, i| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, bounds[i]));
        rows_finish_rms_cfgs.put(fkey, c);
        break :blk c;
    };
    const fk = if (l.thru)
        try kernels.getNamedKernel(&rows_finish_rms_thru_kernel, "sushi_trellis_rows_finish_rms_thru", &.{ "part", "svh", "w", "eps" }, &.{"y"}, ROWS_FINISH_RMS_THRU_SOURCE, ROWS_HELPERS)
    else
        try kernels.getNamedKernel(&rows_finish_rms_kernel, "sushi_trellis_rows_finish_rms", &.{ "part", "svh", "w", "eps" }, &.{"y"}, ROWS_FINISH_RMS_SOURCE, ROWS_HELPERS);
    const ov = try kernels.applyOuts(s, fk, &.{ part, svh, norm.w, norm.eps }, fcfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

/// Tail-RoPE parameters for a query projection (`wq_b`): `hd` head dim (multiple of 128), `rd` rotated tail (multiple
/// of 32), `freqs` `[rd/2]` f32, `pos` `[rows]` i32.
pub const Rope = types.Rope;

/// Ring-update parameters for `launchRowsNormedRing`: norms + tail-rotates (+ optional fp8 QAT) the `kv` segment
/// right after `norm.cols` and writes it into `ring` `[cap, kv_dim]` in the same finish dispatch.
/// When `qout_in_place` is set on the Cooler engine stream, writes `qout` and updates `ring` in place with zero copy.
pub const KvRing = types.KvRing;

pub const NormedRingOut = types.NormedRingOut;

/// A witnessed normed+KV-ring launch plan (`launchRowsNormedRingPlanned` / `rowsFinishRmsRing`);
/// only `fitNormedRing` constructs one.
pub const NormedRingPlan = struct {
    l: RowsLaunch,
    g: RowsGeom,
    bounds: [3]c_int,
    norm: Norm,
    kr: KvRing,
    threads: c_int,
    ip_threads: c_int,
    row_vecs: c_int,
    ctgs: c_int,
};

/// Pure dimension and threadgroup-memory contract for `fitNormedRing` (independent of MLX array handles).
pub fn normedRingDimsFit(l: RowsLaunch, g: RowsGeom, bounds: [3]c_int, norm_cols: c_int, kv_dim: c_int, rd: c_int, cap: c_int) bool {
    if (l.thru or l.groups != 1 or rowsFolds(g)) return false;
    if (l.out_dt != .float16 and l.out_dt != .bfloat16 and l.out_dt != .float32) return false;
    if ((g.tgrp != 1 and g.tgrp != 2 and g.tgrp != 4) or g.tgrp * g.kph > 32) return false;
    // K loops step `2 * KPH` (NAX: `UNR * KPH`) tiles over 8-tile (128-element) chunk blocks: `KPH` must divide 4.
    if (g.kph != 1 and g.kph != 2 and g.kph != 4) return false;
    if ((g.nax or g.smat) and g.tgrp != 4) return false;
    if (l.rows < 1 or l.rows > policy.geomRowsMax(g)) return false;
    if (l.out_dim <= 0 or l.out_dim > 4096 or @rem(l.out_dim, 128) != 0) return false;
    if (g.nsplit < 1 or l.in_dim <= 0 or @rem(l.in_dim, g.nsplit * 128) != 0) return false;
    if (g.chunk < 128 or @rem(g.chunk, 128) != 0 or @as(i64, l.rows) * @as(i64, g.chunk) > policy.ROWS_TG_BYTES / 2) return false;
    if (norm_cols < 128 or @rem(norm_cols, 128) != 0 or bounds[0] != norm_cols or bounds[1] != l.out_dim or bounds[2] != l.out_dim) return false;
    if (l.out_dim != norm_cols + kv_dim or kv_dim < 128 or kv_dim > 2048 or @rem(kv_dim, 128) != 0) return false;
    if (rd <= 0 or @rem(rd, 4) != 0 or rd > kv_dim or cap < l.rows) return false;
    const elem_bytes: c_int = if (l.out_dt == .float32) 4 else 2;
    return @rem(kv_dim * elem_bytes, 16) == 0;
}

/// Validates `l`, `g`, `bounds`, `norm`, and `kr` and returns a witnessed `NormedRingPlan`,
/// or null if `rowsFinishRmsRing` cannot serve them.
pub fn fitNormedRing(l: RowsLaunch, g: RowsGeom, bounds: [3]c_int, norm: Norm, kr: KvRing) ?NormedRingPlan {
    if (!normedFits(l, g, bounds, norm)) return null;
    if (!normedRingDimsFit(l, g, bounds, norm.cols, kr.kv_dim, kr.rd, kr.cap)) return null;
    if (mlx.mlx_array_dtype(kr.kw) != l.out_dt or mlx.mlx_array_dtype(kr.ring) != l.out_dt) return null;
    if (mlx.mlx_array_dtype(kr.freqs) != .float32 or mlx.mlx_array_dtype(kr.pos) != .int32) return null;
    const threads = @divExact(l.out_dim, 4);
    const ip_threads = @divExact(@max(norm.cols, kr.kv_dim), 4);
    const elem_bytes: c_int = if (l.out_dt == .float32) 4 else 2;
    const row_vecs = @divExact(kr.kv_dim * elem_bytes, 16);
    const ctgs = @divFloor(kr.cap * row_vecs + threads - 1, threads);
    return .{
        .l = l,
        .g = g,
        .bounds = bounds,
        .norm = norm,
        .kr = kr,
        .threads = threads,
        .ip_threads = ip_threads,
        .row_vecs = row_vecs,
        .ctgs = ctgs,
    };
}

pub fn normedRingFits(l: RowsLaunch, g: RowsGeom, bounds: [3]c_int, norm: Norm, kr: KvRing) bool {
    return fitNormedRing(l, g, bounds, norm, kr) != null;
}

pub fn rowsFinishRmsRing(s: mlx.mlx_stream, part: mlx.mlx_array, svh: mlx.mlx_array, plan: NormedRingPlan) !NormedRingOut {
    const l = plan.l;
    const nsplit = plan.g.nsplit;
    const norm = plan.norm;
    const kr = plan.kr;
    const threads = plan.threads;
    const ip_threads = plan.ip_threads;
    const ctgs = plan.ctgs;
    const fkey = RowsFinishRmsRingKey{ .out_dim = l.out_dim, .rows = l.rows, .nsplit = nsplit, .out_dt = l.out_dt, .norm = norm.cols, .kv_dim = kr.kv_dim, .rd = kr.rd, .qat = kr.qat, .cap = kr.cap };
    if (kr.qout_in_place.ctx != null) {
        const fcfg_ip = rows_finish_rms_ring_ip_cfgs.get(fkey) orelse blk: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ l.rows, norm.cols }, 2, l.out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ kr.cap, kr.kv_dim }, 2, l.out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", l.out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 2 * l.rows * ip_threads, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, ip_threads, 1, 1));
            inline for (.{ "ODIM", "ROWS", "NSPLIT", "NORM", "KV_D", "RD", "QAT", "CAP" }, .{ l.out_dim, l.rows, nsplit, norm.cols, kr.kv_dim, kr.rd, @as(c_int, @intFromBool(kr.qat)), kr.cap }) |name, v|
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, v));
            rows_finish_rms_ring_ip_cfgs.put(fkey, c);
            break :blk c;
        };
        const fk_ip = try kernels.getNamedKernel(&rows_finish_rms_ring_ip_kernel, "sushi_trellis_rows_finish_rms_ring_ip", &.{ "part", "svh", "w", "eps", "kw", "freqs", "pos" }, &.{ "qout", "rout" }, ROWS_FINISH_RMS_RING_IP_SOURCE, ROWS_RING_HELPERS);
        const ins = [_]mlx.mlx_array{ part, svh, norm.w, norm.eps, kr.kw, kr.freqs, kr.pos };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        if (host_side.applyInPlace(fk_ip, iv, fcfg_ip, s, &.{ kr.qout_in_place, kr.ring })) |rc| {
            try mlx.check(rc);
            return .{ .q = kr.qout_in_place, .ring = kr.ring, .in_place = true };
        }
    }
    const fcfg = rows_finish_rms_ring_cfgs.get(fkey) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ l.rows, norm.cols }, 2, l.out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ kr.cap, kr.kv_dim }, 2, l.out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", l.out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, (l.rows + ctgs) * threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, threads, 1, 1));
        inline for (.{ "ODIM", "ROWS", "NSPLIT", "NORM", "KV_D", "RD", "QAT" }, .{ l.out_dim, l.rows, nsplit, norm.cols, kr.kv_dim, kr.rd, @as(c_int, @intFromBool(kr.qat)) }) |name, v|
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, v));
        rows_finish_rms_ring_cfgs.put(fkey, c);
        break :blk c;
    };
    const fk = try kernels.getNamedKernel(&rows_finish_rms_ring_kernel, "sushi_trellis_rows_finish_rms_ring", &.{ "part", "svh", "w", "eps", "kw", "freqs", "pos", "ring" }, &.{ "qout", "rout" }, ROWS_FINISH_RMS_RING_SOURCE, ROWS_RING_HELPERS);
    const ov = try kernels.applyOuts(s, fk, &.{ part, svh, norm.w, norm.eps, kr.kw, kr.freqs, kr.pos, kr.ring }, fcfg, 2);
    defer _ = mlx.mlx_vector_array_free(ov);
    var qout = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(qout);
    var rout = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(rout);
    try mlx.check(mlx.mlx_vector_array_get(&qout, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&rout, ov, 1));
    return .{ .q = qout, .ring = rout, .in_place = false };
}

pub fn ropeDimsFit(out_dim: c_int, rp: Rope) bool {
    if (rp.hd < 128 or @rem(rp.hd, 128) != 0 or @rem(out_dim, rp.hd) != 0) return false;
    if (rp.rd <= 0 or @rem(rp.rd, 32) != 0 or rp.rd > rp.hd) return false;
    if (mlx.mlx_array_dtype(rp.freqs) != .float32 or mlx.mlx_array_dtype(rp.pos) != .int32) return false;
    return true;
}

/// `rowsFinish` with tail RoPE folded into the output store (`sushi_trellis_rows_finish_rope`).
pub fn rowsFinishRope(s: mlx.mlx_stream, part: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, nsplit: c_int, rp: Rope) !mlx.mlx_array {
    const fkey = RowsFinishRopeKey{ .out_dim = l.out_dim, .rows = l.rows, .nsplit = nsplit, .out_dt = l.out_dt, .hd = rp.hd, .rd = rp.rd };
    const fcfg = rows_finish_rope_cfgs.get(fkey) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ l.rows, l.out_dim }, 2, l.out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", l.out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(l.out_dim, 128) * 32, l.rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        inline for (.{ "ODIM", "NSPLIT", "HD", "RD" }, .{ l.out_dim, nsplit, rp.hd, rp.rd }) |name, v|
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, v));
        rows_finish_rope_cfgs.put(fkey, c);
        break :blk c;
    };
    const fk = try kernels.getNamedKernel(&rows_finish_rope_kernel, "sushi_trellis_rows_finish_rope", &.{ "part", "svh", "freqs", "pos" }, &.{"y"}, ROWS_FINISH_ROPE_SOURCE, ROWS_HELPERS);
    const ov = try kernels.applyOuts(s, fk, &.{ part, svh, rp.freqs, rp.pos }, fcfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

/// The streams a one-bank launch's row is expanded into by its finish: `x` `[rows, hc, out]` in the output's dtype,
/// `post` `[rows, hc]` and `comb` `[rows, hc, hc]` in f32. The launch then gives `[rows, hc, out]`.
pub const Expand = types.Expand;

/// Most streams a finish expands into.
pub const EXPAND_MAX_HC: c_int = 8;

/// The partials `part` of a bank launch that has a finish (`launchRowsParts`), finished with the banks side by side in
/// each row: `[rows, groups * out]`, the transpose of the bank-major rows without its copy.
pub fn rowsFinishRowMajor(s: mlx.mlx_stream, part: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, nsplit: c_int) !mlx.mlx_array {
    const bounds: [3]c_int = @splat(l.out_dim);
    const key = RowsFinishKey{ .out_dim = l.out_dim, .rows = l.rows, .groups = l.groups, .nsplit = nsplit, .out_dt = l.out_dt, .bounds = bounds };
    const cfg = rows_finish_row_major_cfgs.get(key) orelse blk: {
        const c = try buildFinishCfg(l, nsplit, bounds, null);
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GRP", l.groups));
        rows_finish_row_major_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = try kernels.getNamedKernel(&rows_finish_row_major_kernel, "sushi_trellis_rows_finish_row_major", &.{ "part", "svh" }, &.{"y"}, ROWS_FINISH_ROW_MAJOR_SOURCE, ROWS_HELPERS);
    const ov = try kernels.applyOuts(s, kernel, &.{ part, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_vector_array_get(&flat, ov, 0));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_reshape(&y, flat, &[_]c_int{ l.rows, l.groups * l.out_dim }, 2, s));
    return y;
}

/// An expand a launch's finish serves; only `fitExpand` makes one.
pub const Fitted = struct { e: Expand, hc: c_int };

/// `e` fitted to `(rows, out_dim, out_dt)` (independent of `RowsGeom`, shared by `fitExpand` and row-32 INT8).
pub fn fitExpandDims(rows: c_int, out_dim: c_int, out_dt: mlx.mlx_dtype, e: Expand) ?Fitted {
    const xs = mlx.getShape(e.x);
    if (xs.len != 3 or xs[0] != rows or xs[1] < 1 or xs[1] > EXPAND_MAX_HC or xs[2] != out_dim or mlx.mlx_array_dtype(e.x) != out_dt) return null;
    if (mlx.mlx_array_dtype(e.post) != .float32 or mlx.mlx_array_dtype(e.comb) != .float32) return null;
    return .{ .e = e, .hc = xs[1] };
}

/// `e` as the finish of `l` under `g` expands into it, or null where it cannot: a one-bank launch with a finish, in
/// the streams' dtype and shape.
pub fn fitExpand(l: RowsLaunch, g: RowsGeom, e: Expand) ?Fitted {
    if (l.groups != 1 or rowsFolds(g)) return null;
    return fitExpandDims(l.rows, l.out_dim, l.out_dt, e);
}

/// The partials `part` of the launch `f` was fitted to, finished into its streams.
pub fn rowsFinishExpand(s: mlx.mlx_stream, part: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, nsplit: c_int, f: Fitted) !mlx.mlx_array {
    const hc = f.hc;
    const e = f.e;
    const key = RowsFinishExpandKey{ .out_dim = l.out_dim, .rows = l.rows, .nsplit = nsplit, .out_dt = l.out_dt, .hc = hc };
    const cfg = rows_finish_expand_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ l.rows, hc, l.out_dim }, 3, l.out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", l.out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(l.out_dim, 128) * 32, l.rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", l.out_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSPLIT", nsplit));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC", hc));
        rows_finish_expand_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = try kernels.getNamedKernel(&rows_finish_expand_kernel, "sushi_trellis_rows_finish_expand", &.{ "part", "svh", "x", "post", "comb" }, &.{"y"}, ROWS_FINISH_EXPAND_SOURCE, ROWS_HELPERS);
    const ov = try kernels.applyOuts(s, kernel, &.{ part, svh, e.x, e.post, e.comb }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

pub fn buildFinishCfg(l: RowsLaunch, nsplit: c_int, bounds: [3]c_int, tmpl_rows: ?c_int) !mlx.mlx_fast_metal_kernel_config {
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ l.groups * l.rows, l.out_dim }, 2, l.out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", if (l.thru) .bfloat16 else l.out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(l.out_dim, 128) * 32, l.rows, l.groups));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", l.out_dim));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS", tmpl_rows orelse l.rows));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSPLIT", nsplit));
    inline for (.{ "SB1", "SB2", "SB3" }, 0..) |name, i| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, bounds[i]));
    return c;
}

pub fn rowsFinish(s: mlx.mlx_stream, part: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, nsplit: c_int, bounds: [3]c_int, pin: ?mlx.mlx_fast_metal_kernel_config) !mlx.mlx_array {
    const key = RowsFinishKey{ .out_dim = l.out_dim, .rows = l.rows, .groups = l.groups, .nsplit = nsplit, .out_dt = l.out_dt, .bounds = bounds, .thru = l.thru };
    const cfg = pin orelse rows_finish_cfgs.get(key) orelse blk: {
        const c = try buildFinishCfg(l, nsplit, bounds, null);
        rows_finish_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = if (l.thru)
        try kernels.getNamedKernel(&rows_finish_thru_kernel, "sushi_trellis_rows_finish_thru", &.{ "part", "svh" }, &.{"y"}, ROWS_FINISH_THRU_SOURCE, ROWS_HELPERS)
    else
        try kernels.getNamedKernel(&rows_finish_kernel, "sushi_trellis_rows_finish", &.{ "part", "svh" }, &.{"y"}, ROWS_FINISH_SOURCE, ROWS_HELPERS);
    const ov = try kernels.applyOuts(s, kernel, &.{ part, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

pub fn rowsFinishDyn(s: mlx.mlx_stream, part: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, nsplit: c_int, bounds: [3]c_int, tmpl_rows: c_int) !mlx.mlx_array {
    const fkey = RowsFinishKey{ .out_dim = l.out_dim, .rows = l.rows, .groups = l.groups, .nsplit = nsplit, .out_dt = l.out_dt, .bounds = bounds };
    const fcfg = rows_finish_dyn_cfgs.get(fkey) orelse blk: {
        const c = try buildFinishCfg(l, nsplit, bounds, tmpl_rows);
        rows_finish_dyn_cfgs.put(fkey, c);
        break :blk c;
    };
    const fk = try kernels.getNamedKernel(&rows_finish_dyn_kernel, "sushi_trellis_rows_finish_dyn", &.{ "part", "svh" }, &.{"y"}, ROWS_FINISH_DYN_SOURCE, ROWS_HELPERS);
    const fv = try kernels.applyOuts(s, fk, &.{ part, svh }, fcfg, 1);
    defer _ = mlx.mlx_vector_array_free(fv);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, fv, 0));
    return out;
}
