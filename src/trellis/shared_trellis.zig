//! A shared expert stored as trellis banks (a stacked gate/up and a down, the trunk's dense linears) as the parts
//! `fuse.zig` lays beside a routed chain's pair and fused-mid down launches. Each part is the multi-row NAX kernel of
//! `project_rows.zig` with its own k split, so a linear's partial sums are the bytes of its own launch; what its two
//! finish dispatches did moves into the neighbour that reads the partials: the SwiGLU mid is built from the gate/up
//! partials while the down kernel prepares its input, and the finish reduce sums the down partials.
const std = @import("std");
const mlx = @import("tensor_host").tensor;
const sources = @import("sushi_trellis_sources");
const exl3 = sources.format;
const kernels = @import("expert_trellis_kernels.zig");
const kernel_src = @import("kernel_source.zig");
const project_rows = @import("project_rows.zig");
const fuse = @import("fuse.zig");
const types = @import("types.zig");

/// `gate_up` stacks the gate (columns below the half) and the up; `down` maps the half back to the hidden width.
pub const Banks = types.SharedTrellisBanks;

pub const Geo = types.SharedTrellisGeo;

fn isF16(a: mlx.mlx_array, size: c_int) bool {
    return a.ctx != null and mlx.mlx_array_dtype(a) == .float16 and mlx.mlx_array_size(a) == @as(usize, @intCast(size));
}

/// What the parts serve for `rows` rows of `hidden`-wide inputs, or null: NAX or SIMD `smat` launches
/// (`tgrp = 4`, 128 threads, `kph = 1`) with a k split on both linears, every bank on the 128 grid.
pub fn geometry(b: Banks, hidden: c_int, rows: c_int) ?Geo {
    if (b.gate_up.trellis.ctx == null or b.down.trellis.ctx == null) return null;
    const gs = mlx.getShape(b.gate_up.trellis);
    const ds = mlx.getShape(b.down.trellis);
    if (gs.len != 4 or ds.len != 4 or gs[0] != 1 or ds[0] != 1) return null;
    if (mlx.mlx_array_dtype(b.gate_up.trellis) != .uint16 or mlx.mlx_array_dtype(b.down.trellis) != .uint16) return null;
    const both = gs[2] * 16;
    if (@mod(hidden, 128) != 0 or gs[1] * 16 != hidden or @mod(both, 256) != 0 or ds[2] * 16 != hidden) return null;
    const width = @divExact(both, 2);
    if (ds[1] * 16 != width) return null;
    if (!isF16(b.gate_up.suh, 2 * hidden) or !isF16(b.gate_up.svh, both) or !isF16(b.down.suh, width) or !isF16(b.down.svh, hidden)) return null;
    b.dec.requireTable() catch return null;
    const n_gu = (kernels.packedRate(gs[3]) catch return null).n;
    const n_dn = (kernels.packedRate(ds[3]) catch return null).n;
    const nax = kernels.gemmNaxOn();
    const gu = project_rows.rowsGeometryArm(hidden, both, rows, 1, gs[3], nax, !nax);
    const dn = project_rows.rowsGeometryArm(width, hidden, rows, 1, ds[3], nax, !nax);
    for ([_]project_rows.RowsGeom{ gu, dn }) |g| if ((!g.nax and !g.smat) or g.tgrp != 4 or g.kph != 1 or g.nsplit < 2) return null;
    if (gu.nax != dn.nax or gu.smat != dn.smat) return null;
    return .{ .hidden = hidden, .width = width, .gu = gu, .dn = dn, .n_gu = n_gu, .n_dn = n_dn, .dec = b.dec };
}

fn codecHeader(alloc: std.mem.Allocator, dec: exl3.Decode) ![:0]const u8 {
    return kernel_src.codebookHeader(alloc, dec, false, "", "");
}

fn ints(alloc: std.mem.Allocator, g: project_rows.RowsGeom, in_dim: c_int, out_dim: c_int, bound: c_int, rows: c_int, n: u32, extra: []const fuse.IntArg) ![]const fuse.IntArg {
    const out = try alloc.alloc(fuse.IntArg, 16 + extra.len);
    const base = [_]fuse.IntArg{
        .{ .name = "IDIM", .value = in_dim },
        .{ .name = "ODIM", .value = out_dim },
        .{ .name = "ROWS", .value = rows },
        .{ .name = "GROUPS", .value = 1 },
        .{ .name = "TGRP", .value = g.tgrp },
        .{ .name = "KPH", .value = g.kph },
        .{ .name = "NSPLIT", .value = g.nsplit },
        .{ .name = "CHUNK", .value = g.chunk },
        .{ .name = "FOLD", .value = 0 },
        .{ .name = "NHW", .value = @intCast(n) },
        .{ .name = "SB1", .value = bound },
        .{ .name = "SB2", .value = out_dim },
        .{ .name = "SB3", .value = out_dim },
        .{ .name = "UNR", .value = g.unr },
        .{ .name = "R32", .value = @intFromBool(g.r32) },
        .{ .name = "SW", .value = @intFromBool(g.sw) },
    };
    @memcpy(out[0..16], &base);
    @memcpy(out[16..], extra);
    return out;
}

/// The kernels write partials only, so the output type their folded branch names never stores.
pub const OUT_TYPE = sources.shared_trellis.OUT_TYPE;
pub const MID_HEADER = sources.shared_trellis.MID_HEADER;
/// The down kernel (NAX), preparing its input from the gate/up partials instead of reading it.
pub const DOWN_SOURCE = sources.shared_trellis.DOWN_SOURCE;
/// The down kernel (pure-SIMD `simdgroup_matrix<half,8,8>`), preparing its input from the gate/up partials.
pub const DOWN_SIMD_SOURCE = sources.shared_trellis.DOWN_SIMD_SOURCE;

const SOURCE: [:0]const u8 = project_rows.ROWS_NAX_SOURCE;
const SIMD_SOURCE: [:0]const u8 = project_rows.ROWS_SMAT_SOURCE;

fn partialOut(alloc: std.mem.Allocator, g: project_rows.RowsGeom, rows: c_int, out_dim: c_int) ![]const fuse.Out {
    const outs = try alloc.alloc(fuse.Out, 1);
    outs[0] = .{ .shape = try alloc.dupe(c_int, &.{ rows * g.nsplit, out_dim }), .dtype = .float32 };
    return outs;
}

/// Threadgroups across the output: one per 128-wide block (four tile pairs on both NAX and SMAT).
fn tiles(out_dim: c_int) c_int {
    return @divExact(out_dim, 128);
}

/// Gate/up partials `[rows * nsplit, 2 * width]` f32 on `x` [rows, hidden]. A caller may add `extra_x` threadgroups
/// along the grid's x axis, which `prefix` (statements ending in an `else`) handles ahead of the kernel's own.
pub fn gateUpPart(alloc: std.mem.Allocator, geo: Geo, rows: c_int, extra_x: c_int, extra_ints: []const fuse.IntArg, prefix: []const u8) !fuse.Part {
    const both = 2 * geo.width;
    const g = geo.gu;
    const src = if (g.nax) SOURCE else SIMD_SOURCE;
    const frags = if (g.nax) project_rows.ROWS_NAX_FRAGS else project_rows.ROWS_SMAT_FRAGS;
    const body = try std.mem.concat(alloc, u8, &.{ prefix, "{\n", OUT_TYPE, src, "\n}\n" });
    const head = try std.mem.concat(alloc, u8, &.{ try codecHeader(alloc, geo.dec), frags });
    return .{
        .launch = .{ .tgs = .{ tiles(both) + extra_x, g.nsplit, 1 }, .threads = g.tgrp * g.kph * 32, .ints = try ints(alloc, g, geo.hidden, both, geo.width, rows, geo.n_gu, extra_ints), .outs = try partialOut(alloc, g, rows, both) },
        .body = body,
        .ins = &project_rows.ROWS_INS,
        .outs = &.{"y"},
        .header = head,
    };
}

/// Down partials `[rows * nsplit, hidden]` f32 from the gate/up partials `g1` of `gateUpPart`.
pub fn downPart(alloc: std.mem.Allocator, geo: Geo, rows: c_int) !fuse.Part {
    const g = geo.dn;
    const src = if (g.nax) DOWN_SOURCE else DOWN_SIMD_SOURCE;
    const frags = if (g.nax) project_rows.ROWS_NAX_FRAGS else project_rows.ROWS_SMAT_FRAGS;
    const body = try std.mem.concat(alloc, u8, &.{ OUT_TYPE, src });
    const head = try std.mem.concat(alloc, u8, &.{ try codecHeader(alloc, geo.dec), frags, MID_HEADER });
    const extra = [_]fuse.IntArg{ .{ .name = "GNSPLIT", .value = geo.gu.nsplit }, .{ .name = "GODIM", .value = 2 * geo.width }, .{ .name = "GWIDTH", .value = geo.width } };
    return .{
        .launch = .{ .tgs = .{ tiles(geo.hidden), g.nsplit, 1 }, .threads = g.tgrp * g.kph * 32, .ints = try ints(alloc, g, geo.width, geo.hidden, geo.hidden, rows, geo.n_dn, &extra), .outs = try partialOut(alloc, g, rows, geo.hidden) },
        .body = body,
        .ins = &.{ "x", "trellis", "suh", "svh", "g1", "g1svh", "sigmoid" },
        .outs = &.{"y"},
        .header = head,
    };
}

/// The pair launch's inputs of `gateUpPart`.
pub fn gateUpInputs(b: Banks, x: mlx.mlx_array, out: []mlx.mlx_array) []const mlx.mlx_array {
    out[0..4].* = .{ x, b.gate_up.trellis, b.gate_up.suh, b.gate_up.svh };
    return out[0..4];
}

/// The down launch's inputs of `downPart`: `partials` is the gate/up launch's output.
pub fn downInputs(b: Banks, x: mlx.mlx_array, partials: mlx.mlx_array, sigmoid: mlx.mlx_array, out: []mlx.mlx_array) []const mlx.mlx_array {
    out[0..7].* = .{ x, b.down.trellis, b.down.suh, b.down.svh, partials, b.gate_up.svh, sigmoid };
    return out[0..7];
}

/// The routed finish reduce with the shared down finish and the sigmoid-gated add: threadgroup `shv` holds the
/// shared expert's block as `rowsFinish` stored it, summed from the `SNSPLIT` partials by one idle simdgroup.
pub const REDUCE_SOURCE = sources.shared_trellis.REDUCE_SOURCE;

const ReduceKey = struct { out_dim: c_int, rows: c_int, topk: c_int, nsplit: c_int };

var reduce_cfgs: kernel_src.CfgCache(ReduceKey, 16) = .{};
var reduce_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// `y = sum_k score_k * routed_k + sigmoid(gate) * shared`, bf16 [rows, out_dim] (1-D at one row), with the shared
/// expert's down partials `spart` [rows * nsplit, out_dim] finished here through `ssvh`.
pub fn reduce(s: mlx.mlx_stream, inner: mlx.mlx_array, svh: mlx.mlx_array, slots: mlx.mlx_array, scores: mlx.mlx_array, out_dim: c_int, rows: c_int, topk: c_int, spart: mlx.mlx_array, ssvh: mlx.mlx_array, nsplit: c_int, gate: mlx.mlx_array) !mlx.mlx_array {
    if (topk < 1 or topk > kernels.REDUCE_MAX_TOPK) return error.TrellisTopkUnsupported;
    const key = ReduceKey{ .out_dim = out_dim, .rows = rows, .topk = topk, .nsplit = nsplit };
    const cfg = reduce_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const sh = if (rows == 1) [_]c_int{ out_dim, 0 } else [_]c_int{ rows, out_dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, if (rows == 1) 1 else 2, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32 * topk * @divExact(out_dim, 128), rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32 * topk, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", .bfloat16));
        inline for (.{ "ODIM", "TOPK", "SNSPLIT" }, .{ out_dim, topk, nsplit }) |name, v|
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, v));
        reduce_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "inner", "svh", "slots", "sc", "spart", "ssvh", "gate" };
    const kernel = try kernels.getNamedKernel(&reduce_kernel, "sushi_trellis_down_reduce_shared_trellis", &ins, &.{"y"}, REDUCE_SOURCE, project_rows.ROWS_HELPERS);
    const ov = try kernels.applyOuts(s, kernel, &.{ inner, svh, slots, scores, spart, ssvh, gate }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_vector_array_get(&a, ov, 0));
    return a;
}
