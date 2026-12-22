//! Qwen3.8-Flash-Next's shared expert as two 128-thread kernels for `fuse.zig`: gate, up and SwiGLU (with the
//! shared-expert gate logit in one more threadgroup), and the down projection. Each projection keeps the order MLX's
//! one-row affine8 qmv gives it (`qmv_fast` where K and N allow, `qmv` otherwise), which is also what the verify rows
//! kernels give every row; a grid row is an input row, so every row is the serial kernel's bytes.
const std = @import("std");
const mlx = @import("tensor_host").tensor;
const sources = @import("sushi_trellis_sources");
const fuse = @import("fuse.zig");
const kernels = @import("expert_trellis_kernels.zig");
const trellis = @import("shared_trellis.zig");
const types = @import("types.zig");

pub const Affine = types.RidersAffine;

/// The shared expert's banks (affine8, bf16 scales and biases, or `trellis` banks with the three affine ones unused),
/// the bf16 sigmoid table, and the shared-expert gate's one-output bank when the gate logit rides the gate/up launch
/// (null: the caller passes it to the reduce).
pub const Shared = types.RidersShared;

pub const Geometry = types.RidersGeometry;

pub const HEADER = sources.riders_gated.HEADER;
pub const GATE_UP = sources.riders_gated.GATE_UP;
pub const GATE_UP_LOGIT = sources.riders_gated.GATE_UP_LOGIT;
pub const DOWN = sources.riders_gated.DOWN;

fn ints(alloc: std.mem.Allocator, pairs: anytype) ![]const fuse.IntArg {
    const out = try alloc.alloc(fuse.IntArg, pairs.len);
    inline for (pairs, 0..) |p, i| out[i] = .{ .name = p[0], .value = p[1] };
    return out;
}

fn bf16Out(alloc: std.mem.Allocator, dims: []const c_int) !fuse.Out {
    return .{ .shape = try alloc.dupe(c_int, dims), .dtype = .bfloat16 };
}

fn isBf16(a: mlx.mlx_array) bool {
    return a.ctx != null and mlx.mlx_array_dtype(a) == .bfloat16;
}

/// The group size of an affine8 bank `[n, k / 4]` U32 with `[n, k / group]` bf16 scales and biases, or null.
fn affineGroup(a: Affine, k: c_int, n: c_int) ?c_int {
    if (a.weight.ctx == null or mlx.mlx_array_dtype(a.weight) != .uint32 or !isBf16(a.scales) or !isBf16(a.biases)) return null;
    const w = mlx.getShape(a.weight);
    const sc = mlx.getShape(a.scales);
    if (w.len != 2 or sc.len != 2 or w[0] != n or w[1] != @divExact(k, 4) or sc[0] != n or sc[1] <= 0 or !std.mem.eql(c_int, sc, mlx.getShape(a.biases))) return null;
    if (@mod(k, sc[1]) != 0) return null;
    const group = @divExact(k, sc[1]);
    return if (group == 64 or group == 128) group else null;
}

/// The shapes the riders serve for hidden width `hidden`, or null: affine8 g64 or g128 throughout, K a multiple of 128
/// and at least 256, the gate/up width a multiple of 128 and the hidden width of 16.
pub fn geometry(sh: Shared, hidden: c_int, rows: c_int) ?Geometry {
    if (!isBf16(sh.sigmoid) or mlx.mlx_array_size(sh.sigmoid) != 65536) return null;
    if (sh.trellis) |t| {
        const tr = trellis.geometry(t, hidden, rows) orelse return null;
        var logit_group: c_int = 64;
        if (sh.logit) |l| logit_group = affineGroup(l, hidden, 1) orelse return null;
        return .{ .hidden = hidden, .width = tr.width, .group = 0, .logit_group = logit_group, .tr = tr };
    }
    if (hidden < 256 or @mod(hidden, 128) != 0 or sh.gate.weight.ctx == null) return null;
    const gw = mlx.getShape(sh.gate.weight);
    if (gw.len != 2 or gw[0] < 128 or @mod(gw[0], 128) != 0) return null;
    const width = gw[0];
    const g = affineGroup(sh.gate, hidden, width) orelse return null;
    const u = affineGroup(sh.up, hidden, width) orelse return null;
    const d = affineGroup(sh.down, width, hidden) orelse return null;
    if (g != u or g != d) return null;
    var logit_group: c_int = 64;
    if (sh.logit) |l| logit_group = affineGroup(l, hidden, 1) orelse return null;
    return .{ .hidden = hidden, .width = width, .group = g, .logit_group = logit_group };
}

/// Whether `geo` was read for a shared expert of `sh`'s kind (the riders and the trellis banks each run only on their
/// own), and for trellis banks whether the NAX vs SIMD arm it was read for still matches `gemmNaxOn()`.
pub fn geometryFits(geo: Geometry, sh: Shared) bool {
    return (geo.tr != null) == (sh.trellis != null) and
        (geo.tr == null or geo.tr.?.gu.nax == kernels.gemmNaxOn());
}

/// The same logit as one more threadgroup along the trellis gate/up grid, past its `TILES` columns of blocks: row
/// `x - TILES`.
pub const LOGIT_ROW = sources.riders_gated.LOGIT_ROW;

fn trellisGateUp(alloc: std.mem.Allocator, geo: Geometry, rows: c_int, with_logit: bool) !fuse.Part {
    if (!with_logit) return trellis.gateUpPart(alloc, geo.tr.?, rows, 0, &.{}, "");
    const tiles = @divExact(2 * geo.width, 128);
    var part = try trellis.gateUpPart(alloc, geo.tr.?, rows, rows, try ints(alloc, .{ .{ "K", geo.hidden }, .{ "LGS", geo.logit_group }, .{ "TILES", tiles } }), LOGIT_ROW);
    part.ins = &.{ "x", "trellis", "suh", "svh", "lw", "ls", "lb" };
    part.outs = &.{ "y", "gl" };
    part.header = try std.mem.concat(alloc, u8, &.{ part.header, HEADER });
    const outs = try alloc.alloc(fuse.Out, 2);
    outs[0] = part.launch.outs[0];
    outs[1] = try bf16Out(alloc, &.{rows});
    part.launch.outs = outs;
    return part;
}

pub fn gateUpPart(alloc: std.mem.Allocator, geo: Geometry, rows: c_int, with_logit: bool) !fuse.Part {
    if (geo.tr != null) return trellisGateUp(alloc, geo, rows, with_logit);
    const fast: c_int = @intFromBool(@mod(geo.hidden, 256) == 0);
    const outs = try alloc.alloc(fuse.Out, if (with_logit) 2 else 1);
    outs[0] = try bf16Out(alloc, &.{ rows, geo.width });
    if (with_logit) outs[1] = try bf16Out(alloc, &.{rows});
    return .{
        .launch = .{ .tgs = .{ @divExact(geo.width, 8) + @intFromBool(with_logit), rows, 1 }, .threads = 128, .ints = try ints(alloc, .{ .{ "K", geo.hidden }, .{ "N", geo.width }, .{ "GS", geo.group }, .{ "FAST", fast }, .{ "LGS", geo.logit_group } }), .outs = outs },
        .body = if (with_logit) GATE_UP_LOGIT else GATE_UP,
        .ins = if (with_logit) &.{ "x", "wg", "sg", "bg", "wu", "su", "bu", "sigmoid", "lw", "ls", "lb" } else &.{ "x", "wg", "sg", "bg", "wu", "su", "bu", "sigmoid" },
        .outs = if (with_logit) &.{ "y", "gl" } else &.{"y"},
        .header = HEADER,
    };
}

pub fn downPart(alloc: std.mem.Allocator, geo: Geometry, rows: c_int) !fuse.Part {
    if (geo.tr) |tr| return trellis.downPart(alloc, tr, rows);
    const fast: c_int = @intFromBool(@mod(geo.width, 256) == 0);
    const outs = try alloc.alloc(fuse.Out, 1);
    outs[0] = try bf16Out(alloc, &.{ rows, geo.hidden });
    return .{
        .launch = .{ .tgs = .{ @divExact(geo.hidden, 16), rows, 1 }, .threads = 128, .ints = try ints(alloc, .{ .{ "K", geo.width }, .{ "N", geo.hidden }, .{ "GS", geo.group }, .{ "FAST", fast } }), .outs = outs },
        .body = DOWN,
        .ins = &.{ "x", "w", "sc", "bi" },
        .outs = &.{"y"},
        .header = HEADER,
    };
}

/// The rider inputs of the gate/up launch, in `gateUpPart`'s order.
pub fn gateUpInputs(sh: Shared, x: mlx.mlx_array, buf: *[11]mlx.mlx_array) []const mlx.mlx_array {
    if (sh.trellis) |t| {
        _ = trellis.gateUpInputs(t, x, buf);
        if (sh.logit) |l| {
            buf[4..7].* = .{ l.weight, l.scales, l.biases };
            return buf[0..7];
        }
        return buf[0..4];
    }
    buf[0..8].* = .{ x, sh.gate.weight, sh.gate.scales, sh.gate.biases, sh.up.weight, sh.up.scales, sh.up.biases, sh.sigmoid };
    if (sh.logit) |l| {
        buf[8..11].* = .{ l.weight, l.scales, l.biases };
        return buf[0..11];
    }
    return buf[0..8];
}

/// The shared inputs of the down launch: `y` is the gate/up launch's shared output, `x` the layer input.
pub fn downInputs(sh: Shared, x: mlx.mlx_array, y: mlx.mlx_array, buf: *[7]mlx.mlx_array) []const mlx.mlx_array {
    if (sh.trellis) |t| return trellis.downInputs(t, x, y, sh.sigmoid, buf);
    buf[0..4].* = .{ y, sh.down.weight, sh.down.scales, sh.down.biases };
    return buf[0..4];
}

/// The routed sum plus `sigmoid(gate) * shared`, with `shared` the down launch's shared output.
pub fn reduce(s: mlx.mlx_stream, sh: Shared, geo: Geometry, down: mlx.mlx_array, svh: mlx.mlx_array, slots: mlx.mlx_array, scores: mlx.mlx_array, hidden: c_int, rows: c_int, topk: c_int, shared: mlx.mlx_array, gate: mlx.mlx_array) !mlx.mlx_array {
    if (sh.trellis) |t| return trellis.reduce(s, down, svh, slots, scores, hidden, rows, topk, shared, t.down.svh, geo.tr.?.dn.nsplit, gate);
    return kernels.downFinishReduceWithShared(s, down, svh, slots, scores, hidden, rows, topk, .bfloat16, shared, gate, false);
}

/// The routed ids and scores of `rows` rows of `x` flattened as the chain reads them, or null where the shapes or
/// dtypes are not the fold's.
pub const Routing = struct {
    rows: c_int,
    topk: c_int,

    pub fn of(x: mlx.mlx_array, inds: mlx.mlx_array, scores: mlx.mlx_array) ?Routing {
        if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_ndim(x) != 3 or mlx.mlx_array_strides(x)[2] != 1) return null;
        const xs = mlx.getShape(x);
        const ix = mlx.getShape(inds);
        if (xs[0] != 1 or xs[1] < 1 or xs[1] > max_rows or ix.len != 3 or ix[0] != 1 or ix[1] != xs[1] or ix[2] <= 0 or ix[2] > kernels.REDUCE_MAX_TOPK) return null;
        const score_type = mlx.mlx_array_dtype(scores);
        if (!std.mem.eql(c_int, ix, mlx.getShape(scores)) or (score_type != .float32 and score_type != .bfloat16 and score_type != .float16)) return null;
        const id_type = mlx.mlx_array_dtype(inds);
        if (id_type != .uint32 and id_type != .int32) return null;
        return .{ .rows = xs[1], .topk = ix[2] };
    }
};

/// The widest row count the riders serve: the verify and batched decode widths.
pub const max_rows: c_int = sources.policy.GATED_FOLD_MAX_ROWS;
