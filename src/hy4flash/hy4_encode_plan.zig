//! Hy4.1-flash's image encode on the static bill (docs/bill_redesign.md, D97), backed by `encode_media`.
//! Zero-MLX Cooler port (`tensor_ops.zig`); affine `vision_quant` replay branches removed.
const std = @import("std");
const api = @import("../tensor/api.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_trace = @import("../tensor/plan/plan_trace.zig");
const matmul = @import("../tensor/matmul.zig");
const encode_media = @import("../tensor/plan/plan_host.zig").encode_media;
const Ops = @import("../tensor_ops.zig").Ops;
const hy4_config = @import("hy4_config.zig");
const hy4_vision = @import("hy4_forward_call.zig").vision;
const Tower = hy4_vision.Tower;
const Plans = @import("hy4_plan.zig").Plans;
const Arr = api.Arr;

/// Structural class of a vision encode grid for static-bill probing.
pub const Class = struct {
    several: bool,
    patches: u64,
    cells: u64,
    one_row: bool,
    one_col: bool,

    pub fn of(t: *const Tower, grid_h: u32, grid_w: u32) Class {
        const n = @as(u64, grid_h) * grid_w;
        const m = t.v.merge;
        return .{
            .several = n > t.attn_rows,
            .patches = @min(n, vector_rows + 1),
            .cells = @min(n / (@as(u64, m) * m), vector_rows + 1),
            .one_row = grid_h / m == 1,
            .one_col = grid_w / m == 1,
        };
    }
};

pub const vector_rows: u64 = 15;
pub const Grid = encode_media.Grid;

/// Probe grids for static-bill measurement up to `max_patches`.
pub fn probeGrids(gpa: std.mem.Allocator, t: *const Tower, max_patches: u64) ![]Grid {
    const v = t.v;
    const m: u64 = v.merge;
    const cell = m * m;
    const most = max_patches / cell;
    var cells: std.ArrayList(u64) = .empty;
    defer cells.deinit(gpa);
    const smallest: u64 = @min(vector_rows + 1, most);
    for (1..smallest + 1) |c| try cells.append(gpa, c);
    try cells.append(gpa, @min(t.attn_rows, max_patches) / cell);
    try cells.append(gpa, most);
    const d: u64 = v.hidden;
    const products = [_][3]u64{
        .{ 3 * @as(u64, v.patch) * v.patch, d, 1 }, .{ d, d, 1 },                  .{ d, v.inter, 1 },
        .{ v.inter, d, 1 },                         .{ d * cell, d * cell, cell }, .{ d * cell, v.out_hidden, cell },
    };
    for (products) |p| for (matmul.steelRowEdges(p[0], p[1])) |rows| {
        const c = rows * p[2] / cell;
        if (c > 0 and c <= most) try cells.append(gpa, c);
    };
    std.mem.sort(u64, cells.items, {}, std.sort.asc(u64));
    var grids: std.ArrayList(Grid) = .empty;
    errdefer grids.deinit(gpa);
    for (cells.items, 0..) |c, i| {
        if (c == 0 or (i > 0 and cells.items[i - 1] == c)) continue;
        var shapes: [4][2]u64 = undefined;
        var n: usize = 0;
        shapes[n] = .{ c, 1 };
        n += 1;
        if (c >= 2) {
            shapes[n] = .{ 1, c };
            n += 1;
        }
        if (c >= 4) {
            var best: [2]u64 = .{ c / 2, 2 };
            var w: u64 = 3;
            while (w * w <= c) : (w += 1) if ((c / w) * w > best[0] * best[1]) {
                best = .{ c / w, w };
            };
            shapes[n] = best;
            n += 1;
            if (best[1] != 2) {
                shapes[n] = .{ c / 2, 2 };
                n += 1;
            }
        }
        for (shapes[0..n]) |sh| try grids.append(gpa, .{ .h = @intCast(sh[0] * m), .w = @intCast(sh[1] * m) });
    }
    return grids.toOwnedSlice(gpa);
}

pub fn mediaBytes(v: hy4_config.Vision, rows: u64) u64 {
    return encode_media.mediaBytes(v.out_hidden, @intCast(rows), .float32);
}

pub fn makeMedia(v: hy4_config.Vision, rows: usize) !Arr {
    return encode_media.makeMedia(v.out_hidden, rows, .float32);
}

pub fn run(plans: ?*const Plans, t: *const Tower, media: *Arr, row0: usize, pixels: []const u8, grid_h: u32, grid_w: u32) !void {
    return encode_media.runInto(*const Tower, if (plans) |p| &p.host else null, "[plan]", t, media, row0, pixels, grid_h, grid_w, encodeInto);
}

fn encodeInto(t: *const Tower, media: *Arr, row0: usize, pixels: []const u8, grid_h: u32, grid_w: u32) !void {
    const s = api.stream();
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const rows = try t.encodeHost(&o, pixels, grid_h, grid_w);
    const r: c_int = api.getShape(rows)[0];
    const out: c_int = @intCast(t.v.out_hidden);
    const update = try o.reshape(rows, &.{ 1, r, out });
    try encode_media.writeRows(media, row0, update, t.v.out_hidden, s);
}

fn specOf(t: *const Tower, grid: Grid) encode_media.Spec {
    return .{
        .grid = grid,
        .feat = 3 * @as(usize, t.v.patch) * t.v.patch,
        .out_dim = t.v.out_hidden,
        .media_rows = t.rowsOf(grid.h, grid.w),
        .dtype = .float32,
    };
}

pub fn recordChecked(t: *const Tower, gpa: std.mem.Allocator, grid: Grid) ![]plan_trace.Trace {
    return encode_media.recordChecked(gpa, specOf(t, grid), "[plan]", t, encodeInto);
}

pub fn need(t: *const Tower, gpa: std.mem.Allocator, max_patches: u64, alignment: u64, guard: u64) !plan.region.Need {
    const grids = try probeGrids(gpa, t, max_patches);
    defer gpa.free(grids);
    return encode_media.need(gpa, grids, alignment, guard, "[plan]", t, specOf, encodeInto);
}
