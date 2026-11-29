//! Hy4-Flash's image encode on the static bill (docs/bill_redesign.md, D97), backed by `encode_media`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_trace = @import("../tensor/plan/plan_trace.zig");
const encode_media = plan.encode_media;
const Ops = @import("../mlx_ops.zig").Ops;
const hy4_config = @import("hy4_config.zig");
const hy4_vision = @import("hy4_vision.zig");
const Tower = hy4_vision.Tower;
const Plans = @import("hy4_plan.zig").Plans;
const Arr = mlx.mlx_array;

/// What decides an encode's structure, so its probes take each one's largest: whether its attention takes one chunk of
/// query rows or several, which joins them; its patches and merge cells up to `vector_rows`, each count its own class, where a product of that many rows
/// takes the vector kernels in place of the tiled ones (`matmul`); and whether its merged grid is one row or one column
/// across, where the merger's reshapes are views.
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

/// The most rows a product takes the vector kernels at (`matmul.gemvWide`: five a pass, at most three passes).
const vector_rows: u64 = 15;

pub const Grid = encode_media.Grid;

/// The grids an encode is recorded at, for a load that accepts images of at most `max_patches` patches.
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
    // Each tiled product of the tower: its inner and outer widths, and how many patches make one of its rows.
    const d: u64 = v.hidden;
    const products = [_][3]u64{
        .{ 3 * @as(u64, v.patch) * v.patch, d, 1 }, .{ d, d, 1 },                 .{ d, v.inter, 1 },
        .{ v.inter, d, 1 },                         .{ d * cell, d * cell, cell }, .{ d * cell, v.out_hidden, cell },
    };
    for (products) |p| for (@import("../tensor/matmul.zig").steelRowEdges(p[0], p[1])) |rows| {
        const c = rows * p[2] / cell;
        if (c > 0 and c <= most) try cells.append(gpa, c);
    };
    std.mem.sort(u64, cells.items, {}, std.sort.asc(u64));
    var grids: std.ArrayList(Grid) = .empty;
    errdefer grids.deinit(gpa);
    for (cells.items, 0..) |c, i| {
        if (c == 0 or (i > 0 and cells.items[i - 1] == c)) continue;
        // In merge cells: rows by columns.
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

/// The rows a request's images give the prompt, as `Tower.rowsOf` counts them, held in f32.
pub fn mediaBytes(v: hy4_config.Vision, rows: u64) u64 {
    return encode_media.mediaBytes(v.out_hidden, @intCast(rows), .float32);
}

/// A request's image rows after the encode: [1, rows, out_hidden] f32 over pages mapped for it alone, never the pool's.
pub fn makeMedia(v: hy4_config.Vision, rows: usize) !Arr {
    return encode_media.makeMedia(v.out_hidden, rows, .float32);
}

/// The image's rows from its patches (host f32 [N, 3·P·P]) written into `media` from row `row0`: a wide execution in the
/// region the load measured where it plans (`plans`), else on the pool. An ask past the region refuses the encode by
/// name (`WideFull`).
pub fn run(plans: ?*const Plans, t: *const Tower, media: *Arr, row0: usize, pixels: []const u8, grid_h: u32, grid_w: u32) !void {
    const RunCtx = struct {
        t: *const Tower,
        media: *Arr,
        row0: usize,
        pixels: []const u8,
        grid_h: u32,
        grid_w: u32,
        fn call(c: @This()) !void {
            return encodeInto(c.t, c.media, c.row0, c.pixels, c.grid_h, c.grid_w);
        }
    };
    return encode_media.run(
        if (plans) |p| &p.host else null,
        "[plan]",
        grid_h,
        grid_w,
        RunCtx{ .t = t, .media = media, .row0 = row0, .pixels = pixels, .grid_h = grid_h, .grid_w = grid_w },
        RunCtx.call,
    );
}

fn encodeInto(t: *const Tower, media: *Arr, row0: usize, pixels: []const u8, grid_h: u32, grid_w: u32) !void {
    const s = mlx.engine.stream();
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const rows = try t.encodeHost(&o, pixels, grid_h, grid_w);
    const r: c_int = mlx.getShape(rows)[0];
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

/// `grid`'s encode recorded twice (D99), verifying data never steers allocation shapes.
pub fn recordChecked(t: *const Tower, gpa: std.mem.Allocator, grid: Grid) ![]plan_trace.Trace {
    return encode_media.recordChecked(gpa, specOf(t, grid), "[plan]", t, encodeInto);
}

/// The region an encode of an image the load accepts asks at most (D97), each place rounded to `alignment`.
pub fn need(t: *const Tower, gpa: std.mem.Allocator, max_patches: u64, alignment: u64, guard: u64) !plan.region.Need {
    const grids = try probeGrids(gpa, t, max_patches);
    defer gpa.free(grids);
    return encode_media.need(gpa, grids, alignment, guard, "[plan]", t, specOf, encodeInto);
}

test "hy4 plan: every grid the load accepts has, among the encode's probe grids of its class at most the next count of cells probed, one with as many cells and one with as many merged rows: every count to the vector kernels' rows, each class's most and each tiled product's turn are probed" {
    const testing = std.testing;
    var c = try hy4_config.parseText(hy4_config.release_file);
    _ = &c;
    const v = c.vision.?;
    var t: Tower = undefined;
    t.v = v;
    t.attn_rows = hy4_vision.attn_query_rows;
    const m = v.merge;
    const most: u64 = 9216;
    const grids = try probeGrids(testing.allocator, &t, most);
    defer testing.allocator.free(grids);
    // The counts probed: each has its grid one merge cell wide.
    var counts: std.ArrayList(u64) = .empty;
    defer counts.deinit(testing.allocator);
    for (grids) |g| {
        try testing.expect(@as(u64, g.h) * g.w <= most);
        if (g.w == m) try counts.append(testing.allocator, g.h / m);
    }
    for (1..vector_rows + 2) |n| try testing.expect(std.mem.indexOfScalar(u64, counts.items, n) != null);
    try testing.expect(std.mem.indexOfScalar(u64, counts.items, most / (m * m)) != null);
    // The patch embedding's split-K edge of K / 3 rows: 768 / 3 = 256 patches, 64 cells.
    try testing.expect(std.mem.indexOfScalar(u64, counts.items, 64) != null);
    for (1..most / (m * m) + 1) |hb| for (1..most / (m * m) / hb + 1) |wb| {
        const cells = hb * wb;
        const next = for (counts.items) |n| {
            if (n >= cells) break n;
        } else unreachable;
        const gh: u32 = @intCast(hb * m);
        const gw: u32 = @intCast(wb * m);
        const class = Class.of(&t, gh, gw);
        var most_cells = false;
        var most_rows = false;
        for (grids) |g| if (std.meta.eql(Class.of(&t, g.h, g.w), class)) {
            const gc = @as(u64, g.h) * g.w / (m * m);
            if (gc > next) continue;
            most_cells = most_cells or gc >= cells;
            most_rows = most_rows or t.rowsOf(g.h, g.w) >= t.rowsOf(gh, gw);
        };
        errdefer std.debug.print("probe grids: a grid of {d} x {d} cells has no probe of its class to {d} cells with as many cells ({}) or rows ({})\n", .{ hb, wb, next, most_cells, most_rows });
        try testing.expect(most_cells and most_rows);
    };
}
