//! Step-5-Preview image encode on the D97 static bill, backed by shared `plan.encode_media`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_trace = @import("../tensor/plan/plan_trace.zig");
const encode_media = plan.encode_media;
const Ops = @import("../mlx_ops.zig").Ops;
const step5_config = @import("step5_config.zig");
const step5_vision = @import("step5_vision.zig");
const Tower = step5_vision.Tower;
const Plans = @import("step5_plan.zig").Plans;
const Arr = mlx.mlx_array;

pub const Grid = encode_media.Grid;

/// Probe grids for Step-5's fixed overview (`image_size / patch_size`, e.g. `52x52 -> 169`) and crop
/// (`36x36 -> 81` on release, or `base/2` on tiny) geometries.
pub fn probeGrids(gpa: std.mem.Allocator, t: *const Tower, max_patches: u64) ![]Grid {
    _ = max_patches;
    const base = t.v.baseGrid();
    const crop = step5_vision.cropGrid(base);
    if (crop != base and crop > 0) {
        const out = try gpa.alloc(Grid, 2);
        out[0] = .{ .h = base, .w = base };
        out[1] = .{ .h = crop, .w = crop };
        return out;
    }
    const out = try gpa.alloc(Grid, 1);
    out[0] = .{ .h = base, .w = base };
    return out;
}

/// Page-aligned bytes of one request's `[1, rows, out_hidden]` BF16 Media buffer.
pub fn mediaBytes(v: step5_config.VisionConfig, rows: u64) u64 {
    return encode_media.mediaBytes(v.out_hidden, @intCast(rows), .bfloat16);
}

/// Request's own mmapped `[1, rows, out_hidden]` BF16 Media buffer (never from the pool).
pub fn makeMedia(v: step5_config.VisionConfig, rows: usize) !Arr {
    return encode_media.makeMedia(v.out_hidden, rows, .bfloat16);
}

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
        "[step5-plan]",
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
    const rows_3d = try t.encodeHost(&o, pixels, grid_h, grid_w);
    try encode_media.writeRows(media, row0, rows_3d, t.v.out_hidden, s);
}

fn specOf(t: *const Tower, grid: Grid) encode_media.Spec {
    return .{
        .grid = grid,
        .feat = @as(usize, t.v.num_channels) * @as(usize, t.v.patch_size) * t.v.patch_size,
        .out_dim = t.v.out_hidden,
        .media_rows = Tower.rowsOf(grid.h, grid.w),
        .dtype = .bfloat16,
    };
}

pub fn recordChecked(t: *const Tower, gpa: std.mem.Allocator, grid: Grid) ![]plan_trace.Trace {
    return encode_media.recordChecked(gpa, specOf(t, grid), "[step5-plan]", t, encodeInto);
}

pub fn need(t: *const Tower, gpa: std.mem.Allocator, max_patches: u64, alignment: u64, guard: u64) !plan.region.Need {
    const grids = try probeGrids(gpa, t, max_patches);
    defer gpa.free(grids);
    return encode_media.need(gpa, grids, alignment, guard, "[step5-plan]", t, specOf, encodeInto);
}

test "step5 encode_plan: probeGrids covers overview and crop geometries and mediaBytes scales with rows" {
    const testing = std.testing;
    const a = testing.allocator;

    // Release 728 / 14 = 52 -> overview 52x52 (169 rows) + crop 36x36 (81 rows).
    var rel: Tower = undefined;
    rel.v = .{ .image_size = 728, .patch_size = 14, .out_hidden = 4096 };
    const rel_grids = try probeGrids(a, &rel, 0);
    defer a.free(rel_grids);
    try testing.expectEqualSlices(Grid, &.{ .{ .h = 52, .w = 52 }, .{ .h = 36, .w = 36 } }, rel_grids);

    // Tiny 112 / 14 = 8 -> overview 8x8 (4 rows) + crop 4x4 (1 row).
    var tiny: Tower = undefined;
    tiny.v = .{ .image_size = 112, .patch_size = 14, .out_hidden = 128 };
    const tiny_grids = try probeGrids(a, &tiny, 0);
    defer a.free(tiny_grids);
    try testing.expectEqualSlices(Grid, &.{ .{ .h = 8, .w = 8 }, .{ .h = 4, .w = 4 } }, tiny_grids);

    // Minimal 28 / 14 = 2 -> single 2x2 grid (cropGrid(2) == 2).
    var min_t: Tower = undefined;
    min_t.v = .{ .image_size = 28, .patch_size = 14, .out_hidden = 128 };
    const min_grids = try probeGrids(a, &min_t, 0);
    defer a.free(min_grids);
    try testing.expectEqualSlices(Grid, &.{.{ .h = 2, .w = 2 }}, min_grids);

    // Media bytes cover 169 overview rows and grow monotonically for 9 crops + overview (898 rows).
    const ov_bytes = mediaBytes(rel.v, 169);
    const crop9_bytes = mediaBytes(rel.v, 9 * 81 + 169);
    try testing.expect(ov_bytes >= 169 * 4096 * 2);
    try testing.expect(crop9_bytes >= 898 * 4096 * 2);
    try testing.expect(crop9_bytes > ov_bytes);
}
