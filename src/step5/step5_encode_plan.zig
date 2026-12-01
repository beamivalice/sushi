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
    const crop: u32 = if (base >= 52) 36 else if (base >= 4) base / 2 else base;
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
