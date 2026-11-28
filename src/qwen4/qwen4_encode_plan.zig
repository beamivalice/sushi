//! Qwen3-VL vision encode on the static bill (`docs/bill_redesign.md`, D97): each Cooler tower encode
//! (image or video temporal group) runs as one wide execution inside the load's measured region and writes its
//! `.bfloat16` merged rows directly into the request's mmapped `Media` buffer, asking nothing of the pool.
const std = @import("std");
const mlx = @import("../mlx.zig");
const core = @import("../tensor/core.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_trace = @import("../tensor/plan/plan_trace.zig");
const mlx_pages = @import("../mlx_pages.zig");
const log = @import("../log.zig");
const matmul = @import("../tensor/matmul.zig");
const qwen_vision = @import("qwen_vision.zig");
const QwenVision = qwen_vision.QwenVision;
const Plans = @import("qwen4_plan.zig").Plans;
const Arr = mlx.mlx_array;

pub const Grid = struct { h: u32, w: u32 };

fn validGrid(m: u32, max_patches: u64, gh: u32, gw: u32) bool {
    if (gh < m or gw < m or gh % m != 0 or gw % m != 0) return false;
    const n = @as(u64, gh) * gw;
    return n >= @as(u64, m) * m and n <= max_patches;
}

fn addGrid(
    gpa: std.mem.Allocator,
    seen: *std.AutoHashMapUnmanaged(u64, void),
    out: *std.ArrayList(Grid),
    m: u32,
    max_patches: u64,
    gh: u32,
    gw: u32,
) !void {
    if (!validGrid(m, max_patches, gh, gw)) return;
    const k = (@as(u64, gh) << 32) | gw;
    if ((try seen.getOrPut(gpa, k)).found_existing) return;
    try out.append(gpa, .{ .h = gh, .w = gw });
}

fn addTargetCellGrids(
    gpa: std.mem.Allocator,
    seen: *std.AutoHashMapUnmanaged(u64, void),
    out: *std.ArrayList(Grid),
    m: u32,
    max_patches: u64,
    c: u64,
) !void {
    if (c == 0) return;
    const cell = @as(u64, m) * m;
    if (c * cell > max_patches) return;
    // Tall 1-col, wide 1-row, near-square, and 2-wide grids for each target cell count.
    try addGrid(gpa, seen, out, m, max_patches, @intCast(c * m), m);
    try addGrid(gpa, seen, out, m, max_patches, m, @intCast(c * m));
    if (c >= 4) {
        var best_h: u64 = 1;
        var best_w: u64 = c;
        var w: u64 = 2;
        while (w * w <= c) : (w += 1) {
            const h = c / w;
            if (h * w > best_h * best_w or (h * w == best_h * best_w and w > best_w)) {
                best_h = h;
                best_w = w;
            }
        }
        try addGrid(gpa, seen, out, m, max_patches, @intCast(best_h * m), @intCast(best_w * m));
        try addGrid(gpa, seen, out, m, max_patches, @intCast((c / 2) * m), @intCast(2 * m));
    }
}

/// Probe grids covering vector-row thresholds, attention query chunks, tiled GEMM row edges,
/// and max-patch corner grids.
pub fn probeGrids(gpa: std.mem.Allocator, t: *const QwenVision, max_patches: u64) ![]Grid {
    const m: u32 = @max(t.merge, 1);
    const cell: u64 = @as(u64, m) * m;
    const most_cells = max_patches / cell;
    if (most_cells == 0) return gpa.alloc(Grid, 0);

    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(gpa);
    var out: std.ArrayList(Grid) = .empty;
    errdefer out.deinit(gpa);

    var cells_list: std.ArrayList(u64) = .empty;
    defer cells_list.deinit(gpa);

    const small_cells = @min(most_cells, 16);
    for (1..small_cells + 1) |c| try cells_list.append(gpa, c);

    const ar: u64 = @max(t.attn_rows, 1);
    for ([_]u64{ ar, ar + cell, 2 * ar, 2 * ar + cell }) |p| {
        const c = p / cell;
        if (c >= 1 and c <= most_cells) try cells_list.append(gpa, c);
    }

    const feat: u64 = @intCast(mlx.getShape(t.patch_w)[1]);
    const patch_products = [_][2]u64{
        .{ feat, t.hidden },
        .{ t.hidden, 3 * t.hidden },
        .{ t.hidden, t.hidden },
        .{ t.hidden, t.intermediate },
        .{ t.intermediate, t.hidden },
    };
    for (patch_products) |pr| for (matmul.steelRowEdges(pr[0], pr[1])) |rows| {
        const c = (rows + cell - 1) / cell;
        if (c >= 1 and c <= most_cells) try cells_list.append(gpa, c);
    };
    const merged_hidden = @as(u64, t.hidden) * cell;
    const merger_products = [_][2]u64{
        .{ merged_hidden, merged_hidden },
        .{ merged_hidden, t.out_hidden },
    };
    for (merger_products) |pr| for (matmul.steelRowEdges(pr[0], pr[1])) |c| {
        if (c >= 1 and c <= most_cells) try cells_list.append(gpa, c);
    };

    try cells_list.append(gpa, most_cells);
    if (most_cells > 1) try cells_list.append(gpa, most_cells - 1);

    std.mem.sort(u64, cells_list.items, {}, std.sort.asc(u64));
    for (cells_list.items, 0..) |c, i| {
        if (i > 0 and cells_list.items[i - 1] == c) continue;
        try addTargetCellGrids(gpa, &seen, &out, m, max_patches, c);
    }

    std.mem.sort(Grid, out.items, {}, struct {
        fn less(_: void, a: Grid, b: Grid) bool {
            const pa = @as(u64, a.h) * a.w;
            const pb = @as(u64, b.h) * b.w;
            if (pa != pb) return pa < pb;
            if (a.h != b.h) return a.h < b.h;
            return a.w < b.w;
        }
    }.less);
    return out.toOwnedSlice(gpa);
}

/// Page-aligned bytes of one request's `[1, rows, out_hidden]` bfloat16 Media buffer.
pub fn mediaBytes(out_hidden: u32, rows: usize) u64 {
    return std.mem.alignForward(u64, @max(@as(u64, rows) * out_hidden * 2, 1), std.heap.page_size_min);
}

/// Request's own mmapped bfloat16 `[1, rows, out_hidden]` Media buffer, unmapped cleanly on release.
pub fn makeMedia(out_hidden: u32, rows: usize) !Arr {
    const len: usize = @intCast(mediaBytes(out_hidden, rows));
    const mapped = std.c.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    if (mapped == std.c.MAP_FAILED) return error.OutOfMemory;
    const region = std.heap.c_allocator.create(Region) catch {
        _ = std.c.munmap(@alignCast(mapped), len);
        return error.OutOfMemory;
    };
    region.* = .{ .ptr = @ptrCast(@alignCast(mapped)), .len = len };
    const a = mlx.engine.wrapOwned(region.ptr, &[_]c_int{ 1, @intCast(rows), @intCast(out_hidden) }, .bfloat16, region, Region.release);
    if (a.ctx == null) {
        Region.release(region);
        return error.Qwen4MediaWrap;
    }
    return a;
}

const Region = struct {
    ptr: [*]align(std.heap.page_size_min) u8,
    len: usize,

    fn release(payload: ?*anyopaque) callconv(.c) void {
        const r: *Region = @ptrCast(@alignCast(payload.?));
        _ = std.c.munmap(r.ptr, r.len);
        std.heap.c_allocator.destroy(r);
    }
};

/// Encodes one image or video temporal group into `media` starting at row `row0`, running in the
/// measured wide region when `plans != null`.
pub fn run(plans: ?*const Plans, t: *QwenVision, media: *Arr, row0: usize, pixels: []const u8, grid_h: u32, grid_w: u32) !void {
    const p = plans orelse return encodeInto(t, media, row0, pixels, grid_h, grid_w);
    try p.acquireAliasLease();
    {
        errdefer p.releaseAliasLease() catch {};
        try core.beginWide();
    }
    encodeInto(t, media, row0, pixels, grid_h, grid_w) catch |e| {
        core.abortWide();
        if (core.refused_wide) |r| {
            log.err("[qwen4-plan] an encode of {d} x {d} patches asked {d} KB of the region's {s}, past the {d} KB the load holds\n", .{ grid_h, grid_w, r.asked >> 10, if (r.host) "host ring" else "scratch", r.room >> 10 });
            return error.WideFull;
        }
        return e;
    };
    try core.endWide();
}

fn encodeInto(t: *QwenVision, media: *Arr, row0: usize, pixels: []const u8, grid_h: u32, grid_w: u32) !void {
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const n: usize = @as(usize, grid_h) * grid_w;
    const feat: usize = @intCast(mlx.getShape(t.patch_w)[1]);
    if (pixels.len != n * feat * @sizeOf(f32)) return error.InvalidPatchGrid;
    const patches = try mlx.newData(pixels.ptr, &[_]c_int{ @intCast(n), @intCast(feat) }, .float32);
    defer _ = mlx.mlx_array_free(patches);
    const sp = try t.forward(patches, grid_h, grid_w);
    defer _ = mlx.mlx_array_free(sp);

    const r: c_int = mlx.getShape(sp)[1];
    const out: c_int = @intCast(t.out_hidden);
    const at: c_int = @intCast(row0);
    if (mlx.getShape(media.*)[1] < at + r) return error.Qwen4MediaShort;

    const media_dt = mlx.mlx_array_dtype(media.*);
    var cast = mlx.mlx_array_new();
    defer if (cast.ctx != null) {
        _ = mlx.mlx_array_free(cast);
    };
    const update = if (mlx.mlx_array_dtype(sp) == media_dt) sp else blk: {
        try mlx.check(mlx.mlx_astype(&cast, sp, media_dt, s));
        break :blk cast;
    };
    const next = blk: {
        var up = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(up);
        break :blk try mlx_pages.InPlace.adopt(media.*, .ring).write(&up, update, &.{ 0, at, 0 }, &.{ 1, at + r, out }, s);
    };
    _ = mlx.mlx_array_free(media.*);
    media.* = next.array;
    try next.landed(s);
}

fn record(t: *QwenVision, gpa: std.mem.Allocator, grid: Grid, fill: core.Fill, spread: bool) ![]plan_trace.Trace {
    const n: usize = @as(usize, grid.h) * grid.w;
    const feat: usize = @intCast(mlx.getShape(t.patch_w)[1]);
    const values = try gpa.alloc(f32, n * feat);
    defer gpa.free(values);
    for (values, 0..) |*x, i| x.* = if (spread) @as(f32, @floatFromInt(@as(i32, @intCast(i % 255)) - 127)) / 64 else 0;
    const pixels = std.mem.sliceAsBytes(values);
    var passes: std.ArrayList(plan_trace.Trace) = .empty;
    errdefer {
        for (passes.items) |*tr| tr.deinit();
        passes.deinit(gpa);
    }
    var driver: plan.Driver = .{ .gpa = gpa };
    defer driver.deinit();
    while (true) {
        var media = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(media);
        {
            var rec = plan.Recorder.begin(gpa);
            defer rec.deinit();
            var state_driver: plan.Driver = .{ .gpa = gpa };
            defer state_driver.deinit();
            try core.beginRecording(.{ .dry = .{ .driver = &state_driver } }, &rec);
            defer core.endRecording() catch {};
            const m = @max(t.merge, 1);
            const rows = (grid.h / m) * (grid.w / m);
            try mlx.check(mlx.engine.freshArray(&media, &[_]c_int{ 1, @intCast(rows), @intCast(t.out_hidden) }, .bfloat16));
        }
        var rec = plan.Recorder.begin(gpa);
        defer rec.deinit();
        {
            try core.beginRecording(.{ .dry = .{ .driver = &driver, .fill = fill } }, &rec);
            defer core.endRecording() catch {};
            try encodeInto(t, &media, 0, pixels, grid.h, grid.w);
        }
        var tr = rec.end() catch |e| {
            if (e == error.PlanEscape) log.err("[qwen4-plan] an ask outlives an encode of {d} x {d} patches\n", .{ grid.h, grid.w });
            return e;
        };
        passes.append(gpa, tr) catch |e| {
            tr.deinit();
            return e;
        };
        if (!try driver.next()) break;
    }
    return passes.toOwnedSlice(gpa);
}

pub fn recordChecked(t: *QwenVision, gpa: std.mem.Allocator, grid: Grid) ![]plan_trace.Trace {
    const zeros = try record(t, gpa, grid, .zeros, false);
    errdefer freeTraces(gpa, zeros);
    const other = try record(t, gpa, grid, .ramp, true);
    defer freeTraces(gpa, other);
    if (zeros.len != other.len) return error.Qwen4PlanDataSteers;
    for (zeros, other) |z, r| if (plan_trace.firstDifference(z.view(), r.view())) |d| {
        log.err("[qwen4-plan] an encode of {d} x {d} patches records two shapes over two inputs ({t} at {d})\n", .{ grid.h, grid.w, d.what, d.at });
        return error.Qwen4PlanDataSteers;
    };
    return zeros;
}

fn freeTraces(gpa: std.mem.Allocator, traces: []plan_trace.Trace) void {
    for (traces) |*tr| tr.deinit();
    gpa.free(traces);
}

/// Measures the shared wide region (`scratch`, `host`) across all probe grids up to `max_patches`.
pub fn need(t: *QwenVision, gpa: std.mem.Allocator, max_patches: u64, alignment: u64, guard: u64) !plan.region.Need {
    if (!t.own) return error.EngineNotEnabled;
    const grids = try probeGrids(gpa, t, max_patches);
    defer gpa.free(grids);
    var most: plan.region.Need = .{};
    for (grids) |g| {
        const traces = try recordChecked(t, gpa, g);
        defer freeTraces(gpa, traces);
        for (traces) |*tr| most = most.max(try plan.region.needWithGuard(gpa, tr, alignment, guard));
    }
    return most;
}
