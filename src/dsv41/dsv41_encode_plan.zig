//! DeepSeek-V4.1's image encode on the static bill (`docs/bill_redesign.md`, D97), backed by `encode_media`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_trace = @import("../tensor/plan/plan_trace.zig");
const encode_media = plan.encode_media;
const matmul = @import("../tensor/matmul.zig");
const cfg_mod = @import("dsv41_config.zig");
const dsv41_vision = @import("dsv41_vision.zig");
const Dsv41Vision = dsv41_vision.Dsv41Vision;
const Plans = @import("dsv41_plan.zig").Plans;
const Arr = mlx.mlx_array;

pub const Grid = encode_media.Grid;

fn validGrid(v: cfg_mod.Vision, max_patches: u64, gh: u32, gw: u32) bool {
    if (gh == 0 or gw == 0) return false;
    const n = @as(u64, gh) * gw;
    if (n < 8 or n > max_patches) return false;
    if (v.max_tokens >= 4 and dsv41_vision.spanRows(gh, gw, v.downsample) > v.max_tokens) return false;
    return true;
}

fn addGrid(
    gpa: std.mem.Allocator,
    seen: *std.AutoHashMapUnmanaged(u64, void),
    out: *std.ArrayList(Grid),
    v: cfg_mod.Vision,
    max_patches: u64,
    gh: u32,
    gw: u32,
) !void {
    if (!validGrid(v, max_patches, gh, gw)) return;
    const k = (@as(u64, gh) << 32) | gw;
    if ((try seen.getOrPut(gpa, k)).found_existing) return;
    try out.append(gpa, .{ .h = gh, .w = gw });
}

fn addTargetCountGrids(
    gpa: std.mem.Allocator,
    seen: *std.AutoHashMapUnmanaged(u64, void),
    out: *std.ArrayList(Grid),
    v: cfg_mod.Vision,
    max_patches: u64,
    n: u64,
) !void {
    if (n < 8 or n > max_patches) return;
    const r: u64 = @max(v.downsample, 1);

    // 1. Wide strip 1 x n and factor pairs around small widths and sqrt(n).
    try addGrid(gpa, seen, out, v, max_patches, 1, @intCast(n));
    try addGrid(gpa, seen, out, v, max_patches, @intCast(n), 1);
    if (n % 2 == 0) {
        try addGrid(gpa, seen, out, v, max_patches, 2, @intCast(n / 2));
        try addGrid(gpa, seen, out, v, max_patches, @intCast(n / 2), 2);
    }
    if (r > 1) {
        if (n / r > 0) {
            try addGrid(gpa, seen, out, v, max_patches, @intCast(n / r), @intCast(r));
            try addGrid(gpa, seen, out, v, max_patches, @intCast(r), @intCast(n / r));
        }
        const cell = r * r;
        const cells = n / cell;
        if (cells > 0) {
            const side = @max(@as(u64, 1), std.math.sqrt(cells));
            const h_cells = @max(@as(u64, 1), cells / side);
            try addGrid(gpa, seen, out, v, max_patches, @intCast(h_cells * r), @intCast(side * r));
            if (h_cells * r > 1) try addGrid(gpa, seen, out, v, max_patches, @intCast(h_cells * r - 1), @intCast(side * r));
            if (side * r > 1) try addGrid(gpa, seen, out, v, max_patches, @intCast(h_cells * r), @intCast(side * r - 1));
        }
    } else {
        const side = @max(@as(u64, 1), std.math.sqrt(n));
        try addGrid(gpa, seen, out, v, max_patches, @intCast(n / side), @intCast(side));
    }
}

/// Probe grids covering vector-row thresholds, attention query chunks, tiled GEMM row edges,
/// padded/unpadded aligner paths, and max-token / max-patch boundaries.
pub fn probeGrids(gpa: std.mem.Allocator, v: cfg_mod.Vision, out_dim: u32, max_patches: u64) ![]Grid {
    if (max_patches < 8) return gpa.alloc(Grid, 0);
    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(gpa);
    var out: std.ArrayList(Grid) = .empty;
    errdefer out.deinit(gpa);

    var counts: std.ArrayList(u64) = .empty;
    defer counts.deinit(gpa);

    for (8..18) |n| try counts.append(gpa, n);
    const qc: u64 = dsv41_vision.QUERY_CHUNK;
    for ([_]u64{ qc, qc + 1, qc + 4, qc + 8, 2 * qc, 2 * qc + 1, 2 * qc + 8 }) |n| {
        if (n <= max_patches) try counts.append(gpa, n);
    }

    const r: u64 = @max(v.downsample, 1);
    const cell = r * r;
    const d: u64 = v.hidden;
    const feat: u64 = 3 * @as(u64, v.patch) * v.patch;
    const patch_products = [_][2]u64{
        .{ feat, d },
        .{ d, 3 * d },
        .{ d, d },
        .{ d, 2 * v.inter },
        .{ v.inter, d },
    };
    for (patch_products) |pr| for (matmul.steelRowEdges(pr[0], pr[1])) |rows| {
        if (rows >= 8 and rows <= max_patches) try counts.append(gpa, rows);
    };
    const cell_products = [_][2]u64{
        .{ d * cell, out_dim },
        .{ out_dim, out_dim },
    };
    for (cell_products) |pr| for (matmul.steelRowEdges(pr[0], pr[1])) |rows| {
        const patches = rows * cell;
        if (patches >= 8 and patches <= max_patches) try counts.append(gpa, patches);
    };

    try counts.append(gpa, max_patches);
    try counts.append(gpa, max_patches -| 1);

    std.mem.sort(u64, counts.items, {}, std.sort.asc(u64));
    for (counts.items, 0..) |n, i| {
        if (i > 0 and counts.items[i - 1] == n) continue;
        try addTargetCountGrids(gpa, &seen, &out, v, max_patches, n);
    }

    // Explicit max-token & max-patch corner grids (near-square, tall, wide, and padded aligner variants).
    if (r > 1) {
        const most_cells = max_patches / cell;
        if (most_cells > 0) {
            const tok_budget: u64 = if (v.max_tokens >= 4) v.max_tokens - 2 else std.math.maxInt(u64);
            var best_cells: u64 = 0;
            var best_lh: u64 = 1;
            var best_lw: u64 = 1;
            var lw_try: u64 = 2;
            while (lw_try * lw_try <= most_cells + 16 and lw_try <= tok_budget) : (lw_try += 1) {
                const lh_cap = tok_budget / (lw_try + 1);
                const lh_try = @min(lh_cap, most_cells / lw_try);
                if (lh_try > 0 and lh_try * lw_try > best_cells) {
                    best_cells = lh_try * lw_try;
                    best_lh = lh_try;
                    best_lw = lw_try;
                }
            }
            if (best_cells > 0) {
                try addGrid(gpa, &seen, &out, v, max_patches, @intCast(best_lh * r), @intCast(best_lw * r));
                if (best_lh * r > 1 and best_lw * r > 1) {
                    try addGrid(gpa, &seen, &out, v, max_patches, @intCast(best_lh * r - 1), @intCast(best_lw * r - 1));
                }
            }
            const tall_cells = @min(most_cells, tok_budget / 2);
            if (tall_cells >= 1) {
                try addGrid(gpa, &seen, &out, v, max_patches, @intCast(tall_cells * r), @intCast(r));
                if (tall_cells * r > 1) try addGrid(gpa, &seen, &out, v, max_patches, @intCast(tall_cells * r - 1), @intCast(r - 1));
            }
            const wide_cells = @min(most_cells, tok_budget -| 1);
            if (wide_cells >= 1) {
                try addGrid(gpa, &seen, &out, v, max_patches, @intCast(r), @intCast(wide_cells * r));
                if (wide_cells * r > 1) try addGrid(gpa, &seen, &out, v, max_patches, @intCast(r - 1), @intCast(wide_cells * r - 1));
            }
        }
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

/// Page-aligned bytes of one request's `[1, rows, out_dim]` bfloat16 Media buffer.
pub fn mediaBytes(out_dim: u32, rows: usize) u64 {
    return encode_media.mediaBytes(out_dim, rows, .bfloat16);
}

/// Request's own mmapped bfloat16 `[1, rows, out_dim]` Media buffer, unmapped cleanly on release.
pub fn makeMedia(out_dim: u32, rows: usize) !Arr {
    return encode_media.makeMedia(out_dim, rows, .bfloat16);
}

/// Encodes one image into `media` starting at row `row0`, running in the measured wide region when `plans != null`.
pub fn run(plans: ?*const Plans, t: *Dsv41Vision, media: *Arr, row0: usize, pixels: []const u8, grid_h: u32, grid_w: u32) !void {
    const RunCtx = struct {
        t: *Dsv41Vision,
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
        "[dsv41-plan]",
        grid_h,
        grid_w,
        RunCtx{ .t = t, .media = media, .row0 = row0, .pixels = pixels, .grid_h = grid_h, .grid_w = grid_w },
        RunCtx.call,
    );
}

fn encodeInto(t: *Dsv41Vision, media: *Arr, row0: usize, pixels: []const u8, grid_h: u32, grid_w: u32) !void {
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const n: usize = @as(usize, grid_h) * grid_w;
    const feat: usize = 3 * @as(usize, t.v.patch) * t.v.patch;
    if (pixels.len != n * feat * @sizeOf(f32)) return error.InvalidPatchGrid;
    const patches = try mlx.newData(pixels.ptr, &[_]c_int{ @intCast(n), @intCast(feat) }, .float32);
    defer _ = mlx.mlx_array_free(patches);
    const sp = try t.encode(patches, grid_h, grid_w);
    defer _ = mlx.mlx_array_free(sp);
    try encode_media.writeRows(media, row0, sp, t.out_dim, s);
}

fn specOf(t: *Dsv41Vision, grid: Grid) encode_media.Spec {
    return .{
        .grid = grid,
        .feat = 3 * @as(usize, t.v.patch) * t.v.patch,
        .out_dim = t.out_dim,
        .media_rows = dsv41_vision.spanRows(grid.h, grid.w, t.v.downsample),
        .dtype = .bfloat16,
    };
}

pub fn recordChecked(t: *Dsv41Vision, gpa: std.mem.Allocator, grid: Grid) ![]plan_trace.Trace {
    return encode_media.recordChecked(gpa, specOf(t, grid), "[dsv41-plan]", t, encodeInto);
}

/// Measures the shared wide region (`scratch`, `host`) across all probe grids up to `max_patches`.
pub fn need(t: *Dsv41Vision, gpa: std.mem.Allocator, max_patches: u64, alignment: u64, guard: u64) !plan.region.Need {
    if (!t.own) return error.EngineNotEnabled;
    const grids = try probeGrids(gpa, t.v, t.out_dim, max_patches);
    defer gpa.free(grids);
    return encode_media.need(gpa, grids, alignment, guard, "[dsv41-plan]", t, specOf, encodeInto);
}

test "dsv41 encode plan: release config probeGrids satisfy patch/span caps and cover chunk, padded, unpadded, and corner regimes" {
    const testing = std.testing;
    const cfg = try cfg_mod.parseText(cfg_mod.release_config);
    const v = cfg.vision.?;
    const max_patches = v.maxPatches();
    const grids = try probeGrids(testing.allocator, v, cfg.dim, max_patches);
    defer testing.allocator.free(grids);
    try testing.expect(grids.len > 10);

    var saw_qc = false;
    var saw_past_qc = false;
    var saw_padded = false;
    var saw_unpadded = false;
    var saw_tall = false;
    var saw_large_square = false;

    for (grids) |g| {
        const n = @as(u64, g.h) * g.w;
        try testing.expect(n >= 8);
        try testing.expect(n <= max_patches);
        try testing.expect(dsv41_vision.spanRows(g.h, g.w, v.downsample) <= v.max_tokens);
        if (n == dsv41_vision.QUERY_CHUNK) saw_qc = true;
        if (n > dsv41_vision.QUERY_CHUNK) saw_past_qc = true;
        if (g.h % v.downsample != 0 or g.w % v.downsample != 0) saw_padded = true else saw_unpadded = true;
        if (g.w == v.downsample and g.h >= v.downsample * 100) saw_tall = true;
        if (n >= (max_patches * 9) / 10 and g.h > v.downsample * 4 and g.w > v.downsample * 4) saw_large_square = true;
    }
    try testing.expect(saw_qc);
    try testing.expect(saw_past_qc);
    try testing.expect(saw_padded);
    try testing.expect(saw_unpadded);
    try testing.expect(saw_tall);
    try testing.expect(saw_large_square);
}
