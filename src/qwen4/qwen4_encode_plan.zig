//! Qwen3-VL vision encode on the static bill (`docs/bill_redesign.md`, D97), backed by `encode_media`.
const std = @import("std");
const mlx = @import("../tensor.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_host = @import("../tensor/plan/plan_host.zig");
const plan_trace = @import("../tensor/plan/plan_trace.zig");
const encode_media = plan_host.encode_media;
const matmul = @import("../tensor/matmul.zig");
const qwen_vision = @import("qwen_vision.zig");
const QwenVision = qwen_vision.QwenVision;
const Plans = @import("qwen4_plan_exec.zig").Plans;
const Arr = mlx.mlx_array;

pub const Grid = encode_media.Grid;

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

    std.mem.sortUnstable(u64, cells_list.items, {}, std.sort.asc(u64));
    for (cells_list.items, 0..) |c, i| {
        if (i > 0 and cells_list.items[i - 1] == c) continue;
        try addTargetCellGrids(gpa, &seen, &out, m, max_patches, c);
    }

    encode_media.sortGrids(out.items);
    return out.toOwnedSlice(gpa);
}

/// Page-aligned bytes of one request's `[1, rows, out_hidden]` bfloat16 Media buffer.
pub fn mediaBytes(out_hidden: u32, rows: usize) u64 {
    return encode_media.mediaBytes(out_hidden, rows, .bfloat16);
}

/// Request's own mmapped bfloat16 `[1, rows, out_hidden]` Media buffer, unmapped cleanly on release.
pub fn makeMedia(out_hidden: u32, rows: usize) !Arr {
    return encode_media.makeMedia(out_hidden, rows, .bfloat16);
}

/// Encodes one image or video temporal group into `media` starting at row `row0`, running in the
/// measured wide region when `plans != null`.
pub fn run(plans: ?*const Plans, t: *QwenVision, media: *Arr, row0: usize, pixels: []const u8, grid_h: u32, grid_w: u32) !void {
    return encode_media.runInto(*QwenVision, if (plans) |p| &p.host else null, "[qwen4-plan]", t, media, row0, pixels, grid_h, grid_w, encodeInto);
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
    try encode_media.writeRows(media, row0, sp, t.out_hidden, s);
}

fn specOf(t: *QwenVision, grid: Grid) encode_media.Spec {
    const m = @max(t.merge, 1);
    return .{
        .grid = grid,
        .feat = @intCast(mlx.getShape(t.patch_w)[1]),
        .out_dim = t.out_hidden,
        .media_rows = (grid.h / m) * (grid.w / m),
        .dtype = .bfloat16,
    };
}

pub fn recordChecked(t: *QwenVision, gpa: std.mem.Allocator, grid: Grid) ![]plan_trace.Trace {
    return encode_media.recordChecked(gpa, specOf(t, grid), "[qwen4-plan]", t, encodeInto);
}

/// Measures the shared wide region (`scratch`, `host`) across all probe grids up to `max_patches`.
pub fn need(t: *QwenVision, gpa: std.mem.Allocator, max_patches: u64, alignment: u64, guard: u64) !plan.region.Need {
    if (!t.own) return error.EngineNotEnabled;
    const grids = try probeGrids(gpa, t, max_patches);
    defer gpa.free(grids);
    return encode_media.need(gpa, grids, alignment, guard, "[qwen4-plan]", t, specOf, encodeInto);
}

test "qwen vision: qwen4_encode_plan.run acquires the wide-arena tail lease when encoding past Layout.keep" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    const core = @import("../tensor/core.zig");
    const expectError = @import("../test_expect.zig").expectError;
    const expert_stream = @import("../expert_stream_types.zig");

    var we = try qwen_vision.tinyTowerOnEngine();
    defer we.deinit();
    var cfg = qwen_vision.tinyConfig();
    cfg.model_type = "qwen4_exp";
    cfg.expert_layout = .trellis_k4;
    cfg.expert_quant_codebook = .spec1;
    var tower = try QwenVision.initWith(a, cfg, &we, false);
    defer tower.deinit();

    const gh: u32 = 8;
    const gw: u32 = 6;
    const n: usize = gh * gw;
    const merged_rows: usize = (gh / tower.merge) * (gw / tower.merge);
    const px = try a.alloc(f32, n * 96);
    defer a.free(px);
    var prng = std.Random.DefaultPrng.init(0xE4C0_DE01);
    for (px) |*x| x.* = prng.random().float(f32) * 2 - 1;

    const ref = blk: {
        const scope = mlx.engine.enter(tower.s);
        defer scope.end();
        const patches = try mlx.newData(px.ptr, &[_]c_int{ @intCast(n), 96 }, .float32);
        defer _ = mlx.mlx_array_free(patches);
        const out = try tower.forward(patches, gh, gw);
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        break :blk out;
    };
    defer _ = mlx.mlx_array_free(ref);

    const enc_need = try need(&tower, a, n, 256, 0);
    const wide_need = plan.region.withWideHeadroom(enc_need, 256);
    const page: u64 = @max(std.heap.pageSize(), std.heap.page_size_max);
    try std.testing.expect(enc_need.scratch > page);
    const h: u64 = std.mem.alignForward(u64, @max(wide_need.host, page), page);
    const keep: u64 = page;
    const g: u64 = std.mem.alignForward(u64, @max(wide_need.scratch, keep + page), page);
    try core.arenaFor(.{ .h = h, .g = g, .replicas = 2, .alignment = 256, .keep = keep });
    defer core.arenaRelease() catch {};

    var eng: expert_stream.Engine = undefined;
    eng.layers = &.{};
    eng.pending = @splat(null);
    eng.s = tower.s;
    const plans: Plans = .{ .gpa = a, .reach = 1, .host = .{ .alias_engine = &eng, .has_arena = true } };
    defer plans.releaseAliasLease() catch {};

    try std.testing.expect(core.arenaTail() != null);
    try std.testing.expect(!core.arenaLeaseHeld());

    var media = try makeMedia(tower.out_hidden, merged_rows);
    defer _ = mlx.mlx_array_free(media);
    try run(&plans, &tower, &media, 0, std.mem.sliceAsBytes(px), gh, gw);
    try std.testing.expect(core.arenaLeaseHeld());
    try mlx.check(mlx.mlx_array_eval(media));
    const nbytes: usize = merged_rows * tower.out_hidden * 2;
    try std.testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(ref).?[0..nbytes], mlx.mlx_array_data_uint8(media).?[0..nbytes]);

    try plans.releaseAliasLease();
    try std.testing.expect(!core.arenaLeaseHeld());
    try expectError(error.InvalidPatchGrid, run(&plans, &tower, &media, 0, &.{}, gh, gw));
    try std.testing.expect(!core.arenaLeaseHeld());

    try core.beginNarrow();
    defer core.abortNarrow();
    try expectError(error.TensorUnsupported, run(&plans, &tower, &media, 0, std.mem.sliceAsBytes(px), gh, gw));
    try std.testing.expect(!core.arenaLeaseHeld());
}
