//! Shared D97 static-bill vision encode media buffer, wide execution runner, and dry-probe measurement
//! across Cooler architectures.
//!
//! Every planned vision encode runs through `ArenaHost.beginWide()`, guaranteeing:
//! - Wide-arena tail alias lease acquisition before `core.beginWide()`.
//! - Automatic lease release on `beginWide()` failure, mid-encode abort (`WideFull` or any error), or `endWide()`
//!   failure — structurally eliminating the missing-lease / leaked-lease bug class (`5853a0fd`).
const std = @import("std");
const mlx = @import("../../tensor.zig");
const core = @import("../core.zig");
const mlx_pages = @import("../../tensor_pages.zig");
const log = @import("../../log.zig");
const plan = @import("plan_api.zig");
const plan_trace = @import("plan_trace.zig");
const arena_host = @import("arena_host.zig");
const media_buf = @import("media_buf.zig");

const ArenaHost = arena_host.ArenaHost;
const Arr = mlx.mlx_array;

pub const Grid = media_buf.Grid;
pub const sortGrids = media_buf.sortGrids;
pub const Spec = media_buf.Spec;
pub const mediaBytes = media_buf.mediaBytes;
pub const RowsBytes = media_buf.RowsBytes;
pub const readRowsBytes = media_buf.readRowsBytes;
pub const writeRowsBytes = media_buf.writeRowsBytes;
pub const makeMedia = media_buf.makeMedia;
pub const writeRows = media_buf.writeRows;

/// Runs `encode_fn(tower, media, row0, pixels, grid_h, grid_w)` inside the measured wide arena
/// region (with RAII tail-lease management) when `host != null`, or directly on the pool when `null`.
pub fn runInto(
    comptime TowerPtr: type,
    host: ?*const ArenaHost,
    log_tag: []const u8,
    tower: TowerPtr,
    media: *Arr,
    row0: usize,
    pixels: []const u8,
    grid_h: u32,
    grid_w: u32,
    comptime encode_fn: fn (TowerPtr, *Arr, usize, []const u8, u32, u32) anyerror!void,
) !void {
    const h = host orelse return encode_fn(tower, media, row0, pixels, grid_h, grid_w);
    var wide = try h.beginWide();
    defer wide.deinit();
    encode_fn(tower, media, row0, pixels, grid_h, grid_w) catch |e| {
        wide.deinit();
        if (core.refusedWide()) |r| {
            log.err("{s} an encode of {d} x {d} patches asked {d} KB of the region's {s}, past the {d} KB the load holds\n", .{
                log_tag,
                grid_h,
                grid_w,
                r.asked >> 10,
                if (r.host) "host ring" else "scratch",
                r.room >> 10,
            });
            return error.WideFull;
        }
        return e;
    };
    try wide.finish();
}

/// Dry-records one grid encode across all driver branches under `fill` and zero/spread pixel inputs.
pub fn record(
    gpa: std.mem.Allocator,
    spec: Spec,
    fill: core.Fill,
    spread: bool,
    comptime log_tag: []const u8,
    ctx: anytype,
    comptime encode_fn: anytype,
) ![]plan_trace.Trace {
    const n: usize = @as(usize, spec.grid.h) * spec.grid.w;
    const values = try gpa.alloc(f32, n * spec.feat);
    defer gpa.free(values);
    for (values, 0..) |*x, i| x.* = if (spread) @as(f32, @floatFromInt(@as(i32, @intCast(i % 255)) - 127)) / 64 else 0;
    const pixels = std.mem.sliceAsBytes(values);
    const Ctx = struct {
        spec: Spec,
        fill: core.Fill,
        pixels: []const u8,
        inner: @TypeOf(ctx),
    };
    const recordOne = struct {
        fn f(c: Ctx, alloc: std.mem.Allocator, driver: *plan.Driver) !plan_trace.Trace {
            var media = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(media);
            {
                var rec = plan.Recorder.begin(alloc);
                defer rec.deinit();
                var state_driver: plan.Driver = .{ .gpa = alloc };
                defer state_driver.deinit();
                try core.beginRecording(.{ .dry = .{ .driver = &state_driver } }, &rec);
                defer core.endRecording() catch {};
                try mlx.check(mlx.engine.freshArray(&media, &[_]c_int{ 1, @intCast(c.spec.media_rows), @intCast(c.spec.out_dim) }, c.spec.dtype));
            }
            var rec = plan.Recorder.begin(alloc);
            defer rec.deinit();
            {
                try core.beginRecording(.{ .dry = .{ .driver = driver, .fill = c.fill } }, &rec);
                defer core.endRecording() catch {};
                try encode_fn(c.inner, &media, 0, c.pixels, c.spec.grid.h, c.spec.grid.w);
            }
            return rec.end() catch |e| {
                if (e == error.PlanEscape) log.err("{s} an ask outlives an encode of {d} x {d} patches\n", .{ log_tag, c.spec.grid.h, c.spec.grid.w });
                return e;
            };
        }
    }.f;
    const passes = try plan.probe.recordPasses(gpa, Ctx{ .spec = spec, .fill = fill, .pixels = pixels, .inner = ctx }, recordOne);
    return passes.traces;
}

/// Records `spec` twice (zeros/flat vs ramp/spread) and verifies identical trace shapes.
pub fn recordChecked(
    gpa: std.mem.Allocator,
    spec: Spec,
    comptime log_tag: []const u8,
    ctx: anytype,
    comptime encode_fn: anytype,
) ![]plan_trace.Trace {
    var zeros: plan.probe.Passes = .{ .gpa = gpa, .traces = try record(gpa, spec, .zeros, false, log_tag, ctx, encode_fn) };
    errdefer zeros.deinit();
    var other: plan.probe.Passes = .{ .gpa = gpa, .traces = try record(gpa, spec, .ramp, true, log_tag, ctx, encode_fn) };
    defer other.deinit();
    if (plan.probe.firstPassesDifference(&zeros, &other)) |mm| {
        switch (mm) {
            .pass_count => {},
            .trace => |tr| log.err("{s} an encode of {d} x {d} patches records two shapes over two inputs ({t} at {d})\n", .{
                log_tag,
                spec.grid.h,
                spec.grid.w,
                tr.diff.what,
                tr.diff.at,
            }),
        }
        return error.PlanDataSteers;
    }
    return zeros.traces;
}

/// Measures the shared wide region (`scratch`, `host`) across all `grids`.
pub fn need(
    gpa: std.mem.Allocator,
    grids: []const Grid,
    alignment: u64,
    guard: u64,
    comptime log_tag: []const u8,
    ctx: anytype,
    comptime spec_fn: anytype,
    comptime encode_fn: anytype,
) !plan.region.Need {
    var most: plan.region.Need = .{};
    for (grids) |g| {
        var passes: plan.probe.Passes = .{ .gpa = gpa, .traces = try recordChecked(gpa, spec_fn(ctx, g), log_tag, ctx, encode_fn) };
        defer passes.deinit();
        try plan.probe.foldNeed(gpa, &most, &passes, alignment, guard);
    }
    return most;
}

test "fixed_ring.writeFixed and encode_media.writeRows drop unsettled pending refs on failed landed inside arena" {
    const t = std.testing;
    const fixed_ring = @import("fixed_ring.zig");
    const expectError = @import("../../test_expect.zig").expectError;
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = eng_was;
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const page: u64 = 1 << 20;
    try core.arenaFor(.{ .g = page, .h = page });
    defer core.arenaRelease() catch {};

    // Create an escaped arena array from a deliberately aborted wide arena to force `next.landed(s)` to fail.
    const escaped_src: Arr = blk: {
        try core.beginWide();
        const vals = [_]f32{ 1, 2, 3, 4 };
        const arr = try mlx.newData(&vals, &[_]c_int{ 2, 2 }, .float32);
        core.abortWide();
        break :blk arr;
    };
    defer _ = mlx.mlx_array_free(escaped_src);

    var slot: ?Arr = null;
    defer fixed_ring.freeOne(&slot);
    var media: Arr = .{ .ctx = null };
    defer if (media.ctx != null) {
        _ = mlx.mlx_array_free(media);
    };
    {
        const w = core.widePhase();
        defer w.end();
        try fixed_ring.ensureShape(&slot, &.{ 2, 2 }, .float32, s);
        media = (try mlx_pages.ringBuffer(&.{ 1, 2, 2 }, .float32, s)).array;
    }
    const slot_ptr0 = mlx.engine.storePointer(slot.?);
    const media_ptr0 = mlx.engine.storePointer(media);
    var media_alias = mlx.mlx_array_new();
    defer if (media_alias.ctx != null) {
        _ = mlx.mlx_array_free(media_alias);
    };
    try mlx.check(mlx.mlx_array_set(&media_alias, media));

    {
        try core.beginWide();
        errdefer core.abortWide();
        {
            // 1. writeFixed passes sole() check, then next.landed(s) fails on escaped_src: pending must be dropped.
            try expectError(error.PlanEscape, fixed_ring.writeFixed(&slot, escaped_src, &.{ 2, 2 }, s));
            _ = core.takeRefusal();
            try t.expect(slot != null);
            try t.expectEqual(slot_ptr0, mlx.engine.storePointer(slot.?));

            // 2. encode_media.writeRows on non-sole media inside active arena refuses without leaving pending arena ref.
            const rvals = [_]f32{ 9, 8, 7, 6 };
            const rows = try mlx.newData(&rvals, &[_]c_int{ 1, 2, 2 }, .float32);
            defer _ = mlx.mlx_array_free(rows);
            try expectError(error.PlanEscape, writeRows(&media, 0, rows, 2, s));
            _ = core.takeRefusal();
            try t.expectEqual(media_ptr0, mlx.engine.storePointer(media));
        }
        try core.endWide();
    }

    // Both persistent buffers remain clean and writable in subsequent executions.
    _ = mlx.mlx_array_free(media_alias);
    media_alias = .{ .ctx = null };
    const good_vals = [_]f32{ 11, 12, 13, 14 };
    {
        try core.beginWide();
        errdefer core.abortWide();
        {
            const good = try mlx.newData(&good_vals, &[_]c_int{ 2, 2 }, .float32);
            defer _ = mlx.mlx_array_free(good);
            try fixed_ring.writeFixed(&slot, good, &.{ 2, 2 }, s);
            const good3 = try mlx.newData(&good_vals, &[_]c_int{ 1, 2, 2 }, .float32);
            defer _ = mlx.mlx_array_free(good3);
            try writeRows(&media, 0, good3, 2, s);
        }
        try core.endWide();
    }
    try mlx.check(mlx.mlx_array_eval(slot.?));
    try t.expectEqualSlices(f32, &good_vals, mlx.mlx_array_data_float32(slot.?).?[0..4]);
    try mlx.check(mlx.mlx_array_eval(media));
    try t.expectEqualSlices(f32, &good_vals, mlx.mlx_array_data_float32(media).?[0..4]);
}
