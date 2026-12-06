//! Shared D97 static-bill vision encode media buffer, wide execution runner, and dry-probe measurement
//! across Cooler architectures.
//!
//! Every planned vision encode runs through `ArenaHost.beginWide()`, guaranteeing:
//! - Wide-arena tail alias lease acquisition before `core.beginWide()`.
//! - Automatic lease release on `beginWide()` failure, mid-encode abort (`WideFull` or any error), or `endWide()`
//!   failure — structurally eliminating the missing-lease / leaked-lease bug class (`5853a0fd`).
const std = @import("std");
const types = @import("../types.zig");
const error_latch = @import("../error_latch.zig");
const core = @import("../core.zig");
const route = @import("../route.zig");
const in_place = @import("in_place.zig");
const log = @import("../../log.zig");
const plan = @import("plan_api.zig");
const plan_trace = @import("plan_trace.zig");
const arena_host = @import("arena_host.zig");

const ArenaHost = arena_host.ArenaHost;
const Arr = types.Array;

const CoolerBackend = struct {
    pub fn isOurs(a: Arr) bool {
        return core.isOurs(a);
    }
    pub fn isStream(s: types.Stream) bool {
        return core.isStream(s);
    }
    pub fn size(a: Arr) usize {
        return route.arraySize(a);
    }
    pub fn itemSize(a: Arr) usize {
        return route.arrayItemSize(a);
    }
    pub fn sliceUpdate(out: *Arr, dst: Arr, rows: Arr, start: []const c_int, stop: []const c_int, strides: []const c_int, s: types.Stream) !void {
        try error_latch.check(route.mlx_slice_update(out, dst, rows, start.ptr, start.len, stop.ptr, stop.len, strides.ptr, strides.len, s));
    }
    pub fn settleNow(a: Arr) !void {
        try route.settleNow(a);
    }
};

pub const Grid = struct { h: u32, w: u32 };

/// Sorts probe grids deterministically by patch count (`h * w`), then `h`, then `w`.
pub fn sortGrids(grids: []Grid) void {
    std.mem.sort(Grid, grids, {}, struct {
        fn less(_: void, a: Grid, b: Grid) bool {
            const pa = @as(u64, a.h) * a.w;
            const pb = @as(u64, b.h) * b.w;
            if (pa != pb) return pa < pb;
            if (a.h != b.h) return a.h < b.h;
            return a.w < b.w;
        }
    }.less);
}

/// Per-grid dry recording descriptor supplied by the architecture's vision tower.
pub const Spec = struct {
    grid: Grid,
    feat: usize,
    out_dim: u32,
    media_rows: usize,
    dtype: types.DType,
};

/// Page-aligned bytes of one request's `[1, rows, out_dim]` `dtype` Media buffer.
pub fn mediaBytes(out_dim: u32, rows: usize, dtype: types.DType) u64 {
    const elem_bytes: u64 = switch (dtype) {
        .float32 => @sizeOf(f32),
        .bfloat16, .float16 => 2,
        else => @sizeOf(f32),
    };
    return std.mem.alignForward(u64, @max(@as(u64, rows) * out_dim * elem_bytes, 1), std.heap.page_size_min);
}

/// Request's own mmapped `[1, rows, out_dim]` `dtype` Media buffer (never from the pool), unmapped cleanly on release.
pub fn makeMedia(out_dim: u32, rows: usize, dtype: types.DType) !Arr {
    const len: usize = @intCast(mediaBytes(out_dim, rows, dtype));
    const mapped = std.c.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    if (mapped == std.c.MAP_FAILED) return error.OutOfMemory;
    const region = std.heap.c_allocator.create(Region) catch {
        _ = std.c.munmap(@alignCast(mapped), len);
        return error.OutOfMemory;
    };
    region.* = .{ .ptr = @ptrCast(@alignCast(mapped)), .len = len };
    const a = route.wrapOwned(region.ptr, &[_]c_int{ 1, @intCast(rows), @intCast(out_dim) }, dtype, region, Region.release);
    if (a.ctx == null) {
        Region.release(region);
        return error.MediaWrap;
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

/// Writes `[1, r, out_dim]` rows (casting dtype to match `media` when needed) into `media` starting at `row0` in place.
pub fn writeRows(media: *Arr, row0: usize, rows_3d: Arr, out_dim: u32, s: types.Stream) !void {
    const r: c_int = route.getShape(rows_3d)[1];
    const out: c_int = @intCast(out_dim);
    const at: c_int = @intCast(row0);
    if (route.getShape(media.*)[1] < at + r) return error.MediaShort;

    const media_dt = route.arrayDtype(media.*);
    var cast: Arr = .{};
    defer if (cast.ctx != null) {
        _ = route.mlx_array_free(cast);
    };
    const update = if (route.arrayDtype(rows_3d) == media_dt) rows_3d else blk: {
        try error_latch.check(route.mlx_astype(&cast, rows_3d, media_dt, s));
        break :blk cast;
    };
    const next = blk: {
        var up: Arr = .{};
        errdefer _ = route.mlx_array_free(up);
        break :blk try in_place.InPlace.adoptWith(CoolerBackend, media.*, .ring).writeWith(CoolerBackend, &up, update, &.{ 0, at, 0 }, &.{ 1, at + r, out }, s);
    };
    _ = route.mlx_array_free(media.*);
    media.* = next.array;
    try next.landedWith(CoolerBackend, s);
}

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
        if (core.refused_wide) |r| {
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
            var media: Arr = .{};
            defer _ = route.mlx_array_free(media);
            {
                var rec = plan.Recorder.begin(alloc);
                defer rec.deinit();
                var state_driver: plan.Driver = .{ .gpa = alloc };
                defer state_driver.deinit();
                try core.beginRecording(.{ .dry = .{ .driver = &state_driver } }, &rec);
                defer core.endRecording() catch {};
                try error_latch.check(route.freshArray(&media, &[_]c_int{ 1, @intCast(c.spec.media_rows), @intCast(c.spec.out_dim) }, c.spec.dtype));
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

pub fn freeTraces(gpa: std.mem.Allocator, traces: []plan_trace.Trace) void {
    var passes: plan.probe.Passes = .{ .gpa = gpa, .traces = traces };
    passes.deinit();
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
