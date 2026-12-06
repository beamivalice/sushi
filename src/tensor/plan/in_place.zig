//! Pure page-grid sizing math and Cooler `InPlace` buffer primitives extracted from `src/mlx_pages.zig`.
//!
//! Tier 0 / Leaf module: imports ONLY `std` and `../types.zig` (ZERO `mlx.zig`, ZERO `core.zig`,
//! ZERO `route.zig`, ZERO `metal.zig` imports). Wave 2B re-exports these primitives from `src/mlx_pages.zig`
//! and wires `src/tensor/plan/{encode_media,fixed_ring}.zig` directly to this module.
const std = @import("std");
const types = @import("../types.zig");

/// Apple Silicon / MLX page size in bytes (16 KiB).
pub const page: u64 = 16384;

/// PURE: the rows a buffer appended in place holds for `rows`, where `part_bytes` is a row's bytes in each buffer that
/// grows with it: 256-row steps on which every part past a page is a whole number of pages, so whatever buffer MLX's
/// pool hands a part is one MLX donates, and the append writes in place.
pub fn pagedRows(rows: u64, part_bytes: []const u64) u64 {
    var capacity = (rows +| 255) / 256 * 256;
    while (!onPages(capacity, part_bytes)) capacity += 256;
    return capacity;
}

fn onPages(rows: u64, part_bytes: []const u64) bool {
    for (part_bytes) |b| if (!onGrid(rows *| b)) return false;
    return true;
}

/// PURE: whether a buffer of `bytes` is one every append writes in place: within a page, or whole pages.
pub fn onGrid(bytes: u64) bool {
    return bytes <= page or bytes % page == 0;
}

/// PURE: the fewest rows, at least `rows`, of a buffer of `row_bytes` a row that are within a page or whole pages: the
/// finest grid a buffer appended in place can take (`pagedRows` keeps the KV cache's 256-row steps).
pub fn pagedCount(rows: u64, row_bytes: u64) u64 {
    if (row_bytes == 0 or rows *| row_bytes <= page) return rows;
    const step = page / std.math.gcd(page, row_bytes);
    return (rows +| step - 1) / step * step;
}

/// PURE: `pagedCount` for buffers that grow together, a row of each `part_bytes`: the fewest rows on every part's grid.
pub fn pagedCountAll(rows: u64, part_bytes: []const u64) u64 {
    var count = rows;
    while (true) {
        var next = count;
        for (part_bytes) |b| next = @max(next, pagedCount(next, b));
        if (next == count) return count;
        count = next;
    }
}

/// PURE: the bytes one grid step of `pagedCountAll` spans across buffers of `part_bytes` a row: the most the grid adds.
pub fn gridStepBytes(part_bytes: []const u64) u64 {
    var step: u64 = 1;
    for (part_bytes) |b| if (b > 0) {
        const s = page / std.math.gcd(page, b);
        step = step / std.math.gcd(step, s) * s;
    };
    var bytes: u64 = 0;
    for (part_bytes) |b| bytes +|= step *| b;
    return bytes;
}

/// PURE: what an append into a buffer of `bytes` copies when it sits off the page grid: the most MLX's pool hands it
/// (its pages and one more), which MLX never donates. Zero on the grid or within a page, where the append is in place.
pub fn offGridCopyBytes(bytes: u64) u64 {
    if (onGrid(bytes)) return 0;
    return (bytes / page + 2) * page;
}

/// PURE: byte size of a dense tensor of `shape` and `dtype` (saturating on overflow).
pub fn shapeBytes(shape: []const c_int, dtype: types.DType) u64 {
    var bytes: u64 = types.itemSize(dtype);
    for (shape) |d| bytes *|= @intCast(d);
    return bytes;
}

/// Refuses a buffer of `shape` made off the page grid on a non-engine stream. Cooler writes in place at any size.
pub fn requireGrid(shape: []const c_int, dtype: types.DType, is_engine_stream: bool) !void {
    if (is_engine_stream) return;
    if (!onGrid(shapeBytes(shape, dtype))) return error.InPlaceBufferOffPageGrid;
}

/// What grid a buffer written in place keeps: `paged` for one that grows with its rows (written only while it sits on
/// the grid), `ring` for a ring's fixed rows, which keep their size off it.
pub const Grid = enum { paged, ring };

/// Pure Cooler `InPlace` buffer record tracking an array handle, its recorded byte capacity, and grid kind.
/// Parameterized `*With(comptime Backend: type, ...)` primitives let Cooler callers (`encode_media`,
/// `fixed_ring`, `mlx_pages`) share exact slice-update / reserve / growth logic with zero `mlx.zig` import.
pub const InPlace = struct {
    array: types.Array = .{ .ctx = null },
    capacity_bytes: u64 = 0,
    grid: Grid = .paged,

    pub const none: InPlace = .{};

    /// Constructs an `InPlace` record from an already-sized array and its known byte capacity.
    pub fn fromBytes(array: types.Array, capacity_bytes: u64, grid: Grid) InPlace {
        if (array.ctx == null) return .{ .grid = grid };
        return .{ .array = array, .capacity_bytes = capacity_bytes, .grid = grid };
    }

    /// Adopts an existing array by querying its byte capacity once via `Backend`.
    pub fn adoptWith(comptime Backend: type, array: types.Array, grid: Grid) InPlace {
        if (array.ctx == null) return .{ .grid = grid };
        return .{
            .array = array,
            .capacity_bytes = @as(u64, Backend.size(array)) * Backend.itemSize(array),
            .grid = grid,
        };
    }

    /// Pure predicate: true when a `paged` buffer sits off the page grid and is not engine-owned.
    pub fn isOffGrid(self: InPlace, is_ours: bool) bool {
        return self.grid == .paged and !onGrid(self.capacity_bytes) and !is_ours;
    }

    /// Pure writability check: true when on-grid, ring, engine-owned, or targeting Cooler's stream.
    pub fn isWritable(self: InPlace, is_ours: bool, is_engine_stream: bool) bool {
        return !self.isOffGrid(is_ours) or is_engine_stream;
    }

    /// Writes `rows` into the buffer over `[start, stop)` using `Backend.sliceUpdate`.
    /// Refuses an off-grid non-engine buffer on a non-engine stream.
    pub fn writeWith(
        self: InPlace,
        comptime Backend: type,
        out: *types.Array,
        rows: types.Array,
        start: []const c_int,
        stop: []const c_int,
        s: types.Stream,
    ) !InPlace {
        std.debug.assert(start.len == stop.len and start.len <= 8);
        if (!self.isWritable(Backend.isOurs(self.array), Backend.isStream(s))) return error.InPlaceBufferOffPageGrid;
        const strides: [8]c_int = @splat(1);
        try Backend.sliceUpdate(out, self.array, rows, start, stop, strides[0..start.len], s);
        return .{ .array = out.*, .capacity_bytes = self.capacity_bytes, .grid = self.grid };
    }

    /// Settles an in-place write eagerly on Cooler's stream once the caller freed the old handle.
    pub fn landedWith(self: InPlace, comptime Backend: type, s: types.Stream) !void {
        if (Backend.isStream(s) and Backend.isOurs(self.array)) try Backend.settleNow(self.array);
    }

    /// The buffer as another launch leaves it: `array` keeps this buffer's recorded capacity and grid.
    pub fn replaced(self: InPlace, array: types.Array) InPlace {
        return .{ .array = array, .capacity_bytes = self.capacity_bytes, .grid = self.grid };
    }

    /// Another handle to the same buffer (e.g. rollback copy): preserves capacity and grid metadata.
    pub fn shareWith(self: InPlace, comptime Backend: type) InPlace {
        if (self.array.ctx == null) return self;
        var copy: types.Array = .{};
        Backend.arraySet(&copy, self.array);
        return .{ .array = copy, .capacity_bytes = self.capacity_bytes, .grid = self.grid };
    }

    /// Releases the underlying handle via `Backend` and resets to `.none`.
    pub fn deinitWith(self: *InPlace, comptime Backend: type) void {
        if (self.array.ctx != null) Backend.arrayFree(self.array);
        self.* = .none;
    }
};

/// Allocates a zeroed `paged` buffer on `Backend` (checking the page grid on non-engine streams).
pub fn inPlaceBufferWith(comptime Backend: type, shape: []const c_int, dtype: types.DType, s: types.Stream) !InPlace {
    try requireGrid(shape, dtype, Backend.isStream(s));
    return .{
        .array = try zerosWith(Backend, shape, dtype, s),
        .capacity_bytes = shapeBytes(shape, dtype),
        .grid = .paged,
    };
}

/// Allocates an uninitialized row-store buffer via `Backend.reserve` on Cooler's stream, or falls back to
/// `inPlaceBufferWith` on a non-engine stream.
pub fn reserveBufferWith(comptime Backend: type, shape: []const c_int, dtype: types.DType, s: types.Stream) !InPlace {
    if (!Backend.isStream(s)) return inPlaceBufferWith(Backend, shape, dtype, s);
    Backend.roomFor(shape, dtype);
    var made: types.Array = .{};
    errdefer if (made.ctx != null) Backend.arrayFree(made);
    try Backend.reserve(&made, shape, dtype);
    return .{ .array = made, .capacity_bytes = shapeBytes(shape, dtype), .grid = .paged };
}

/// Allocates a zeroed fixed-size `ring` buffer on `Backend`.
pub fn ringBufferWith(comptime Backend: type, shape: []const c_int, dtype: types.DType, s: types.Stream) !InPlace {
    return .{
        .array = try zerosWith(Backend, shape, dtype, s),
        .capacity_bytes = shapeBytes(shape, dtype),
        .grid = .ring,
    };
}

/// Writes `kept` at the front of `made` (taking ownership of `made`, freeing it on failure) and settles eagerly.
pub fn withKeptWith(comptime Backend: type, made: InPlace, kept: types.Array, s: types.Stream) !InPlace {
    var fresh = made;
    errdefer fresh.deinitWith(Backend);
    if (Backend.size(kept) > 0) {
        const ksh = Backend.getShape(kept);
        var start: [8]c_int = @splat(0);
        const next = blk: {
            var up: types.Array = .{};
            errdefer if (up.ctx != null) Backend.arrayFree(up);
            break :blk try fresh.writeWith(Backend, &up, kept, start[0..ksh.len], ksh, s);
        };
        Backend.arrayFree(fresh.array);
        fresh = next;
        try fresh.landedWith(Backend, s);
    }
    return fresh;
}

/// Cooler-side `grownReserve`: reserves `shape` and copies `kept` into its front.
pub fn grownReserveWith(comptime Backend: type, kept: types.Array, shape: []const c_int, dtype: types.DType, s: types.Stream) !InPlace {
    return withKeptWith(Backend, try reserveBufferWith(Backend, shape, dtype, s), kept, s);
}

/// Trims Cooler's pool on an engine stream, or delegates non-engine settle to `Backend.settleNonEngine`.
pub fn settleGrownWith(comptime Backend: type, s: types.Stream) !void {
    if (Backend.isStream(s)) {
        Backend.trim();
    } else {
        try Backend.settleNonEngine(s);
    }
}

fn zerosWith(comptime Backend: type, shape: []const c_int, dtype: types.DType, s: types.Stream) !types.Array {
    Backend.roomFor(shape, dtype);
    var made: types.Array = .{};
    errdefer if (made.ctx != null) Backend.arrayFree(made);
    try Backend.zeros(&made, shape, dtype, s);
    return made;
}
