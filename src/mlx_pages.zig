//! MLX's page grid for a buffer written in place. Re-exports pure page-grid math from
//! `src/tensor/plan/in_place.zig` and wraps `in_place.InPlace` for MLX-facade callers.

pub const page = in_place.page;
pub const pagedRows = in_place.pagedRows;
pub const onGrid = in_place.onGrid;
pub const pagedCount = in_place.pagedCount;
pub const pagedCountAll = in_place.pagedCountAll;
pub const gridStepBytes = in_place.gridStepBytes;
pub const offGridCopyBytes = in_place.offGridCopyBytes;
pub const Grid = in_place.Grid;

const MlxBackend = struct {
    pub fn isOurs(a: mlx.mlx_array) bool {
        return mlx.engine.isOurs(a);
    }
    pub fn isStream(s: mlx.mlx_stream) bool {
        return mlx.engine.isStream(s);
    }
    pub fn size(a: mlx.mlx_array) usize {
        return mlx.mlx_array_size(a);
    }
    pub fn itemSize(a: mlx.mlx_array) usize {
        return mlx.mlx_array_itemsize(a);
    }
    pub fn getShape(a: mlx.mlx_array) []const c_int {
        return mlx.getShape(a);
    }
    pub fn arraySet(dst: *mlx.mlx_array, src: mlx.mlx_array) void {
        _ = mlx.mlx_array_set(dst, src);
    }
    pub fn arrayFree(a: mlx.mlx_array) void {
        _ = mlx.mlx_array_free(a);
    }
    pub fn sliceUpdate(out: *mlx.mlx_array, dst: mlx.mlx_array, rows: mlx.mlx_array, start: []const c_int, stop: []const c_int, strides: []const c_int, s: mlx.mlx_stream) !void {
        try mlx.check(mlx.mlx_slice_update(out, dst, rows, start.ptr, start.len, stop.ptr, stop.len, strides.ptr, strides.len, s));
    }
    pub fn settleNow(a: mlx.mlx_array) !void {
        try mlx.engine.settleNow(a);
    }
    pub fn roomFor(shape: []const c_int, dtype: mlx.mlx_dtype) void {
        mlx.engine.roomFor(shape, dtype);
    }
    pub fn reserve(out: *mlx.mlx_array, shape: []const c_int, dtype: mlx.mlx_dtype) !void {
        try mlx.check(mlx.engine.reserve(out, shape, dtype));
    }
    pub fn zeros(out: *mlx.mlx_array, shape: []const c_int, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) !void {
        try mlx.check(mlx.mlx_zeros(out, shape.ptr, shape.len, dtype, s));
    }
    pub fn trim() void {
        mlx.engine.trim();
    }
    pub fn settleNonEngine(s: mlx.mlx_stream) !void {
        try mlx.check(mlx.mlx_synchronize(s));
        _ = mlx.mlx_clear_cache();
    }
};

/// A buffer rows are written into in place. Only this file makes one (lint `in-place-write` refuses the write
/// anywhere else, and the field below anywhere else): `capacity_bytes` is the buffer's bytes, recorded when it was made
/// or taken, so `write` checks the page grid against it and asks MLX nothing. A write keeps the buffer's shape.
pub const InPlace = struct {
    array: mlx.mlx_array = .{ .ctx = null },
    capacity_bytes: u64 = 0,
    grid: Grid = .paged,

    pub const none: InPlace = .{};

    fn raw(self: InPlace) in_place.InPlace {
        return .{ .array = self.array, .capacity_bytes = self.capacity_bytes, .grid = self.grid };
    }

    fn fromRaw(r: in_place.InPlace) InPlace {
        return .{ .array = r.array, .capacity_bytes = r.capacity_bytes, .grid = r.grid };
    }

    /// An array a holder was handed already made (a restore's exact copy, a disk chunk, a seed): its bytes are read here,
    /// once. One off the grid is held as it is and refuses every write (`write`), so the holder grows it first.
    pub fn adopt(array: mlx.mlx_array, grid: Grid) InPlace {
        return fromRaw(in_place.InPlace.adoptWith(MlxBackend, array, grid));
    }

    /// Whether a write into the buffer could copy all of it on MLX: a `paged` buffer off the page grid that is not the
    /// engine of our own's.
    pub fn offGrid(self: InPlace) bool {
        return self.raw().isOffGrid(mlx.engine.isOurs(self.array));
    }

    /// Whether `write` takes this buffer on `s`; the engine of our own writes in place at any size.
    pub fn writable(self: InPlace, s: mlx.mlx_stream) bool {
        return self.raw().isWritable(mlx.engine.isOurs(self.array), mlx.engine.isStream(s));
    }

    /// THE write of `rows` into the buffer over `[start, stop)`: the result lands in `out`, and the buffer that holds it
    /// comes back. The caller frees the old array. A buffer off the grid is refused, whoever made it.
    pub fn write(self: InPlace, out: *mlx.mlx_array, rows: mlx.mlx_array, start: []const c_int, stop: []const c_int, s: mlx.mlx_stream) !InPlace {
        return fromRaw(try self.raw().writeWith(MlxBackend, out, rows, start, stop, s));
    }

    /// The write landed now, on the engine of our own: called once the caller freed the old array, so the rows go into
    /// the buffer's own bytes at once and no pending write holds the forward's scratch past it (an owner's append is
    /// eager, docs/bill_redesign.md part 8). MLX's own stream keeps its lazy graph.
    pub fn landed(self: InPlace, s: mlx.mlx_stream) !void {
        try self.raw().landedWith(MlxBackend, s);
    }

    /// The buffer as another launch leaves it: `array` is this buffer's own shape (a ring a kernel wrote), so its record
    /// stands. The caller frees the old array.
    pub fn replaced(self: InPlace, array: mlx.mlx_array) InPlace {
        return fromRaw(self.raw().replaced(array));
    }

    /// Another handle to the same buffer (a rollback's saved copy): the record goes with it.
    pub fn share(self: InPlace) InPlace {
        return fromRaw(self.raw().shareWith(MlxBackend));
    }

    pub fn deinit(self: *InPlace) void {
        var r = self.raw();
        r.deinitWith(MlxBackend);
        self.* = .none;
    }
};

/// The constructor of a buffer later rows are written into in place: zeros of `shape`, which the caller sizes on the
/// page grid (`pagedRows`, `pagedCount`). The caller owns the result. Each constructor here takes the engine's room for
/// the buffer once (lint `cache-room`), as admission bills it.
pub fn inPlaceBuffer(shape: []const c_int, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) !InPlace {
    return InPlace.fromRaw(try in_place.inPlaceBufferWith(MlxBackend, shape, dtype, s));
}

/// `inPlaceBuffer` for a row store, whose rows are written before they are read: on the engine of our own nothing fills
/// it (`mlx.engine.reserve`). MLX has no such constructor, and gives zeros.
pub fn reserveBuffer(shape: []const c_int, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) !InPlace {
    return InPlace.fromRaw(try in_place.reserveBufferWith(MlxBackend, shape, dtype, s));
}

/// `inPlaceBuffer` for a ring's fixed rows, which keep their size off the grid (MiMo's sliding window).
pub fn ringBuffer(shape: []const c_int, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) !InPlace {
    return InPlace.fromRaw(try in_place.ringBufferWith(MlxBackend, shape, dtype, s));
}

/// `grownBuffer` for a row store ([rows, cols], `kept` its first rows): the tail is rows written before they are read,
/// so on the engine of our own nothing fills it (`reserveBuffer`).
pub fn grownReserve(kept: mlx.mlx_array, shape: []const c_int, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) !InPlace {
    if (!mlx.engine.isStream(s)) return grownBuffer(kept, shape, 0, dtype, false, s);
    return InPlace.fromRaw(try in_place.grownReserveWith(MlxBackend, kept, shape, dtype, s));
}

/// A buffer of `shape` grown from `kept`, the rows it keeps at the front of `axis`, with a zero tail: one join, so no
/// second whole-size buffer is held while the rows copy. On the grid unless `ring`.
pub fn grownBuffer(kept: mlx.mlx_array, shape: []const c_int, axis: usize, dtype: mlx.mlx_dtype, ring: bool, s: mlx.mlx_stream) !InPlace {
    if (mlx.engine.isStream(s)) {
        const made = if (ring) try in_place.ringBufferWith(MlxBackend, shape, dtype, s) else try in_place.inPlaceBufferWith(MlxBackend, shape, dtype, s);
        return InPlace.fromRaw(try in_place.withKeptWith(MlxBackend, made, kept, s));
    }
    if (!ring) try in_place.requireGrid(shape, dtype, false);
    mlx.engine.roomFor(shape, dtype);
    var tail_shape: [4]c_int = undefined;
    @memcpy(tail_shape[0..shape.len], shape);
    tail_shape[axis] -= mlx.getShape(kept)[axis];
    var tail = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tail);
    try mlx.check(mlx.mlx_zeros(&tail, &tail_shape, shape.len, dtype, s));
    const parts = [_]mlx.mlx_array{ kept, tail };
    const vec = mlx.mlx_vector_array_new_data(&parts, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    var joined = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(joined);
    try mlx.check(mlx.mlx_concatenate_axis(&joined, vec, @intCast(axis), s));
    return .{ .array = joined, .capacity_bytes = in_place.shapeBytes(shape, dtype), .grid = if (ring) .ring else .paged };
}

/// A buffer of exactly `kept`'s rows: one copy of them into a buffer of its own, no zero tail (a cache cut to the rows it
/// holds, `KVCache.shrinkToRows`). The caller owns the result.
pub fn cutBuffer(kept: mlx.mlx_array, s: mlx.mlx_stream) !InPlace {
    const shape = mlx.getShape(kept);
    const dtype = mlx.mlx_array_dtype(kept);
    mlx.engine.roomFor(shape, dtype);
    return .{ .array = try mlx_util.materializedOwnedCopy(s, kept), .capacity_bytes = in_place.shapeBytes(shape, dtype), .grid = .paged };
}

/// After a grown buffer was evaluated and its old handle freed, before the next is rebuilt.
pub fn settleGrown(s: mlx.mlx_stream) !void {
    try in_place.settleGrownWith(MlxBackend, s);
}

test "a buffer made on MLX's page grid takes every append in place while MLX's pool holds buffers a page past it" {
    if (comptime !mlx.enable_mlx) return error.SkipZigTest;
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    // 1,000 rows of 1 KiB are 61.04 pages: the grid gives 1,008 rows, 63 pages, and a free 64-page buffer is donatable.
    const rows: c_int = @intCast(pagedCount(1000, 1024));
    try std.testing.expectError(error.InPlaceBufferOffPageGrid, inPlaceBuffer(&.{ 1000, 512 }, .bfloat16, s));
    try @import("test_support.zig").seedMlxPool(s, 64 * page, 16);
    var buf = try inPlaceBuffer(&.{ rows, 512 }, .bfloat16, s);
    defer buf.deinit();
    var row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row);
    try mlx.check(mlx.mlx_ones(&row, &[_]c_int{ 1, 512 }, 2, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(row));
    var first: ?[*]const u8 = null;
    for (0..8) |i| {
        var up = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(up);
        const at: c_int = @intCast(i);
        const next = try buf.write(&up, row, &.{ at, 0 }, &.{ at + 1, 512 }, s);
        _ = mlx.mlx_array_free(buf.array);
        buf = next;
        try mlx.check(mlx.mlx_array_eval(buf.array));
        try mlx.check(mlx.mlx_synchronize(s));
        const p = mlx.mlx_array_data_uint8(buf.array);
        if (first) |f| try std.testing.expectEqual(f, p) else first = p;
    }
}

const std = @import("std");
const mlx = @import("mlx.zig");
const in_place = @import("tensor/plan/in_place.zig");
const mlx_util = @import("mlx_util.zig");
