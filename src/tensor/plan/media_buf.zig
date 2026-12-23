//! Pure-Cooler vision encode media buffer lifecycle and host/GPU row transfers.
//!
//! Split out of `encode_media.zig` so `cooler.o` can own `readRowsBytes`, `writeRowsBytes`,
//! `makeMedia`, and `writeRows` behind `cooler_call` without importing `arena_host.zig` or
//! `expert_stream.zig`.
const std = @import("std");
const mlx = @import("../../tensor.zig");
const core = @import("../core.zig");
const mlx_pages = @import("../../tensor_pages.zig");
const split = @import("../../unit_split.zig");
const cooler_call = @import("../../cooler_call.zig");

const Arr = mlx.mlx_array;

pub const Error = core.Error || error{ FixedBlocksHeld, InPlaceBufferOffPageGrid, MediaShort, MediaWrap };

pub const Grid = struct { h: u32, w: u32 };

/// Sorts probe grids deterministically by patch count (`h * w`), then `h`, then `w`.
pub fn sortGrids(grids: []Grid) void {
    std.mem.sortUnstable(Grid, grids, {}, struct {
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
    dtype: mlx.mlx_dtype,
};

/// Page-aligned bytes of one request's `[1, rows, out_dim]` `dtype` Media buffer.
pub fn mediaBytes(out_dim: u32, rows: usize, dtype: mlx.mlx_dtype) u64 {
    const elem_bytes: u64 = switch (dtype) {
        .float32 => @sizeOf(f32),
        .bfloat16, .float16 => 2,
        else => @sizeOf(f32),
    };
    return std.mem.alignForward(u64, @max(@as(u64, rows) * out_dim * elem_bytes, 1), std.heap.page_size_min);
}

fn hostElemBytes(dtype: mlx.mlx_dtype) ?usize {
    return switch (dtype) {
        .float32 => @sizeOf(f32),
        .bfloat16, .float16 => 2,
        else => null,
    };
}

pub const RowsBytes = struct {
    bytes: []u8,
    out_dim: u32,
    dtype_raw: u32,
};

/// Copies `[row0 .. row0 + rows]` out of a Cooler `[1, total_rows, out_dim]` Media buffer into owned host RAM.
/// Returns `null` when `media` is not a Cooler 3D tensor, bounds/dtype do not match, payload exceeds `max_bytes`,
/// or host-side allocation OOMs. Propagates Cooler/GPU synchronization and execution failures.
pub fn readRowsBytes(allocator: std.mem.Allocator, media: Arr, row0: usize, rows: usize, max_bytes: u64) Error!?RowsBytes {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("media_buf_readRowsBytes", @TypeOf(readRowsBytes), .{ allocator, media, row0, rows, max_bytes });
    if (core.dryOn() or !core.isOurs(media) or rows == 0 or max_bytes == 0) return null;
    const t = try core.ready(media);
    const sh = t.dims();
    if (sh.len != 3 or sh[0] != 1 or sh[1] <= 0 or sh[2] <= 0) return null;
    const total_rows: usize = @intCast(sh[1]);
    const out_dim: usize = @intCast(sh[2]);
    if (row0 > total_rows or rows > total_rows - row0) return null;
    const dt = t.dtype;
    const eb = hostElemBytes(dt) orelse return null;
    const row_stride = std.math.mul(usize, out_dim, eb) catch return null;
    const off = std.math.mul(usize, row0, row_stride) catch return null;
    const len = std.math.mul(usize, rows, row_stride) catch return null;
    if (len == 0 or len > max_bytes) return null;
    const end = std.math.add(usize, off, len) catch return null;
    if (!t.rowContiguous()) return null;
    const raw = try core.readBytes(t);
    if (end > raw.len) return null;
    const bytes = allocator.dupe(u8, raw[off..end]) catch |err| switch (err) {
        error.OutOfMemory => return null,
    };
    return .{
        .bytes = bytes,
        .out_dim = std.math.cast(u32, out_dim) orelse {
            allocator.free(bytes);
            return null;
        },
        .dtype_raw = @intCast(@backingInt(dt)),
    };
}

/// Writes cached host bytes directly into `[row0 .. row0 + rows]` of a Cooler `[1, total_rows, out_dim]` Media buffer.
/// Returns `true` on match+copy, `false` if shape/dtype/ownership/exclusivity do not match (caller falls back to GPU encode).
/// Propagates Cooler/GPU synchronization and execution failures.
pub fn writeRowsBytes(media: Arr, row0: usize, rows: usize, out_dim: u32, dtype_raw: u32, src: []const u8) Error!bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("media_buf_writeRowsBytes", @TypeOf(writeRowsBytes), .{ media, row0, rows, out_dim, dtype_raw, src });
    if (core.dryOn() or !core.isOurs(media) or rows == 0) return false;
    const t = try core.ready(media);
    const sh = t.dims();
    if (sh.len != 3 or sh[0] != 1 or sh[1] <= 0 or sh[2] <= 0) return false;
    const total_rows: usize = @intCast(sh[1]);
    const media_dim: usize = @intCast(sh[2]);
    if (media_dim != out_dim or row0 > total_rows or rows > total_rows - row0) return false;
    const dt = t.dtype;
    if (@as(u32, @intCast(@backingInt(dt))) != dtype_raw) return false;
    const eb = hostElemBytes(dt) orelse return false;
    const row_stride = std.math.mul(usize, media_dim, eb) catch return false;
    const off = std.math.mul(usize, row0, row_stride) catch return false;
    const len = std.math.mul(usize, rows, row_stride) catch return false;
    if (src.len != len) return false;
    const end = std.math.add(usize, off, len) catch return false;
    if (!t.rowContiguous() or !try core.sole(t.store)) return false;
    const raw = try core.hostBytes(t);
    if (end > raw.len) return false;
    @memcpy(raw[off..end], src);
    return true;
}

/// Request's own mmapped `[1, rows, out_dim]` `dtype` Media buffer (never from the pool), unmapped cleanly on release.
pub fn makeMedia(out_dim: u32, rows: usize, dtype: mlx.mlx_dtype) Error!Arr {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("media_buf_makeMedia", @TypeOf(makeMedia), .{ out_dim, rows, dtype });
    const len: usize = @intCast(mediaBytes(out_dim, rows, dtype));
    const mapped = std.c.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    if (mapped == std.c.MAP_FAILED) return error.OutOfMemory;
    const region = std.heap.c_allocator.create(Region) catch {
        _ = std.c.munmap(@alignCast(mapped), len);
        return error.OutOfMemory;
    };
    region.* = .{ .ptr = @ptrCast(@alignCast(mapped)), .len = len };
    const a = mlx.engine.wrapOwned(region.ptr, &[_]c_int{ 1, @intCast(rows), @intCast(out_dim) }, dtype, region, Region.release);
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
pub fn writeRows(media: *Arr, row0: usize, rows_3d: Arr, out_dim: u32, s: mlx.mlx_stream) Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("media_buf_writeRows", @TypeOf(writeRows), .{ media, row0, rows_3d, out_dim, s });
    const r: c_int = mlx.getShape(rows_3d)[1];
    const out: c_int = @intCast(out_dim);
    const at: c_int = @intCast(row0);
    if (mlx.getShape(media.*)[1] < at + r) return error.MediaShort;

    const media_dt = mlx.mlx_array_dtype(media.*);
    var cast = mlx.mlx_array_new();
    defer if (cast.ctx != null) {
        _ = mlx.mlx_array_free(cast);
    };
    const update = if (mlx.mlx_array_dtype(rows_3d) == media_dt) rows_3d else blk: {
        try mlx.check(mlx.mlx_astype(&cast, rows_3d, media_dt, s));
        break :blk cast;
    };
    const next = blk: {
        var up = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(up);
        break :blk try mlx_pages.InPlace.adopt(media.*, .ring).write(&up, update, &.{ 0, at, 0 }, &.{ 1, at + r, out }, s);
    };
    _ = mlx.mlx_array_free(media.*);
    media.* = next.array;
    next.landed(s) catch |e| {
        if (mlx.engine.isStream(s) and mlx.engine.arenaActive()) mlx.engine.dropPending(next.array);
        return e;
    };
}
