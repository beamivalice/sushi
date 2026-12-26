//! Weights a load builds in its own mappings instead of MLX's allocator, for any arch on Sushi Cooler: a build step
//! writes the bytes on the host into a `model.ownedRegion` and wraps it as an array (`model.wrapOwned`, no copy), so
//! the weight memory is the engine's and a refused import is an error. The helpers name formats, never archs.
const std = @import("std");
const mlx = @import("tensor.zig");
const model = @import("model.zig");
const model_weights = @import("model_weights.zig");
const exl3 = @import("sushi_trellis");
const expectError = @import("test_expect.zig").expectError;

const A = mlx.mlx_array;

fn rowContiguous(x: A) bool {
    const sh = mlx.getShape(x);
    const st = mlx.mlx_array_strides(x);
    var expect: usize = 1;
    var i = sh.len;
    while (i > 0) {
        i -= 1;
        if (sh[i] != 1 and st[i] != expect) return false;
        expect *= @intCast(sh[i]);
    }
    return true;
}

/// `x`'s bytes on the host: evaluated, row-contiguous, `want` bytes.
fn hostBytes(x: A, want: usize) ![]const u8 {
    try mlx.check(mlx.mlx_array_eval(x));
    if (!rowContiguous(x) or mlx.mlx_array_size(x) * mlx.mlx_array_itemsize(x) != want) return error.OwnedSourceLayout;
    const p = mlx.mlx_array_data_uint8(x) orelse return error.OwnedSourceLayout;
    return p[0..want];
}

/// Splits `[0..total)` across up to 8 worker threads when `total >= min_total`, falling back
/// synchronously for the caller's slice and any unspawned tail if thread creation fails.
fn parallelFor(
    total: usize,
    min_total: usize,
    min_per_worker: usize,
    ctx: anytype,
    comptime runRange: fn (@TypeOf(ctx), usize, usize) void,
) void {
    if (total == 0) return;
    if (total < min_total or min_per_worker == 0) {
        runRange(ctx, 0, total);
        return;
    }
    const max_workers: usize = 8;
    const cpu = std.Thread.getCpuCount() catch 1;
    const n_workers = @min(cpu, @min(max_workers, total / min_per_worker));
    if (n_workers <= 1) {
        runRange(ctx, 0, total);
        return;
    }
    const Ctx = @TypeOf(ctx);
    const Runner = struct {
        fn go(c: Ctx, n: usize, w: usize, total_len: usize) void {
            const lo = (total_len * w) / n;
            const hi = (total_len * (w + 1)) / n;
            runRange(c, lo, hi);
        }
    };
    var threads: [max_workers - 1]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (threads[0..spawned]) |th| th.join();
    for (1..n_workers) |w| {
        threads[spawned] = std.Thread.spawn(.{}, Runner.go, .{ ctx, n_workers, w, total }) catch {
            const lo = (total * w) / n_workers;
            runRange(ctx, lo, total);
            break;
        };
        spawned += 1;
    }
    Runner.go(ctx, n_workers, 0, total);
}

fn parallelMemcpy(dst: []u8, src: []const u8) void {
    const Ctx = struct { dst: []u8, src: []const u8 };
    parallelFor(dst.len, 16 << 20, 4 << 20, Ctx{ .dst = dst, .src = src }, struct {
        fn run(c: Ctx, lo: usize, hi: usize) void {
            @memcpy(c.dst[lo..hi], c.src[lo..hi]);
        }
    }.run);
}

/// Vectorized bf16 -> f32 bit widening (`@Vector(8, u16)` -> `@Vector(8, u32)` shifted left 16),
/// bit-for-bit identical to `@as(u32, b) << 16` for every bf16 bit pattern and arbitrary alignment.
pub fn widenBf16ToF32Bits(dst: []align(1) u32, src: []align(1) const u16) void {
    std.debug.assert(dst.len == src.len);
    const U16x8 = @Vector(8, u16);
    const U32x8 = @Vector(8, u32);
    const Shift = @Vector(8, u5);
    const shift16: Shift = @splat(16);
    var i: usize = 0;
    while (i + 8 <= src.len) : (i += 8) {
        const raw: U16x8 = src[i..][0..8].*;
        const wide: U32x8 = @as(U32x8, raw) << shift16;
        dst[i..][0..8].* = @as([8]u32, wide);
    }
    while (i < src.len) : (i += 1) {
        dst[i] = @as(u32, src[i]) << 16;
    }
}

/// Bf16 `x` as f32 in an owned region, bit-equal to MLX's `astype`: the f32 bits are the bf16 bits shifted up.
/// Null when `x` is not bf16 or the f32 copy is under the load's floor (`model.importFloor`); the caller then casts.
pub fn widenF32(x: A) !?A {
    if (mlx.mlx_array_dtype(x) != .bfloat16) return null;
    const n = mlx.mlx_array_size(x);
    if (n * 4 < model_weights.importFloor(mlx.engine.ownWeights())) return null;
    const src = std.mem.bytesAsSlice(u16, try hostBytes(x, n * 2));
    var region: ?*model_weights.MappedRegion = try model_weights.ownedRegion(n * 4);
    errdefer if (region) |r| model_weights.destroyRegion(r);
    const dst = std.mem.bytesAsSlice(u32, region.?.ptr[0 .. n * 4]);
    const Ctx = struct { dst: []align(1) u32, src: []align(1) const u16 };
    parallelFor(n, 4 << 20, 1 << 20, Ctx{ .dst = dst, .src = src }, struct {
        fn run(c: Ctx, lo: usize, hi: usize) void {
            widenBf16ToF32Bits(c.dst[lo..hi], c.src[lo..hi]);
        }
    }.run);
    return try model_weights.wrapOwned(&region, mlx.getShape(x), .float32);
}

/// An fp8 weight's `[ceil(out / 32), in / 32]` block scales, each row repeated down its 32 weight rows, as
/// `mlx_repeat_axis` on axis 0 would, in an owned region viewed as the first `out` rows; null under the load's floor.
pub fn repeatRows(scales: A, out: usize) !?A {
    const sh = mlx.getShape(scales);
    if (sh.len != 2 or mlx.mlx_array_itemsize(scales) != 1) return error.OwnedSourceLayout;
    const blocks: usize = @intCast(sh[0]);
    const cols: usize = @intCast(sh[1]);
    if (out > blocks * 32) return error.OwnedSourceLayout;
    const total = blocks * 32 * cols;
    if (total < model_weights.importFloor(mlx.engine.ownWeights())) return null;
    const src = try hostBytes(scales, blocks * cols);
    var region: ?*model_weights.MappedRegion = try model_weights.ownedRegion(total);
    errdefer if (region) |r| model_weights.destroyRegion(r);
    const dst = region.?.ptr[0..total];
    const Ctx = struct { dst: []u8, src: []const u8, cols: usize };
    const min_blocks = if (cols == 0) blocks + 1 else @max(@as(usize, 1), (4 << 20) / (32 * cols));
    const blocks_per_worker = if (cols == 0) 1 else @max(@as(usize, 1), (1 << 20) / (32 * cols));
    parallelFor(blocks, min_blocks, blocks_per_worker, Ctx{ .dst = dst, .src = src, .cols = cols }, struct {
        fn run(c: Ctx, lo_block: usize, hi_block: usize) void {
            for (lo_block..hi_block) |b| {
                const src_row = c.src[b * c.cols ..][0..c.cols];
                const base = b * 32;
                for (0..32) |k| {
                    @memcpy(c.dst[(base + k) * c.cols ..][0..c.cols], src_row);
                }
            }
        }
    }.run);
    return try model_weights.wrapOwned(&region, &.{ @intCast(out), @intCast(cols) }, mlx.mlx_array_dtype(scales));
}

/// How `stack` joins its parts.
pub const StackKind = enum {
    /// `[1, in/16, out_i/16, n]` joined on axis 2.
    trellis,
    /// `[1, w]` rows joined on axis 0 (`suh`).
    rows,
    /// `[1, w_i]` joined on axis 1 (`svh`).
    cols,
    /// Each expert's `[rows, cols]` on a new leading axis, as `mlx_stack_axis` on axis 0 (a routed bank).
    experts,
};

/// `parts` stacked as `mlx_concatenate_axis` (or, for `experts`, `mlx_stack_axis`) would on the axis of `kind`, in an
/// owned region; null when the result is under the load's floor (`model.importFloor`).
pub fn stack(parts: []const A, kind: StackKind) !?A {
    if (parts.len == 0) return error.OwnedSourceLayout;
    const first = parts[0];
    const item = mlx.mlx_array_itemsize(first);
    const dtype = mlx.mlx_array_dtype(first);
    var total: usize = 0;
    for (parts) |p| total += mlx.mlx_array_size(p) * item;
    if (total < model_weights.importFloor(mlx.engine.ownWeights())) return null;
    const sh0 = mlx.getShape(first);
    if (kind == .trellis and sh0.len != 4) return error.OwnedSourceLayout;
    const ndim = sh0.len + @intFromBool(kind == .experts);
    if (ndim > 4) return error.OwnedSourceLayout;
    var shape: [4]c_int = @splat(0);
    @memcpy(shape[ndim - sh0.len .. ndim], sh0);
    switch (kind) {
        .trellis => shape[2] = 0,
        .rows, .experts => shape[0] = 0,
        .cols => shape[1] = 0,
    }
    const axis: usize = switch (kind) {
        .trellis => 2,
        .rows, .experts => 0,
        .cols => 1,
    };
    for (parts) |p| {
        const sh = mlx.getShape(p);
        if (sh.len != sh0.len or mlx.mlx_array_dtype(p) != dtype) return error.OwnedSourceLayout;
        if (kind != .experts and axis >= sh.len) return error.OwnedSourceLayout;
        for (sh, sh0, 0..) |d, d0, i| {
            if (d < 0) return error.OwnedSourceLayout;
            if (kind != .experts and i != axis and d != d0) return error.OwnedSourceLayout;
        }
        switch (kind) {
            .trellis => shape[2] = std.math.add(c_int, shape[2], sh[2]) catch return error.OwnedSourceLayout,
            .rows => shape[0] = std.math.add(c_int, shape[0], sh[0]) catch return error.OwnedSourceLayout,
            .cols => shape[1] = std.math.add(c_int, shape[1], sh[1]) catch return error.OwnedSourceLayout,
            .experts => {
                if (!std.mem.eql(c_int, sh, sh0)) return error.OwnedSourceLayout;
                shape[0] = std.math.add(c_int, shape[0], 1) catch return error.OwnedSourceLayout;
            },
        }
    }
    var region: ?*model_weights.MappedRegion = try model_weights.ownedRegion(total);
    errdefer if (region) |r| model_weights.destroyRegion(r);
    const out = region.?.ptr[0..total];
    var at: usize = 0;
    const interleaved = kind == .trellis or (kind == .cols and shape[0] > 1);
    if (interleaved) {
        // Iterate parts on the outer loop so each source part is evaluated and streamed sequentially ONCE,
        // with zero temporary heap allocation for any `parts.len`.
        var rows_n: usize = 1;
        for (shape[0..axis]) |d| rows_n *= @intCast(d);
        var row_elems: usize = 1;
        for (shape[axis..ndim]) |d| row_elems *= @intCast(d);
        const row_stride = row_elems * item;
        var col: usize = 0;
        for (parts) |p| {
            const sh = mlx.getShape(p);
            var w: usize = 1;
            for (sh[axis..]) |d| w *= @intCast(d);
            const src = try hostBytes(p, mlx.mlx_array_size(p) * item);
            const col_bytes = col * item;
            const w_bytes = w * item;
            const Ctx = struct { out: []u8, src: []const u8, row_stride: usize, col_bytes: usize, w_bytes: usize };
            const min_rows = if (w_bytes == 0) rows_n + 1 else @max(@as(usize, 1), (16 << 20) / w_bytes);
            const rows_per_worker = if (w_bytes == 0) 1 else @max(@as(usize, 1), (4 << 20) / w_bytes);
            parallelFor(rows_n, min_rows, rows_per_worker, Ctx{
                .out = out,
                .src = src,
                .row_stride = row_stride,
                .col_bytes = col_bytes,
                .w_bytes = w_bytes,
            }, struct {
                fn run(c: Ctx, lo: usize, hi: usize) void {
                    for (lo..hi) |r| {
                        @memcpy(c.out[r * c.row_stride + c.col_bytes ..][0..c.w_bytes], c.src[r * c.w_bytes ..][0..c.w_bytes]);
                    }
                }
            }.run);
            col += w;
        }
    } else {
        for (parts) |p| {
            const bytes = mlx.mlx_array_size(p) * item;
            parallelMemcpy(out[at..][0..bytes], try hostBytes(p, bytes));
            at += bytes;
        }
    }
    return try model_weights.wrapOwned(&region, shape[0..ndim], dtype);
}

/// Copies `x`'s slice `[lo..hi)` along `axis` into a row-contiguous owned region (or contiguous MLX array
/// when smaller than `importFloor`). Used by TP weight sharding so each rank keeps only its local slice.
pub fn sliceOwned(x: A, axis: usize, lo: usize, hi: usize, s: mlx.mlx_stream) !A {
    const sh = mlx.getShape(x);
    if (axis >= sh.len or sh.len > 6) return error.OwnedSourceLayout;
    const dim: usize = std.math.cast(usize, sh[axis]) orelse return error.OwnedSourceLayout;
    if (lo >= hi or hi > dim) return error.OwnedSourceLayout;
    const item = mlx.mlx_array_itemsize(x);
    const dtype = mlx.mlx_array_dtype(x);
    var outer: usize = 1;
    for (sh[0..axis]) |d| outer *= std.math.cast(usize, d) orelse return error.OwnedSourceLayout;
    var inner_elems: usize = 1;
    for (sh[axis + 1 ..]) |d| inner_elems *= std.math.cast(usize, d) orelse return error.OwnedSourceLayout;
    const slice_d = hi - lo;
    const total_elems = outer * slice_d * inner_elems;
    const total_bytes = total_elems * item;

    if (total_bytes >= model_weights.importFloor(mlx.engine.ownWeights())) {
        const full_bytes = mlx.mlx_array_size(x) * item;
        const src = try hostBytes(x, full_bytes);
        var region: ?*model_weights.MappedRegion = try model_weights.ownedRegion(total_bytes);
        errdefer if (region) |r| model_weights.destroyRegion(r);
        const dst = region.?.ptr[0..total_bytes];
        const inner_bytes = inner_elems * item;
        const src_stride = dim * inner_bytes;
        const dst_stride = slice_d * inner_bytes;
        const lo_bytes = lo * inner_bytes;
        if (outer == 1) {
            parallelMemcpy(dst, src[lo_bytes..][0..dst_stride]);
        } else {
            const Ctx = struct { dst: []u8, src: []const u8, src_stride: usize, dst_stride: usize, lo_bytes: usize };
            const min_rows = if (dst_stride == 0) outer + 1 else @max(@as(usize, 1), (16 << 20) / dst_stride);
            const rows_per_worker = if (dst_stride == 0) 1 else @max(@as(usize, 1), (4 << 20) / dst_stride);
            parallelFor(outer, min_rows, rows_per_worker, Ctx{
                .dst = dst,
                .src = src,
                .src_stride = src_stride,
                .dst_stride = dst_stride,
                .lo_bytes = lo_bytes,
            }, struct {
                fn run(c: Ctx, r_lo: usize, r_hi: usize) void {
                    for (r_lo..r_hi) |r| {
                        @memcpy(c.dst[r * c.dst_stride ..][0..c.dst_stride], c.src[r * c.src_stride + c.lo_bytes ..][0..c.dst_stride]);
                    }
                }
            }.run);
        }
        var out_shape: [6]c_int = undefined;
        for (sh, 0..) |d, i| out_shape[i] = if (i == axis) @intCast(slice_d) else d;
        return try model_weights.wrapOwned(&region, out_shape[0..sh.len], dtype);
    }

    var start: [6]c_int = @splat(0);
    var stop: [6]c_int = undefined;
    var strides: [6]c_int = @splat(1);
    for (sh, 0..) |d, i| stop[i] = d;
    start[axis] = @intCast(lo);
    stop[axis] = @intCast(hi);
    var sliced = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sliced);
    try mlx.check(mlx.mlx_slice(&sliced, x, &start, sh.len, &stop, sh.len, &strides, sh.len, s));
    var cont = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cont);
    try mlx.check(mlx.mlx_contiguous(&cont, sliced, false, s));
    try mlx.check(mlx.mlx_array_eval(cont));
    return cont;
}

/// Half-open global expert-ID range `[lo, hi)` for TP expert-ID sharding.
pub const ExpertRange = struct {
    lo: usize,
    hi: usize,
};

/// Called after group `g`'s source arrays are copied, so the caller can free them before the next group.
pub const Release = struct {
    ctx: ?*anyopaque,
    run: *const fn (?*anyopaque, usize) void,
};

fn gridOf(order: exl3.format.TileOrder, shape: []const c_int) ?exl3.group_layout.TileDims {
    var wide: [5]u64 = undefined;
    if (shape.len > wide.len) return null;
    for (shape, 0..) |d, i| wide[i] = std.math.cast(u64, d) orelse return null;
    return exl3.group_layout.tileDims(order, wide[0..shape.len]);
}

/// The ragged bank `exl3.Ragged.init` builds from `banks`, with its nine storage arrays in owned regions: each
/// projection's trellis and scales are the groups' bytes back to back. `order` is how the trellis arrays are shaped.
pub fn raggedOwned(s: mlx.mlx_stream, banks: []const exl3.Bank, order: exl3.format.TileOrder, release: ?Release) !exl3.Ragged {
    return raggedOwnedRange(s, banks, order, release, null);
}

/// `raggedOwned` restricted to global expert-ID slice `range` (`[lo, hi)`), intersecting each rate group `g0..gN`
/// cleanly and copying only the overlapping rows directly into local-sized owned regions.
pub fn raggedOwnedRange(s: mlx.mlx_stream, banks: []const exl3.Bank, order: exl3.format.TileOrder, release: ?Release, range: ?ExpertRange) !exl3.Ragged {
    const max_groups = exl3.group_layout.max_groups;
    if (banks.len == 0 or banks.len > max_groups) return error.TrellisGroupMissing;
    if (range) |r| if (r.lo >= r.hi) return error.BadTrellisShape;
    const g0 = gridOf(order, mlx.getShape(banks[0].gate.trellis)) orelse return error.BadTrellisShape;
    const hidden: usize = @intCast(g0.it * 16);
    const inter: usize = @intCast(g0.ot * 16);
    var pools: [max_groups]exl3.rate_groups.Pool = undefined;
    var sub_los: [max_groups]usize = @splat(0);
    var sub_es: [max_groups]usize = @splat(0);
    var trellis_bytes: [3]usize = @splat(0);
    var rows: usize = 0;
    var out_groups: usize = 0;
    var global_at: usize = 0;
    for (banks, 0..) |bank, g| {
        const e = mlx.getShape(bank.gate.trellis)[0];
        const eu: usize = std.math.cast(usize, e) orelse return error.BadTrellisShape;
        var rates: [3]u32 = undefined;
        var per_exp_trellis: [3]usize = undefined;
        for ([3]exl3.Proj{ bank.gate, bank.up, bank.down }, 0..) |p, pi| {
            const in: usize = if (pi == 2) inter else hidden;
            const out: usize = if (pi == 2) hidden else inter;
            const sh = mlx.getShape(p.trellis);
            const ss = mlx.getShape(p.suh);
            const sv = mlx.getShape(p.svh);
            const grid = gridOf(order, sh) orelse return error.BadTrellisShape;
            if (sh[0] != e or grid.it * 16 != in or grid.ot * 16 != out or mlx.mlx_array_dtype(p.trellis) != .uint16 or
                ss.len != 2 or ss[0] != e or ss[1] != in or sv.len != 2 or sv[0] != e or sv[1] != out or
                mlx.mlx_array_dtype(p.suh) != .float16 or mlx.mlx_array_dtype(p.svh) != .float16) return error.BadTrellisShape;
            rates[pi] = (exl3.format.kFromPackedDim(@intCast(grid.n)) orelse return error.BadTrellisShape).n;
            const total_t = mlx.mlx_array_size(p.trellis) * 2;
            if (eu == 0 or total_t % eu != 0) return error.BadTrellisShape;
            per_exp_trellis[pi] = total_t / eu;
        }
        const g_lo = global_at;
        const g_hi = global_at + eu;
        global_at = g_hi;
        const take_lo = if (range) |r| @max(g_lo, r.lo) else g_lo;
        const take_hi = if (range) |r| @min(g_hi, r.hi) else g_hi;
        if (take_lo < take_hi) {
            const sub_lo = take_lo - g_lo;
            const sub_e = take_hi - take_lo;
            sub_los[g] = sub_lo;
            sub_es[g] = sub_e;
            pools[out_groups] = .{ .slots = @intCast(sub_e), .rates = rates };
            out_groups += 1;
            for (0..3) |pi| trellis_bytes[pi] += sub_e * per_exp_trellis[pi];
            rows += sub_e;
        }
    }
    if (range) |r| {
        if (r.hi > global_at or rows != r.hi - r.lo or out_groups == 0) return error.BadTrellisShape;
    }

    var regions: [9]?*model_weights.MappedRegion = @splat(null);
    errdefer for (regions) |r| if (r) |p| model_weights.destroyRegion(p);
    for (0..3) |pi| {
        const in: usize = if (pi == 2) inter else hidden;
        const out: usize = if (pi == 2) hidden else inter;
        regions[pi] = try model_weights.ownedRegionDeferredPin(trellis_bytes[pi]);
        regions[3 + pi] = try model_weights.ownedRegionDeferredPin(rows * in * 2);
        regions[6 + pi] = try model_weights.ownedRegionDeferredPin(rows * out * 2);
    }
    var at: [9]usize = @splat(0);
    for (banks, 0..) |bank, g| {
        const sub_e = sub_es[g];
        if (sub_e > 0) {
            const eu: usize = @intCast(mlx.getShape(bank.gate.trellis)[0]);
            const sub_lo = sub_los[g];
            for ([3]exl3.Proj{ bank.gate, bank.up, bank.down }, 0..) |p, pi| {
                for ([3]A{ p.trellis, p.suh, p.svh }, 0..) |a, part| {
                    const slot = part * 3 + pi;
                    const full_bytes = mlx.mlx_array_size(a) * mlx.mlx_array_itemsize(a);
                    const row_bytes = full_bytes / eu;
                    const copy_bytes = sub_e * row_bytes;
                    const src = try hostBytes(a, full_bytes);
                    parallelMemcpy(regions[slot].?.ptr[at[slot]..][0..copy_bytes], src[sub_lo * row_bytes ..][0..copy_bytes]);
                    at[slot] += copy_bytes;
                }
            }
        }
        if (release) |r| r.run(r.ctx, g);
    }

    var arrays: [9]A = @splat(.{ .ctx = null });
    defer for (arrays) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    for (0..3) |pi| {
        const in: c_int = @intCast(if (pi == 2) inter else hidden);
        const out: c_int = @intCast(if (pi == 2) hidden else inter);
        const rc: c_int = @intCast(rows);
        arrays[pi] = try model_weights.wrapOwned(&regions[pi], &.{@intCast(trellis_bytes[pi] / 2)}, .uint16);
        arrays[3 + pi] = try model_weights.wrapOwned(&regions[3 + pi], &.{ rc, in }, .float16);
        arrays[6 + pi] = try model_weights.wrapOwned(&regions[6 + pi], &.{ rc, out }, .float16);
    }
    var rb = try exl3.Ragged.initPools(s, @intCast(hidden), @intCast(inter), pools[0..out_groups], arrays[0..3].*, arrays[3..6].*, arrays[6..9].*);
    rb.tile_major = order == .pair_major;
    return rb;
}

/// What an owned set holds, by where its buffers live.
pub const Audit = struct {
    /// Arrays whose data lies in an owned region, and their bytes.
    owned_arrays: usize = 0,
    owned_bytes: u64 = 0,
    /// The others, which MLX's allocator holds, and their bytes (one buffer once).
    mlx_arrays: usize = 0,
    mlx_bytes: u64 = 0,
    /// Of those, the arrays of at least `import_min_bytes`.
    mlx_large: usize = 0,
    /// Tensors of the engine of our own outside every region: its pool's, under every forward's cap.
    pool_arrays: usize = 0,
    pool_bytes: u64 = 0,
};

/// Classifies `arrays` by whether their data pointer lies in an owned region. Evaluates them.
pub fn audit(gpa: std.mem.Allocator, arrays: []const A) !Audit {
    var out: Audit = .{};
    var seen: std.AutoHashMapUnmanaged(usize, void) = .empty;
    defer seen.deinit(gpa);
    for (arrays) |a| {
        if (a.ctx == null) continue;
        try mlx.check(mlx.mlx_array_eval(a));
        const bytes: u64 = mlx.mlx_array_size(a) * mlx.mlx_array_itemsize(a);
        // A weight the engine wraps may be a strided view, which has no host pointer of its own: its store's does.
        const ptr: ?[*]const u8 = if (mlx.engine.isOurs(a)) mlx.engine.storePointer(a) else mlx.mlx_array_data_uint8(a);
        if (ptr != null and model_weights.ownsPointer(ptr)) {
            out.owned_arrays += 1;
            out.owned_bytes += bytes;
            continue;
        }
        if ((try seen.getOrPut(gpa, @intFromPtr(ptr))).found_existing) continue;
        if (mlx.engine.isOurs(a)) {
            out.pool_arrays += 1;
            out.pool_bytes += bytes;
            continue;
        }
        out.mlx_arrays += 1;
        out.mlx_bytes += bytes;
        if (bytes >= model.shared().import_min_bytes) out.mlx_large += 1;
    }
    return out;
}

const testing = std.testing;

/// A fresh MLX array of `shape`/`dtype` filled with random bytes.
fn randomArray(rng: *std.Random.DefaultPrng, shape: []const c_int, dtype: mlx.mlx_dtype) !A {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const bytes = try testing.allocator.alloc(u8, n * 2);
    defer testing.allocator.free(bytes);
    rng.random().bytes(bytes);
    const a = try mlx.newData(bytes.ptr, shape, dtype);
    try mlx.check(mlx.mlx_array_eval(a));
    return a;
}

fn expectSameBytes(want: A, got: A) !void {
    try mlx.check(mlx.mlx_array_eval(want));
    try mlx.check(mlx.mlx_array_eval(got));
    try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
    try testing.expectEqual(mlx.mlx_array_dtype(want), mlx.mlx_array_dtype(got));
    const n = mlx.mlx_array_size(want) * mlx.mlx_array_itemsize(want);
    try testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(want).?[0..n], mlx.mlx_array_data_uint8(got).?[0..n]);
}

test "owned weights: the owned ragged bank is exl3.Ragged.init's storage, meta, views and offsets" {
    try mlx.requireGpu();
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    var rng = std.Random.DefaultPrng.init(7);
    // Three groups of different sizes and rates over hidden 128, inter 64.
    const experts = [_]c_int{ 2, 3, 1 };
    const rates = [_][3]c_int{ .{ 32, 48, 32 }, .{ 64, 32, 48 }, .{ 48, 48, 64 } };
    var banks: [3]exl3.Bank = undefined;
    defer for (banks) |b| for ([_]A{ b.gate.trellis, b.gate.suh, b.gate.svh, b.up.trellis, b.up.suh, b.up.svh, b.down.trellis, b.down.suh, b.down.svh }) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (&banks, experts, rates) |*b, e, r| {
        b.gate = .{ .trellis = try randomArray(&rng, &.{ e, 8, 4, r[0] }, .uint16), .suh = try randomArray(&rng, &.{ e, 128 }, .float16), .svh = try randomArray(&rng, &.{ e, 64 }, .float16) };
        b.up = .{ .trellis = try randomArray(&rng, &.{ e, 8, 4, r[1] }, .uint16), .suh = try randomArray(&rng, &.{ e, 128 }, .float16), .svh = try randomArray(&rng, &.{ e, 64 }, .float16) };
        b.down = .{ .trellis = try randomArray(&rng, &.{ e, 4, 8, r[2] }, .uint16), .suh = try randomArray(&rng, &.{ e, 64 }, .float16), .svh = try randomArray(&rng, &.{ e, 128 }, .float16) };
    }
    var want = try exl3.Ragged.init(cpu, &banks);
    defer want.deinit();
    const Released = struct {
        var seen: usize = 0;
        fn run(_: ?*anyopaque, g: usize) void {
            seen += 1;
            std.debug.assert(g + 1 == seen);
        }
    };
    const pin = @import("wired_pin.zig");
    model_weights.joinAndPinPending();
    const mode = pin.getMode();
    pin.setMode(.auto);
    defer pin.setMode(mode);
    const Hooks = struct {
        var calls: usize = 0;
        fn lock(_: [*]const u8, _: usize) i32 {
            calls += 1;
            return 0;
        }
        fn unlock(_: [*]const u8, _: usize) void {}
    };
    pin.setHooksForTest(Hooks.lock, Hooks.unlock);
    defer pin.setHooksForTest(null, null);
    var got = try raggedOwned(cpu, &banks, .pack, .{ .ctx = null, .run = Released.run });
    defer got.deinit();
    try testing.expectEqual(banks.len, Released.seen);
    try testing.expectEqual(@as(usize, 0), Hooks.calls);
    model_weights.joinAndPinPending();
    try testing.expectEqual(@as(usize, 9), Hooks.calls);

    try testing.expectEqual(want.count, got.count);
    try testing.expectEqual(want.experts, got.experts);
    try testing.expectEqual(want.hidden, got.hidden);
    try testing.expectEqual(want.inter, got.inter);
    try testing.expectEqual(want.view_count, got.view_count);
    try testing.expectEqual(want.tile_major, got.tile_major);
    try testing.expectEqual(want.prefill_only, got.prefill_only);
    for (0..want.count) |g| {
        try testing.expectEqual(want.base[g], got.base[g]);
        try testing.expectEqual(want.experts_of[g], got.experts_of[g]);
        try testing.expectEqual(want.rates[g], got.rates[g]);
    }
    for (want.storage(), got.storage()) |w, a| try expectSameBytes(w, a);
    for (0..3) |pi| try testing.expect(model_weights.ownsPointer(mlx.mlx_array_data_uint8(got.trellis[pi])) and model_weights.ownsPointer(mlx.mlx_array_data_uint8(got.suh[pi])) and model_weights.ownsPointer(mlx.mlx_array_data_uint8(got.svh[pi])));
    // Each view reads the same shape at the same offset into its storage.
    for (want.views[0..want.view_count], got.views[0..got.view_count]) |wv, gv| {
        for ([3]exl3.Proj{ wv.gate, wv.up, wv.down }, [3]exl3.Proj{ gv.gate, gv.up, gv.down }, 0..) |wp, gp, pi| {
            const w_storage = [3]A{ want.trellis[pi], want.suh[pi], want.svh[pi] };
            const g_storage = [3]A{ got.trellis[pi], got.suh[pi], got.svh[pi] };
            for ([3]A{ wp.trellis, wp.suh, wp.svh }, [3]A{ gp.trellis, gp.suh, gp.svh }, w_storage, g_storage) |w, a, ws, gs| {
                try expectSameBytes(w, a);
                const w_at = @intFromPtr(mlx.mlx_array_data_uint8(w).?) - @intFromPtr(mlx.mlx_array_data_uint8(ws).?);
                const g_at = @intFromPtr(mlx.mlx_array_data_uint8(a).?) - @intFromPtr(mlx.mlx_array_data_uint8(gs).?);
                try testing.expectEqual(w_at, g_at);
            }
        }
    }
}

test "owned weights: the stacks are mlx_concatenate_axis's bytes on each axis" {
    try mlx.requireGpu();
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    const min = model.shared().import_min_bytes;
    model.shared().import_min_bytes = 1;
    defer model.shared().import_min_bytes = min;
    var rng = std.Random.DefaultPrng.init(11);
    const cases = [_]struct { kind: StackKind, axis: c_int, shapes: [3][4]c_int, dtype: mlx.mlx_dtype }{
        .{ .kind = .trellis, .axis = 2, .shapes = .{ .{ 1, 8, 6, 32 }, .{ 1, 8, 4, 32 }, .{ 1, 8, 2, 32 } }, .dtype = .uint16 },
        .{ .kind = .rows, .axis = 0, .shapes = .{ .{ 1, 128, 0, 0 }, .{ 1, 128, 0, 0 }, .{ 1, 128, 0, 0 } }, .dtype = .float16 },
        .{ .kind = .cols, .axis = 1, .shapes = .{ .{ 1, 96, 0, 0 }, .{ 1, 64, 0, 0 }, .{ 1, 32, 0, 0 } }, .dtype = .float16 },
    };
    for (cases) |c| {
        var parts: [3]A = undefined;
        const nd: usize = if (c.kind == .trellis) 4 else 2;
        for (&parts, c.shapes) |*p, sh| p.* = try randomArray(&rng, sh[0..nd], c.dtype);
        defer for (parts) |p| {
            _ = mlx.mlx_array_free(p);
        };
        const vec = mlx.mlx_vector_array_new_data(&parts, parts.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        var want = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(want);
        try mlx.check(mlx.mlx_concatenate_axis(&want, vec, c.axis, cpu));
        const got = (try stack(&parts, c.kind)).?;
        defer _ = mlx.mlx_array_free(got);
        try expectSameBytes(want, got);
        try testing.expect(model_weights.ownsPointer(mlx.mlx_array_data_uint8(got)));
    }
    model.shared().import_min_bytes = 1 << 20;
    const tiny = try randomArray(&rng, &.{ 1, 8 }, .float16);
    defer _ = mlx.mlx_array_free(tiny);
    try testing.expect((try stack(&.{ tiny, tiny }, .rows)) == null);
}

test "owned weights: a bf16 tensor widens to MLX's astype f32 bits, NaN, Inf and denormals included" {
    try mlx.requireGpu();
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    const min = model.shared().import_min_bytes;
    model.shared().import_min_bytes = 1;
    defer model.shared().import_min_bytes = min;
    var bits: [4096]u16 = undefined;
    var rng = std.Random.DefaultPrng.init(3);
    rng.random().bytes(std.mem.sliceAsBytes(&bits));
    // 0x7fc0 quiet NaN, 0xffc1 negative NaN with a payload, 0x7f80/0xff80 +-Inf, 0x8000 -0, 0x0001 denormal.
    const special = [_]u16{ 0x7fc0, 0xffc1, 0x7f80, 0xff80, 0x8000, 0x0001 };
    @memcpy(bits[0..special.len], &special);
    const x = mlx.mlx_array_new_data(&bits, &[_]c_int{ 64, 64 }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(x);
    var want = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(want);
    try mlx.check(mlx.mlx_astype(&want, x, .float32, cpu));
    const got = (try widenF32(x)).?;
    defer _ = mlx.mlx_array_free(got);
    try expectSameBytes(want, got);
    try testing.expect(model_weights.ownsPointer(mlx.mlx_array_data_uint8(got)));
    const f32_bits = std.mem.bytesAsSlice(u32, mlx.mlx_array_data_uint8(got).?[0 .. special.len * 4]);
    try testing.expectEqual(@as(u32, 0x7fc00000), f32_bits[0]);
    try testing.expectEqual(@as(u32, 0xff800000), f32_bits[3]);

    const wide = mlx.mlx_array_new_data(&bits, &[_]c_int{4096}, 1, .float16);
    defer _ = mlx.mlx_array_free(wide);
    try testing.expect((try widenF32(wide)) == null);
    model.shared().import_min_bytes = 1 << 20;
    try testing.expect((try widenF32(x)) == null);
}

test "owned weights: a stack whose wrap fails gives its region back once on the engine" {
    try mlx.requireGpu();
    const min = model.shared().import_min_bytes;
    model.shared().import_min_bytes = 1;
    defer model.shared().import_min_bytes = min;
    var bytes: [4096]u8 = undefined;
    for (&bytes, 0..) |*b, i| b.* = @truncate(i);
    var parts: [2]A = undefined;
    for (&parts) |*p| p.* = mlx.mlx_array_new_data(&bytes, &[_]c_int{ 64, 64 }, 2, .uint8);
    defer for (parts) |p| {
        _ = mlx.mlx_array_free(p);
    };
    const was_enabled = mlx.engine.isEnabled();
    defer @import("tensor_helpers_test.zig").restoreEngine(was_enabled);
    mlx.engine.enabled = true;
    mlx.engine.setOwnWeights(true);
    defer mlx.engine.setOwnWeights(false);
    const owned0 = model.shared().owned_bytes.load(.monotonic);
    const regions0 = model_weights.ownedRegionCount();
    // Each part's host read is one checked call; the next is the wrap's evaluation.
    mlx.fault.arm(parts.len + 1);
    const got = stack(&parts, .experts);
    mlx.fault.disarm();
    try testing.expect(mlx.fault.didFire());
    try expectError(error.TensorError, got);
    mlx.engine.close();
    try testing.expectEqual(owned0, model.shared().owned_bytes.load(.monotonic));
    try testing.expectEqual(regions0, model_weights.ownedRegionCount());
}

/// `stack` of parts that disagree off the joined axis is refused, as `mlx_concatenate_axis` refuses them.
fn expectStackRefused(rng: *std.Random.DefaultPrng, kind: StackKind, axis: c_int, shapes: []const []const c_int, dtype: mlx.mlx_dtype) !void {
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    var parts: [4]A = undefined;
    for (shapes, 0..) |sh, i| parts[i] = try randomArray(rng, sh, dtype);
    defer for (parts[0..shapes.len]) |p| {
        _ = mlx.mlx_array_free(p);
    };
    const vec = mlx.mlx_vector_array_new_data(&parts, shapes.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var want = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(want);
    try expectError(error.TensorError, mlx.check(mlx.mlx_concatenate_axis(&want, vec, axis, cpu)));
    var msg: [300]u8 = undefined;
    _ = mlx.takeError(&msg);
    try expectError(error.OwnedSourceLayout, stack(parts[0..shapes.len], kind));
}

test "owned weights: a stack whose parts disagree off the joined axis is refused, as mlx_concatenate_axis refuses it" {
    try mlx.requireGpu();
    // The GPU stream installs the latching error handler that MLX's refusal below needs.
    const g = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(g);
    const min = model.shared().import_min_bytes;
    model.shared().import_min_bytes = 1;
    defer model.shared().import_min_bytes = min;
    var rng = std.Random.DefaultPrng.init(5);
    try expectStackRefused(&rng, .rows, 0, &.{ &.{ 1, 128 }, &.{ 1, 64 } }, .float16);
    try expectStackRefused(&rng, .cols, 1, &.{ &.{ 1, 96 }, &.{ 2, 64 } }, .float16);
    try expectStackRefused(&rng, .trellis, 2, &.{ &.{ 1, 8, 6, 32 }, &.{ 1, 8, 4, 16 } }, .uint16);
    try expectStackRefused(&rng, .trellis, 2, &.{ &.{ 1, 8, 6, 32 }, &.{ 1, 4, 4, 32 } }, .uint16);
}

test "owned weights: stack rejects empty parts and 3D trellis, and matches mlx_concatenate_axis for multi-row cols and multi-batch trellis" {
    try mlx.requireGpu();
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    const min = model.shared().import_min_bytes;
    model.shared().import_min_bytes = 1;
    defer model.shared().import_min_bytes = min;

    try expectError(error.OwnedSourceLayout, stack(&.{}, .rows));

    var rng = std.Random.DefaultPrng.init(19);
    const t3d = try randomArray(&rng, &.{ 8, 6, 32 }, .uint16);
    defer _ = mlx.mlx_array_free(t3d);
    try expectError(error.OwnedSourceLayout, stack(&.{ t3d, t3d }, .trellis));

    // Multi-batch trellis [2, 4, 6, 32] + [2, 4, 4, 32] on axis 2.
    var trel = [_]A{
        try randomArray(&rng, &.{ 2, 4, 6, 32 }, .uint16),
        try randomArray(&rng, &.{ 2, 4, 4, 32 }, .uint16),
    };
    defer for (trel) |p| {
        _ = mlx.mlx_array_free(p);
    };
    const tv = mlx.mlx_vector_array_new_data(&trel, trel.len);
    defer _ = mlx.mlx_vector_array_free(tv);
    var want_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(want_t);
    try mlx.check(mlx.mlx_concatenate_axis(&want_t, tv, 2, cpu));
    const got_t = (try stack(&trel, .trellis)).?;
    defer _ = mlx.mlx_array_free(got_t);
    try expectSameBytes(want_t, got_t);

    // Multi-row cols [2, 64] + [2, 32] on axis 1.
    var cols = [_]A{
        try randomArray(&rng, &.{ 2, 64 }, .float16),
        try randomArray(&rng, &.{ 2, 32 }, .float16),
    };
    defer for (cols) |p| {
        _ = mlx.mlx_array_free(p);
    };
    const cv = mlx.mlx_vector_array_new_data(&cols, cols.len);
    defer _ = mlx.mlx_vector_array_free(cv);
    var want_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(want_c);
    try mlx.check(mlx.mlx_concatenate_axis(&want_c, cv, 1, cpu));
    const got_c = (try stack(&cols, .cols)).?;
    defer _ = mlx.mlx_array_free(got_c);
    try expectSameBytes(want_c, got_c);
}

test "L9 differential parity: SIMD widenBf16ToF32Bits matches scalar shift across all 65,536 bf16 bit patterns and unaligned tails" {
    const a = testing.allocator;
    // 1. Exhaustive parity over all 65,536 possible u16 bf16 bit patterns.
    const all_src = try a.alloc(u16, 65536);
    defer a.free(all_src);
    const all_got = try a.alloc(u32, 65536);
    defer a.free(all_got);
    for (0..65536) |i| all_src[i] = @intCast(i);
    widenBf16ToF32Bits(all_got, all_src);
    for (0..65536) |i| {
        try testing.expectEqual(@as(u32, all_src[i]) << 16, all_got[i]);
    }

    // 2. Unaligned byte-offset slices and all tail lengths 0..17.
    var raw_src: [40]u8 = undefined;
    var raw_dst: [80]u8 = undefined;
    for (0..raw_src.len) |i| raw_src[i] = @truncate(i * 37 +% 11);
    for (0..18) |len| {
        const src_u16 = std.mem.bytesAsSlice(u16, raw_src[1 .. 1 + len * 2]);
        const dst_u32 = std.mem.bytesAsSlice(u32, raw_dst[1 .. 1 + len * 4]);
        @memset(raw_dst[0..raw_dst.len], 0xCC);
        widenBf16ToF32Bits(dst_u32, src_u16);
        for (0..len) |k| {
            try testing.expectEqual(@as(u32, src_u16[k]) << 16, dst_u32[k]);
        }
    }
}
