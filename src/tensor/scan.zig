//! MLX's cumulative sum on the engine: `Scan::eval_gpu` and `scan_gpu_inplace` (mlx/backend/metal/scan.cpp) over the
//! compiled kernels of `sushi.metallib`. A float scan taken in parts is other bytes than one in order, so this is MLX's
//! choice of kernel and its grid. Ported from MLX's Metal backend (MIT, see NOTICE).

const std = @import("std");
const core = @import("core.zig");
const ops = @import("ops.zig");
const stock = @import("stock.zig");

const Tensor = core.Tensor;
const Error = core.Error;

/// MLX's `get_2d_grid_dims` with a divisor: a shape as a grid of two axes, less the `divisor` elements one
/// threadgroup scans.
fn rowGrid(shape: []const c_int, divisor_in: usize) Error![2]usize {
    var divided: [core.max_dims]usize = undefined;
    var remaining = divisor_in;
    for (shape, 0..) |d, i| {
        const extent: usize = @intCast(d);
        const factor = std.math.gcd(extent, remaining);
        divided[i] = extent / factor;
        remaining /= factor;
    }
    var x: usize = 1;
    var y: usize = 1;
    if (remaining == 1) {
        for (divided[0..shape.len]) |extent| {
            if (x * extent < std.math.maxInt(u32)) x *= extent else y *= extent;
        }
        if (x > std.math.maxInt(u32) or y > std.math.maxInt(u32)) return error.TensorShape;
        return .{ @max(x, y), @min(x, y) };
    }
    return core.refusing("a scan whose shape the threadgroup's rows do not divide", error.TensorUnsupported);
}

/// The axes of `t` from the slowest in memory to the fastest, when `t` reads every element of one block once: what
/// MLX's `contiguous` flag says of an array. Null for a view with gaps or a broadcast.
fn memoryOrder(t: *const Tensor) ?[core.max_dims]u8 {
    var order: [core.max_dims]u8 = undefined;
    for (order[0..t.ndim], 0..) |*o, i| o.* = @intCast(i);
    const Ctx = struct {
        fn slower(strides: *const [core.max_dims]usize, a: u8, b: u8) bool {
            return strides[a] > strides[b];
        }
    };
    std.sort.insertion(u8, order[0..t.ndim], &t.strides, Ctx.slower);
    var want: usize = 1;
    var i: usize = t.ndim;
    while (i > 0) {
        i -= 1;
        const extent: usize = @intCast(t.shape[order[i]]);
        if (extent == 1) continue;
        if (t.strides[order[i]] != want) return null;
        want *= extent;
    }
    return order;
}

/// `t` summed cumulatively along `axis_in`, `inclusive` of each element or not. Reverse scans and narrow integer dtypes
/// are refused (`core.refusing`). A view whose memory is contiguous with unit stride along `axis_in` is scanned where it
/// lies via `contig_scan_*`; any strided or non-last-axis input moves `axis_in` to the last axis, materializes a
/// contiguous copy, runs `contig_scan_*`, and transposes back.
pub fn cumsum(t_in: *Tensor, axis_in: c_int, reverse: bool, inclusive: bool) Error!*Tensor {
    if (t_in.ndim == 0) return error.TensorShape;
    if (reverse) return core.refusing("a reverse cumsum is not ported", error.TensorUnsupported);
    switch (t_in.dtype) {
        .float16, .bfloat16, .float32, .int32, .uint32 => {},
        else => return core.refusing("a cumsum over a dtype other than float32, float16, bfloat16, int32 and uint32 is not ported", error.TensorDtype),
    }
    const ndim: usize = t_in.ndim;
    const axis = try core.resolveAxis(axis_in, t_in.ndim);
    if (t_in.size() == 0) return core.fresh(t_in.dtype, t_in.dims());

    // Zero-copy path when `t_in` fills memory contiguously and `axis` is already unit-stride.
    if (t_in.shape[axis] > 1) {
        if (memoryOrder(t_in)) |order| {
            var laid: [core.max_dims]c_int = undefined;
            var back: [core.max_dims]c_int = undefined;
            for (order[0..ndim], 0..) |from, i| {
                laid[i] = t_in.shape[from];
                back[from] = @intCast(i);
            }
            var stride: usize = 1;
            for (order[0..ndim], 0..) |from, i| {
                if (from == axis) for (laid[i + 1 .. ndim]) |d| {
                    stride *= @intCast(d);
                };
            }
            if (stride == 1) {
                const out = try core.fresh(t_in.dtype, laid[0..ndim]);
                defer core.release(out);
                try dispatchContigScan(t_in, out, @intCast(t_in.shape[axis]), inclusive);
                return ops.transpose(out, back[0..ndim]);
            }
        }
    }

    // Move non-last axis to the last axis, materialize contiguous, run `contig_scan_*`, and transpose back.
    if (axis != ndim - 1) {
        var axes: [core.max_dims]c_int = undefined;
        for (axes[0..ndim], 0..) |*a, i| a.* = @intCast(i);
        std.mem.swap(c_int, &axes[axis], &axes[ndim - 1]);
        const view = try ops.transpose(t_in, axes[0..ndim]);
        defer core.release(view);
        const turned = try ops.contiguous(view);
        defer core.release(turned);
        const scanned = try cumsumLastContig(turned, inclusive);
        defer core.release(scanned);
        return ops.transpose(scanned, axes[0..ndim]);
    }
    const flat = try ops.contiguous(t_in);
    defer core.release(flat);
    return cumsumLastContig(flat, inclusive);
}

fn cumsumLastContig(t: *Tensor, inclusive: bool) Error!*Tensor {
    const out = try core.fresh(t.dtype, t.dims());
    errdefer core.release(out);
    try dispatchContigScan(t, out, @intCast(t.shape[t.ndim - 1]), inclusive);
    return out;
}

fn dispatchContigScan(t: *Tensor, out: *Tensor, size: usize, inclusive: bool) Error!void {
    const n_reads: usize = 4;
    var buf: [96]u8 = undefined;
    const name = try stock.typeName(t.dtype);
    const k = try stock.kernel(try stock.named(&buf, "contig_scan_{s}_sum_{s}_{s}", .{ if (inclusive) "inclusive" else "exclusive", name, name }));
    const per_simd = n_reads * 32;
    var group: usize = k.max_threads;
    if (size <= n_reads * 1024) {
        group = ((size + per_simd - 1) / per_simd) * 32;
    } else if (size <= n_reads * 2048) {
        group = ((size / 2 + per_simd - 1) / per_simd) * 32;
    }
    group = @min(group, k.max_threads);
    const rows = try rowGrid(t.dims(), size);
    const p = try core.pass();
    p.pipeline(k);
    core.bind(p, t, 0);
    core.bindOut(p, out, 1);
    p.constant(size, 2);
    core.dispatch(p, .{ .x = group, .y = rows[0], .z = rows[1] }, .{ .x = group });
}
