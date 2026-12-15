//! Narrow Cooler-only engine wrapper for `src/encoder/` calibration forwards (`capture.zig`,
//! `dsv41.zig:calibrateStages`, `dsv41_loop_fold.zig`).
//!
//! Routes exclusively through Sushi's native Cooler engine (`src/tensor/route.zig`) with ZERO
//! `libmlxc` runtime calls (`eng.mlxCalls()` stays 0). Keeping the single engine import here
//! allows `build.zig` / `enc-decouple` to swap the import to `host.tensor_api.engine` in 1 line.
const std = @import("std");
const host = @import("mlx_host");
const metal_ctx = @import("metal_ctx.zig");
const metal_ops = @import("metal_ops.zig");

/// Sushi Cooler native tensor engine (`src/tensor/route.zig`).
pub const eng = host.mlx.engine;

pub const Stream = @TypeOf(eng.stream());
pub const Arr = @TypeOf(eng.mlx_array_new_float(0));
pub const Dtype = @TypeOf(eng.arrayDtype(empty()));

pub const Error = error{
    CoolerOpFailed,
    CoolerDataNull,
    CoolerBadShape,
    CoolerUnsupportedDtype,
} || metal_ops.Error || std.mem.Allocator.Error;

pub inline fn empty() Arr {
    return .{ .ctx = null };
}

pub inline fn stream() Stream {
    return eng.stream();
}

pub inline fn check(status: c_int) error{CoolerOpFailed}!void {
    if (status != 0) return error.CoolerOpFailed;
}

pub inline fn free(a: Arr) void {
    if (a.ctx != null) _ = eng.mlx_array_free(a);
}

pub inline fn shape(a: Arr) []const c_int {
    return eng.arrayShape(a);
}

pub inline fn dtype(a: Arr) Dtype {
    return eng.arrayDtype(a);
}

pub inline fn size(a: Arr) usize {
    return eng.arraySize(a);
}

pub inline fn itemsize(a: Arr) usize {
    return eng.mlx_array_itemsize(a);
}

pub inline fn eval(a: Arr) error{CoolerOpFailed}!void {
    try check(eng.mlx_array_eval(a));
}

pub inline fn storeKey(a: Arr) ?*anyopaque {
    return @ptrFromInt(eng.storeKey(a));
}

pub inline fn newData(ptr: ?*const anyopaque, dims: []const c_int, dt: Dtype) Arr {
    return eng.mlx_array_new_data(ptr, dims.ptr, @intCast(dims.len), dt);
}

pub inline fn newFloat(val: f32) Arr {
    return eng.mlx_array_new_float(val);
}

pub fn contiguous(a: Arr) error{CoolerOpFailed}!Arr {
    var out = empty();
    errdefer free(out);
    try check(eng.mlx_contiguous(&out, a, false, stream()));
    return out;
}

pub fn reshape(a: Arr, dims: []const c_int) error{CoolerOpFailed}!Arr {
    var out = empty();
    errdefer free(out);
    try check(eng.mlx_reshape(&out, a, dims.ptr, dims.len, stream()));
    return out;
}

pub fn transpose(a: Arr) error{CoolerOpFailed}!Arr {
    var out = empty();
    errdefer free(out);
    try check(eng.mlx_transpose(&out, a, stream()));
    return out;
}

pub fn astype(a: Arr, dt: Dtype) error{CoolerOpFailed}!Arr {
    var out = empty();
    errdefer free(out);
    try check(eng.mlx_astype(&out, a, dt, stream()));
    return out;
}

pub fn slice(a: Arr, start: []const c_int, stop: []const c_int, step: []const c_int) error{CoolerOpFailed}!Arr {
    var out = empty();
    errdefer free(out);
    try check(eng.mlx_slice(&out, a, start.ptr, start.len, stop.ptr, stop.len, step.ptr, step.len, stream()));
    return out;
}

pub fn ones(dims: []const c_int, dt: Dtype) error{CoolerOpFailed}!Arr {
    var out = empty();
    errdefer free(out);
    try check(eng.mlx_ones(&out, dims.ptr, dims.len, dt, stream()));
    return out;
}

pub fn rmsNorm(x: Arr, weight: Arr, eps: f32) error{CoolerOpFailed}!Arr {
    var out = empty();
    errdefer free(out);
    try check(eng.mlx_fast_rms_norm(&out, x, weight, eps, stream()));
    return out;
}

pub fn multiply(a: Arr, b: Arr) error{CoolerOpFailed}!Arr {
    var out = empty();
    errdefer free(out);
    try check(eng.mlx_multiply(&out, a, b, stream()));
    return out;
}

pub fn subtract(a: Arr, b: Arr) error{CoolerOpFailed}!Arr {
    var out = empty();
    errdefer free(out);
    try check(eng.mlx_subtract(&out, a, b, stream()));
    return out;
}

pub fn sigmoid(a: Arr) error{CoolerOpFailed}!Arr {
    var out = empty();
    errdefer free(out);
    try check(eng.mlx_sigmoid(&out, a, stream()));
    return out;
}

pub fn matmul(a: Arr, b: Arr) error{CoolerOpFailed}!Arr {
    var out = empty();
    errdefer free(out);
    try check(eng.mlx_matmul(&out, a, b, stream()));
    return out;
}

pub fn meanAxis(a: Arr, axis: c_int, keepdims: bool) error{CoolerOpFailed}!Arr {
    var out = empty();
    errdefer free(out);
    try check(eng.mlx_mean_axis(&out, a, axis, keepdims, stream()));
    return out;
}

pub fn sumAll(a: Arr) Error!f64 {
    var flat = try contiguous(a);
    defer free(flat);
    if (dtype(flat) != .float32) {
        const wide = try astype(flat, .float32);
        free(flat);
        flat = wide;
    }
    try eval(flat);
    const n = size(flat);
    const ptr = eng.data(f32, flat) orelse return error.CoolerDataNull;
    var acc: f64 = 0;
    for (ptr[0..n]) |v| acc += v;
    return acc;
}

pub fn hostBytesAlloc(allocator: std.mem.Allocator, a: Arr) Error![]u8 {
    const c = try contiguous(a);
    defer free(c);
    try eval(c);
    const n = size(c) * itemsize(c);
    if (n == 0) return allocator.alloc(u8, 0);
    const ptr = eng.data(u8, c) orelse return error.CoolerDataNull;
    return allocator.dupe(u8, ptr[0..n]);
}

/// Copies a contiguous evaluated Cooler tensor (BF16 or F32; other dtypes cast to F32)
/// into a pooled `metal_ops.OwnedMatrix` for direct-Metal SYRK/GEMM consumption.
pub fn toOwnedMatrix(ctx: *metal_ctx.Ctx, a: Arr) Error!metal_ops.OwnedMatrix {
    const sh = shape(a);
    if (sh.len < 2) return error.CoolerBadShape;
    const cols: usize = @intCast(sh[sh.len - 1]);
    const rows: usize = @divExact(size(a), cols);
    var flat = try contiguous(a);
    defer free(flat);
    const dt: metal_ops.DType = switch (dtype(flat)) {
        .float32 => .f32,
        .bfloat16 => .bf16,
        else => blk: {
            const wide = try astype(flat, .float32);
            free(flat);
            flat = wide;
            break :blk .f32;
        },
    };
    try eval(flat);
    const need = rows * cols * dt.itemsize();
    const entry = try ctx.acquirePooled(@max(need, 16));
    if (need > 0) {
        const ptr = eng.data(u8, flat) orelse {
            ctx.releasePooled(entry);
            return error.CoolerDataNull;
        };
        @memcpy(entry.buf.bytes()[0..need], ptr[0..need]);
    }
    return .{ .ctx = ctx, .entry = entry, .rows = rows, .cols = cols, .dtype = dt };
}

/// Computes `X^T X` (`[in, in]` F32) or grouped `X[:, g, :]^T X[:, g, :]` (`[groups, in, in]` F32)
/// from a Cooler tensor `x` using direct-Metal `metal_ops` upper-triangle SYRK.
/// When `dst_entry` is null, allocates a new pooled output buffer (`beta = 0.0`); otherwise accumulates (`beta = 1.0`).
pub fn syrkIntoPool(
    ctx: *metal_ctx.Ctx,
    x: Arr,
    grouped: bool,
    dst_entry: *?metal_ctx.PoolEntry,
) Error!struct { rows: u64, dims: [3]usize, ndim: usize } {
    const sh = shape(x);
    if (grouped) {
        if (sh.len != 3) return error.CoolerBadShape;
        const m: usize = @intCast(sh[0]);
        const groups: usize = @intCast(sh[1]);
        const n: usize = @intCast(sh[2]);
        var mat = try toOwnedMatrix(ctx, x);
        defer mat.deinit();
        const pipes = try metal_ops.pipelines(ctx);
        const beta: f32 = if (dst_entry.* != null) 1.0 else 0.0;
        if (dst_entry.* == null) {
            dst_entry.* = try ctx.acquirePooled(groups * n * n * @sizeOf(f32));
        }
        errdefer if (beta == 0.0) {
            ctx.releasePooled(dst_entry.*.?);
            dst_entry.* = null;
        };
        const pass = try ctx.beginSecondary();
        metal_ops.encodeSyrkGroupedAta(pass, pipes, mat.entry.buf, 0, mat.dtype, dst_entry.*.?.buf, 0, m, groups, n, 1.0, beta);
        try pass.commit().wait();
        return .{ .rows = m, .dims = .{ groups, n, n }, .ndim = 3 };
    } else {
        if (sh.len < 2) return error.CoolerBadShape;
        const n: usize = @intCast(sh[sh.len - 1]);
        const m: usize = @divExact(size(x), n);
        var mat = try toOwnedMatrix(ctx, x);
        defer mat.deinit();
        const pipes = try metal_ops.pipelines(ctx);
        const beta: f32 = if (dst_entry.* != null) 1.0 else 0.0;
        if (dst_entry.* == null) {
            dst_entry.* = try ctx.acquirePooled(n * n * @sizeOf(f32));
        }
        errdefer if (beta == 0.0) {
            ctx.releasePooled(dst_entry.*.?);
            dst_entry.* = null;
        };
        const pass = try ctx.beginSecondary();
        metal_ops.encodeSyrkAta(pass, pipes, mat.entry.buf, 0, mat.dtype, dst_entry.*.?.buf, 0, m, n, 1.0, beta);
        try pass.commit().wait();
        return .{ .rows = m, .dims = .{ n, n, 0 }, .ndim = 2 };
    }
}
