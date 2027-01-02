//! The stock ops a forward calls, on tensors of ours. A view is host arithmetic; the rest is one dispatch of a small
//! kernel of ours. Every function returns a tensor the caller releases.

const std = @import("std");
const metal = @import("../metal.zig");
const core = @import("core.zig");
const stock_reduce = @import("reduce.zig");
const stock = @import("stock.zig");
const unit_split = @import("../unit_split.zig");
const cooler_call = @import("../cooler_call.zig");
const spec = @import("metallib_spec.zig");

const Tensor = core.Tensor;
const Dtype = core.Dtype;
const Error = core.Error;
const max_dims = core.max_dims;
const gpa = std.heap.c_allocator;

// ── Views ──

pub fn reshape(t: *Tensor, shape_in: []const c_int) Error!*Tensor {
    if (shape_in.len > max_dims) return error.TensorShape;
    var shape: [max_dims]c_int = undefined;
    var known: usize = 1;
    var infer: ?usize = null;
    for (shape_in, 0..) |d, i| {
        shape[i] = d;
        if (d == -1) {
            if (infer != null) return error.TensorShape;
            infer = i;
        } else if (d < 0) {
            return error.TensorShape;
        } else {
            known = std.math.mul(usize, known, @intCast(d)) catch return error.TensorShape;
        }
    }
    const total = t.size();
    if (infer) |i| {
        if (known == 0 or total % known != 0) return error.TensorShape;
        shape[i] = std.math.cast(c_int, total / known) orelse return error.TensorShape;
    } else if (known != total) return error.TensorShape;

    if (!t.rowContiguous() and total != 0) if (viewStrides(t, shape[0..shape_in.len])) |strides| {
        const view = try core.share(t);
        view.ndim = @intCast(shape_in.len);
        for (0..shape_in.len) |i| {
            view.shape[i] = shape[i];
            view.strides[i] = strides[i];
        }
        view.refreshRowContiguous();
        return view;
    };
    const base = if (t.rowContiguous()) try core.share(t) else try contiguousCopy(t);
    base.ndim = @intCast(shape_in.len);
    var stride: usize = 1;
    var axis = shape_in.len;
    while (axis > 0) {
        axis -= 1;
        base.shape[axis] = shape[axis];
        base.strides[axis] = stride;
        stride *= @intCast(shape[axis]);
    }
    base.row_contiguous = true;
    return base;
}

/// MLX's `Reshape::prepare_reshape` (mlx/primitives.cpp): `t`'s strides as `shape` when its runs of joined axes
/// (`collapse_contiguous_dims`) split into it, or null where MLX copies.
fn viewStrides(t: *const Tensor, shape: []const c_int) ?[max_dims]usize {
    // The runs: axes whose stride times extent is the stride before them, a run's size kept under 2^31.
    var runs: [max_dims]usize = undefined;
    var run_strides: [max_dims]usize = undefined;
    var n: usize = 0;
    var open = false;
    var size: usize = 0;
    for (0..t.ndim) |i| {
        const d: usize = @intCast(t.shape[i]);
        const joined = i > 0 and t.strides[i] * d == t.strides[i - 1] and size * d <= std.math.maxInt(i32);
        size = if (joined) size * d else d;
        if (!joined) open = false;
        if (d == 1) continue;
        if (open) {
            runs[n - 1] *= d;
            run_strides[n - 1] = t.strides[i];
        } else {
            runs[n] = d;
            run_strides[n] = t.strides[i];
            n += 1;
            open = true;
        }
    }
    var out: [max_dims]usize = undefined;
    var j: usize = 0;
    for (shape, 0..) |d_in, i| {
        const d: usize = @intCast(d_in);
        if (j < n and runs[j] % d == 0) {
            runs[j] /= d;
            out[i] = runs[j] * run_strides[j];
            if (runs[j] == 1) j += 1;
        } else if (d == 1) {
            out[i] = if (i > 0) out[i - 1] else 1;
        } else return null;
    }
    return out;
}

pub fn transpose(t: *Tensor, axes: []const c_int) Error!*Tensor {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("ops_transpose", @TypeOf(transpose), .{ t, axes });
    if (axes.len != t.ndim) return error.TensorShape;
    const v = try core.share(t);
    errdefer core.release(v);
    var seen: [max_dims]bool = @splat(false);
    for (axes, 0..) |a, i| {
        const from = try core.resolveAxis(a, t.ndim);
        if (seen[from]) return error.TensorShape;
        seen[from] = true;
        v.shape[i] = t.shape[from];
        v.strides[i] = t.strides[from];
    }
    v.refreshRowContiguous();
    return v;
}

/// MLX's slice: per axis `start`, `stop` (a negative index counts from the end, both clamp to the axis) and a
/// positive step.
pub fn slice(t: *Tensor, start: []const c_int, stop: []const c_int, step: []const c_int) Error!*Tensor {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("ops_slice", @TypeOf(slice), .{ t, start, stop, step });
    if (start.len != t.ndim or stop.len != t.ndim or step.len != t.ndim) return error.TensorShape;
    const v = try core.share(t);
    errdefer core.release(v);
    var skip: usize = 0;
    for (0..t.ndim) |i| {
        const n = t.shape[i];
        if (step[i] <= 0) return core.refusing("a slice step of zero or below", error.TensorUnsupported);
        const lo = std.math.clamp(if (start[i] < 0) start[i] + n else start[i], 0, n);
        const hi = std.math.clamp(if (stop[i] < 0) stop[i] + n else stop[i], lo, n);
        skip += @as(usize, @intCast(lo)) * t.strides[i];
        v.shape[i] = if (hi == lo) 0 else @divTrunc(hi - lo - 1, step[i]) + 1;
        v.strides[i] = t.strides[i] * @as(usize, @intCast(step[i]));
    }
    v.offset += skip * core.itemSize(t.dtype);
    v.refreshRowContiguous();
    return v;
}

fn dropAxes(t: *Tensor, drop: []const bool) Error!*Tensor {
    const v = try core.share(t);
    var n: u8 = 0;
    for (0..t.ndim) |i| {
        if (drop[i]) continue;
        v.shape[n] = t.shape[i];
        v.strides[n] = t.strides[i];
        n += 1;
    }
    v.ndim = n;
    v.refreshRowContiguous();
    return v;
}

pub fn squeeze(t: *Tensor, axes: ?[]const c_int) Error!*Tensor {
    var drop: [max_dims]bool = @splat(false);
    if (axes) |list| {
        for (list) |a| {
            const axis = try core.resolveAxis(a, t.ndim);
            if (t.shape[axis] != 1) return error.TensorShape;
            drop[axis] = true;
        }
    } else for (0..t.ndim) |i| {
        drop[i] = t.shape[i] == 1;
    }
    return dropAxes(t, &drop);
}

pub fn expandDims(t: *Tensor, axis_in: c_int) Error!*Tensor {
    if (t.ndim == max_dims) return error.TensorShape;
    const axis = try core.resolveInsertAxis(axis_in, t.ndim);
    const v = try core.share(t);
    var i: usize = t.ndim;
    while (i > axis) : (i -= 1) {
        v.shape[i] = t.shape[i - 1];
        v.strides[i] = t.strides[i - 1];
    }
    v.shape[axis] = 1;
    v.strides[axis] = if (axis < t.ndim) t.strides[axis] * @as(usize, @intCast(t.shape[axis])) else 1;
    v.ndim = t.ndim + 1;
    v.refreshRowContiguous();
    return v;
}

/// A view at `shape` whose broadcast axes repeat the one element they have (stride 0).
pub fn broadcastTo(t: *Tensor, shape: []const c_int) Error!*Tensor {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("ops_broadcastTo", @TypeOf(broadcastTo), .{ t, shape });
    if (shape.len > max_dims or shape.len < t.ndim) return error.TensorShape;
    const v = try core.share(t);
    errdefer core.release(v);
    const lead = shape.len - t.ndim;
    for (shape, 0..) |d, i| {
        if (d < 0) return error.TensorShape;
        v.shape[i] = d;
        if (i < lead) {
            v.strides[i] = 0;
            continue;
        }
        const have = t.shape[i - lead];
        if (have == d) {
            v.strides[i] = t.strides[i - lead];
        } else if (have == 1) {
            v.strides[i] = 0;
        } else return error.TensorShape;
    }
    v.ndim = @intCast(shape.len);
    v.refreshRowContiguous();
    return v;
}

fn sameBits(a: Dtype, b: Dtype) bool {
    const ints = [_][2]Dtype{ .{ .int8, .uint8 }, .{ .int16, .uint16 }, .{ .int32, .uint32 }, .{ .int64, .uint64 } };
    for (ints) |pair| {
        if ((a == pair[0] and b == pair[1]) or (a == pair[1] and b == pair[0])) return true;
    }
    return a == b;
}

/// A cast. Between a signed integer and its unsigned twin the bits are the value's, so that is a view.
pub fn astype(t: *Tensor, dtype: Dtype) Error!*Tensor {
    if (sameBits(t.dtype, dtype)) {
        const v = try core.share(t);
        v.dtype = dtype;
        return v;
    }
    return elementwise("cast", 1, &.{t}, dtype, t.dims());
}

/// The same bytes read as another dtype (`mlx_view`): the last axis takes up the change in item size.
pub fn reinterpret(t: *Tensor, dtype: Dtype) Error!*Tensor {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("ops_reinterpret", @TypeOf(reinterpret), .{ t, dtype });
    const from = core.itemSize(t.dtype);
    const to = core.itemSize(dtype);
    if (t.ndim == 0 and from != to) return error.TensorShape;
    const base = if (t.rowContiguous() and t.offset % to == 0) try core.share(t) else try contiguousCopy(t);
    errdefer core.release(base);
    base.dtype = dtype;
    if (from == to or base.ndim == 0) return base;
    const last = base.ndim - 1;
    const bytes = @as(usize, @intCast(base.shape[last])) * from;
    if (bytes % to != 0) return error.TensorShape;
    const last_dim = std.math.cast(c_int, bytes / to) orelse return error.TensorShape;
    var shape: [max_dims]c_int = base.shape;
    shape[last] = last_dim;
    base.ndim = t.ndim;
    var stride: usize = 1;
    var axis: usize = base.ndim;
    while (axis > 0) {
        axis -= 1;
        base.shape[axis] = shape[axis];
        base.strides[axis] = stride;
        stride = std.math.mul(usize, stride, @intCast(shape[axis])) catch return error.TensorShape;
    }
    base.row_contiguous = true;
    return base;
}

// ── Precompiled kernels of the engine's own (`sushi.metallib` via `metallib_spec`) ──

fn specDtype(d: Dtype) Error!spec.Dtype {
    return spec.Dtype.fromInt(@backingInt(d)) orelse core.refusing("an ops dtype not supported in sushi.metallib", error.TensorDtype);
}

fn elemTagId(comptime tag: []const u8) u8 {
    comptime {
        const eff_tag = if (std.mem.eql(u8, tag, "eq_all")) "bin_equal" else tag;
        var id: u8 = 0;
        for (spec.bin_same_cases) |c| {
            if (std.mem.eql(u8, eff_tag, c.tag)) return id;
            id += 1;
        }
        for (spec.bin_cmp_cases) |c| {
            if (std.mem.eql(u8, eff_tag, c.tag)) return id;
            id += 1;
        }
        for (spec.un_same_cases) |c| {
            if (std.mem.eql(u8, eff_tag, c.tag)) return id;
            id += 1;
        }
        for (spec.tern_same_cases) |c| {
            if (std.mem.eql(u8, eff_tag, c.tag)) return id;
            id += 1;
        }
        const specials = [_][]const u8{
            "cast",
            "where",
            "isfinite",
            "all_miss",
            "all_none",
            "any_bytes",
            "any_true",
        };
        for (specials) |s| {
            if (std.mem.eql(u8, eff_tag, s)) return id;
            id += 1;
        }
        @compileError("ops.elemTagId: unregistered elementwise tag '" ++ tag ++ "'");
    }
}

inline fn elemModeCode(mode: spec.ElemMode) u4 {
    return switch (mode) {
        .flat => |m| m,
        .g3 => 8,
        .i32 => 9,
        .wide => 10,
    };
}

fn elemKernel(comptime tag: []const u8, mode: spec.ElemMode, in_types: []const Dtype, out_type: Dtype) Error!metal.Pipeline {
    const key = (stock.StockKey.OpsElem{
        .tag_id = comptime elemTagId(tag),
        .mode = elemModeCode(mode),
        .n_in = @intCast(in_types.len),
        .in0 = if (in_types.len > 0) stock.StockKey.dtypeCode(in_types[0]) else 0,
        .in1 = if (in_types.len > 1) stock.StockKey.dtypeCode(in_types[1]) else 0,
        .in2 = if (in_types.len > 2) stock.StockKey.dtypeCode(in_types[2]) else 0,
        .out = stock.StockKey.dtypeCode(out_type),
    }).bits();
    if (stock.lookupFast(key)) |p| return p;
    var s_ins: [3]spec.Dtype = undefined;
    for (in_types, 0..) |d, i| s_ins[i] = try specDtype(d);
    const s_out = try specDtype(out_type);
    const res = spec.resolveElem(tag, mode, s_ins[0..in_types.len], s_out) orelse
        return core.refusing("an elementwise op and dtype pair not supported in sushi.metallib", error.TensorDtype);
    var fn_buf: [128]u8 = undefined;
    const fn_name = res.kernel.fnName(&fn_buf) catch return error.TensorShape;
    var key_buf: [128]u8 = undefined;
    const hash = res.cacheKey(&key_buf, mode, s_ins[0..in_types.len], s_out) catch return error.TensorShape;
    var flags: [3]metal.Flag = undefined;
    for (res.flagSlice(), 0..) |f, i| flags[i] = .{ .index = f.index, .value = f.value };
    const made = if (res.op_id) |op_id| blk: {
        const ints = [_]metal.IntConstant{.{ .index = spec.fc_op, .value = op_id }};
        break :blk try stock.kernelConstants(fn_name, hash, flags[0..res.n_flags], &ints);
    } else if (res.n_flags > 0)
        try stock.kernelFlags(fn_name, hash, flags[0..res.n_flags])
    else
        try stock.kernel(fn_name);
    stock.putFast(key, made);
    return made;
}

fn copyIntoKernel(src_dtype: Dtype, dst_dtype: Dtype) Error!metal.Pipeline {
    const key = (stock.StockKey.OpsSimple{
        .kind = .ops_copy_into,
        .a = stock.StockKey.dtypeCode(src_dtype),
        .b = stock.StockKey.dtypeCode(dst_dtype),
    }).bits();
    if (stock.lookupFast(key)) |p| return p;
    const s_in = try specDtype(src_dtype);
    const s_out = try specDtype(dst_dtype);
    const k: spec.OpKernel = .{ .copy_into = s_in };
    var fn_buf: [128]u8 = undefined;
    const fn_name = k.fnName(&fn_buf) catch return error.TensorShape;
    var key_buf: [128]u8 = undefined;
    const hash = spec.opsFnName(&key_buf, "copy_into", "", &.{s_in}, s_out) catch return error.TensorShape;
    const ints = [_]metal.IntConstant{.{ .index = spec.fc_op, .value = @backingInt(s_out) }};
    const made = try stock.kernelConstants(fn_name, hash, &.{}, &ints);
    stock.putFast(key, made);
    return made;
}

fn reduceKernel(op: Reduce, dtype: Dtype) Error!metal.Pipeline {
    const key = (stock.StockKey.OpsSimple{
        .kind = .ops_reduce,
        .sub = @intFromBool(op == .max),
        .a = stock.StockKey.dtypeCode(dtype),
    }).bits();
    if (stock.lookupFast(key)) |p| return p;
    const s_d = try specDtype(dtype);
    if (!s_d.isInt()) return core.refusing("integer axis reduction on a non-integer dtype", error.TensorDtype);
    const k: spec.OpKernel = .{ .red = s_d };
    var fn_buf: [128]u8 = undefined;
    const fn_name = k.fnName(&fn_buf) catch return error.TensorShape;
    const tag = if (op == .sum) "red_sum" else "red_max";
    var key_buf: [128]u8 = undefined;
    const hash = spec.opsFnName(&key_buf, tag, "", &.{s_d}, s_d) catch return error.TensorShape;
    const red_op: spec.RedOp = if (op == .sum) .sum else .max;
    const ints = [_]metal.IntConstant{.{ .index = spec.fc_op, .value = @backingInt(red_op) }};
    const made = try stock.kernelConstants(fn_name, hash, &.{}, &ints);
    stock.putFast(key, made);
    return made;
}

fn widthSpecialKernel(k: spec.OpKernel) Error!metal.Pipeline {
    const fast_key: ?u64 = switch (k) {
        .zeros => |bw| (stock.StockKey.OpsSimple{ .kind = .ops_width_special, .sub = 0, .a = @backingInt(bw) }).bits(),
        .pad => |bw| (stock.StockKey.OpsSimple{ .kind = .ops_width_special, .sub = 1, .a = @backingInt(bw) }).bits(),
        .concat => |c| if (c.k <= std.math.maxInt(u8))
            (stock.StockKey.OpsSimple{ .kind = .ops_width_special, .sub = 2, .a = @backingInt(c.width), .b = @intCast(c.k) }).bits()
        else
            null,
        else => null,
    };
    if (fast_key) |fk| if (stock.lookupFast(fk)) |p| return p;
    if (core.dryNoPipeline()) return core.dry_pipeline;
    var fn_buf: [128]u8 = undefined;
    const fn_name = k.fnName(&fn_buf) catch return error.TensorShape;
    const made = try stock.kernel(fn_name);
    if (fast_key) |fk| stock.putFast(fk, made);
    return made;
}

fn indexedKernel(comptime put: bool, val_dtype: Dtype, idx_dtype: Dtype) Error!metal.Pipeline {
    const key = (stock.StockKey.OpsSimple{
        .kind = .ops_indexed,
        .sub = @intFromBool(put),
        .a = stock.StockKey.dtypeCode(val_dtype),
        .b = stock.StockKey.dtypeCode(idx_dtype),
    }).bits();
    if (stock.lookupFast(key)) |p| return p;
    const s_val = try specDtype(val_dtype);
    const s_idx = try specDtype(idx_dtype);
    if (!s_idx.isInt()) return core.refusing("indexed gather/scatter with non-integer indices", error.TensorDtype);
    const bw = spec.ByteWidth.of(s_val);
    const k: spec.OpKernel = if (put) .{ .put_along = bw } else .{ .take = bw };
    var fn_buf: [128]u8 = undefined;
    const fn_name = k.fnName(&fn_buf) catch return error.TensorShape;
    var key_buf: [128]u8 = undefined;
    const hash = std.fmt.bufPrint(&key_buf, "{s}_{s}", .{ fn_name, s_idx.shortName() }) catch return error.TensorShape;
    const ints = [_]metal.IntConstant{.{ .index = spec.fc_op, .value = @backingInt(s_idx) }};
    const made = try stock.kernelConstants(fn_name, hash, &.{}, &ints);
    stock.putFast(key, made);
    return made;
}

/// A shape as the grid kernels index it: at least three axes, the last two the grid's x and y.
const Grid = struct {
    shape: [max_dims]c_int,
    ndim: usize,
    size: metal.Size,

    fn of(shape: []const c_int) Grid {
        var g: Grid = undefined;
        g.ndim = @max(shape.len, 3);
        const lead = g.ndim - shape.len;
        for (0..g.ndim) |i| g.shape[i] = if (i < lead) 1 else shape[i - lead];
        var rest: usize = 1;
        for (g.shape[0 .. g.ndim - 2]) |d| rest *= @intCast(d);
        g.size = .{ .x = @intCast(g.shape[g.ndim - 1]), .y = @intCast(g.shape[g.ndim - 2]), .z = rest };
        return g;
    }

    fn groupFor(g: *const Grid, pipeline: metal.Pipeline) metal.Size {
        const cap = if (pipeline.max_threads > 0) @min(pipeline.max_threads, 1024) else 1024;
        return block(g.size, cap);
    }

    /// `t`'s strides against this shape: an axis `t` lacks or has one element of does not move.
    fn strides(g: *const Grid, t: *const Tensor) [max_dims]i64 {
        var out: [max_dims]i64 = @splat(0);
        const lead = g.ndim - t.ndim;
        for (0..t.ndim) |i| {
            if (t.shape[i] != 1) out[i + lead] = @intCast(t.strides[i]);
        }
        return out;
    }
};

fn block(size: metal.Size, max_threads: usize) metal.Size {
    var b: metal.Size = .{ .x = 1 };
    var total: usize = 1;
    var grew = true;
    while (grew) {
        grew = false;
        inline for (.{ "x", "y", "z" }) |f| {
            if (@field(b, f) < @field(size, f) and total * 2 <= max_threads) {
                @field(b, f) *= 2;
                total *= 2;
                grew = true;
            }
        }
    }
    return b;
}

/// Elements one thread of the flat kernel takes.
const flat_per_thread = spec.flat_per_thread;

/// The flat kernel's mask of single-element inputs, or null when an input is strided or broadcast along an axis.
fn flatMask(inputs: []const *Tensor, size: usize) ?u3 {
    if (size == 0 or size > std.math.maxInt(u32) - flat_per_thread) return null;
    var mask: u3 = 0;
    for (inputs, 0..) |in, i| {
        if (in.size() == 1 and size > 1) {
            mask |= @as(u3, 1) << @intCast(i);
        } else if (!in.rowContiguous() or in.size() != size) return null;
    }
    return mask;
}

fn vec4OkDtype(d: Dtype) bool {
    return d != .bool_ and core.itemSize(d) <= 4;
}

fn vec4Aligned(t: *const Tensor) bool {
    const need = core.itemSize(t.dtype) * 4;
    return (t.store.at + t.offset) % need == 0;
}

fn stridesVec4Aligned(g: *const Grid, s: *const [max_dims]i64) bool {
    if (s[g.ndim - 1] != 1) return false;
    for (0..g.ndim - 1) |d| {
        if (g.shape[d] > 1 and @rem(s[d], 4) != 0) return false;
    }
    return true;
}

/// Inputs `expr` reads: `x` always, then `y` and `z` where it names them.
fn exprInputs(comptime expr: []const u8) usize {
    const names = [_][]const u8{ "x", "y", "z" };
    var n = 1;
    for (names[1..], 1..) |name, i| if (std.mem.indexOf(u8, expr, name) != null) {
        n = i + 1;
    };
    return n;
}

/// Before the seal: the contiguous copy and every concatenate part count at each dtype a model's state holds. A restore
/// that rolls a live state back copies whole tensors, and a sampled draft joins rows of a dtype no warm width reaches.
pub fn makeCopiesAhead() Error!void {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("ops_makeCopiesAhead", @TypeOf(makeCopiesAhead), .{});
    inline for (.{ Dtype.bfloat16, Dtype.float16, Dtype.float32, Dtype.int32, Dtype.uint32, Dtype.uint8 }) |d| {
        _ = try elemKernel("copy", .{ .flat = 0 }, &.{d}, d);
        _ = try copyIntoKernel(d, d);
        const bw = spec.ByteWidth.of(try specDtype(d));
        try warmConcat(bw);
    }
}

fn elementwise(comptime tag: []const u8, comptime n_in: usize, inputs: []const *Tensor, out_dtype: Dtype, out_shape: []const c_int) Error!*Tensor {
    const base = 2 * n_in;
    if (inputs.len != n_in) return error.TensorShape;

    var types: [3]Dtype = undefined;
    for (inputs, 0..) |in, i| types[i] = in.dtype;
    const out = try core.fresh(out_dtype, out_shape);
    errdefer core.release(out);
    if (out.size() == 0) return out;
    if (flatMask(inputs, out.size())) |mask| {
        const pipeline = try elemKernel(tag, .{ .flat = mask }, types[0..n_in], out_dtype);
        const p = try core.pass();
        p.pipeline(pipeline);
        for (inputs, 0..) |in, i| core.bind(p, in, i);
        core.bindOut(p, out, n_in);
        const n: u32 = @intCast(out.size());
        p.constant(n, n_in + 1);
        const threads = (out.size() + flat_per_thread - 1) / flat_per_thread;
        const max_tg = if (pipeline.max_threads > 0) @min(pipeline.max_threads, 256) else 256;
        var group: usize = @min(threads, max_tg);
        // A partial group makes the whole pending draft chain run unconditionally.
        // Flat lanes are independent, so use an exact divisor when it keeps full SIMD groups.
        if (p.rec) |rec| {
            if (rec.gate != null and group % 32 == 0 and threads % 32 == 0)
                group = std.math.gcd(threads, group);
        }
        core.dispatch(p, .{ .x = threads }, .{ .x = group });
        return out;
    }
    var narrow = out.size() <= std.math.maxInt(i32);
    for (inputs) |in| narrow = narrow and in.reach() <= std.math.maxInt(i32);
    const g = Grid.of(out_shape);
    const mode: spec.ElemMode = if (narrow and g.ndim == 3) .g3 else if (narrow) .i32 else .wide;
    const pipeline = try elemKernel(tag, mode, types[0..n_in], out_dtype);
    var in_strides: [3][max_dims]i64 = undefined;
    var use_vec4 = narrow and vec4OkDtype(out_dtype) and
        g.shape[g.ndim - 1] >= 4 and (g.shape[g.ndim - 1] & 3) == 0 and
        vec4Aligned(out);
    for (inputs, 0..) |in, i| {
        in_strides[i] = g.strides(in);
        if (use_vec4) {
            if (in.dtype != out_dtype) {
                use_vec4 = false;
            } else if (in_strides[i][g.ndim - 1] != 0) {
                use_vec4 = vec4Aligned(in) and stridesVec4Aligned(&g, &in_strides[i]);
            }
        }
    }
    const p = try core.pass();
    p.pipeline(pipeline);
    for (inputs, 0..) |in, i| {
        core.bind(p, in, 2 * i);
        const s = in_strides[i];
        if (narrow) {
            var s32: [max_dims]i32 = undefined;
            for (0..g.ndim) |d| s32[d] = @intCast(s[d]);
            p.bytes(std.mem.sliceAsBytes(s32[0..g.ndim]), 2 * i + 1);
        } else p.bytes(std.mem.sliceAsBytes(s[0..g.ndim]), 2 * i + 1);
    }
    core.bindOut(p, out, base);
    p.bytes(std.mem.sliceAsBytes(g.shape[0..g.ndim]), base + 1);
    p.constant(@as(c_int, @intCast(g.ndim)), base + 2);
    var disp = g;
    if (use_vec4) disp.size.x = @intCast(@divExact(g.shape[g.ndim - 1], 4));
    core.dispatch(p, disp.size, disp.groupFor(pipeline));
    return out;
}

/// A row-contiguous copy of `t` in a buffer of its own.
pub fn contiguousCopy(t: *Tensor) Error!*Tensor {
    return elementwise("copy", 1, &.{t}, t.dtype, t.dims());
}

pub fn contiguous(t: *Tensor) Error!*Tensor {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("ops_contiguous", @TypeOf(contiguous), .{t});
    return if (t.rowContiguous()) core.share(t) else contiguousCopy(t);
}

fn broadcastShape(a: *const Tensor, b: *const Tensor, out: *[max_dims]c_int) Error![]const c_int {
    return broadcastDims(a.dims(), b.dims(), out);
}

fn broadcastDims(a: []const c_int, b: []const c_int, out: *[max_dims]c_int) Error![]const c_int {
    const n = @max(a.len, b.len);
    var r: [max_dims]c_int = undefined;
    for (0..n) |i| {
        const da: c_int = if (i + a.len >= n) a[i + a.len - n] else 1;
        const db: c_int = if (i + b.len >= n) b[i + b.len - n] else 1;
        if (da != db and da != 1 and db != 1) return error.TensorShape;
        r[i] = if (da == 1) db else da;
    }
    @memcpy(out[0..n], r[0..n]);
    return out[0..n];
}

/// An elementwise chain as one kernel: `expr` over one to three inputs of one dtype, broadcast together, in that dtype.
pub fn chain(comptime tag: []const u8, comptime expr: []const u8, inputs: []const *Tensor) Error!*Tensor {
    var buf: [max_dims]c_int = undefined;
    var shape: []const c_int = inputs[0].dims();
    for (inputs[1..]) |t| shape = try broadcastDims(shape, t.dims(), &buf);
    return elementwise("chain_" ++ tag, comptime exprInputs(expr), inputs, inputs[0].dtype, shape);
}

pub const Binary = enum { add, subtract, multiply, divide, floor_divide, remainder, maximum, minimum, less, less_equal, greater, greater_equal, equal, logical_and, logical_or, logaddexp, power };

/// MLX's `promote_types` (mlx/dtype.cpp `type_rules`), indexed by `mlx_dtype`.
const promote_table = blk: {
    const D = Dtype;
    const r = [14][14]D{
        .{ .bool_, .uint8, .uint16, .uint32, .uint64, .int8, .int16, .int32, .int64, .float16, .float32, .float64, .bfloat16, .complex64 },
        .{ .uint8, .uint8, .uint16, .uint32, .uint64, .int16, .int16, .int32, .int64, .float16, .float32, .float64, .bfloat16, .complex64 },
        .{ .uint16, .uint16, .uint16, .uint32, .uint64, .int32, .int32, .int32, .int64, .float16, .float32, .float64, .bfloat16, .complex64 },
        .{ .uint32, .uint32, .uint32, .uint32, .uint64, .int64, .int64, .int64, .int64, .float16, .float32, .float64, .bfloat16, .complex64 },
        .{ .uint64, .uint64, .uint64, .uint64, .uint64, .float32, .float32, .float32, .float32, .float16, .float32, .float64, .bfloat16, .complex64 },
        .{ .int8, .int16, .int32, .int64, .float32, .int8, .int16, .int32, .int64, .float16, .float32, .float64, .bfloat16, .complex64 },
        .{ .int16, .int16, .int32, .int64, .float32, .int16, .int16, .int32, .int64, .float16, .float32, .float64, .bfloat16, .complex64 },
        .{ .int32, .int32, .int32, .int64, .float32, .int32, .int32, .int32, .int64, .float16, .float32, .float64, .bfloat16, .complex64 },
        .{ .int64, .int64, .int64, .int64, .float32, .int64, .int64, .int64, .int64, .float16, .float32, .float64, .bfloat16, .complex64 },
        .{ .float16, .float16, .float16, .float16, .float16, .float16, .float16, .float16, .float16, .float16, .float32, .float64, .float32, .complex64 },
        .{ .float32, .float32, .float32, .float32, .float32, .float32, .float32, .float32, .float32, .float32, .float32, .float64, .float32, .complex64 },
        .{ .float64, .float64, .float64, .float64, .float64, .float64, .float64, .float64, .float64, .float64, .float64, .float64, .float64, .complex64 },
        .{ .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16, .float32, .float32, .float64, .bfloat16, .complex64 },
        .{ .complex64, .complex64, .complex64, .complex64, .complex64, .complex64, .complex64, .complex64, .complex64, .complex64, .complex64, .complex64, .complex64, .complex64 },
    };
    break :blk r;
};

pub fn promoteTypes(a: Dtype, b: Dtype) Dtype {
    return promote_table[@intCast(@backingInt(a))][@intCast(@backingInt(b))];
}

/// An elementwise op of two tensors broadcast together, each cast first to the type they promote to, as MLX does. A
/// comparison gives bool.
pub fn binary(comptime op: Binary, a: *Tensor, b: *Tensor) Error!*Tensor {
    if (a.dtype != b.dtype) {
        const to = promoteTypes(a.dtype, b.dtype);
        const ca = try astype(a, to);
        defer core.release(ca);
        const cb = try astype(b, to);
        defer core.release(cb);
        return binary(op, ca, cb);
    }
    var shape_buf: [max_dims]c_int = undefined;
    const shape = try broadcastShape(a, b, &shape_buf);
    const compare = switch (op) {
        .less, .less_equal, .greater, .greater_equal, .equal => true,
        else => false,
    };
    return elementwise("bin_" ++ @tagName(op), 2, &.{ a, b }, if (compare) .bool_ else a.dtype, shape);
}

pub const Unary = enum { exp, log, abs, sigmoid, sqrt, rsqrt, square, floor, negative, erf, tanh, cos, sin, log1p, sign, round };

pub fn unary(comptime op: Unary, a: *Tensor) Error!*Tensor {
    if (op == .log and a.dtype != .float32 and a.dtype != .float16 and a.dtype != .bfloat16) return core.refusing("log of a non-float here: the seam casts it first", error.TensorDtype);
    return elementwise("un_" ++ @tagName(op), 1, &.{a}, a.dtype, a.dims());
}

/// `cond ? a : b`, the three broadcast together.
pub fn where(cond_in: *Tensor, a_in: *Tensor, b_in: *Tensor) Error!*Tensor {
    // As MLX: the condition is read as bool, and values of two dtypes are cast to the type they promote to.
    const dtype = promoteTypes(a_in.dtype, b_in.dtype);
    const cond = if (cond_in.dtype == .bool_) try core.share(cond_in) else try astype(cond_in, .bool_);
    defer core.release(cond);
    const a = if (a_in.dtype == dtype) try core.share(a_in) else try astype(a_in, dtype);
    defer core.release(a);
    const b = if (b_in.dtype == dtype) try core.share(b_in) else try astype(b_in, dtype);
    defer core.release(b);
    var buf_ab: [max_dims]c_int = undefined;
    const ab = try broadcastShape(a, b, &buf_ab);
    var probe: Tensor = cond.*;
    probe.ndim = @intCast(ab.len);
    @memcpy(probe.shape[0..ab.len], ab);
    var buf: [max_dims]c_int = undefined;
    const shape = try broadcastShape(cond, &probe, &buf);
    return elementwise("where", 3, &.{ cond, a, b }, a.dtype, shape);
}

pub const Reduce = enum { sum, max };

/// A reduction along one axis, read in index order.
pub fn reduce(comptime op: Reduce, t: *Tensor, axis_in: c_int, keepdims: bool) Error!*Tensor {
    const axis = try core.resolveAxis(axis_in, t.ndim);
    if (t.size() == 0) {
        // Nothing to reduce into nothing. Over an axis of no elements into a result that has some, MLX fills in the
        // op's identity or refuses: not served.
        var shape: [max_dims]c_int = undefined;
        var n: usize = 0;
        var holds: usize = 1;
        for (t.dims(), 0..) |d, i| {
            if (i != axis) holds *= @intCast(d);
            if (i == axis and !keepdims) continue;
            shape[n] = if (i == axis) 1 else d;
            n += 1;
        }
        if (holds != 0) return core.refusing("a reduction over an empty axis into a result with elements", error.TensorUnsupported);
        return core.fresh(t.dtype, shape[0..n]);
    }
    switch (t.dtype) {
        // A float reduction is MLX's kernel under MLX's plan: the order a sum is taken in is part of its bytes.
        .float16, .bfloat16, .float32 => {
            const out = try stock_reduce.reduce(if (op == .sum) .sum else .max, t, axis);
            if (keepdims) return out;
            defer core.release(out);
            return squeeze(out, &.{@intCast(axis)});
        },
        else => {},
    }
    var kept: [max_dims]c_int = undefined;
    @memcpy(kept[0..t.ndim], t.dims());
    kept[axis] = 1;
    const pipeline = try reduceKernel(op, t.dtype);
    const g = Grid.of(kept[0..t.ndim]);
    const out = try core.fresh(t.dtype, kept[0..t.ndim]);
    errdefer core.release(out);
    // The reduced axis has one element in the grid, so its stride there is never taken.
    var strides: [max_dims]i64 = @splat(0);
    const lead = g.ndim - t.ndim;
    for (0..t.ndim) |i| {
        if (i != axis) strides[i + lead] = @intCast(t.strides[i]);
    }
    const p = try core.pass();
    p.pipeline(pipeline);
    core.bind(p, t, 0);
    p.bytes(std.mem.sliceAsBytes(strides[0..g.ndim]), 1);
    core.bindOut(p, out, 2);
    p.bytes(std.mem.sliceAsBytes(g.shape[0..g.ndim]), 3);
    p.constant(@as(c_int, @intCast(g.ndim)), 4);
    p.constant(@as(i64, @intCast(t.strides[axis])), 5);
    p.constant(t.shape[axis], 6);
    // Threadgroup-parallel fast path (`sushi_ops_red_*`): one threadgroup of `tg_w`
    // threads per output element, each thread striding the reduced axis. The output
    // is tiny relative to `count` here (the reduced axis is one element of the grid),
    // so `g.size.x * tg_w != g.shape[g.ndim - 1]` always holds and the kernel selects
    // this path. `bool_` never reaches this kernel (`reduceKernel` refuses non-ints).
    const count: usize = @intCast(t.shape[axis]);
    const tg_cap = if (pipeline.max_threads > 0) @min(pipeline.max_threads, 1024) else 256;
    var tg_w: usize = 0;
    if (count >= 256 and out.size() <= 65536 and tg_cap >= 256) {
        tg_w = if (count >= 4096 and out.size() <= 64 and tg_cap >= 1024) 1024 else 256;
    }
    if (tg_w >= 256) {
        core.dispatch(p, .{ .x = g.size.x * tg_w, .y = g.size.y, .z = g.size.z }, .{ .x = tg_w, .y = 1, .z = 1 });
    } else {
        core.dispatch(p, g.size, g.groupFor(pipeline));
    }
    if (keepdims) return out;
    const squeezed = try squeeze(out, &.{@intCast(axis)});
    core.release(out);
    return squeezed;
}

/// `base` with `update` written over the slice `start..stop` (step 1). The write waits until the result's bytes are
/// first used (`settle`): if by then the result is the last holder of `base`'s bytes, as it is once the caller has
/// dropped `base`, the update goes into them and nothing else is copied.
pub fn sliceUpdate(base: *Tensor, update: *Tensor, start: []const c_int, stop: []const c_int) Error!*Tensor {
    if (base.dtype != update.dtype) return core.refusing("a slice update whose dtype is not its destination's: the seam casts it first", error.TensorDtype);
    if (start.len != base.ndim or stop.len != base.ndim) return error.TensorShape;
    var ones: [max_dims]c_int = @splat(1);
    const window = try slice(base, start, stop, ones[0..base.ndim]);
    defer core.release(window);
    const src = try broadcastTo(update, window.dims());
    errdefer core.release(src);
    const out = try core.share(base);
    errdefer core.release(out);
    out.pending = try core.newPending(src, start, stop);
    return out;
}

/// Writes `t`'s pending slice update.
pub fn settle(t: *Tensor) Error!void {
    const p = t.pending orelse return;
    // An update from or into an execution's store that ended with it alive reads/writes another execution's bytes.
    if (p.update.store.escaped) return core.refusing("a slice update owed from an arena store its execution left alive", error.PlanEscape);
    if (t.store.escaped) return core.refusing("a slice update into an arena store its execution left alive", error.PlanEscape);
    // Off while the ops below read `t`; a write that fails leaves the update owed outside an arena,
    // but never leaves a persistent store holding a pending arena update past a failed settle.
    t.pending = null;
    errdefer {
        if (core.arenaActive() and t.store.origin != .arena) {
            core.freePending(p);
        } else {
            t.pending = p;
        }
    }
    // Through a broadcast axis one write would land on every element that axis reads.
    const in_place = !t.repeats() and try core.sole(t.store);
    if (!in_place) {
        if (core.arenaActive() and t.store.origin != .arena) {
            return core.refusing("in-place write onto a non-sole or repeated persistent store during an active arena execution", error.PlanEscape);
        }
        core.adopt(t, try contiguousCopy(t));
    }
    var ones: [max_dims]c_int = @splat(1);
    const window = try slice(t, p.start[0..t.ndim], p.stop[0..t.ndim], ones[0..t.ndim]);
    defer core.release(window);
    try copyInto(window, p.update);
    core.countUpdate(in_place);
    core.freePending(p);
}

/// Writes `src` over the bytes `dst` views; the two have one shape.
pub fn copyInto(dst: *Tensor, src: *Tensor) Error!void {
    const pipeline = try copyIntoKernel(src.dtype, dst.dtype);
    const total = dst.size();
    if (total == 0) return;
    const flat_contig = dst.ndim > 1 and dst.ndim == src.ndim and
        std.mem.eql(c_int, dst.dims(), src.dims()) and
        dst.rowContiguous() and src.rowContiguous() and
        total <= std.math.maxInt(c_int);
    const g = if (flat_contig) Grid.of(&.{@intCast(total)}) else Grid.of(dst.dims());
    const p = try core.pass();
    p.pipeline(pipeline);
    core.bind(p, src, 0);
    var s_in: [max_dims]i64 = @splat(0);
    if (flat_contig) {
        s_in[g.ndim - 1] = 1;
    } else {
        s_in = g.strides(src);
    }
    p.bytes(std.mem.sliceAsBytes(s_in[0..g.ndim]), 1);
    core.bindOut(p, dst, 2);
    var s_out: [max_dims]i64 = @splat(0);
    if (flat_contig) {
        s_out[g.ndim - 1] = 1;
    } else {
        const lead = g.ndim - dst.ndim;
        for (0..dst.ndim) |i| s_out[i + lead] = @intCast(dst.strides[i]);
    }
    p.bytes(std.mem.sliceAsBytes(s_out[0..g.ndim]), 3);
    p.bytes(std.mem.sliceAsBytes(g.shape[0..g.ndim]), 4);
    p.constant(@as(c_int, @intCast(g.ndim)), 5);
    const use_vec4 = src.dtype == dst.dtype and vec4OkDtype(dst.dtype) and
        g.shape[g.ndim - 1] >= 4 and (g.shape[g.ndim - 1] & 3) == 0 and
        vec4Aligned(dst) and stridesVec4Aligned(&g, &s_out) and
        (s_in[g.ndim - 1] == 0 or (vec4Aligned(src) and stridesVec4Aligned(&g, &s_in)));
    var disp = g;
    if (use_vec4) disp.size.x = @intCast(@divExact(g.shape[g.ndim - 1], 4));
    core.dispatch(p, disp.size, disp.groupFor(pipeline));
}

const packed_copy = @import("packed_copy.zig");

fn warmConcat(bw: spec.ByteWidth) Error!void {
    inline for (concat_widths) |k| {
        _ = try widthSpecialKernel(.{ .concat = .{ .k = k, .width = bw } });
        if (bw == .w2) _ = try widthSpecialKernel(.{ .concat = .{ .k = k, .width = .w8 } });
    }
}

pub fn concatenate(parts: []const *Tensor, axis_in: c_int) Error!*Tensor {
    if (parts.len == 0) return error.TensorShape;
    const first = parts[0];
    const axis = try core.resolveAxis(axis_in, first.ndim);
    var shape: [max_dims]c_int = undefined;
    @memcpy(shape[0..first.ndim], first.dims());
    shape[axis] = 0;
    // As MLX: the parts of two dtypes are cast to the type they promote to.
    var dtype = first.dtype;
    for (parts) |part| {
        if (part.ndim != first.ndim) return error.TensorShape;
        for (0..first.ndim) |i| {
            if (i != axis and part.shape[i] != first.shape[i]) return error.TensorShape;
        }
        shape[axis] = std.math.add(c_int, shape[axis], part.shape[axis]) catch return error.TensorShape;
        dtype = promoteTypes(dtype, part.dtype);
    }
    // Zero-copy coalescing: when 2+ row-contiguous parts are adjacent slices of the same transient
    // GPU scratch store with unit outer dims (`shape[0..axis] == 1`), return a direct view over
    // `[parts[0].offset .. end]` with zero GPU dispatch and zero scratch allocation.
    var has_zero = false;
    for (shape[0..first.ndim]) |d| if (d == 0) {
        has_zero = true;
        break;
    };
    var total_elems: usize = if (has_zero) 0 else 1;
    if (!has_zero) {
        for (shape[0..first.ndim]) |d| {
            total_elems = std.math.mul(usize, total_elems, @intCast(d)) catch return error.TensorShape;
        }
    }
    if (parts.len >= 2 and total_elems > 0) {
        var outer_is_one = true;
        for (shape[0..axis]) |d| if (d != 1) {
            outer_is_one = false;
            break;
        };
        if (outer_is_one) {
            var expect_off = first.offset;
            var adjacent = true;
            for (parts) |part| {
                if (part.dtype != dtype or part.pending != null or !part.rowContiguous() or
                    part.shape[axis] <= 0 or part.store != first.store or part.offset != expect_off)
                {
                    adjacent = false;
                    break;
                }
                expect_off = std.math.add(usize, expect_off, part.nbytes()) catch {
                    adjacent = false;
                    break;
                };
            }
            const full_span = first.offset == 0 and expect_off == first.store.len;
            if (adjacent and expect_off <= first.store.len and core.canCoalesceStore(first.store, full_span)) {
                if (spec.Dtype.fromInt(@backingInt(dtype))) |sd| {
                    // Keep concat/copyInto pipelines pre-warmed before seal so post-seal non-contiguous joins never trigger late PSOs.
                    if (!core.sealed) {
                        if (parts.len <= 16 and total_elems <= std.math.maxInt(u32)) {
                            const bw = spec.ByteWidth.of(sd);
                            try warmConcat(bw);
                        } else {
                            _ = try copyIntoKernel(dtype, dtype);
                        }
                    }
                    const v = try core.share(first);
                    @memcpy(v.shape[0..first.ndim], shape[0..first.ndim]);
                    var stride: usize = 1;
                    var d: usize = first.ndim;
                    while (d > 0) {
                        d -= 1;
                        v.strides[d] = stride;
                        stride *= @intCast(shape[d]);
                    }
                    v.refreshRowContiguous();
                    return v;
                }
            }
        }
    }
    const out = try core.fresh(dtype, shape[0..first.ndim]);
    errdefer core.release(out);
    if (total_elems == 0) {
        if (!core.sealed and parts.len >= 2 and parts.len <= 16) try warmConcat(spec.ByteWidth.of(try specDtype(dtype)));
        return out;
    }
    var joinable = parts.len >= 2 and parts.len <= 16 and total_elems <= std.math.maxInt(u32);
    for (parts) |part| joinable = joinable and part.dtype == dtype and part.rowContiguous();
    if (joinable) {
        // Fold the axis into each contiguous span so last-axis joins can pack too.
        var inner: u32 = 1;
        for (first.dims()[axis + 1 ..]) |d| inner *= @intCast(d);
        // Until the seal, a dtype's first concatenate makes every part count's kernel: a verify's joins take the count
        // its row groups have, which the warm's widths do not all reach.
        const bw = spec.ByteWidth.of(try specDtype(dtype));
        if (!core.sealed) try warmConcat(bw);
        const width = switch (parts.len) {
            2...4 => parts.len,
            5...8 => 8,
            else => 16,
        };
        const wide = packed_copy.concatWide(parts, out, axis, inner);
        const pipeline = try widthSpecialKernel(.{ .concat = .{ .k = width, .width = if (wide) .w8 else bw } });
        const p = try core.pass();
        p.pipeline(pipeline);
        var extents: [16]u32 = @splat(0);
        for (parts, 0..) |part, i| {
            core.bind(p, part, i);
            extents[i] = @intCast(part.shape[axis]);
            if (wide) extents[i] = extents[i] * inner / 4;
        }
        // The pipeline is built for 8 or 16 parts: the slots past `parts.len` hold zero rows, bound to any buffer.
        for (parts.len..width) |i| core.bind(p, first, i);
        core.bindOut(p, out, width);
        const n: u32 = @intCast(if (wide) out.size() / 4 else out.size());
        p.constant(if (wide) @as(u32, 1) else inner, width + 1);
        p.bytes(std.mem.sliceAsBytes(extents[0..width]), width + 2);
        p.constant(n, width + 3);
        const max_tg = if (pipeline.max_threads > 0) @min(pipeline.max_threads, 256) else 256;
        core.dispatch(p, .{ .x = n }, .{ .x = @min(n, max_tg) });
        return out;
    }
    var start: [max_dims]c_int = @splat(0);
    var stop: [max_dims]c_int = shape;
    var ones: [max_dims]c_int = @splat(1);
    var at: c_int = 0;
    for (parts) |part| {
        start[axis] = at;
        stop[axis] = at + part.shape[axis];
        const window = try slice(out, start[0..first.ndim], stop[0..first.ndim], ones[0..first.ndim]);
        defer core.release(window);
        try copyInto(window, part);
        at = stop[axis];
    }
    return out;
}

const concat_widths = spec.concat_widths;

// takeAlong shares take's pipeline and can be the only gather during warmup.
fn takeKernel(dtype: Dtype, index: Dtype, wide: bool) Error!metal.Pipeline {
    if (!core.sealed and (core.itemSize(dtype) == 2 or core.itemSize(dtype) == 4)) {
        _ = try indexedKernel(false, if (wide) dtype else .uint64, index);
    }
    return indexedKernel(false, if (wide) .uint64 else dtype, index);
}

/// `t[indices]` along `axis`: the result has `indices`' shape in that axis's place.
pub fn take(t: *Tensor, indices: *Tensor, axis_in: c_int) Error!*Tensor {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("ops_take", @TypeOf(take), .{ t, indices, axis_in });
    const axis = try core.resolveAxis(axis_in, t.ndim);
    switch (indices.dtype) {
        .uint8, .uint16, .uint32, .uint64, .int8, .int16, .int32, .int64 => {},
        else => return core.refusing("take with indices that are not integers", error.TensorDtype),
    }
    if (t.ndim + indices.ndim - 1 > max_dims) return error.TensorShape;
    // The kernel walks the result as [before.., index.., after..]: an index axis moves the table's `axis` stride
    // by the index it reads, every other axis moves its own.
    var shape: [max_dims]c_int = undefined;
    var n: usize = 0;
    for (0..axis) |i| {
        shape[n] = t.shape[i];
        n += 1;
    }
    for (indices.dims()) |d| {
        shape[n] = d;
        n += 1;
    }
    for (axis + 1..t.ndim) |i| {
        shape[n] = t.shape[i];
        n += 1;
    }
    var g = Grid.of(shape[0..n]);
    const out = try core.fresh(t.dtype, shape[0..n]);
    errdefer core.release(out);
    if (out.size() == 0) {
        if (!core.sealed) _ = try takeKernel(t.dtype, indices.dtype, false);
        return out;
    }
    if (t.shape[axis] == 0) return error.TensorShape;
    const lead = g.ndim - n;
    var st: [max_dims]i64 = @splat(0);
    var si: [max_dims]i64 = @splat(0);
    for (0..axis) |i| st[lead + i] = @intCast(t.strides[i]);
    for (0..indices.ndim) |i| si[lead + axis + i] = @intCast(indices.strides[i]);
    for (axis + 1..t.ndim) |i| st[lead + indices.ndim + i - 1] = @intCast(t.strides[i]);
    const lanes = packed_copy.takeLanes(t, out, axis);
    const wide = lanes > 1;
    const pipeline = try takeKernel(t.dtype, indices.dtype, wide);
    var axis_stride = t.strides[axis];
    if (wide) {
        g.size.x /= lanes;
        g.shape[g.ndim - 1] = @intCast(g.size.x);
        for (st[0 .. g.ndim - 1]) |*stride| stride.* = @divExact(stride.*, @as(i64, @intCast(lanes)));
        axis_stride /= lanes;
    }
    const p = try core.pass();
    p.pipeline(pipeline);
    core.bind(p, t, 0);
    p.bytes(std.mem.sliceAsBytes(st[0..g.ndim]), 1);
    core.bind(p, indices, 2);
    p.bytes(std.mem.sliceAsBytes(si[0..g.ndim]), 3);
    core.bindOut(p, out, 4);
    p.bytes(std.mem.sliceAsBytes(g.shape[0..g.ndim]), 5);
    p.constant(@as(c_int, @intCast(g.ndim)), 6);
    p.constant(@as(i64, @intCast(axis_stride)), 7);
    p.constant(t.shape[axis], 8);
    core.dispatch(p, g.size, g.groupFor(pipeline));
    return out;
}

/// `start, start + step, ..` below `stop`, as MLX makes it: the length from the f64 arguments, each element
/// `start + i * step` in the dtype with `start` and `step = dtype(start + step) - start` rounded to it first. What MLX
/// refuses, and an int32 start or first step with no int32 value, is refused by name.
pub fn arange(start: f64, stop: f64, step: f64, dtype: Dtype) (Error || error{ ArangeLengthUndefined, ArangeStepZero, ArangeTooLong, ArangeOutOfRange })!*Tensor {
    if (std.math.isNan(start) or std.math.isNan(stop) or std.math.isNan(step) or std.math.isInf(start) or std.math.isInf(stop)) return error.ArangeLengthUndefined;
    if (step == 0) return error.ArangeStepZero;
    // An infinite step toward the stop holds the start alone.
    const lone = std.math.isInf(step) and ((step > 0 and start < stop) or (step < 0 and start > stop));
    const real = if (lone) 1 else @ceil((stop - start) / step);
    if (real > std.math.maxInt(i32)) return error.ArangeTooLong;
    const count: usize = @intFromFloat(@max(0, real));
    const out = try core.freshForHost(dtype, &.{@intCast(count)});
    errdefer core.release(out);
    const bytes = try core.hostBytes(out);
    switch (dtype) {
        .int32 => {
            const lo: f64 = std.math.minInt(i32);
            const hi: f64 = std.math.maxInt(i32);
            if (!(start >= lo and start <= hi) or (!lone and !(start + step >= lo and start + step <= hi))) return error.ArangeOutOfRange;
            const first: i32 = @intFromFloat(start);
            const delta: u32 = if (lone) 0 else @bitCast(@as(i32, @intFromFloat(start + step)) -% first);
            fillArangeI32(@as([]i32, @alignCast(std.mem.bytesAsSlice(i32, bytes))), first, delta);
        },
        .uint32 => {
            const hi: f64 = std.math.maxInt(u32);
            if (!(start >= 0 and start <= hi) or (!lone and !(start + step >= 0 and start + step <= hi))) return error.ArangeOutOfRange;
            const first: u32 = @intFromFloat(start);
            const delta: u32 = if (lone) 0 else @as(u32, @intFromFloat(start + step)) -% first;
            fillArangeU32(@as([]u32, @alignCast(std.mem.bytesAsSlice(u32, bytes))), first, delta);
        },
        .float32 => {
            const first: f32 = @floatCast(start);
            const delta: f32 = if (lone) 0 else @as(f32, @floatCast(start + step)) - first;
            fillArangeF32(@as([]f32, @alignCast(std.mem.bytesAsSlice(f32, bytes))), first, delta);
        },
        else => return core.refusing("arange in a dtype other than int32, uint32 and f32", error.TensorDtype),
    }
    return out;
}

/// `first + i * delta` as a wrapping u32, 8 lanes at a time; the scalar tail is the same expression.
fn fillArangeI32(out: []i32, first: i32, delta: u32) void {
    fillArangeU32(@ptrCast(out), @bitCast(first), delta);
}

/// `first +% i *% delta`, 8 lanes at a time. The lane index is `base +% iota`, so lane `k` of block
/// `i` computes exactly `first +% (i + k) *% delta` — the same wrapping arithmetic as the scalar.
fn fillArangeU32(out: []u32, first: u32, delta: u32) void {
    const V = @Vector(8, u32);
    const fv: V = @splat(first);
    const dv: V = @splat(delta);
    const iota: V = std.simd.iota(u32, 8);
    var i: usize = 0;
    while (i + 8 <= out.len) : (i += 8) {
        const idx: V = @as(V, @splat(@as(u32, @intCast(i)))) +% iota;
        out[i..][0..8].* = fv +% idx *% dv;
    }
    while (i < out.len) : (i += 1) out[i] = first +% @as(u32, @intCast(i)) *% delta;
}

/// `@mulAdd(i, delta, first)`, 8 lanes at a time: MLX's kernel computes `start + index * step`, which
/// Metal contracts into one fused multiply-add, so the vector form must fuse too.
fn fillArangeF32(out: []f32, first: f32, delta: f32) void {
    const V = @Vector(8, f32);
    const U = @Vector(8, u32);
    const fv: V = @splat(first);
    const dv: V = @splat(delta);
    const iota: U = std.simd.iota(u32, 8);
    var i: usize = 0;
    while (i + 8 <= out.len) : (i += 8) {
        // The lane index is an exact u32 before the widening, so lane k converts `i + k` — never
        // `f32(i) + k`, which would round differently past 2^24.
        const idx: V = @floatFromInt(@as(U, @splat(@as(u32, @intCast(i)))) +% iota);
        out[i..][0..8].* = @mulAdd(V, idx, dv, fv);
    }
    while (i < out.len) : (i += 1) out[i] = @mulAdd(f32, @floatFromInt(@as(u32, @intCast(i))), delta, first);
}

/// MLX's `full`: `vals` cast to `dtype` and broadcast to `shape`, written out (the `Full` primitive's copy).
pub fn full(shape: []const c_int, vals: *Tensor, dtype: Dtype) Error!*Tensor {
    for (shape) |d| if (d < 0) return error.TensorShape;
    const cast = try astype(vals, dtype);
    defer core.release(cast);
    const wide = try broadcastTo(cast, shape);
    defer core.release(wide);
    return contiguousCopy(wide);
}

/// MLX's `ones`: `full` of a one of `dtype`.
pub fn onesOf(shape: []const c_int, dtype: Dtype) Error!*Tensor {
    const one: i32 = 1;
    const v = try core.fromHost(std.mem.asBytes(&one), .int32, &.{});
    defer core.release(v);
    return full(shape, v, dtype);
}

/// MLX's `tile`: `t` reshaped with a unit axis before each repeated one, broadcast over the repeats, and flattened back.
pub fn tile(t: *Tensor, reps_in: []const c_int) Error!*Tensor {
    const rank = @max(reps_in.len, t.ndim);
    var reps: core.Dims = .{};
    var shape: core.Dims = .{};
    for (0..rank - reps_in.len) |_| try reps.append(1);
    try reps.appendSlice(reps_in);
    for (0..rank - t.ndim) |_| try shape.append(1);
    try shape.appendSlice(t.dims());
    var expand: core.Dims = .{};
    var broad: core.Dims = .{};
    var final: core.Dims = .{};
    for (reps.slice(), shape.slice()) |r, d| {
        if (r < 0) return error.TensorShape;
        if (r != 1) {
            try expand.append(1);
            try broad.append(r);
        }
        try expand.append(d);
        try broad.append(d);
        try final.append(std.math.mul(c_int, r, d) catch return error.TensorShape);
    }
    const x = try reshape(t, expand.slice());
    defer core.release(x);
    const wide = try broadcastTo(x, broad.slice());
    defer core.release(wide);
    return reshape(wide, final.slice());
}

/// MLX's `split` into `parts` equal pieces along `axis`: views of `t`.
pub fn split(t: *Tensor, parts: c_int, axis_in: c_int, out: []*Tensor) Error!void {
    const axis = try core.resolveAxis(axis_in, t.ndim);
    if (parts <= 0 or out.len != parts) return error.TensorShape;
    const width = t.shape[axis];
    if (@rem(width, parts) != 0) return error.TensorShape;
    const each = @divExact(width, parts);
    var start: [max_dims]c_int = @splat(0);
    var stop: [max_dims]c_int = undefined;
    const step: [max_dims]c_int = @splat(1);
    @memcpy(stop[0..t.ndim], t.dims());
    var made: usize = 0;
    errdefer for (out[0..made]) |o| core.release(o);
    for (out, 0..) |*o, i| {
        start[axis] = each * @as(c_int, @intCast(i));
        stop[axis] = start[axis] + each;
        o.* = try slice(t, start[0..t.ndim], stop[0..t.ndim], step[0..t.ndim]);
        made += 1;
    }
}

/// MLX's `isfinite`: neither infinite nor NaN; every integer and bool is.
pub fn isFinite(t: *Tensor) Error!*Tensor {
    switch (t.dtype) {
        .float32, .float16, .bfloat16 => return elementwise("isfinite", 1, &.{t}, .bool_, t.dims()),
        .bool_, .uint8, .uint16, .uint32, .uint64, .int8, .int16, .int32, .int64 => {
            const yes: u8 = 1;
            const v = try core.fromHost(std.mem.asBytes(&yes), .bool_, &.{});
            defer core.release(v);
            return full(t.dims(), v, .bool_);
        },
        else => return core.refusing("isfinite of a dtype other than a float, an integer or bool", error.TensorDtype),
    }
}

/// A reduction over every axis: a result of no axes, or of `t`'s axes each one wide.
fn wholeOf(r: *Tensor, t: *const Tensor, keepdims: bool) Error!*Tensor {
    if (!keepdims) return r;
    defer core.release(r);
    const ones_shape: [max_dims]c_int = @splat(1);
    return reshape(r, ones_shape[0..t.ndim]);
}

/// MLX's `sum` over every axis. Caller promotes `t` per MLX's sum dtype rule first.
pub fn sumAll(t: *Tensor, keepdims: bool) Error!*Tensor {
    if (t.size() == 0) {
        const z = try zeros(&.{}, t.dtype);
        return wholeOf(z, t, keepdims);
    }
    const flat = try reshape(t, &.{@intCast(t.size())});
    defer core.release(flat);
    return wholeOf(try reduce(.sum, flat, 0, false), t, keepdims);
}

/// MLX's `max` over every axis.
pub fn maxAll(t: *Tensor, keepdims: bool) Error!*Tensor {
    if (t.size() == 0) return core.refusing("the max of no elements", error.TensorShape);
    const flat = try reshape(t, &.{@intCast(t.size())});
    defer core.release(flat);
    return wholeOf(try reduce(.max, flat, 0, false), t, keepdims);
}

/// MLX's `all` over every axis, of a bool array: no element false.
pub fn allOf(t: *Tensor, keepdims: bool) Error!*Tensor {
    if (t.dtype != .bool_) return core.refusing("all of an array that is not bool", error.TensorDtype);
    if (t.size() == 0) {
        const yes: u8 = 1;
        return wholeOf(try core.fromHost(std.mem.asBytes(&yes), .bool_, &.{}), t, keepdims);
    }
    const flat = try reshape(t, &.{@intCast(t.size())});
    defer core.release(flat);
    const miss = try elementwise("all_miss", 1, &.{flat}, .uint8, flat.dims());
    defer core.release(miss);
    const any = try reduce(.max, miss, 0, false);
    defer core.release(any);
    return wholeOf(try elementwise("all_none", 1, &.{any}, .bool_, any.dims()), t, keepdims);
}

/// MLX's `any` over `axes` of a bool array (`Reduce::Or`): some element true. A bool OR is exact, so the reduction of
/// its 0/1 bytes gives MLX's bytes whatever kernel runs it.
pub fn anyAxes(t: *Tensor, axes: []const c_int, keepdims: bool) Error!*Tensor {
    if (t.dtype != .bool_) return core.refusing("any of an array that is not bool", error.TensorDtype);
    if (t.size() == 0) return core.refusing("any over an array of no elements", error.TensorUnsupported);
    if (axes.len > max_dims) return error.TensorShape;
    var norm: [max_dims]c_int = undefined;
    for (axes, 0..) |ax, i| {
        norm[i] = @intCast(try core.resolveAxis(ax, t.ndim));
    }
    var x = try elementwise("any_bytes", 1, &.{t}, .uint8, t.dims());
    defer core.release(x);
    for (norm[0..axes.len]) |at| {
        const r = try reduce(.max, x, at, true);
        core.release(x);
        x = r;
    }
    const kept = try elementwise("any_true", 1, &.{x}, .bool_, x.dims());
    if (keepdims) return kept;
    defer core.release(kept);
    return squeeze(kept, norm[0..axes.len]);
}

/// MLX's `array_equal`: false for two shapes, else every element equal in the promoted type (NaN equal to NaN under
/// `equal_nan`, for floats).
pub fn arrayEqual(a: *Tensor, b: *Tensor, equal_nan: bool) Error!*Tensor {
    if (!std.mem.eql(c_int, a.dims(), b.dims())) {
        const no: u8 = 0;
        return core.fromHost(std.mem.asBytes(&no), .bool_, &.{});
    }
    const floats = [_]Dtype{ .float16, .bfloat16, .float32 };
    const dtype = promoteTypes(a.dtype, b.dtype);
    const af = std.mem.indexOfScalar(Dtype, &floats, dtype) != null;
    const ca = try astype(a, dtype);
    defer core.release(ca);
    const cb = try astype(b, dtype);
    defer core.release(cb);
    const eq = if (equal_nan and af)
        try elementwise("eq_nan", 2, &.{ ca, cb }, .bool_, ca.dims())
    else
        try elementwise("eq_all", 2, &.{ ca, cb }, .bool_, ca.dims());
    defer core.release(eq);
    return allOf(eq, false);
}

pub fn zeros(shape: []const c_int, dtype: Dtype) Error!*Tensor {
    const out = try core.freshForHost(dtype, shape);
    errdefer core.release(out);
    // A dry ask's bytes are zeros already, and so is a buffer new from the device.
    if (core.dryFresh(out) or core.takeZero(out)) return out;
    const bytes = try core.hostBytes(out);
    @memset(bytes, 0);
    core.noteZeroFill(bytes.len);
    return out;
}

/// A buffer of `shape` nothing has written: for rows a holder writes before it reads them (a row store's reserve), so
/// no fill is paid for them. Under test the pool's poison shows a read of one.
pub fn reserve(shape: []const c_int, dtype: Dtype) Error!*Tensor {
    if (comptime unit_split.call_cooler_extern) return cooler_call.callTyped("ops_reserve", @TypeOf(reserve), .{ shape, dtype });
    const out = try core.freshForHost(dtype, shape);
    out.store.known_zero = false;
    return out;
}

/// `zeros` written by a GPU pass: arena bytes, none of the host ring's.
pub fn zerosOnGpu(shape: []const c_int, dtype: Dtype) Error!*Tensor {
    const out = try core.fresh(dtype, shape);
    errdefer core.release(out);
    if (out.size() == 0) return out;
    if (out.size() > std.math.maxInt(u32) - flat_per_thread) return core.refusing("GPU zeros past 2^32 elements", error.TensorShape);
    const pipeline = try widthSpecialKernel(.{ .zeros = spec.ByteWidth.of(try specDtype(dtype)) });
    const p = try core.pass();
    p.pipeline(pipeline);
    core.bindOut(p, out, 0);
    const n: u32 = @intCast(out.size());
    p.constant(n, 1);
    const threads = (out.size() + flat_per_thread - 1) / flat_per_thread;
    const max_tg = if (pipeline.max_threads > 0) @min(pipeline.max_threads, 256) else 256;
    core.dispatch(p, .{ .x = threads }, .{ .x = @min(threads, max_tg) });
    return out;
}

/// `t` with each element along `axis` written `count` times in a row.
pub fn repeat(t: *Tensor, count: c_int, axis_in: c_int) Error!*Tensor {
    const axis = try core.resolveAxis(axis_in, t.ndim);
    if (count < 0 or t.ndim + 1 > max_dims) return error.TensorShape;
    const wide = try expandDims(t, @intCast(axis + 1));
    defer core.release(wide);
    var shape: [max_dims]c_int = undefined;
    @memcpy(shape[0..wide.ndim], wide.dims());
    shape[axis + 1] = count;
    const spread = try broadcastTo(wide, shape[0..wide.ndim]);
    defer core.release(spread);
    @memcpy(shape[0..t.ndim], t.dims());
    shape[axis] = std.math.mul(c_int, shape[axis], count) catch return error.TensorShape;
    return reshape(spread, shape[0..t.ndim]);
}

/// `parts` joined along a new axis.
pub fn stack(parts: []const *Tensor, axis: c_int) Error!*Tensor {
    if (parts.len == 0) return error.TensorShape;
    const at: c_int = @intCast(try core.resolveInsertAxis(axis, parts[0].ndim));
    const wide = try gpa.alloc(*Tensor, parts.len);
    defer gpa.free(wide);
    var n: usize = 0;
    defer for (wide[0..n]) |w| core.release(w);
    for (parts) |part| {
        if (part.ndim != parts[0].ndim) return error.TensorShape;
        wide[n] = try expandDims(part, at);
        n += 1;
    }
    return concatenate(wide[0..n], at);
}

/// `t[.., indices[..], ..]` along `axis`: the result has `indices`' shape, which matches `t`'s off the axis.
pub fn takeAlong(t: *Tensor, indices: *Tensor, axis_in: c_int) Error!*Tensor {
    const axis = try core.resolveAxis(axis_in, t.ndim);
    if (indices.ndim != t.ndim) return error.TensorShape;
    switch (indices.dtype) {
        .uint8, .uint16, .uint32, .uint64, .int8, .int16, .int32, .int64 => {},
        else => return core.refusing("take_along with indices that are not integers", error.TensorDtype),
    }
    for (0..t.ndim) |i| {
        if (i != axis and t.shape[i] != indices.shape[i]) return error.TensorShape;
    }
    const pipeline = try takeKernel(t.dtype, indices.dtype, false);
    const g = Grid.of(indices.dims());
    const out = try core.fresh(t.dtype, indices.dims());
    errdefer core.release(out);
    if (out.size() == 0) return out;
    if (t.shape[axis] == 0) return error.TensorShape;
    const lead = g.ndim - t.ndim;
    var st: [max_dims]i64 = @splat(0);
    for (0..t.ndim) |i| {
        if (i != axis) st[lead + i] = @intCast(t.strides[i]);
    }
    const si = g.strides(indices);
    const p = try core.pass();
    p.pipeline(pipeline);
    core.bind(p, t, 0);
    p.bytes(std.mem.sliceAsBytes(st[0..g.ndim]), 1);
    core.bind(p, indices, 2);
    p.bytes(std.mem.sliceAsBytes(si[0..g.ndim]), 3);
    core.bindOut(p, out, 4);
    p.bytes(std.mem.sliceAsBytes(g.shape[0..g.ndim]), 5);
    p.constant(@as(c_int, @intCast(g.ndim)), 6);
    p.constant(@as(i64, @intCast(t.strides[axis])), 7);
    p.constant(t.shape[axis], 8);
    core.dispatch(p, g.size, g.groupFor(pipeline));
    return out;
}

/// MLX's `put_along_axis`: a copy of `t` with `values` written at `indices` along `axis`. Two indices that meet
/// write in no set order, as under MLX.
pub fn putAlong(t: *Tensor, indices: *Tensor, values_in: *Tensor, axis_in: c_int) Error!*Tensor {
    const out = try contiguousCopy(t);
    errdefer core.release(out);
    try putAlongTo(t, indices, values_in, axis_in, out);
    return out;
}

/// `putAlong` written into `t`'s own bytes, which nothing else may read meanwhile: no copy of `t` is made.
pub fn putAlongInPlace(t: *Tensor, indices: *Tensor, values: *Tensor, axis: c_int) Error!void {
    if (!t.rowContiguous()) return core.refusing("put_along in place into a tensor that is not row-contiguous", error.TensorUnsupported);
    return putAlongTo(t, indices, values, axis, t);
}

fn putAlongTo(t: *Tensor, indices: *Tensor, values_in: *Tensor, axis_in: c_int, out: *Tensor) Error!void {
    const axis = try core.resolveAxis(axis_in, t.ndim);
    if (indices.ndim != t.ndim) return error.TensorShape;
    switch (indices.dtype) {
        .uint8, .uint16, .uint32, .uint64, .int8, .int16, .int32, .int64 => {},
        else => return core.refusing("put_along with indices that are not integers", error.TensorDtype),
    }
    for (0..t.ndim) |i| {
        if (i != axis and t.shape[i] != indices.shape[i]) return error.TensorShape;
    }
    const typed = try astype(values_in, t.dtype);
    defer core.release(typed);
    const values = try broadcastTo(typed, indices.dims());
    defer core.release(values);
    if (indices.size() == 0) return;
    if (t.shape[axis] == 0) return error.TensorShape;
    const pipeline = try indexedKernel(true, t.dtype, indices.dtype);
    const g = Grid.of(indices.dims());
    const lead = g.ndim - t.ndim;
    var so: [max_dims]i64 = @splat(0);
    for (0..t.ndim) |i| {
        if (i != axis) so[lead + i] = @intCast(out.strides[i]);
    }
    const su = g.strides(values);
    const si = g.strides(indices);
    const p = try core.pass();
    p.pipeline(pipeline);
    core.bind(p, values, 0);
    p.bytes(std.mem.sliceAsBytes(su[0..g.ndim]), 1);
    core.bind(p, indices, 2);
    p.bytes(std.mem.sliceAsBytes(si[0..g.ndim]), 3);
    core.bindOut(p, out, 4);
    p.bytes(std.mem.sliceAsBytes(so[0..g.ndim]), 5);
    p.bytes(std.mem.sliceAsBytes(g.shape[0..g.ndim]), 6);
    p.constant(@as(c_int, @intCast(g.ndim)), 7);
    p.constant(@as(i64, @intCast(out.strides[axis])), 8);
    p.constant(t.shape[axis], 9);
    core.dispatch(p, g.size, g.groupFor(pipeline));
}

/// MLX's constant `pad`: `t` with `low[i]` and `high[i]` elements of `value` added around `axes[i]`.
pub fn pad(t: *Tensor, axes: []const c_int, low: []const c_int, high: []const c_int, value_in: *Tensor) Error!*Tensor {
    if (axes.len != low.len or axes.len != high.len or value_in.size() != 1) return error.TensorShape;
    var shape: [max_dims]c_int = undefined;
    @memcpy(shape[0..t.ndim], t.dims());
    var before: [max_dims]c_int = @splat(0);
    for (axes, low, high) |a, lo, hi| {
        const axis = try core.resolveAxis(a, t.ndim);
        if (lo < 0 or hi < 0) return error.TensorShape;
        before[axis] = std.math.add(c_int, before[axis], lo) catch return error.TensorShape;
        const pad_sum = std.math.add(c_int, lo, hi) catch return error.TensorShape;
        shape[axis] = std.math.add(c_int, shape[axis], pad_sum) catch return error.TensorShape;
    }
    const value = try astype(value_in, t.dtype);
    defer core.release(value);
    const pipeline = try widthSpecialKernel(.{ .pad = spec.ByteWidth.of(try specDtype(t.dtype)) });
    const g = Grid.of(shape[0..t.ndim]);
    const out = try core.fresh(t.dtype, shape[0..t.ndim]);
    errdefer core.release(out);
    if (out.size() == 0) return out;
    const lead = g.ndim - t.ndim;
    var lo: [max_dims]c_int = @splat(0);
    var extent: [max_dims]c_int = @splat(1);
    var strides: [max_dims]i64 = @splat(0);
    for (0..t.ndim) |i| {
        lo[lead + i] = before[i];
        extent[lead + i] = t.shape[i];
        strides[lead + i] = @intCast(t.strides[i]);
    }
    const p = try core.pass();
    p.pipeline(pipeline);
    core.bind(p, t, 0);
    p.bytes(std.mem.sliceAsBytes(strides[0..g.ndim]), 1);
    p.bytes(std.mem.sliceAsBytes(lo[0..g.ndim]), 2);
    p.bytes(std.mem.sliceAsBytes(extent[0..g.ndim]), 3);
    core.bind(p, value, 4);
    core.bindOut(p, out, 5);
    p.bytes(std.mem.sliceAsBytes(g.shape[0..g.ndim]), 6);
    p.constant(@as(c_int, @intCast(g.ndim)), 7);
    core.dispatch(p, g.size, g.groupFor(pipeline));
    return out;
}

/// The index of the first largest element along `axis`, uint32.
pub fn argmax(t: *Tensor, axis_in: c_int, keepdims: bool) Error!*Tensor {
    const axis = try core.resolveAxis(axis_in, t.ndim);
    const out = try stock_reduce.argmax(t, axis);
    if (keepdims) return out;
    const squeezed = try squeeze(out, &.{@intCast(axis)});
    core.release(out);
    return squeezed;
}

test "arange fills: the 8-lane writers are bit-exact against the scalar expression over edge lengths" {
    const t = std.testing;
    const a = t.allocator;
    const lens = [_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127 };
    for (lens) |n| {
        const i32s = try a.alloc(i32, n);
        defer a.free(i32s);
        const u32s = try a.alloc(u32, n);
        defer a.free(u32s);
        const f32s = try a.alloc(f32, n);
        defer a.free(f32s);
        // int32: the extremes wrap, exactly as the scalar's `+%`/`*%` does.
        for ([_]struct { first: i32, delta: u32 }{
            .{ .first = 0, .delta = 1 },
            .{ .first = -7, .delta = 3 },
            .{ .first = std.math.maxInt(i32), .delta = 1 },
            .{ .first = std.math.minInt(i32), .delta = 0xFFFF_FFFF },
            .{ .first = 5, .delta = 0x8000_0000 },
        }) |c| {
            fillArangeI32(i32s, c.first, c.delta);
            for (i32s, 0..) |got, i| {
                const want: i32 = @bitCast(@as(u32, @bitCast(c.first)) +% @as(u32, @intCast(i)) *% c.delta);
                try t.expectEqual(want, got);
            }
        }
        for ([_]struct { first: u32, delta: u32 }{
            .{ .first = 0, .delta = 1 },
            .{ .first = 9, .delta = 0 },
            .{ .first = std.math.maxInt(u32), .delta = 1 },
            .{ .first = 0, .delta = 0xFFFF_FFFF },
        }) |c| {
            fillArangeU32(u32s, c.first, c.delta);
            for (u32s, 0..) |got, i| try t.expectEqual(c.first +% @as(u32, @intCast(i)) *% c.delta, got);
        }
        // f32: `@mulAdd` must fuse in the vector path too, so the bits match the scalar exactly.
        for ([_]struct { first: f32, delta: f32 }{
            .{ .first = 0, .delta = 1 },
            .{ .first = -0.5, .delta = 0.25 },
            .{ .first = 1e30, .delta = 1e30 },
            .{ .first = std.math.floatMin(f32), .delta = std.math.floatMin(f32) },
            .{ .first = -0.0, .delta = 0 },
        }) |c| {
            fillArangeF32(f32s, c.first, c.delta);
            for (f32s, 0..) |got, i| {
                const want = @mulAdd(f32, @floatFromInt(@as(u32, @intCast(i))), c.delta, c.first);
                try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
            }
        }
    }
}

test "ops gather: take and put_along guard pick against [0, axis_len) and sushi_read_index fails closed" {
    const a = std.testing.allocator;
    try std.testing.expect(std.mem.indexOf(u8, spec.ops_metal_helpers, "if (axis_len <= 0) return -1;") != null);
    try std.testing.expect(std.mem.indexOf(u8, spec.ops_metal_helpers, "u < uint64_t(axis_len) ? long(u) : -1;") != null);
    try std.testing.expect(std.mem.indexOf(u8, spec.ops_metal_helpers, "default: return -1;") != null);

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    for (spec.ByteWidth.all) |bw| {
        buf.clearRetainingCapacity();
        var name_buf: [64]u8 = undefined;
        const take_name = try (spec.OpKernel{ .take = bw }).fnName(&name_buf);
        try spec.formatTakeKernel(&buf, a, take_name, bw);
        try std.testing.expect(std.mem.indexOf(u8, buf.items, "(pick >= 0 && pick < long(axis_len))") != null);
        var zero_buf: [32]u8 = undefined;
        const zero_expr = try std.fmt.bufPrint(&zero_buf, ": {s}(0);", .{bw.metalType()});
        try std.testing.expect(std.mem.indexOf(u8, buf.items, zero_expr) != null);

        buf.clearRetainingCapacity();
        const put_name = try (spec.OpKernel{ .put_along = bw }).fnName(&name_buf);
        try spec.formatPutAlongKernel(&buf, a, put_name, bw);
        try std.testing.expect(std.mem.indexOf(u8, buf.items, "if (pick >= 0 && pick < long(axis_len)) {") != null);
        try std.testing.expect(std.mem.indexOf(u8, buf.items, "out[sushi_loc(at, shape, so, ndim) + pick * axis_stride] = upd[sushi_loc(at, shape, su, ndim)];") != null);
    }
}
