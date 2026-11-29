//! MLX's dense gathered product on the engine: `gather_mm` (mlx/ops.cpp) and `GatherMM::eval_gpu` with `gather_mv`
//! (mlx/backend/metal/matmul.cpp) over the compiled kernels of `sushi.metallib`, so a product here writes the bytes it
//! writes under MLX. Ported from MLX's Metal backend (MIT, see NOTICE). Refused by name, each with its reason
//! (`core.refusing`), and reached by no caller: multi-row dense gathered matmul (`m > 1`), the sorted kernels of a
//! one-row product (`gather_mm_rhs`), operands of two dtypes (MLX's promotion), any but a float dtype, a 1-D operand,
//! an empty one, and indices with no axes.

const std = @import("std");
const core = @import("core.zig");
const ops = @import("ops.zig");
const stock = @import("stock.zig");
const matmul = @import("matmul.zig");
const quantized = @import("quantized.zig");

const Tensor = core.Tensor;
const Error = core.Error;

/// `a @ b[rhs]` per index pair: `lhs` picks the batch of `a` and `rhs` the matrix of `b`, each the default `arange`
/// over its batch when not given; `sorted` (the indices given are in order) lets MLX take the sorted kernels.
pub fn gatherMm(a_in: *Tensor, b_in: *Tensor, lhs_in: ?*Tensor, rhs_in: ?*Tensor, sorted: bool) Error!*Tensor {
    if (lhs_in == null and rhs_in == null) return matmul.matmul(a_in, b_in);
    if (a_in.ndim < 2 or b_in.ndim < 2) return core.refusing("a 1-D operand is not ported", error.TensorUnsupported);
    if (a_in.dtype != b_in.dtype) return core.refusing("operands of two dtypes (MLX's promotion) are not ported", error.TensorUnsupported);
    if (a_in.dtype != .float32 and a_in.dtype != .float16 and a_in.dtype != .bfloat16) return core.refusing("a dtype other than float32, float16 and bfloat16 is not ported", error.TensorDtype);
    if (a_in.shape[a_in.ndim - 1] != b_in.shape[b_in.ndim - 2]) return error.TensorShape;
    if (a_in.size() == 0 or b_in.size() == 0) return core.refusing("an empty operand is not ported", error.TensorUnsupported);
    const m: usize = @intCast(a_in.shape[a_in.ndim - 2]);
    const n: usize = @intCast(b_in.shape[b_in.ndim - 1]);
    const k: usize = @intCast(a_in.shape[a_in.ndim - 1]);
    if (m > 1) return core.refusing("a multi-row gather_mm (m > 1) is not ported", error.TensorUnsupported);
    if (sorted and lhs_in == null) return core.refusing("the sorted kernels of a one-row product (gather_mm_rhs) are not ported", error.TensorUnsupported);

    const lhs0 = try quantized.indicesOrDefault(lhs_in, a_in);
    defer core.release(lhs0);
    const rhs0 = try quantized.indicesOrDefault(rhs_in, b_in);
    defer core.release(rhs0);
    var idx_shape: [core.max_dims]c_int = undefined;
    const idx_dims = try quantized.broadcastShape(lhs0, rhs0, &idx_shape);
    if (idx_dims.len == 0) return core.refusing("indices with no axes are not ported", error.TensorUnsupported);
    const lhs = try ops.broadcastTo(lhs0, idx_dims);
    defer core.release(lhs);
    const rhs = try ops.broadcastTo(rhs0, idx_dims);
    defer core.release(rhs);

    var out_shape = try core.Dims.of(idx_dims);
    try out_shape.appendSlice(&.{ @intCast(m), @intCast(n) });
    const out = try core.fresh(a_in.dtype, out_shape.slice());
    errdefer core.release(out);
    if (out.size() == 0) return out;
    try gatherMv(b_in, a_in, rhs, lhs, out, n, k);
    return out;
}

/// A tensor's strides as the kernels read them.
const Strides = struct {
    v: [2 * core.max_dims]i64 = undefined,
    len: usize = 0,

    fn of(ts: []const *const Tensor) Strides {
        var s: Strides = .{};
        for (ts) |t| for (t.strides[0..t.ndim]) |x| {
            s.v[s.len] = @intCast(x);
            s.len += 1;
        };
        return s;
    }

    fn slice(self: *const Strides) []const i64 {
        return self.v[0..self.len];
    }
};

fn shapeBytes(t: *const Tensor) []const u8 {
    return std.mem.sliceAsBytes(t.shape[0..t.ndim]);
}

/// `gather_mv`: one row per pair (`vec @ mat`).
fn gatherMv(mat_in: *Tensor, vec_in: *Tensor, mat_idx: *const Tensor, vec_idx: *const Tensor, out: *Tensor, out_len: usize, k: usize) Error!void {
    const mat = try matmul.matrixOperand(mat_in, out_len == 1);
    defer core.release(mat.t);
    const vec = try matmul.matrixOperand(vec_in, true);
    defer core.release(vec.t);
    const transpose_mat = !mat.transposed;

    var tm: usize = 4;
    var tn: usize = 4;
    var sm: usize = 1;
    var sn: usize = 32;
    var bm: usize = 1;
    var bn: usize = 1;
    var per_group: usize = undefined;
    if (transpose_mat) {
        if (k >= 8192 and out_len >= 2048) {
            sm = 4;
            sn = 8;
        } else {
            sm = 8;
            sn = 4;
        }
        bn = if (out_len >= 2048) 16 else if (out_len >= 512) 4 else 2;
        if (out_len < tn) tn = 1;
        per_group = bn * sn * tn;
    } else {
        bm = if (out_len >= 4096) 8 else 4;
        if (out_len < tm) tm = 1;
        per_group = bm * sm * tm;
    }
    var buf: [96]u8 = undefined;
    const kern = try stock.kernel(try stock.named(&buf, "gemv_{s}gather_{s}_bm{d}_bn{d}_sm{d}_sn{d}_tm{d}_tn{d}", .{ if (transpose_mat) "t_" else "", try stock.typeName(out.dtype), bm, bn, sm, sn, tm, tn }));

    const index_strides = Strides.of(&.{ vec_idx, mat_idx });
    const vec_strides = Strides.of(&.{vec.t});
    const mat_strides = Strides.of(&.{mat.t});
    const p = try core.pass();
    p.pipeline(kern);
    core.bind(p, mat.t, 0);
    core.bind(p, vec.t, 1);
    core.bindOut(p, out, 3);
    p.constant(int(k), 4);
    p.constant(int(out_len), 5);
    p.constant(@as(c_int, @intCast(mat.ld)), 6);
    p.constant(int(out.ndim - 2), 9);
    p.bytes(shapeBytes(out), 10);
    p.bytes(std.mem.sliceAsBytes(index_strides.slice()), 11);
    p.constant(int(vec.t.ndim - 2), 12);
    p.bytes(shapeBytes(vec.t), 13);
    p.bytes(std.mem.sliceAsBytes(vec_strides.slice()), 14);
    p.constant(int(mat.t.ndim - 2), 15);
    p.bytes(shapeBytes(mat.t), 16);
    p.bytes(std.mem.sliceAsBytes(mat_strides.slice()), 17);
    core.bind(p, vec_idx, 18);
    core.bind(p, mat_idx, 19);
    core.dispatchGroups(p, .{ .x = (out_len + per_group - 1) / per_group, .y = 1, .z = out.size() / out_len }, .{ .x = 32, .y = bn, .z = bm });
}

fn int(v: usize) c_int {
    return @intCast(v);
}
