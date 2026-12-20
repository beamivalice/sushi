const std = @import("std");
const builtin = @import("builtin");
const pool_mod = @import("../core/pool.zig");
const format = @import("sushi_exl3").format;
const encode = @import("encode.zig");
const st = @import("../core/safetensors.zig");
const expectError = @import("../core/test_expect.zig").expectError;

extern "c" fn dpotrf_(uplo: *u8, n: *c_int, a: [*]f64, lda: *c_int, info: *c_int) c_int;

pub const had_dim = format.HAD_DIM;
pub const sigma_reg: f32 = 0.025;
pub const codebook_scale: f32 = 1.24371088;
const out_scale_skew_cutoff = 0.15;
const g_scale_tol = 0.03;
const g_scale_max_evals = 10;
const g_scale_tiles = 128;
const g_scale_width = 3;
const ldl_block = 16;
const ldlq_buffer_rows = 128;
const ldlq_feedback_rows = 16;
pub const max_cholesky_retries = 10;

pub const OutScales = enum { auto, always, never };

pub const Regularized = struct {
    inner: []f32,
    suh: []f32,
    svh: []f32,

    pub fn deinit(self: *Regularized, allocator: std.mem.Allocator) void {
        allocator.free(self.inner);
        allocator.free(self.suh);
        allocator.free(self.svh);
    }
};

fn fwht(comptime T: type, v: *[had_dim]T) void {
    var h: usize = 1;
    while (h < had_dim) : (h *= 2) {
        var i: usize = 0;
        while (i < had_dim) : (i += 2 * h) {
            for (i..i + h) |j| {
                const a = v[j];
                const b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    const scale: T = 1.0 / @sqrt(@as(T, had_dim));
    for (v) |*x| x.* *= scale;
}

const had_lanes = 8;
const HadVec = @Vector(had_lanes, f32);
const HadBits = @Vector(had_lanes, u32);
const had_vecs = had_dim / had_lanes;

/// Flips the sign bit of the lanes `mask` selects: the `a - b` of a short butterfly stage.
inline fn hadNeg(x: HadVec, mask: HadBits) HadVec {
    return @bitCast(@as(HadBits, @bitCast(x)) ^ mask);
}

/// One 128-element run held as eight lanes per vector (`v[k]` holds elements `8k .. 8k+7`): the three short
/// stages (h = 1, 2, 4) are lane shuffles with a sign xor, the four long stages (h = 8, 16, 32, 64) plain
/// lane-wise adds and subtracts. Same operands, same order, same rounding as `fwht`.
inline fn fwhtVec(v: *[had_vecs]HadVec) void {
    inline for (0..had_vecs) |k| {
        const x = v[k];
        const a: HadVec = @shuffle(f32, x, undefined, [8]i32{ 0, 0, 2, 2, 4, 4, 6, 6 });
        const b: HadVec = @shuffle(f32, x, undefined, [8]i32{ 1, 1, 3, 3, 5, 5, 7, 7 });
        v[k] = a + hadNeg(b, .{ 0, 0x8000_0000, 0, 0x8000_0000, 0, 0x8000_0000, 0, 0x8000_0000 });
    }
    inline for (0..had_vecs) |k| {
        const x = v[k];
        const a: HadVec = @shuffle(f32, x, undefined, [8]i32{ 0, 1, 0, 1, 4, 5, 4, 5 });
        const b: HadVec = @shuffle(f32, x, undefined, [8]i32{ 2, 3, 2, 3, 6, 7, 6, 7 });
        v[k] = a + hadNeg(b, .{ 0, 0, 0x8000_0000, 0x8000_0000, 0, 0, 0x8000_0000, 0x8000_0000 });
    }
    inline for (0..had_vecs) |k| {
        const x = v[k];
        const a: HadVec = @shuffle(f32, x, undefined, [8]i32{ 0, 1, 2, 3, 0, 1, 2, 3 });
        const b: HadVec = @shuffle(f32, x, undefined, [8]i32{ 4, 5, 6, 7, 4, 5, 6, 7 });
        v[k] = a + hadNeg(b, .{ 0, 0, 0, 0, 0x8000_0000, 0x8000_0000, 0x8000_0000, 0x8000_0000 });
    }
    inline for (.{ 1, 2, 4, 8 }) |step| inline for (0..had_vecs) |k| {
        if (k & step == 0) {
            const a = v[k];
            const b = v[k + step];
            v[k] = a + b;
            v[k + step] = a - b;
        }
    };
}

const had_lanes64 = 4;
const HadVec64 = @Vector(had_lanes64, f64);
const HadBits64 = @Vector(had_lanes64, u64);
const had_vecs64 = had_dim / had_lanes64;

inline fn hadNeg64(x: HadVec64, mask: HadBits64) HadVec64 {
    return @bitCast(@as(HadBits64, @bitCast(x)) ^ mask);
}

/// 128-element f64 FWHT on four lanes per vector: stages h=1,2 are lane shuffles + sign xor,
/// stages h=4,8,16,32,64 lane-wise adds/subtracts. Same operands, order and rounding as `fwht(f64)`.
inline fn fwhtVecF64(v: *[had_vecs64]HadVec64) void {
    inline for (0..had_vecs64) |k| {
        const x = v[k];
        const a: HadVec64 = @shuffle(f64, x, undefined, [4]i32{ 0, 0, 2, 2 });
        const b: HadVec64 = @shuffle(f64, x, undefined, [4]i32{ 1, 1, 3, 3 });
        v[k] = a + hadNeg64(b, .{ 0, 0x8000_0000_0000_0000, 0, 0x8000_0000_0000_0000 });
    }
    inline for (0..had_vecs64) |k| {
        const x = v[k];
        const a: HadVec64 = @shuffle(f64, x, undefined, [4]i32{ 0, 1, 0, 1 });
        const b: HadVec64 = @shuffle(f64, x, undefined, [4]i32{ 2, 3, 2, 3 });
        v[k] = a + hadNeg64(b, .{ 0, 0, 0x8000_0000_0000_0000, 0x8000_0000_0000_0000 });
    }
    inline for (.{ 1, 2, 4, 8, 16 }) |step| inline for (0..had_vecs64) |k| {
        if (k & step == 0) {
            const a = v[k];
            const b = v[k + step];
            v[k] = a + b;
            v[k + step] = a - b;
        }
    };
}

/// Keep all seven stages on a 128-column panel. Contiguous SIMD butterflies
/// apply the vertical transform without materializing a transposed matrix.
pub fn hadamardRows(comptime T: type, m: []T, rows: usize, cols: usize) void {
    const V = if (T == f64) HadVec64 else HadVec;
    const lanes = @typeInfo(V).vector.len;
    const scale: T = 1.0 / @sqrt(@as(T, had_dim));
    const vs: V = @splat(scale);
    var b: usize = 0;
    while (b < rows) : (b += had_dim) {
        var c0: usize = 0;
        while (c0 < cols) : (c0 += had_dim) {
            const width = @min(had_dim, cols - c0);
            inline for (0..comptime std.math.log2_int(usize, had_dim)) |stage| {
                const h = 1 << stage;
                var i: usize = 0;
                while (i < had_dim) : (i += 2 * h) {
                    for (i..i + h) |j| {
                        const x = m[(b + j) * cols + c0 ..][0..width];
                        const y = m[(b + j + h) * cols + c0 ..][0..width];
                        var c: usize = 0;
                        while (c + lanes <= width) : (c += lanes) {
                            const a: V = x[c..][0..lanes].*;
                            const d: V = y[c..][0..lanes].*;
                            x[c..][0..lanes].* = if (2 * h == had_dim) (a + d) * vs else a + d;
                            y[c..][0..lanes].* = if (2 * h == had_dim) (a - d) * vs else a - d;
                        }
                        while (c < width) : (c += 1) {
                            const a = x[c];
                            const d = y[c];
                            x[c] = if (2 * h == had_dim) (a + d) * scale else a + d;
                            y[c] = if (2 * h == had_dim) (a - d) * scale else a - d;
                        }
                    }
                }
            }
        }
    }
}

pub fn hadamardCols(comptime T: type, m: []T, rows: usize, cols: usize) void {
    if (comptime T == f32) return hadamardColsF32(m, rows, cols);
    if (comptime T == f64) return hadamardColsF64(m, rows, cols);
    var v: [had_dim]T = undefined;
    for (0..rows) |r| {
        var b: usize = 0;
        while (b < cols) : (b += had_dim) {
            @memcpy(&v, m[r * cols + b ..][0..had_dim]);
            fwht(T, &v);
            @memcpy(m[r * cols + b ..][0..had_dim], &v);
        }
    }
}

/// `hadamardCols` for f64: 32 four-lane vectors per 128-element run, bit-identical to `fwht(f64)`.
fn hadamardColsF64(m: []f64, rows: usize, cols: usize) void {
    const scale: f64 = 1.0 / @sqrt(@as(f64, had_dim));
    const vs: HadVec64 = @splat(scale);
    var v: [had_vecs64]HadVec64 = undefined;
    for (0..rows) |r| {
        var b: usize = 0;
        while (b < cols) : (b += had_dim) {
            const base = r * cols + b;
            inline for (0..had_vecs64) |k| v[k] = m[base + k * had_lanes64 ..][0..had_lanes64].*;
            fwhtVecF64(&v);
            inline for (0..had_vecs64) |k| m[base + k * had_lanes64 ..][0..had_lanes64].* = v[k] * vs;
        }
    }
}

/// `hadamardCols` with the run held in eight vectors: contiguous 32-byte loads and stores instead of the
/// per-element copy through a stack array. `admitGeometry` keeps `cols` a multiple of `had_dim`, so every run
/// is a full 128 elements.
fn hadamardColsF32(m: []f32, rows: usize, cols: usize) void {
    const scale: f32 = 1.0 / @sqrt(@as(f32, had_dim));
    const vs: HadVec = @splat(scale);
    var v: [had_vecs]HadVec = undefined;
    for (0..rows) |r| {
        var b: usize = 0;
        while (b < cols) : (b += had_dim) {
            const base = r * cols + b;
            inline for (0..had_vecs) |k| v[k] = m[base + k * had_lanes ..][0..had_lanes].*;
            fwhtVec(&v);
            inline for (0..had_vecs) |k| m[base + k * had_lanes ..][0..had_lanes].* = v[k] * vs;
        }
    }
}

/// Scale in place or into a disjoint sample buffer with one f32 rounding.
pub fn scaleInto(dst: []f32, src: []const f32, g: f32) void {
    std.debug.assert(dst.len == src.len);
    const scale: HadVec = @splat(g);
    var i: usize = 0;
    while (i + had_lanes <= dst.len) : (i += had_lanes) {
        dst[i..][0..had_lanes].* = @as(HadVec, src[i..][0..had_lanes].*) * scale;
    }
    while (i < dst.len) : (i += 1) dst[i] = src[i] * g;
}

const rms_block = 32;

fn blockRms(sq: f32, n: usize) f32 {
    return @sqrt(sq / @as(f32, @floatFromInt(n)));
}

/// Per-output-channel RMS over the strided rows of `weight` [in, out]: eight adjacent columns per vector, so
/// each load is contiguous. Every lane keeps the scalar loop's 32-row block boundaries and accumulation order,
/// and multiplies before it adds, so it is bit-identical.
fn outScales(weight: []const f32, in: usize, out: usize, out_scales: []f32) void {
    var c: usize = 0;
    inline for (.{ 4, 1 }) |groups| {
        const width = groups * had_lanes;
        while (c + width <= out) : (c += width) {
            var total: [groups]HadVec = @splat(@splat(0));
            var r0: usize = 0;
            while (r0 < in) : (r0 += rms_block) {
                var block: [groups]HadVec = @splat(@splat(0));
                for (r0..@min(r0 + rms_block, in)) |r| {
                    const row = weight[r * out + c ..][0..width];
                    inline for (0..groups) |g| {
                        const x: HadVec = row[g * had_lanes ..][0..had_lanes].*;
                        block[g] += x * x;
                    }
                }
                inline for (0..groups) |g| total[g] += block[g];
            }
            const n: HadVec = @splat(@as(f32, @floatFromInt(in)));
            inline for (0..groups) |g| {
                const root: HadVec = @sqrt(total[g] / n);
                out_scales[c + g * had_lanes ..][0..had_lanes].* = root;
            }
        }
    }
    while (c < out) : (c += 1) {
        var total: f32 = 0;
        var r0: usize = 0;
        while (r0 < in) : (r0 += rms_block) {
            var block: f32 = 0;
            for (r0..@min(r0 + rms_block, in)) |r| block += weight[r * out + c] * weight[r * out + c];
            total += block;
        }
        out_scales[c] = blockRms(total, in);
    }
}

fn chooseApplyOutScales(diag: []f32, mode: OutScales, hdiag: ?[]const f32) bool {
    const forced: ?bool = switch (mode) {
        .auto => null,
        .always => true,
        .never => false,
    };
    const d = hdiag orelse return forced orelse true;
    var sum: f64 = 0;
    for (d) |v| sum += @max(v, 0);
    const mean = sum / @as(f64, @floatFromInt(d.len));
    if (!std.math.isFinite(mean) or mean < 1e-20) return forced orelse false;
    if (forced) |f| return f;
    const damp: f32 = @floatCast(@as(f64, sigma_reg) * mean);
    for (diag, d) |*o, v| o.* = @sqrt(@max(v, 0) + damp);
    std.mem.sort(f32, diag, {}, std.sort.desc(f32));
    const cutoff = @max(1, diag.len / 50);
    var top: f64 = 0;
    var all: f64 = 0;
    for (diag, 0..) |v, i| {
        if (i < cutoff) top += v;
        all += v;
    }
    return top / all < out_scale_skew_cutoff;
}

fn squareLen(n: usize) error{ShapeMismatch}!usize {
    return std.math.mul(usize, n, n) catch error.ShapeMismatch;
}

fn admitGeometry(in: usize, out: usize) !void {
    comptime std.debug.assert(had_dim % ldl_block == 0);
    if (in == 0 or out == 0) return error.EmptyTensor;
    if (in % had_dim != 0 or out % had_dim != 0) return error.GeometryUnsupported;
}

fn admitRate(rate: format.Rate, dec: format.Decode) !void {
    if (dec.window == .w16_18 and dec.codebook != .pair1) return error.WindowUnsupported;
    const window = dec.window.effectiveForRate(rate);
    if (rate.n % 2 != 0 or rate.n < format.Rate.min_n or rate.n > format.Rate.max_n) return error.RateUnsupported;
    if (encode.pairSearchable(dec, rate)) return;
    if (window.bits() < 12 or window.bits() > 16) return error.WindowUnsupported;
}

/// Public weight [in, out] row-major to the inner matrix the trellis quantizes, with the scale
/// vectors the decoder multiplies back in: public = diag(suh) H_L inner H_R diag(svh).
pub fn regularize(allocator: std.mem.Allocator, w: []const f32, in: usize, out: usize, sign_in: []const f32, sign_out: []const f32, mode: OutScales, hdiag: ?[]const f32) !Regularized {
    return regularizeScaled(allocator, w, in, out, sign_in, sign_out, mode, hdiag, null);
}

/// `regularize` with the output scales given (`given`, one per output channel) instead of the RMS rule: the
/// quantizer then rounds W / t and the decoder multiplies t back in through `svh`.
pub fn regularizeScaled(allocator: std.mem.Allocator, w: []const f32, in: usize, out: usize, sign_in: []const f32, sign_out: []const f32, mode: OutScales, hdiag: ?[]const f32, given: ?[]const f32) !Regularized {
    return regularizeScaledWithSuh(allocator, w, in, out, sign_in, sign_out, mode, hdiag, given, null);
}

/// Like `regularizeScaled`, except when `fixed_suh` is provided, uses that exact input preconditioner `suh`
/// so two matrices sharing the same input Hessian (e.g. MoE gate_proj and up_proj) share one rotated Hessian & Cholesky factor.
pub fn regularizeScaledWithSuh(allocator: std.mem.Allocator, w: []const f32, in: usize, out: usize, sign_in: []const f32, sign_out: []const f32, mode: OutScales, hdiag: ?[]const f32, given: ?[]const f32, fixed_suh: ?[]const f32) !Regularized {
    try admitGeometry(in, out);
    if (w.len != in * out or sign_in.len != in or sign_out.len != out) return error.ShapeMismatch;
    if (given) |g| if (g.len != out) return error.ShapeMismatch;
    if (hdiag) |d| if (d.len != in) return error.ShapeMismatch;
    if (fixed_suh) |fs| if (fs.len != in) return error.ShapeMismatch;
    const weight = try allocator.alloc(f32, w.len);
    errdefer allocator.free(weight);
    const suh = try allocator.alloc(f32, in);
    errdefer allocator.free(suh);
    const svh = try allocator.dupe(f32, sign_out);
    errdefer allocator.free(svh);
    var stack: [8192]f32 = undefined;
    const out_scales = if (out <= stack.len) stack[0..out] else try allocator.alloc(f32, out);
    defer if (out > stack.len) allocator.free(out_scales);

    var apply = if (given != null) true else chooseApplyOutScales(suh, mode, hdiag);
    if (given) |g| @memcpy(out_scales, g) else outScales(w, in, out, out_scales);
    if (given == null) {
        var mean_sum: f64 = 0;
        for (out_scales) |v| mean_sum += v;
        const out_mean = mean_sum / @as(f64, @floatFromInt(out));
        if (out_mean <= 1e-30) {
            @memset(out_scales, 0);
            if (mode != .auto) apply = true;
        } else {
            const m: f32 = @floatCast(out_mean);
            for (out_scales) |*v| v.* /= m;
        }
    }
    if (apply) {
        for (svh, out_scales) |*s, o| {
            const v = s.* * (if (@abs(o) < 1e-30) 0.1 else o);
            s.* = std.math.copysign(@max(@abs(v), @as(f32, 1e-10)), v);
        }
    }
    for (0..in) |r| {
        const row = weight[r * out ..][0..out];
        const src = w[r * out ..][0..out];
        var c: usize = 0;
        while (c + had_lanes <= out) : (c += had_lanes) {
            row[c..][0..had_lanes].* = @as(HadVec, src[c..][0..had_lanes].*) / @as(HadVec, svh[c..][0..had_lanes].*);
        }
        while (c < out) : (c += 1) row[c] = src[c] / svh[c];
    }
    for (svh, out_scales) |*s, o| if (@abs(o) < 1e-30) {
        s.* = 0;
    };
    hadamardCols(f32, weight, in, out);

    if (fixed_suh) |fs| {
        @memcpy(suh, fs);
    } else {
        for (0..in) |r| {
            var total: f32 = 0;
            var c0: usize = 0;
            while (c0 < out) : (c0 += rms_block) {
                var block: f32 = 0;
                for (c0..@min(c0 + rms_block, out)) |c| block += weight[r * out + c] * weight[r * out + c];
                total += block;
            }
            var in_scale = blockRms(total, out);
            if (@abs(in_scale) < 1e-30) in_scale = 0.1;
            const v = sign_in[r] * in_scale / -codebook_scale;
            suh[r] = std.math.copysign(@max(@abs(v), @as(f32, 1e-10)), v);
        }
    }
    for (0..in) |r| {
        const row = weight[r * out ..][0..out];
        const sr: HadVec = @splat(suh[r]);
        var c: usize = 0;
        while (c + had_lanes <= out) : (c += had_lanes) {
            row[c..][0..had_lanes].* = @as(HadVec, row[c..][0..had_lanes].*) / sr;
        }
        while (c < out) : (c += 1) row[c] /= suh[r];
    }
    hadamardRows(f32, weight, in, out);
    return .{ .inner = weight, .suh = suh, .svh = svh };
}

/// The public input Hessian in the inner basis: H_L diag(suh) H diag(suh) H_L, in float32 (half the memory/bandwidth for GPU f32 Cholesky).
pub fn rotatedHessianF32(allocator: std.mem.Allocator, h: []const f32, suh: []const f32) ![]f32 {
    const n = suh.len;
    try admitGeometry(n, n);
    if (h.len != try squareLen(n)) return error.ShapeMismatch;
    const out = try allocator.alloc(f32, n * n);
    errdefer allocator.free(out);
    for (0..n) |i| {
        const si: @Vector(8, f32) = @splat(suh[i]);
        const src = h[i * n ..][0..n];
        const dst = out[i * n ..][0..n];
        var j: usize = 0;
        while (j + 8 <= n) : (j += 8) {
            const x: @Vector(8, f32) = src[j..][0..8].*;
            const sj: @Vector(8, f32) = suh[j..][0..8].*;
            dst[j..][0..8].* = x * si * sj;
        }
        while (j < n) : (j += 1) dst[j] = src[j] * suh[i] * suh[j];
    }
    hadamardRows(f32, out, n, n);
    hadamardCols(f32, out, n, n);
    return out;
}

/// The public input Hessian in the inner basis: H_L diag(suh) H diag(suh) H_L, in float64.
pub fn rotatedHessian(allocator: std.mem.Allocator, h: []const f32, suh: []const f32) ![]f32 {
    const n = suh.len;
    try admitGeometry(n, n);
    if (h.len != try squareLen(n)) return error.ShapeMismatch;
    const m = try allocator.alloc(f64, n * n);
    defer allocator.free(m);
    try rotatedHessianInto(m, h, suh);
    const out = try allocator.alloc(f32, n * n);
    narrowF64ToF32(out, m);
    return out;
}

/// Write the full-precision rotation to caller-owned storage before the f32 damping boundary.
pub fn rotatedHessianInto(m: []f64, h: []const f32, suh: []const f32) !void {
    return rotatedHessianIntoOn(null, m, h, suh);
}

/// Parallel `rotatedHessianInto` across independent 128-row strips when `pool != null`.
pub fn rotatedHessianIntoOn(pool: ?*pool_mod.Pool, m: []f64, h: []const f32, suh: []const f32) !void {
    const n = suh.len;
    try admitGeometry(n, n);
    if (h.len != try squareLen(n) or m.len != h.len) return error.ShapeMismatch;
    if (pool) |p| if (n >= 2 * had_dim) {
        const blocks = n / had_dim;
        const StripCtx = struct {
            m: []f64,
            h: []const f32,
            suh: []const f32,
            n: usize,

            fn run(self: *const @This(), blk: usize) void {
                const r0 = blk * had_dim;
                const nn = self.n;
                for (r0..r0 + had_dim) |i| {
                    const si: RotVec = @splat(@as(f64, self.suh[i]));
                    const src = self.h[i * nn ..][0..nn];
                    const dst = self.m[i * nn ..][0..nn];
                    var j: usize = 0;
                    while (j + 8 <= nn) : (j += 8) {
                        const x: RotVec = @floatCast(@as(@Vector(8, f32), src[j..][0..8].*));
                        const sj: RotVec = @floatCast(@as(@Vector(8, f32), self.suh[j..][0..8].*));
                        dst[j..][0..8].* = x * si * sj;
                    }
                    while (j < nn) : (j += 1) dst[j] = @as(f64, src[j]) * si[0] * @as(f64, self.suh[j]);
                }
                const strip = self.m[r0 * nn ..][0 .. had_dim * nn];
                hadamardRows(f64, strip, had_dim, nn);
                hadamardCols(f64, strip, had_dim, nn);
            }
        };
        const ctx = StripCtx{ .m = m, .h = h, .suh = suh, .n = n };
        p.run(blocks, &ctx, StripCtx.run);
        return;
    };
    rotateHessian(h, suh, n, m);
    hadamardRows(f64, m, n, n);
    hadamardCols(f64, m, n, n);
}

inline fn narrowF64ToF32(dst: []f32, src: []const f64) void {
    var i: usize = 0;
    while (i + 8 <= dst.len) : (i += 8) {
        const v: @Vector(8, f64) = src[i..][0..8].*;
        dst[i..][0..8].* = @as(@Vector(8, f32), @floatCast(v));
    }
    while (i < dst.len) : (i += 1) dst[i] = @floatCast(src[i]);
}

inline fn widenF32ToF64(dst: []f64, src: []const f32) void {
    var i: usize = 0;
    while (i + 8 <= dst.len) : (i += 8) {
        const v: @Vector(8, f32) = src[i..][0..8].*;
        dst[i..][0..8].* = @as(@Vector(8, f64), @floatCast(v));
    }
    while (i < dst.len) : (i += 1) dst[i] = @floatCast(src[i]);
}

const RotVec = @Vector(8, f64);

/// `m[i][j] = h[i][j] * suh[i] * suh[j]` eight columns at a time: the row scale is one splat, the column
/// scales one contiguous load, and each product rounds where the scalar one does.
fn rotateHessian(h: []const f32, suh: []const f32, n: usize, m: []f64) void {
    for (0..n) |i| {
        const si: RotVec = @splat(@as(f64, suh[i]));
        const src = h[i * n ..][0..n];
        const dst = m[i * n ..][0..n];
        var j: usize = 0;
        while (j + 8 <= n) : (j += 8) {
            const x: RotVec = @floatCast(@as(@Vector(8, f32), src[j..][0..8].*));
            const sj: RotVec = @floatCast(@as(@Vector(8, f32), suh[j..][0..8].*));
            dst[j..][0..8].* = x * si * sj;
        }
        while (j < n) : (j += 1) dst[j] = @as(f64, src[j]) * si[0] * @as(f64, suh[j]);
    }
}

const chol_block = 64;
const Lanes = @Vector(4, f64);

/// Each product joins its lane's sum with one rounding (`@mulAdd`, one fused instruction).
pub fn dotRows(a: []const f64, b: []const f64, len: usize) f64 {
    var acc: Lanes = @splat(0);
    var m: usize = 0;
    while (m + 4 <= len) : (m += 4) {
        const x: Lanes = a[m..][0..4].*;
        const y: Lanes = b[m..][0..4].*;
        acc = @mulAdd(Lanes, x, y, acc);
    }
    var sum = @reduce(.Add, acc);
    while (m < len) : (m += 1) sum = @mulAdd(f64, a[m], b[m], sum);
    return sum;
}

/// In-place lower Cholesky factor of the row-major n x n matrix `a` (reads only the lower triangle;
/// strictly upper triangle contents are unspecified on return).
/// Returns 0, or the 1-based index of the first pivot that is not positive.
pub fn choleskyLower(a: []f64, n: usize) usize {
    return choleskyLowerOn(null, a, n);
}

/// `choleskyLower` using Apple Accelerate `dpotrf_` (AMX/SME) on macOS with a portable blocked
/// NEON fallback (`choleskyLowerFallback`) for non-macOS or `n > maxInt(c_int)`.
pub fn choleskyLowerOn(pool: ?*pool_mod.Pool, a: []f64, n: usize) usize {
    if (n == 0) return 0;
    if (n == 1) {
        const d = a[0];
        if (!(d > 0) or !std.math.isFinite(d)) return 1;
        a[0] = @sqrt(d);
        return 0;
    }
    if (comptime builtin.os.tag == .macos) {
        if (n <= std.math.maxInt(c_int)) {
            // Row-major lower triangle `a[i*n + j]` (i >= j) is column-major upper triangle `A_col(j, i)`.
            // `dpotrf_("U")` reads only `A_col(j, i)` (i >= j) and factors `A_col = U_col^T U_col` with
            // `U_col = L_row^T` (note: Accelerate SME may clobber strictly upper row-major scratch).
            var uplo: u8 = 'U';
            var ni: c_int = @intCast(n);
            var info: c_int = 0;
            _ = dpotrf_(&uplo, &ni, a.ptr, &ni, &info);
            if (info > 0) return @intCast(info);
            if (info < 0) return 1;
            // Guard against NaN/+Inf inputs that LAPACK may propagate onto the diagonal with info == 0.
            for (0..n) |i| {
                const d = a[i * n + i];
                if (!(d > 0) or !std.math.isFinite(d)) return i + 1;
            }
            return 0;
        }
    }
    return choleskyLowerFallback(pool, a, n);
}

/// Portable blocked Cholesky with the panel rows and trailing update's column bands spread over `pool`:
/// every element takes the same operations in the same order, so the factor is bit-identical across thread counts.
pub fn choleskyLowerFallback(pool: ?*pool_mod.Pool, a: []f64, n: usize) usize {
    var k: usize = 0;
    while (k < n) : (k += chol_block) {
        const kb = @min(chol_block, n - k);
        for (0..kb) |j| {
            const jj = k + j;
            const d = a[jj * n + jj] - dotRows(a[jj * n + k ..], a[jj * n + k ..], j);
            if (!(std.math.isFinite(d) and d > 0)) return jj + 1;
            const root = @sqrt(d);
            a[jj * n + jj] = root;
            for (j + 1..kb) |i| {
                const ii = k + i;
                a[ii * n + jj] = (a[ii * n + jj] - dotRows(a[ii * n + k ..], a[jj * n + k ..], j)) / root;
            }
        }
        var step = CholStep{ .a = a, .n = n, .k = k, .kb = kb };
        const below = n - (k + kb);
        if (pool) |p| {
            p.run((below + panel_rows - 1) / panel_rows, &step, CholStep.panelRows);
            p.run((below + band_width - 1) / band_width, &step, CholStep.trailing);
        } else {
            for (0..(below + panel_rows - 1) / panel_rows) |t| step.panelRows(t);
            for (0..(below + band_width - 1) / band_width) |t| step.trailing(t);
        }
    }
    return 0;
}

const band_width = 64;
const panel_rows = 64;

const CholStep = struct {
    a: []f64,
    n: usize,
    k: usize,
    kb: usize,

    fn panelRows(self: *CholStep, t: usize) void {
        const a = self.a;
        const n = self.n;
        const k = self.k;
        const lo = k + self.kb + t * panel_rows;
        for (lo..@min(lo + panel_rows, n)) |i| {
            for (0..self.kb) |j| {
                const jj = k + j;
                a[i * n + jj] = (a[i * n + jj] - dotRows(a[i * n + k ..], a[jj * n + k ..], j)) / a[jj * n + jj];
            }
        }
    }

    fn trailing(self: *CholStep, t: usize) void {
        trailingBand(self.a, self.n, self.k, self.kb, self.k + self.kb + t * band_width);
    }
};

/// a[i][j] -= dotRows(a[i][k..k+kb], a[j][k..k+kb]) for j0 <= j < j0 + band, j <= i: one column band of the
/// trailing update, narrow enough that its panel rows stay in L1 across every row below it. Tiles of two rows by
/// four columns share their loads; each element keeps dotRows' own lanes, order and reduction.
fn trailingBand(a: []f64, n: usize, k: usize, kb: usize, j0: usize) void {
    const vec_len = kb - kb % 4;
    const j1 = @min(j0 + band_width, n);
    var i: usize = j0;
    while (i < n) : (i += 2) {
        const pair = i + 1 < n;
        const xi0 = a[i * n + k ..][0..kb];
        const xi1 = if (pair) a[(i + 1) * n + k ..][0..kb] else xi0;
        const end0 = @min(j1, i + 1);
        var j: usize = j0;
        while (j + 4 <= end0) : (j += 4) {
            var acc: [2][4]Lanes = @splat(@splat(@splat(0)));
            var m: usize = 0;
            while (m < vec_len) : (m += 4) {
                const x0: Lanes = xi0[m..][0..4].*;
                const x1: Lanes = xi1[m..][0..4].*;
                inline for (0..4) |c| {
                    const y: Lanes = a[(j + c) * n + k + m ..][0..4].*;
                    acc[0][c] = @mulAdd(Lanes, x0, y, acc[0][c]);
                    acc[1][c] = @mulAdd(Lanes, x1, y, acc[1][c]);
                }
            }
            inline for (0..4) |c| {
                var s0 = @reduce(.Add, acc[0][c]);
                var s1 = @reduce(.Add, acc[1][c]);
                const yj = a[(j + c) * n + k ..][0..kb];
                for (vec_len..kb) |t| {
                    s0 = @mulAdd(f64, xi0[t], yj[t], s0);
                    s1 = @mulAdd(f64, xi1[t], yj[t], s1);
                }
                a[i * n + j + c] -= s0;
                if (pair) a[(i + 1) * n + j + c] -= s1;
            }
        }
        for (j..end0) |jj| a[i * n + jj] -= dotRows(xi0, a[jj * n + k ..][0..kb], kb);
        if (pair) for (j..@min(j1, i + 2)) |jj| {
            a[(i + 1) * n + jj] -= dotRows(xi1, a[jj * n + k ..][0..kb], kb);
        };
    }
}

const BlockVec = @Vector(ldl_block, f32);

/// One row below a block column times the inverted diagonal block: sixteen output columns per vector, so each
/// `inv` row is one contiguous 64-byte load and every lane keeps the scalar `m` order and its two roundings.
fn blockRow(chol: []const f32, inv: *const [ldl_block * ldl_block]f32, n: usize, c0: usize, row: usize, out: []f32) void {
    var acc: BlockVec = @splat(0);
    for (0..ldl_block) |m| {
        const c: BlockVec = @splat(chol[row * n + c0 + m]);
        const iv: BlockVec = inv[m * ldl_block ..][0..ldl_block].*;
        acc += c * iv;
    }
    out[0..ldl_block].* = acc;
}

/// Inverts the lower-triangular `blk` (row-major, ldl_block square) in place; false when a diagonal is zero or not finite.
fn invertLowerBlock(blk: *[ldl_block * ldl_block]f64) bool {
    var inv: [ldl_block * ldl_block]f64 = @splat(0);
    for (0..ldl_block) |c| {
        const d = blk[c * ldl_block + c];
        if (d == 0 or !std.math.isFinite(d)) return false;
        inv[c * ldl_block + c] = 1.0 / d;
        for (c + 1..ldl_block) |r| {
            var sum: f64 = 0;
            for (c..r) |m| sum += blk[r * ldl_block + m] * inv[m * ldl_block + c];
            inv[r * ldl_block + c] = -sum / blk[r * ldl_block + r];
        }
    }
    blk.* = inv;
    return true;
}

/// Replaces dead (`== 0`) diagonal entries with the mean of live (`> 0`) diagonals (falling back to `1.0`
/// only if all diagonals are dead) and adds `sigma_reg * mean(diag)` in place, preserving exact Hessian scale
/// invariance. Returns the damped diagonal mean, or `0` when `n == 0`, any diagonal is non-finite, or the
/// repaired diagonal mean is not finite and positive (so callers reject immediately without wasted retries).
pub fn dampDiagonal(h: []f32, n: usize) f64 {
    if (n == 0) return 0;
    var live_sum: f64 = 0;
    var live_count: usize = 0;
    for (0..n) |i| {
        const d = h[i * n + i];
        if (!std.math.isFinite(d)) return 0;
        if (d > 0) {
            live_sum += d;
            live_count += 1;
        }
    }
    const dead_fill: f32 = if (live_count > 0) @floatCast(live_sum / @as(f64, @floatFromInt(live_count))) else 1.0;
    var diag_sum: f64 = 0;
    for (0..n) |i| {
        if (h[i * n + i] == 0) h[i * n + i] = dead_fill;
        diag_sum += h[i * n + i];
    }
    const diag_mean = diag_sum / @as(f64, @floatFromInt(n));
    if (!(std.math.isFinite(diag_mean) and diag_mean > 0)) return 0;
    const damp: f32 = @floatCast(@as(f64, sigma_reg) * diag_mean);
    for (0..n) |i| h[i * n + i] += damp;
    var damped_sum: f64 = 0;
    for (0..n) |i| damped_sum += h[i * n + i];
    const damped_mean = damped_sum / @as(f64, @floatFromInt(n));
    return if (std.math.isFinite(damped_mean) and damped_mean > 0) damped_mean else 0;
}

/// The diagonal added to a Hessian whose Cholesky pivot failed.
pub fn retryBump(damped_mean: f64) f32 {
    return @floatCast(2.0 * @as(f64, sigma_reg) * damped_mean);
}

/// Strictly block-lower factor L of the damped Hessian, H = (I + L) D (I + L)^T with 16x16 blocks:
/// the Cholesky factor with each block column divided by its diagonal block, diagonal blocks zeroed.
pub fn ldlFactor(allocator: std.mem.Allocator, h_inner: []const f32, n: usize) ![]f32 {
    return ldlFactorOn(null, allocator, h_inner, n);
}

pub fn ldlFactorOn(pool: ?*pool_mod.Pool, allocator: std.mem.Allocator, h_inner: []const f32, n: usize) ![]f32 {
    if (n == 0) return error.EmptyTensor;
    if (n % 16 != 0) return error.GeometryUnsupported;
    if (h_inner.len != try squareLen(n)) return error.ShapeMismatch;
    const h = try allocator.dupe(f32, h_inner);
    defer allocator.free(h);
    const damped_mean = dampDiagonal(h, n);
    return ldlFactorDampedOn(pool, allocator, h, n, damped_mean);
}

/// `ldlFactor` from a Hessian that `dampDiagonal` already treated; `h` takes the retry bumps.
pub fn ldlFactorDamped(allocator: std.mem.Allocator, h: []f32, n: usize, damped_mean: f64) ![]f32 {
    return ldlFactorDampedOn(null, allocator, h, n, damped_mean);
}

pub fn ldlFactorDampedOn(pool: ?*pool_mod.Pool, allocator: std.mem.Allocator, h: []f32, n: usize, damped_mean: f64) ![]f32 {
    if (n == 0) return error.EmptyTensor;
    if (n % ldl_block != 0) return error.GeometryUnsupported;
    if (h.len != try squareLen(n)) return error.ShapeMismatch;
    const chol64 = try allocator.alloc(f64, n * n);
    defer allocator.free(chol64);
    const l = try allocator.alloc(f32, h.len);
    errdefer allocator.free(l);
    try factorDampedInto(pool, l, chol64, h, n, damped_mean);
    return l;
}

/// Consume a full-precision rotation. Keep the rounded, damped Hessian in
/// the destination until Cholesky succeeds so retries can rebuild scratch.
pub fn ldlFactorInto(l: []f32, rotated: []f64, n: usize) !void {
    return ldlFactorIntoOn(null, l, rotated, n);
}

pub fn ldlFactorIntoOn(pool: ?*pool_mod.Pool, l: []f32, rotated: []f64, n: usize) !void {
    if (n == 0) return error.EmptyTensor;
    if (n % ldl_block != 0) return error.GeometryUnsupported;
    if (l.len != try squareLen(n) or rotated.len != l.len) return error.ShapeMismatch;
    narrowF64ToF32(l, rotated);
    try factorDampedInto(pool, l, rotated, l, n, dampDiagonal(l, n));
}

fn factorDampedInto(pool: ?*pool_mod.Pool, l: []f32, chol64: []f64, h: []f32, n: usize, damped_mean: f64) !void {
    var retries: usize = 0;
    while (true) {
        widenF32ToF64(chol64, h);
        if (choleskyLowerOn(pool, chol64, n) == 0) break;
        retries += 1;
        if (retries > max_cholesky_retries or !(std.math.isFinite(damped_mean) and damped_mean > 0)) return error.HessianNotPositiveDefinite;
        const bump = retryBump(damped_mean);
        for (0..n) |i| h[i * n + i] += bump;
    }
    for (0..n) |i| {
        const row_dst = l[i * n ..][0..n];
        const row_src = chol64[i * n ..][0..n];
        narrowF64ToF32(row_dst[0 .. i + 1], row_src[0 .. i + 1]);
        @memset(row_dst[i + 1 ..], 0);
    }
    try invertBlockColumns(pool, l, n);
}

fn invertBlockColumns(pool: ?*pool_mod.Pool, l: []f32, n: usize) !void {
    if (pool) |p| if (n >= 256) {
        const blocks = n / ldl_block;
        const BlkCtx = struct {
            l: []f32,
            n: usize,
            failed: std.atomic.Value(bool) = .init(false),

            fn run(self: *@This(), bi: usize) void {
                const c0 = bi * ldl_block;
                const nn = self.n;
                var blk: [ldl_block * ldl_block]f64 = undefined;
                var inv: [ldl_block * ldl_block]f32 = undefined;
                for (0..ldl_block) |i| for (0..ldl_block) |j| {
                    blk[i * ldl_block + j] = if (j <= i) self.l[(c0 + i) * nn + c0 + j] else 0;
                };
                if (!invertLowerBlock(&blk)) {
                    self.failed.store(true, .release);
                    return;
                }
                for (0..ldl_block) |i| for (0..ldl_block) |j| {
                    inv[i * ldl_block + j] = if (j <= i) @floatCast(blk[i * ldl_block + j]) else 0;
                };
                for (c0 + ldl_block..nn) |r| blockRow(self.l, &inv, nn, c0, r, self.l[r * nn + c0 ..][0..ldl_block]);
                for (0..ldl_block) |i| @memset(self.l[(c0 + i) * nn + c0 ..][0..ldl_block], 0);
            }
        };
        var ctx = BlkCtx{ .l = l, .n = n };
        p.run(blocks, &ctx, BlkCtx.run);
        if (ctx.failed.load(.acquire)) return error.HessianNotPositiveDefinite;
        return;
    };

    var blk: [ldl_block * ldl_block]f64 = undefined;
    var inv: [ldl_block * ldl_block]f32 = undefined;
    var c0: usize = 0;
    while (c0 < n) : (c0 += ldl_block) {
        for (0..ldl_block) |i| for (0..ldl_block) |j| {
            blk[i * ldl_block + j] = if (j <= i) l[(c0 + i) * n + c0 + j] else 0;
        };
        if (!invertLowerBlock(&blk)) return error.HessianNotPositiveDefinite;
        for (0..ldl_block) |i| for (0..ldl_block) |j| {
            inv[i * ldl_block + j] = if (j <= i) @floatCast(blk[i * ldl_block + j]) else 0;
        };
        // Rows above the block's lower edge stay zero: chol is zero there and the diagonal block is cleared.
        for (c0 + ldl_block..n) |r| blockRow(l, &inv, n, c0, r, l[r * n + c0 ..][0..ldl_block]);
        for (0..ldl_block) |i| @memset(l[(c0 + i) * n + c0 ..][0..ldl_block], 0);
    }
}

pub fn gScaleBracket(codebook: format.Codebook) [2]f32 {
    _ = codebook;
    return .{ 0.5, 1.5 };
}

fn gScaleSteps(low: f64, high: f64, resphi: f64) usize {
    var width = high - low;
    var steps: usize = 0;
    while (width > g_scale_tol and steps < g_scale_max_evals - 2) {
        width *= 1.0 - resphi;
        steps += 1;
    }
    return steps;
}

const GlobalScaleWorker = struct {
    enc: *encode.Encoder,
    tiles: []const [encode.tile_len]f32,
    scratch: []u16,
    out_sse: []f64,
    g: f32,
    err: ?anyerror = null,

    fn run(self: *@This()) void {
        for (self.tiles, 0..) |tile, j| {
            var scaled: [encode.tile_len]f32 = undefined;
            var recon: [encode.tile_len]f32 = undefined;
            for (&scaled, tile) |*o, v| o.* = v * self.g;
            _ = self.enc.encodeTile(&scaled, self.scratch, &recon) catch |e| {
                self.err = e;
                return;
            };
            var t_sse: f64 = 0;
            for (recon, tile) |r, v| {
                const d = r / self.g - v;
                t_sse += @as(f64, d * d);
            }
            self.out_sse[j] = t_sse;
        }
    }
};

/// One global scale for a tensor: golden section over the codebook's bracket, scoring the squared
/// error of a wrapped diagonal of sample tiles searched at inner * g and read back at 1/g.
pub fn globalScale(allocator: std.mem.Allocator, enc: *encode.Encoder, codebook: format.Codebook, inner: []const f32, rows: usize, cols: usize) !f32 {
    try admitGeometry(rows, cols);
    if (inner.len != rows * cols) return error.ShapeMismatch;
    if (enc.rate.n % 2 != 0 or enc.rate.n < format.Rate.min_n or enc.rate.n > format.Rate.max_n) return error.RateUnsupported;
    if (enc.w < 12 or (enc.w > 16 and !encode.pairSearchable(enc.dec, enc.rate))) return error.WindowUnsupported;
    const tk = rows / 16;
    const tn = cols / 16;
    const pair_count = @max(tk, tn) * g_scale_width;
    const stride = @max(1, pair_count / g_scale_tiles);
    var tiles: std.ArrayList([encode.tile_len]f32) = .empty;
    defer tiles.deinit(allocator);
    var p: usize = 0;
    while (p < pair_count and tiles.items.len < g_scale_tiles) : (p += stride) {
        const i = p / g_scale_width;
        const wv = p % g_scale_width;
        const r0 = (i % tk) * 16;
        const c0 = ((i + wv) % tn) * 16;
        var tile: [encode.tile_len]f32 = undefined;
        for (0..16) |r| @memcpy(tile[r * 16 ..][0..16], inner[(r0 + r) * cols + c0 ..][0..16]);
        try tiles.append(allocator, tile);
    }
    if (tiles.items.len == 0) return error.EmptyTensor;
    const n_workers: usize = @min(pool_mod.cpuCount(), 8, tiles.items.len);
    var extra_encs: [7]encode.Encoder = undefined;
    var extra_made: usize = 0;
    defer for (extra_encs[0..extra_made]) |*e| e.deinit();
    for (1..n_workers) |wi| {
        extra_encs[wi - 1] = try encode.Encoder.initPinned(allocator, enc.rate, enc.dec, enc.pin_pass);
        extra_made += 1;
    }
    const all_scratch = try allocator.alloc(u16, n_workers * enc.rate.n);
    defer allocator.free(all_scratch);
    const per_tile_sse = try allocator.alloc(f64, tiles.items.len);
    defer allocator.free(per_tile_sse);
    var enc_ptrs: [8]*encode.Encoder = undefined;
    enc_ptrs[0] = enc;
    for (1..n_workers) |wi| enc_ptrs[wi] = &extra_encs[wi - 1];

    const score_ctx = struct {
        enc_ptrs: []const *encode.Encoder,
        tiles: []const [encode.tile_len]f32,
        all_scratch: []u16,
        per_tile_sse: []f64,
        n_workers: usize,
        rate_n: usize,

        fn at(self: @This(), g: f32) !f64 {
            const n = self.tiles.len;
            var ctxs: [8]GlobalScaleWorker = undefined;
            var threads: [8]std.Thread = undefined;
            var spawned: usize = 0;
            for (0..self.n_workers) |wi| {
                const lo = wi * n / self.n_workers;
                const hi = (wi + 1) * n / self.n_workers;
                ctxs[wi] = .{
                    .enc = self.enc_ptrs[wi],
                    .tiles = self.tiles[lo..hi],
                    .scratch = self.all_scratch[wi * self.rate_n ..][0..self.rate_n],
                    .out_sse = self.per_tile_sse[lo..hi],
                    .g = g,
                };
            }
            for (1..self.n_workers) |wi| {
                threads[spawned] = std.Thread.spawn(.{}, GlobalScaleWorker.run, .{&ctxs[wi]}) catch {
                    GlobalScaleWorker.run(&ctxs[wi]);
                    continue;
                };
                spawned += 1;
            }
            GlobalScaleWorker.run(&ctxs[0]);
            for (threads[0..spawned]) |t| t.join();
            for (ctxs[0..self.n_workers]) |c| {
                if (c.err) |e| return e;
            }
            var sse: f64 = 0;
            for (self.per_tile_sse) |v| sse += v;
            return sse / @as(f64, @floatFromInt(self.tiles.len * encode.tile_len));
        }
    }{ .enc_ptrs = &enc_ptrs, .tiles = tiles.items, .all_scratch = all_scratch, .per_tile_sse = per_tile_sse, .n_workers = n_workers, .rate_n = enc.rate.n };

    const resphi64: f64 = 2.0 - (1.0 + @sqrt(5.0)) / 2.0;
    const resphi: f32 = @floatCast(resphi64);
    const bracket = gScaleBracket(codebook);
    var a: f32 = bracket[0];
    var b: f32 = bracket[1];
    var x1 = a + resphi * (b - a);
    var x2 = b - resphi * (b - a);
    var f1 = try score_ctx.at(x1);
    var f2 = try score_ctx.at(x2);
    for (0..gScaleSteps(bracket[0], bracket[1], resphi64)) |_| {
        const left = f1 < f2;
        const a_n = if (left) a else x1;
        const b_n = if (left) x2 else b;
        const probe = if (left) a_n + resphi * (b_n - a_n) else b_n - resphi * (b_n - a_n);
        const fp = try score_ctx.at(probe);
        a = a_n;
        b = b_n;
        if (left) {
            x2 = x1;
            f2 = f1;
            x1 = probe;
            f1 = fp;
        } else {
            x1 = x2;
            f1 = f2;
            x2 = probe;
            f2 = fp;
        }
    }
    return (a + b) / 2.0;
}

/// `dst += lv * err` over a whole row with one fused multiply-add per lane, exactly the scalar loop's
/// `@mulAdd(f32, lv, e, dst)`.
inline fn fmaRow(dst: []f32, err: []const f32, lv: f32) void {
    const lvv: HadVec = @splat(lv);
    var c: usize = 0;
    while (c + had_lanes <= dst.len) : (c += had_lanes) {
        const e: HadVec = err[c..][0..had_lanes].*;
        dst[c..][0..had_lanes].* = @mulAdd(HadVec, lvv, e, @as(HadVec, dst[c..][0..had_lanes].*));
    }
    while (c < dst.len) : (c += 1) dst[c] = @mulAdd(f32, lv, err[c], dst[c]);
}

inline fn subRow(dst: []f32, a: []const f32, b: []const f32) void {
    var c: usize = 0;
    while (c + had_lanes <= dst.len) : (c += had_lanes) {
        dst[c..][0..had_lanes].* = @as(HadVec, a[c..][0..had_lanes].*) - @as(HadVec, b[c..][0..had_lanes].*);
    }
    while (c < dst.len) : (c += 1) dst[c] = a[c] - b[c];
}

inline fn addRowInPlace(dst: []f32, src: []const f32) void {
    var c: usize = 0;
    while (c + had_lanes <= dst.len) : (c += had_lanes) {
        dst[c..][0..had_lanes].* = @as(HadVec, src[c..][0..had_lanes].*) + @as(HadVec, dst[c..][0..had_lanes].*);
    }
    while (c < dst.len) : (c += 1) dst[c] = src[c] + dst[c];
}

const LdlqWorker = struct {
    enc: *encode.Encoder,
    inner: []const f32,
    l: []const f32,
    rows: usize,
    cols: usize,
    out_tiles: usize,
    tn_lo: usize,
    tn_hi: usize,
    packed_out: []u16,
    rec: []f32,
    prod: []f32,
    comp: []f32,
    err_row: []f32,
    err: ?anyerror = null,

    fn run(self: *@This()) void {
        std.debug.assert(self.rows % ldlq_feedback_rows == 0);
        std.debug.assert(self.cols % ldl_block == 0);
        const n = self.enc.rate.n;
        const col_lo = self.tn_lo * 16;
        const col_hi = self.tn_hi * 16;
        const wcols = col_hi - col_lo;
        const comp = self.comp[0 .. 16 * wcols];
        const err_row = self.err_row[0..wcols];

        var j = self.rows;
        while (j > 0) {
            const i = j -| ldlq_buffer_rows;
            const chunk = j - i;
            var bj = chunk;
            while (bj > 0) : (bj -= ldlq_feedback_rows) {
                const bi = bj - ldlq_feedback_rows;
                for (0..ldlq_feedback_rows) |r| @memcpy(comp[r * wcols ..][0..wcols], self.prod[(i + bi + r) * self.cols + col_lo ..][0..wcols]);
                for (bj..chunk) |m| {
                    subRow(err_row, self.inner[(i + m) * self.cols + col_lo ..][0..wcols], self.rec[(i + m) * self.cols + col_lo ..][0..wcols]);
                    for (0..ldlq_feedback_rows) |r| fmaRow(comp[r * wcols ..][0..wcols], err_row, self.l[(i + m) * self.rows + i + bi + r]);
                }
                for (0..ldlq_feedback_rows) |r| addRowInPlace(comp[r * wcols ..][0..wcols], self.inner[(i + bi + r) * self.cols + col_lo ..][0..wcols]);
                const tk = (i + bi) / 16;
                for (self.tn_lo..self.tn_hi) |tn| {
                    var tile: [encode.tile_len]f32 = undefined;
                    for (0..16) |r| @memcpy(tile[r * 16 ..][0..16], comp[r * wcols + (tn - self.tn_lo) * 16 ..][0..16]);
                    var tile_rec: [encode.tile_len]f32 = undefined;
                    _ = self.enc.encodeTile(&tile, self.packed_out[(tk * self.out_tiles + tn) * n ..][0..n], &tile_rec) catch |e| {
                        self.err = e;
                        return;
                    };
                    for (0..16) |r| @memcpy(self.rec[(i + bi + r) * self.cols + tn * 16 ..][0..16], tile_rec[r * 16 ..][0..16]);
                }
            }
            if (i > 0) {
                for (0..chunk) |m| {
                    subRow(err_row, self.inner[(i + m) * self.cols + col_lo ..][0..wcols], self.rec[(i + m) * self.cols + col_lo ..][0..wcols]);
                    for (0..i) |r| fmaRow(self.prod[r * self.cols + col_lo ..][0..wcols], err_row, self.l[(i + m) * self.rows + r]);
                }
            }
            j = i;
        }
    }
};

/// Reverse LDLQ: 16-row groups from the bottom, each searched after the error of the rows below
/// it is fed back through `l`. Fills `packed_out` in loader order and, if asked, `recon` with the
/// values the decoder will produce.
pub fn ldlq(allocator: std.mem.Allocator, enc: *encode.Encoder, inner: []const f32, l: []const f32, rows: usize, cols: usize, packed_out: []u16, recon: ?[]f32) !void {
    if (rows == 0 or cols == 0) return error.EmptyTensor;
    if (rows % ldl_block != 0 or cols % ldl_block != 0) return error.GeometryUnsupported;
    const out_tiles = cols / ldl_block;
    const expected_packed = (rows / ldl_block) * out_tiles * enc.rate.n;
    if (inner.len != rows * cols or l.len != rows * rows or packed_out.len != expected_packed) return error.ShapeMismatch;
    if (recon) |out| if (out.len != rows * cols) return error.ShapeMismatch;
    const rec = try allocator.alloc(f32, rows * cols);
    defer allocator.free(rec);
    @memset(rec, 0);
    const prod = try allocator.alloc(f32, rows * cols);
    defer allocator.free(prod);
    @memset(prod, 0);
    const comp = try allocator.alloc(f32, 16 * cols);
    defer allocator.free(comp);
    const err_row = try allocator.alloc(f32, cols);
    defer allocator.free(err_row);

    const n_workers: usize = @min(pool_mod.cpuCount(), 8, out_tiles);

    var extra_encs: [7]encode.Encoder = undefined;
    var extra_made: usize = 0;
    defer for (extra_encs[0..extra_made]) |*e| e.deinit();
    for (1..n_workers) |_| {
        extra_encs[extra_made] = try encode.Encoder.initPinned(allocator, enc.rate, enc.dec, enc.pin_pass);
        extra_made += 1;
    }

    var ctxs: [8]LdlqWorker = undefined;
    for (0..n_workers) |wi| {
        const tn_lo = wi * out_tiles / n_workers;
        const tn_hi = (wi + 1) * out_tiles / n_workers;
        const col_lo = tn_lo * 16;
        const col_hi = tn_hi * 16;
        ctxs[wi] = .{
            .enc = if (wi == 0) enc else &extra_encs[wi - 1],
            .inner = inner,
            .l = l,
            .rows = rows,
            .cols = cols,
            .out_tiles = out_tiles,
            .tn_lo = tn_lo,
            .tn_hi = tn_hi,
            .packed_out = packed_out,
            .rec = rec,
            .prod = prod,
            .comp = comp[16 * col_lo .. 16 * col_hi],
            .err_row = err_row[col_lo..col_hi],
        };
    }

    var threads: [7]std.Thread = undefined;
    var spawned: usize = 0;
    for (1..n_workers) |wi| {
        threads[spawned] = std.Thread.spawn(.{}, LdlqWorker.run, .{&ctxs[wi]}) catch {
            LdlqWorker.run(&ctxs[wi]);
            continue;
        };
        spawned += 1;
    }
    LdlqWorker.run(&ctxs[0]);
    for (threads[0..spawned]) |t| t.join();
    for (ctxs[0..n_workers]) |c| if (c.err) |e| return e;
    if (recon) |out| @memcpy(out, rec);
}

pub const Quantized = struct {
    packed_out: []u16,
    suh: []u16,
    svh: []u16,
    g: f32,

    pub fn deinit(self: *Quantized, allocator: std.mem.Allocator) void {
        allocator.free(self.packed_out);
        allocator.free(self.suh);
        allocator.free(self.svh);
    }
};

/// {-1, +1} vector for one tensor. The stream is splitmix64, seeded by mixing `seed` with every
/// byte of `name` (each byte is xored in and the state is mixed). Element i is -1 when bit 0 of
/// the i-th output is set, else +1. The same (seed, name, len) is byte-identical. The name must
/// include the expert index: two experts passed the same name share one sign vector. `quantizeNamed`
/// takes the first `in` values as `sign_in` and the next `out` as `sign_out`.
pub fn signs(allocator: std.mem.Allocator, seed: u64, name: []const u8, len: usize) ![]f32 {
    var state = seed;
    for (name) |b| state = splitmix(state ^ b);
    state = splitmix(state);
    const out = try allocator.alloc(f32, len);
    for (out) |*v| {
        state = splitmix(state);
        v.* = if (state & 1 == 0) 1 else -1;
    }
    return out;
}

fn splitmix(x: u64) u64 {
    var z = x +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

/// `quantizeTensor` with the sign vectors of `(seed, name)`.
pub fn quantizeNamed(allocator: std.mem.Allocator, w: []const f32, h: []const f32, in: usize, out: usize, seed: u64, name: []const u8, rate: format.Rate, dec: format.Decode, mode: OutScales) !Quantized {
    try admitGeometry(in, out);
    if (w.len != in * out or h.len != in * in) return error.ShapeMismatch;
    try admitRate(rate, dec);
    const both = try signs(allocator, seed, name, in + out);
    defer allocator.free(both);
    return quantizeTensor(allocator, w, h, in, out, both[0..in], both[in..], rate, dec, mode);
}

/// A public weight [in, out] and its input Hessian [in, in] to the three tensors of a pack:
/// `packed_out` [in/16, out/16, rate.n] u16, `suh` [in] and `svh` [out] as F16 bits.
pub fn quantizeTensor(allocator: std.mem.Allocator, w: []const f32, h: []const f32, in: usize, out: usize, sign_in: []const f32, sign_out: []const f32, rate: format.Rate, dec: format.Decode, mode: OutScales) !Quantized {
    try admitGeometry(in, out);
    if (w.len != in * out or h.len != in * in or sign_in.len != in or sign_out.len != out) return error.ShapeMismatch;
    try admitRate(rate, dec);
    var enc = try encode.Encoder.init(allocator, rate, dec);
    defer enc.deinit();
    const hdiag = try allocator.alloc(f32, in);
    defer allocator.free(hdiag);
    for (hdiag, 0..) |*d, i| d.* = h[i * in + i];
    var reg = try regularize(allocator, w, in, out, sign_in, sign_out, mode, hdiag);
    defer reg.deinit(allocator);
    const rotated = try rotatedHessian(allocator, h, reg.suh);
    defer allocator.free(rotated);
    const l = try ldlFactor(allocator, rotated, in);
    defer allocator.free(l);
    const g = try globalScale(allocator, &enc, dec.codebook, reg.inner, in, out);
    scaleInto(reg.inner, reg.inner, g);
    const packed_out = try allocator.alloc(u16, in / 16 * (out / 16) * rate.n);
    errdefer allocator.free(packed_out);
    try ldlq(allocator, &enc, reg.inner, l, in, out, packed_out, null);
    const suh = try allocator.alloc(u16, in);
    errdefer allocator.free(suh);
    for (suh, reg.suh) |*o, v| o.* = format.f32ToF16Bits(v / g);
    const svh = try allocator.alloc(u16, out);
    for (svh, reg.svh) |*o, v| o.* = format.f32ToF16Bits(v);
    return .{ .packed_out = packed_out, .suh = suh, .svh = svh, .g = g };
}

const Fixture = struct {
    file: st.File,
    allocator: std.mem.Allocator,

    fn load(allocator: std.mem.Allocator) !Fixture {
        return .{ .file = try st.parse(allocator, st.tensor), .allocator = allocator };
    }

    fn deinit(self: *Fixture) void {
        self.file.deinit(self.allocator);
    }

    fn get(self: *const Fixture, comptime T: type, comptime fmt: []const u8, args: anytype) ![]const T {
        var key: [96]u8 = undefined;
        const view = self.file.tensors.get(try std.fmt.bufPrint(&key, fmt, args)) orelse return error.FixtureTensorMissing;
        return st.slice(T, view);
    }

    fn f32Of(self: *const Fixture, comptime T: type, comptime fmt: []const u8, args: anytype, rows: usize) ![]f32 {
        const raw = try self.get(T, fmt, args);
        const out = try self.allocator.alloc(f32, rows);
        for (out, raw[0..rows]) |*o, v| o.* = if (T == f16) @floatCast(v) else v;
        return out;
    }
};

const fx_in = 256;
const fx_out = 128;

fn modeKey(mode: OutScales) []const u8 {
    return @tagName(mode);
}

fn expectCloseRel(want: []const f32, got: []const f32, rel: f32, floor: f32) !void {
    try std.testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |a, b, i| {
        if (@abs(a - b) > rel * @abs(a) + floor) {
            std.debug.print("index {d}: want {d} got {d}\n", .{ i, a, b });
            return error.TestExpectedApproxEqual;
        }
    }
}

test "quantize: regularize reproduces the reference scales and inner matrix" {
    const t = std.testing;
    var fx = try Fixture.load(t.allocator);
    defer fx.deinit();
    const w = try fx.f32Of(f16, "W", .{}, fx_in * fx_out);
    defer t.allocator.free(w);
    const h = try fx.f32Of(f16, "H", .{}, fx_in * fx_in);
    defer t.allocator.free(h);
    const sign_out = try fx.get(f32, "sign_out", .{});
    const Case = struct { rows: usize, mode: OutScales };
    for ([_]Case{ .{ .rows = 256, .mode = .always }, .{ .rows = 256, .mode = .never }, .{ .rows = 256, .mode = .auto }, .{ .rows = 128, .mode = .auto }, .{ .rows = 128, .mode = .always } }) |c| {
        const sign_in = if (c.rows == 256) try fx.get(f32, "sign_in_r256", .{}) else try fx.get(f32, "sign_in_r128", .{});
        var hdiag: [fx_in]f32 = undefined;
        for (0..c.rows) |i| hdiag[i] = h[i * fx_in + i];
        var reg = try regularize(t.allocator, w[0 .. c.rows * fx_out], c.rows, fx_out, sign_in, sign_out, c.mode, hdiag[0..c.rows]);
        defer reg.deinit(t.allocator);
        try expectCloseRel(try fx.get(f32, "reg_r{d}_{s}.suh", .{ c.rows, modeKey(c.mode) }), reg.suh, 2e-6, 1e-9);
        try expectCloseRel(try fx.get(f32, "reg_r{d}_{s}.svh", .{ c.rows, modeKey(c.mode) }), reg.svh, 2e-6, 1e-9);
        if (c.rows == 256 and c.mode == .always) {
            const want = try fx.get(f16, "reg_r256_always.inner", .{});
            for (want, reg.inner, 0..) |a, b, i| {
                const aw: f32 = @floatCast(a);
                if (@abs(aw - b) > 1.5e-3 * @abs(aw) + 1e-5) {
                    std.debug.print("inner {d}: want {d} got {d}\n", .{ i, aw, b });
                    return error.TestExpectedApproxEqual;
                }
            }
        }
    }
}

test "quantize: the decoder's transform chain turns the regularized inner matrix back into the weight" {
    const t = std.testing;
    var fx = try Fixture.load(t.allocator);
    defer fx.deinit();
    const w = try fx.f32Of(f16, "W", .{}, fx_in * fx_out);
    defer t.allocator.free(w);
    var reg = try regularize(t.allocator, w, fx_in, fx_out, try fx.get(f32, "sign_in_r256", .{}), try fx.get(f32, "sign_out", .{}), .always, null);
    defer reg.deinit(t.allocator);
    const pub_w = try t.allocator.dupe(f32, reg.inner);
    defer t.allocator.free(pub_w);
    var vec: [had_dim]f32 = undefined;
    for (0..fx_in / had_dim) |b| for (0..fx_out) |c| {
        for (0..had_dim) |r| vec[r] = pub_w[(b * had_dim + r) * fx_out + c];
        format.hadamard128(&vec);
        for (0..had_dim) |r| pub_w[(b * had_dim + r) * fx_out + c] = vec[r];
    };
    for (0..fx_in) |r| for (pub_w[r * fx_out ..][0..fx_out]) |*v| {
        v.* *= reg.suh[r];
    };
    for (0..fx_in) |r| for (0..fx_out / had_dim) |b| {
        @memcpy(&vec, pub_w[r * fx_out + b * had_dim ..][0..had_dim]);
        format.hadamard128(&vec);
        @memcpy(pub_w[r * fx_out + b * had_dim ..][0..had_dim], &vec);
    };
    for (0..fx_in) |r| for (0..fx_out) |c| {
        pub_w[r * fx_out + c] *= reg.svh[c];
    };
    try expectCloseRel(w, pub_w, 1e-3, 1e-6);
}

test "quantize: the block LDL factor of a damped rotated Hessian carries H10 = L10 * H00" {
    const t = std.testing;
    const n = 32;
    var prng = std.Random.DefaultPrng.init(5);
    const r = prng.random();
    var a: [n * n]f32 = undefined;
    for (&a) |*v| v.* = r.floatNorm(f32);
    var h: [n * n]f32 = undefined;
    for (0..n) |i| for (0..n) |j| {
        var s: f32 = 0;
        for (0..n) |m| s += a[i * n + m] * a[j * n + m];
        h[i * n + j] = s / n;
    };
    const l = try ldlFactor(t.allocator, &h, n);
    defer t.allocator.free(l);
    var mean: f32 = 0;
    for (0..n) |i| mean += h[i * n + i];
    mean /= n;
    for (0..n) |i| for (0..n) |j| {
        if (i / 16 == j / 16 or j > i) try t.expectEqual(@as(f32, 0), l[i * n + j]);
    };
    for (16..n) |i| for (0..16) |j| {
        var s: f32 = 0;
        for (0..16) |m| {
            const h00 = h[m * n + j] + if (m == j) sigma_reg * mean else 0;
            s += l[i * n + m] * h00;
        }
        try t.expectApproxEqAbs(h[i * n + j], s, 2e-4);
    };
}

test "quantize: the whole tensor quantizes cleanly with SPEC1 and places its global scale in its bracket" {
    const t = std.testing;
    var fx = try Fixture.load(t.allocator);
    defer fx.deinit();
    const w = try fx.f32Of(f16, "W", .{}, fx_in * fx_out);
    defer t.allocator.free(w);
    const h = try fx.f32Of(f16, "H", .{}, fx_in * fx_in);
    defer t.allocator.free(h);
    const sign_in = try fx.get(f32, "sign_in_r256", .{});
    const sign_out = try fx.get(f32, "sign_out", .{});
    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = @import("sushi_exl3").codebook_tables.indexOf("spec1-w15") };
    const rate = format.Rate{ .n = 32 };
    var q = try quantizeTensor(t.allocator, w, h, fx_in, fx_out, sign_in, sign_out, rate, dec, .auto);
    defer q.deinit(t.allocator);
    const bracket = gScaleBracket(dec.codebook);
    try t.expect(q.g > bracket[0] and q.g < bracket[1]);
    try t.expectEqual((fx_in / 16) * (fx_out / 16) * rate.n, q.packed_out.len);
    const decoded = try t.allocator.alloc(u16, fx_in * fx_out);
    defer t.allocator.free(decoded);
    try format.reconstructPublic(t.allocator, q.packed_out, q.suh, q.svh, fx_in, fx_out, rate, dec, decoded);
    var num: f64 = 0;
    var den: f64 = 0;
    for (w, decoded) |wv, bits| {
        const d = @as(f64, format.f16BitsToF32(bits)) - wv;
        num += d * d;
        den += @as(f64, wv) * wv;
    }
    try t.expect(@sqrt(num / den) < 0.6);
}

test "quantize: sign vectors are a pure function of seed and tensor name" {
    const t = std.testing;
    const a = try signs(t.allocator, 7, "language_model.model.layers.0.mlp.switch_mlp.gate_proj", 128);
    defer t.allocator.free(a);
    const b = try signs(t.allocator, 7, "language_model.model.layers.0.mlp.switch_mlp.gate_proj", 128);
    defer t.allocator.free(b);
    const other = try signs(t.allocator, 7, "language_model.model.layers.0.mlp.switch_mlp.up_proj", 128);
    defer t.allocator.free(other);
    const reseeded = try signs(t.allocator, 8, "language_model.model.layers.0.mlp.switch_mlp.gate_proj", 128);
    defer t.allocator.free(reseeded);
    try t.expectEqualSlices(f32, a, b);
    try t.expect(a.len == 128);
    for (a) |v| try t.expect(v == 1 or v == -1);
    try t.expect(!std.mem.eql(f32, a, other));
    try t.expect(!std.mem.eql(f32, a, reseeded));
}

test "quantize: in, out, rate, window and slice length are refused before any buffer is walked" {
    const t = std.testing;
    const spec1_tid = @import("sushi_exl3").codebook_tables.indexOf("spec1-w15");
    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = spec1_tid };
    const w = try t.allocator.alloc(f32, 128 * 128);
    defer t.allocator.free(w);
    const wide = try t.allocator.alloc(f32, 192 * 128);
    defer t.allocator.free(wide);
    const h192 = try t.allocator.alloc(f32, 192 * 192);
    defer t.allocator.free(h192);
    const h128 = try t.allocator.alloc(f32, 128 * 128);
    defer t.allocator.free(h128);
    const si = try t.allocator.alloc(f32, 192);
    defer t.allocator.free(si);
    const so = try t.allocator.alloc(f32, 128);
    defer t.allocator.free(so);
    @memset(si, 1);
    @memset(so, 1);
    try expectError(error.GeometryUnsupported, quantizeTensor(t.allocator, wide, h192, 192, 128, si, so, .{ .n = 32 }, dec, .never));
    try expectError(error.EmptyTensor, quantizeTensor(t.allocator, w[0..0], h128[0..0], 0, 0, si[0..0], so[0..0], .{ .n = 32 }, dec, .never));
    try expectError(error.ShapeMismatch, quantizeTensor(t.allocator, w[0..10], h128, 128, 128, si[0..128], so, .{ .n = 32 }, dec, .never));
    try expectError(error.RateUnsupported, quantizeTensor(t.allocator, w, h128, 128, 128, si[0..128], so, .{ .n = 15 }, dec, .never));
    try expectError(error.RateUnsupported, quantizeTensor(t.allocator, w, h128, 128, 128, si[0..128], so, .{ .n = 130 }, dec, .never));
    try expectError(error.WindowUnsupported, quantizeTensor(t.allocator, w, h128, 128, 128, si[0..128], so, .{ .n = 32 }, .{ .codebook = .spec1, .window = .w11, .table = spec1_tid }, .never));
    try expectError(error.WindowUnsupported, quantizeNamed(t.allocator, w, h128, 128, 128, 1, "gate", .{ .n = 32 }, .{ .codebook = .spec1, .window = .w8, .table = spec1_tid }, .never));
    try expectError(error.CodebookUnsupported, quantizeTensor(t.allocator, w, h128, 128, 128, si[0..128], so, .{ .n = 32 }, .{ .codebook = .mcg, .window = .w15 }, .never));
    try expectError(error.CodebookUnsupported, quantizeTensor(t.allocator, w, h128, 128, 128, si[0..128], so, .{ .n = 32 }, .{ .codebook = .mul1, .window = .w15 }, .never));
    try expectError(error.GeometryUnsupported, ldlFactor(t.allocator, h128[0 .. 20 * 20], 20));
    var enc = try encode.Encoder.init(t.allocator, .{ .n = 32 }, dec);
    defer enc.deinit();
    try expectError(error.GeometryUnsupported, globalScale(t.allocator, &enc, .spec1, wide, 192, 128));
    try expectError(error.ShapeMismatch, globalScale(t.allocator, &enc, .spec1, w[0..10], 128, 128));
    try expectError(error.EmptyTensor, globalScale(t.allocator, &enc, .spec1, w[0..0], 0, 0));
}

test "quantize: the lower Cholesky factor reproduces a symmetric positive definite matrix and names a failing pivot" {
    const t = std.testing;
    const n = 200;
    var prng = std.Random.DefaultPrng.init(31);
    const r = prng.random();
    const x = try t.allocator.alloc(f64, n * 96);
    defer t.allocator.free(x);
    for (x) |*v| v.* = r.floatNorm(f64);
    const a = try t.allocator.alloc(f64, n * n);
    defer t.allocator.free(a);
    for (0..n) |i| for (0..n) |j| {
        var s: f64 = if (i == j) 0.5 else 0;
        for (0..96) |m| s += x[i * 96 + m] * x[j * 96 + m];
        a[i * n + j] = s;
    };
    const l = try t.allocator.dupe(f64, a);
    defer t.allocator.free(l);
    try t.expectEqual(@as(usize, 0), choleskyLower(l, n));
    for (0..n) |i| for (0..n) |j| {
        var s: f64 = 0;
        for (0..@min(i, j) + 1) |m| s += l[i * n + m] * l[j * n + m];
        try t.expectApproxEqAbs(a[i * n + j], s, 1e-9);
    };

    const bad = try t.allocator.dupe(f64, a);
    defer t.allocator.free(bad);
    bad[70 * n + 70] = -1;
    try t.expectEqual(@as(usize, 71), choleskyLower(bad, n));
    bad[70 * n + 70] = std.math.nan(f64);
    try t.expect(choleskyLower(bad, n) != 0);
}

test "quantize: the tiled trailing update equals the element-at-a-time Cholesky bit for bit" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(33);
    const r = prng.random();
    for ([_]usize{ 130, 256, 331 }) |n| {
        const x = try t.allocator.alloc(f64, n * 40);
        defer t.allocator.free(x);
        for (x) |*v| v.* = r.floatNorm(f64);
        const a = try t.allocator.alloc(f64, n * n);
        defer t.allocator.free(a);
        for (0..n) |i| for (0..n) |j| {
            var s: f64 = if (i == j) 0.3 else 0;
            for (0..40) |m| s += x[i * 40 + m] * x[j * 40 + m];
            a[i * n + j] = s;
        };
        const want = try t.allocator.dupe(f64, a);
        defer t.allocator.free(want);
        var k: usize = 0;
        while (k < n) : (k += chol_block) {
            const kb = @min(chol_block, n - k);
            for (0..kb) |j| {
                const jj = k + j;
                const d = want[jj * n + jj] - dotRows(want[jj * n + k ..], want[jj * n + k ..], j);
                const root = @sqrt(d);
                want[jj * n + jj] = root;
                for (j + 1..kb) |i| want[(k + i) * n + jj] = (want[(k + i) * n + jj] - dotRows(want[(k + i) * n + k ..], want[jj * n + k ..], j)) / root;
            }
            for (k + kb..n) |i| for (0..kb) |j| {
                want[i * n + k + j] = (want[i * n + k + j] - dotRows(want[i * n + k ..], want[(k + j) * n + k ..], j)) / want[(k + j) * n + k + j];
            };
            for (k + kb..n) |i| for (k + kb..i + 1) |j| {
                want[i * n + j] -= dotRows(want[i * n + k ..][0..kb], want[j * n + k ..][0..kb], kb);
            };
        }
        try t.expectEqual(@as(usize, 0), choleskyLowerFallback(null, a, n));
        for (want, a) |w, g| try t.expectEqual(@as(u64, @bitCast(w)), @as(u64, @bitCast(g)));
    }
}

test "quantize: Accelerate dpotrf_ choleskyLower matches fallback, ignores input upper triangle, and rejects non-PD/NaN/Inf" {
    const t = std.testing;
    // Edge sizes n = 0 and n = 1.
    var empty: [0]f64 = .{};
    try t.expectEqual(@as(usize, 0), choleskyLower(&empty, 0));
    var one = [_]f64{9.0};
    try t.expectEqual(@as(usize, 0), choleskyLower(&one, 1));
    try t.expectEqual(@as(f64, 3.0), one[0]);
    var one_bad = [_]f64{0.0};
    try t.expectEqual(@as(usize, 1), choleskyLower(&one_bad, 1));
    var one_nan = [_]f64{std.math.nan(f64)};
    try t.expectEqual(@as(usize, 1), choleskyLower(&one_nan, 1));
    var one_inf = [_]f64{std.math.inf(f64)};
    try t.expectEqual(@as(usize, 1), choleskyLower(&one_inf, 1));

    var prng = std.Random.DefaultPrng.init(0xD07F_2026);
    const r = prng.random();
    const upper_poison: f64 = -12345.6789;
    for ([_]usize{ 2, 16, 128, 256, 331 }) |n| {
        const x = try t.allocator.alloc(f64, n * 48);
        defer t.allocator.free(x);
        for (x) |*v| v.* = r.floatNorm(f64);
        const orig = try t.allocator.alloc(f64, n * n);
        defer t.allocator.free(orig);
        const ref = try t.allocator.alloc(f64, n * n);
        defer t.allocator.free(ref);
        for (0..n) |i| for (0..n) |j| {
            if (j > i) {
                orig[i * n + j] = upper_poison;
            } else {
                var s: f64 = if (i == j) 0.4 else 0;
                for (0..48) |m| s += x[i * 48 + m] * x[j * 48 + m];
                orig[i * n + j] = s;
            }
        };
        @memcpy(ref, orig);
        const got = try t.allocator.dupe(f64, orig);
        defer t.allocator.free(got);

        try t.expectEqual(@as(usize, 0), choleskyLowerFallback(null, ref, n));
        try t.expectEqual(@as(usize, 0), choleskyLower(got, n));
        for (0..n) |i| {
            for (0..i + 1) |j| {
                try t.expectApproxEqAbs(ref[i * n + j], got[i * n + j], 1e-10);
            }
        }
        if (n == 128) {
            // Off-diagonal lower-triangle NaN and diagonal +Inf must be rejected.
            const bad_off = try t.allocator.dupe(f64, orig);
            defer t.allocator.free(bad_off);
            bad_off[70 * n + 3] = std.math.nan(f64);
            try t.expect(choleskyLower(bad_off, n) != 0);

            const bad_inf = try t.allocator.dupe(f64, orig);
            defer t.allocator.free(bad_inf);
            bad_inf[70 * n + 70] = std.math.inf(f64);
            try t.expect(choleskyLower(bad_inf, n) != 0);
        }
    }
}

test "quantize: the row-butterfly Hadamard equals the column-at-a-time transform bit for bit" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(34);
    const r = prng.random();
    const rows = 256;
    const cols = 40;
    inline for (.{ f32, f64 }) |T| {
        const m = try t.allocator.alloc(T, rows * cols);
        defer t.allocator.free(m);
        for (m) |*v| v.* = r.floatNorm(T);
        const want = try t.allocator.dupe(T, m);
        defer t.allocator.free(want);
        var v: [had_dim]T = undefined;
        var b: usize = 0;
        while (b < rows) : (b += had_dim) for (0..cols) |c| {
            for (0..had_dim) |k| v[k] = want[(b + k) * cols + c];
            fwht(T, &v);
            for (0..had_dim) |k| want[(b + k) * cols + c] = v[k];
        };
        hadamardRows(T, m, rows, cols);
        try t.expectEqualSlices(T, want, m);
    }
}

test "quantize: the lower-triangular block inverse multiplies back to the identity" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(32);
    const r = prng.random();
    var blk: [ldl_block * ldl_block]f64 = undefined;
    for (0..ldl_block) |i| for (0..ldl_block) |j| {
        blk[i * ldl_block + j] = if (j < i) r.floatNorm(f64) * 0.3 else if (j == i) 1.0 + r.float(f64) else 0;
    };
    var inv = blk;
    try t.expect(invertLowerBlock(&inv));
    for (0..ldl_block) |i| for (0..ldl_block) |j| {
        var s: f64 = 0;
        for (0..ldl_block) |m| s += blk[i * ldl_block + m] * inv[m * ldl_block + j];
        try t.expectApproxEqAbs(if (i == j) @as(f64, 1) else 0, s, 1e-12);
    };
    inv = blk;
    inv[5 * ldl_block + 5] = 0;
    try t.expect(!invertLowerBlock(&inv));
}

// (1 + e)(1 - e) = 1 - e^2 with e = 2^-27 needs 55 bits: a product rounded on its own is 1 and the sum loses e^2.
test "quantize: a dot product joins each product to its sum with one rounding" {
    const t = std.testing;
    const e = std.math.ldexp(@as(f64, 1), -27);
    var a = [_]f64{ 1, 0, 0, 0, 1 + e, 0, 0, 0, 1 + e };
    var b = [_]f64{ -1, 0, 0, 0, 1 - e, 0, 0, 0, 0 };
    try t.expectEqual(-e * e, dotRows(&a, &b, 8));
    a[4] = 0;
    b[8] = 1 - e;
    try t.expectEqual(-e * e, dotRows(&a, &b, 9));
}

// The scalar `fwht` and the vector one must agree bit for bit, including on the adversarial payloads.
test "quantize: the eight-lane Hadamard equals the scalar butterfly bit for bit" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(61);
    const r = prng.random();
    const cases = [_][2]usize{
        .{ 0, 128 },   .{ 1, 128 },   .{ 2, 128 },   .{ 3, 128 },   .{ 7, 128 },   .{ 8, 128 },
        .{ 15, 128 },  .{ 16, 128 },  .{ 17, 128 },  .{ 31, 128 },  .{ 32, 128 },  .{ 33, 128 },
        .{ 63, 128 },  .{ 64, 128 },  .{ 127, 128 }, .{ 128, 128 }, .{ 129, 128 }, .{ 256, 384 },
        .{ 512, 512 },
    };
    for (cases) |c| {
        const rows = c[0];
        const cols = c[1];
        const m = try t.allocator.alloc(f32, rows * cols);
        defer t.allocator.free(m);
        for (m) |*v| v.* = r.floatNorm(f32);
        const want = try t.allocator.dupe(f32, m);
        defer t.allocator.free(want);
        var v: [had_dim]f32 = undefined;
        for (0..rows) |row| {
            var b: usize = 0;
            while (b < cols) : (b += had_dim) {
                @memcpy(&v, want[row * cols + b ..][0..had_dim]);
                fwht(f32, &v);
                @memcpy(want[row * cols + b ..][0..had_dim], &v);
            }
        }
        hadamardCols(f32, m, rows, cols);
        for (want, m) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

test "quantize: the eight-lane Hadamard keeps NaN, Inf, subnormals and signed zeros" {
    const t = std.testing;
    const rows = 128;
    const cols = 256;
    const m = try t.allocator.alloc(f32, rows * cols);
    defer t.allocator.free(m);
    const specials = [_]f32{
        0.0,               -0.0,               std.math.floatMin(f32), std.math.floatTrueMin(f32),
        1e-38,             -1e-38,             std.math.floatMax(f32), -std.math.floatMax(f32),
        std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32),      1.0,
        -1.0,              0.5,                -0.5,                   3.0,
    };
    for (m, 0..) |*v, i| v.* = specials[i % specials.len];
    const want = try t.allocator.dupe(f32, m);
    defer t.allocator.free(want);
    var v: [had_dim]f32 = undefined;
    for (0..rows) |row| {
        var b: usize = 0;
        while (b < cols) : (b += had_dim) {
            @memcpy(&v, want[row * cols + b ..][0..had_dim]);
            fwht(f32, &v);
            @memcpy(want[row * cols + b ..][0..had_dim], &v);
        }
    }
    hadamardCols(f32, m, rows, cols);
    for (want, m) |x, y| {
        if (std.math.isNan(x) and std.math.isNan(y)) continue;
        try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

test "quantize: the strided out-scales RMS equals the per-column loop bit for bit" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(62);
    const r = prng.random();
    const cases = [_][2]usize{
        .{ 0, 0 },     .{ 1, 1 },       .{ 2, 3 },     .{ 3, 7 },     .{ 7, 8 },     .{ 8, 15 },
        .{ 15, 16 },   .{ 16, 17 },     .{ 17, 31 },   .{ 31, 32 },   .{ 32, 33 },   .{ 33, 63 },
        .{ 63, 64 },   .{ 64, 127 },    .{ 127, 128 }, .{ 128, 129 }, .{ 129, 255 }, .{ 256, 384 },
        .{ 512, 512 },
    };
    for (cases) |c| {
        const in = c[0];
        const out = c[1];
        const w = try t.allocator.alloc(f32, in * out);
        defer t.allocator.free(w);
        for (w) |*v| v.* = r.floatNorm(f32);
        const want = try t.allocator.alloc(f32, out);
        defer t.allocator.free(want);
        const got = try t.allocator.alloc(f32, out);
        defer t.allocator.free(got);
        for (0..out) |c2| {
            var total: f32 = 0;
            var r0: usize = 0;
            while (r0 < in) : (r0 += rms_block) {
                var block: f32 = 0;
                for (r0..@min(r0 + rms_block, in)) |row| block += w[row * out + c2] * w[row * out + c2];
                total += block;
            }
            want[c2] = blockRms(total, in);
        }
        outScales(w, in, out, got);
        for (want, got) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

test "quantize: the strided out-scales RMS keeps NaN, Inf and signed zeros" {
    const t = std.testing;
    const in = 33;
    const out = 17;
    const w = try t.allocator.alloc(f32, in * out);
    defer t.allocator.free(w);
    const specials = [_]f32{
        0.0,               -0.0,               std.math.floatMin(f32), std.math.floatTrueMin(f32),
        1e-38,             -1e-38,             std.math.floatMax(f32), -std.math.floatMax(f32),
        std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32),      1.0,
        -1.0,              0.5,                -0.5,                   3.0,
    };
    for (w, 0..) |*v, i| v.* = specials[i % specials.len];
    const want = try t.allocator.alloc(f32, out);
    defer t.allocator.free(want);
    const got = try t.allocator.alloc(f32, out);
    defer t.allocator.free(got);
    for (0..out) |c| {
        var total: f32 = 0;
        var r0: usize = 0;
        while (r0 < in) : (r0 += rms_block) {
            var block: f32 = 0;
            for (r0..@min(r0 + rms_block, in)) |row| block += w[row * out + c] * w[row * out + c];
            total += block;
        }
        want[c] = blockRms(total, in);
    }
    outScales(w, in, out, got);
    for (want, got) |x, y| {
        if (std.math.isNan(x) and std.math.isNan(y)) continue;
        try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

test "quantize: the eight-lane Hessian rotation equals the scalar product bit for bit" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(63);
    const r = prng.random();
    const ns = [_]usize{ 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 512 };
    for (ns) |n| {
        const h = try t.allocator.alloc(f32, n * n);
        defer t.allocator.free(h);
        const suh = try t.allocator.alloc(f32, n);
        defer t.allocator.free(suh);
        const want = try t.allocator.alloc(f64, n * n);
        defer t.allocator.free(want);
        const got = try t.allocator.alloc(f64, n * n);
        defer t.allocator.free(got);
        for (h) |*v| v.* = r.floatNorm(f32);
        for (suh) |*v| v.* = r.floatNorm(f32);
        for (0..n) |i| for (0..n) |j| {
            want[i * n + j] = @as(f64, h[i * n + j]) * suh[i] * suh[j];
        };
        rotateHessian(h, suh, n, got);
        for (want, got) |x, y| try t.expectEqual(@as(u64, @bitCast(x)), @as(u64, @bitCast(y)));
    }
}

test "quantize: the eight-lane Hessian rotation keeps NaN, Inf, subnormals and signed zeros" {
    const t = std.testing;
    const n = 64;
    const h = try t.allocator.alloc(f32, n * n);
    defer t.allocator.free(h);
    const suh = try t.allocator.alloc(f32, n);
    defer t.allocator.free(suh);
    const want = try t.allocator.alloc(f64, n * n);
    defer t.allocator.free(want);
    const got = try t.allocator.alloc(f64, n * n);
    defer t.allocator.free(got);
    const specials = [_]f32{
        0.0,               -0.0,               std.math.floatMin(f32), std.math.floatTrueMin(f32),
        1e-38,             -1e-38,             std.math.floatMax(f32), -std.math.floatMax(f32),
        std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32),      1.0,
        -1.0,              0.5,                -0.5,                   3.0,
    };
    for (h, 0..) |*v, i| v.* = specials[i % specials.len];
    for (suh, 0..) |*v, i| v.* = specials[(i + 6) % specials.len];
    for (0..n) |i| for (0..n) |j| {
        want[i * n + j] = @as(f64, h[i * n + j]) * suh[i] * suh[j];
    };
    rotateHessian(h, suh, n, got);
    for (want, got) |x, y| {
        if (std.math.isNan(x) and std.math.isNan(y)) continue;
        try t.expectEqual(@as(u64, @bitCast(x)), @as(u64, @bitCast(y)));
    }
}

test "quantize: the sixteen-lane block row equals the scalar column loop bit for bit" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(64);
    const r = prng.random();
    const ns = [_]usize{ 16, 32, 48, 64, 128, 256, 512, 1024, 2304 };
    for (ns) |n| {
        const chol = try t.allocator.alloc(f32, n * n);
        defer t.allocator.free(chol);
        var inv: [ldl_block * ldl_block]f32 = undefined;
        const want = try t.allocator.alloc(f32, ldl_block);
        defer t.allocator.free(want);
        const got = try t.allocator.alloc(f32, ldl_block);
        defer t.allocator.free(got);
        for (&inv) |*v| v.* = r.floatNorm(f32);
        if (n <= 256) {
            for (chol) |*v| v.* = r.floatNorm(f32);
            var c0: usize = 0;
            while (c0 + ldl_block <= n) : (c0 += ldl_block) {
                for (c0 + ldl_block..n) |row| {
                    for (0..ldl_block) |x| {
                        var acc: f32 = 0;
                        for (0..ldl_block) |m| acc += chol[row * n + c0 + m] * inv[m * ldl_block + x];
                        want[x] = acc;
                    }
                    blockRow(chol, &inv, n, c0, row, got);
                    for (want, got) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
                }
            }
        } else {
            // Exercise boundary and interior strides without spending O(n^2) Debug scalar ops on 2304x2304.
            const c0s = [_]usize{ 0, ldl_block, (n / 2 / ldl_block) * ldl_block, n - 2 * ldl_block };
            for (c0s) |c0| {
                const rows = [_]usize{ c0 + ldl_block, c0 + ldl_block + 1, (c0 + ldl_block + n) / 2, n - 2, n - 1 };
                for (rows) |row| {
                    if (row < c0 + ldl_block or row >= n) continue;
                    for (chol[row * n + c0 ..][0..ldl_block]) |*v| v.* = r.floatNorm(f32);
                    for (0..ldl_block) |x| {
                        var acc: f32 = 0;
                        for (0..ldl_block) |m| acc += chol[row * n + c0 + m] * inv[m * ldl_block + x];
                        want[x] = acc;
                    }
                    blockRow(chol, &inv, n, c0, row, got);
                    for (want, got) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
                }
            }
        }
    }
}

test "quantize: the sixteen-lane block row keeps NaN, Inf, subnormals and signed zeros" {
    const t = std.testing;
    const n = 64;
    const chol = try t.allocator.alloc(f32, n * n);
    defer t.allocator.free(chol);
    var inv: [ldl_block * ldl_block]f32 = undefined;
    const want = try t.allocator.alloc(f32, ldl_block);
    defer t.allocator.free(want);
    const got = try t.allocator.alloc(f32, ldl_block);
    defer t.allocator.free(got);
    const specials = [_]f32{
        0.0,               -0.0,               std.math.floatMin(f32), std.math.floatTrueMin(f32),
        1e-38,             -1e-38,             std.math.floatMax(f32), -std.math.floatMax(f32),
        std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32),      1.0,
        -1.0,              0.5,                -0.5,                   3.0,
    };
    for (chol, 0..) |*v, i| v.* = specials[i % specials.len];
    for (&inv, 0..) |*v, i| v.* = specials[(i + 5) % specials.len];
    for (0..ldl_block) |x| {
        var acc: f32 = 0;
        for (0..ldl_block) |m| acc += chol[ldl_block * n + m] * inv[m * ldl_block + x];
        want[x] = acc;
    }
    blockRow(chol, &inv, n, 0, ldl_block, got);
    for (want, got) |x, y| {
        if (std.math.isNan(x) and std.math.isNan(y)) continue;
        try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

test "quantize: the eight-lane LDLQ feedback row equals the scalar fused multiply-add bit for bit" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(65);
    const r = prng.random();
    const lens = [_]usize{
        0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1024, 2304,
    };
    for (lens) |len| {
        const dst = try t.allocator.alloc(f32, len);
        defer t.allocator.free(dst);
        const want = try t.allocator.alloc(f32, len);
        defer t.allocator.free(want);
        const err = try t.allocator.alloc(f32, len);
        defer t.allocator.free(err);
        for (dst) |*v| v.* = r.floatNorm(f32);
        for (err) |*v| v.* = r.floatNorm(f32);
        const lv = r.floatNorm(f32);
        @memcpy(want, dst);
        for (want, err) |*c, e| c.* = @mulAdd(f32, lv, e, c.*);
        fmaRow(dst, err, lv);
        for (want, dst) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

test "quantize: the eight-lane LDLQ feedback row keeps NaN, Inf, subnormals and signed zeros" {
    const t = std.testing;
    const len = 33;
    const dst = try t.allocator.alloc(f32, len);
    defer t.allocator.free(dst);
    const want = try t.allocator.alloc(f32, len);
    defer t.allocator.free(want);
    const err = try t.allocator.alloc(f32, len);
    defer t.allocator.free(err);
    const specials = [_]f32{
        0.0,               -0.0,               std.math.floatMin(f32), std.math.floatTrueMin(f32),
        1e-38,             -1e-38,             std.math.floatMax(f32), -std.math.floatMax(f32),
        std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32),      1.0,
        -1.0,              0.5,                -0.5,                   3.0,
    };
    for (dst, 0..) |*v, i| v.* = specials[i % specials.len];
    for (err, 0..) |*v, i| v.* = specials[(i + 9) % specials.len];
    const lv: f32 = 0.75;
    @memcpy(want, dst);
    for (want, err) |*c, e| c.* = @mulAdd(f32, lv, e, c.*);
    fmaRow(dst, err, lv);
    for (want, dst) |x, y| {
        if (std.math.isNan(x) and std.math.isNan(y)) continue;
        try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

// `hadamardRows` runs eight columns per vector and finishes the rest one at a time, so a column count that is
// not a multiple of eight must still match the scalar transform bit for bit.
test "quantize: the eight-lane row Hadamard equals the scalar transform at odd column counts" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(66);
    const r = prng.random();
    const cases = [_][2]usize{
        .{ 128, 1 },  .{ 128, 7 },  .{ 128, 13 },  .{ 128, 15 },  .{ 128, 17 },  .{ 128, 31 },
        .{ 128, 33 }, .{ 256, 13 }, .{ 384, 129 }, .{ 128, 255 }, .{ 128, 257 },
    };
    for (cases) |c| {
        const rows = c[0];
        const cols = c[1];
        const m = try t.allocator.alloc(f32, rows * cols);
        defer t.allocator.free(m);
        for (m) |*v| v.* = r.floatNorm(f32);
        const want = try t.allocator.dupe(f32, m);
        defer t.allocator.free(want);
        var v: [had_dim]f32 = undefined;
        var b: usize = 0;
        while (b < rows) : (b += had_dim) for (0..cols) |c2| {
            for (0..had_dim) |k| v[k] = want[(b + k) * cols + c2];
            fwht(f32, &v);
            for (0..had_dim) |k| want[(b + k) * cols + c2] = v[k];
        };
        hadamardRows(f32, m, rows, cols);
        for (want, m) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

test "quantize: the eight-lane row Hadamard keeps NaN, Inf, subnormals and signed zeros at odd column counts" {
    const t = std.testing;
    const rows = 128;
    const cols = 13;
    const m = try t.allocator.alloc(f32, rows * cols);
    defer t.allocator.free(m);
    const specials = [_]f32{
        0.0,               -0.0,               std.math.floatMin(f32), std.math.floatTrueMin(f32),
        1e-38,             -1e-38,             std.math.floatMax(f32), -std.math.floatMax(f32),
        std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32),      1.0,
        -1.0,              0.5,                -0.5,                   3.0,
    };
    for (m, 0..) |*v, i| v.* = specials[i % specials.len];
    const want = try t.allocator.dupe(f32, m);
    defer t.allocator.free(want);
    var v: [had_dim]f32 = undefined;
    var b: usize = 0;
    while (b < rows) : (b += had_dim) for (0..cols) |c| {
        for (0..had_dim) |k| v[k] = want[(b + k) * cols + c];
        fwht(f32, &v);
        for (0..had_dim) |k| want[(b + k) * cols + c] = v[k];
    };
    hadamardRows(f32, m, rows, cols);
    for (want, m) |x, y| {
        if (std.math.isNan(x) and std.math.isNan(y)) continue;
        try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

test "quantize: four-lane f64 row and col Hadamards equal scalar fwht bit for bit" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(67);
    const r = prng.random();
    const cases = [_][2]usize{
        .{ 128, 1 },   .{ 128, 3 },   .{ 128, 5 },   .{ 128, 7 }, .{ 128, 13 },
        .{ 256, 128 }, .{ 128, 256 }, .{ 256, 256 },
    };
    for (cases) |c| {
        const rows = c[0];
        const cols = c[1];
        const m = try t.allocator.alloc(f64, rows * cols);
        defer t.allocator.free(m);
        for (m) |*v| v.* = r.floatNorm(f64);
        const want = try t.allocator.dupe(f64, m);
        defer t.allocator.free(want);
        var v: [had_dim]f64 = undefined;
        var b: usize = 0;
        while (b < rows) : (b += had_dim) for (0..cols) |c2| {
            for (0..had_dim) |k| v[k] = want[(b + k) * cols + c2];
            fwht(f64, &v);
            for (0..had_dim) |k| want[(b + k) * cols + c2] = v[k];
        };
        hadamardRows(f64, m, rows, cols);
        for (want, m) |x, y| try t.expectEqual(@as(u64, @bitCast(x)), @as(u64, @bitCast(y)));
        if (cols % had_dim == 0) {
            for (0..rows) |row| {
                var cb: usize = 0;
                while (cb < cols) : (cb += had_dim) {
                    @memcpy(&v, want[row * cols + cb ..][0..had_dim]);
                    fwht(f64, &v);
                    @memcpy(want[row * cols + cb ..][0..had_dim], &v);
                }
            }
            hadamardCols(f64, m, rows, cols);
            for (want, m) |x, y| try t.expectEqual(@as(u64, @bitCast(x)), @as(u64, @bitCast(y)));
        }
    }
}

test "quantize: four-lane f64 Hadamards keep NaN, Inf, subnormals and signed zeros" {
    const t = std.testing;
    const rows = 128;
    const cols = 128;
    const m = try t.allocator.alloc(f64, rows * cols);
    defer t.allocator.free(m);
    const specials = [_]f64{
        0.0,               -0.0,               std.math.floatMin(f64), std.math.floatTrueMin(f64),
        1e-300,            -1e-300,            std.math.floatMax(f64), -std.math.floatMax(f64),
        std.math.inf(f64), -std.math.inf(f64), std.math.nan(f64),      1.0,
        -1.0,              0.5,                -0.5,                   3.0,
    };
    for (m, 0..) |*v, i| v.* = specials[i % specials.len];
    const want = try t.allocator.dupe(f64, m);
    defer t.allocator.free(want);
    var v: [had_dim]f64 = undefined;
    for (0..cols) |c| {
        for (0..had_dim) |k| v[k] = want[k * cols + c];
        fwht(f64, &v);
        for (0..had_dim) |k| want[k * cols + c] = v[k];
    }
    hadamardRows(f64, m, rows, cols);
    for (want, m) |x, y| {
        if (std.math.isNan(x) and std.math.isNan(y)) continue;
        try t.expectEqual(@as(u64, @bitCast(x)), @as(u64, @bitCast(y)));
    }
    for (0..rows) |row| {
        @memcpy(&v, want[row * cols ..][0..had_dim]);
        fwht(f64, &v);
        @memcpy(want[row * cols ..][0..had_dim], &v);
    }
    hadamardCols(f64, m, rows, cols);
    for (want, m) |x, y| {
        if (std.math.isNan(x) and std.math.isNan(y)) continue;
        try t.expectEqual(@as(u64, @bitCast(x)), @as(u64, @bitCast(y)));
    }
}

test "quantize: regularizeScaledWithSuh preserves W = diag(suh) H_L inner H_R diag(svh) and matches regularizeScaled" {
    const t = std.testing;
    const in: usize = 128;
    const out: usize = 128;
    var prng = std.Random.DefaultPrng.init(0x1054_5040);
    const r = prng.random();
    const w = try t.allocator.alloc(f32, in * out);
    defer t.allocator.free(w);
    const sign_in = try t.allocator.alloc(f32, in);
    defer t.allocator.free(sign_in);
    const sign_out = try t.allocator.alloc(f32, out);
    defer t.allocator.free(sign_out);
    const hdiag = try t.allocator.alloc(f32, in);
    defer t.allocator.free(hdiag);
    for (w) |*v| v.* = r.floatNorm(f32) * 0.4;
    for (sign_in) |*v| v.* = if (r.boolean()) 1.0 else -1.0;
    for (sign_out) |*v| v.* = if (r.boolean()) 1.0 else -1.0;
    for (hdiag) |*v| v.* = 0.5 + r.float(f32) * 5.0;

    // 1. Passing regularizeScaled's own suh reproduces regularizeScaled bit-for-bit.
    var base = try regularizeScaled(t.allocator, w, in, out, sign_in, sign_out, .auto, hdiag, null);
    defer base.deinit(t.allocator);
    var same = try regularizeScaledWithSuh(t.allocator, w, in, out, sign_in, sign_out, .auto, hdiag, null, base.suh);
    defer same.deinit(t.allocator);
    try t.expectEqualSlices(f32, base.suh, same.suh);
    try t.expectEqualSlices(f32, base.svh, same.svh);
    try t.expectEqualSlices(f32, base.inner, same.inner);

    // 2. Arbitrary external suh (as in gate/up sharing) still satisfies W = diag(suh) H_L inner H_R diag(svh).
    const ext_suh = try t.allocator.alloc(f32, in);
    defer t.allocator.free(ext_suh);
    for (ext_suh) |*v| v.* = (if (r.boolean()) @as(f32, 1.0) else -1.0) * (0.2 + r.float(f32) * 2.0);
    var shared = try regularizeScaledWithSuh(t.allocator, w, in, out, sign_in, sign_out, .auto, hdiag, null, ext_suh);
    defer shared.deinit(t.allocator);
    try t.expectEqualSlices(f32, ext_suh, shared.suh);

    const recon = try t.allocator.dupe(f32, shared.inner);
    defer t.allocator.free(recon);
    hadamardRows(f32, recon, in, out);
    hadamardCols(f32, recon, in, out);
    for (0..in) |row| {
        for (0..out) |col| {
            const got = recon[row * out + col] * shared.suh[row] * shared.svh[col];
            try t.expectApproxEqAbs(w[row * out + col], got, 1e-4);
        }
    }
}

test "quantize: rotatedHessianF32 vs rotatedHessian on normal and massive-activation spiked Hessians" {
    const t = std.testing;
    const n: usize = 256;
    var prng = std.Random.DefaultPrng.init(0x1054_F320);
    const r = prng.random();
    const suh = try t.allocator.alloc(f32, n);
    defer t.allocator.free(suh);
    for (suh) |*v| v.* = (if (r.boolean()) @as(f32, 1.0) else -1.0) * (0.5 + r.float(f32));

    // Build base X^T X + I once, then scale channel 0 by spike_amp (H[0,0] scales by spike_amp^2: 1x, 1e6x, 9e6x).
    const x = try t.allocator.alloc(f64, 512 * n);
    defer t.allocator.free(x);
    for (x) |*v| v.* = r.floatNorm(f64);
    const h_base = try t.allocator.alloc(f64, n * n);
    defer t.allocator.free(h_base);
    if (comptime builtin.os.tag == .macos) {
        const blas = struct {
            extern "c" fn cblas_dsyrk(order: c_int, uplo: c_int, transpose: c_int, n: c_int, k: c_int, alpha: f64, a: [*]const f64, lda: c_int, beta: f64, c: [*]f64, ldc: c_int) void;
        };
        blas.cblas_dsyrk(101, 122, 112, @intCast(n), 512, 1.0, x.ptr, @intCast(n), 0.0, h_base.ptr, @intCast(n));
        for (0..n) |i| {
            h_base[i * n + i] += 1.0;
            for (0..i) |j| h_base[j * n + i] = h_base[i * n + j];
        }
    } else {
        for (0..n) |i| {
            for (i..n) |j| {
                var sum: f64 = if (i == j) 1.0 else 0.0;
                for (0..512) |row| sum += x[row * n + i] * x[row * n + j];
                h_base[i * n + j] = sum;
                h_base[j * n + i] = sum;
            }
        }
    }

    const h = try t.allocator.alloc(f32, n * n);
    defer t.allocator.free(h);
    for ([_]f64{ 1.0, 1e3, 3e3 }) |spike_amp| {
        for (0..n) |i| {
            const si: f64 = if (i == 0) spike_amp else 1.0;
            for (i..n) |j| {
                const sj: f64 = if (j == 0) spike_amp else 1.0;
                const vf: f32 = @floatCast(h_base[i * n + j] * si * sj);
                h[i * n + j] = vf;
                h[j * n + i] = vf;
            }
        }
        const rot64 = try rotatedHessian(t.allocator, h, suh);
        defer t.allocator.free(rot64);
        const rot32 = try rotatedHessianF32(t.allocator, h, suh);
        defer t.allocator.free(rot32);

        var max_diff: f64 = 0;
        var max_abs: f64 = 0;
        for (rot64, rot32) |a, b| {
            const d = @abs(@as(f64, a) - @as(f64, b));
            if (d > max_diff) max_diff = d;
            if (@abs(@as(f64, a)) > max_abs) max_abs = @abs(@as(f64, a));
        }
        // Check that both damped matrices factor cleanly via CPU ldlFactorDamped.
        const d64 = try t.allocator.dupe(f32, rot64);
        defer t.allocator.free(d64);
        const d32 = try t.allocator.dupe(f32, rot32);
        defer t.allocator.free(d32);
        const mean64 = dampDiagonal(d64, n);
        const mean32 = dampDiagonal(d32, n);
        const l64 = try ldlFactorDamped(t.allocator, d64, n, mean64);
        defer t.allocator.free(l64);
        const l32 = try ldlFactorDamped(t.allocator, d32, n, mean32);
        defer t.allocator.free(l32);
        var max_l_diff: f64 = 0;
        for (l64, l32) |a, b| {
            const d = @abs(@as(f64, a) - @as(f64, b));
            if (d > max_l_diff) max_l_diff = d;
        }
        // Measured across 1x..9e6x diagonal spikes: rel_rot_err < 5e-7, max_L_diff < 4e-5.
        try t.expect(max_diff / max_abs < 1e-5);
        try t.expect(max_l_diff < 1e-3);
    }
}

test "quantize: probe and in-place scale preserve scalar bits including the tail" {
    const src = [_]f32{ 0, -0.0, 1.25, -9, std.math.floatTrueMin(f32), std.math.floatMax(f32), std.math.inf(f32), -std.math.inf(f32), -3.14 };
    var want: [src.len]f32 = undefined;
    for (src, &want) |v, *o| o.* = v * 0.731;
    var got: [src.len]f32 = undefined;
    scaleInto(&got, &src, 0.731);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&want), std.mem.asBytes(&got));
    got = src;
    scaleInto(&got, &got, 0.731);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&want), std.mem.asBytes(&got));
}

// Regression witness for `LdlqFisherInvariance.lean` (`dead_channel_fix_restores_invariance`, `ldlq_block_L_scale_invariant`).
test "quantize: dead-diagonal damping and LDLQ are scale-invariant across c = 1e-4, 1.0, 1e4" {
    const t = std.testing;
    const n: usize = 128;
    const out: usize = 128;
    var prng = std.Random.DefaultPrng.init(0xDEAD_D1A6);
    const r = prng.random();

    // Build PSD Hessian H = X^T X / m with dead channels 0 and 17 (zero rows/cols -> H[i,i] == 0).
    const samples: usize = 256;
    const x = try t.allocator.alloc(f64, samples * n);
    defer t.allocator.free(x);
    for (0..samples) |row| {
        for (0..n) |col| {
            x[row * n + col] = if (col == 0 or col == 17) 0.0 else r.floatNorm(f64) * 0.5;
        }
    }
    const h_base = try t.allocator.alloc(f32, n * n);
    defer t.allocator.free(h_base);
    if (comptime builtin.os.tag == .macos) {
        const blas = struct {
            extern "c" fn cblas_dsyrk(order: c_int, uplo: c_int, transpose: c_int, n: c_int, k: c_int, alpha: f64, a: [*]const f64, lda: c_int, beta: f64, c: [*]f64, ldc: c_int) void;
        };
        const h64 = try t.allocator.alloc(f64, n * n);
        defer t.allocator.free(h64);
        blas.cblas_dsyrk(101, 122, 112, @intCast(n), @intCast(samples), 1.0 / @as(f64, @floatFromInt(samples)), x.ptr, @intCast(n), 0.0, h64.ptr, @intCast(n));
        for (0..n) |i| for (0..i + 1) |j| {
            const vf: f32 = @floatCast(h64[i * n + j]);
            h_base[i * n + j] = vf;
            h_base[j * n + i] = vf;
        };
    } else {
        for (0..n) |i| for (i..n) |j| {
            var s: f64 = 0;
            for (0..samples) |m| s += x[m * n + i] * x[m * n + j];
            const vf: f32 = @floatCast(s / @as(f64, @floatFromInt(samples)));
            h_base[i * n + j] = vf;
            h_base[j * n + i] = vf;
        };
    }
    try t.expectEqual(@as(f32, 0.0), h_base[0]);
    try t.expectEqual(@as(f32, 0.0), h_base[17 * n + 17]);

    const inner = try t.allocator.alloc(f32, n * out);
    defer t.allocator.free(inner);
    for (inner) |*v| v.* = r.floatNorm(f32) * 0.8;

    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = @import("sushi_exl3").codebook_tables.indexOf("spec1-w15") };
    const rate = format.Rate{ .n = 32 };

    // Factor H_base and all 3 scaled Hessians, then run full-width `ldlq` (which internally parallelizes
    // across `out / 16` tile columns without nested thread oversubscription).
    const scales_list = [_]?f32{ null, 1e-4, 1.0, 1e4 };
    var ls: [scales_list.len][]f32 = undefined;
    var ls_made: usize = 0;
    defer for (ls[0..ls_made]) |lb| t.allocator.free(lb);
    for (scales_list, 0..) |sc, si| {
        if (sc) |c| {
            const hs = try t.allocator.alloc(f32, n * n);
            defer t.allocator.free(hs);
            for (hs, h_base) |*dst, src| dst.* = src * c;
            ls[si] = try ldlFactor(t.allocator, hs, n);
        } else {
            ls[si] = try ldlFactor(t.allocator, h_base, n);
        }
        ls_made += 1;
    }
    for (ls[1..]) |l_got| {
        for (ls[0], l_got) |a, b| try t.expectApproxEqAbs(a, b, 1e-5);
    }

    var enc = try encode.Encoder.init(t.allocator, rate, dec);
    defer enc.deinit();
    const packed_ref = try t.allocator.alloc(u16, (n / 16) * (out / 16) * rate.n);
    defer t.allocator.free(packed_ref);
    const recon_ref = try t.allocator.alloc(f32, n * out);
    defer t.allocator.free(recon_ref);
    try ldlq(t.allocator, &enc, inner, ls[0], n, out, packed_ref, recon_ref);

    const packed_got = try t.allocator.alloc(u16, packed_ref.len);
    defer t.allocator.free(packed_got);
    const recon_got = try t.allocator.alloc(f32, recon_ref.len);
    defer t.allocator.free(recon_got);
    for (ls[1..]) |l_got| {
        try ldlq(t.allocator, &enc, inner, l_got, n, out, packed_got, recon_got);
        try t.expectEqualSlices(u16, packed_ref, packed_got);
        try t.expectEqualSlices(f32, recon_ref, recon_got);
    }

    // All-dead Hessian still falls back to 1.0 diagonal and factors cleanly.
    const h_zero = try t.allocator.alloc(f32, 16 * 16);
    defer t.allocator.free(h_zero);
    @memset(h_zero, 0);
    const mean_zero = dampDiagonal(h_zero, 16);
    try t.expectApproxEqRel(@as(f64, 1.0 + sigma_reg), mean_zero, 1e-6);
    const l_zero = try ldlFactorDamped(t.allocator, h_zero, 16, mean_zero);
    defer t.allocator.free(l_zero);
    for (l_zero) |v| try t.expectEqual(@as(f32, 0.0), v);
}

// Regression witness for `LdlqFisherInvariance.lean` (`regularize_additive_eps_zero_bug`).
test "quantize: regularizeScaled does not cancel -1e-10 signed scales to zero" {
    const t = std.testing;
    const in: usize = 128;
    const out: usize = 128;
    const w = try t.allocator.alloc(f32, in * out);
    defer t.allocator.free(w);
    const sign_in = try t.allocator.alloc(f32, in);
    defer t.allocator.free(sign_in);
    const sign_out = try t.allocator.alloc(f32, out);
    defer t.allocator.free(sign_out);
    const given = try t.allocator.alloc(f32, out);
    defer t.allocator.free(given);

    @memset(w, 1.0);
    @memset(sign_in, 1.0);
    @memset(sign_out, 1.0);
    @memset(given, 1.0);

    // Case 1: sign_out[j] == -1 and given[j] == 1e-10 -> product is -1e-10 (previously cancelled to 0.0).
    sign_out[3] = -1.0;
    given[3] = 1e-10;
    // Case 2: row 5 has RMS == 1e-10 * codebook_scale and sign_in[5] == +1 -> product is -1e-10 (previously cancelled to 0.0).
    // With svh[c] = ±1 (except col 3), set row 5 entries to 1e-10 * codebook_scale * svh[c] so post-svh RMS is 1e-10 * codebook_scale.
    const row5_target: f32 = 1e-10 * codebook_scale;
    for (0..out) |c| {
        const sv: f32 = if (c == 3) -1e-10 else 1.0;
        w[5 * out + c] = row5_target * sv;
    }

    var reg = try regularizeScaled(t.allocator, w, in, out, sign_in, sign_out, .always, null, given);
    defer reg.deinit(t.allocator);

    try t.expectEqual(@as(f32, -1e-10), reg.svh[3]);
    try t.expect(reg.suh[5] != 0.0);
    try t.expectApproxEqRel(@as(f32, -1e-10), reg.suh[5], 1e-5);
    for (reg.suh) |v| try t.expect(v != 0.0 and std.math.isFinite(v));
    for (reg.svh) |v| try t.expect(v != 0.0 and std.math.isFinite(v));
    for (reg.inner) |v| try t.expect(std.math.isFinite(v));
}

// Proof-anchored regression for `proof/bento-ldlq/CholeskyDamping.lean` (`pivot_gap`).
test "quantize: portable Cholesky rejects +Inf, -Inf, and NaN pivots" {
    const t = std.testing;
    var a_inf = [_]f64{ 1.0, 0.0, 0.0, std.math.inf(f64) };
    try t.expectEqual(@as(usize, 2), choleskyLowerFallback(null, &a_inf, 2));

    var a_ninf = [_]f64{ 1.0, 0.0, 0.0, -std.math.inf(f64) };
    try t.expectEqual(@as(usize, 2), choleskyLowerFallback(null, &a_ninf, 2));

    var a_nan = [_]f64{ 1.0, 0.0, 0.0, std.math.nan(f64) };
    try t.expectEqual(@as(usize, 2), choleskyLowerFallback(null, &a_nan, 2));

    var a_one_inf = [_]f64{std.math.inf(f64)};
    try t.expectEqual(@as(usize, 1), choleskyLowerFallback(null, &a_one_inf, 1));

    var a_ok = [_]f64{ 1.0, 0.0, 0.0, 4.0 };
    try t.expectEqual(@as(usize, 0), choleskyLowerFallback(null, &a_ok, 2));
    try t.expectEqual(@as(f64, 1.0), a_ok[0]);
    try t.expectEqual(@as(f64, 2.0), a_ok[3]);
}

// Proof-anchored regression for `proof/bento-ldlq/CholeskyDamping.lean` (`negative_survives`, `retry_exhaustion`).
test "quantize: dampDiagonal and ldlFactorDamped handle empty, nonfinite, and nonpositive diagonals without wasted retries" {
    const t = std.testing;
    // Empty input avoids 0/0 division.
    var empty: [0]f32 = .{};
    try t.expectEqual(@as(f64, 0.0), dampDiagonal(&empty, 0));

    // Nonfinite diagonal (NaN, +Inf, -Inf): dampDiagonal returns 0 without corrupting other diagonals,
    // and ldlFactorDamped rejects on the first attempt with zero retry bumps even if given a NaN/+Inf mean.
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        var h: [16 * 16]f32 = @splat(0);
        for (0..16) |i| h[i * 16 + i] = if (i == 0) bad else if (i == 1) 0.0 else 2.0;
        try t.expectEqual(@as(f64, 0.0), dampDiagonal(&h, 16));
        try t.expectEqual(@as(f32, 0.0), h[1 * 16 + 1]);
        try t.expectEqual(@as(f32, 2.0), h[2 * 16 + 2]);
        try expectError(error.HessianNotPositiveDefinite, ldlFactorDamped(t.allocator, &h, 16, 0.0));
        try expectError(error.HessianNotPositiveDefinite, ldlFactorDamped(t.allocator, &h, 16, std.math.nan(f64)));
        try expectError(error.HessianNotPositiveDefinite, ldlFactorDamped(t.allocator, &h, 16, std.math.inf(f64)));
        // Confirm zero retry bumps touched finite diagonals when damped_mean is NaN/+Inf.
        try t.expectEqual(@as(f32, 2.0), h[2 * 16 + 2]);
    }

    // Zero-mean indefinite diagonal (eight -1 and eight +1): returns 0 cleanly and rejects.
    var h_bal: [16 * 16]f32 = @splat(0);
    for (0..16) |i| h_bal[i * 16 + i] = if (i < 8) -1.0 else 1.0;
    try t.expectEqual(@as(f64, 0.0), dampDiagonal(&h_bal, 16));
    try expectError(error.HessianNotPositiveDefinite, ldlFactorDamped(t.allocator, &h_bal, 16, 0.0));

    // Retry exhaustion witness diag(-1, 3, 1, ..., 1): fails cleanly after max_cholesky_retries.
    var h_exh: [16 * 16]f32 = @splat(0);
    h_exh[0] = -1.0;
    h_exh[1 * 16 + 1] = 3.0;
    for (2..16) |i| h_exh[i * 16 + i] = 1.0;
    try expectError(error.HessianNotPositiveDefinite, ldlFactor(t.allocator, &h_exh, 16));
}

// Proof-anchored regression for `proof/bento-ldlq/BlockLdlqAlgebra.lean` (`aligned16`, `partial_tile_hazard`, `full_feedback`).
test "quantize: low-level ldlFactorDamped and ldlq reject empty, unaligned, and mismatched shapes" {
    const t = std.testing;
    var h17: [17 * 17]f32 = @splat(0);
    for (0..17) |i| h17[i * 17 + i] = 1.0;
    try expectError(error.EmptyTensor, ldlFactorDamped(t.allocator, h17[0..0], 0, 1.0));
    try expectError(error.GeometryUnsupported, ldlFactorDamped(t.allocator, &h17, 17, 1.0));
    try expectError(error.ShapeMismatch, ldlFactorDamped(t.allocator, h17[0..10], 16, 1.0));

    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = @import("sushi_exl3").codebook_tables.indexOf("spec1-w15") };
    var enc = try encode.Encoder.init(t.allocator, .{ .n = 32 }, dec);
    defer enc.deinit();

    var inner17: [17 * 16]f32 = @splat(0);
    var l17: [17 * 17]f32 = @splat(0);
    var packed_buf: [32]u16 = @splat(0);
    var recon_bad: [16]f32 = @splat(0);

    try expectError(error.EmptyTensor, ldlq(t.allocator, &enc, inner17[0..0], l17[0..0], 0, 16, packed_buf[0..0], null));
    try expectError(error.EmptyTensor, ldlq(t.allocator, &enc, inner17[0..0], l17[0..0], 16, 0, packed_buf[0..0], null));
    try expectError(error.GeometryUnsupported, ldlq(t.allocator, &enc, &inner17, l17[0 .. 16 * 16], 16, 17, &packed_buf, null));
    try expectError(error.GeometryUnsupported, ldlq(t.allocator, &enc, &inner17, &l17, 17, 16, &packed_buf, null));
    try expectError(error.ShapeMismatch, ldlq(t.allocator, &enc, inner17[0..10], l17[0 .. 16 * 16], 16, 16, &packed_buf, null));
    try expectError(error.ShapeMismatch, ldlq(t.allocator, &enc, inner17[0 .. 16 * 16], l17[0 .. 16 * 16], 16, 16, packed_buf[0..16], null));
    try expectError(error.ShapeMismatch, ldlq(t.allocator, &enc, inner17[0 .. 16 * 16], l17[0 .. 16 * 16], 16, 16, &packed_buf, &recon_bad));
}

// Proof-anchored regression for `proof/bento-ldlq/FisherHadamard.lean` (`divisor_cancellation`, `diagonal_congruence`).
test "quantize: supplied scale 1e-10 with sign_out -1 does not cancel to zero on 128x128 ones" {
    const t = std.testing;
    const n: usize = 128;
    const w = try t.allocator.alloc(f32, n * n);
    defer t.allocator.free(w);
    const sign_in = try t.allocator.alloc(f32, n);
    defer t.allocator.free(sign_in);
    const sign_out = try t.allocator.alloc(f32, n);
    defer t.allocator.free(sign_out);
    const given = try t.allocator.alloc(f32, n);
    defer t.allocator.free(given);
    @memset(w, 1.0);
    @memset(sign_in, 1.0);
    @memset(sign_out, 1.0);
    @memset(given, 1.0);
    given[0] = 1e-10;
    sign_out[0] = -1.0;

    var reg = try regularizeScaled(t.allocator, w, n, n, sign_in, sign_out, .always, null, given);
    defer reg.deinit(t.allocator);
    try t.expectEqual(@as(f32, -1e-10), reg.svh[0]);
    for (reg.inner) |v| try t.expect(std.math.isFinite(v));
    for (reg.suh) |v| try t.expect(v != 0.0 and std.math.isFinite(v));
    for (reg.svh) |v| try t.expect(v != 0.0 and std.math.isFinite(v));
}

test "quantize: rotatedHessianInto reuses dirty scratch and matches both scalar WHT axes bit for bit" {
    const t = std.testing;
    const n = 256;
    var suh: [n]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(814);
    const rand = rng.random();
    for (&suh) |*s| s.* = rand.floatNorm(f32);
    const h = try t.allocator.alloc(f32, n * n);
    defer t.allocator.free(h);
    for (h) |*x| x.* = rand.floatNorm(f32);
    const buf = try t.allocator.alloc(f64, h.len);
    defer t.allocator.free(buf);
    @memset(buf, std.math.nan(f64));
    try rotatedHessianInto(buf, h, &suh);
    const ref = try t.allocator.alloc(f64, h.len);
    defer t.allocator.free(ref);
    for (ref, h, 0..) |*v, x, i| v.* = @as(f64, x) * suh[i / n] * suh[i % n];
    for (0..n) |c| {
        var b: usize = 0;
        while (b < n) : (b += had_dim) {
            var v: [had_dim]f64 = undefined;
            for (&v, 0..) |*x, r| x.* = ref[(b + r) * n + c];
            fwht(f64, &v);
            for (v, 0..) |x, r| ref[(b + r) * n + c] = x;
        }
    }
    for (0..ref.len / had_dim) |k| fwht(f64, ref[k * had_dim ..][0..had_dim]);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(buf));
    try expectError(error.ShapeMismatch, rotatedHessianInto(buf[1..], h, &suh));
}

test "quantize: ldlFactorInto preserves f32 damping and retries on reused rotation storage" {
    const t = std.testing;
    const n = 32;
    var h: [n * n]f32 = @splat(0);
    for (0..n) |i| h[i * n + i] = 1;
    h[16 * n] = 1.04;
    h[16] = h[16 * n];
    var scratch: [h.len]f64 = undefined;
    for (&scratch, h) |*x, v| x.* = @as(f64, v) + 1e-12 * v;
    var l: [h.len]f32 = undefined;
    try ldlFactorInto(&l, &scratch, n);
    const expected = try ldlFactor(t.allocator, &h, n);
    defer t.allocator.free(expected);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), std.mem.asBytes(&l));
}

test "quantize: ldlFactorInto rejects an overflowing square before touching scratch" {
    try expectError(error.ShapeMismatch, ldlFactorInto(&.{}, &.{}, 1 << 32));
}

test "quantize: heap output scales agree with repeated 128-column blocks" {
    const a = std.testing.allocator;
    const n = 128;
    const out = 8192 + n;
    const w = try a.alloc(f32, n * out);
    defer a.free(w);
    for (w, 0..) |*v, i| v.* = if (i % 2 == 0) 1 else 3;
    const signs_in: [n]f32 = @splat(1);
    const signs_out: [out]f32 = @splat(1);
    var reg = try regularize(a, w, n, out, &signs_in, &signs_out, .always, null);
    defer reg.deinit(a);
    for (reg.svh, 0..) |v, i| try std.testing.expectEqual(@as(f32, if (i % 2 == 0) 0.5 else 1.5), v);
}

test "quantize: parallel rotatedHessianIntoOn and ldlFactorIntoOn match serial bit for bit" {
    const t = std.testing;
    const a = t.allocator;
    const pool = try pool_mod.Pool.init(a, 4);
    defer pool.deinit();

    var rng = std.Random.DefaultPrng.init(0x9A71_2560);
    const rand = rng.random();

    for ([_]usize{ 256, 384, 512 }) |n| {
        const suh = try a.alloc(f32, n);
        defer a.free(suh);
        for (suh) |*s| s.* = if (rand.boolean()) 0.75 + rand.float(f32) * 0.5 else -(0.75 + rand.float(f32) * 0.5);

        // Build symmetric SPD Hessian H = diag(n) + 0.05 * sym(R)
        const h = try a.alloc(f32, n * n);
        defer a.free(h);
        for (0..n) |i| {
            h[i * n + i] = @as(f32, @floatFromInt(n)) * 0.25 + 1.0 + rand.float(f32);
            for (i + 1..n) |j| {
                const v = (rand.float(f32) - 0.5) * 0.05;
                h[i * n + j] = v;
                h[j * n + i] = v;
            }
        }

        const rot_ser = try a.alloc(f64, n * n);
        defer a.free(rot_ser);
        const rot_par = try a.alloc(f64, n * n);
        defer a.free(rot_par);
        @memset(rot_ser, std.math.nan(f64));
        @memset(rot_par, std.math.nan(f64));

        try rotatedHessianInto(rot_ser, h, suh);
        try rotatedHessianIntoOn(pool, rot_par, h, suh);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(rot_ser), std.mem.sliceAsBytes(rot_par));

        const l_ser = try a.alloc(f32, n * n);
        defer a.free(l_ser);
        const l_par = try a.alloc(f32, n * n);
        defer a.free(l_par);
        try ldlFactorInto(l_ser, rot_ser, n);
        try ldlFactorIntoOn(pool, l_par, rot_par, n);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(l_ser), std.mem.sliceAsBytes(l_par));
    }

    // Non-SPD error path on parallel ldlFactorIntoOn (n = 256)
    {
        const n: usize = 256;
        const rot = try a.alloc(f64, n * n);
        defer a.free(rot);
        @memset(rot, 0);
        for (0..n) |i| rot[i * n + i] = 1.0;
        rot[0 * n + 1] = 10.0;
        rot[1 * n + 0] = 10.0;
        const l = try a.alloc(f32, n * n);
        defer a.free(l);
        try expectError(error.HessianNotPositiveDefinite, ldlFactorIntoOn(pool, l, rot, n));
    }

    // Non-SPD singular diagonal-block error path inside parallel BlkCtx (invertBlockColumns)
    {
        const n: usize = 256;
        const l = try a.alloc(f32, n * n);
        defer a.free(l);
        @memset(l, 0);
        for (0..n) |i| l[i * n + i] = 1.0;
        // Zero one diagonal entry in a non-zero block column so BlkCtx records failure atomically.
        l[131 * n + 131] = 0.0;
        try expectError(error.HessianNotPositiveDefinite, invertBlockColumns(pool, l, n));
    }
}
