//! GPTQ into the mlx affine layout a served trunk stores: per output row and input group, a bf16 scale and bias,
//! codes in [0, 2^bits). Columns are rounded left to right, and each column's error is fed to the columns after it
//! through the upper Cholesky factor U of the damped inverse input Gram (H^-1 = U'U), 128 columns at a time.
const std = @import("std");
const builtin = @import("builtin");
const quantize = @import("quantize.zig");
const pool_mod = @import("../core/pool.zig");
const expectError = @import("../core/test_expect.zig").expectError;

pub const damp: f32 = 0.01;
const block = 128;
/// Output rows rounded together: they share each streamed row of U.
const row_tile = 8;
const quant_row_tile = if (builtin.os.tag == .macos) 32 else row_tile;

const cblas_row_major: c_int = 101;
const cblas_no_trans: c_int = 111;
const blas_threading_single: c_uint = 1;

extern "c" fn dpotrf_(uplo: *u8, n: *c_int, a: [*]f64, lda: *c_int, info: *c_int) c_int;
extern "c" fn dtrtri_(uplo: *u8, diag: *u8, n: *c_int, a: [*]f64, lda: *c_int, info: *c_int) c_int;
extern "c" fn BLASSetThreading(threading: c_uint) c_int;
extern "c" fn BLASGetThreading() c_uint;
pub extern "c" fn cblas_sgemm(
    order: c_int,
    trans_a: c_int,
    trans_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: [*]const f32,
    lda: c_int,
    b: [*]const f32,
    ldb: c_int,
    beta: f32,
    c: [*]f32,
    ldc: c_int,
) void;

fn reverseCast(comptime D: type, comptime S: type, dst: []D, src: []const S) void {
    std.debug.assert(dst.len == src.len);
    var i: usize = 0;
    while (i + 4 <= dst.len) : (i += 4) {
        const x: @Vector(4, S) = src[src.len - i - 4 ..][0..4].*;
        dst[i..][0..4].* = @as(@Vector(4, D), @floatCast(@shuffle(S, x, undefined, [4]i32{ 3, 2, 1, 0 })));
    }
    while (i < dst.len) : (i += 1) dst[i] = @floatCast(src[src.len - 1 - i]);
}

pub const BlasSingleThreadScope = struct {
    active: bool,
    prev: c_uint,

    pub fn enter(enable: bool) BlasSingleThreadScope {
        if (comptime builtin.os.tag != .macos) return .{ .active = false, .prev = 0 };
        if (!enable) return .{ .active = false, .prev = 0 };
        const prev = BLASGetThreading();
        if (prev == blas_threading_single) return .{ .active = false, .prev = prev };
        _ = BLASSetThreading(blas_threading_single);
        return .{ .active = true, .prev = prev };
    }

    pub fn exit(self: BlasSingleThreadScope) void {
        if (comptime builtin.os.tag != .macos) return;
        if (self.active) _ = BLASSetThreading(self.prev);
    }
};

pub const Grid = struct { bits: u8, group: usize };

/// U of one input Gram, shared by every linear that reads that input.
pub const Factor = struct {
    n: usize,
    /// Row-major upper triangle, float32 as the rounding loop reads it.
    u: []f32,
    /// Input columns with no energy: their weights are zeroed before rounding.
    dead: []bool,

    /// `h` is X'X / rows ([n, n]). Dead diagonal entries become the mean of live (`> 0`) diagonals (falling back to
    /// `1.0` only if all diagonals are dead), the diagonal gains `damp` times its mean, and U = R^-1 for the flipped
    /// Cholesky H = R R' (R upper), which is chol(H^-1)' computed without the inverse.
    pub fn init(allocator: std.mem.Allocator, pool: ?*pool_mod.Pool, h: []const f32, n: usize) !Factor {
        std.debug.assert(h.len == n * n);
        const dead = try allocator.alloc(bool, n);
        errdefer allocator.free(dead);
        var hd = try allocator.alloc(f32, n);
        defer allocator.free(hd);
        var live_sum: f64 = 0;
        var live_count: usize = 0;
        for (0..n) |i| {
            const d = h[i * n + i];
            if (!std.math.isFinite(d)) return error.GptqNotPositiveDefinite;
            dead[i] = d == 0;
            if (d > 0) {
                live_sum += d;
                live_count += 1;
            }
        }
        const dead_fill: f32 = if (live_count > 0) @floatCast(live_sum / @as(f64, @floatFromInt(live_count))) else 1.0;
        var sum: f64 = 0;
        for (0..n) |i| {
            hd[i] = if (dead[i]) dead_fill else h[i * n + i];
            sum += hd[i];
        }
        const ridge: f32 = if (n > 0) damp * @as(f32, @floatCast(sum / @as(f64, @floatFromInt(n)))) else 0;
        // Flipped: m[i][j] = H[n-1-i][n-1-j], so its lower factor M gives R = J M J.
        const m = try allocator.alloc(f64, n * n);
        defer allocator.free(m);

        if (comptime builtin.os.tag == .macos) {
            if (n > 0 and n <= std.math.maxInt(c_int)) {
                // Row-major lower triangle `m[i*n + j]` (i >= j) is column-major upper triangle `A_col(j, i)`.
                // `dpotrf_("U")` factors `A_col = U_col^T U_col` with `U_col = L_row^T`; `dtrtri_("U","N")`
                // inverts in place to `(L_row^-1)^T`, so `m[c*n + r] = L_row^-1[c, r]` for `c >= r`.
                for (0..n) |i| {
                    const row = m[i * n ..][0 .. i + 1];
                    const h_row = h[(n - 1 - i) * n ..][0..n];
                    reverseCast(f64, f32, row[0..i], h_row[n - i ..]);
                    const diag_f32: f32 = hd[n - 1 - i] + ridge;
                    if (!std.math.isFinite(diag_f32) or !(diag_f32 > 0)) return error.GptqNotPositiveDefinite;
                    row[i] = @as(f64, diag_f32);
                }
                var uplo: u8 = 'U';
                var diag: u8 = 'N';
                var ni: c_int = @intCast(n);
                var info: c_int = 0;
                _ = dpotrf_(&uplo, &ni, m.ptr, &ni, &info);
                if (info != 0) return error.GptqNotPositiveDefinite;
                // Guard against NaN/+Inf inputs that Accelerate dpotrf_ may propagate onto the diagonal with info == 0.
                for (0..n) |i| {
                    const d = m[i * n + i];
                    if (!std.math.isFinite(d) or !(d > 0)) return error.GptqNotPositiveDefinite;
                }
                _ = dtrtri_(&uplo, &diag, &ni, m.ptr, &ni, &info);
                if (info != 0) return error.GptqNotPositiveDefinite;
                for (0..n) |i| {
                    const d = m[i * n + i];
                    if (!std.math.isFinite(d) or !(d > 0)) return error.GptqNotPositiveDefinite;
                }

                const u = try allocator.alloc(f32, n * n);
                errdefer allocator.free(u);
                @memset(u, 0);
                // U[i][j] = L_row^-1[n-1-i][n-1-j] = m[(n-1-i)*n + (n-1-j)] for j >= i.
                for (0..n) |i| {
                    const dst = u[i * n ..][0..n];
                    const src = m[(n - 1 - i) * n ..][0..n];
                    reverseCast(f32, f64, dst[i..], src[0 .. n - i]);
                    if (!std.math.isFinite(dst[i]) or !(dst[i] > 0)) return error.GptqNotPositiveDefinite;
                }
                return .{ .n = n, .u = u, .dead = dead };
            }
        }

        for (0..n) |i| for (0..n) |j| {
            const src = (n - 1 - i) * n + (n - 1 - j);
            if (i == j) {
                const diag_f32: f32 = hd[n - 1 - i] + ridge;
                if (!std.math.isFinite(diag_f32) or !(diag_f32 > 0)) return error.GptqNotPositiveDefinite;
                m[i * n + j] = @as(f64, diag_f32);
            } else {
                m[i * n + j] = h[src];
            }
        };
        if (quantize.choleskyLowerOn(pool, m, n) != 0) return error.GptqNotPositiveDefinite;
        // U = R^-1 = J M^-1 J; column c of M^-1 by forward substitution, kept as row c of `lt`.
        const lt = try allocator.alloc(f64, n * n);
        defer allocator.free(lt);
        var inv = Inverse{ .m = m, .lt = lt, .n = n };
        if (pool) |p| p.run(n, &inv, Inverse.column) else for (0..n) |c| inv.column(c);
        const u = try allocator.alloc(f32, n * n);
        errdefer allocator.free(u);
        @memset(u, 0);
        // U[i][j] = M^-1[n-1-i][n-1-j] = lt[n-1-j][n-1-i], for j >= i.
        const tile = 32;
        var ia: usize = 0;
        while (ia < n) : (ia += tile) {
            var ja: usize = ia;
            while (ja < n) : (ja += tile) {
                for (ia..@min(ia + tile, n)) |i| for (@max(ja, i)..@min(ja + tile, n)) |j| {
                    u[i * n + j] = @floatCast(lt[(n - 1 - j) * n + (n - 1 - i)]);
                };
            }
        }
        for (0..n) |i| {
            const d = u[i * n + i];
            if (!std.math.isFinite(d) or !(d > 0)) return error.GptqNotPositiveDefinite;
        }
        return .{ .n = n, .u = u, .dead = dead };
    }

    pub fn deinit(self: *Factor, allocator: std.mem.Allocator) void {
        allocator.free(self.u);
        allocator.free(self.dead);
    }
};

const Inverse = struct {
    m: []const f64,
    lt: []f64,
    n: usize,

    fn column(self: *Inverse, c: usize) void {
        const n = self.n;
        const v = self.lt[c * n ..][0..n];
        @memset(v[0..c], 0);
        for (c..n) |i| {
            const row = self.m[i * n ..][0..n];
            const s: f64 = if (i == c) 1 else 0;
            v[i] = (s - quantize.dotRows(row[c..], v[c..], i - c)) / row[i];
        }
    }
};

pub const Rounded = struct {
    /// [out, in], one code per weight.
    codes: []u8,
    /// [out, in / group] bf16 bit patterns.
    scales: []u16,
    biases: []u16,
    /// [out, in]: the weight the codes reconstruct.
    deq: []f32,

    pub fn deinit(self: *Rounded, allocator: std.mem.Allocator) void {
        allocator.free(self.codes);
        allocator.free(self.scales);
        allocator.free(self.biases);
        allocator.free(self.deq);
    }

    /// The codes packed as mlx stores them: 32 / bits consecutive codes per u32, little end first.
    pub fn packed32(self: *const Rounded, allocator: std.mem.Allocator, bits: u8) ![]u32 {
        const per: usize = 32 / @as(usize, bits);
        if (self.codes.len % per != 0) return error.GptqShape;
        const out = try allocator.alloc(u32, self.codes.len / per);
        if (comptime builtin.cpu.arch.endian() == .little) {
            if (bits == 8) {
                @memcpy(std.mem.sliceAsBytes(out), self.codes);
                return out;
            }
            if (bits == 4) {
                const V16 = @Vector(16, u8);
                const sh4: @Vector(16, u3) = @splat(4);
                const even_mask = [16]i32{ 0, 2, 4, 6, 8, 10, 12, 14, -1, -3, -5, -7, -9, -11, -13, -15 };
                const odd_mask = [16]i32{ 1, 3, 5, 7, 9, 11, 13, 15, -2, -4, -6, -8, -10, -12, -14, -16 };
                const out_bytes = std.mem.sliceAsBytes(out);
                var wi: usize = 0;
                while (wi + 4 <= out.len) : (wi += 4) {
                    const a: V16 = self.codes[wi * 8 ..][0..16].*;
                    const b: V16 = self.codes[wi * 8 + 16 ..][0..16].*;
                    const even = @shuffle(u8, a, b, even_mask);
                    const odd = @shuffle(u8, a, b, odd_mask);
                    out_bytes[wi * 4 ..][0..16].* = even | (odd << sh4);
                }
                while (wi < out.len) : (wi += 1) {
                    var word: u32 = 0;
                    for (0..8) |s| word |= @as(u32, self.codes[wi * 8 + s]) << @intCast(s * 4);
                    out[wi] = word;
                }
                return out;
            }
            if (bits == 2) {
                const V16 = @Vector(16, u8);
                const sh2: @Vector(16, u3) = @splat(2);
                const sh4: @Vector(16, u3) = @splat(4);
                const even_mask = [16]i32{ 0, 2, 4, 6, 8, 10, 12, 14, -1, -3, -5, -7, -9, -11, -13, -15 };
                const odd_mask = [16]i32{ 1, 3, 5, 7, 9, 11, 13, 15, -2, -4, -6, -8, -10, -12, -14, -16 };
                const out_bytes = std.mem.sliceAsBytes(out);
                var wi: usize = 0;
                while (wi + 4 <= out.len) : (wi += 4) {
                    const base = wi * 16;
                    const v0: V16 = self.codes[base + 0 ..][0..16].*;
                    const v1: V16 = self.codes[base + 16 ..][0..16].*;
                    const v2: V16 = self.codes[base + 32 ..][0..16].*;
                    const v3: V16 = self.codes[base + 48 ..][0..16].*;
                    const p01 = @shuffle(u8, v0, v1, even_mask) | (@shuffle(u8, v0, v1, odd_mask) << sh2);
                    const p23 = @shuffle(u8, v2, v3, even_mask) | (@shuffle(u8, v2, v3, odd_mask) << sh2);
                    out_bytes[wi * 4 ..][0..16].* = @shuffle(u8, p01, p23, even_mask) | (@shuffle(u8, p01, p23, odd_mask) << sh4);
                }
                while (wi < out.len) : (wi += 1) {
                    var word: u32 = 0;
                    for (0..16) |s| word |= @as(u32, self.codes[wi * 16 + s]) << @intCast(s * 2);
                    out[wi] = word;
                }
                return out;
            }
        }
        for (out, 0..) |*o, wi| {
            var word: u32 = 0;
            for (0..per) |s| word |= @as(u32, self.codes[wi * per + s]) << @intCast(s * bits);
            o.* = word;
        }
        return out;
    }
};

/// The widths `packed32` can pack: whole codes per u32, which is not MLX's layout for 3, 5 and 6 bits.
pub fn bitsRounded(bits: u32) bool {
    return bits >= 1 and bits <= 8 and 32 % bits == 0;
}

/// Rounds `w` ([out, in] row-major) under `f`. Rows are independent, so row tiles spread over `pool`.
pub fn quantizeRows(allocator: std.mem.Allocator, pool: ?*pool_mod.Pool, w: []const f32, out: usize, in: usize, f: *const Factor, grid: Grid) !Rounded {
    if (w.len != out * in or f.n != in or in % grid.group != 0 or !bitsRounded(grid.bits)) return error.GptqShape;
    const groups = in / grid.group;
    var r = Rounded{
        .codes = try allocator.alloc(u8, out * in),
        .scales = undefined,
        .biases = undefined,
        .deq = undefined,
    };
    errdefer allocator.free(r.codes);
    r.scales = try allocator.alloc(u16, out * groups);
    errdefer allocator.free(r.scales);
    r.biases = try allocator.alloc(u16, out * groups);
    errdefer allocator.free(r.biases);
    r.deq = try allocator.alloc(f32, out * in);
    errdefer allocator.free(r.deq);
    const tiles = (out + quant_row_tile - 1) / quant_row_tile;
    var job = Rows{
        .allocator = allocator,
        .w = w,
        .out = out,
        .in = in,
        .f = f,
        .grid = grid,
        .r = &r,
        .single_threaded_blas = if (pool) |p| (p.threads.len > 0 and tiles > 1) else false,
    };
    if (pool) |p| p.run(tiles, &job, Rows.tile) else for (0..tiles) |t| job.tile(t);
    if (job.failed.load(.monotonic)) return error.OutOfMemory;
    return r;
}

const Rows = struct {
    allocator: std.mem.Allocator,
    w: []const f32,
    out: usize,
    in: usize,
    f: *const Factor,
    grid: Grid,
    r: *Rounded,
    single_threaded_blas: bool = false,
    failed: std.atomic.Value(bool) = .init(false),

    fn tile(self: *Rows, t: usize) void {
        self.tileOrFail(t) catch {
            self.failed.store(true, .monotonic);
        };
    }

    fn tileOrFail(self: *Rows, t: usize) !void {
        const in = self.in;
        const n_in: usize = in;
        const r0 = t * quant_row_tile;
        const rows: usize = @min(quant_row_tile, self.out - r0);
        const u = self.f.u;
        const maxq: f32 = @floatFromInt((@as(u32, 1) << @intCast(self.grid.bits)) - 1);
        const g = self.grid.group;
        const groups = in / g;
        // Working weights, row by row, and each row's errors of the current block.
        const ws = try self.allocator.alloc(f32, rows * n_in);
        defer self.allocator.free(ws);
        const errs = try self.allocator.alloc(f32, rows * block);
        defer self.allocator.free(errs);
        const acc = if (comptime builtin.os.tag == .macos) &[_]f32{} else try self.allocator.alloc(f32, rows * n_in);
        defer if (comptime builtin.os.tag != .macos) self.allocator.free(acc);
        for (0..rows) |i| {
            @memcpy(ws[i * n_in ..][0..n_in], self.w[(r0 + i) * n_in ..][0..n_in]);
            for (self.f.dead, 0..) |d, c| {
                if (d) ws[i * n_in + c] = 0;
            }
        }
        const blas_scope = BlasSingleThreadScope.enter(self.single_threaded_blas);
        defer blas_scope.exit();
        var b0: usize = 0;
        while (b0 < in) : (b0 += block) {
            const b1: usize = @min(b0 + block, in);
            for (0..rows) |i| {
                const row = ws[i * n_in ..][0..n_in];
                const row_err = errs[i * block ..][0..block];
                const gi = r0 + i;
                for (b0..b1) |j| {
                    const grp = j / g;
                    if (j % g == 0) {
                        const mm = minMaxSlice(row[j..][0..g]);
                        const bounds_ok = std.math.isFinite(mm.lo) and std.math.isFinite(mm.hi) and mm.lo <= mm.hi;
                        var bias_v: f32 = if (bounds_ok) bf16Round(mm.lo) else 0.0;
                        if (!std.math.isFinite(bias_v)) bias_v = std.math.copysign(bf16Value(0x7F7F), mm.lo);
                        var scale_bits: u16 = if (bounds_ok) blk: {
                            const span_f64 = (@as(f64, mm.hi) - @as(f64, mm.lo)) / @as(f64, maxq);
                            const max_s_f64 = @as(f64, std.math.floatMax(f32)) / @as(f64, maxq);
                            const clamped: f32 = @floatCast(@min(span_f64, max_s_f64));
                            var sb = bf16Bits(clamped);
                            // Step down if BF16 round-to-nearest-even pushed maxq * scale (+ bias) past f32 max.
                            while (sb > 0 and (!std.math.isFinite(bf16Value(sb)) or !std.math.isFinite(maxq * bf16Value(sb)) or !std.math.isFinite(maxq * bf16Value(sb) + bias_v))) {
                                sb -= 1;
                            }
                            break :blk sb;
                        } else bf16Bits(1.0);
                        if (bf16Value(scale_bits) == 0) scale_bits = bf16Bits(1.0);
                        self.r.scales[gi * groups + grp] = scale_bits;
                        self.r.biases[gi * groups + grp] = bf16Bits(bias_v);
                    }
                    const scale = bf16Value(self.r.scales[gi * groups + grp]);
                    const bias = bf16Value(self.r.biases[gi * groups + grp]);
                    const diff = row[j] - bias;
                    const ratio = if (std.math.isFinite(diff))
                        diff / scale
                    else
                        @as(f32, @floatCast((@as(f64, row[j]) - @as(f64, bias)) / @as(f64, scale)));
                    const q = if (std.math.isFinite(ratio)) std.math.clamp(roundEven(ratio), 0, maxq) else 0;
                    const deq = q * scale + bias;
                    self.r.codes[gi * n_in + j] = @intFromFloat(q);
                    const e = (row[j] - deq) / u[j * in + j];
                    const urow = u[j * in ..][0..in];
                    feedbackRow(row, urow, j + 1, b1, e);
                    row_err[j - b0] = e;
                    row[j] = deq;
                }
            }
            if (b1 < in) {
                if (comptime builtin.os.tag == .macos) {
                    // AMX-accelerated BLAS: ws[0..rows, b1..] -= errs[0..rows, 0..b1-b0] @ U[b0..b1, b1..].
                    cblas_sgemm(
                        cblas_row_major,
                        cblas_no_trans,
                        cblas_no_trans,
                        @intCast(rows),
                        @intCast(in - b1),
                        @intCast(b1 - b0),
                        -1.0,
                        errs.ptr,
                        @intCast(block),
                        u.ptr + b0 * in + b1,
                        @intCast(in),
                        1.0,
                        ws.ptr + b1,
                        @intCast(n_in),
                    );
                } else {
                    // The block's errors reach every later column: row -= errs @ U[b0..b1, b1..], each product summed
                    // in k order before the one subtraction; a row of U serves the whole tile.
                    propagateBlock(acc, ws, errs, u, in, b0, b1, rows, n_in);
                }
            }
        }
        for (0..rows) |i| {
            const gi = r0 + i;
            materializeDeq(self.r.deq[gi * in ..][0..in], self.r.codes[gi * in ..][0..in], self.r.scales[gi * groups ..][0..groups], self.r.biases[gi * groups ..][0..groups], in, g);
        }
    }
};

const lanes = 8;
const Lanes = @Vector(lanes, f32);
const Codes = @Vector(lanes, u8);

inline fn minMaxSlice(slice: []const f32) struct { lo: f32, hi: f32 } {
    var lo = slice[0];
    var hi = slice[0];
    var i: usize = 0;
    if (slice.len >= lanes) {
        var lo_v: Lanes = slice[0..lanes].*;
        var hi_v: Lanes = lo_v;
        i = lanes;
        while (i + lanes <= slice.len) : (i += lanes) {
            const v: Lanes = slice[i..][0..lanes].*;
            lo_v = @min(lo_v, v);
            hi_v = @max(hi_v, v);
        }
        lo = @reduce(.Min, lo_v);
        hi = @reduce(.Max, hi_v);
    }
    while (i < slice.len) : (i += 1) {
        lo = @min(lo, slice[i]);
        hi = @max(hi, slice[i]);
    }
    return .{ .lo = lo, .hi = hi };
}

/// `row[c] -= e * urow[c]` for `c` in `lo..hi`: eight columns per vector, the same separate multiply-then-
/// subtract rounding as the scalar loop.
inline fn feedbackRow(row: []f32, urow: []const f32, lo: usize, hi: usize, e: f32) void {
    const ev: Lanes = @splat(e);
    var c = lo;
    while (c + lanes <= hi) : (c += lanes) {
        const uv: Lanes = urow[c..][0..lanes].*;
        row[c..][0..lanes].* = @as(Lanes, row[c..][0..lanes].*) - ev * uv;
    }
    while (c < hi) : (c += 1) row[c] -= e * urow[c];
}

/// `ws[i, b1..] -= sum_k errs[i, k] * u[k, b1..]` for the whole row tile: eight columns per vector, the same
/// k order and the same separate multiply-then-add rounding as the scalar loop.
fn propagateBlock(acc: []f32, ws: []f32, errs: []const f32, u: []const f32, in: usize, b0: usize, b1: usize, rows: usize, n_in: usize) void {
    const width = in - b1;
    for (0..rows) |i| @memset(acc[i * n_in ..][0..width], 0);
    for (b0..b1) |k| {
        const urow = u[k * in + b1 ..][0..width];
        for (0..rows) |i| {
            const e: Lanes = @splat(errs[i * block + (k - b0)]);
            const dst = acc[i * n_in ..][0..width];
            var c: usize = 0;
            while (c + lanes <= width) : (c += lanes) {
                const uv: Lanes = urow[c..][0..lanes].*;
                dst[c..][0..lanes].* = @as(Lanes, dst[c..][0..lanes].*) + e * uv;
            }
            while (c < width) : (c += 1) dst[c] += e[0] * urow[c];
        }
    }
    for (0..rows) |i| {
        const dst = ws[i * n_in + b1 ..][0..width];
        const src = acc[i * n_in ..][0..width];
        var c: usize = 0;
        while (c + lanes <= width) : (c += lanes) {
            dst[c..][0..lanes].* = @as(Lanes, dst[c..][0..lanes].*) - @as(Lanes, src[c..][0..lanes].*);
        }
        while (c < width) : (c += 1) dst[c] -= src[c];
    }
}

/// `deq[c] = codes[c] * scale(c / g) + bias(c / g)` with the group's scale and bias hoisted into splats and
/// eight codes converted at once; each lane keeps the scalar multiply-then-add rounding.
fn materializeDeq(deq: []f32, codes: []const u8, scales: []const u16, biases: []const u16, in: usize, g: usize) void {
    var c: usize = 0;
    while (c < in) {
        const grp = c / g;
        const s: Lanes = @splat(bf16Value(scales[grp]));
        const b: Lanes = @splat(bf16Value(biases[grp]));
        const end = @min(c + g, in);
        while (c + lanes <= end) : (c += lanes) {
            const q: Codes = codes[c..][0..lanes].*;
            const qf: Lanes = @floatFromInt(q);
            deq[c..][0..lanes].* = qf * s + b;
        }
        while (c < end) : (c += 1) deq[c] = @as(f32, @floatFromInt(codes[c])) * s[0] + b[0];
    }
}

fn roundEven(x: f32) f32 {
    const r = @round(x);
    if (@abs(x - @trunc(x)) == 0.5) return 2 * @round(x / 2);
    return r;
}

/// Round to nearest even bf16, as an f32.
fn bf16Round(x: f32) f32 {
    return bf16Value(bf16Bits(x));
}

fn bf16Bits(x: f32) u16 {
    if (std.math.isNan(x)) return 0x7FC0;
    const u: u32 = @bitCast(x);
    return @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

fn bf16Value(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// tr(E H E') / tr(W H W') with E = deq - w: the error the input Gram `h` weighs, relative to the weight's.
pub fn relErr(deq: []const f32, w: []const f32, h: []const f32, out: usize, in: usize) f64 {
    const F32x4 = @Vector(4, f32);
    const F64x4 = @Vector(4, f64);
    var num: f64 = 0;
    var den: f64 = 0;
    const e = std.heap.page_allocator.alloc(f64, in) catch return std.math.nan(f64);
    defer std.heap.page_allocator.free(e);
    for (0..out) |r| {
        const dr = deq[r * in ..][0..in];
        const wr = w[r * in ..][0..in];
        var j: usize = 0;
        while (j + 4 <= in) : (j += 4) {
            const dv: F64x4 = @floatCast(@as(F32x4, dr[j..][0..4].*));
            const wv: F64x4 = @floatCast(@as(F32x4, wr[j..][0..4].*));
            e[j..][0..4].* = dv - wv;
        }
        while (j < in) : (j += 1) e[j] = @as(f64, dr[j]) - wr[j];
        for (0..in) |i| {
            var se_v: F64x4 = @splat(0);
            var sw_v: F64x4 = @splat(0);
            const hr = h[i * in ..][0..in];
            var k: usize = 0;
            while (k + 4 <= in) : (k += 4) {
                const hv: F64x4 = @floatCast(@as(F32x4, hr[k..][0..4].*));
                const ev: F64x4 = e[k..][0..4].*;
                const wv: F64x4 = @floatCast(@as(F32x4, wr[k..][0..4].*));
                se_v += hv * ev;
                sw_v += hv * wv;
            }
            var se: f64 = @reduce(.Add, se_v);
            var sw: f64 = @reduce(.Add, sw_v);
            while (k < in) : (k += 1) {
                se += @as(f64, hr[k]) * e[k];
                sw += @as(f64, hr[k]) * wr[k];
            }
            num += e[i] * se;
            den += @as(f64, wr[i]) * sw;
        }
    }
    return num / den;
}

const st = @import("../core/safetensors.zig");
const fixture = @import("../core/safetensors.zig").gptq;

fn gramOf(allocator: std.mem.Allocator, x: []const f32, rows: usize, n: usize) ![]f32 {
    const h = try allocator.alloc(f32, n * n);
    if (comptime builtin.os.tag == .macos) {
        const blas = struct {
            extern "c" fn cblas_dsyrk(order: c_int, uplo: c_int, transpose: c_int, n: c_int, k: c_int, alpha: f64, a: [*]const f64, lda: c_int, beta: f64, c: [*]f64, ldc: c_int) void;
        };
        const x64 = try allocator.alloc(f64, rows * n);
        defer allocator.free(x64);
        for (x64, x) |*dst, v| dst.* = v;
        const h64 = try allocator.alloc(f64, n * n);
        defer allocator.free(h64);
        blas.cblas_dsyrk(101, 122, 112, @intCast(n), @intCast(rows), 1.0 / @as(f64, @floatFromInt(rows)), x64.ptr, @intCast(n), 0.0, h64.ptr, @intCast(n));
        for (0..n) |a| for (0..a + 1) |b| {
            const vf: f32 = @floatCast(h64[a * n + b]);
            h[a * n + b] = vf;
            h[b * n + a] = vf;
        };
        return h;
    }
    for (0..n) |a| for (a..n) |b| {
        var s: f64 = 0;
        for (0..rows) |i| s += @as(f64, x[i * n + a]) * x[i * n + b];
        const vf: f32 = @floatCast(s / @as(f64, @floatFromInt(rows)));
        h[a * n + b] = vf;
        h[b * n + a] = vf;
    };
    return h;
}

// The reference's GPTQ on the same deterministic (X, W), with a dead input column, at group 64 and 32: it solves in
// float32 LAPACK and BLAS and this factor in float64, and every code, scale and bias still agrees.
test "gptq: rounds a deterministic case as the reference GPTQ does" {
    const t = std.testing;
    var file = try st.parse(t.allocator, fixture);
    defer file.deinit(t.allocator);
    const x = st.slice(f32, file.tensors.get("x").?);
    const w = st.slice(f32, file.tensors.get("w").?);
    const rows = 500;
    const in = 192;
    const out = 12;
    const h = try gramOf(t.allocator, x, rows, in);
    defer t.allocator.free(h);
    var f = try Factor.init(t.allocator, null, h, in);
    defer f.deinit(t.allocator);
    try t.expect(f.dead[70]);
    for ([_]usize{ 64, 32 }) |group| {
        var name: [16]u8 = undefined;
        var r = try quantizeRows(t.allocator, null, w, out, in, &f, .{ .bits = 8, .group = group });
        defer r.deinit(t.allocator);
        const want_q = st.slice(u8, file.tensors.get(try std.fmt.bufPrint(&name, "q{d}", .{group})).?);
        const want_s = st.slice(u16, file.tensors.get(try std.fmt.bufPrint(&name, "s{d}", .{group})).?);
        const want_b = st.slice(u16, file.tensors.get(try std.fmt.bufPrint(&name, "b{d}", .{group})).?);
        const want_d = st.slice(f32, file.tensors.get(try std.fmt.bufPrint(&name, "deq{d}", .{group})).?);
        const want_c = st.slice(u32, file.tensors.get(try std.fmt.bufPrint(&name, "codes{d}", .{group})).?);
        try t.expectEqualSlices(u8, want_q, r.codes);
        try t.expectEqualSlices(u16, want_s, r.scales);
        try t.expectEqualSlices(u16, want_b, r.biases);
        try t.expectEqualSlices(f32, want_d, r.deq);
        const words = try r.packed32(t.allocator, 8);
        defer t.allocator.free(words);
        try t.expectEqualSlices(u32, want_c, words);
    }
}

test "gptq: with an identity Gram every column rounds to its nearest grid point" {
    const t = std.testing;
    const in = 128;
    const out = 5;
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    const w = try t.allocator.alloc(f32, out * in);
    defer t.allocator.free(w);
    for (w) |*v| v.* = rnd.floatNorm(f32);
    const h = try t.allocator.alloc(f32, in * in);
    defer t.allocator.free(h);
    @memset(h, 0);
    for (0..in) |i| h[i * in + i] = 1;
    var f = try Factor.init(t.allocator, null, h, in);
    defer f.deinit(t.allocator);
    var r = try quantizeRows(t.allocator, null, w, out, in, &f, .{ .bits = 4, .group = 32 });
    defer r.deinit(t.allocator);
    for (0..out) |row| for (0..in) |c| {
        const grp = row * (in / 32) + c / 32;
        const s = bf16Value(r.scales[grp]);
        const b = bf16Value(r.biases[grp]);
        const want = std.math.clamp(roundEven((w[row * in + c] - b) / s), 0, 15);
        try t.expectEqual(want, @as(f32, @floatFromInt(r.codes[row * in + c])));
    };
}

test "gptq: a pool rounds and factors to the same bytes as one thread" {
    const t = std.testing;
    const in = 320;
    const out = 21;
    var prng = std.Random.DefaultPrng.init(4);
    const rnd = prng.random();
    const x = try t.allocator.alloc(f32, 700 * in);
    defer t.allocator.free(x);
    for (x) |*v| v.* = rnd.floatNorm(f32);
    const w = try t.allocator.alloc(f32, out * in);
    defer t.allocator.free(w);
    for (w) |*v| v.* = rnd.floatNorm(f32) * 0.05;
    const h = try gramOf(t.allocator, x, 700, in);
    defer t.allocator.free(h);
    const pool = try pool_mod.Pool.init(t.allocator, 5);
    defer pool.deinit();
    var f1 = try Factor.init(t.allocator, null, h, in);
    defer f1.deinit(t.allocator);
    var f2 = try Factor.init(t.allocator, pool, h, in);
    defer f2.deinit(t.allocator);
    try t.expectEqualSlices(f32, f1.u, f2.u);
    var r1 = try quantizeRows(t.allocator, null, w, out, in, &f1, .{ .bits = 8, .group = 64 });
    defer r1.deinit(t.allocator);
    var r2 = try quantizeRows(t.allocator, pool, w, out, in, &f2, .{ .bits = 8, .group = 64 });
    defer r2.deinit(t.allocator);
    try t.expectEqualSlices(u8, r1.codes, r2.codes);
    try t.expectEqualSlices(f32, r1.deq, r2.deq);
    try t.expect(relErr(r1.deq, w, h, out, in) < 1e-3);
}

test "gptq: the eight-lane intra-block feedback equals the scalar loop bit for bit" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(71);
    const r = prng.random();
    const sizes = [_]usize{ 128, 256, 384, 512, 640, 1024, 2304 };
    for (sizes) |in| {
        const u = try t.allocator.alloc(f32, in * in);
        defer t.allocator.free(u);
        const want = try t.allocator.alloc(f32, in);
        defer t.allocator.free(want);
        const got = try t.allocator.alloc(f32, in);
        defer t.allocator.free(got);
        for (want) |*v| v.* = r.floatNorm(f32);
        @memcpy(got, want);
        if (in <= 512) {
            for (u) |*v| v.* = r.floatNorm(f32);
            var b0: usize = 0;
            while (b0 < in) : (b0 += block) {
                const b1 = @min(b0 + block, in);
                for (b0..b1) |j| {
                    const e = want[j] * 0.125;
                    const urow = u[j * in ..][0..in];
                    for (j + 1..b1) |c| want[c] -= e * urow[c];
                    feedbackRow(got, urow, j + 1, b1, e);
                    for (want[j + 1 .. b1], got[j + 1 .. b1]) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
                }
                for (want, got) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
            }
        } else {
            // Cover first, middle, and final blocks at large strides (640, 1024, 2304) without 5.3M PRNG fills.
            const b0s = [_]usize{ 0, ((in / 2) / block) * block, ((in - 1) / block) * block };
            for (b0s) |b0| {
                const b1 = @min(b0 + block, in);
                for (b0..b1) |j| {
                    const urow = u[j * in ..][0..in];
                    for (urow[j + 1 .. b1]) |*v| v.* = r.floatNorm(f32);
                    const e = want[j] * 0.125;
                    for (j + 1..b1) |c| want[c] -= e * urow[c];
                    feedbackRow(got, urow, j + 1, b1, e);
                    for (want[j + 1 .. b1], got[j + 1 .. b1]) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
                }
                for (want, got) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
            }
        }
    }
}

test "gptq: the eight-lane intra-block feedback keeps NaN, Inf, subnormals and signed zeros" {
    const t = std.testing;
    const in = 384;
    const u = try t.allocator.alloc(f32, in * in);
    defer t.allocator.free(u);
    const want = try t.allocator.alloc(f32, in);
    defer t.allocator.free(want);
    const got = try t.allocator.alloc(f32, in);
    defer t.allocator.free(got);
    const specials = [_]f32{
        0.0,               -0.0,               std.math.floatMin(f32), std.math.floatTrueMin(f32),
        1e-38,             -1e-38,             std.math.floatMax(f32), -std.math.floatMax(f32),
        std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32),      1.0,
        -1.0,              0.5,                -0.5,                   3.0,
    };
    for (u, 0..) |*v, i| v.* = specials[i % specials.len];
    for (want, 0..) |*v, i| v.* = specials[(i + 3) % specials.len];
    @memcpy(got, want);
    for (0..block) |j| {
        const e = want[j] * 0.125;
        const urow = u[j * in ..][0..in];
        for (j + 1..block) |c| want[c] -= e * urow[c];
        feedbackRow(got, urow, j + 1, block, e);
    }
    for (want, got) |x, y| {
        if (std.math.isNan(x) and std.math.isNan(y)) continue;
        try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

test "gptq: the eight-lane block propagation equals the scalar accumulation bit for bit" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(72);
    const r = prng.random();
    const sizes = [_]usize{ 128, 256, 384, 512, 640, 1024, 2304 };
    for (sizes) |in| {
        const u = try t.allocator.alloc(f32, in * in);
        defer t.allocator.free(u);
        const errs = try t.allocator.alloc(f32, row_tile * block);
        defer t.allocator.free(errs);
        const acc = try t.allocator.alloc(f32, row_tile * in);
        defer t.allocator.free(acc);
        const want = try t.allocator.alloc(f32, row_tile * in);
        defer t.allocator.free(want);
        const got = try t.allocator.alloc(f32, row_tile * in);
        defer t.allocator.free(got);
        for (errs) |*v| v.* = r.floatNorm(f32);
        for (want) |*v| v.* = r.floatNorm(f32);
        @memcpy(got, want);
        if (in <= 512) {
            for (u) |*v| v.* = r.floatNorm(f32);
            var b0: usize = 0;
            while (b0 < in) : (b0 += block) {
                const b1 = @min(b0 + block, in);
                if (b1 == in) break;
                const width = in - b1;
                for (0..row_tile) |i| @memset(acc[i * in ..][0..width], 0);
                for (b0..b1) |k| {
                    const urow = u[k * in + b1 ..][0..width];
                    for (0..row_tile) |i| {
                        const e = errs[i * block + (k - b0)];
                        for (acc[i * in ..][0..width], urow) |*x, uv| x.* += e * uv;
                    }
                }
                for (0..row_tile) |i| {
                    for (want[i * in + b1 ..][0..width], acc[i * in ..][0..width]) |*x, d| x.* -= d;
                }
                propagateBlock(acc, got, errs, u, in, b0, b1, row_tile, in);
                for (want, got) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
            }
        } else {
            const b0s = [_]usize{ 0, ((in / 2) / block) * block, ((in - block - 1) / block) * block };
            for (b0s) |b0| {
                const b1 = @min(b0 + block, in);
                if (b1 >= in) continue;
                const width = in - b1;
                for (b0..b1) |k| {
                    for (u[k * in + b1 ..][0..width]) |*v| v.* = r.floatNorm(f32);
                }
                for (0..row_tile) |i| @memset(acc[i * in ..][0..width], 0);
                for (b0..b1) |k| {
                    const urow = u[k * in + b1 ..][0..width];
                    for (0..row_tile) |i| {
                        const e = errs[i * block + (k - b0)];
                        for (acc[i * in ..][0..width], urow) |*x, uv| x.* += e * uv;
                    }
                }
                for (0..row_tile) |i| {
                    for (want[i * in + b1 ..][0..width], acc[i * in ..][0..width]) |*x, d| x.* -= d;
                }
                propagateBlock(acc, got, errs, u, in, b0, b1, row_tile, in);
                for (want, got) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
            }
        }
    }
}

test "gptq: the eight-lane dequantized weights equal the scalar materialization bit for bit" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(73);
    const r = prng.random();
    const cases = [_][3]usize{
        .{ 1, 8, 8 },      .{ 2, 16, 8 },       .{ 3, 32, 16 },   .{ 7, 64, 32 },    .{ 8, 128, 64 },
        .{ 15, 192, 32 },  .{ 16, 256, 128 },   .{ 17, 384, 64 }, .{ 31, 512, 128 }, .{ 33, 1024, 32 },
        .{ 64, 2304, 64 }, .{ 128, 5120, 128 },
    };
    for (cases) |c| {
        const out = c[0];
        const in = c[1];
        const g = c[2];
        const groups = in / g;
        const codes = try t.allocator.alloc(u8, out * in);
        defer t.allocator.free(codes);
        const scales = try t.allocator.alloc(u16, out * groups);
        defer t.allocator.free(scales);
        const biases = try t.allocator.alloc(u16, out * groups);
        defer t.allocator.free(biases);
        const want = try t.allocator.alloc(f32, out * in);
        defer t.allocator.free(want);
        const got = try t.allocator.alloc(f32, out * in);
        defer t.allocator.free(got);
        for (codes) |*v| v.* = r.int(u8);
        for (scales) |*v| {
            var bits: u16 = r.int(u16);
            if ((bits & 0x7F80) == 0x7F80) bits &= 0x807F;
            v.* = bits;
        }
        for (biases) |*v| {
            var bits: u16 = r.int(u16);
            if ((bits & 0x7F80) == 0x7F80) bits &= 0x807F;
            v.* = bits;
        }
        for (0..out) |i| for (0..in) |c2| {
            const grp = c2 / g;
            want[i * in + c2] = @as(f32, @floatFromInt(codes[i * in + c2])) * bf16Value(scales[i * groups + grp]) + bf16Value(biases[i * groups + grp]);
        };
        for (0..out) |i| materializeDeq(got[i * in ..][0..in], codes[i * in ..][0..in], scales[i * groups ..][0..groups], biases[i * groups ..][0..groups], in, g);
        for (want, got) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

test "gptq: the eight-lane dequantized weights keep Inf, NaN and signed-zero scales" {
    const t = std.testing;
    const out = 3;
    const in = 64;
    const g = 16;
    const groups = in / g;
    const codes = try t.allocator.alloc(u8, out * in);
    defer t.allocator.free(codes);
    const scales = try t.allocator.alloc(u16, out * groups);
    defer t.allocator.free(scales);
    const biases = try t.allocator.alloc(u16, out * groups);
    defer t.allocator.free(biases);
    const want = try t.allocator.alloc(f32, out * in);
    defer t.allocator.free(want);
    const got = try t.allocator.alloc(f32, out * in);
    defer t.allocator.free(got);
    const specials = [_]u16{
        0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x0001, 0x807F,
        0x7F7F, 0xFF7F, 0x3F80, 0xBF80, 0x0080, 0x8080, 0x7FFF, 0xFFFF,
    };
    for (codes, 0..) |*v, i| v.* = @truncate(i *% 37);
    for (scales, 0..) |*v, i| v.* = specials[i % specials.len];
    for (biases, 0..) |*v, i| v.* = specials[(i + 5) % specials.len];
    for (0..out) |i| for (0..in) |c2| {
        const grp = c2 / g;
        want[i * in + c2] = @as(f32, @floatFromInt(codes[i * in + c2])) * bf16Value(scales[i * groups + grp]) + bf16Value(biases[i * groups + grp]);
    };
    for (0..out) |i| materializeDeq(got[i * in ..][0..in], codes[i * in ..][0..in], scales[i * groups ..][0..groups], biases[i * groups ..][0..groups], in, g);
    for (want, got) |x, y| {
        if (std.math.isNan(x) and std.math.isNan(y)) continue;
        try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

// `propagateBlock` runs eight columns per vector and finishes the rest one at a time: a width that is not a
// multiple of eight must still match the scalar accumulation bit for bit.
test "gptq: the eight-lane block propagation matches the scalar tail at odd widths" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(74);
    const r = prng.random();
    // in = 128 + width, so the last block leaves a width of 1..15 columns.
    const widths = [_]usize{ 1, 2, 3, 7, 8, 9, 12, 13, 15 };
    for (widths) |width| {
        const in = block + width;
        const u = try t.allocator.alloc(f32, in * in);
        defer t.allocator.free(u);
        const errs = try t.allocator.alloc(f32, row_tile * block);
        defer t.allocator.free(errs);
        const acc = try t.allocator.alloc(f32, row_tile * in);
        defer t.allocator.free(acc);
        const want = try t.allocator.alloc(f32, row_tile * in);
        defer t.allocator.free(want);
        const got = try t.allocator.alloc(f32, row_tile * in);
        defer t.allocator.free(got);
        for (u) |*v| v.* = r.floatNorm(f32);
        for (errs) |*v| v.* = r.floatNorm(f32);
        for (want) |*v| v.* = r.floatNorm(f32);
        @memcpy(got, want);
        const b0: usize = 0;
        const b1: usize = block;
        for (0..row_tile) |i| @memset(acc[i * in ..][0..width], 0);
        for (b0..b1) |k| {
            const urow = u[k * in + b1 ..][0..width];
            for (0..row_tile) |i| {
                const e = errs[i * block + (k - b0)];
                for (acc[i * in ..][0..width], urow) |*x, uv| x.* += e * uv;
            }
        }
        for (0..row_tile) |i| {
            for (want[i * in + b1 ..][0..width], acc[i * in ..][0..width]) |*x, d| x.* -= d;
        }
        propagateBlock(acc, got, errs, u, in, b0, b1, row_tile, in);
        for (want, got) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

// `materializeDeq` runs eight codes per vector and finishes the rest one at a time: a group whose length is not a
// multiple of eight, and a last group shorter than `g`, must both match the scalar materialization.
test "gptq: the eight-lane dequantized weights match the scalar tail at odd group lengths" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(75);
    const r = prng.random();
    const cases = [_][3]usize{
        .{ 1, 13, 8 },    .{ 2, 15, 8 },   .{ 3, 17, 8 },  .{ 5, 31, 16 },
        .{ 7, 33, 16 },   .{ 9, 63, 32 },  .{ 4, 65, 64 }, .{ 11, 127, 64 },
        .{ 6, 129, 128 }, .{ 3, 200, 64 },
    };
    for (cases) |c| {
        const out = c[0];
        const in = c[1];
        const g = c[2];
        const groups = (in + g - 1) / g;
        const codes = try t.allocator.alloc(u8, out * in);
        defer t.allocator.free(codes);
        const scales = try t.allocator.alloc(u16, out * groups);
        defer t.allocator.free(scales);
        const biases = try t.allocator.alloc(u16, out * groups);
        defer t.allocator.free(biases);
        const want = try t.allocator.alloc(f32, out * in);
        defer t.allocator.free(want);
        const got = try t.allocator.alloc(f32, out * in);
        defer t.allocator.free(got);
        for (codes) |*v| v.* = r.int(u8);
        for (scales) |*v| {
            var bits: u16 = r.int(u16);
            if ((bits & 0x7F80) == 0x7F80) bits &= 0x807F;
            v.* = bits;
        }
        for (biases) |*v| {
            var bits: u16 = r.int(u16);
            if ((bits & 0x7F80) == 0x7F80) bits &= 0x807F;
            v.* = bits;
        }
        for (0..out) |i| for (0..in) |c2| {
            const grp = c2 / g;
            want[i * in + c2] = @as(f32, @floatFromInt(codes[i * in + c2])) * bf16Value(scales[i * groups + grp]) + bf16Value(biases[i * groups + grp]);
        };
        for (0..out) |i| materializeDeq(got[i * in ..][0..in], codes[i * in ..][0..in], scales[i * groups ..][0..groups], biases[i * groups ..][0..groups], in, g);
        for (want, got) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

test "gptq: vectorized packed32, minMaxSlice, and relErr match scalar across edge lengths and specials" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(0x6970_7471);
    const rnd = prng.random();

    // 1. packed32 across bits = 1, 2, 4, 8 and word counts 0, 1, 2, 3, 4, 5, 7, 8, 9, 17.
    for ([_]u8{ 1, 2, 4, 8 }) |bits| {
        const per: usize = 32 / @as(usize, bits);
        const mask: u8 = @intCast((@as(u32, 1) << @intCast(bits)) - 1);
        for ([_]usize{ 0, 1, 2, 3, 4, 5, 7, 8, 9, 17 }) |words| {
            const codes = try t.allocator.alloc(u8, words * per);
            defer t.allocator.free(codes);
            for (codes) |*c| c.* = rnd.int(u8) & mask;
            const dummy = Rounded{ .codes = codes, .scales = &.{}, .biases = &.{}, .deq = &.{} };
            const got = try dummy.packed32(t.allocator, bits);
            defer t.allocator.free(got);
            try t.expectEqual(words, got.len);
            for (got, 0..) |g, wi| {
                var want: u32 = 0;
                for (0..per) |s| want |= @as(u32, codes[wi * per + s]) << @intCast(s * bits);
                try t.expectEqual(want, g);
            }
        }
    }

    // 2. minMaxSlice across sub-vector, exact, odd tails, and min/max at every lane position.
    for ([_]usize{ 1, 2, 3, 7, 8, 9, 15, 16, 17, 32, 64, 65 }) |len| {
        const buf = try t.allocator.alloc(f32, len);
        defer t.allocator.free(buf);
        for (buf) |*v| v.* = rnd.floatNorm(f32);
        // Place extreme min/max in every position (bounded to keep test fast).
        const probes = @min(len, 17);
        for (0..probes) |pos| {
            const idx = (pos * 7) % len;
            const saved = buf[idx];
            buf[idx] = -1000.0;
            const mm1 = minMaxSlice(buf);
            var lo1 = buf[0];
            var hi1 = buf[0];
            for (buf) |v| {
                lo1 = @min(lo1, v);
                hi1 = @max(hi1, v);
            }
            try t.expectEqual(@as(u32, @bitCast(lo1)), @as(u32, @bitCast(mm1.lo)));
            try t.expectEqual(@as(u32, @bitCast(hi1)), @as(u32, @bitCast(mm1.hi)));
            buf[idx] = 1000.0;
            const mm2 = minMaxSlice(buf);
            var lo2 = buf[0];
            var hi2 = buf[0];
            for (buf) |v| {
                lo2 = @min(lo2, v);
                hi2 = @max(hi2, v);
            }
            try t.expectEqual(@as(u32, @bitCast(lo2)), @as(u32, @bitCast(mm2.lo)));
            try t.expectEqual(@as(u32, @bitCast(hi2)), @as(u32, @bitCast(mm2.hi)));
            buf[idx] = saved;
        }
    }

    // 3. relErr parity against scalar f64 loop across sub-vector, exact, and odd `in`.
    for ([_]usize{ 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33 }) |in_dim| {
        const out_dim: usize = 3;
        const w = try t.allocator.alloc(f32, out_dim * in_dim);
        defer t.allocator.free(w);
        const deq = try t.allocator.alloc(f32, out_dim * in_dim);
        defer t.allocator.free(deq);
        const h = try t.allocator.alloc(f32, in_dim * in_dim);
        defer t.allocator.free(h);
        for (w) |*v| v.* = rnd.floatNorm(f32);
        for (deq, w) |*d, v| d.* = v + rnd.floatNorm(f32) * 0.05;
        for (0..in_dim) |i| for (0..in_dim) |j| {
            h[i * in_dim + j] = if (i == j) 2.0 + rnd.float(f32) else 0.05 * rnd.floatNorm(f32);
        };
        const got = relErr(deq, w, h, out_dim, in_dim);
        var num: f64 = 0;
        var den: f64 = 0;
        const e_buf = try t.allocator.alloc(f64, in_dim);
        defer t.allocator.free(e_buf);
        for (0..out_dim) |r| {
            const dr = deq[r * in_dim ..][0..in_dim];
            const wr = w[r * in_dim ..][0..in_dim];
            for (e_buf, dr, wr) |*o, d, x| o.* = @as(f64, d) - x;
            for (0..in_dim) |i| {
                var se: f64 = 0;
                var sw: f64 = 0;
                for (h[i * in_dim ..][0..in_dim], e_buf, wr) |hv, ev, wv| {
                    se += @as(f64, hv) * ev;
                    sw += @as(f64, hv) * @as(f64, wv);
                }
                num += e_buf[i] * se;
                den += @as(f64, wr[i]) * sw;
            }
        }
        try t.expectApproxEqRel(num / den, got, 1e-13);
    }
}

test "gptq: Factor.init rejects non-PD matrices and matches choleskyLower reference" {
    const t = std.testing;
    // 1. Non-positive-definite matrix must return GptqNotPositiveDefinite.
    const bad_h = [_]f32{
        1.0, 2.0,
        2.0, 1.0,
    };
    try expectError(error.GptqNotPositiveDefinite, Factor.init(t.allocator, null, &bad_h, 2));

    // 2. Verify U^T U = H_damped^{-1} on a 64x64 random Gram with a dead column.
    var prng = std.Random.DefaultPrng.init(0xFAC7_0064);
    const rnd = prng.random();
    const n: usize = 64;
    const x = try t.allocator.alloc(f32, 200 * n);
    defer t.allocator.free(x);
    for (x, 0..) |*v, idx| v.* = if (idx % n == 17) 0 else rnd.floatNorm(f32);
    const h = try gramOf(t.allocator, x, 200, n);
    defer t.allocator.free(h);
    var f = try Factor.init(t.allocator, null, h, n);
    defer f.deinit(t.allocator);
    try t.expect(f.dead[17]);

    var live_sum: f64 = 0;
    var live_count: usize = 0;
    for (0..n) |i| {
        const d = h[i * n + i];
        if (d > 0) {
            live_sum += d;
            live_count += 1;
        }
    }
    const dead_fill: f32 = if (live_count > 0) @floatCast(live_sum / @as(f64, @floatFromInt(live_count))) else 1.0;
    var hd_sum: f64 = 0;
    var hd: [n]f32 = undefined;
    for (0..n) |i| {
        hd[i] = if (f.dead[i]) dead_fill else h[i * n + i];
        hd_sum += hd[i];
    }
    const ridge: f32 = damp * @as(f32, @floatCast(hd_sum / @as(f64, @floatFromInt(n))));
    // Check (U^T U) * H_damped ≈ I.
    var hinv: [n * n]f64 = @splat(0);
    for (0..n) |i| for (0..n) |j| {
        var s: f64 = 0;
        for (0..@min(i, j) + 1) |k| s += @as(f64, f.u[k * n + i]) * @as(f64, f.u[k * n + j]);
        hinv[i * n + j] = s;
    };
    for (0..n) |i| for (0..n) |j| {
        var prod: f64 = 0;
        for (0..n) |k| {
            const hk: f64 = if (k == j) @as(f64, hd[j] + ridge) else @as(f64, h[k * n + j]);
            prod += hinv[i * n + k] * hk;
        }
        const want: f64 = if (i == j) 1.0 else 0.0;
        try t.expectApproxEqAbs(want, prod, 1e-4);
    };
}

test "gptq: flipped triangle casts preserve scalar bits on ragged rows" {
    const src = [_]f64{ 0, -0.0, 1.0000000596046448, -3.125, 1e-40, 1e-20, 12.9, -0.0, 1.0 };
    var narrow: [src.len]f32 = undefined;
    var wide: [src.len]f64 = undefined;
    for (0..src.len + 1) |n| {
        reverseCast(f32, f64, narrow[0..n], src[0..n]);
        reverseCast(f64, f32, wide[0..n], narrow[0..n]);
        for (0..n) |i| {
            const v: f32 = @floatCast(src[i]);
            try std.testing.expectEqual(@as(u32, @bitCast(v)), @as(u32, @bitCast(narrow[n - i - 1])));
            try std.testing.expectEqual(@as(u64, @bitCast(@as(f64, v))), @as(u64, @bitCast(wide[i])));
        }
    }
}

// Regression witness for `LdlqFisherInvariance.lean` (`dead_channel_fix_restores_invariance`, `gptq_scale_invariant`).
test "gptq: dead-diagonal Factor.init and quantizeRows are scale-invariant across c = 1e-4, 1.0, 1e4" {
    const t = std.testing;
    const in: usize = 128;
    const out: usize = 8;
    var prng = std.Random.DefaultPrng.init(0x6970_DEAD);
    const rnd = prng.random();

    const samples: usize = 256;
    const x = try t.allocator.alloc(f32, samples * in);
    defer t.allocator.free(x);
    for (0..samples) |row| for (0..in) |col| {
        x[row * in + col] = if (col == 0 or col == 37) 0 else rnd.floatNorm(f32) * 0.5;
    };
    const h_base = try gramOf(t.allocator, x, samples, in);
    defer t.allocator.free(h_base);
    try t.expectEqual(@as(f32, 0.0), h_base[0]);
    try t.expectEqual(@as(f32, 0.0), h_base[37 * in + 37]);

    const w = try t.allocator.alloc(f32, out * in);
    defer t.allocator.free(w);
    for (w) |*v| v.* = rnd.floatNorm(f32) * 0.1;

    var f_ref = try Factor.init(t.allocator, null, h_base, in);
    defer f_ref.deinit(t.allocator);
    try t.expect(f_ref.dead[0] and f_ref.dead[37]);
    var r_ref = try quantizeRows(t.allocator, null, w, out, in, &f_ref, .{ .bits = 4, .group = 64 });
    defer r_ref.deinit(t.allocator);

    for ([_]f32{ 1e-4, 1.0, 1e4 }) |c| {
        const h_scaled = try t.allocator.alloc(f32, in * in);
        defer t.allocator.free(h_scaled);
        for (h_scaled, h_base) |*dst, src| dst.* = src * c;

        var f_got = try Factor.init(t.allocator, null, h_scaled, in);
        defer f_got.deinit(t.allocator);
        try t.expectEqualSlices(bool, f_ref.dead, f_got.dead);
        // Normalized GPTQ feedback U[j, k] / U[j, j] must be invariant to c.
        for (0..in) |j| {
            const d_ref = f_ref.u[j * in + j];
            const d_got = f_got.u[j * in + j];
            for (j..in) |k| {
                try t.expectApproxEqAbs(f_ref.u[j * in + k] / d_ref, f_got.u[j * in + k] / d_got, 1e-5);
            }
        }
        var r_got = try quantizeRows(t.allocator, null, w, out, in, &f_got, .{ .bits = 4, .group = 64 });
        defer r_got.deinit(t.allocator);
        try t.expectEqualSlices(u8, r_ref.codes, r_got.codes);
        try t.expectEqualSlices(u16, r_ref.scales, r_got.scales);
        try t.expectEqualSlices(u16, r_ref.biases, r_got.biases);
        try t.expectEqualSlices(f32, r_ref.deq, r_got.deq);
    }
}

test "splithunt2: gptq Factor.init rejects f32-overflowing ridge instead of returning u[i,i]==0 (parity with quantize.zig #1115)" {
    const t = std.testing;
    // Finite diagonal near floatMax(f32): hd[i] + ridge overflows f32 to +Inf, and macOS Accelerate
    // dpotrf_ + dtrtri_ both return info == 0 with m[i,i] = 0.0 -> u[i,i] == 0.0!
    // Calling quantizeRows with u[i,i] == 0.0 then divides by zero (gptq.zig:375), poisoning weights with NaN.
    const huge: f32 = 3.4e38;
    const h_ovf = [_]f32{ huge, 0.0, 0.0, huge };
    if (Factor.init(t.allocator, null, &h_ovf, 2)) |*f_bad| {
        var fb = f_bad.*;
        defer fb.deinit(t.allocator);
        return error.TestExpectedError;
    } else |err| {
        try t.expectEqual(error.GptqNotPositiveDefinite, err);
    }
}

test "splithunt3: gptq quantizeRows must not overflow (mm.hi - mm.lo) to +Inf scale and poison row with NaN" {
    const t = std.testing;
    // Two groups of 32 columns (in=64), identity Hessian (well-conditioned SPD).
    const in: usize = 64;
    const h = try t.allocator.alloc(f32, in * in);
    defer t.allocator.free(h);
    @memset(h, 0.0);
    for (0..in) |i| h[i * in + i] = 1.0;

    var f = try Factor.init(t.allocator, null, h, in);
    defer f.deinit(t.allocator);

    // Group 0 has finite weights spanning +-2^127 (mm.hi - mm.lo overflows f32 to +Inf -> bf16Round(+Inf) = +Inf ->
    // q = 0 -> deq = 0 * +Inf + bias = NaN -> e = NaN poisons feedback and group 1!).
    // Group 1 has ordinary finite weights 1.0.
    var w: [in]f32 = undefined;
    const max_ext: f32 = std.math.ldexp(@as(f32, 1.0), 127);
    for (0..32) |j| w[j] = if (j % 2 == 0) -max_ext else max_ext;
    for (32..64) |j| w[j] = 1.0;

    var r = try quantizeRows(t.allocator, null, &w, 1, in, &f, .{ .bits = 4, .group = 32 });
    defer r.deinit(t.allocator);
    for (r.scales) |sb| try t.expect(std.math.isFinite(bf16Value(sb)) and bf16Value(sb) > 0.0);
    for (r.biases) |bb| try t.expect(std.math.isFinite(bf16Value(bb)));
    for (r.deq) |v| try t.expect(std.math.isFinite(v));
}
