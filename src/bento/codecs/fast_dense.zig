//! Reusable FAST8, FAST6-G1 (EBCH12-C2K rotated block-128), and 2-bit scale-stream
//! quantization primitives shared across Bento packers.
const std = @import("std");
const Alloc = std.mem.Allocator;
const Bytes = []const u8;

pub const DenseCodec = enum { fast6_g1, fast8 };
pub const OutputCodec = enum { fast8, bf16, fast6_g1 };

pub const Accuracy = struct {
    signal: f64 = 0,
    noise: f64 = 0,
    max_abs_err: f64 = 0,

    pub fn add(self: *Accuracy, x: f64, y: f64) void {
        self.signal += x * x;
        self.noise += (x - y) * (x - y);
        self.max_abs_err = @max(self.max_abs_err, @abs(x - y));
    }

    pub fn sqnr(self: Accuracy) f64 {
        return if (self.noise == 0) std.math.inf(f64) else 10 * @log10(self.signal / self.noise);
    }
};

pub const Block = [128]f32;
pub const Vec = @Vector(128, f32);

pub fn quarters(n: usize) usize {
    return n / 4 + @as(usize, @intFromBool(n % 4 != 0));
}

pub fn shift2(i: usize) u3 {
    return @intCast((i % 4) * 2);
}

pub fn wordsForK(k: usize) usize {
    const g = k / 128;
    return 24 * g + 2 * quarters(g);
}

pub fn sm64Sign(k: usize) f32 {
    var z: u64 = @as(u64, k) +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z ^= z >> 31;
    return if ((z & 1) != 0) -1.0 else 1.0;
}

pub fn fwht(x: *Block) void {
    inline for (.{ 1, 2, 4, 8, 16, 32, 64 }) |stride| {
        const V = @Vector(stride, f32);
        var j: usize = 0;
        while (j < 128) : (j += 2 * stride) {
            const a: V = x[j..][0..stride].*;
            const b: V = x[j + stride ..][0..stride].*;
            x[j..][0..stride].* = a + b;
            x[j + stride ..][0..stride].* = a - b;
        }
    }
}

pub fn rotate(x: *const Block, base: usize) !Block {
    var y: Block = undefined;
    for (x, &y, 0..) |v, *out, i| out.* = v * sm64Sign(base + i);
    fwht(&y);
    const rot = @as(Vec, y) * @as(Vec, @splat(0.08838834764831845));
    if (!@reduce(.And, @abs(rot) < @as(Vec, @splat(std.math.inf(f32))))) return error.InvalidWeight;
    return rot;
}

/// One row. scales starts at the row's column in F16[G,N], stride is N.
pub fn encodeFast8(x: []const f32, codes: []i8, scales: []f16, stride: usize) !void {
    if (x.len == 0 or x.len % 128 != 0 or codes.len != x.len or stride == 0 or scales.len == 0 or (scales.len - 1) / stride < x.len / 128 - 1) return error.BadShape;
    for (0..x.len / 128) |g| {
        const v: Vec = try rotate(x[g * 128 ..][0..128], g * 128);
        const peak = @reduce(.Max, @abs(v));
        const sc: f16 = if (peak == 0) 0 else @floatCast(@max(peak / 127, 0x1p-14));
        if (!std.math.isFinite(sc)) return error.InvalidRange;
        scales[g * stride] = sc;
        // Adding 2^23 rounds positive magnitudes to nearest even in binary32.
        const z = v / @as(Vec, @splat(if (sc == 0) 1 else sc));
        const bias: Vec = @splat(0x1p23);
        const q = @min((@abs(z) + bias) - bias, @as(Vec, @splat(127)));
        codes[g * 128 ..][0..128].* = @as(@Vector(128, i8), @intFromFloat(@select(f32, z < @as(Vec, @splat(0)), -q, q)));
    }
}

// FAST6-V2-G1-EBCH12-C2K positive magnitudes before the E2 shift.
pub const base_pos = [4][64]u8{
    .{
        1,  1,  1,  2,  3,  3,  4,  5,  5,  6,  7,  8,  8,  9,  10, 11,
        12, 12, 13, 14, 15, 16, 17, 17, 18, 19, 20, 21, 22, 23, 24, 24,
        25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
        41, 42, 43, 44, 46, 47, 48, 50, 51, 53, 55, 58, 60, 64, 68, 76,
    },
    .{
        1,  1,  2,  2,  3,  4,  5,  5,  6,  7,  8,  9,  10, 11, 12, 13,
        14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
        30, 31, 32, 33, 34, 36, 37, 38, 39, 40, 41, 42, 44, 45, 46, 47,
        49, 50, 51, 53, 54, 56, 57, 59, 61, 63, 66, 68, 72, 76, 81, 90,
    },
    .{
        1,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
        16, 17, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 31, 32, 33, 35,
        36, 37, 38, 40, 41, 42, 44, 45, 46, 48, 49, 50, 52, 53, 55, 56,
        58, 59, 61, 63, 65, 66, 68, 70, 73, 75, 78, 81, 85, 90, 96, 107,
    },
    .{
        1,  1,  2,  3,  4,  5,  7,  8,  9,  10, 11, 13, 14,  15,  17,  18,
        19, 21, 22, 24, 25, 26, 28, 29, 31, 32, 34, 35, 37,  38,  40,  41,
        43, 44, 46, 47, 49, 50, 52, 54, 55, 57, 58, 60, 62,  63,  65,  67,
        69, 71, 73, 75, 77, 79, 81, 84, 87, 90, 93, 97, 101, 107, 115, 127,
    },
};

pub fn cosetBit(c: usize, i: usize) usize {
    const basis = [4]u128{
        0x66A5995A5569AA96A566A56696AA96AA,
        0x55FF9933A5F096C399CC550069C35AF0,
        0xCFFCCF035995596A65A965560C3F0CC0,
        0xAC5309F6CACA6F6FA35CF9063A3A6060,
    };
    var mask: u128 = 0;
    inline for (basis, 0..) |b, j| if (c & (1 << j) != 0) {
        mask ^= b;
    };
    return @intCast((mask >> @intCast(i)) & 1);
}

const cosets = blk: {
    @setEvalBranchQuota(100000);
    var table: [16]Block = undefined;
    for (&table, 0..) |*row, c| for (row, 0..) |*v, i| {
        v.* = if (cosetBit(c, i) == 0) 1 else -1;
    };
    break :blk table;
};

const Book = struct {
    // All midpoints are half integers. ceil(2*y) preserves strict > at ties.
    nearest: [255]f32,
    signed: [2][64]f32,

    fn init(s: usize) Book {
        var book: Book = undefined;
        var mags: [64]u8 = undefined;
        for (&mags, base_pos[s & 3]) |*dst, m| dst.* = m >> @intCast(s >> 2);
        var k: usize = 0;
        for (&book.nearest, 0..) |*v, i| {
            while (k < 63 and i > mags[k] + mags[k + 1]) k += 1;
            v.* = @floatFromInt(mags[k]);
        }
        for (&book.signed, 0..) |*row, p| for (0..32) |j| {
            row[32 + j] = @floatFromInt(mags[2 * j + p]);
            row[31 - j] = -@as(f32, @floatFromInt(mags[2 * j + (p ^ 1)]));
        };
        return book;
    }

    fn index(book: *const Book, p: usize, y: f32) usize {
        const mags = &book.signed[p];
        var idx: usize = 0;
        inline for (.{ 32, 16, 8, 4, 2, 1 }) |step| {
            if (y * 2 > mags[idx + step - 1] + mags[idx + step]) idx += step;
        }
        return idx;
    }
};

const books = blk: {
    @setEvalBranchQuota(50000);
    var table: [16]Book = undefined;
    for (&table, 0..) |*b, s| b.* = Book.init(s);
    break :blk table;
};

// Match the four sequential products per lane and adjacent-pair reduction.
fn treeSum(x: Block) f32 {
    var sums: [32]f32 = undefined;
    for (&sums, 0..) |*v, i| v.* = x[4 * i] + x[4 * i + 1] + x[4 * i + 2] + x[4 * i + 3];
    inline for (.{ 16, 8, 4, 2, 1 }) |n| for (0..n) |i| {
        sums[i] = sums[2 * i] + sums[2 * i + 1];
    };
    return sums[0];
}

fn fold4(x: [4]f32) f32 {
    return (x[0] + x[1]) + (x[2] + x[3]);
}

const Rank = struct { err: f32 = std.math.inf(f32), s: usize = 0 };

fn rankScale(v: Vec, sc: f32, all: bool) Rank {
    const y = @abs(v) * @as(Vec, @splat(1 / sc));
    const peak = @reduce(.Max, y);
    const lo: usize = if (all or peak > 34) 0 else if (peak > 17) 4 else 8;
    const hi: usize = if (all) 16 else if (peak > 68) 4 else lo + 8;
    const bins: [128]u8 = @as(@Vector(128, u8), @intFromFloat(@ceil(@min(y + y, @as(Vec, @splat(254))))));
    var best = Rank{};
    for (lo..hi) |s| {
        var q: Block = undefined;
        for (&q, bins) |*out, i| out.* = books[s].nearest[i];
        const d = @as(Vec, q) * @as(Vec, @splat(sc)) - @abs(v);
        const err = treeSum(d * d);
        if (err < best.err) best = .{ .err = err, .s = s };
    }
    return best;
}

fn fitRow(blocks: []const Block, peak: f32) f32 {
    const base = @max(peak / 127, 1e-20);
    var best: f32 = std.math.inf(f32);
    var scale: f32 = base;
    for ([_]f32{ 0.42, 0.52, 0.62, 0.72, 0.82, 0.92, 1.02, 1.12, 1.22 }) |alpha| {
        const sc = base * alpha;
        var sums: [4]f32 = @splat(0);
        for (blocks, 0..) |*v, g| sums[g & 3] += rankScale(v.*, sc, false).err;
        const err = fold4(sums);
        if (err < best) {
            best = err;
            scale = sc;
        }
    }
    return scale;
}

// Each Gold-trace coset needs one FWHT for all 128 linear masks and both polarities.
fn bestCode(delta: Vec, base: f32) usize {
    var best: f32 = std.math.inf(f32);
    var code: usize = 0;
    for (&cosets, 0..) |*signs, c| {
        var w: Block = delta * @as(Vec, signs.*);
        fwht(&w);
        const peak = @reduce(.Max, @abs(@as(Vec, w)));
        const err = base - 0.5 * peak;
        if (err < best) {
            best = err;
            for (w, 0..) |v, i| if (@abs(v) == peak) {
                code = c * 256 + @as(usize, @intFromBool(v > 0)) * 128 + i;
                break;
            };
        }
    }
    return code;
}

fn packBlock(v: Vec, sc: f32, words: *[24]u32, meta: *u16) Vec {
    const s = rankScale(v, sc, true).s;
    const book = &books[s];
    const y: Block = v * @as(Vec, @splat(1 / sc));
    var indices: [2][128]usize = undefined;
    var errors: [2]Vec = undefined;
    for (0..2) |p| {
        var q: Block = undefined;
        for (&indices[p], y, &q) |*idx, val, *out| {
            idx.* = book.index(p, val);
            out.* = book.signed[p][idx.*];
        }
        const d = @as(Vec, q) * @as(Vec, @splat(sc)) - v;
        errors[p] = d * d;
    }
    const code = bestCode(errors[0] - errors[1], treeSum((errors[0] + errors[1]) * @as(Vec, @splat(0.5))));
    meta.* = @intCast(code * 16 + s);
    var q: Block = undefined;
    for (&q, 0..) |*out, i| {
        const p = (@popCount(code & i) & 1) ^ ((code >> 7) & 1) ^ cosetBit(code >> 8, i);
        const idx = indices[p][i];
        out.* = book.signed[p][idx];
        const mag: u32 = @intCast(if (idx < 32) 31 - idx else idx - 32);
        const l2 = (mag >> 4) | (@as(u32, @intFromBool(idx < 32)) << 1);
        words[i / 8] |= (mag & 15) << @intCast(4 * (i % 8));
        words[16 + i / 16] |= l2 << @intCast(2 * (i % 16));
    }
    return q;
}

/// Encode one row with fit_fast and return its least-squares F32 scale.
pub fn encodeFast6G1(x: []const f32, words: []u32, scratch: []Block) !f32 {
    const groups = x.len / 128;
    if (groups == 0 or x.len % 128 != 0 or words.len != wordsForK(x.len) or scratch.len < groups) return error.BadShape;
    @memset(words, 0);
    const blocks = scratch[0..groups];
    var peak: f32 = 0;
    for (blocks, 0..) |*v, g| {
        v.* = try rotate(x[g * 128 ..][0..128], g * 128);
        peak = @max(peak, @reduce(.Max, @abs(@as(Vec, v.*))));
    }
    if (peak == 0) return 0;
    const sc = fitRow(blocks, peak);
    const meta: []u16 = @ptrCast(words[24 * groups ..]);
    var num: [4]f32 = @splat(0);
    var den: [4]f32 = @splat(0);
    for (blocks, 0..) |*v, g| {
        const q = packBlock(v.*, sc, words[24 * g ..][0..24], &meta[g]);
        num[g & 3] += treeSum(@as(Vec, v.*) * q);
        den[g & 3] += treeSum(q * q);
    }
    const n = fold4(num);
    const d = fold4(den);
    if (!std.math.isFinite(n)) return error.InvalidRange;
    return if (n > 0 and d > 0) n / d else sc;
}

pub const ScaleMode = enum(u8) { raw = 0, lut = 1, frame = 2 };

pub const Scales = struct {
    mode: ScaleMode,
    base: Bytes = &.{},
    codes: Bytes,
    esc_idx: []const u32 = &.{},
    esc_val: Bytes = &.{},

    pub fn decode(self: Scales, out: []u8, rows: usize, cols: usize) !void {
        if (try std.math.mul(usize, rows, cols) != out.len or self.esc_idx.len != self.esc_val.len) return error.BadShape;
        if (self.mode == .raw) {
            if (self.codes.len != out.len or self.esc_idx.len != 0) return error.BadShape;
            @memcpy(out, self.codes);
            return;
        }
        const frame = self.mode == .frame;
        if (self.base.len != if (frame) rows else @as(usize, 4)) return error.BadShape;
        if (self.codes.len != if (frame) rows * quarters(cols) else quarters(out.len)) return error.BadShape;
        var k: usize = 0;
        for (out, 0..) |*v, i| {
            const j = if (frame) i / cols * quarters(cols) * 4 + i % cols else i;
            const code = (self.codes[j / 4] >> shift2(j)) & 3;
            if (code == 3) {
                if (k >= self.esc_idx.len or self.esc_idx[k] != i) return error.BadEscape;
                v.* = self.esc_val[k];
                k += 1;
            } else v.* = if (frame) try std.math.add(u8, self.base[i / cols], code) else self.base[code];
        }
        if (k != self.esc_idx.len) return error.BadEscape;
    }
};

/// Arena-owned. Compare actual byte costs including both escape streams.
pub fn encodeScales(a: Alloc, raw: Bytes, rows: usize, cols: usize, cap: usize) !Scales {
    if (raw.len != try std.math.mul(usize, rows, cols) or raw.len > std.math.maxInt(u32)) return error.BadShape;
    const fallback = Scales{ .mode = .raw, .codes = raw };
    if (raw.len == 0) return fallback;
    var freq: [256]usize = @splat(0);
    const bases = try a.alloc(u8, rows);
    var misses: usize = 0;
    for (bases, 0..) |*base, r| {
        var hist: [258]usize = @splat(0);
        const row = raw[r * cols ..][0..cols];
        for (row) |v| {
            freq[v] += 1;
            hist[v] += 1;
        }
        var best: usize = 0;
        for (row) |v| {
            const j: usize = v;
            const hits = hist[j] + hist[j + 1] + hist[j + 2];
            if (hits > best) {
                best = hits;
                base.* = v;
            }
        }
        misses += cols - best;
    }
    const lut = try a.alloc(u8, 4);
    lut[3] = 0;
    var oob = raw.len;
    for (lut[0..3]) |*v| {
        const j = std.mem.findMax(usize, &freq);
        v.* = @intCast(j);
        oob -= freq[j];
        freq[j] = 0;
    }
    const lut_size = 4 + quarters(raw.len) + 5 * oob;
    const frame_size = rows * (1 + quarters(cols)) + 5 * misses;
    const frame = misses <= cap and (oob > cap or frame_size < lut_size);
    const count = if (frame) misses else oob;
    if (count > cap or (if (frame) frame_size else lut_size) * 10 >= raw.len * 9) return fallback;
    const idx = try a.alloc(u32, count);
    const val = try a.alloc(u8, count);
    const codes = try a.alloc(u8, if (frame) rows * quarters(cols) else quarters(raw.len));
    @memset(codes, 0);
    var k: usize = 0;
    for (raw, 0..) |v, i| {
        const code: u8 = if (frame) blk: {
            const base = bases[i / cols];
            break :blk if (v < base) 3 else @min(3, v - base);
        } else if (v == lut[0]) 0 else if (v == lut[1]) 1 else if (v == lut[2]) 2 else 3;
        if (code == 3) {
            idx[k] = @intCast(i);
            val[k] = v;
            k += 1;
        }
        const j = if (frame) i / cols * quarters(cols) * 4 + i % cols else i;
        codes[j / 4] |= code << shift2(j);
    }
    return .{ .mode = if (frame) .frame else .lut, .base = if (frame) bases else lut, .codes = codes, .esc_idx = idx, .esc_val = val };
}
