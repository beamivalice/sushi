//! Mistral 5 pack v1. Little-endian, contiguous C-order safetensors.
//! Dense rows use FAST6-G1 I32 with F32[1,N] scales or FAST8 I8 with F16[K/128,N] scales.
//! P = layers.i.experts or mtp_layers.i.experts. One shard per P.
//! P.expert_h U32[E] holds stored heights, P.offsets U64[E+1] byte boundaries
//! relative to the shard data start. Each interval contains w1, s1, w2, s2 in order.
//! P.e.w1.weight U8[H,L/2], P.e.w2.weight U8[L,H/2], even lane low nibble.
//! S = P.e.w{1,2}.weight_scale, [R,C] = [H,L/32] or [L,H/32].
//! S.mode U8[1] precedes each payload. Mode 0 stores S U8[R,C].
//! Mode 1 stores S.lut U8[4] (last byte reserved zero), S.codes U8[ceil(R*C/4)].
//! Mode 2 stores S.row_base U8[R], S.codes U8[R,ceil(C/4)] (row reset).
//! Two-bit codes low first, 0..2 select LUT or add to base. Both compressed
//! modes end with S.esc_idx U32[K] (ascending flat indices for code 3)
//! and S.esc_val U8[K], including empty tensors for K=0.
//! A fully dead ragged expert has H=0. A loader requiring H>=32 must
//! substitute one neutral block. Partial blocks share their live scale.
//! Only strict block pruning preserves all retained expert bits. Dense quantization
//! and arbitrary w2 regrouping can lose precision. Dry runs read all data.
const std = @import("std");
const Alloc = std.mem.Allocator;
const Bytes = []const u8;
const fmt = std.fmt.allocPrint;
const Io = std.Io;
const mxfp8 = @import("mistral5_mxfp8.zig");
fn expectError(expected: anyerror, actual: anytype) !void {
    if (actual) |_| {
        const Payload = @typeInfo(@TypeOf(actual)).error_union.payload;
        std.debug.print("expected error.{s}, found a {s}\n", .{ @errorName(expected), @typeName(Payload) });
        return error.TestExpectedError;
    } else |err| if (err != expected) {
        std.debug.print("expected error.{s}, found error.{s}\n", .{ @errorName(expected), @errorName(err) });
        return error.TestUnexpectedError;
    }
}
fn eq(x: Bytes, y: Bytes) bool {
    return std.mem.eql(u8, x, y);
}

pub const PruneMode = enum { per_expert, per_layer };
pub const DenseCodec = enum { fast6_g1, fast8 };
pub const OutputCodec = enum { fast8, bf16, fast6_g1 };
pub const Options = struct {
    prune_mode: PruneMode = .per_expert,
    block32_only: bool = false,
    trunk_codec: DenseCodec = .fast6_g1,
    vision_codec: OutputCodec = .fast8,
    embed_codec: DenseCodec = .fast8,
    output_codec: OutputCodec = .fast8,
    dry_run: bool = false,
    workers: usize = 4,
    escape_cap: usize = 65536,
};

pub const Accuracy = struct {
    signal: f64 = 0,
    noise: f64 = 0,
    max_abs_err: f64 = 0,
    fn add(self: *Accuracy, x: f64, y: f64) void {
        self.signal += x * x;
        self.noise += (x - y) * (x - y);
        self.max_abs_err = @max(self.max_abs_err, @abs(x - y));
    }
    pub fn sqnr(self: Accuracy) f64 {
        return if (self.noise == 0) std.math.inf(f64) else 10 * @log10(self.signal / self.noise);
    }
};

pub fn fromBf(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}
pub fn bf(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

const Block = [128]f32;
const Vec = @Vector(128, f32);

fn sm64Sign(k: usize) f32 {
    var z: u64 = @as(u64, k) +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z ^= z >> 31;
    return if ((z & 1) != 0) -1.0 else 1.0;
}

fn fwht(x: *Block) void {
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

fn rotate(x: *const Block, base: usize) !Block {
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

fn wordsForK(k: usize) usize {
    const g = k / 128;
    return 24 * g + 2 * quarters(g);
}

// FAST6-V2-G1-EBCH12-C2K positive magnitudes before the E2 shift.
const base_pos = [4][64]u8{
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

fn cosetBit(c: usize, i: usize) usize {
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
fn quarters(n: usize) usize {
    return n / 4 + @as(usize, @intFromBool(n % 4 != 0));
}
fn shift2(i: usize) u3 {
    return @intCast((i % 4) * 2);
}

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

const levels = [_]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
fn exponent(s: u8) f32 {
    return if (s == 0) @bitCast(@as(u32, 1) << 22) else @bitCast(@as(u32, s) << 23);
}
fn nearest(x: f32) u8 {
    const v = @abs(x);
    const mag: u8 = if (v <= 0.25) 0 else if (v < 0.75) 1 else if (v <= 1.25) 2 else if (v < 1.75) 3 else if (v <= 2.5) 4 else if (v < 3.5) 5 else if (v <= 5) 6 else 7;
    return mag | (if (std.math.signbit(x)) @as(u8, 8) else 0);
}
fn padded(n: usize) usize {
    return std.mem.alignForward(usize, n, 32);
}
const Selection = struct { alive: usize, ids: []const usize };
const Packed = struct { data: Expert, accuracy: Accuracy };

pub const Expert = struct {
    h: usize,
    l: usize,
    w1: Bytes,
    w2: Bytes,
    s1: Bytes,
    s2: Bytes,

    fn validate(e: Expert) !void {
        const n = try std.math.mul(usize, e.h, e.l);
        if (n == 0 or e.h % 32 != 0 or e.l % 32 != 0 or e.w1.len != n / 2 or e.w2.len != n / 2 or e.s1.len != n / 32 or e.s2.len != n / 32) return error.BadShape;
        if (std.mem.findScalar(u8, e.s1, 255) != null or std.mem.findScalar(u8, e.s2, 255) != null) return error.InvalidScale;
    }

    pub fn select(e: Expert, a: Alloc, strict: bool) !Selection {
        try e.validate();
        const columns = try a.alloc(u8, e.h / 2);
        @memset(columns, 0);
        for (0..e.l) |r| {
            for (columns, e.w2[r * columns.len ..][0..columns.len]) |*c, v| c.* |= v;
        }
        const ids = try a.alloc(usize, e.h);
        var n: usize = 0;
        var alive: usize = 0;
        for (0..e.h / 32) |block| {
            const before = alive;
            for (block * 32..block * 32 + 32) |j| {
                if ((columns[j / 2] & (if (j % 2 == 0) @as(u8, 7) else 0x70)) == 0) continue;
                for (e.w1[j * (e.l / 2) ..][0 .. e.l / 2]) |v| {
                    if (v & 0x77 != 0) break;
                } else continue;
                alive += 1;
                if (!strict) {
                    ids[n] = j;
                    n += 1;
                }
            }
            if (strict and alive > before) {
                for (0..32) |i| ids[n + i] = block * 32 + i;
                n += 32;
            }
        }
        return .{ .alive = alive, .ids = ids[0..n] };
    }

    pub fn value(e: Expert, r: usize, j: usize) f32 {
        return mxValue(e.w2, e.s2, e.h, r, j);
    }
    pub fn mxValue(weights: Bytes, scales_in: Bytes, width: usize, r: usize, j: usize) f32 {
        const byte = weights[r * (width / 2) + j / 2];
        const nib = if (j % 2 == 0) byte & 15 else byte >> 4;
        const v = levels[nib & 7] * exponent(scales_in[r * (width / 32) + j / 32]);
        return if (nib >= 8) -v else v;
    }

    pub fn compact(e: Expert, a: Alloc, ids: []const usize, h: usize) !Packed {
        try e.validate();
        if (h > e.h or h % 32 != 0 or ids.len > h) return error.BadShape;
        const n = h * e.l;
        const w1 = try a.alloc(u8, n / 2);
        const s1 = try a.alloc(u8, n / 32);
        const w2 = try a.alloc(u8, n / 2);
        const s2 = try a.alloc(u8, n / 32);
        @memset(w1, 0);
        @memset(w2, 0);
        @memset(s1, 127);
        @memset(s2, 127);
        for (ids, 0..) |j, i| {
            if (j >= e.h or (i != 0 and j <= ids[i - 1])) return error.InvalidSelection;
            const row = e.l / 2;
            const groups = e.l / 32;
            @memcpy(w1[i * row ..][0..row], e.w1[j * row ..][0..row]);
            @memcpy(s1[i * groups ..][0..groups], e.s1[j * groups ..][0..groups]);
        }
        var acc: Accuracy = .{};
        for (0..e.l) |r| {
            for (0..padded(ids.len) / 32) |b| {
                const group = ids[b * 32 .. @min(ids.len, b * 32 + 32)];
                const first = group[0];
                const dest = r * (h / 32) + b;
                const bytes = w2[dest * 16 ..][0..16];
                if (first % 32 == 0 and group[group.len - 1] == first + 31 and group.len == 32) {
                    const src = r * (e.h / 32) + first / 32;
                    @memcpy(bytes, e.w2[src * 16 ..][0..16]);
                    s2[dest] = e.s2[src];
                    const scale: f64 = exponent(s2[dest]);
                    var power: f64 = 0;
                    for (bytes) |v| {
                        const x = levels[v & 7];
                        const y = levels[(v >> 4) & 7];
                        power += x * x + y * y;
                    }
                    acc.signal += power * scale * scale;
                    continue;
                }
                var vals: [32]f32 = undefined;
                var peak: f32 = 0;
                for (group, 0..) |j, i| {
                    vals[i] = e.value(r, j);
                    peak = @max(peak, @abs(vals[i]));
                }
                if (!std.math.isFinite(peak)) return error.InvalidRange;
                if (peak == 0) continue;
                // Smallest power of two covering peak with E2M1's largest magnitude, 6.
                const bits: u32 = @bitCast(peak);
                const exp = bits >> 23;
                const s: u8 = @intCast(exp -| @as(u32, if (bits & 0x7fffff > 0x400000) 1 else 2));
                s2[dest] = s;
                const scale = exponent(s);
                for (vals[0..group.len], 0..) |v, i| {
                    const code = nearest(v / scale);
                    bytes[i / 2] |= code << @as(u3, if (i % 2 == 0) 0 else 4);
                    acc.add(@abs(v), levels[code & 7] * scale);
                }
            }
        }
        return .{ .data = .{ .h = h, .l = e.l, .w1 = w1, .w2 = w2, .s1 = s1, .s2 = s2 }, .accuracy = acc };
    }
};
const index_name = "consolidated.safetensors.index.json";
const Index = struct { weight_map: std.json.ArrayHashMap(Bytes) = .{}, metadata: struct { total_size: usize = 0 } = .{} };
const Desc = struct {
    dtype: Bytes,
    shape: []const usize,
    data_offsets: [2]usize,
    fn fp8(d: Desc) bool {
        return eq(d.dtype, "F8_E4M3") or eq(d.dtype, "F8_E4M3FN");
    }

    pub fn size(d: Desc) !usize {
        var n: usize = if (d.fp8() or eq(d.dtype, "I8") or eq(d.dtype, "U8") or eq(d.dtype, "F8_E8M0")) 1 else if (eq(d.dtype, "BF16") or eq(d.dtype, "F16") or eq(d.dtype, "U16")) 2 else if (eq(d.dtype, "F32") or eq(d.dtype, "U32") or eq(d.dtype, "I32")) 4 else if (eq(d.dtype, "U64")) 8 else return error.UnsupportedDtype;
        for (d.shape) |dim| n = try std.math.mul(usize, n, dim);
        return n;
    }
};
const Entry = struct { desc: Desc, file: Io.File, pos: usize };
fn readAt(f: Io.File, io: Io, pos: usize, dst: []u8) !void {
    const chunk_max: usize = 256 << 20;
    var done: usize = 0;
    while (done < dst.len) {
        const take = @min(dst.len - done, chunk_max);
        if (try f.readPositionalAll(io, dst[done .. done + take], pos + done) != take) return error.TruncatedTensor;
        done += take;
    }
}
pub fn jsonFile(comptime T: type, a: Alloc, io: Io, dir: Io.Dir, name: Bytes) !T {
    const bytes = try dir.readFileAlloc(io, name, a, .limited(128 << 20));
    return std.json.parseFromSliceLeaky(T, a, bytes, .{ .ignore_unknown_fields = true });
}
pub const Source = struct {
    io: Io,
    files: std.array_hash_map.String(Io.File) = .empty,
    entries: std.array_hash_map.String(Entry) = .empty,

    pub fn open(a: Alloc, io: Io, dir: Io.Dir) !Source {
        return openIndex(a, io, dir, try jsonFile(Index, a, io, dir, index_name));
    }
    fn openIndex(a: Alloc, io: Io, dir: Io.Dir, index: Index) !Source {
        var src = Source{ .io = io };
        errdefer src.close();
        for (index.weight_map.map.values()) |name| {
            if (src.files.contains(name)) continue;
            if (!std.mem.endsWith(u8, name, ".safetensors") or std.mem.findAny(u8, name, "/\\\x00") != null) return error.InvalidShardName;
            try src.files.ensureUnusedCapacity(a, 1);
            const f = try dir.openFile(io, name, .{});
            src.files.putAssumeCapacity(name, f);
            var prefix: [8]u8 = undefined;
            try readAt(f, io, 0, &prefix);
            const len = std.mem.readInt(u64, &prefix, .little);
            const end = try f.length(io);
            if (len > 100_000_000 or len + 8 > end) return error.InvalidHeader;
            const raw = try a.alloc(u8, len);
            try readAt(f, io, 8, raw);
            const header = try std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{});
            if (header != .object) return error.InvalidHeader;
            var it = header.object.iterator();
            while (it.next()) |kv| {
                const key = kv.key_ptr.*;
                if (eq(key, "__metadata__")) continue;
                if (!eq(index.weight_map.map.get(key) orelse return error.InvalidIndex, name)) return error.InvalidIndex;
                const d = try std.json.parseFromValueLeaky(Desc, a, kv.value_ptr.*, .{});
                const lo, const hi = d.data_offsets;
                if (lo > hi or hi > end - 8 - len or hi - lo != try d.size()) return error.BadShape;
                try src.entries.put(a, key, .{ .file = f, .pos = 8 + len + lo, .desc = d });
            }
        }
        if (src.entries.count() != index.weight_map.map.count()) return error.InvalidIndex;
        return src;
    }
    pub fn mxExpert(src: *const Source, a: Alloc, prefix: Bytes, id: usize, h: usize, l: usize) !Expert {
        var parts: [4]Bytes = undefined;
        for ([_]Bytes{ "w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale" }, 0..) |suffix, i| {
            const key = try fmt(a, "{s}.{d}.{s}", .{ prefix, id, suffix });
            const d = (src.entries.get(key) orelse return error.MissingWeight).desc;
            const rows = if (i < 2) h else l;
            const cols = (if (i < 2) l else h) / @as(usize, if (i % 2 == 0) 2 else 32);
            if (!std.mem.eql(usize, d.shape, &.{ rows, cols }) or !(eq(d.dtype, "U8") or (i % 2 == 1 and eq(d.dtype, "F8_E8M0")))) return error.BadShape;
            parts[i] = try src.read(a, key);
        }
        return Expert{ .h = h, .l = l, .w1 = parts[0], .s1 = parts[1], .w2 = parts[2], .s2 = parts[3] };
    }
    pub fn close(src: *Source) void {
        for (src.files.values()) |f| f.close(src.io);
    }
    pub fn read(src: *const Source, a: Alloc, key: Bytes) !Bytes {
        const entry = src.entries.get(key) orelse return error.MissingWeight;
        const data = try a.alloc(u8, try entry.desc.size());
        try readAt(entry.file, src.io, entry.pos, data);
        return data;
    }
};

pub const Stats = struct {
    input_bytes: usize = 0,
    output_bytes: usize = 0,
    shards: usize = 0,
    layers: usize = 0,
    experts: usize = 0,
    neurons: usize = 0,
    dead: usize = 0,
    stored: usize = 0,
    fast6_matrices: usize = 0,
    fast8_matrices: usize = 0,
    applied_qscales: usize = 0,
    scale_modes: [3]usize = @splat(0),
    scale_bytes: usize = 0,
    encoded_scale_bytes: usize = 0,
    w2: Accuracy = .{},
};
pub const Writer = struct {
    io: Io,
    dir: ?Io.Dir,
    a: Alloc,
    index: Index = .{},
    stats: Stats = .{},
    atomic: bool = false,
    resuming: bool = false,
    meta_only: bool = false,
    shard_cursor: usize = 0,
    provenance: ?Bytes = null,
    pub fn start(w: *Writer) !Shard {
        w.shard_cursor += 1;
        const name = try fmt(w.a, "consolidated-{d:0>5}.safetensors", .{w.shard_cursor});
        if (w.meta_only) return .{ .owner = w, .name = name, .file = null, .reused = true, .provenance = w.provenance };
        w.stats.shards += 1;
        if (w.atomic) {
            const dir = w.dir.?;
            if (w.resuming) {
                if (dir.openFile(w.io, name, .{})) |existing| {
                    return .{ .owner = w, .name = name, .file = existing, .reused = true, .provenance = w.provenance };
                } else |err| if (err != error.FileNotFound) return err;
            }
            const tmp = try fmt(w.a, "{s}.partial", .{name});
            return .{ .owner = w, .name = name, .tmp = tmp, .file = try dir.createFile(w.io, tmp, .{}), .provenance = w.provenance };
        }
        const f = if (w.dir) |dir| try dir.createFile(w.io, name, .{ .exclusive = true }) else null;
        return .{ .owner = w, .name = name, .file = f, .provenance = w.provenance };
    }
    pub fn publish(w: *Writer, name: Bytes, data: Bytes) !void {
        const tmp = try fmt(w.a, "{s}.partial", .{name});
        const dir = w.dir.?;
        try dir.writeFile(w.io, .{ .sub_path = tmp, .data = data });
        try dir.rename(tmp, dir, name, w.io);
    }
    pub fn publishParams(w: *Writer, data: Bytes) !void {
        try w.publish("params.json", data);
        // The loader prefers config.json. A resumed output may already contain that alias.
        w.dir.?.access(w.io, "config.json", .{}) catch |err| switch (err) {
            error.FileNotFound => return,
            else => return err,
        };
        try w.publish("config.json", data);
    }
    pub fn finish(w: *Writer) !void {
        w.index.metadata.total_size = w.stats.output_bytes;
        if (w.atomic) return w.publish(index_name, try std.json.Stringify.valueAlloc(w.a, w.index, .{}));
        if (w.dir) |dir| try dir.writeFile(w.io, .{ .sub_path = index_name, .flags = .{ .exclusive = true }, .data = try std.json.Stringify.valueAlloc(w.a, w.index, .{}) });
    }
};

// Reserve a padded header so no layer-sized staging buffer or second output copy is needed.
pub const Shard = struct {
    const start_data = 1 << 20;
    owner: *Writer,
    name: Bytes,
    file: ?Io.File,
    tmp: ?Bytes = null,
    reused: bool = false,
    pos: usize = 0,
    header: std.json.ArrayHashMap(Desc) = .{},
    provenance: ?Bytes = null,
    pub fn close(sh: *Shard) void {
        if (sh.file) |f| f.close(sh.owner.io);
    }
    pub fn reserve(sh: *Shard, key: Bytes, dtype: Bytes, shape: []const usize) !usize {
        const a = sh.owner.a;
        const name = try a.dupe(u8, key);
        var d = Desc{ .dtype = dtype, .shape = try a.dupe(usize, shape), .data_offsets = .{ sh.pos, 0 } };
        const start = sh.pos;
        sh.pos = try std.math.add(usize, start, try d.size());
        d.data_offsets[1] = sh.pos;
        if (try sh.owner.index.weight_map.map.fetchPut(a, name, sh.name) != null) return error.DuplicateWeight;
        try sh.header.map.put(a, name, d);
        return start;
    }
    pub fn write(sh: *Shard, pos: usize, data: Bytes) !void {
        if (sh.reused) return;
        if (sh.file) |f| {
            var off: usize = 0;
            while (off < data.len) {
                const chunk = @min(data.len - off, 256 << 20);
                try f.writePositionalAll(sh.owner.io, data[off .. off + chunk], start_data + pos + off);
                off += chunk;
            }
        }
    }
    pub fn put(sh: *Shard, key: Bytes, dtype: Bytes, shape: []const usize, data: Bytes) !void {
        const start = try sh.reserve(key, dtype, shape);
        if (sh.pos - start != data.len) return error.BadShape;
        try sh.write(start, data);
    }
    pub fn finish(sh: *Shard) !void {
        const a = std.heap.page_allocator;
        const raw = if (sh.provenance) |prov| blk: {
            var out_buf: Io.Writer.Allocating = .init(a);
            errdefer out_buf.deinit();
            var jw: std.json.Stringify = .{ .writer = &out_buf.writer };
            try jw.beginObject();
            var it = sh.header.map.iterator();
            while (it.next()) |kv| {
                try jw.objectField(kv.key_ptr.*);
                try jw.write(kv.value_ptr.*);
            }
            try jw.objectField("__metadata__");
            try jw.beginObject();
            try jw.objectField("sushi_m5_provenance");
            try jw.write(prov);
            try jw.endObject();
            try jw.endObject();
            break :blk try out_buf.toOwnedSlice();
        } else try std.json.Stringify.valueAlloc(a, sh.header, .{});
        defer a.free(raw);
        if (raw.len > start_data - 8) return error.HeaderTooLarge;
        sh.owner.stats.output_bytes += sh.pos;
        if (sh.file) |f| {
            const buf = try a.alloc(u8, start_data);
            defer a.free(buf);
            std.mem.writeInt(u64, buf[0..8], start_data - 8, .little);
            @memcpy(buf[8..][0..raw.len], raw);
            @memset(buf[8 + raw.len ..], ' ');
            if (sh.reused) {
                if (try f.length(sh.owner.io) != start_data + sh.pos) return error.ResumeMismatch;
                const got = try a.alloc(u8, start_data);
                defer a.free(got);
                try readAt(f, sh.owner.io, 0, got);
                if (!eq(buf, got)) return error.ResumeMismatch;
                return;
            }
            try f.writePositionalAll(sh.owner.io, buf, 0);
            if (sh.tmp) |tmp| {
                const dir = sh.owner.dir.?;
                try dir.rename(tmp, dir, sh.name, sh.owner.io);
            }
        }
    }
    fn scales(sh: *Shard, a: Alloc, key: Bytes, s: Scales, r: usize, c: usize) !void {
        const stats = &sh.owner.stats;
        const start = sh.pos;
        stats.scale_modes[@backingInt(s.mode)] += 1;
        stats.scale_bytes += r * c;
        try sh.put(try fmt(a, "{s}.mode", .{key}), "U8", &.{1}, &.{@backingInt(s.mode)});
        if (s.mode == .raw) {
            try sh.put(key, "U8", &.{ r, c }, s.codes);
        } else {
            const frame = s.mode == .frame;
            try sh.put(try fmt(a, "{s}.{s}", .{ key, if (frame) "row_base" else "lut" }), "U8", &.{s.base.len}, s.base);
            try sh.put(try fmt(a, "{s}.codes", .{key}), "U8", if (frame) &.{ r, quarters(c) } else &.{s.codes.len}, s.codes);
            try sh.put(try fmt(a, "{s}.esc_idx", .{key}), "U32", &.{s.esc_idx.len}, std.mem.sliceAsBytes(s.esc_idx));
            try sh.put(try fmt(a, "{s}.esc_val", .{key}), "U8", &.{s.esc_val.len}, s.esc_val);
        }
        stats.encoded_scale_bytes += sh.pos - start;
    }
};

const Config = struct { moe: struct { num_experts: usize, expert_hidden_dim: usize, expert_latent_dim: usize } };
const Job = struct {
    arena: std.heap.ArenaAllocator = std.heap.ArenaAllocator.init(std.heap.page_allocator),
    failure: ?anyerror = null,
    height: usize = 0,
    alive: usize = 0,
    packed_data: Packed = undefined,
    one: Scales = undefined,
    two: Scales = undefined,
    fn reset(j: *Job) void {
        _ = j.arena.reset(.retain_capacity);
        j.failure = null;
    }
    fn run(j: *Job, src: *const Source, prefix: Bytes, id: usize, cfg: Config, opt: Options, uniform: ?usize, scan: bool) void {
        j.process(src, prefix, id, cfg, opt, uniform, scan) catch |err| {
            j.failure = err;
        };
    }
    fn process(j: *Job, src: *const Source, prefix: Bytes, id: usize, cfg: Config, opt: Options, uniform: ?usize, scan: bool) !void {
        const a = j.arena.allocator();
        const h = cfg.moe.expert_hidden_dim;
        const l = cfg.moe.expert_latent_dim;
        const e = try src.mxExpert(a, prefix, id, h, l);
        const sel = try e.select(a, opt.block32_only);
        j.alive = sel.alive;
        j.height = uniform orelse padded(sel.ids.len);
        if (scan) return;
        j.packed_data = try e.compact(a, sel.ids, j.height);
        const data = j.packed_data.data;
        j.one = try encodeScales(a, data.s1, j.height, l / 32, opt.escape_cap);
        j.two = try encodeScales(a, data.s2, l, j.height / 32, opt.escape_cap);
    }
    fn emit(j: *Job, sh: *Shard, prefix: Bytes, id: usize) !void {
        const a = j.arena.allocator();
        const d = j.packed_data.data;
        const stats = &sh.owner.stats;
        stats.experts += 1;
        stats.stored += d.h;

        const acc = j.packed_data.accuracy;
        stats.w2.signal += acc.signal;
        stats.w2.noise += acc.noise;
        stats.w2.max_abs_err = @max(stats.w2.max_abs_err, acc.max_abs_err);
        try sh.put(try fmt(a, "{s}.{d}.w1.weight", .{ prefix, id }), "U8", &.{ d.h, d.l / 2 }, d.w1);
        try sh.scales(a, try fmt(a, "{s}.{d}.w1.weight_scale", .{ prefix, id }), j.one, d.h, d.l / 32);
        try sh.put(try fmt(a, "{s}.{d}.w2.weight", .{ prefix, id }), "U8", &.{ d.l, d.h / 2 }, d.w2);
        try sh.scales(a, try fmt(a, "{s}.{d}.w2.weight_scale", .{ prefix, id }), j.two, d.l, d.h / 32);
    }
};

fn layer(w: *Writer, src: *const Source, prefix: Bytes, cfg: Config, opt: Options, jobs: []Job) !void {
    const n = cfg.moe.num_experts;
    const heights = try w.a.alloc(u32, n);
    const offsets = try w.a.alloc(u64, n + 1);
    var sh = try w.start();
    defer sh.close();
    var max_h: usize = 0;
    for ([_]bool{ true, false }) |scan| {
        if (scan and opt.prune_mode == .per_expert) continue;
        const uniform = if (!scan and opt.prune_mode == .per_layer) max_h else null;
        var start: usize = 0;
        while (start < n) : (start += jobs.len) {
            const batch = jobs[0..@min(n - start, jobs.len)];
            var group: Io.Group = .init;
            for (batch, 0..) |*j, i| {
                j.reset();
                group.async(w.io, Job.run, .{ j, src, prefix, start + i, cfg, opt, uniform, scan });
            }
            try group.await(w.io);
            for (batch, 0..) |*j, i| {
                if (j.failure) |err| return err;
                if (scan) {
                    max_h = @max(max_h, j.height);
                    continue;
                }
                offsets[start + i] = sh.pos;
                heights[start + i] = @intCast(j.height);
                w.stats.neurons += cfg.moe.expert_hidden_dim;
                w.stats.dead += cfg.moe.expert_hidden_dim - j.alive;
                try j.emit(&sh, prefix, start + i);
            }
        }
    }
    offsets[n] = sh.pos;
    try sh.put(try fmt(w.a, "{s}.expert_h", .{prefix}), "U32", &.{n}, std.mem.sliceAsBytes(heights));
    try sh.put(try fmt(w.a, "{s}.offsets", .{prefix}), "U64", &.{n + 1}, std.mem.sliceAsBytes(offsets));
    try sh.finish();
    w.stats.layers += 1;
}

fn checkQscale(d: Desc, weight: Desc) !void {
    if (!(eq(d.dtype, "F32") or eq(d.dtype, "F8_E8M0") or eq(d.dtype, "U8"))) return error.UnsupportedDtype;
    if (!std.mem.eql(usize, d.shape, &.{ weight.shape[0], weight.shape[1] / 32 })) return error.BadShape;
}

const Matrix = struct {
    qscale: ?Entry,
    entry: Entry,
    sh: *Shard,
    start: usize,
    scales: union(DenseCodec) { fast6_g1: []f32, fast8: []f16 },

    fn run(m: Matrix, j: *Job, first: usize, count: usize) void {
        m.chunk(j, first, count) catch |err| {
            j.failure = err;
        };
    }

    fn decodeFp8E4m3Byte(b: u8) !f32 {
        if ((b & 0x7F) == 0x7F) return error.NonFiniteSourceWeight;
        const h_bits: u16 = (@as(u16, b & 0x7F) << 7) | (@as(u16, b & 0x80) << 8);
        return @as(f32, @floatCast(@as(f16, @bitCast(h_bits)))) * 256.0;
    }

    fn chunk(m: Matrix, j: *Job, first: usize, count: usize) !void {
        const a = j.arena.allocator();
        const d = m.entry.desc;
        const k = d.shape[1];
        const x = try a.alloc(f32, count * k);
        const raw = std.mem.sliceAsBytes(x);
        const bf16 = eq(d.dtype, "BF16");
        const input = if (d.fp8()) raw[raw.len - x.len ..] else if (bf16) raw[raw.len / 2 ..] else raw;
        try readAt(m.entry.file, m.sh.owner.io, m.entry.pos + first * (input.len / count), input);
        // Expand from the tail so unread source elements stay ahead of the cursor.
        if (m.qscale) |q| {
            const wide = eq(q.desc.dtype, "F32");
            const scales = try a.alloc(u8, x.len / 32 * (if (wide) @as(usize, 4) else 1));
            try readAt(q.file, m.sh.owner.io, q.pos + first * (scales.len / count), scales);
            for (0..x.len / 32) |i| {
                const scale: f32 = if (wide) @bitCast(std.mem.readInt(u32, scales[i * 4 ..][0..4], .little)) else @bitCast(@as(u32, scales[i]) << 23);
                if (!(scale > 0) or !std.math.isFinite(scale)) return error.InvalidScale;
                // A BF16 weight is served on its FP8 E4M3 grid, as the raw-checkpoint loader rounds it.
                var snapped: [32]u8 = undefined;
                const codes = if (bf16) c: {
                    const code = if (wide) try mxfp8.exponent(scale) else scales[i];
                    try mxfp8.quantize(@alignCast(std.mem.bytesAsSlice(u16, input[i * 64 ..][0..64])), &.{code}, &snapped);
                    break :c &snapped;
                } else input[i * 32 ..][0..32];
                const max_bf16: f32 = @bitCast(@as(u32, 0x7f7f_0000));
                for (codes, x[i * 32 ..][0..32]) |v, *dst|
                    dst.* = std.math.clamp(try decodeFp8E4m3Byte(v) * scale, -max_bf16, max_bf16);
            }
        } else if (bf16) for (std.mem.bytesAsSlice(u16, input), x) |v, *dst| {
            dst.* = fromBf(v);
        };
        switch (m.scales) {
            .fast8 => |sc| {
                const codes = try a.alloc(i8, x.len);
                for (0..count) |r| try encodeFast8(x[r * k ..][0..k], codes[r * k ..][0..k], sc[first + r ..], d.shape[0]);
                try m.sh.write(m.start + first * k, std.mem.sliceAsBytes(codes));
            },
            .fast6_g1 => |sc| {
                const width = wordsForK(k);
                const words = try a.alloc(u32, count * width);
                const scratch = try a.alloc(Block, k / 128);
                for (0..count) |r| sc[first + r] = try encodeFast6G1(x[r * k ..][0..k], words[r * width ..][0..width], scratch);
                try m.sh.write(m.start + first * width * 4, std.mem.sliceAsBytes(words));
            },
        }
    }
};

fn isVisionKey(key: Bytes) bool {
    inline for (.{ "vision_encoder.", "patch_merger.", "vision_language_adapter.", "pre_mm_projector_norm." }) |p| {
        if (std.mem.startsWith(u8, key, p)) return true;
    }
    return false;
}
fn keepExact(key: Bytes) bool {
    const stem = key[0 .. key.len - ".weight".len];
    const leaf = stem[(if (std.mem.findScalarLast(u8, stem, '.')) |i| i + 1 else 0)..];
    if (std.mem.find(u8, leaf, "norm") != null or std.mem.find(u8, leaf, "conv") != null or std.mem.endsWith(u8, leaf, "bias")) return true;
    if (isVisionKey(key)) return false;
    inline for (.{ ".gate.weight", ".indexer.wk.weight", ".indexer.weights_proj.weight" }) |s| {
        if (std.mem.endsWith(u8, key, s)) return true;
    }
    return false;
}
fn denseCodec(key: Bytes, d: Desc, opt: Options) !?DenseCodec {
    if (!std.mem.endsWith(u8, key, ".weight") or keepExact(key)) return null;
    const output = eq(key, "output.weight");
    const embedding = eq(key, "tok_embeddings.weight");
    if (d.shape.len != 2 or !(d.fp8() or eq(d.dtype, "BF16") or eq(d.dtype, "F32"))) {
        if (output or embedding) return error.BadShape;
        return null;
    }
    if (d.shape[1] == 0 or d.shape[0] == 0) return error.BadShape;
    if (output and opt.output_codec == .bf16) return null;
    if (d.shape[1] % 128 != 0) {
        if (output or (embedding and opt.embed_codec == .fast6_g1)) return error.BadShape;
        return null;
    }
    if (isVisionKey(key)) return if (opt.vision_codec == .fast8) .fast8 else null;
    if (embedding) return opt.embed_codec;
    if (output) return if (opt.output_codec == .fast6_g1) .fast6_g1 else .fast8;
    return opt.trunk_codec;
}
fn copyTensor(sh: *Shard, src: *const Source, key: Bytes, entry: Entry, cast_output: bool, jobs: []Job) !void {
    const d = entry.desc;
    const start = try sh.reserve(key, if (cast_output) "BF16" else d.dtype, d.shape);
    if (sh.reused) return;
    const size = try d.size();
    const a = jobs[0].arena.allocator();
    const buf = try a.alloc(u8, @min(size, 4 << 20));
    const converted = try a.alloc(u16, if (cast_output) buf.len / 4 else 0);
    var offset: usize = 0;
    while (offset < size) {
        const chunk = buf[0..@min(size - offset, buf.len)];
        try readAt(entry.file, src.io, entry.pos + offset, chunk);
        if (cast_output) {
            const dst = converted[0 .. chunk.len / 4];
            for (std.mem.bytesAsSlice(f32, chunk), dst) |v, *out| {
                if (!std.math.isFinite(v)) return error.InvalidWeight;
                out.* = bf(v);
                if (!std.math.isFinite(fromBf(out.*))) return error.InvalidRange;
            }
            try sh.write(start + offset / 2, std.mem.sliceAsBytes(dst));
        } else try sh.write(start + offset, chunk);
        offset += chunk.len;
    }
    jobs[0].reset();
}
fn dense(sh: *Shard, src: *const Source, key: Bytes, entry: Entry, opt: Options, jobs: []Job) !void {
    const w = sh.owner;
    const d = entry.desc;
    if (std.mem.endsWith(u8, key, ".qscale_weight")) {
        const name = try fmt(w.a, "{s}.weight", .{key[0 .. key.len - ".qscale_weight".len]});
        const other = (src.entries.get(name) orelse return error.MissingWeight).desc;
        if (try denseCodec(name, other, opt) != null and (eq(other.dtype, "BF16") or other.fp8())) {
            try checkQscale(d, other);
            w.stats.applied_qscales += 1;
            return;
        }
    }
    const codec = try denseCodec(key, d, opt) orelse {
        const cast_output = eq(key, "output.weight") and eq(d.dtype, "F32");
        return copyTensor(sh, src, key, entry, cast_output, jobs);
    };
    const rows = d.shape[0];
    const cols = d.shape[1];
    const stem = key[0 .. key.len - ".weight".len];
    const six = codec == .fast6_g1;
    const a = std.heap.page_allocator;
    const m = Matrix{
        .qscale = if (d.fp8() or eq(d.dtype, "BF16")) q: {
            const scale = src.entries.get(try fmt(w.a, "{s}.qscale_weight", .{stem})) orelse
                if (d.fp8()) return error.MissingWeight else break :q null;
            try checkQscale(scale.desc, d);
            break :q scale;
        } else null,
        .entry = entry,
        .sh = sh,
        .start = try sh.reserve(key, if (six) "I32" else "I8", &.{ rows, if (six) wordsForK(cols) else cols }),
        .scales = if (six) .{ .fast6_g1 = try a.alloc(f32, rows) } else .{ .fast8 = try a.alloc(f16, rows * (cols / 128)) },
    };
    defer switch (m.scales) {
        inline else => |sc| a.free(sc),
    };
    const chunk_rows = @max(1, @min((1 << 20) / cols, (rows + jobs.len - 1) / jobs.len));
    var begin: usize = 0;
    while (!sh.reused and begin < rows) {
        var group: Io.Group = .init;
        for (jobs) |*j| {
            if (begin == rows) break;
            j.reset();
            const count = @min(rows - begin, chunk_rows);
            group.async(w.io, Matrix.run, .{ m, j, begin, count });
            begin += count;
        }
        try group.await(w.io);
        for (jobs) |j| if (j.failure) |err| return err;
    }
    const name = try fmt(w.a, "{s}.scales", .{stem});
    switch (m.scales) {
        .fast6_g1 => |sc| {
            try sh.put(name, "F32", &.{ 1, rows }, std.mem.sliceAsBytes(sc));
            w.stats.fast6_matrices += 1;
        },
        .fast8 => |sc| {
            try sh.put(name, "F16", &.{ cols / 128, rows }, std.mem.sliceAsBytes(sc));
            w.stats.fast8_matrices += 1;
        },
    }
}

/// PAIR1 stores the permuted router alongside its grouped expert bank.
pub fn nonExperts(w: *Writer, src: *const Source, opt: Options, routers_in_layers: bool) !std.array_hash_map.String(usize) {
    const a = w.a;
    var prefixes: std.array_hash_map.String(usize) = .empty;
    const jobs = try a.alloc(Job, opt.workers);
    for (jobs) |*j| j.* = .{};
    defer for (jobs) |*j| j.arena.deinit();

    var trunk: ?Shard = null;
    defer if (trunk) |*sh| sh.close();
    var it = src.entries.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        const entry = kv.value_ptr.*;
        w.stats.input_bytes += try entry.desc.size();
        if (std.mem.find(u8, key, ".experts.")) |at| {
            const prefix = key[0 .. at + ".experts".len];
            const slot = try prefixes.getOrPut(a, prefix);
            if (!slot.found_existing) slot.value_ptr.* = 0;
            slot.value_ptr.* += 1;
            continue;
        }
        if (routers_in_layers and (std.mem.endsWith(u8, key, ".gate.weight") or std.mem.endsWith(u8, key, ".router_biases"))) continue;
        if (trunk == null) trunk = try w.start();
        try dense(&trunk.?, src, key, entry, opt, jobs);
        if (trunk.?.pos >= 4 << 30) {
            try trunk.?.finish();
            trunk.?.close();
            trunk = null;
        }
    }
    if (trunk) |*sh| {
        try sh.finish();
        sh.close();
        trunk = null;
    }
    return prefixes;
}

/// Pass a fresh output directory or null for a dry run. The consolidated index
/// is written last. Stats count tensor payload bytes, excluding JSON and headers.
pub fn convert(gpa: Alloc, io: Io, source: Io.Dir, destination: ?Io.Dir, opt: Options) !Stats {
    if (opt.workers == 0 or opt.workers > 128 or (!opt.dry_run and destination == null)) return error.InvalidOptions;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var params = try jsonFile(std.json.Value, a, io, source, "params.json");
    if (params != .object or params.object.contains("sushi_mistral5_pack")) return error.InvalidParams;
    const cfg = try std.json.parseFromValueLeaky(Config, a, params, .{ .ignore_unknown_fields = true });
    if (cfg.moe.num_experts == 0 or cfg.moe.num_experts > 512 or cfg.moe.expert_hidden_dim > std.math.maxInt(u32)) return error.InvalidParams;
    var src = try Source.open(a, io, source);
    defer src.close();
    var w = Writer{ .io = io, .dir = if (opt.dry_run) null else destination, .a = a };
    const prefixes = try nonExperts(&w, &src, opt, false);
    const jobs = try a.alloc(Job, opt.workers);
    for (jobs) |*j| j.* = .{};
    defer for (jobs) |*j| j.arena.deinit();
    if (prefixes.count() == 0) return error.MissingWeight;
    for (prefixes.keys(), prefixes.values()) |prefix, count| {
        if (count != 4 * cfg.moe.num_experts) return error.IncompleteLayer;
        try layer(&w, &src, prefix, cfg, opt, jobs);
    }
    if (w.dir) |dir| {
        const meta = try std.json.Stringify.valueAlloc(a, .{
            .format = "mistral5_lossless_v1",
            .pack_version = 1,
            .prune_mode = opt.prune_mode,
            .block32_only = opt.block32_only,
            .trunk_codec = opt.trunk_codec,
            .output_codec = opt.output_codec,
            .vision_codec = opt.vision_codec,
            .embedding_codec = opt.embed_codec,
            .expert_format = "mxfp4",
        }, .{});
        try params.object.put(a, "sushi_mistral5_pack", try std.json.parseFromSliceLeaky(std.json.Value, a, meta, .{}));
        try source.copyFile("tekken.json", dir, "tekken.json", io, .{ .replace = false });
        try dir.writeFile(io, .{ .sub_path = "params.json", .flags = .{ .exclusive = true }, .data = try std.json.Stringify.valueAlloc(a, params, .{ .whitespace = .indent_2 }) });
    }
    try w.finish();
    return w.stats;
}

pub const RepackVisionStats = struct {
    shards_rewritten: usize = 0,
    vision_matrices_quantized: usize = 0,
    bytes_before: usize = 0,
    bytes_after: usize = 0,
};

const Pending = struct { name: Bytes, tmp: Bytes };

fn stage(a: Alloc, io: Io, dir: Io.Dir, pending: *std.ArrayList(Pending), name: Bytes) !Io.File {
    try pending.ensureUnusedCapacity(a, 1);
    const tmp = try fmt(a, "{s}.tmp", .{name});
    const file = try dir.createFile(io, tmp, .{ .exclusive = true });
    pending.appendAssumeCapacity(.{ .name = name, .tmp = tmp });
    return file;
}

fn repackable(key: Bytes, d: Desc) !bool {
    return isVisionKey(key) and try denseCodec(key, d, .{}) == .fast8;
}

/// Counts tensor payload bytes in rewritten shards. Stage every file before publishing any change.
pub fn repackVisionFast8(gpa: Alloc, io: Io, pack_dir: Io.Dir, workers: usize) !RepackVisionStats {
    if (workers == 0 or workers > 128) return error.InvalidOptions;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var params = try jsonFile(std.json.Value, a, io, pack_dir, "params.json");
    if (params != .object) return error.InvalidParams;
    const meta = params.object.getPtr("sushi_mistral5_pack") orelse return error.InvalidParams;
    if (meta.* != .object) return error.InvalidParams;
    const format = meta.object.get("format") orelse return error.InvalidParams;
    const version = meta.object.get("pack_version") orelse return error.InvalidParams;
    if (format != .string or !eq(format.string, "mistral5_lossless_v1") or version != .integer or version.integer != 1) return error.InvalidParams;
    try meta.object.put(a, "vision_codec", .{ .string = "fast8" });

    var index = try jsonFile(std.json.Value, a, io, pack_dir, index_name);
    if (index != .object) return error.InvalidIndex;
    const map = index.object.getPtr("weight_map") orelse return error.InvalidIndex;
    if (map.* != .object) return error.InvalidIndex;
    var src = try Source.open(a, io, pack_dir);
    defer src.close();
    var drop_keys: std.array_hash_map.String(void) = .empty;
    var add_scales: std.array_hash_map.String(Bytes) = .empty;
    var rewrite_shards: std.array_hash_map.String(void) = .empty;
    for (src.entries.keys(), src.entries.values()) |key, entry| {
        if (!try repackable(key, entry.desc)) continue;
        const owner_val = map.object.get(key) orelse return error.InvalidIndex;
        if (owner_val != .string) return error.InvalidIndex;
        try rewrite_shards.put(a, owner_val.string, {});
        const stem = key[0 .. key.len - ".weight".len];
        const scale = try fmt(a, "{s}.scales", .{stem});
        try add_scales.put(a, scale, owner_val.string);
        try drop_keys.put(a, scale, {});
        if (map.object.get(scale)) |sv| {
            if (sv != .string) return error.InvalidIndex;
            try rewrite_shards.put(a, sv.string, {});
        }
        const qscale = try fmt(a, "{s}.qscale_weight", .{stem});
        if (map.object.get(qscale)) |qv| {
            if (qv != .string) return error.InvalidIndex;
            try drop_keys.put(a, qscale, {});
            try rewrite_shards.put(a, qv.string, {});
        }
    }
    var pending: std.ArrayList(Pending) = .empty;
    errdefer for (pending.items) |p| pack_dir.deleteFile(io, p.tmp) catch {};
    const jobs = try a.alloc(Job, workers);
    for (jobs) |*j| j.* = .{};
    defer for (jobs) |*j| j.arena.deinit();
    var stats = RepackVisionStats{};
    var w = Writer{ .io = io, .dir = pack_dir, .a = a };
    for (rewrite_shards.keys()) |name| {
        var sh = Shard{ .owner = &w, .name = name, .file = try stage(a, io, pack_dir, &pending, name) };
        defer sh.close();
        for (src.entries.keys(), src.entries.values()) |key, entry| {
            const owner_val = map.object.get(key) orelse continue;
            if (owner_val != .string or !eq(owner_val.string, name)) continue;
            stats.bytes_before += try entry.desc.size();
            if (drop_keys.contains(key)) continue;
            if (try repackable(key, entry.desc)) {
                try dense(&sh, &src, key, entry, .{}, jobs);
            } else try copyTensor(&sh, &src, key, entry, false, jobs);
        }
        try sh.finish();
        stats.shards_rewritten += 1;
    }
    for (drop_keys.keys()) |key| _ = map.object.orderedRemove(key);
    for (add_scales.keys(), add_scales.values()) |scale, owner| try map.object.put(a, scale, .{ .string = owner });
    stats.vision_matrices_quantized = w.stats.fast8_matrices;
    stats.bytes_after = w.stats.output_bytes;
    if (index.object.getPtr("metadata")) |metadata| {
        if (metadata.* == .object) if (metadata.object.getPtr("total_size")) |size| {
            if (size.* != .integer or size.integer < stats.bytes_before) return error.InvalidIndex;
            size.integer = size.integer - @as(i64, @intCast(stats.bytes_before)) + @as(i64, @intCast(stats.bytes_after));
        };
    }
    const encoded_index = try std.json.Stringify.valueAlloc(a, index, .{ .whitespace = .indent_2 });
    const encoded_params = try std.json.Stringify.valueAlloc(a, params, .{ .whitespace = .indent_2 });
    for ([_]Bytes{ index_name, "params.json" }, [_]Bytes{ encoded_index, encoded_params }) |name, data| {
        const file = try stage(a, io, pack_dir, &pending, name);
        defer file.close(io);
        try file.writePositionalAll(io, data, 0);
    }
    const has_config = blk: {
        pack_dir.access(io, "config.json", .{}) catch |err| switch (err) {
            error.FileNotFound => break :blk false,
            else => return err,
        };
        break :blk true;
    };
    if (has_config) {
        const file = try stage(a, io, pack_dir, &pending, "config.json");
        defer file.close(io);
        try file.writePositionalAll(io, encoded_params, 0);
    }
    for (pending.items) |p| try pack_dir.rename(p.tmp, pack_dir, p.name, io);
    return stats;
}

const t = std.testing;

test "scale modes, row tails, escapes and anomaly fallback" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]usize{ 24, 48, 128, 224, 33 }) |cols| {
        const raw = try a.alloc(u8, 64 * cols);
        for ([_]ScaleMode{ .raw, .lut, .frame }) |mode| {
            for (raw, 0..) |*v, i| v.* = switch (mode) {
                .raw => @truncate(i * 73),
                .lut => @intCast(110 + (i % 3) * 4),
                .frame => @intCast(105 + i / cols % 8 + i % 3),
            };
            raw[5 * cols] = 0;
            raw[26 * cols + 1] = 254;
            const enc = try encodeScales(a, raw, 64, cols, 100);
            try t.expectEqual(mode, enc.mode);
            const out = try a.alloc(u8, raw.len);
            try enc.decode(out, 64, cols);
            try t.expectEqualSlices(u8, raw, out);
            try t.expectEqual(ScaleMode.raw, (try encodeScales(a, raw, 64, cols, 0)).mode);
        }
    }
}

test "signed zeros on either axis, strict blocks and ragged padding" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w1: [96 * 16]u8 = @splat(0x45);
    var w2: [32 * 48]u8 = @splat(0x77);
    @memset(w1[0..16], 0x88);
    for (0..32) |r| {
        w2[r * 48 + 1] = 0x78;
        @memset(w2[r * 48 + 32 ..][0..16], 0x80);
    }
    const e = Expert{ .h = 96, .l = 32, .w1 = &w1, .w2 = &w2, .s1 = &(@as([96]u8, @splat(121))), .s2 = &(@as([96]u8, @splat(122))) };
    for ([_]bool{ false, true }) |strict| {
        const sel = try e.select(a, strict);
        try t.expectEqual(62, sel.alive);
        try t.expectEqual(if (strict) @as(usize, 64) else 62, sel.ids.len);
        for ([_]usize{ 64, 96 }) |h| {
            const p = try e.compact(a, sel.ids, h);
            try t.expectEqual(0, p.accuracy.max_abs_err);
            for (sel.ids, 0..) |j, i| {
                try t.expectEqualSlices(u8, w1[j * 16 ..][0..16], p.data.w1[i * 16 ..][0..16]);
                try t.expectEqual(e.s1[j], p.data.s1[i]);
                for (0..32) |r| try t.expectEqual(e.value(r, j), p.data.value(r, i));
            }
            for (sel.ids.len..h) |i| {
                try t.expectEqual(127, p.data.s1[i]);
                for (0..32) |r| try t.expectEqual(0, p.data.value(r, i));
            }
        }
    }
}

test "streaming conversion, cross-shard expert, uniform and ragged heights" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const src = tmp.dir;
    try src.writeFile(io, .{ .sub_path = "params.json", .data =
        \\{"moe":{"num_experts":2,"expert_hidden_dim":64,"expert_latent_dim":32},"dim":64}
    });
    try src.writeFile(io, .{ .sub_path = "tekken.json", .data = "{}" });
    var fixture = Writer{ .io = io, .dir = src, .a = a };
    for (1..3) |i| {
        var sh = try fixture.start();
        defer sh.close();
        for (0..2) |id| {
            var w: [1024]u8 = @splat(0x23);
            if (id == 0 and i == 1) @memset(w[512..], 0x88);
            const key = try fmt(a, "mtp_layers.0.experts.{d}.w{d}.weight", .{ id, i });
            try sh.put(key, "U8", if (i == 1) &.{ 64, 16 } else &.{ 32, 32 }, &w);
            try sh.put(try fmt(a, "{s}_scale", .{key}), "U8", if (i == 1) &.{ 64, 1 } else &.{ 32, 2 }, &(@as([64]u8, @splat(121))));
        }
        if (i == 1) {
            var vals: [768]u16 = undefined;
            for (&vals, 0..) |*v, j| v.* = bf(@floatFromInt(1 + j / 128));
            try sh.put("tok_embeddings.weight", "BF16", &.{ 3, 256 }, std.mem.asBytes(&vals));
            try sh.put("vision_encoder.proj.weight", "F32", &.{ 2, 128 }, std.mem.asBytes(&@as([256]f32, @splat(1))));
            try sh.put("output.weight", "F32", &.{ 1, 128 }, std.mem.asBytes(&@as([128]f32, @splat(1))));
            try sh.put("layers.1.ffn.ffn.w1.weight", "BF16", &.{ 3, 256 }, std.mem.asBytes(&vals));
            // Same values as w1, encoded as E4M3 with a factor of two.
            var codes: [768]u8 = undefined;
            for (&codes, 0..) |*v, j| v.* = ([_]u8{ 0x30, 0x38, 0x3c, 0x40, 0x42, 0x44 })[j / 128];
            try sh.put("layers.1.ffn.ffn.w2.weight", "F8_E4M3", &.{ 3, 256 }, &codes);
            try sh.put("layers.1.ffn.ffn.w2.qscale_weight", "U8", &.{ 3, 8 }, &(@as([24]u8, @splat(128))));
            try sh.put("layers.1.ffn.ffn.w1.qscale_weight", "F32", &.{ 3, 8 }, std.mem.asBytes(&@as([24]f32, @splat(1))));
        }
        try sh.finish();
    }
    try fixture.finish();
    for ([_]PruneMode{ .per_layer, .per_expert }) |mode| {
        const dir = try tmp.dir.createDirPathOpen(io, @tagName(mode), .{});
        defer dir.close(io);
        const opts = Options{ .prune_mode = mode, .vision_codec = if (mode == .per_layer) .bf16 else .fast8, .workers = 2, .output_codec = if (mode == .per_layer) .bf16 else .fast8, .trunk_codec = if (mode == .per_layer) .fast8 else .fast6_g1 };
        const stats = try convert(t.allocator, io, src, dir, opts);
        try t.expectEqual(32, stats.dead);
        try t.expectEqual(if (mode == .per_layer) @as(usize, 128) else 96, stats.stored);
        var result = try Source.open(a, io, dir);
        defer result.close();
        try t.expect(!result.entries.contains("layers.1.ffn.ffn.w1.qscale_weight"));
        try t.expect(!result.entries.contains("layers.1.ffn.ffn.w2.qscale_weight"));
        try t.expectEqualStrings(if (opts.trunk_codec == .fast8) "I8" else "I32", result.entries.get("layers.1.ffn.ffn.w2.weight").?.desc.dtype);
        try t.expect(!result.entries.contains("layers.1.ffn.ffn.w1.biases"));
        try t.expectEqualStrings(if (opts.output_codec == .bf16) "BF16" else "I8", result.entries.get("output.weight").?.desc.dtype);
        if (opts.output_codec == .bf16) try t.expectEqualSlices(u8, std.mem.asBytes(&@as([128]u16, @splat(0x3f80))), try result.read(a, "output.weight"));
        const heights = try result.read(a, "mtp_layers.0.experts.expert_h");
        try t.expectEqual(stats.stored - 64, std.mem.readInt(u32, heights[0..4], .little));
        const offsets = try result.read(a, "mtp_layers.0.experts.offsets");
        for ([_]Bytes{ "mtp_layers.0.experts.0.w1.weight", "mtp_layers.0.experts.1.w1.weight", "mtp_layers.0.experts.expert_h" }, 0..) |key, i| {
            try t.expectEqual(result.entries.get(key).?.desc.data_offsets[0], std.mem.readInt(u64, offsets[8 * i ..][0..8], .little));
        }
        const params = try jsonFile(std.json.Value, a, io, dir, "params.json");
        const meta = params.object.get("sushi_mistral5_pack").?.object;
        try t.expectEqualStrings(@tagName(mode), meta.get("prune_mode").?.string);
        try t.expectEqual(1, meta.get("pack_version").?.integer);
        try t.expectEqualStrings(@tagName(opts.trunk_codec), meta.get("trunk_codec").?.string);
        try t.expectEqualStrings(@tagName(opts.output_codec), meta.get("output_codec").?.string);
        try t.expectEqualStrings("fast8", meta.get("embedding_codec").?.string);
        try t.expectEqualStrings("mxfp4", meta.get("expert_format").?.string);
        try t.expectEqualStrings("mistral5_lossless_v1", meta.get("format").?.string);
        try t.expect(!meta.get("block32_only").?.bool);
        try t.expectEqualSlices(usize, &.{ 3, 256 }, result.entries.get("tok_embeddings.weight").?.desc.shape);
        try t.expectEqualSlices(usize, &.{ 2, 3 }, result.entries.get("tok_embeddings.scales").?.desc.shape);
        try t.expectEqualStrings(@tagName(opts.vision_codec), meta.get("vision_codec").?.string);
        const vision = "vision_encoder.proj.weight";
        if (opts.vision_codec == .bf16) {
            try t.expectEqualSlices(u8, std.mem.asBytes(&@as([256]f32, @splat(1))), try result.read(a, vision));
            const expert = "consolidated-00002.safetensors";
            const before = try dir.readFileAlloc(io, expert, a, .limited(2 << 20));
            const repacked = try repackVisionFast8(t.allocator, io, dir, 2);
            try t.expectEqual(1, repacked.shards_rewritten);
            try t.expectEqual(1, repacked.vision_matrices_quantized);
            try t.expectEqual(1024 - 260, repacked.bytes_before - repacked.bytes_after);
            try t.expectEqualSlices(u8, before, try dir.readFileAlloc(io, expert, a, .limited(2 << 20)));
            const updated_index = try jsonFile(Index, a, io, dir, index_name);
            try t.expectEqualStrings(updated_index.weight_map.map.get(vision).?, updated_index.weight_map.map.get("vision_encoder.proj.scales").?);
            try t.expectEqual(stats.output_bytes - 764, updated_index.metadata.total_size);
            var after = try Source.open(a, io, dir);
            defer after.close();
            const weight = after.entries.get(vision).?.desc;
            const sc = after.entries.get("vision_encoder.proj.scales").?.desc;
            try t.expectEqualStrings("I8", weight.dtype);
            try t.expectEqualSlices(usize, &.{ 2, 128 }, weight.shape);
            try t.expectEqualStrings("F16", sc.dtype);
            try t.expectEqualSlices(usize, &.{ 1, 2 }, sc.shape);
            try t.expectEqualSlices(u8, try result.read(a, "output.weight"), try after.read(a, "output.weight"));
            const updated = try jsonFile(std.json.Value, a, io, dir, "params.json");
            try t.expectEqualStrings("fast8", updated.object.get("sushi_mistral5_pack").?.object.get("vision_codec").?.string);
            try t.expectEqual(0, (try repackVisionFast8(t.allocator, io, dir, 1)).shards_rewritten);
        } else try t.expectEqualStrings("I8", result.entries.get(vision).?.desc.dtype);
        const six = opts.trunk_codec == .fast6_g1;
        const stem = "layers.1.ffn.ffn.w1";
        const weight = result.entries.get(stem ++ ".weight").?.desc;
        const scales = result.entries.get(stem ++ ".scales").?.desc;
        try t.expectEqualStrings(if (six) "I32" else "I8", weight.dtype);
        try t.expectEqualStrings(if (six) "F32" else "F16", scales.dtype);
        try t.expectEqualSlices(usize, if (six) &.{ 3, 50 } else &.{ 3, 256 }, weight.shape);
        try t.expectEqualSlices(usize, if (six) &.{ 1, 3 } else &.{ 2, 3 }, scales.shape);
        try t.expectEqual(if (six) @as(usize, 2) else 0, stats.fast6_matrices);
        try t.expectEqual(3, stats.fast8_matrices);
        try t.expectEqual(2, stats.applied_qscales);
        const embed = try result.read(a, "tok_embeddings.scales");
        const embedding_codes = try result.read(a, "tok_embeddings.weight");
        const trunk_codes = try result.read(a, stem ++ ".weight");
        const trunk_scales = try result.read(a, stem ++ ".scales");
        try t.expectEqualSlices(u8, trunk_codes, try result.read(a, "layers.1.ffn.ffn.w2.weight"));
        try t.expectEqualSlices(u8, trunk_scales, try result.read(a, "layers.1.ffn.ffn.w2.scales"));
        var expected: [6]f16 = undefined;
        for (0..3) |r| {
            var row: [256]f32 = undefined;
            for (&row, 0..) |*v, i| v.* = @floatFromInt(1 + r * 2 + i / 128);
            var codes: [256]i8 = undefined;
            var row_scales: [2]f16 = undefined;
            try encodeFast8(&row, &codes, &row_scales, 1);
            expected[r] = row_scales[0];
            expected[3 + r] = row_scales[1];
            try t.expectEqualSlices(u8, std.mem.asBytes(&codes), embedding_codes[256 * r ..][0..256]);
            if (six) {
                var words: [50]u32 = undefined;
                var scratch: [2]Block = undefined;
                const sc = try encodeFast6G1(&row, &words, &scratch);
                try t.expectEqualSlices(u8, std.mem.asBytes(&words), trunk_codes[200 * r ..][0..200]);
                try t.expectEqualSlices(u8, std.mem.asBytes(&sc), trunk_scales[4 * r ..][0..4]);
            }
        }
        try t.expectEqualSlices(u8, std.mem.asBytes(&expected), embed);
        if (!six) {
            try t.expectEqualSlices(u8, embed, trunk_scales);
            try t.expectEqualSlices(u8, embedding_codes, trunk_codes);
        }
        try t.expectEqualStrings("{}", try dir.readFileAlloc(io, "tekken.json", a, .limited(8)));
        var dry = opts;
        dry.dry_run = true;
        try t.expectEqualDeep(stats, try convert(t.allocator, io, src, null, dry));
        if (six) {
            dry.trunk_codec = .fast8;
            const wide = try convert(t.allocator, io, src, null, dry);
            try t.expectEqual(stats.output_bytes + 6 * (256 - 50 * 4), wide.output_bytes);
            dry.output_codec = .bf16;
            const kept = try convert(t.allocator, io, src, null, dry);
            try t.expectEqual(wide.output_bytes + 256 - 130, kept.output_bytes);
        }
    }
}

test "mixed w2 exponents measure reblocking error against independent decoded samples" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const h = 32 * 12;
    var w1: [h * 16]u8 = @splat(0x12);
    var w2: [h * 16]u8 = undefined;
    var s2: [h]u8 = undefined;
    for (0..h) |j| if (j % 6 == 0) {
        @memset(w1[16 * j ..][0..16], 0x80);
    };
    for (&w2, 0..) |*v, i| v.* = @truncate(i * 137 + 71);
    for (&s2, 0..) |*v, i| v.* = ([_]u8{ 119, 120, 119, 118, 119, 120, 117, 121, 120, 119, 122, 119 })[i % 12];
    const e = Expert{ .h = h, .l = 32, .w1 = &w1, .w2 = &w2, .s1 = &(@as([h]u8, @splat(120))), .s2 = &s2 };
    const sel = try e.select(a, false);
    const p = try e.compact(a, sel.ids, padded(sel.ids.len));
    var observed: Accuracy = .{};
    for (0..32) |r| {
        for (sel.ids, 0..) |j, i| {
            const x = e.value(r, j);
            const y = p.data.value(r, i);
            observed.add(x, y);
            const scale = exponent(p.data.s2[r * (p.data.h / 32) + i / 32]);
            for (levels) |v| try t.expect(@abs(x - y) <= @abs(@abs(x) - v * scale));
        }
    }
    try t.expectEqualDeep(observed, p.accuracy);
    try t.expectApproxEqAbs(@as(f64, 24.238641161771106), observed.sqnr(), 1e-10);
    try t.expectEqual(0.0078125, observed.max_abs_err);
}

test "empty expert, neutral full block padding and malformed escape" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const zero = @as([512]u8, @splat(0x88));
    const scales = @as([32]u8, @splat(120));
    const e = Expert{ .h = 32, .l = 32, .w1 = &zero, .w2 = &zero, .s1 = &scales, .s2 = &scales };
    const sel = try e.select(a, false);
    try t.expectEqual(0, sel.ids.len);
    const ragged = try e.compact(a, sel.ids, 0);
    try t.expectEqual(0, ragged.data.w2.len);
    const uniform = try e.compact(a, sel.ids, 32);
    try t.expectEqualSlices(u8, &(@as([32]u8, @splat(127))), uniform.data.s2);
    try t.expectEqualSlices(u8, &(@as([512]u8, @splat(0))), uniform.data.w2);
    const bad = Scales{ .mode = .lut, .base = &.{ 1, 2, 3, 0 }, .codes = &.{0xe4}, .esc_idx = &.{2}, .esc_val = &.{8} };
    var out: [4]u8 = undefined;
    try expectError(error.BadEscape, bad.decode(&out, 1, 4));
}

test "scale wire bytes and outlier layers 5 and 26" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var raw: [24 * 32]u8 = undefined;
    for (&raw, 0..) |*v, i| v.* = ([_]u8{ 113, 117, 121, 113 })[i % 4];
    raw[3] = 254;
    const lut = try encodeScales(a, &raw, 32, 24, 8);
    try t.expectEqual(ScaleMode.lut, lut.mode);
    try t.expectEqualSlices(u8, &.{ 113, 117, 121, 0 }, lut.base);
    try t.expectEqual(0xe4, lut.codes[0]);
    try t.expectEqualSlices(u32, &.{3}, lut.esc_idx);
    try t.expectEqualSlices(u8, &.{254}, lut.esc_val);
    for ([_]usize{ 5, 26 }) |layer_id| {
        for (&raw, 0..) |*v, i| {
            const base: u8 = @intCast(112 + i / 24 % 8);
            v.* = if (i % layer_id == 0) @truncate(i * 73) else base + @as(u8, @intCast(i % 3));
        }
        const enc = try encodeScales(a, &raw, 32, 24, raw.len);
        try t.expectEqual(if (layer_id == 5) ScaleMode.raw else ScaleMode.frame, enc.mode);
        var out: [raw.len]u8 = undefined;
        try enc.decode(&out, 32, 24);
        try t.expectEqualSlices(u8, &raw, &out);
    }
}

fn cpuFwht128Inplace(buf: []f32) void {
    std.debug.assert(buf.len == 128);
    var stride: usize = 1;
    while (stride < 128) : (stride <<= 1) {
        var j: usize = 0;
        while (j < 128) : (j += stride << 1) {
            for (0..stride) |i| {
                const a = buf[j + i];
                const b = buf[j + i + stride];
                buf[j + i] = a + b;
                buf[j + i + stride] = a - b;
            }
        }
    }
    const norm: f32 = 0.08838834764831845;
    for (buf) |*v| v.* *= norm;
}

test "sm64_fwht128_v1 global signs, butterfly order and inverse" {
    var rng = std.Random.DefaultPrng.init(7);
    for ([_]usize{ 0, 128, 8192 }, [_]u32{ 0x0223b88b, 0x9496db16, 0xbb072f89 }) |base, expected| {
        var x: Block = undefined;
        var ref: Block = undefined;
        var mask: u32 = 0;
        for (&x, &ref, 0..) |*v, *y, i| {
            v.* = rng.random().floatNorm(f32);
            const sign = sm64Sign(base + i);
            if (i < 32 and sign < 0) mask |= @as(u32, 1) << @intCast(i);
            y.* = v.* * sign;
        }
        try t.expectEqual(expected, mask);
        cpuFwht128Inplace(&ref);
        var rot = try rotate(&x, base);
        try t.expectEqualSlices(f32, &ref, &rot);
        cpuFwht128Inplace(&rot);
        for (rot, x, 0..) |y, v, i| try t.expectApproxEqAbs(v, y * sm64Sign(base + i), 1e-6);
    }
}

test "FAST8 Gaussian reference decode and wire scales" {
    var rng = std.Random.DefaultPrng.init(42);
    var x: [8192]f32 = undefined;
    for (&x) |*v| v.* = rng.random().floatNorm(f32);
    var codes: [x.len]i8 = undefined;
    var scales: [x.len / 128]f16 = undefined;
    try encodeFast8(&x, &codes, &scales, 1);
    try t.expectEqual(@as(u64, 0x59e3e5080edfc949), std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(codes[0..640])));
    var acc: Accuracy = .{};
    for (scales, 0..) |sc, g| {
        var y: Block = undefined;
        for (&y, 0..) |*v, i| v.* = x[g * 128 + i] * sm64Sign(g * 128 + i);
        cpuFwht128Inplace(&y);
        var peak: f32 = 0;
        for (y) |v| peak = @max(peak, @abs(v));
        try t.expectEqual(@as(f16, @floatCast(peak / 127)), sc);
        for (&y, 0..) |*v, i| {
            const q = codes[g * 128 + i];
            try t.expect(q != -128);
            v.* = @as(f32, @floatFromInt(q)) * sc;
        }
        cpuFwht128Inplace(&y);
        for (y, 0..) |v, i| acc.add(x[g * 128 + i], v * sm64Sign(g * 128 + i));
    }
    try t.expectApproxEqAbs(@as(f64, 43.793576), acc.sqnr(), 0.001);
}

test "FAST6-G1 Gaussian CPU decode and padded word layout" {
    try t.expectEqual(98, wordsForK(512));
    try t.expectEqual(124, wordsForK(640));
    try t.expectEqual(392, wordsForK(2048));
    try t.expectEqual(490, wordsForK(2560));
    var rng = std.Random.DefaultPrng.init(42);
    var acc: Accuracy = .{};
    for (0..8) |row| {
        var x: [640]f32 = undefined;
        for (&x) |*v| v.* = rng.random().floatNorm(f32);
        var words: [124]u32 = undefined;
        var scratch: [5]Block = undefined;
        const scale = try encodeFast6G1(&x, &words, &scratch);
        // Scalar fit_fast oracle using the 2048-entry signed decode table.
        if (row == 0) {
            try t.expectEqual(@as(u64, 0xfffe2f69d4cc13e7), std.hash.Wyhash.hash(0, std.mem.asBytes(&words)));
            try t.expectEqual(@as(u32, 0x3cdd1e19), @as(u32, @bitCast(scale)));
        }
        try t.expectEqual(0, words[123]);
        try t.expectEqual(0, words[122] >> 16);
        for (0..5) |g| {
            const meta: u16 = @truncate(words[120 + g / 2] >> @intCast(16 * (g % 2)));
            var y: Block = undefined;
            for (&y, 0..) |*v, i| {
                const q4 = (words[g * 24 + i / 8] >> @intCast(i % 8 * 4)) & 15;
                const l2 = (words[g * 24 + 16 + i / 16] >> @intCast(i % 16 * 2)) & 3;
                const sign = l2 >> 1;
                const p = (@popCount((meta >> 4) & i) & 1) ^ ((meta >> 11) & 1) ^ cosetBit(meta >> 12, i);
                const mag = base_pos[meta & 3][2 * (q4 + 16 * (l2 & 1)) + (p ^ sign)] >> @as(u3, @truncate((meta & 15) >> 2));
                v.* = @as(f32, @floatFromInt(mag)) * if (sign == 1) -scale else scale;
            }
            cpuFwht128Inplace(&y);
            for (y, 0..) |v, i| acc.add(x[g * 128 + i], v * sm64Sign(g * 128 + i));
        }
    }
    try t.expectApproxEqAbs(@as(f64, 33.918559), acc.sqnr(), 0.001);
}

test "dense codecs reject malformed rows and preserve zero blocks" {
    var x: Block = @splat(0);
    var codes: [128]i8 = undefined;
    var scales: [1]f16 = undefined;
    var words: [26]u32 = @splat(0xffffffff);
    var scratch: [1]Block = undefined;
    try expectError(error.BadShape, encodeFast8(x[0..64], codes[0..64], &scales, 1));
    try expectError(error.BadShape, encodeFast8(&x, &codes, &scales, 0));
    try expectError(error.BadShape, encodeFast6G1(x[0..64], &words, &scratch));
    try expectError(error.BadShape, encodeFast6G1(&x, words[0..25], &scratch));
    try encodeFast8(&x, &codes, &scales, 1);
    try t.expectEqual(0, scales[0]);
    try t.expectEqualSlices(i8, &@as([128]i8, @splat(0)), &codes);
    try t.expectEqual(0, try encodeFast6G1(&x, &words, &scratch));
    try t.expectEqualSlices(u32, &@as([26]u32, @splat(0)), &words);
    x[0] = 1e-7;
    try encodeFast8(&x, &codes, &scales, 1);
    try t.expectEqual(@as(f16, 0x1p-14), scales[0]);
    x[0] = 1e9;
    try expectError(error.InvalidRange, encodeFast8(&x, &codes, &scales, 1));
    x[0] = std.math.nan(f32);
    try expectError(error.InvalidWeight, encodeFast8(&x, &codes, &scales, 1));
    try expectError(error.InvalidWeight, encodeFast6G1(&x, &words, &scratch));
}

test "dense routing selects vision codec and protects router, indexer, norms, convolutions and head" {
    var d = Desc{ .dtype = "BF16", .shape = &.{ 2, 128 }, .data_offsets = .{ 0, 512 } };
    for ([_]Bytes{ "vision_encoder.patch_conv.weight", "pre_mm_projector_norm.weight", "layers.1.gate.weight", "layers.1.indexer.wk.weight", "layers.1.indexer.weights_proj.weight", "layers.1.conv1d.weight", "layers.1.attention_norm.weight", "layers.1.norm1.weight", "layers.1.w.bias" }) |key| try t.expectEqual(null, try denseCodec(key, d, .{}));
    for ([_]Bytes{ "vision_encoder.proj.weight", "patch_merger.w.weight", "vision_language_adapter.w.weight" }) |key| {
        try t.expectEqual(DenseCodec.fast8, try denseCodec(key, d, .{}));
        try t.expectEqual(null, try denseCodec(key, d, .{ .vision_codec = .bf16 }));
    }
    try t.expectEqual(DenseCodec.fast6_g1, try denseCodec("layers.1.w.weight", d, .{}));
    try t.expectEqual(DenseCodec.fast8, try denseCodec("output.weight", d, .{}));
    try t.expectEqual(null, try denseCodec("output.weight", d, .{ .output_codec = .bf16 }));
    d.shape = &.{128};
    try t.expectEqual(null, try denseCodec("layers.1.w.weight", d, .{}));
    d.shape = &.{ 2, 64 };
    try t.expectEqual(null, try denseCodec("tok_embeddings.weight", d, .{}));
    try expectError(error.BadShape, denseCodec("output.weight", d, .{}));
}

test "M5 FAST6-G1 output and embedding selection" {
    const d = Desc{ .shape = &.{ 2, 128 }, .dtype = "BF16", .data_offsets = .{ 0, 512 } };
    for ([_]Bytes{ "output.weight", "tok_embeddings.weight" }) |key| {
        try t.expectEqual(DenseCodec.fast8, (try denseCodec(key, d, .{})).?);
        try t.expectEqual(DenseCodec.fast6_g1, (try denseCodec(key, d, .{ .output_codec = .fast6_g1, .embed_codec = .fast6_g1 })).?);
    }
}

test "M5 atomic params publication cannot leave stale config shadowing pack metadata" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var w = Writer{ .a = arena.allocator(), .io = t.io, .dir = tmp.dir, .atomic = true };
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{}" });
    const params = "{\"sushi_mistral5_pack\":{}}";
    try w.publishParams(params);
    const config = try tmp.dir.readFileAlloc(t.io, "config.json", arena.allocator(), .limited(128));
    try t.expectEqualStrings(params, config);
}

test "qscaled BF16 dense weights pack as their raw-loader FP8 grid and non-finite values are refused" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var vals: [256]u16 = undefined;
    for (&vals, 0..) |*v, j| v.* = bf(@as(f32, @floatFromInt(j * 37 % 101)) * 0.0371 - 1.7);
    vals[5] = bf(500);
    var exps: [8]u8 = undefined;
    var wide: [8]f32 = undefined;
    for (&exps, &wide, 0..) |*e, *s, b| {
        e.* = @intCast(127 - b % 4);
        s.* = @bitCast(@as(u32, e.*) << 23);
    }
    var codes: [256]u8 = undefined;
    try mxfp8.quantize(&vals, &exps, &codes);
    var grid: [256]u16 = undefined;
    try mxfp8.dequantize(&codes, &exps, &grid);
    try t.expect(!std.mem.eql(u16, &vals, &grid));
    for ([_]Bytes{ "ok", "nan" }) |case| {
        const src = try tmp.dir.createDirPathOpen(io, case, .{});
        defer src.close(io);
        try src.writeFile(io, .{ .sub_path = "params.json", .data =
            \\{"moe":{"num_experts":1,"expert_hidden_dim":64,"expert_latent_dim":32},"dim":64}
        });
        try src.writeFile(io, .{ .sub_path = "tekken.json", .data = "{}" });
        var fixture = Writer{ .io = io, .dir = src, .a = a };
        {
            var sh = try fixture.start();
            defer sh.close();
            for (1..3) |i| {
                const key = try fmt(a, "layers.1.experts.0.w{d}.weight", .{i});
                try sh.put(key, "U8", if (i == 1) &.{ 64, 16 } else &.{ 32, 32 }, &(@as([1024]u8, @splat(0x23))));
                try sh.put(try fmt(a, "{s}_scale", .{key}), "U8", if (i == 1) &.{ 64, 1 } else &.{ 32, 2 }, &(@as([64]u8, @splat(121))));
            }
            if (eq(case, "nan")) {
                var bad = vals;
                bad[9] = 0x7fc0;
                try sh.put("layers.0.feed_forward.w1.weight", "BF16", &.{ 2, 128 }, std.mem.asBytes(&bad));
                try sh.put("layers.0.feed_forward.w1.qscale_weight", "F32", &.{ 2, 4 }, std.mem.asBytes(&wide));
            } else {
                try sh.put("layers.0.feed_forward.w1.weight", "BF16", &.{ 2, 128 }, std.mem.asBytes(&vals));
                try sh.put("layers.0.feed_forward.w1.qscale_weight", "F32", &.{ 2, 4 }, std.mem.asBytes(&wide));
                try sh.put("layers.0.feed_forward.w2.weight", "F8_E4M3", &.{ 2, 128 }, &codes);
                try sh.put("layers.0.feed_forward.w2.qscale_weight", "U8", &.{ 2, 4 }, &exps);
                try sh.put("layers.0.feed_forward.w3.weight", "BF16", &.{ 2, 128 }, std.mem.asBytes(&vals));
                try sh.put("layers.0.feed_forward.w3.qscale_weight", "F8_E8M0", &.{ 2, 4 }, &exps);
                try sh.put("layers.0.feed_forward.w4.weight", "BF16", &.{ 2, 128 }, std.mem.asBytes(&vals));
            }
            try sh.finish();
        }
        try fixture.finish();
        for ([_]DenseCodec{ .fast8, .fast6_g1 }) |codec| {
            const dir = try src.createDirPathOpen(io, @tagName(codec), .{});
            defer dir.close(io);
            const opts = Options{ .trunk_codec = codec, .workers = 2 };
            if (eq(case, "nan")) {
                try expectError(error.NonFiniteSourceWeight, convert(t.allocator, io, src, dir, opts));
                continue;
            }
            const stats = try convert(t.allocator, io, src, dir, opts);
            try t.expectEqual(3, stats.applied_qscales);
            var result = try Source.open(a, io, dir);
            defer result.close();
            for ([_]Bytes{ "weight", "scales" }) |leaf| {
                const fp8 = try result.read(a, try fmt(a, "layers.0.feed_forward.w2.{s}", .{leaf}));
                try t.expectEqualSlices(u8, fp8, try result.read(a, try fmt(a, "layers.0.feed_forward.w1.{s}", .{leaf})));
                try t.expectEqualSlices(u8, fp8, try result.read(a, try fmt(a, "layers.0.feed_forward.w3.{s}", .{leaf})));
            }
            try t.expect(!std.mem.eql(u8, try result.read(a, "layers.0.feed_forward.w2.weight"), try result.read(a, "layers.0.feed_forward.w4.weight")));
        }
    }
}

test "repackVisionFast8 drops cross-shard qscale_weight, snaps BF16 vision weight, and updates config.json" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const io = t.io;
    const dir = tmp.dir;

    var vals: [2 * 128]u16 = undefined;
    var codes: [2 * 128]u8 = undefined;
    const exps = [_]u8{ 125, 127, 129, 126, 128, 124, 127, 130 };
    for (&vals, 0..) |*v, i| v.* = @bitCast(f16_bits: {
        const s: f32 = if (i % 3 == 0) -1.25 else 0.75 + @as(f32, @floatFromInt(i % 7)) * 0.125;
        break :f16_bits @as(u16, @intCast(@as(u32, @bitCast(s)) >> 16));
    });
    try mxfp8.quantize(&vals, &exps, &codes);
    var snapped_bf16: [2 * 128]u16 = undefined;
    try mxfp8.dequantize(&codes, &exps, &snapped_bf16);
    var snapped_f32: [2 * 128]f32 = undefined;
    for (snapped_bf16, &snapped_f32) |b, *d| d.* = fromBf(b);
    var snapped_i8: [2 * 128]i8 = undefined;
    var snapped_sc: [2]f16 = undefined;
    for (0..2) |r| try encodeFast8(snapped_f32[r * 128 ..][0..128], snapped_i8[r * 128 ..][0..128], snapped_sc[r..], 2);

    var w = Writer{ .io = io, .dir = dir, .a = a };
    {
        var sh1 = try w.start();
        defer sh1.close();
        try sh1.put("vision_encoder.proj.weight", "BF16", &.{ 2, 128 }, std.mem.asBytes(&vals));
        try sh1.finish();
    }
    {
        var sh2 = try w.start();
        defer sh2.close();
        try sh2.put("vision_encoder.proj.qscale_weight", "U8", &.{ 2, 4 }, &exps);
        try sh2.put("layers.0.norm.weight", "BF16", &.{4}, std.mem.asBytes(&@as([4]u16, @splat(0x3f80))));
        try sh2.finish();
    }
    try w.finish();
    const params_json =
        \\{"sushi_mistral5_pack":{"format":"mistral5_lossless_v1","pack_version":1,"vision_codec":"bf16"}}
    ;
    try dir.writeFile(io, .{ .sub_path = "params.json", .data = params_json });
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = params_json });

    const repacked = try repackVisionFast8(t.allocator, io, dir, 2);
    try t.expectEqual(@as(usize, 2), repacked.shards_rewritten);
    try t.expectEqual(@as(usize, 1), repacked.vision_matrices_quantized);

    var result = try Source.open(a, io, dir);
    defer result.close();
    try t.expect(!result.entries.contains("vision_encoder.proj.qscale_weight"));
    try t.expect(result.entries.contains("vision_encoder.proj.scales"));
    try t.expect(result.entries.contains("layers.0.norm.weight"));
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&snapped_i8), try result.read(a, "vision_encoder.proj.weight"));
    const cfg = try jsonFile(std.json.Value, a, io, dir, "config.json");
    try t.expectEqualStrings("fast8", cfg.object.get("sushi_mistral5_pack").?.object.get("vision_codec").?.string);
    const idx = try jsonFile(std.json.Value, a, io, dir, index_name);
    try t.expect(idx.object.get("weight_map").?.object.get("vision_encoder.proj.qscale_weight") == null);
    try t.expect(idx.object.get("weight_map").?.object.get("vision_encoder.proj.scales") != null);
}

test "repackVisionFast8 repacks F8_E4M3 vision weight with cross-shard qscale_weight" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const io = t.io;
    const dir = tmp.dir;

    var vals: [2 * 128]u16 = undefined;
    var codes: [2 * 128]u8 = undefined;
    const exps = [_]u8{ 125, 127, 129, 126, 128, 124, 127, 130 };
    for (&vals, 0..) |*v, i| {
        const s: f32 = if (i % 3 == 0) -1.25 else 0.75 + @as(f32, @floatFromInt(i % 7)) * 0.125;
        v.* = @intCast(@as(u32, @bitCast(s)) >> 16);
    }
    try mxfp8.quantize(&vals, &exps, &codes);
    var snapped_bf16: [2 * 128]u16 = undefined;
    try mxfp8.dequantize(&codes, &exps, &snapped_bf16);
    var snapped_f32: [2 * 128]f32 = undefined;
    for (snapped_bf16, &snapped_f32) |b, *d| d.* = fromBf(b);
    var snapped_i8: [2 * 128]i8 = undefined;
    var snapped_sc: [2]f16 = undefined;
    for (0..2) |r| try encodeFast8(snapped_f32[r * 128 ..][0..128], snapped_i8[r * 128 ..][0..128], snapped_sc[r..], 2);

    var w = Writer{ .io = io, .dir = dir, .a = a };
    {
        var sh1 = try w.start();
        defer sh1.close();
        try sh1.put("vision_encoder.proj.weight", "F8_E4M3", &.{ 2, 128 }, &codes);
        try sh1.finish();
    }
    {
        var sh2 = try w.start();
        defer sh2.close();
        try sh2.put("vision_encoder.proj.qscale_weight", "F8_E8M0", &.{ 2, 4 }, &exps);
        try sh2.put("layers.0.norm.weight", "BF16", &.{4}, std.mem.asBytes(&@as([4]u16, @splat(0x3f80))));
        try sh2.finish();
    }
    try w.finish();
    const params_json =
        \\{"sushi_mistral5_pack":{"format":"mistral5_lossless_v1","pack_version":1,"vision_codec":"bf16"}}
    ;
    try dir.writeFile(io, .{ .sub_path = "params.json", .data = params_json });
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = params_json });

    const repacked = try repackVisionFast8(t.allocator, io, dir, 2);
    try t.expectEqual(@as(usize, 2), repacked.shards_rewritten);
    try t.expectEqual(@as(usize, 1), repacked.vision_matrices_quantized);

    var result = try Source.open(a, io, dir);
    defer result.close();
    try t.expect(!result.entries.contains("vision_encoder.proj.qscale_weight"));
    try t.expectEqualStrings("I8", result.entries.get("vision_encoder.proj.weight").?.desc.dtype);
    try t.expectEqualStrings("F16", result.entries.get("vision_encoder.proj.scales").?.desc.dtype);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&snapped_i8), try result.read(a, "vision_encoder.proj.weight"));
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&snapped_sc), try result.read(a, "vision_encoder.proj.scales"));
    const cfg = try jsonFile(std.json.Value, a, io, dir, "config.json");
    try t.expectEqualStrings("fast8", cfg.object.get("sushi_mistral5_pack").?.object.get("vision_codec").?.string);
}
